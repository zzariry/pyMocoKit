"""Body-coil-referenced phase maps for Pulseq EPI recons.

The ESPIRiT SENSE-1 combination of pulseq_epi / pulseq_mb uses ONE fixed set of coil maps per scan (from the REF /
SBRef / first rep), so its phase is consistent over reps and echoes, but the per-voxel phase of the ESPIRiT maps is
arbitrary. Here that arbitrary phase is replaced by the receive phase of the body coil:

  AdjCoilSens (measurement 0 of the .dat): 3D low-res, array coil (Set 0) and body coil (Set 1, 2 channels).
  Body image b = w^H [b_1, b_2] (w = principal eigenvector of the 2x2 body-channel covariance in the object, w[0] real).
  Array sensitivity relative to the body coil, prewhitened with the EPI noise matrix W: s_c = (W a)_c conj(b) (smoothed).
  Sampled on the EPI voxels (PCS positions from the EPI NIfTI affine; the 3 AdjCoilSens axis signs are not fixed by the
  header and are chosen out of 8 by the coherence of s with the ESPIRiT maps M).
  theta(r) = angle(sum_c conj(M_c) s_c);  y_body = y_espirit * exp(-i theta)  -> phase = object phase + body-coil
  receive phase (smooth), same correction for every rep and echo.

Inter-echo difference: angle(y2) - angle(y1) wrapped (per rep) and angle(sum_reps y2 conj(y1)) (complex-ratio form);
both do not depend on theta.
"""
import itertools
import json
import os

import nibabel as nib
import numpy as np
import scipy.fft as sfft
import twixtools
from scipy import ndimage as ndi
from twixtools.geometry import quat_to_rotmat


def read_adjcoilsens(dat):
    tw = twixtools.read_twix(dat, include_scans=[0], verbose=False)[0]
    y = tw["hdr"]["MeasYaps"]
    if y.get("tProtocolName") != "AdjCoilSens":
        raise ValueError("measurement 0 is not AdjCoilSens")
    ks = y["sKSpace"]
    nro, npe, npar = int(ks["lBaseResolution"]) * 2, int(ks["lPhaseEncodingLines"]), int(ks["lPartitions"])
    img = [m for m in tw["mdb"] if not (m.is_flag_set("NOISEADJSCAN") or m.is_flag_set("SYNCDATA") or m.is_flag_set("ACQEND"))]
    nch = {}
    for m in img:
        nch.setdefault(int(m.mdh.Counter.Set), m.data.shape[0])
    k = {s: np.zeros((c, nro, npe, npar), np.complex64) for s, c in nch.items()}
    for m in img:
        c = m.mdh.Counter
        k[int(c.Set)][:, :, int(c.Lin), int(c.Par)] = m.data
    m0 = img[0]
    sl = y["sSliceArray"]["asSlice"][0]
    geo = dict(quaternion=[float(x) for x in m0.mdh.SliceData.Quaternion],
               offset=[float(m0.mdh.SliceData.SlicePos.Sag), float(m0.mdh.SliceData.SlicePos.Cor), float(m0.mdh.SliceData.SlicePos.Tra)],
               fov_mm=[float(sl["dReadoutFOV"]), float(sl["dPhaseFOV"]), float(sl["dThickness"])],
               n_lines={s: sum(1 for m in img if int(m.mdh.Counter.Set) == s) for s in nch}, channels=nch)
    return k, geo


def recon3d(k):
    """(c, 2*nro, npe, npar) -> complex coil images (c, nro, npe, npar), readout oversampling cropped."""
    x = sfft.fftshift(sfft.ifftn(sfft.ifftshift(k, axes=(1, 2, 3)), axes=(1, 2, 3), norm="ortho"), axes=(1, 2, 3))
    n = x.shape[1] // 4
    return x[:, n:3 * n]


def epi_voxels_lps(affine_ras, shape):
    ijk = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), -1).reshape(-1, 3)
    return nib.affines.apply_affine(affine_ras, ijk) * np.array([-1.0, -1.0, 1.0])


class BodyReference:
    def __init__(self, dat, W, sigma_vox=1.0):
        k, self.geo = read_adjcoilsens(dat)
        a = recon3d(k[0])                                            # array coils
        b2 = recon3d(k[1])                                           # body coil channels
        a = np.einsum("dc,cxyz->dxyz", W, a)                         # same prewhitening as the EPI
        A = np.sqrt((np.abs(a) ** 2).sum(0))
        m = A > 0.15 * np.percentile(A, 99)
        C = b2[:, m] @ b2[:, m].conj().T
        w = np.linalg.eigh(C)[1][:, -1]
        w = w * np.exp(-1j * np.angle(w[0]))
        b = np.einsum("c,cxyz->xyz", w.conj(), b2)
        s = a * b.conj()[None]
        sm = lambda x: ndi.gaussian_filter(x.real, sigma_vox) + 1j * ndi.gaussian_filter(x.imag, sigma_vox)
        self.s = np.stack([sm(c) for c in s])                        # (c, ro, pe, par)
        self.A, self.B, self.mask3d = A, np.abs(b), m
        rot = quat_to_rotmat(*self.geo["quaternion"])
        rot[:, :2] *= -1                                             # columns P, R, S (twixtools prs2sct)
        self.P, self.R, self.S = rot[:, 0], rot[:, 1], rot[:, 2]
        n = np.array(self.s.shape[1:])
        self.vox = np.array(self.geo["fov_mm"]) / n
        self.centre = n // 2
        self.body_weights = w

    def sample(self, lps, signs):
        d = lps - np.array(self.geo["offset"])
        idx = np.stack([signs[0] * (d @ self.R) / self.vox[0], signs[1] * (d @ self.P) / self.vox[1],
                        signs[2] * (d @ self.S) / self.vox[2]], 0) + self.centre[:, None]
        return np.stack([ndi.map_coordinates(c.real, idx, order=1, mode="nearest")
                         + 1j * ndi.map_coordinates(c.imag, idx, order=1, mode="nearest") for c in self.s])   # (c, N)

    def theta(self, maps_xyz, affine_ras, obj_mask):
        """maps_xyz (c, x, y, z) ESPIRiT maps on the NIfTI grid -> theta (x, y, z), sign test table."""
        shp = maps_xyz.shape[1:]
        lps = epi_voxels_lps(affine_ras, shp)
        M = maps_xyz.reshape(maps_xyz.shape[0], -1)
        mk = obj_mask.ravel()
        scores = []
        for signs in itertools.product((1, -1), repeat=3):
            s = self.sample(lps[mk], signs)
            c = np.sum(M[:, mk].conj() * s, 0)
            coh = np.abs(c) / np.maximum(np.sqrt((np.abs(M[:, mk]) ** 2).sum(0) * (np.abs(s) ** 2).sum(0)), 1e-20)
            scores.append((float(np.median(coh)), signs))
        scores.sort(key=lambda t: -t[0])
        best = scores[0][1]
        s = self.sample(lps, best)
        c = np.sum(M.conj() * s, 0).reshape(shp)
        return np.angle(c), dict(best=dict(coherence_median=round(scores[0][0], 4), signs_RO_PE_PAR=best),
                                 next_best=dict(coherence_median=round(scores[1][0], 4), signs_RO_PE_PAR=scores[1][1]),
                                 all=[dict(coherence_median=round(v, 4), signs=sg) for v, sg in scores])


def nbr_phase_step(z, mask):
    """median |angle(z(r+1) conj z(r))| over in-plane neighbour pairs both inside mask (rad): smoothness."""
    out = []
    for ax in (0, 1):
        a = np.take(z, np.arange(z.shape[ax] - 1), axis=ax)
        b = np.take(z, np.arange(1, z.shape[ax]), axis=ax)
        ma = np.take(mask, np.arange(z.shape[ax] - 1), axis=ax) & np.take(mask, np.arange(1, z.shape[ax]), axis=ax)
        out.append(np.abs(np.angle(b * a.conj()))[ma])
    v = np.concatenate(out)
    return dict(median=float(np.median(v)), p95=float(np.percentile(v, 95)))


def object_mask(mag3d):
    m = np.zeros(mag3d.shape, bool)
    thr = 0.2 * np.percentile(mag3d, 99)
    for z in range(mag3d.shape[2]):
        m[..., z] = ndi.binary_fill_holes(ndi.gaussian_filter(mag3d[..., z], 1) > thr)
    return m


def montage(out_dir, stem, mask, items):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(out_dir, "figures"), exist_ok=True)
    Z = mask.shape[2]
    zs = [z for z in range(Z) if mask[..., z].sum() > 50]
    fig, axs = plt.subplots(len(items), len(zs), figsize=(1.3 * len(zs), 1.45 * len(items)), squeeze=False)
    for i, (name, d) in enumerate(items):
        for j, z in enumerate(zs):
            a = axs[i, j]
            a.imshow(np.where(mask[..., z], d[..., z], np.nan).T, origin="lower", cmap="twilight", vmin=-np.pi, vmax=np.pi)
            a.set_xticks([]); a.set_yticks([])
            if j == 0:
                a.set_ylabel(name, fontsize=6)
            if i == 0:
                a.set_title(f"z{z}", fontsize=6)
    fig.suptitle(f"{stem}: phase (rad, -pi..pi), rep 0, object mask; x = readout, y = PE, origin lower", fontsize=8)
    fig.savefig(os.path.join(out_dir, "figures", f"{stem}_phase_montage.png"), dpi=100)
    plt.close(fig)


def write_phase_outputs(r, imgs, out_dir, stem, dat):
    """r: PulseqEPI / PulseqMB after recon (r.maps (S, c, y, x), r.W); imgs {rep: (S, E, y, x)} ESPIRiT-combined."""
    os.makedirs(out_dir, exist_ok=True)
    files, slcs = r.save(imgs, os.path.join(out_dir, "espirit_phase"), stem)        # mag + arbitrary-phase reference
    aff = nib.load(files[0]).affine
    reps = r.reps
    vol = np.stack([np.stack([imgs[rp][s] for s in slcs], -1) for rp in reps], -1)   # (E, y, x, z, t)
    vol = np.swapaxes(vol, 1, 2)                                                    # (E, x, y, z, t)
    maps = np.stack([r.maps[s] for s in slcs], -1)                                  # (c, y, x, z)
    maps = np.swapaxes(maps, 1, 2)                                                  # (c, x, y, z)
    mag1 = np.abs(vol[0]).mean(-1)
    mask = object_mask(mag1)
    br = BodyReference(dat, r.W)
    th, signs = br.theta(maps, aff, mask)
    corr = np.exp(-1j * th)[None, ..., None]
    yb = vol * corr
    E = vol.shape[0]
    out = dict(dat=os.path.basename(dat), stem=stem, reps=list(reps), echoes=E, adjcoilsens=br.geo | dict(n_lines={str(k): v for k, v in br.geo["n_lines"].items()}, channels={str(k): v for k, v in br.geo["channels"].items()}),
               body_weights_abs=np.abs(br.body_weights).round(4).tolist(), axis_sign_test=signs,
               mask_voxels=int(mask.sum()), files={}, checks={})
    save = lambda d, name: (nib.save(nib.Nifti1Image(d.astype(np.float32), aff), os.path.join(out_dir, name)),
                            out["files"].__setitem__(name, list(d.shape)))
    save(th, f"{stem}_theta_espirit_to_body.nii.gz")
    for e in range(E):
        save(np.abs(yb[e]), f"{stem}_e{e + 1}_mag.nii.gz")
        save(np.angle(yb[e]), f"{stem}_e{e + 1}_phase_bodyref.nii.gz")
        z0 = yb[e][..., 0]
        out["checks"][f"e{e + 1}"] = dict(
            neighbour_phase_step_bodyref_rep0=nbr_phase_step(z0, mask),
            neighbour_phase_step_espirit_rep0=nbr_phase_step(vol[e][..., 0], mask),
            temporal_phase_sd_rad_median=float(np.median(np.angle(yb[e] * np.exp(-1j * np.angle(yb[e].mean(-1, keepdims=True)))).std(-1)[mask])) if len(reps) > 1 else None)
    if E >= 2:
        dw = np.angle(np.exp(1j * (np.angle(yb[1]) - np.angle(yb[0]))))
        save(dw, f"{stem}_dphase_e2_minus_e1_wrapped.nii.gz")
        zc = (yb[1] * yb[0].conj()).sum(-1)
        save(np.angle(zc), f"{stem}_dphase_e2_minus_e1_cplx.nii.gz")
        out["checks"]["dphase_cplx"] = dict(neighbour_phase_step=nbr_phase_step(zc, mask),
                                            circular_sd_over_reps_rad_median=float(np.median(np.sqrt(-2 * np.log(np.clip(np.abs(np.exp(1j * dw).mean(-1)), 1e-6, 1.0)))[mask])) if len(reps) > 1 else None,
                                            same_as_espirit=float(np.median(np.abs(np.angle(zc * (vol[1] * vol[0].conj()).sum(-1).conj()))[mask])))
    montage(out_dir, stem, mask, [(f"e{e + 1} phase (body ref)", np.angle(yb[e][..., 0])) for e in range(E)]
            + ([("dphase e2-e1 (cplx)", np.angle(zc))] if E >= 2 else []) + [("theta (ESPIRiT->body)", th)])
    nib.save(nib.Nifti1Image(mask.astype(np.uint8), aff), os.path.join(out_dir, f"{stem}_mask.nii.gz"))
    with open(os.path.join(out_dir, f"{stem}_phase.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    return out
