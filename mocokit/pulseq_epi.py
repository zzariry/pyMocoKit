## pulseq_epi.py
"""
2D EPI reconstruction of Pulseq data acquired with the Siemens Pulseq interpreter, driven by the per-ADC table of
the .seq file (tools/seq_adc_table.py), not by the twix MDH counters.

    k-th non-SYNCDATA scan of the last measurement  <->  k-th row of the table (labels, trajectory)
    noise prewhitening         NOISE ADC of the scan (data_io.calculate_prewhitening)
    ramp sampling + reversal   direct non-uniform DFT along x with the table's kx at every sample (density = |dkx|):
                               reflected lines need no flip, their kx runs backwards
    odd/even phase correction  per shot (excitation) and echo, from the NAV lines of that shot and echo
                               (epi2d.navigator_phase: offset + slope of negative- vs positive-kx lines)
    phase encoding             row = position of the line's ky on the 1/FOV grid (from the table)
    GRAPPA                     pygrappa mdgrappa, weights per slice and echo, calibrated on the REF shots
    coil combine               ESPIRiT (sigpy) SENSE-1 (default) or RMS
    geometry                   slice positions from the MDH SlicePos;
                               in-plane axes from the slice quaternion (twixtools.geometry convention)
Noise for SNR: pseudo-replicas of white noise with the measured (whitened) noise level, passed through the same
linear chain (same nav phases, GRAPPA weights, coil maps).
"""

import json
import logging
import os
import time

import nibabel as nib
import numpy as np
import scipy.fft as sfft
import twixtools
from pygrappa import mdgrappa
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter, uniform_filter
from sigpy.mri.app import EspiritCalib
from twixtools.geometry import quat_to_rotmat

from .data_io import calculate_prewhitening
from .epi2d import navigator_phase

KERNEL = (5, 5)
NT = int(os.environ.get("OMP_NUM_THREADS", "4"))


def fftc(x, axis):
    return sfft.fftshift(sfft.fftn(sfft.ifftshift(x, axes=axis), axes=axis, norm="ortho", workers=NT), axes=axis)


def ifftc(x, axis):
    return sfft.fftshift(sfft.ifftn(sfft.ifftshift(x, axes=axis), axes=axis, norm="ortho", workers=NT), axes=axis)


# ------------------------------------------------------------------------------------------------------------------
def load_table(npz):
    t = np.load(npz)
    return {k: t[k] for k in t.files}


def readout_operator(kx, nx, fov):
    """(nx, ns) matrix mapping one ADC's samples to nx pixels: rho(x) = sum_n w_n s_n exp(+2i pi kx_n x).

    kx (ns,) in 1/m; x_j = (j - nx/2) fov/nx. w = |dkx| (trapezoidal density), scaled so that a uniformly sampled
    line gives the orthonormal centred inverse DFT."""
    x = (np.arange(nx) - nx // 2) * fov / nx
    w = np.abs(np.gradient(kx))
    dk = 1.0 / fov
    return (np.exp(2j * np.pi * x[:, None] * kx[None, :]) * (w / dk)[None, :] / np.sqrt(nx)).astype(np.complex64)


def pe_row(ky, ny, fov):
    """row r holds ky = (ny/2 - r)/fov (Siemens line order: LIN 0 = most positive ky in these files);
    image row i is then at y = -(i - ny/2) dy along the logical y axis."""
    return ny // 2 - np.rint(ky * fov).astype(int)


def mask_of(mag):
    sm = gaussian_filter(mag, 1.5)
    m = sm > 0.2 * np.percentile(sm, 99)
    return binary_erosion(m, iterations=1)


def ghost_ratio(mag, pe_axis):
    """N/2 ghost: mean in the object shifted by N/2 along PE (outside the dilated object) / mean in the object."""
    m = mask_of(mag)
    big = binary_dilation(m, iterations=3)
    g = np.roll(m, mag.shape[pe_axis] // 2, axis=pe_axis) & ~big
    bg = ~binary_dilation(m | np.roll(m, mag.shape[pe_axis] // 2, axis=pe_axis), iterations=3)
    if not m.any() or not g.any():
        return dict(ghost_ratio=np.nan, ghost_minus_background_ratio=np.nan)
    return dict(ghost_ratio=float(mag[g].mean() / mag[m].mean()),
                ghost_minus_background_ratio=float((mag[g].mean() - mag[bg].mean()) / mag[m].mean()) if bg.any() else np.nan,
                n_obj=int(m.sum()), n_ghost=int(g.sum()))


# ------------------------------------------------------------------------------------------------------------------
class PulseqEPI:
    def __init__(self, dat, table_npz, reps=(0,), combine="espirit", lamda=0.01, n_replicas=8, seed=0,
                 nav_mode="own", geom_version=2):
        # nav_mode: 'own' (each echo its own NAV lines), 'echo1' (every echo corrected with the echo-1 NAV of the
        # same shot), 'none' (no odd/even correction)
        self.nav_mode = nav_mode
        self.geom_version = geom_version
        self._navrec = []
        self.noise_sd = None        # set by run() when n_replicas > 0
        self.t0 = time.time()
        self.tab = load_table(table_npz)
        tw = twixtools.read_twix(dat, verbose=False)
        self.scan = tw[-1]
        self.mdbs = [m for m in self.scan["mdb"] if not m.is_flag_set("SYNCDATA")]
        n = len(self.tab["block"])
        if len(self.mdbs) != n:
            raise ValueError(f"{len(self.mdbs)} scans vs {n} table ADCs")
        ns = np.array([m.mdh.SamplesInScan for m in self.mdbs])
        if np.any(ns != self.tab["num_samples"]):
            raise ValueError("samples per ADC differ from the table")
        y = self.scan["hdr"]["MeasYaps"]
        sl0 = y["sSliceArray"]["asSlice"][0]
        self.nx = int(y["sKSpace"]["lBaseResolution"])
        # ny from the seq table (LIN labels); the interpreter header can say 63 (lPhaseEncodingLines) in some
        # accelerated files, which would drop the LIN-0 row and set dy = FOV/63
        self.ny_header = int(y["sKSpace"]["lPhaseEncodingLines"])
        self.ny = int(self.tab["lab_LIN"].max()) + 1
        self.fovx, self.fovy, self.thk = sl0["dReadoutFOV"] * 1e-3, sl0["dPhaseFOV"] * 1e-3, sl0["dThickness"]
        self.reps, self.combine, self.lamda, self.nrep_noise, self.seed = list(reps), combine, lamda, n_replicas, seed
        self.nc = self.mdbs[0].data.shape[0]
        self.qc = dict(n_adc=n, nx=self.nx, ny=self.ny, ny_header=self.ny_header, channels=self.nc, combine=combine, lamda=lamda,
                       reps=self.reps)

    # --------------------------------------------------------------------------------------------------------------
    def lab(self, k):
        return self.tab["lab_" + k] if "lab_" + k in self.tab else np.zeros(len(self.tab["block"]), np.int32)

    def whitening(self):
        idx = np.nonzero(self.lab("NOISE") > 0)[0]
        noise = np.concatenate([self.mdbs[i].data for i in idx], axis=-1)
        self.W = calculate_prewhitening(noise).astype(np.complex64)
        wn = self.W @ noise
        self.noise_var = float(np.mean(np.abs(wn) ** 2))       # complex variance per whitened channel (~2)
        self.qc.update(noise_adc=len(idx), noise_samples=int(noise.shape[-1]), whitened_noise_var=self.noise_var)

    def hybrid(self, i, data=None):
        """whitened ADC i -> (c, nx) in x-space, using the table's kx."""
        o, n = self.tab["adc_offset"][i], self.tab["num_samples"][i]
        kx = self.tab["k_adc"][0, o:o + n]
        key = (round(kx[0], 3), round(kx[-1], 3), n)
        if key not in self._ops:
            self._ops[key] = readout_operator(kx, self.nx, self.fovx)
        d = self.mdbs[i].data if data is None else data
        return (self.W @ d.astype(np.complex64)) @ self._ops[key].T

    def shots(self, sel):
        """group ADC indices (selected) by (owning excitation, ECO): one EPI train each."""
        g = {}
        for i in np.nonzero(sel)[0]:
            g.setdefault((int(self.tab["rf_block"][i]), int(self.lab("ECO")[i])), []).append(i)
        return g

    def polarity(self, i):
        o, n = self.tab["adc_offset"][i], self.tab["num_samples"][i]
        return 1 if self.tab["k_adc"][0, o + n - 1] > self.tab["k_adc"][0, o] else -1

    def nav_ab(self, idxs):
        nav = [i for i in idxs if self.lab("NAV")[i]]
        npol = np.array([self.polarity(i) for i in nav])
        a, b = navigator_phase(np.stack([self.hybrid(i) for i in nav])[None], npol)
        return float(a[0]), float(b[0])

    def train_kspace(self, idxs, noise_rng=None, ab=None):
        """one shot: nav phase correction (a, b) given or from its own NAV lines; returns {row: (c, kx)}."""
        img = [i for i in idxs if not self.lab("NAV")[i]]
        hyb = {i: self.hybrid(i) for i in img}
        a, b = self.nav_ab(idxs) if ab is None else ab
        ph = a + b * (np.arange(self.nx) - self.nx // 2)
        if noise_rng is None:
            self._navphase.append((a, b))
        rows = {}
        for i in img:
            h = hyb[i]
            if noise_rng is not None:      # pseudo replica: white noise with the measured level through the same op
                ns = self.tab["num_samples"][i]
                z = (noise_rng.standard_normal((self.nc, ns)) + 1j * noise_rng.standard_normal((self.nc, ns)))
                z *= np.sqrt(self.noise_var / 2)
                o = self.tab["adc_offset"][i]
                kx = self.tab["k_adc"][0, o:o + ns]
                h = z.astype(np.complex64) @ self._ops[(round(kx[0], 3), round(kx[-1], 3), ns)].T
            h = h * np.exp(0.5j * self.polarity(i) * ph)[None, :].astype(np.complex64)
            o = self.tab["adc_offset"][i]
            ky = self.tab["k_adc"][1, o:o + self.tab["num_samples"][i]].mean()
            rows[int(pe_row(ky, self.ny, self.fovy))] = fftc(h, axis=-1)
        return rows

    def assemble(self, sel, noise_rng=None):
        """k-space (S_lab, E, ny, c, nx) for the selected ADCs + sampled mask (S, E, ny)."""
        S, E = int(self.lab("SLC").max()) + 1, int(self.lab("ECO").max()) + 1
        k = np.zeros((S, E, self.ny, self.nc, self.nx), np.complex64)
        m = np.zeros((S, E, self.ny), bool)
        sh = self.shots(sel)
        own = {key: self.nav_ab(idxs) for key, idxs in sh.items()}
        if noise_rng is None:
            for (rb, e), idxs in sh.items():
                self._navrec.append(dict(rf_block=rb, eco=e, slc=int(self.lab("SLC")[idxs[0]]),
                                         ref=int(self.lab("REF")[idxs[0]]), rep=int(self.lab("REP")[idxs[0]]),
                                         a=own[rb, e][0], b=own[rb, e][1]))
        for (rb, e), idxs in sh.items():
            s = int(self.lab("SLC")[idxs[0]])
            ab = own[rb, e]
            if self.nav_mode == "none":
                ab = (0.0, 0.0)
            elif self.nav_mode == "echo1":
                ab = own.get((rb, 0), ab)
            for r, v in self.train_kspace(idxs, noise_rng, ab).items():
                if 0 <= r < self.ny:
                    k[s, e, r] = v
                    m[s, e, r] = True
        return k, m

    # --------------------------------------------------------------------------------------------------------------
    def run(self):
        self._ops, self._navphase = {}, []
        self.whitening()
        noise = self.lab("NOISE") > 0
        ref = (self.lab("REF") > 0) & ~noise
        self.has_ref = bool(ref.any())
        img_sel = ~noise & ~ref & np.isin(self.lab("REP"), self.reps) & (self.lab("SET") == 0)
        out = {}
        if self.has_ref:
            kref, mref = self.assemble(ref)
            self.qc["ref_rows_per_train"] = int(mref[0, 0].sum())
        for rep in self.reps:
            sel = img_sel & (self.lab("REP") == rep)
            k, m = self.assemble(sel)
            out[rep] = k
            self.mask = m
        self.qc["acq_rows_per_train"] = int(self.mask[0, 0].sum())
        self.R = int(round(self.ny / max(1, self.qc["acq_rows_per_train"])))
        S, E = self.mask.shape[:2]
        self.weights = {}
        if self.R > 1:
            if not self.has_ref:
                raise ValueError("undersampled without REF lines")
            for s in range(S):
                for e in range(E):
                    if not np.any(kref[s, e]):
                        continue        # no REF lines for this echo (FLEET ACS): grappa() falls back to echo-1 weights
                    pat = np.zeros((self.nx, self.ny, self.nc), np.complex64)
                    pat[:, self.mask[s, e]] = 1
                    calib = np.ascontiguousarray(kref[s, e].transpose(2, 0, 1))        # (kx, ky, c)
                    _, w = mdgrappa(pat, calib, kernel_size=KERNEL, coil_axis=-1, lamda=self.lamda, ret_weights=True)
                    self.weights[s, e] = (w, calib)
        self.qc["R"] = self.R
        if self.R > 1:
            self.qc["echoes_with_echo1_grappa_weights"] = sorted({e + 1 for e in range(E)
                                                                  if any((s, e) not in self.weights for s in range(S))})
        full = {rep: self.grappa(k) for rep, k in out.items()}
        # coil maps from the first rep, echo 1 (ESPIRiT); REF k-space when available for R>1
        if self.combine == "espirit":
            src = kref if self.has_ref else full[self.reps[0]]
            self.maps = np.stack([EspiritCalib(src[s, 0].transpose(1, 0, 2), crop=0, show_pbar=False).run()
                                  for s in range(S)])                                    # (S, c, y, x)
        imgs = {rep: self.coil_combine(f) for rep, f in full.items()}
        # pseudo replicas for SNR
        rng = np.random.default_rng(self.seed)
        nrep = []
        sel0 = img_sel & (self.lab("REP") == self.reps[0])
        for _ in range(self.nrep_noise):
            kn, _ = self.assemble(sel0, noise_rng=rng)
            nrep.append(self.coil_combine(self.grappa(kn)))
        self.noise_sd = np.std(np.stack(nrep), axis=0) if nrep else None                # (S, E, y, x) complex sd
        self.qc["n_pseudo_replicas"] = self.nrep_noise
        a = np.array(self._navphase)
        self.qc["nav_phase_offset_rad_median"] = float(np.median(a[:, 0]))
        self.qc["nav_phase_slope_rad_per_px_median"] = float(np.median(a[:, 1]))
        self.qc["seconds"] = round(time.time() - self.t0, 1)
        return imgs

    def grappa(self, k):
        if self.R == 1:
            return k
        S, E = k.shape[:2]
        f = np.empty_like(k)
        for s in range(S):
            for e in range(E):
                # echo without its own calibration (no REF lines of that echo), or forced: echo-1 weights
                use_e1 = getattr(self, "weights_from_echo1", False) or (s, e) not in self.weights
                w, calib = self.weights[s, 0] if use_e1 else self.weights[s, e]
                x = np.ascontiguousarray(k[s, e].transpose(2, 0, 1))                    # (kx, ky, c)
                f[s, e] = mdgrappa(x, calib, kernel_size=KERNEL, coil_axis=-1, weights=w).transpose(1, 2, 0)
        return f

    def coil_combine(self, k):
        coil = ifftc(k, axis=(2, 4))                                                     # (S, E, y, c, x)
        if self.combine == "rms":
            return np.sqrt(np.sum(np.abs(coil) ** 2, axis=3)).astype(np.complex64)
        mp = self.maps.transpose(0, 2, 1, 3)                                             # (S, y, c, x)
        nrm = np.maximum(np.sum(np.abs(mp) ** 2, axis=2), 1e-12)
        return (np.einsum("syax,seyax->seyx", mp.conj(), coil) / nrm[:, None]).astype(np.complex64)

    # --------------------------------------------------------------------------------------------------------------
    def geometry(self):
        """table SLC -> (position PCS mm, quaternion) from MDH; affine for array (x, y, z) sorted by position."""
        pos, quat = {}, None
        for i, m in enumerate(self.mdbs):
            if self.lab("NOISE")[i] or self.lab("SET")[i]:
                continue
            p = m.mdh.SliceData.SlicePos
            pos.setdefault(int(self.lab("SLC")[i]), np.array([p.Sag, p.Cor, p.Tra]))
            quat = m.mdh.SliceData.Quaternion
        rot = quat_to_rotmat(*quat)
        rot[:, :2] *= -1                                     # twixtools prs2sct: columns P, R, S in PCS
        P, Rd, Sd = rot[:, 0], rot[:, 1], rot[:, 2]
        slcs = sorted(pos, key=lambda s: float(pos[s] @ Sd))
        return pos, slcs, P, Rd, Sd

    def save(self, imgs, out_dir, stem):
        os.makedirs(out_dir, exist_ok=True)
        pos, slcs, P, Rd, Sd = self.geometry()
        # Pulseq logical (x, y, z) = (R, P, -S) for this interpreter (z checked with the RF offsets);
        # image pixel (j along x, i along y): r = centre + (j - nx/2) dx R - (i - ny/2) dy P
        dx, dy = self.fovx * 1e3 / self.nx, self.fovy * 1e3 / self.ny
        p0 = pos[slcs[0]]
        dz = (pos[slcs[1]] - p0) if len(slcs) > 1 else Sd * self.thk
        lps = np.eye(4)
        if self.geom_version == 1:
            # v1 (WRONG along PE): assumed Pulseq logical y = +P (twixtools column with its sign flip)
            lps[:3, 0], lps[:3, 1], lps[:3, 2] = dx * Rd, -dy * P, dz    # image row i at y = -(i - ny/2) dy (pe_row)
            lps[:3, 3] = p0 - (self.nx // 2) * dx * Rd + (self.ny // 2) * dy * P
        else:
            # v2: Pulseq logical y = -P_twixtools (= the raw quaternion PE column), found against the
            # online DICOM of a phantom scan (bubble anterior); logical x = +R_twixtools was right. Row i at logical
            # y = -(i - ny/2) dy -> patient (i - ny/2) dy P
            lps[:3, 0], lps[:3, 1], lps[:3, 2] = dx * Rd, dy * P, dz
            lps[:3, 3] = p0 - (self.nx // 2) * dx * Rd - (self.ny // 2) * dy * P
        aff = np.diag([-1, -1, 1, 1]) @ lps                  # LPS (Siemens PCS) -> RAS (NIfTI)
        E = next(iter(imgs.values())).shape[1]
        files = []
        for e in range(E):
            vol = np.stack([np.stack([imgs[r][s, e] for s in slcs], axis=-1) for r in self.reps], axis=-1)   # (y,x,z,t)
            vol = np.swapaxes(vol, 0, 1)                                                                     # (x,y,z,t)
            for kind, d in (("mag", np.abs(vol)), ("ph", np.angle(vol))):
                f = os.path.join(out_dir, f"{stem}_e{e + 1}_{kind}.nii.gz")
                img = nib.Nifti1Image(d.astype(np.float32), aff)
                img.header.set_xyzt_units("mm", "sec")
                nib.save(img, f)
                files.append(f)
        self.qc["slice_order_table_SLC_by_position"] = slcs
        self.qc["axes_PCS"] = dict(x_readout=Rd.round(4).tolist(), y_phase=P.round(4).tolist(), slice=Sd.round(4).tolist())
        self.qc["affine_ras"] = aff.round(4).tolist()
        # numbers per echo
        per = []
        for e in range(E):
            mag = np.abs(np.stack([imgs[self.reps[0]][s, e] for s in slcs]))                # (z, y, x)
            g = [ghost_ratio(mag[z], pe_axis=0) for z in range(len(slcs))]
            m = np.stack([mask_of(mag[z]) for z in range(len(slcs))])
            row = dict(echo=e + 1,
                       ghost_ratio_median=float(np.nanmedian([x["ghost_ratio"] for x in g])),
                       ghost_minus_bg_ratio_median=float(np.nanmedian([x["ghost_minus_background_ratio"] for x in g])),
                       ghost_ratio_per_slice=[round(x["ghost_ratio"], 4) for x in g])
            if self.noise_sd is not None:
                sd = np.stack([self.noise_sd[s, e] for s in slcs])
                row["snr_mean_in_mask"] = float(mag[m].mean() / sd[m].mean())
                row["snr_per_slice"] = [round(float(mag[z][m[z]].mean() / sd[z][m[z]].mean()), 2) if m[z].any() else None
                                        for z in range(len(slcs))]
            per.append(row)
        self.qc["per_echo"] = per
        return files, slcs

    def montage(self, imgs, slcs, out_dir, stem):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        os.makedirs(out_dir, exist_ok=True)
        E = next(iter(imgs.values())).shape[1]
        out = []
        for e in range(E):
            mag = [np.abs(imgs[self.reps[0]][s, e]) for s in slcs]
            n = len(mag)
            nc = int(np.ceil(np.sqrt(n)))
            nr = int(np.ceil(n / nc))
            vmax = np.percentile(np.stack(mag), 99.5)
            fig, ax = plt.subplots(nr, nc, figsize=(2.2 * nc, 2.2 * nr))
            for j, a in enumerate(np.atleast_1d(ax).ravel()):
                a.axis("off")
                if j < n:
                    # display: rows = phase-encode index (y), columns = readout (x); radiological labels not applied
                    a.imshow(mag[j], cmap="gray", vmin=0, vmax=vmax, origin="lower")
                    a.text(1, 1, ("P" if self.geom_version == 1 else "A") + " at top (affine)", color="y", fontsize=5)
                    a.set_title(f"z{j} (SLC {slcs[j]})", fontsize=7)
            fig.suptitle(f"{stem} echo {e + 1}, rep {self.reps[0]}; x=readout (R), y=PE (P), origin lower", fontsize=8)
            f = os.path.join(out_dir, f"{stem}_e{e + 1}_montage.png")
            fig.savefig(f, dpi=110)
            plt.close(fig)
            out.append(f)
        return out


def recon_pulseq(dat, table_npz, out_dir, stem=None, reps=(0,), combine="espirit", lamda=0.01, n_replicas=8,
                 nav_mode="own", geom_version=2):
    stem = stem or os.path.splitext(os.path.basename(dat))[0]
    r = PulseqEPI(dat, table_npz, reps=reps, combine=combine, lamda=lamda, n_replicas=n_replicas, nav_mode=nav_mode,
                  geom_version=geom_version)
    r.qc["nav_mode"] = nav_mode
    r.qc["geom_version"] = geom_version
    imgs = r.run()
    files, slcs = r.save(imgs, out_dir, stem)
    figs = r.montage(imgs, slcs, os.path.join(out_dir, "figures"), stem)
    r.qc.update(dat=os.path.basename(dat), table=os.path.basename(table_npz), nifti=files, figures=figs)
    with open(os.path.join(out_dir, f"{stem}_recon.json"), "w") as f:
        json.dump(r.qc, f, indent=1, default=float)
    logging.info(f"{stem}: done in {r.qc['seconds']} s")
    return r.qc
