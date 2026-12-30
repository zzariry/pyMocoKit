## epi2d.py
"""
2D EPI reconstruction of Siemens twix (.dat) raw data: magnitude and phase of every echo and measurement.

Built on the libraries mocokit already uses:
    twixtools   reading, ramp-sampling regridding, readout oversampling removal, reflected lines
    data_io     noise prewhitening (noise adjust scan)
    pygrappa    GRAPPA (mdgrappa), weights calibrated once per slice and echo on the separate reference scan
    sigpy       ESPIRiT coil maps, used for a phase-preserving (SENSE-1) coil combination
The EPI-specific steps written here use the navigators: the odd/even line phase correction (Nyquist N/2 ghost)
and the B0 frequency drift correction (DORK, Pfeuffer et al. 2002). The output is written on the pixel grid and
header of the scanner NIfTI of the same run.
Every step is linear in the raw data, with weights fixed over time, so noise stays Gaussian (NORDIC).
"""

import json
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np
import scipy.fft as sfft
import twixtools
from pygrappa import mdgrappa
from scipy.ndimage import binary_dilation, gaussian_filter
from sigpy.mri.app import EspiritCalib
from twixtools.recon_helpers import perform_regrid, remove_oversampling

from .data_io import calculate_prewhitening


NTHREADS = int(os.environ.get("OMP_NUM_THREADS", os.cpu_count() or 1))
KERNEL   = (5, 5)                                   # GRAPPA kernel (kx, ky): 5 readout points x 2 source lines (R = 2)


def fftc(x: np.ndarray, axis) -> np.ndarray:
    """Centred orthonormal FFT (k-space centre in the middle of the array)."""
    return sfft.fftshift(sfft.fftn(sfft.ifftshift(x, axes=axis), axes=axis, norm="ortho", workers=NTHREADS), axes=axis)


def ifftc(x: np.ndarray, axis) -> np.ndarray:
    return sfft.fftshift(sfft.ifftn(sfft.ifftshift(x, axes=axis), axes=axis, norm="ortho", workers=NTHREADS), axes=axis)


# ----------------------------------------------------------------------------------------------------------
# Odd/even phase correction from the navigators

def navigator_phase(nav: np.ndarray, pol: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Offset and slope (rad/pixel) of the phase of negative- relative to positive-polarity readouts.

    nav : (..., n_nav, channels, nx) navigator profiles (no phase encoding); pol (n_nav,) their polarity.
    Averaging the outer positive navigators cancels off-resonance evolution between them; the slope comes
    from the lag-1 autocorrelation (robust to phase wraps), the offset from the slope-corrected sum.
    """
    pos = nav[..., pol > 0, :, :].mean(axis=-3)
    neg = nav[..., pol < 0, :, :].mean(axis=-3)
    z   = np.sum(np.conj(pos) * neg, axis=-2)
    b   = np.angle(np.sum(np.conj(z[..., :-1]) * z[..., 1:], axis=-1))
    a   = np.angle(np.sum(z * np.exp(-1j * b[..., None] * (np.arange(z.shape[-1]) - z.shape[-1] // 2)), axis=-1))
    return a, b


def phase_map(a: np.ndarray, b: np.ndarray, nx: int) -> np.ndarray:
    """a + b x over centred pixels: (..., nx)."""
    return a[..., None] + b[..., None] * (np.arange(nx) - nx // 2)


def correct_lines(k: np.ndarray, pol: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """Bring positive and negative lines halfway onto each other.

    k (..., lines, channels, kx); pol (lines,); phase (..., nx): phase of negative relative to positive lines, in x.
    """
    h = ifftc(k, axis=-1) * np.exp(0.5j * pol[:, None, None] * phase[..., None, None, :]).astype(np.complex64)
    return fftc(h, axis=-1).astype(np.complex64)


def navigator_frequency(nav: np.ndarray, pol: np.ndarray, es: float) -> np.ndarray:
    """Off-resonance frequency (Hz) from the phase gained between the first and last positive navigators.

    nav : (..., n_nav, channels, nx) navigator profiles; pol (n_nav,) their polarity; es: echo spacing (s).
    Same-polarity navigators share their readout timing, so only the off-resonance changes the phase between them.
    """
    pos = np.nonzero(pol > 0)[0]
    z   = np.sum(np.conj(nav[..., pos[0], :, :]) * nav[..., pos[-1], :, :], axis=(-2, -1))
    return np.angle(z) / (2 * np.pi * (pos[-1] - pos[0]) * es)


def drift_phase(dfreq: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Phase factor removing a frequency offset dfreq (Hz, (...)) from lines acquired at times t (s, (lines,)):
    measured as above, the offset adds the phase 2 pi dfreq t to every line; it is removed here."""
    return np.exp(-2j * np.pi * dfreq[..., None] * t).astype(np.complex64)


def _navigators(arr) -> tuple[dict, np.ndarray]:
    """Navigator profiles (n_nav, channels, nx) per (measurement, slice), regridded, without oversampling and
    reflected with twixtools; read from the block list since twixtools keeps one navigator per counter set."""
    navs, pol = {}, {}
    for mdb in arr.mdb_list:
        c       = mdb.mdh.Counter
        data    = mdb.data
        if arr.rs_traj is not None:
            data = perform_regrid(data, arr.rs_traj, mdb.mdh.ReadOutOffcentre)
        data, _ = remove_oversampling(data)
        p       = -1 if mdb.is_flag_set('REFLECT') else 1
        key     = (int(c.Rep), int(c.Sli))
        navs.setdefault(key, []).append((data[..., ::-1] if p < 0 else data).astype(np.complex64))
        pol.setdefault(key, []).append(p)
    return {k: ifftc(np.stack(v), axis=-1) for k, v in navs.items()}, np.array(next(iter(pol.values())), np.int8)


def _line_polarity(arr) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Acquired line numbers, their polarity (+1/-1) and their position in the echo train, from the first
    measurement; every echo train (slice, echo) must have the same line order and polarities."""
    trains = {}
    for mdb in arr.mdb_list:
        c = mdb.mdh.Counter
        if int(c.Rep) > 0:
            break
        trains.setdefault((int(c.Sli), int(c.Eco)), []).append((int(c.Lin), -1 if mdb.is_flag_set('REFLECT') else 1))
    seqs = list(trains.values())
    if any(s != seqs[0] for s in seqs):
        raise ValueError("echo trains differ in line order or polarity")
    order = {l: (p, j) for j, (l, p) in enumerate(seqs[0])}
    lins  = np.array(sorted(order))
    return lins, np.array([order[l][0] for l in lins], np.int8), np.array([order[l][1] for l in lins])


# ----------------------------------------------------------------------------------------------------------
# GRAPPA workers (pygrappa); weights set before the pool starts, shared by fork

_W = {}


def _grappa_job(args):
    s, e, k = args                                          # k (n, ky, c, kx): undersampled, zero-filled
    w, calib = _W[s, e]
    out = [mdgrappa(np.ascontiguousarray(x.transpose(2, 0, 1)), calib, kernel_size=KERNEL, coil_axis=-1, weights=w)
           for x in k]
    return np.stack(out).transpose(0, 2, 3, 1).astype(np.complex64)


# ----------------------------------------------------------------------------------------------------------
# Orientation, output, quality numbers

def match_orientation(ours: np.ndarray, ref: np.ndarray) -> tuple[tuple, float, float]:
    """Transpose/flips mapping `ours` (nz, ny, nx) onto the scanner volume `ref` (X, Y, Z), by correlation."""
    scores = []
    for tr in (False, True):
        v = np.moveaxis(ours, 0, -1)
        v = v if tr else v.transpose(1, 0, 2)
        if v.shape != ref.shape:
            continue
        for fx in (False, True):
            for fy in (False, True):
                for fz in (False, True):
                    w = v[::-1 if fx else 1, ::-1 if fy else 1, ::-1 if fz else 1]
                    scores.append((np.corrcoef(w.ravel(), ref.ravel())[0, 1], (tr, fx, fy, fz)))
    scores.sort(key=lambda s: -s[0])
    return scores[0][1], float(scores[0][0]), float(scores[1][0])


def orient(vol: np.ndarray, how: tuple) -> np.ndarray:
    """Apply match_orientation's mapping and an integer in-plane shift: (nz, ny, nx, ...) -> (X, Y, Z, ...)."""
    tr, fx, fy, fz = how[:4]
    v = np.moveaxis(vol, 0, 2)
    v = v if tr else np.swapaxes(v, 0, 1)
    v = v[::-1 if fx else 1, ::-1 if fy else 1, ::-1 if fz else 1]
    return np.ascontiguousarray(np.roll(v, how[4], axis=(0, 1)) if len(how) > 4 else v)


def _save(data: np.ndarray, ref_img, voxel: np.ndarray, path: str) -> None:
    if ref_img is not None:
        hdr = ref_img.header.copy()
        hdr.set_data_dtype(np.float32)
        img = nib.Nifti1Image(data.astype(np.float32), ref_img.affine, hdr)
        img.header.set_slope_inter(1.0, 0.0)
    else:
        img = nib.Nifti1Image(data.astype(np.float32), np.diag([*voxel, 1.0]))
    nib.save(img, path)


def _head(mag: np.ndarray) -> np.ndarray:
    return mag > 0.25 * np.percentile(mag, 99)


def _ghost_excess(mag: np.ndarray, ax: int) -> float:
    """N/2 ghost (with GRAPPA R = 2 also the residual aliasing, at the same place): mean signal where the head
    lands when shifted by half the field of view, minus the rest of the background, over the mean in the head."""
    head    = _head(mag)
    near    = binary_dilation(head, iterations=3)
    shifted = np.roll(head, mag.shape[ax] // 2, axis=ax)
    ghost   = shifted & ~near
    ctrl    = ~near & ~binary_dilation(shifted, iterations=3)
    if not ghost.any() or not ctrl.any():
        return float('nan')
    return float((mag[ghost].mean() - mag[ctrl].mean()) / mag[head].mean())


def _corr_highpass(a: np.ndarray, b: np.ndarray, sigma: float = 4.0) -> float:
    """Correlation in the head of two (X, Y, Z) images each divided by its in-plane smoothed version: insensitive
    to a smooth intensity bias (e.g. prescan normalize), sensitive to geometry."""
    head    = _head(a) & _head(b)
    hp      = [m / (gaussian_filter(m, (sigma, sigma, 0)) + 1e-6 * m.max()) for m in (a, b)]
    return float(np.corrcoef(hp[0][head], hp[1][head])[0, 1])


def _tsnr(series: np.ndarray) -> float:
    """Median temporal signal-to-noise ratio in the head; series (..., T), linear drift removed."""
    t       = np.arange(series.shape[-1]) - (series.shape[-1] - 1) / 2
    m       = series.mean(-1)
    res     = series - m[..., None] - (series * t).sum(-1, keepdims=True) / (t ** 2).sum() * t
    sd      = np.sqrt((res ** 2).mean(-1))
    head    = _head(m)
    return float(np.median(m[head] / sd[head]))


def _windows(n: int, w: int = 40) -> list[tuple[int, int]]:
    """Start, middle and end windows of w measurements."""
    mid = max(0, (n - w) // 2)
    return [(0, min(w, n)), (mid, min(n, mid + w)), (max(0, n - w), n)]


def _pe_shift(a: np.ndarray, b: np.ndarray, axis: int, span: float = 1.5, step: float = 0.1) -> float:
    """Sub-pixel shift along `axis` (phase encoding) bringing `a` onto `b`, by high-pass correlation."""
    f       = sfft.fftfreq(a.shape[axis]).reshape([-1 if i == axis else 1 for i in range(a.ndim)])
    A       = sfft.fft(a, axis=axis)
    return float(max((_corr_highpass(np.real(sfft.ifft(A * np.exp(-2j * np.pi * f * d), axis=axis)), b), d)
                     for d in np.arange(-span, span + step / 2, step))[1])


def quality(out_dir: str, stem: str, ref_nifti: str | None = None, echoes: int = 2) -> dict:
    """Quality numbers of the written magnitude images, and the same numbers on the scanner images:
    N/2 ghost excess; tSNR in the head over the whole run and averaged over 40-measurement windows (their
    difference shows slow instabilities); high-pass correlation with the scanner image (geometry) and the
    sub-pixel phase-encoding shift to it at the start, middle and end of the run (geometric drift)."""
    qc, axis = {}, 1
    side = ref_nifti.replace(".nii", ".json") if ref_nifti else None
    if side and os.path.exists(side):
        with open(side) as f:
            axis = "ijk".index(json.load(f)["PhaseEncodingDirection"][0])
    for e in range(1, echoes + 1):
        mag = np.asarray(nib.load(os.path.join(out_dir, f"{stem}_e{e}_mag.nii")).dataobj, np.float32)
        win = _windows(mag.shape[-1])
        long_run = mag.shape[-1] >= 80
        qc[f"e{e}_ghost_excess"] = round(_ghost_excess(mag.mean(-1), axis), 4)
        if mag.shape[-1] >= 10:
            qc[f"e{e}_tsnr_head"] = round(_tsnr(mag), 2)
        if long_run:
            qc[f"e{e}_tsnr_head_win40"] = round(float(np.mean([_tsnr(mag[..., w0:w1]) for w0, w1 in win])), 2)
        ref_e = ref_nifti.replace("_e1.nii", f"_e{e}.nii") if ref_nifti else None
        if ref_e and os.path.exists(ref_e):
            sc  = np.asarray(nib.load(ref_e).dataobj[..., :mag.shape[-1]], np.float32)
            qc[f"e{e}_corr_highpass_with_scanner"] = round(_corr_highpass(mag.mean(-1), sc.mean(-1)), 4)
            if long_run:
                qc[f"e{e}_pe_shift_to_scanner_start_mid_end"] = [
                    round(_pe_shift(mag[..., w0:w1].mean(-1), sc[..., w0:w1].mean(-1), axis), 2) for w0, w1 in win]
            qc[f"scanner_e{e}_ghost_excess"] = round(_ghost_excess(sc.mean(-1), axis), 4)
            if mag.shape[-1] >= 10:
                qc[f"scanner_e{e}_tsnr_head"] = round(_tsnr(sc), 2)
            if long_run:
                qc[f"scanner_e{e}_tsnr_head_win40"] = round(float(np.mean([_tsnr(sc[..., w0:w1]) for w0, w1 in win])), 2)
    return qc


def write_json(qc: dict, path: str) -> None:
    with open(path, "w") as f:
        json.dump(qc, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


# ----------------------------------------------------------------------------------------------------------
# Pipeline

def recon_epi2d(dat_path: str, out_dir: str, ref_nifti: str | None = None, max_reps: int | None = None,
                n_calib: int = 10, chunk: int = 32, workers: int = 16, lamda: float = 0.2,
                stem: str | None = None, drift: bool = True, spin_echoes: tuple = ()) -> dict:
    """Reconstruct magnitude and phase NIfTI files of every echo of a 2D EPI twix file.

    dat_path : Siemens .dat (VD/VE)
    out_dir  : output folder: <stem>_e<k>_mag.nii, <stem>_e<k>_ph.nii (radians), <stem>_recon.json,
               <stem>_navfreq.tsv (navigator frequency, Hz relative to the first n_calib measurements; one row per
               measurement, one column per slice of the NIfTI)
    ref_nifti: scanner NIfTI of the first echo of the same run: orientation, pixel grid and header come from it
    max_reps : stop after this many measurements (quick test)
    n_calib  : first measurements averaged for the ESPIRiT coil maps; also the reference of the frequency drift
    chunk    : measurements read from the file at once
    workers  : processes running pygrappa
    lamda    : GRAPPA Tikhonov regularization (pygrappa); 0.2 matched the scanner tSNR and N/2 ghost on run 014
    drift    : remove the B0 frequency drift measured on the navigators (what the scanner does when the protocol
               has IsFreqCorrection); the image shift along phase encoding and the phase gained by each echo
    spin_echoes: echoes (0-based) that are spin echoes: the drift phase is refocused at their centre
    """
    t0      = time.time()
    stem    = stem or os.path.splitext(os.path.basename(dat_path))[0]
    os.makedirs(out_dir, exist_ok=True)
    twix    = twixtools.map_twix(dat_path, verbose=False)
    scan    = twix[-1]
    yaps    = scan['hdr']['MeasYaps']
    nx, ny  = int(yaps['sKSpace']['lBaseResolution']), int(yaps['sKSpace']['lPhaseEncodingLines'])
    R       = int(yaps.get('sPat', {}).get('lAccelFactPE', 1) or 1)
    sl0     = yaps['sSliceArray']['asSlice'][0]
    for key in ('image', 'refscan'):
        scan[key].flags['regrid'] = True
        scan[key].flags['remove_os'] = True
        scan[key].flags['squeeze_singletons'] = True
    im, ref = scan['image'], scan['refscan']
    nc      = im.size['Cha']
    nrep    = int(im.size['Rep'] if max_reps is None else min(max_reps, im.size['Rep']))
    logging.info(f"{stem}: {nx}x{ny}, GRAPPA {R}, {nrep} measurements, indexed at {time.time() - t0:.0f} s")

    # noise prewhitening from the noise adjust scan (first measurement of the multi-raid file)
    W = np.eye(nc, dtype=np.complex64)
    if len(twix) > 1 and 'noise' in twix[0]:
        noise = np.concatenate([m.data for m in twix[0]['noise'].mdb_list], axis=-1)      # (channels, samples)
        if noise.shape[0] == nc:
            W = calculate_prewhitening(noise).astype(np.complex64)
        else:
            logging.warning("noise adjust scan has another channel count: no prewhitening")
    whiten = lambda k: np.einsum('ab,...bx->...ax', W, k, optimize=True).astype(np.complex64)

    # acquired lines, their polarity and k-space rows (the centre line goes to row ny // 2)
    lins, pol, train = _line_polarity(im)
    centre  = int(im.mdb_list[0].mdh.CenterLin)
    rows    = lins + ny // 2 - centre
    navs, npol = _navigators(scan['phasecorr'])
    rnav, rnpol = _navigators(scan['ref_pc'])

    # reference scan: navigator correction (navigators come with the first echo only: used for every echo)
    rl, rpol, _ = _line_polarity(ref)
    acs     = whiten(ref[:])[:, :, rl]                                                    # (E, S, lines, c, kx)
    E, S    = acs.shape[:2]
    for s in range(S):
        a, b = navigator_phase(whiten(rnav[0, s]), rnpol)
        acs[:, s] = correct_lines(acs[:, s], rpol, phase_map(a, b, nx))

    # B0 frequency drift, per slice and measurement, relative to the first n_calib measurements (those of the coil
    # maps, acquired just after the reference scan); each line loses the phase it gained since the excitation
    # (gradient echoes) or since the echo centre (spin echoes, where the earlier phase is refocused)
    meas    = scan['hdr']['Meas']
    es      = 1e-6 * sum(float(np.atleast_1d(meas[k])[0])
                          for k in ('alRegridRampupTime', 'alRegridFlattopTime', 'alRegridRampdownTime'))
    freq    = np.array([[navigator_frequency(whiten(navs[r, s]), npol, es) for s in range(S)] for r in range(nrep)])
    f0      = np.median(freq[:n_calib], axis=0)
    rel     = freq - f0                                                                  # (T, S) Hz
    te      = 1e-6 * np.array([float(t) for t in yaps['alTE'][:E]])
    t_line  = np.stack([(train - train[lins == centre][0]) * es + (0.0 if e in spin_echoes else te[e])
                        for e in range(E)])                                               # (E, lines) s
    bw_pe   = R / (es * ny)                                                              # Hz per pixel along PE
    acs_off = np.array([navigator_frequency(whiten(rnav[0, s]), rnpol, es) for s in range(S)]) - f0
    qc      = dict(drift_correction=bool(drift), spin_echoes=[e + 1 for e in spin_echoes],
                   freq_rel_hz_range=[round(float(rel.mean(1).min()), 2), round(float(rel.mean(1).max()), 2)],
                   freq_rel_px_range=[round(float(rel.mean(1).min() / bw_pe), 3), round(float(rel.mean(1).max() / bw_pe), 3)],
                   freq_fast_sd_hz=round(float(np.diff(rel, axis=0).std(0).mean() / np.sqrt(2)), 2),
                   refscan_freq_offset_hz=round(float(acs_off.mean()), 2), pe_hz_per_pixel=round(bw_pe, 2))
    logging.info(f"navigator frequency {qc['freq_rel_hz_range']} Hz relative to the first {n_calib} measurements "
                 f"({qc['freq_rel_px_range']} pixels along phase encoding); drift correction {'on' if drift else 'off'}")

    # GRAPPA weights per slice and echo (pygrappa), on the sampling pattern of the measurements
    pattern = np.zeros((nx, ny, nc), np.complex64)
    pattern[:, rows] = 1
    for s in range(S):
        for e in range(E):
            calib       = np.ascontiguousarray(acs[e, s].transpose(2, 0, 1))              # (kx, ky, c)
            _, w        = mdgrappa(pattern, calib, kernel_size=KERNEL, coil_axis=-1, lamda=lamda, ret_weights=True)
            _W[s, e]    = (w, calib)
    logging.info(f"GRAPPA weights ready at {time.time() - t0:.0f} s")

    # measurements by chunks: read (twixtools), whiten, navigator correction, GRAPPA (pygrappa, in parallel)
    kfull   = np.zeros((nrep, E, S, ny, nc, nx), np.complex64)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for r0 in range(0, nrep, chunk):
            r1  = min(nrep, r0 + chunk)
            k   = whiten(im[r0:r1])[:, :, :, lins]                                       # (n, E, S, lines, c, kx)
            for s in range(S):
                a, b = navigator_phase(whiten(np.stack([navs[r, s] for r in range(r0, r1)])), npol)
                k[:, :, s] = correct_lines(k[:, :, s], pol, phase_map(a, b, nx)[:, None, :])
                if drift:
                    k[:, :, s] *= drift_phase(rel[r0:r1, s, None], t_line)[..., None, None]
            kz  =np.zeros((r1 - r0, E, S, ny, nc, nx), np.complex64)
            kz[:, :, :, rows] = k
            idx  = [(s, e, i) for s in range(S) for e in range(E) for i in range(0, r1 - r0, 4)]
            for (s, e, i), out in zip(idx, pool.map(_grappa_job, [(s, e, kz[i:i + 4, e, s]) for s, e, i in idx])):
                kfull[r0 + i: r0 + i + len(out), e, s] = out
            logging.info(f"{r1} measurements at {time.time() - t0:.0f} s")

    # coil combination: ESPIRiT maps (sigpy) from the mean k-space of the first measurements, first echo
    maps    = np.stack([EspiritCalib(kfull[:n_calib, 0, s].mean(0).transpose(1, 0, 2), crop=0,
                                     show_pbar=False).run() for s in range(S)])           # (S, c, y, x)
    maps    = np.ascontiguousarray(maps.transpose(0, 2, 1, 3)).astype(np.complex64)      # (S, y, c, x)
    norm    = np.maximum(np.sum(np.abs(maps) ** 2, axis=2), 1e-12)
    data    = np.empty((nrep, E, S, ny, nx), np.complex64)
    for r0 in range(0, nrep, chunk):
        coil = ifftc(kfull[r0:r0 + chunk], axis=(-3, -1))                                # (n, E, S, y, c, x)
        data[r0:r0 + chunk] = np.einsum('syax,tesyax->tesyx', maps.conj(), coil, optimize=True) / norm
    del kfull

    # slices in space: position along the slice normal
    pos, nrm = {}, sl0.get('sNormal', {})
    for m in im.mdb_list:
        p = m.mdh.SliceData.SlicePos
        pos.setdefault(int(m.mdh.Counter.Sli), nrm.get('dSag', 0.0) * p.Sag + nrm.get('dCor', 0.0) * p.Cor
                       + nrm.get('dTra', 0.0) * p.Tra)
        if len(pos) == S:
            break
    order   = np.argsort([pos[s] for s in sorted(pos)])
    data    = data[:, :, order]
    logging.info(f"{nrep} measurements reconstructed at {time.time() - t0:.0f} s")

    # orientation, pixel grid and header from the scanner NIfTI
    ref_img, how = None, (False, False, False, False)
    if ref_nifti:
        ref_img = nib.load(ref_nifti)
        nt      = min(nrep, ref_img.shape[3])
        ref_mean = np.asarray(ref_img.dataobj[..., :nt], np.float32).mean(-1)
        ours    = np.abs(data[:nt, 0]).mean(0)
        how, best, second = match_orientation(ours, ref_mean)
        # reversing an even-length axis about the array centre or about the k-space centre differs by one pixel
        hp, dx, dy = max((_corr_highpass(np.roll(orient(ours, how), (dx, dy), axis=(0, 1)), ref_mean), dx, dy)
                         for dx in (-1, 0, 1) for dy in (-1, 0, 1))
        how     = how + ((dx, dy),)
        qc.update(orientation=[bool(v) for v in how[:4]], shift_px=[dx, dy], corr_with_scanner=round(best, 4),
                  corr_next_best=round(second, 4))
        logging.info(f"orientation {how}: correlation {best:.3f} (next {second:.3f}), high-pass {hp:.3f}")
    else:
        logging.warning("no scanner NIfTI given: orientation and affine are not set")
    voxel   = np.array([sl0['dReadoutFOV'] / nx, sl0['dPhaseFOV'] / ny, sl0['dThickness']])

    for e in range(E):
        vol     = orient(np.moveaxis(data[:, e], 0, -1), how)                             # (X, Y, Z, T)
        _save(np.abs(vol), ref_img, voxel, os.path.join(out_dir, f"{stem}_e{e + 1}_mag.nii"))
        _save(np.angle(vol), ref_img, voxel, os.path.join(out_dir, f"{stem}_e{e + 1}_ph.nii"))
    del data
    z_order = order[::-1] if how[3] else order                                           # chronological slice of each z
    np.savetxt(os.path.join(out_dir, f"{stem}_navfreq.tsv"), rel[:, z_order], fmt="%.3f", delimiter="\t",
               header="\t".join(f"z{z}" for z in range(S)), comments="")
    qc.update(quality(out_dir, stem, ref_nifti, E))

    qc.update(dat=os.path.basename(dat_path), n_measurements=nrep, matrix=[nx, ny], grappa=R, lamda=lamda,
              kernel=list(KERNEL), n_calib=n_calib, echo_spacing_ms=round(es * 1e3, 3),
              seconds=round(time.time() - t0, 1))
    write_json(qc, os.path.join(out_dir, stem + "_recon.json"))
    return qc
