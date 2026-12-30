## residual.py
import os
import csv
import logging
import numpy as np
from scipy import signal
from scipy.spatial.transform import Rotation as R

from .mtypes import DatBasics


MAX_GAP_MS  = 150.  ## largest gap between two valid frames that is still interpolated without being counted
MIN_VALID   = 0.8   ## smallest fraction of readouts with a valid pose

## (partition, phase, -readout): axes used by correct_kspace_and_save, from the image axes (readout, phase, partition)
GRID_AXES   = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])

TRAJ_HEADER = ['line', 'partition', 'average', 'copy', 'tr', 'echo', 'time_ms', 'valid'] + \
              [f'm{i}{j}' for i in range(3) for j in range(4)]

"""
Conventions
-----------
M(f)    : tracker matrix of frame f in scanner device coordinates. It brings the head from its CURRENT position back to
          the tracker reference position. The scanner log is L(f) = N inv(M(ref)) M(f), where N is the device to slab
          transform: the matrix acts first on current device coordinates.
P(f)    : inv(M(ref)) M(f), current -> position at the reference frame of the sequence.
C(t)    : P(t) inv(P(applied)), position in the moving FOV -> position it would have without residual motion.
Signal  : S(k) = int rho(u) exp(-2 i pi k.u) du, with k and u along the image axes given by the header (rps_to_xyz).
Hence   : S0(Rc k) = S(k) exp(-2 i pi (Rc k).tc),  Rc and tc being the rotation and translation of C(t).
All matrices of a trajectory are C(t), in mm, axes (readout, phase, partition), origin at the centre of the FOV.
"""


def _numeric_rows(path: str) -> list:
    """ Rows of a text file that begin with a number """
    rows = []
    with open(path) as f:
        for line in f:
            tmp = line.split()
            try:
                float(tmp[0])
            except (IndexError, ValueError):
                continue
            rows.append(tmp)
    return rows


def _find_one(suffix: str, *folders: str) -> str:
    found = sorted({os.path.realpath(os.path.join(d, k)): os.path.join(d, k)
                    for d in folders if d for k in os.listdir(d) if k.endswith(suffix)}.values())
    if len(found) != 1:
        raise ValueError(f"One *{suffix} file is needed, {len(found)} found !")
    return found[0]


def read_tracker(tcl_dir: str) -> dict:
    """ Read the tracker files. Times are the camera times, in ms.

    return  : frame, cam (ms), M (n, 4, 4) in scanner device coordinates (nan if no pose), valid (pose present and not frozen)
    """
    tim     = _numeric_rows(_find_one('_TIM.tst', tcl_dir))
    poa     = np.array(_numeric_rows(_find_one('_POA.tsp', tcl_dir)), dtype=np.float64)

    with open(_find_one('_ALN.tsa', tcl_dir)) as f:
        txt = f.read().splitlines()
    first   = next(i for i, line in enumerate(txt) if 'A_tcs2dcs' in line) + 1
    align   = np.array([line.split() for line in txt[first:first+4]], dtype=np.float64)

    frame   = np.array([k[0] for k in tim], np.int64)
    cam     = np.array([k[1] for k in tim], np.float64)

    M       = np.full((len(frame), 4, 4), np.nan)
    _, i_tim, i_poa = np.intersect1d(frame, poa[:, 0].astype(np.int64), return_indices=True)
    M[i_tim] = align @ poa[i_poa, 1:17].reshape(-1, 4, 4) @ np.linalg.inv(align)

    has     = ~np.isnan(M[:, 0, 0])
    frozen  = np.zeros(len(frame), bool)
    frozen[1:] = has[1:] & np.all(M[1:] == M[:-1], axis=(1, 2))

    logging.info(f"Tracker: {len(frame)} frames, {np.count_nonzero(~has)} without pose, {np.count_nonzero(frozen)} frozen.")

    return {'frame': frame, 'cam': cam, 'M': M, 'valid': has & ~frozen}


def read_motion_log(path: str) -> tuple[np.ndarray, np.ndarray]:
    """ Log of the prospective correction: frame used and matrix applied for each update after the first one """
    tmp         = np.array(_numeric_rows(path), dtype=np.float64)
    if tmp.ndim != 2 or tmp.shape[1] != 14:
        raise ValueError("Unexpected format of the motion log file !")

    L           = np.tile(np.eye(4), (len(tmp), 1, 1))
    L[:, :3, :3] = tmp[:, 5:14].reshape(-1, 3, 3)
    L[:, :3, 3] = tmp[:, 2:5]

    return tmp[:, 0].astype(np.int64), L


def interp_poses(t_frames: np.ndarray, P: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ Linear (translation) and spherical (rotation) interpolation between frames

    return  : poses at times t, mask of the readouts between two frames at most MAX_GAP_MS apart
    """
    j       = np.searchsorted(t_frames, t, side='right')
    inside  = (t >= t_frames[0]) & (t <= t_frames[-1])
    j       = np.clip(j, 1, len(t_frames)-1)
    gap     = t_frames[j] - t_frames[j-1]
    w       = np.clip((t - t_frames[j-1])/gap, 0, 1)

    r0, r1  = R.from_matrix(P[j-1, :3, :3]), R.from_matrix(P[j, :3, :3])
    out     = np.tile(np.eye(4), (len(t), 1, 1))
    out[:, :3, :3]  = (r0*R.from_rotvec((r0.inv()*r1).as_rotvec()*w[:, None])).as_matrix()
    out[:, :3, 3]   = (1-w)[:, None]*P[j-1, :3, 3] + w[:, None]*P[j, :3, 3]

    return out, inside & (gap <= MAX_GAP_MS)


def lowpass_poses(t: np.ndarray, P: np.ndarray, fc: float) -> tuple[np.ndarray, np.ndarray]:
    """ Zero phase low pass (Butterworth, order 4) of the tracked poses on a regular 25 ms grid, fc in Hz """
    step    = 25.
    if not 0 < fc < 500/step:
        raise ValueError(f"Low pass cut-off must be between 0 and {500/step:g} Hz !")

    grid    = np.arange(t[0], t[-1], step)
    p6      = np.concatenate([P[:, :3, 3], R.from_matrix(P[:, :3, :3]).as_rotvec()], axis=1)
    p6      = np.stack([np.interp(grid, t, p6[:, i]) for i in range(6)], axis=1)
    p6      = signal.sosfiltfilt(signal.butter(4, fc, fs=1000/step, output='sos'), p6, axis=0)

    out             = np.tile(np.eye(4), (len(grid), 1, 1))
    out[:, :3, 3]   = p6[:, :3]
    out[:, :3, :3]  = R.from_rotvec(p6[:, 3:]).as_matrix()

    return grid, out


def update_of_readouts(tr: np.ndarray, echo: np.ndarray, n_updates: int) -> tuple[np.ndarray, int]:
    """ Index of the update that drives each readout. Update 0 is the reference frame, update j is row j-1 of the log """
    n_tr    = int(tr.max()) + 1
    if n_updates % n_tr != 0:
        raise ValueError(f"The log gives {n_updates} updates (first one included) for {n_tr} TRs: wrong log file ?")

    per_tr  = n_updates//n_tr
    step    = int(np.ceil((echo.max() + 1)/per_tr))

    return tr*per_tr + echo//step, per_tr


def residual_from_tracker(dat_basics    : DatBasics,
                          tracker       : dict,
                          log_frames    : np.ndarray,
                          log_L         : np.ndarray | None = None,
                          clock         : str = 'camera',
                          delay         : float = 0.,
                          lowpass       : float | None = None,
                          tcl_time      : np.ndarray | None = None) -> dict:
    """
    Residual motion of every readout (originals and reacquired copies): tracked pose relative to the pose applied by the scanner

    clock       : 'camera' - camera times, tied to the scanner clock by the freshest frame used by an update:
                             max over the updates of (camera time of the frame - time of the first readout it drives) = 0
                  'local'  - tcl_time (time of the tracker PC, ms) compared with the time stamps of the readouts, as in -tcl
    delay       : ms added to the time at which the head pose is read
    lowpass     : cut-off (Hz) applied on the tracked poses, the applied poses being known exactly
    """
    ro      = dat_basics.readouts
    if dat_basics.ref_cloud is None:
        raise ValueError("Reference frame of the sequence not found in the .dat file !")

    frame, M, valid = tracker['frame'], tracker['M'], tracker['valid']
    used    = np.concatenate([[dat_basics.ref_cloud], log_frames])
    pos     = np.searchsorted(frame, used)
    if np.any(pos >= len(frame)) or np.any(frame[np.minimum(pos, len(frame)-1)] != used):
        raise ValueError("Some frames of the log are not in the tracker time file !")
    if np.isnan(M[pos, 0, 0]).any():
        raise ValueError(f"{np.count_nonzero(np.isnan(M[pos, 0, 0]))} frames used by the scanner have no pose !")

    P       = np.linalg.inv(M[pos[0]]) @ M      ## current -> reference frame of the sequence
    upd, per_tr = update_of_readouts(ro['tr'], ro['echo'], len(used))
    P_app   = P[pos]

    ## Check that log and tracker describe the same poses
    if log_L is not None:
        N       = log_L @ np.linalg.inv(P_app[1:])
        spread  = np.abs(N[:, :3, 3] - np.median(N[:, :3, 3], axis=0)).max()
        logging.info(f"Log against tracker: {len(log_L)} updates, largest difference {spread:.4f} mm.")
        if spread > 0.1:
            logging.warning("Log and tracker poses differ by more than 0.1 mm: check the cross calibration file !")

    ## Time of the readouts on the clock of the frames
    if clock == 'camera':
        t_frames    = tracker['cam']
        first       = np.unique(upd, return_index=True)[1]
        offset      = np.max(t_frames[pos] - ro['pmu'][first])
        t           = ro['pmu'] + offset + delay
        age         = t[first] - t_frames[pos]
        logging.info(f"Camera clock: age of the frame used at the first readout, median {np.median(age[1:]):.1f} ms, "
                     f"max {np.max(age[1:]):.1f} ms (delay {delay:g} ms included).")
    elif clock == 'local':
        t_frames    = np.asarray(tcl_time, np.float64)
        t           = ro['ticks'] + delay
    else:
        raise ValueError("clock must be 'local' or 'camera' !")

    ok      = valid & (np.concatenate([[True], np.diff(t_frames) > 0]))
    if np.count_nonzero(ok) < 2:
        raise ValueError("Less than two valid frames in the tracker files !")

    if lowpass:
        grid, P_grid    = lowpass_poses(t_frames[ok], P[ok], lowpass)
        P_t             = interp_poses(grid, P_grid, t)[0]
        good            = interp_poses(t_frames[ok], P[ok], t)[1]
    else:
        P_t, good       = interp_poses(t_frames[ok], P[ok], t)

    logging.info(f"Residual: {np.count_nonzero(~good)} readouts of {len(good)} without two valid frames within "
                 f"{MAX_GAP_MS:g} ms (interpolated over the gap).")
    if np.mean(good) < MIN_VALID:
        raise ValueError(f"Only {100*np.mean(good):.0f} % of the readouts have a valid tracked pose "
                         f"({100*MIN_VALID:.0f} % needed): no residual correction possible !")

    C       = P_t @ np.linalg.inv(P_app[upd])

    ## Origin at the centre of the FOV, then image axes
    Rc      = C[:, :3, :3]
    tc      = C[:, :3, 3] + Rc @ dat_basics.centre_xyz - dat_basics.centre_xyz
    Q       = dat_basics.rps2xyz
    traj    = np.tile(np.eye(4), (len(C), 1, 1))
    traj[:, :3, :3] = Q.T @ Rc @ Q
    traj[:, :3, 3]  = tc @ Q

    return {'time': t, 'valid': good, 'matrix': traj}


def write_trajectory(path: str, dat_basics: DatBasics, traj: dict) -> None:
    """ One row per readout: counters, copy (0: original, n: nth reacquisition), time and matrix used """
    ro  = dat_basics.readouts
    with open(path, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(TRAJ_HEADER)
        for i in range(len(ro['cLin'])):
            writer.writerow([ro['line'][i], ro['partition'][i], ro['cAve'][i], ro['copy'][i], ro['tr'][i], ro['echo'][i],
                             f"{traj['time'][i]:.3f}", int(traj['valid'][i])] +
                            [repr(float(k)) for k in traj['matrix'][i, :3, :].ravel()])


def read_trajectory(path: str, dat_basics: DatBasics, match: str = 'line') -> dict:
    """
    Matrices from a file written by write_trajectory (or made by hand: sham, simulation)

    match   : 'line'  - same line, partition, average and copy
              'train' - same position in the same TR, for the motion of another scan. TRs missing in the file are taken again
                        from its beginning, echoes missing in a shorter TR take its last echo
    """
    ro      = dat_basics.readouts
    with open(path) as f:
        reader  = csv.reader(f)
        header  = next(reader)
        rows    = np.array([k for k in reader], dtype=np.float64)

    if [k for k in TRAJ_HEADER if k not in header]:
        raise ValueError(f"Trajectory file must have the columns {', '.join(TRAJ_HEADER)} !")
    col     = {k: rows[:, header.index(k)] for k in TRAJ_HEADER}

    if match == 'line':
        table   = {k: i for i, k in enumerate(zip(*[col[c].astype(int).tolist()
                                                    for c in ('line', 'partition', 'average', 'copy')]))}
        idx     = np.array([table.get(k, -1) for k in zip(*[np.asarray(ro[c]).astype(int).tolist()
                                                    for c in ('line', 'partition', 'cAve', 'copy')])])
        if np.any(idx < 0):
            missing = idx < 0
            logging.warning(f"{np.count_nonzero(missing)} readouts are not in the trajectory file "
                            f"({np.count_nonzero(missing & (ro['copy'] == 0))} originals).")
    elif match == 'train':
        f_tr    = col['tr'].astype(int)
        n_tr    = f_tr.max() + 1
        n_echo  = np.bincount(f_tr, minlength=n_tr)
        if np.any(n_echo == 0):
            raise ValueError("Some TRs are missing in the trajectory file !")
        order   = np.lexsort((col['echo'], f_tr))
        start   = np.concatenate([[0], np.cumsum(n_echo)[:-1]])
        tr      = ro['tr'] % n_tr
        n_wrap  = len(np.unique(ro['tr'][ro['tr'] >= n_tr]))
        if n_wrap:
            logging.warning(f"{n_wrap} TRs are not in the trajectory file: taken again from its beginning.")
        idx     = order[start[tr] + np.minimum(ro['echo'], n_echo[tr]-1)]
    else:
        raise ValueError("match must be 'line' or 'train' !")

    matrix  = np.tile(np.eye(4), (len(rows), 1, 1))
    matrix[:, :3, :] = np.stack([col[k] for k in TRAJ_HEADER[8:]], axis=1).reshape(-1, 3, 4)
    det     = np.linalg.det(matrix[:, :3, :3])
    if np.abs(det - 1).max() > 1e-3:
        raise ValueError("Some matrices of the trajectory file are not rotations !")

    return {'time': col['time_ms'][idx], 'valid': (col['valid'][idx] > 0) & (idx >= 0), 'matrix': matrix[idx], 'missing': idx < 0}


def grid_trajectory(dat_basics: DatBasics, traj: dict, reacq: bool) -> np.ndarray:
    """
    One matrix per line, partition and average, in the axes used by correct_kspace_and_save

    reacq   : False - originals only
              True  - the last copy of each readout replaces the original, with its own time and its own applied pose

    Acquired lines keep their own matrix. A line filled by GRAPPA takes the pose halfway between its two neighbours if they belong
    to the same TR, otherwise the one of the closest line (the lower one if equal), never a mix of two TRs.
    """
    ro              = dat_basics.readouts
    _, nLin, nPar   = dat_basics.rHrps
    keep            = np.arange(len(ro['cLin'])) if reacq else np.where(ro['copy'] == 0)[0]

    if traj.get('missing') is not None and np.any(traj['missing'][keep]):
        raise ValueError("The trajectory file does not cover all the readouts needed (see -traj_match) !")

    index   = np.full((nLin, nPar, dat_basics.nAve), -1, int)
    for i in keep:      ## readouts are in the order of acquisition: the last copy stays
        index[ro['cLin'][i], ro['cPar'][i], ro['cAve'][i]] = i

    M       = traj['matrix']
    out     = np.tile(np.eye(4), (nLin, nPar, dat_basics.nAve, 1, 1))
    half    = []        ## lines filled between two lines of the same TR: (line, partition, average, readout below, above, weight)
    n_near  = 0

    for iA in range(dat_basics.nAve):
        pars    = np.where((index[..., iA] >= 0).any(axis=0))[0]
        for iP in pars:
            lines   = np.where(index[:, iP, iA] >= 0)[0]
            src     = index[lines, iP, iA]
            out[lines, iP, iA] = M[src]

            up      = np.searchsorted(lines, np.arange(nLin))
            for iL in np.setdiff1d(np.arange(nLin), lines):
                if up[iL] in (0, len(lines)):       ## outside the acquired lines (no data there)
                    out[iL, iP, iA] = M[src[min(up[iL], len(lines)-1)]]
                    continue
                a, b    = src[up[iL]-1], src[up[iL]]
                da, db  = iL - lines[up[iL]-1], lines[up[iL]] - iL
                if ro['tr'][a] == ro['tr'][b]:
                    half.append((iL, iP, iA, a, b, da/(da+db)))
                else:
                    out[iL, iP, iA] = M[a] if da <= db else M[b]
                    n_near += 1

    if half:
        iL, iP, iA, a, b    = np.array([k[:5] for k in half]).T
        w                   = np.array([k[5] for k in half])[:, None]
        r0, r1              = R.from_matrix(M[a, :3, :3]), R.from_matrix(M[b, :3, :3])
        out[iL, iP, iA, :3, :3] = (r0*R.from_rotvec((r0.inv()*r1).as_rotvec()*w)).as_matrix()
        out[iL, iP, iA, :3, 3]  = (1-w)*M[a, :3, 3] + w*M[b, :3, 3]

    ## partitions without data
    for iA in range(dat_basics.nAve):
        pars    = np.where((index[..., iA] >= 0).any(axis=0))[0]
        for iP in np.setdiff1d(np.arange(nPar), pars):
            out[:, iP, iA] = out[:, pars[np.argmin(np.abs(pars - iP))], iA]

    logging.info(f"Residual on k-space {'with' if reacq else 'without'} reacquired TRs: {np.count_nonzero(index >= 0)} acquired lines, "
                 f"{np.count_nonzero(ro['copy'][index[index >= 0]] > 0)} from a reacquired copy, {len(half)} filled lines between two lines "
                 f"of the same TR, {n_near} next to a line of another TR.")

    grid                = np.zeros((nLin, nPar, dat_basics.nAve, 4, 4), np.float32)
    grid[..., :3, :3]   = GRID_AXES @ out[..., :3, :3] @ GRID_AXES.T
    grid[..., :3, 3]    = out[..., :3, 3] @ GRID_AXES.T
    grid[..., 3, 3]     = 1

    return grid


def prepare_residual_data(working_path  : str,
                          tcl_dir       : str | None,
                          dat_basics    : DatBasics,
                          versions      : tuple = ('noreacq',),
                          clock         : str = 'camera',
                          delay         : float = 0.,
                          lowpass       : float | None = None,
                          traj_file     : str | None = None,
                          traj_match    : str = 'line',
                          tag           : str = '') -> list:
    """
    Fill moco_sys with one array of matrices per version, and write the trajectory used

    versions    : 'noreacq' (originals only) and / or 'reacq' (reacquired copies in place of the originals)
    traj_file   : read the motion from this file instead of the tracker files

    return      : names of the variables added to moco_sys
    """
    name    = ('Traj' if traj_file else 'Residual') + (f'_{tag}' if tag else '')

    if traj_file:
        traj        = read_trajectory(traj_file, dat_basics, traj_match)
        logging.info("Motion read from a trajectory file.")
    else:
        tracker     = read_tracker(tcl_dir)
        frames, L   = read_motion_log(_find_one('_motion.log', working_path, tcl_dir))
        tcl_time    = local_time(tcl_dir) if clock == 'local' else None
        traj        = residual_from_tracker(dat_basics, tracker, frames, L, clock, delay, lowpass, tcl_time)

    shift   = np.linalg.norm(traj['matrix'][:, :3, 3], axis=1)
    angle   = np.degrees(R.from_matrix(traj['matrix'][:, :3, :3]).magnitude())
    logging.info(f"Residual at the centre of the FOV: median {np.median(shift):.3f} mm and {np.median(angle):.3f} degrees, "
                 f"max {shift.max():.3f} mm and {angle.max():.3f} degrees.")

    out_traj    = os.path.join(working_path, f"{name}_trajectory.csv")
    if traj_file and os.path.exists(out_traj) and os.path.samefile(traj_file, out_traj):
        raise ValueError("The trajectory file would be overwritten: choose another -tag !")

    var_names   = []
    for version in versions:
        dat_basics.moco_sys[f'{name}_{version}'] = grid_trajectory(dat_basics, traj, reacq=(version == 'reacq'))
        var_names.append(f'{name}_{version}')

    write_trajectory(out_traj, dat_basics, traj)

    return var_names


def local_time(tcl_dir: str) -> np.ndarray:
    """ Time of the tracker PC in ms, with the 20 ms taken off as in prepare_tcl_data """
    tmp = [k[2].split(':') for k in _numeric_rows(_find_one('_TIM.tst', tcl_dir))]
    return np.array([(int(h)*60 + int(m))*60e3 + float(s)*1e3 for h, m, s in tmp]) - 20
