"""
Numerical phantom for the tests: ellipsoids whose kspace is known analytically, seen by coils fixed in the scanner while the
head and the FOV move. Nothing here uses the gridding of the library.

A device point p is at the head position P(t) p (head brought back to its reference position), and at the image position
u = Q' (P(applied) p - centre). One sample is the integral over p of sens(p) rho(P(t) p) exp(-2 i pi k.u).
"""
import os
import numpy as np
from scipy.spatial.transform import Rotation as R

from mocokit.mtypes import DatBasics
from mocokit.data_io import count_copies

## centre (fraction of the FOV), half axes (fraction of the FOV), rotation vector (degrees), intensity
ELLIPSOIDS = [((0.00, 0.00, 0.00),   (0.36, 0.42, 0.40),  (0, 0, 0),     1.0),
              ((0.02, -0.01, 0.01),  (0.32, 0.375, 0.36), (0, 0, 5),    -0.5),
              ((-0.13, 0.05, 0.05),  (0.06, 0.16, 0.10),  (10, 0, 20),   0.5),
              ((0.14, 0.02, 0.09),   (0.05, 0.12, 0.13),  (0, 15, -15),  0.7),
              ((0.03, 0.22, -0.12),  (0.09, 0.05, 0.05),  (0, 0, 40),    0.6),
              ((-0.08, -0.22, 0.14), (0.04, 0.06, 0.03),  (30, 0, 0),    0.9),
              ((0.17, -0.18, -0.15), (0.03, 0.03, 0.05),  (0, 0, 0),     0.8)]


def pose(t=(0, 0, 0), r=(0, 0, 0)) -> np.ndarray:
    """ Matrices from translations (mm) and rotation vectors (degrees), any number of them """
    t, r    = np.broadcast_arrays(np.atleast_2d(np.asarray(t, float)), np.atleast_2d(np.asarray(r, float)))
    M       = np.tile(np.eye(4), (len(t), 1, 1))
    M[:, :3, 3]     = t
    M[:, :3, :3]    = R.from_rotvec(np.radians(r)).as_matrix()
    return M


def ellipsoid(x: np.ndarray) -> np.ndarray:
    """ Fourier transform of a unit ball divided by its volume, x = 2 pi |k| """
    small   = x < 1e-2
    y       = np.where(small, 1., x)
    return np.where(small, 1 - x**2/10, 3*(np.sin(y) - y*np.cos(y))/y**3)


class Phantom:
    def __init__(self, N=(48, 44, 40), vox=(4., 4., 4.), n_coils=6, Q=np.eye(3), centre=(3., -8., 12.), seed=1):
        self.N, self.vox    = np.array(N), np.array(vox, float)
        self.fov            = self.N*self.vox
        self.Q, self.centre = np.asarray(Q, float), np.array(centre, float)
        rng                 = np.random.default_rng(seed)

        ## smooth sensitivities: a few low frequencies, exact in kspace
        q           = np.array([(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)], float)
        self.q      = q*0.6/self.fov @ self.Q.T
        self.weight = (rng.normal(size=(n_coils, len(q))) + 1j*rng.normal(size=(n_coils, len(q))))*np.array([1.] + [0.6]*6)

    def signal(self, k: np.ndarray, P: np.ndarray, P_app: np.ndarray) -> np.ndarray:
        """ k: (n, nx, 3) in 1/mm along the image axes, P and P_app (n, 4, 4) - return (n, coils, nx) """
        inv     = np.linalg.inv(P)
        E       = P_app @ inv
        kd      = k @ self.Q.T
        out     = np.zeros((len(k), self.weight.shape[0], k.shape[1]), np.complex64)
        base    = np.einsum('nxi,ni->nx', kd, E[:, :3, 3] - self.centre)
        rot     = np.einsum('nxi,nij->nxj', kd, E[:, :3, :3])

        for iq, q in enumerate(self.q):
            kap     = rot - (inv[:, :3, :3].transpose(0, 2, 1) @ q)[:, None, :]
            tmp     = np.zeros(kap.shape[:2], complex)
            for c, a, r, amp in ELLIPSOIDS:
                O       = self.Q @ R.from_rotvec(np.radians(r)).as_matrix()
                half    = np.array(a)*self.fov
                y       = self.centre + self.Q @ (np.array(c)*self.fov)
                tmp    += amp*np.prod(half)*ellipsoid(2*np.pi*np.linalg.norm((kap @ O)*half, axis=-1))*np.exp(-2j*np.pi*(kap @ y))
            tmp    *= np.exp(-2j*np.pi*(base - ((inv[:, :3, 3] - self.centre) @ q)[:, None]))
            out    += (self.weight[:, iq][None, :, None]*tmp[:, None, :]).astype(np.complex64)
        return out/np.prod(self.fov)*500


def order(N=(48, 44, 40), acc=2, n_acs=12, pf=0.75, par_per_tr=2, reacq=(), averaged=()):
    """ Order of the readouts as in the SPACE protocol: all lines of a few adjacent partitions in one TR, line increasing with echo.
    reacq: TRs acquired again at the end. averaged: range of partitions acquired twice """
    c       = N[1]//2 - 1
    lines   = [i for i in range(1, N[1]-1) if (i - 1) % acc == 0 or abs(i - c) <= n_acs//2]
    n_par   = int(round(N[2]*pf))
    trs     = []
    for p in range(0, n_par, par_per_tr):
        block   = [(i, j, 0) for i in lines for j in range(p, min(p+par_per_tr, n_par))]
        trs.append(block)
        if p in averaged:
            trs.append([(i, j, 1) for i, j, _ in block])
    n_nom   = len(trs)
    trs    += [trs[i] for i in reacq]
    tab     = np.array([(*k, i, e) for i, block in enumerate(trs) for e, k in enumerate(block)])
    return dict(zip(('lin', 'par', 'ave', 'tr', 'echo'), tab.T)), n_nom


def times(o, tr_ms=3200., esp_ms=4.37, t0=50000.):
    return t0 + o['tr']*tr_ms + o['echo']*esp_ms


def make_dat(ph: Phantom, o: dict, n_nom: int, P: np.ndarray, P_app: np.ndarray, t: np.ndarray, acc=2, n_acs=12, pf=0.75,
             center=None, noise=0., seed=0) -> DatBasics:
    """ DatBasics as given by load_dat_basics, reacquired copies replacing the originals in nomoco_ksp """
    N       = ph.N
    center  = np.array([N[0]//2, N[1]//2 - 1, N[2]//2 - 1]) if center is None else np.array(center)
    k       = np.zeros((len(o['lin']), N[0], 3))
    k[..., 0]   = (np.arange(N[0]) - center[0])/ph.fov[0]
    k[..., 1]   = ((o['lin'] - center[1])/ph.fov[1])[:, None]
    k[..., 2]   = ((o['par'] - center[2])/ph.fov[2])[:, None]

    parts   = np.array_split(np.arange(len(k)), max(1, len(k)//500))
    sig     = np.concatenate([ph.signal(k[i], P[i], P_app[i]) for i in parts])
    if noise:
        rng     = np.random.default_rng(seed)
        sig    += (noise*(rng.normal(size=sig.shape) + 1j*rng.normal(size=sig.shape))).astype(np.complex64)

    orig    = o['tr'] < n_nom
    nAve    = int(o['ave'].max()) + 1
    base    = np.zeros((N[0], sig.shape[1], N[1], N[2], nAve), np.complex64)
    for i in np.where(orig)[0]:
        base[..., o['lin'][i], o['par'][i], o['ave'][i]] = sig[i].T
    last    = base.copy()
    for i in np.where(~orig)[0]:
        last[..., o['lin'][i], o['par'][i], o['ave'][i]] = sig[i].T

    ro      = {'line': o['lin'], 'partition': o['par'], 'cLin': o['lin'], 'cPar': o['par'], 'cAve': o['ave'], 'tr': o['tr'], 'echo': o['echo'],
               'copy': count_copies(o['lin'], o['par'], o['ave']), 'pmu': t.copy(), 'ticks': t.astype(np.int64)}
    pos     = ph.centre*np.array([1, -1, -1])       ## HFS: device axes to Sag, Cor, Tra
    vox     = pos.copy()
    vox[2] *= -1

    return DatBasics(eHrps=N*[2, 1, 1], rHrps=N, rFOVrps=ph.fov, nC=sig.shape[1], nAve=nAve, hostVox_mm=ph.vox, kcent=center, pf=np.array([1, 1, pf]),
                     Arps=np.array([1, acc, 1]), affinematrix=np.diag([*ph.vox, 1.]), data_set=base,
                     dims_dict={'cLin': o['lin'][orig].astype(np.uint32), 'cPar': o['par'][orig].astype(np.uint32), 'cAve': o['ave'][orig].astype(np.uint32)},
                     sPosition_mm=pos, sPosition_vox=vox/ph.vox, dimspermute=[0, 1, 2], FOV_rot=np.eye(3), ticks=t.astype(np.int64), ticks_formated=None,
                     max_calib_shape=[36, n_acs, 32], ksp_exist={'base': False, 'nomoco': bool(orig.all())}, have_reacq=bool(~orig.all()),
                     ipatref=(np.abs(o['lin'][orig] - center[1]) <= n_acs//2).tolist() if acc > 1 else None, moco_sys={},
                     nomoco_ksp=last if not orig.all() else base, readouts=ro, rps2xyz=ph.Q, centre_xyz=ph.centre, kcent_grid=center)


def hms(ms: float) -> str:
    ms  = int(round(ms))
    return f"{ms//3600000:02d}:{ms//60000 % 60:02d}:{ms//1000 % 60:02d}.{ms % 1000:03d}"


def write_tracker(folder: str, frames, cam, M, align, local=None, log_frames=None, log_L=None) -> None:
    """ Tracker files with the layout read by the library. M in device coordinates, nan where there is no pose """
    os.makedirs(folder, exist_ok=True)
    head    = lambda n, last: '\n'.join(['#']*(n-1) + [last]) + '\n'
    raw     = np.linalg.inv(align) @ M @ align
    local   = cam if local is None else local
    with open(os.path.join(folder, 'x_POA.tsp'), 'w') as f:
        f.write(head(11, 'Frame Number A(1,1)'))
        for i, m in zip(frames, raw):
            if not np.isnan(m[0, 0]):
                f.write(f"{i} " + ' '.join(f"{k:.9f}" for k in m.ravel()) + ' 0\n')
    with open(os.path.join(folder, 'x_ALN.tsa'), 'w') as f:
        f.write(head(16, 'Cross calibration matrix: A_tcs2dcs') + '\n'.join(' '.join(f"{k:.9e}" for k in row) for row in align) + '\n')
    with open(os.path.join(folder, 'x_TIM.tst'), 'w') as f:
        f.write(head(11, 'Point Cloud Number Camera Time Stamp'))
        for i, c, l in zip(frames, cam, local):
            f.write(f"{i} {c:.3f} {hms(l)} {hms(l)}\n")
    if log_frames is not None:
        with open(os.path.join(folder, 'x_motion.log'), 'w') as f:
            for i, m in zip(log_frames, log_L):
                f.write(f"{i} 1 " + ' '.join(f"{k:.9f}" for k in [*m[:3, 3], *m[:3, :3].ravel()]) + '\n')


def nrmse(path: str, ref: str) -> float:
    """ Error of an image relative to the energy of the reference, after the best linear scaling """
    import nibabel as nib
    a, b    = (np.asarray(nib.load(k).dataobj, dtype=float).ravel() for k in (path, ref))
    A       = np.stack([a, np.ones_like(a)], axis=1)
    fit     = A @ np.linalg.lstsq(A, b, rcond=None)[0]
    return float(np.sqrt(np.sum((fit - b)**2)/np.sum(b**2)))


def smooth_motion(rms=1., seed=0, t_end=80000., centre=(0, 0, 0)):
    """ Random motion P(t) (t in ms) around a point: drift, slow and breathing-like waves, one abrupt move. rms in mm and degrees """
    rng     = np.random.default_rng(seed)
    a       = rng.normal(size=(6, 6))
    freq    = np.array([0.05, 0.11, 0.24, 0.45])
    phi     = rng.uniform(0, 2*np.pi, (4, 6))
    t_jump  = rng.uniform(0.3, 0.7)*t_end

    def raw(t):
        s   = np.asarray(t, float)[:, None]
        v   = a[0]*(s/t_end) + 0.7*a[1]/(1 + np.exp(-np.clip((s - t_jump)/60., -50, 50)))
        for i, f in enumerate(freq):
            v = v + 0.35*a[2+i]*np.sin(2*np.pi*f*s/1000 + phi[i])
        return v

    grid    = raw(np.linspace(0, t_end, 4000))
    v0      = raw(np.zeros(1))
    scale   = rms*np.sqrt(3)/np.sqrt(((grid - v0)**2).reshape(-1, 2, 3).sum(axis=2).mean(axis=0)*3)   ## same rms for both parts
    scale   = np.repeat(scale, 3)
    c       = np.asarray(centre, float)

    def P(t):
        v   = (raw(t) - v0)*scale
        M   = pose(v[:, :3], v[:, 3:])
        M[:, :3, 3] += c - M[:, :3, :3] @ c
        return M
    return P


def tracker_frames(t0, t1):
    """ Camera times in ms: steps of 25 ms and one of 100 ms every 9 frames """
    steps   = np.tile([25.]*8 + [100.], int((t1 - t0)/300) + 1)
    return t0 + np.concatenate([[0.], np.cumsum(steps)])


def updates(o, t, cam, interval=None):
    """ Freshest frame before the first readout driven by each update (one per TR, or every interval readouts): index per update, per readout """
    n_echo  = o['echo'].max() + 1
    step    = interval or n_echo
    per_tr  = int(np.ceil(n_echo/step))
    upd     = o['tr']*per_tr + o['echo']//step
    first   = np.unique(upd, return_index=True)[1]
    return np.searchsorted(cam, t[first] - 1.) - 1, upd
