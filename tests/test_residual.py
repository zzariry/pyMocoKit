"""
Residual (hybrid) mode on an analytical phantom. Run from the repository, on CPU by default:
    pytest -p no:cacheprovider
    MOCOKIT_TEST_DEVICE=cuda:0 pytest -p no:cacheprovider
"""
import os
import shutil
import numpy as np
import pytest
import matplotlib
matplotlib.use("Agg")

import mocokit.recon as recon
from mocokit import residual as rs
from mocokit.gridding import correct_kspace_and_save
from mocokit.motion import prepare_tcl_data
from phantom import (Phantom, order, times, make_dat, pose, smooth_motion, tracker_frames, updates, write_tracker, nrmse)

DEVICE  = os.environ.get('MOCOKIT_TEST_DEVICE', 'cpu')
N       = (24, 22, 24)
ALIGN   = pose((-95, 233, -66), (100, 40, 160))[0]


def image_axes(ph, C):
    """ Device matrices to the convention of the trajectories: image axes, origin at the centre of the FOV """
    out             = np.tile(np.eye(4), (len(C), 1, 1))
    out[:, :3, :3]  = ph.Q.T @ C[:, :3, :3] @ ph.Q
    out[:, :3, 3]   = (C[:, :3, 3] + C[:, :3, :3] @ ph.centre - ph.centre) @ ph.Q
    return out


class Scan:
    """ Simulated scan with one update per TR and two TRs acquired again, with its tracker files """
    def __init__(self, folder, rms=5., Q=np.eye(3)):
        self.ph     = Phantom(N=N, vox=(7., 7., 6.), n_coils=3, Q=Q)
        self.o, self.n_nom = order(N, n_acs=10, reacq=(3, 7, 3))
        self.t      = times(self.o, esp_ms=20.)
        P           = smooth_motion(rms, seed=3, t_end=self.t[-1]-self.t[0], centre=self.ph.centre)
        self.cam    = tracker_frames(self.t[0]-2000, self.t[-1]+2000)
        u, upd      = updates(self.o, self.t, self.cam)
        inv0        = np.linalg.inv(P(self.cam[u[:1]] - self.t[0]))
        self.P      = inv0 @ P(self.t - self.t[0])
        frames      = inv0 @ P(self.cam - self.t[0])
        self.A      = frames[u][upd]
        self.C      = image_axes(self.ph, self.P @ np.linalg.inv(self.A))
        self.frame  = 100 + np.arange(len(self.cam))
        self.ref    = int(self.frame[u[0]])
        self.M      = pose((4, -2, 3), (3, 2, -5))[0] @ frames
        self.M[u[5]+3]      = np.nan                ## no pose
        self.M[u[6]+4]      = self.M[u[6]+3]        ## frozen
        self.used   = self.frame[u[1:]]
        self.L      = pose((5, 2, -7), (0, 180, 90))[0] @ frames[u[1:]]
        self.tcl    = str(folder)
        write_tracker(self.tcl, self.frame, self.cam, self.M, ALIGN, log_frames=self.used, log_L=self.L)

    def dat(self, motion=True):
        eye     = np.broadcast_to(np.eye(4), self.P.shape)
        b       = make_dat(self.ph, self.o, self.n_nom, self.P if motion else eye, self.A if motion else eye, self.t, n_acs=10)
        b.ref_cloud = self.ref
        return b


@pytest.fixture(scope="module")
def scan(tmp_path_factory):
    return Scan(tmp_path_factory.mktemp("tcl"))


def test_residual_from_files(scan, caplog):
    caplog.set_level("INFO")
    b       = scan.dat()
    frames, L   = rs.read_motion_log(os.path.join(scan.tcl, 'x_motion.log'))
    traj    = rs.residual_from_tracker(b, rs.read_tracker(scan.tcl), frames, L)
    delay   = np.max(scan.cam[np.searchsorted(scan.frame, scan.used)] - scan.t[np.unique(scan.o['tr'], return_index=True)[1][1:]])
    exact   = rs.residual_from_tracker(b, rs.read_tracker(scan.tcl), frames, L, delay=-delay)     ## time of the frames known in the simulation
    assert "1 without pose, 1 frozen" in caplog.text
    assert np.abs(exact['matrix'][:, :3, 3] - scan.C[:, :3, 3]).max() < 0.3
    assert np.abs(exact['matrix'][:, :3, :3] - scan.C[:, :3, :3]).max() < 0.005
    assert np.sqrt(np.mean((traj['matrix'][:, :3, 3] - scan.C[:, :3, 3])**2)) < 0.1*np.sqrt(np.mean(scan.C[:, :3, 3]**2))
    ## local clock: the PC writes the camera time in the simulation, and 20 ms are taken off when it is read
    local   = rs.residual_from_tracker(b, rs.read_tracker(scan.tcl), frames, L, clock='local', delay=-20., tcl_time=rs.local_time(scan.tcl))
    assert np.abs(local['matrix'][:, :3, 3] - scan.C[:, :3, 3]).max() < 0.3


def test_bad_inputs(scan):
    b       = scan.dat()
    track   = rs.read_tracker(scan.tcl)
    with pytest.raises(ValueError, match="wrong log file"):
        rs.residual_from_tracker(b, track, scan.used[:-1])
    lost    = dict(track, valid=track['valid'] & (scan.cam < scan.t[len(scan.t)//2]))
    with pytest.raises(ValueError, match="valid tracked pose"):
        rs.residual_from_tracker(b, lost, scan.used)
    b.ref_cloud = None
    with pytest.raises(ValueError, match="Reference frame"):
        rs.residual_from_tracker(b, track, scan.used)


def test_low_pass():
    t       = np.arange(0, 60000., 25.)
    rng     = np.random.default_rng(0)
    slow    = pose(np.stack([np.sin(2*np.pi*0.2*t/1000)]*3, axis=1))
    noisy   = slow.copy()
    noisy[:, :3, 3] += 0.1*rng.normal(size=(len(t), 3))
    grid, P = rs.lowpass_poses(t, noisy, 2.)
    err     = P[100:-100, :3, 3] - rs.interp_poses(t, slow, grid)[0][100:-100, :3, 3]
    assert err.std() < 0.05


def test_lines_and_copies(scan):
    """ Acquired lines keep their own matrix, copies have their own one, filled lines never mix two TRs """
    b, o    = scan.dat(), scan.o
    F       = rs.GRID_AXES
    for reacq in (False, True):
        grid    = rs.grid_trajectory(b, {'matrix': scan.C}, reacq)
        last    = {}
        for i, k in enumerate(zip(o['lin'], o['par'])):
            if reacq or o['tr'][i] < scan.n_nom:
                last[k] = i
        for (l, p), i in last.items():
            assert np.allclose(grid[l, p, 0, :3, 3], F @ scan.C[i, :3, 3], atol=1e-5)
        for (l, p), i in last.items():
            j   = last.get((l+2, p))
            if (l+1, p) not in last and j is not None:
                assert o['tr'][i] == o['tr'][j]
                assert np.allclose(grid[l+1, p, 0, :3, 3], F @ (scan.C[i, :3, 3] + scan.C[j, :3, 3])/2, atol=1e-5)
    assert sum(o['tr'][i] >= scan.n_nom for i in last.values()) == 2*np.count_nonzero(o['tr'] == 3)


def test_trajectory_file(scan, tmp_path):
    b, path = scan.dat(), str(tmp_path/'traj.csv')
    rs.write_trajectory(path, b, {'time': scan.t, 'valid': np.ones(len(scan.t)), 'matrix': scan.C})
    for match in ('line', 'train'):
        assert np.array_equal(rs.read_trajectory(path, b, match)['matrix'], scan.C)

    ## another scan without reacquired TRs: enough for the originals only, unless rows are matched by train
    rows    = open(path).read().splitlines()
    n       = np.count_nonzero(scan.o['tr'] < scan.n_nom)
    open(path, 'w').write('\n'.join(rows[:n+1]))
    rs.grid_trajectory(b, rs.read_trajectory(path, b), False)
    with pytest.raises(ValueError, match="does not cover"):
        rs.grid_trajectory(b, rs.read_trajectory(path, b), True)
    assert np.array_equal(rs.read_trajectory(path, b, 'train')['matrix'][n:], scan.C[:len(scan.t)-n])


def test_arms(scan, tmp_path, monkeypatch):
    """ All arms from one raw file: identical without residual motion, better with the true one, worse with the reversed one """
    def load(folder, **kwargs):
        b   = scan.dat()
        for name, key, var in (('filled_ksp.npy', 'base', 'data_set'), ('filled_ksp_nomoco.npy', 'nomoco', 'nomoco_ksp')):
            if os.path.exists(os.path.join(folder, name)):
                setattr(b, var, np.load(os.path.join(folder, name)))
                b.ksp_exist[key] = True
        return b
    monkeypatch.setattr(recon, 'load_dat_basics', load)
    out     = str(tmp_path)
    image   = lambda name: os.path.join(out, f'Reco_{name}.nii')

    ## arms A, B, C, D in one run
    recon.Recon(out, Tcl=True, Tcl_dir=scan.tcl, residual='both', noMOCO=True, no_reacq=True, device=DEVICE)
    for name in ('noMoco_noreacq', 'noMoco', 'Residual_noreacq', 'Residual_reacq'):
        assert os.path.exists(image(name))

    ## no residual: A = C and B = D
    b, zero = scan.dat(), str(tmp_path/'zero.csv')
    rs.write_trajectory(zero, b, {'time': scan.t, 'valid': np.ones(len(scan.t)), 'matrix': np.tile(np.eye(4), (len(scan.t), 1, 1))})
    recon.Recon(out, noMOCO=False, residual='both', traj_file=zero, tag='zero', device=DEVICE)
    same    = lambda a, b: open(a, 'rb').read() == open(b, 'rb').read()
    assert same(image('Traj_zero_noreacq'), image('noMoco_noreacq'))
    assert same(image('Traj_zero_reacq'), image('noMoco'))

    ## reversed motion from a file
    wrong   = str(tmp_path/'wrong.csv')
    rs.write_trajectory(wrong, b, {'time': scan.t, 'valid': np.ones(len(scan.t)), 'matrix': np.linalg.inv(scan.C)})
    recon.Recon(out, noMOCO=False, residual='noreacq', traj_file=wrong, tag='wrong', device=DEVICE)

    still   = str(tmp_path/'still')
    os.makedirs(still)
    b       = scan.dat(motion=False)
    recon.parallel_imaging(b, still)
    b.moco_sys  = {'still': np.tile(np.eye(4, dtype=np.float32), (*b.rHrps[1:], 1, 1, 1))}
    correct_kspace_and_save(b, 'still', still, device=DEVICE)
    err     = {k: nrmse(image(k), os.path.join(still, 'Reco_still.nii'))
               for k in ('noMoco_noreacq', 'noMoco', 'Residual_noreacq', 'Residual_reacq', 'Traj_wrong_noreacq')}
    print(err)
    assert err['Residual_noreacq'] < 0.7*err['noMoco_noreacq'] < err['Traj_wrong_noreacq']
    assert err['Residual_reacq'] < 0.7*err['noMoco']


def test_options(tmp_path):
    for args in ({'reverse_moco': True}, {'mv2center': True}, {'smooth_Tcl': True}, {'fix': ('phase',)}):
        with pytest.raises(ValueError, match="cannot be used"):
            recon.Recon(str(tmp_path), Tcl=True, Tcl_dir='x', residual='both', **args)
    with pytest.raises(ValueError, match="needs -tcl"):
        recon.Recon(str(tmp_path), residual='both')


def test_axes_of_tcl_modes(tmp_path):
    """ Axes of version 0.1.0: right when the partitions are sagittal, not for a transverse slab. -fix axes: same matrices for both slabs """
    sagittal    = np.diag([-1., 1., -1.]) @ rs.GRID_AXES
    for Q, right in ((sagittal, True), (np.eye(3), False)):
        folder  = str(tmp_path/f'tcl_{right}')
        s       = Scan(folder, Q=Q)
        os.remove(os.path.join(folder, 'x_motion.log'))
        out     = []
        for fix in ((), ('axes',)):
            b   = s.dat()
            prepare_tcl_data(str(tmp_path), folder, b, fix=fix)
            out.append(b.moco_sys['Tcl'])
        assert np.allclose(*out, atol=1e-4) == right
