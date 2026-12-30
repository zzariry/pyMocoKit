import numpy as np

from mocokit import epi2d


NX = 88


def test_navigator_phase_and_line_correction():
    rng = np.random.default_rng(2)
    nc, nl = 8, 40
    x = np.arange(NX) - NX // 2
    obj = np.exp(-(x / 25.0) ** 4)
    sens = np.exp(1j * rng.uniform(0, 6, nc))[:, None] * (1 + 0.1 * rng.standard_normal((nc, NX)))
    true = 0.4 + 0.03 * x                                            # phase of negative vs positive lines
    pol = np.array([1, -1, 1])
    nav = sens * obj * np.exp(1j * (pol[:, None, None] < 0) * true)  # (3, c, nx) profiles
    a, b = epi2d.navigator_phase(nav, pol)
    assert np.allclose(epi2d.phase_map(a, b, NX), true, atol=1e-6)
    # the same error on k-space lines is removed by correct_lines
    pol_l = np.where(np.arange(nl) % 2, -1, 1).astype(np.int8)
    prof = np.repeat((sens * obj)[None], nl, axis=0) * np.exp(1j * (pol_l < 0)[:, None, None] * true)
    k = epi2d.fftc(prof, axis=-1)
    fixed = epi2d.ifftc(epi2d.correct_lines(k, pol_l, epi2d.phase_map(a, b, NX)), axis=-1)
    assert np.allclose(fixed[1], fixed[0], atol=1e-4 * np.abs(fixed).max())


def test_orientation_round_trip():
    rng = np.random.default_rng(5)
    ours = rng.random((9, 88, 88))
    how = (False, True, False, True, (0, -1))
    ref = epi2d.orient(ours, how)
    found, best, _ = epi2d.match_orientation(np.roll(ours, 0, axis=0), np.roll(ref, (0, 1), axis=(0, 1)))
    assert found == how[:4] and best > 0.99


def test_drift_frequency_and_correction():
    rng = np.random.default_rng(3)
    nc, es, df = 4, 0.6e-3, 23.0
    x = np.arange(NX) - NX // 2
    prof = np.exp(-(x / 25.0) ** 4) * np.exp(1j * rng.uniform(0, 6, nc))[:, None]           # (c, nx)
    pol = np.array([1, -1, 1])
    odd_even = np.exp(1j * (pol[:, None] < 0) * (0.4 + 0.03 * x))[:, None, :]                 # ignored by the estimate
    nav = prof[None] * odd_even * np.exp(2j * np.pi * df * np.arange(3) * es)[:, None, None]
    est = epi2d.navigator_frequency(nav, pol, es)
    assert np.isclose(est, df)
    # lines of a gradient echo train (TE 30 ms, centre line 21 of 43) gain 2 pi df t; drift_phase removes it
    t = 0.03 + (np.arange(43) - 21) * es
    lines = rng.standard_normal((43, nc, NX)) + 1j * rng.standard_normal((43, nc, NX))
    fixed = lines * np.exp(2j * np.pi * df * t)[:, None, None] * epi2d.drift_phase(np.asarray(est), t)[:, None, None]
    assert np.allclose(fixed, lines, atol=1e-4)
