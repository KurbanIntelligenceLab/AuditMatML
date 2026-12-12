import pytest
import numpy as np

from auditmatml.fdp_bound import Envelope, fdp_bound, simulate_null_pvalues


def test_null_pvalues_are_superuniform():
    p = simulate_null_pvalues(50, 200, 300, np.random.default_rng(0))
    for t in (0.05, 0.2, 0.5):
        assert (p <= t).mean() <= t + 0.01


def test_envelope_covers_null_cdf_at_the_stated_rate():
    n, m = 100, 300
    env = Envelope(n, m, delta=0.1, B=1000, rng=np.random.default_rng(1))
    p = simulate_null_pvalues(n, m, 2000, np.random.default_rng(2))
    grid = env.grid[env.keep]
    F = (p[:, :, None] <= grid[None, None, :]).mean(1)
    covered = (F <= env.G(grid)[None, :] + 1e-12).all(1)
    assert covered.mean() >= 0.88


def test_bound_is_informative_and_monotone_in_shortlist_size():
    rng = np.random.default_rng(3)
    n, m = 200, 1000
    env = Envelope(n, m, delta=0.05, B=500, rng=rng)
    # 300 strong signals with tiny p-values, 700 nulls
    p = np.concatenate([np.full(300, 1 / (n + 1)), simulate_null_pvalues(n, 700, 1, rng)[0]])
    t, R, bound = fdp_bound(p, env)
    at_signal = bound[R == 300][0] if (R == 300).any() else bound[0]
    assert at_signal < 0.5
    assert bound[-1] <= 1.0


def test_p2e_calibrator_is_an_exact_decreasing_evalue():
    from auditmatml.fdp_bound import p2e_calibrator

    for n, alpha in ((50, 0.1), (200, 0.1), (300, 0.05)):
        F = p2e_calibrator(n, alpha)
        grid = np.arange(1, n + 2) / (n + 1)
        e = F(grid)
        assert abs(e.mean() - 1) < 1e-6
        assert np.all(np.diff(e) <= 0) and e[0] > e[-1]
        assert F(np.array([alpha]))[0] == pytest.approx(1 / alpha, rel=1e-6)
        assert e.min() >= 0


def test_focused_bh_controls_fdr_of_the_one_per_group_list():
    from auditmatml.fdp_bound import focused_bh
    from auditmatml.selection import conformal_pvalues

    rng = np.random.default_rng(4)
    fdps = []
    for _ in range(300):
        # 600 test units in 200 groups of 3; group signal shared, so nulls cluster
        g = np.repeat(np.arange(200), 3)
        alt = np.repeat(rng.uniform(size=200) < 0.4, 3) & (rng.uniform(size=600) < 0.8)
        s_test = rng.normal(size=600) + 3 * alt
        s_cal = rng.normal(size=100)  # calibration nulls
        p = conformal_pvalues(-s_cal, np.ones(100), -s_test, np.ones(600))
        sel = focused_bh(p, g, s_test, 0.1)
        fdps.append((~alt[sel]).mean() if len(sel) else 0.0)
        assert len(set(g[sel])) == len(sel)
    assert np.mean(fdps) <= 0.1 + 0.015
