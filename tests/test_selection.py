import numpy as np
import pytest

from auditmatml.selection import binary_scores, conformal_pvalues, wcs


def brute_wcs(v_cal, w_cal, vhat, w_test, q):
    """Algorithm 1 of Jin and Candes with deterministic pruning, written directly."""
    m = len(vhat)
    W = w_cal.sum()
    p = np.array(
        [(w_cal[v_cal <= vhat[j]].sum() + w_test[j]) / (W + w_test[j]) for j in range(m)]
    )
    sizes = np.zeros(m, dtype=int)
    for j in range(m):
        aux = np.zeros(m)
        for l in range(m):
            if l != j:
                aux[l] = (
                    w_cal[v_cal <= vhat[l]].sum() + w_test[j] * (vhat[j] <= vhat[l])
                ) / (W + w_test[j])
        ordered = np.sort(aux)
        passing = np.nonzero(ordered <= q * np.arange(1, m + 1) / m)[0]
        sizes[j] = passing.max() + 1
    first = np.nonzero(p <= q * sizes / m)[0]
    rstar = 0
    for r in range(1, m + 1):
        if (sizes[first] <= r).sum() >= r:
            rstar = r
    return np.sort(first[sizes[first] <= rstar]), p, sizes


def random_instance(seed, n=120, m=60, ties=False):
    rng = np.random.default_rng(seed)
    v_cal = rng.normal(size=n)
    vhat = rng.normal(loc=-0.8, size=m)
    if ties:
        v_cal = np.round(v_cal, 1)
        vhat = np.round(vhat, 1)
    return v_cal, rng.uniform(0.2, 5, n), vhat, rng.uniform(0.2, 5, m)


def test_pvalues_match_equation_5_without_ties():
    v_cal = np.array([0.0, 1.0, 2.0])
    w_cal = np.array([1.0, 2.0, 3.0])
    p = conformal_pvalues(v_cal, w_cal, np.array([1.5]), np.array([4.0]))
    assert p[0] == pytest.approx((1 + 2 + 4) / (6 + 4))


def test_pvalue_is_at_least_own_weight_share():
    v_cal, w_cal, vhat, w_test = random_instance(0)
    p = conformal_pvalues(v_cal, w_cal, vhat, w_test)
    assert np.all(p >= w_test / (w_cal.sum() + w_test) - 1e-12)


@pytest.mark.parametrize("seed", range(25))
@pytest.mark.parametrize("ties", [False, True])
def test_fast_wcs_matches_brute_force(seed, ties):
    v_cal, w_cal, vhat, w_test = random_instance(seed, ties=ties)
    q = 0.3
    expected, p, _ = brute_wcs(v_cal, w_cal, vhat, w_test, q)
    result = wcs(v_cal, w_cal, vhat, w_test, q, prune="dtm")
    assert np.array_equal(np.sort(result.selected), expected)
    assert np.allclose(result.pvalues, p)


def test_constant_weights_reduce_to_bh_on_conformal_pvalues():
    rng = np.random.default_rng(3)
    v_cal, vhat = rng.normal(size=500), rng.normal(loc=-1.5, size=200)
    w_cal, w_test = np.ones(500), np.ones(200)
    q = 0.2
    result = wcs(v_cal, w_cal, vhat, w_test, q, prune="dtm")
    p = np.sort(result.pvalues)
    passing = np.nonzero(p <= q * np.arange(1, 201) / 200)[0]
    assert len(result.selected) == passing.max() + 1


def test_randomised_pruning_is_subset_of_first_step():
    v_cal, w_cal, vhat, w_test = random_instance(5)
    rng = np.random.default_rng(0)
    for prune in ("hete", "homo"):
        result = wcs(v_cal, w_cal, vhat, w_test, 0.3, prune=prune, rng=rng)
        assert set(result.selected) <= set(result.first_step)


def test_empty_calibration_nulls_with_tiny_audit_selects_nothing():
    # one calibration unit: the smallest p-value is 1/2 at equal weights
    res = wcs(np.array([5.0]), np.ones(1), np.zeros(10), np.ones(10), 0.1)
    assert len(res.selected) == 0


def test_binary_scores_are_monotone():
    s = np.array([0.5, -1.0, 2.0])
    y = np.array([1, 0, 0])
    v, vhat = binary_scores(s, y)
    assert np.all(v >= vhat)
    assert v[0] > 2 * np.abs(s).max() - s[0] - 1e-9
    assert np.array_equal(v[1:], -s[1:])
    assert np.array_equal(vhat, -s)


def test_deterministic_pruning_is_ebh_on_the_evalues():
    from auditmatml.cluster import ebh

    for seed in range(5):
        v_cal, w_cal, vhat, w_test = random_instance(seed)
        res = wcs(v_cal, w_cal, vhat, w_test, 0.3, prune="dtm")
        assert np.array_equal(np.sort(res.selected), ebh(res.evalues, 0.3))
        assert np.all(res.evalues[res.first_step] > 0)


def test_randomised_pvalues_are_below_the_deterministic_ones_and_u_one_recovers_them():
    from auditmatml.selection import conformal_bh

    v_cal, w_cal, vhat, w_test = random_instance(7, ties=True)
    rng = np.random.default_rng(1)
    u = rng.uniform(size=len(vhat))
    p_det = conformal_pvalues(v_cal, w_cal, vhat, w_test)
    p_rand = conformal_pvalues(v_cal, w_cal, vhat, w_test, u)
    assert np.all(p_rand <= p_det + 1e-12)
    assert np.allclose(conformal_pvalues(v_cal, w_cal, vhat, w_test, np.ones(len(vhat))), p_det)
    # equal weights: BH on the randomised p-values contains the deterministic list
    det, _ = conformal_bh(v_cal, vhat, 0.3)
    ran, _ = conformal_bh(v_cal, vhat, 0.3, u)
    assert set(det) <= set(ran)
    assert np.array_equal(det, wcs(v_cal, np.ones(len(v_cal)), vhat, np.ones(len(vhat)), 0.3).selected)


def test_randomised_conformal_bh_controls_fdr_on_a_fixed_pool():
    """Proposition 7 on the pattern where the bound is tight: every unit a null,
    so FDR = P(non-empty list), under both uniform designs."""
    from auditmatml.selection import conformal_bh

    rng = np.random.default_rng(11)
    N, n, q, B = 400, 40, 0.1, 3000
    s = -np.sort(rng.uniform(size=N))
    y = np.zeros(N, int)
    for fixed in (False, True):
        hits = 0
        for _ in range(B):
            if fixed:
                d = np.zeros(N, bool)
                d[rng.choice(N, size=n, replace=False)] = True
            else:
                d = rng.uniform(size=N) < n / N
            cal, test = np.nonzero(d)[0], np.nonzero(~d)[0]
            big = 2 * np.abs(s).max() + 1
            sel, _ = conformal_bh(big * y[cal] - s[cal], -s[test], q, rng.uniform(size=len(test)))
            hits += len(sel) > 0
        assert hits / B <= q + 3 * np.sqrt(q * (1 - q) / B)
