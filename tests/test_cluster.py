import numpy as np
import pytest

from auditmatml.cluster import audit_clusters, candidate_weighted_cluster_ebh, ebh


def test_ebh_matches_hand_computation():
    e = np.array([10.0, 0.5, 4.0, 0.0])
    # m = 4, alpha = 0.5: thresholds m/(alpha k) = 8, 4, 2.67, 2 -> ranks 1,2 pass
    assert np.array_equal(ebh(e, 0.5), [0, 2])
    assert len(ebh(np.zeros(4), 0.5)) == 0


def clustered_pool(seed, N=6000, max_size=6):
    rng = np.random.default_rng(seed)
    cluster = np.repeat(np.arange(N), rng.integers(1, max_size + 1, N))[:N]
    cluster = np.unique(cluster, return_inverse=True)[1]
    s = rng.normal(size=N) + rng.normal(size=cluster.max() + 1)[cluster] * 0.5
    y = rng.binomial(1, 1 / (1 + np.exp(-(-2.5 + 2 * s))))
    return cluster, s, y


def test_cluster_audit_controls_fdr_with_unequal_probabilities():
    cluster, s, y = clustered_pool(0)
    C = cluster.max() + 1
    rng = np.random.default_rng(1)
    best = np.full(C, -np.inf)
    np.maximum.at(best, cluster, s)
    pi = np.where(best > np.quantile(best, 0.6), 0.25, 0.05)
    pi[best > np.quantile(best, 0.9)] = 0.5
    fdp, sizes = [], []
    for _ in range(300):
        res, audited = audit_clusters(cluster, s, y, pi, 0.2, rng)
        sel = res.selected
        sizes.append(len(sel))
        fdp.append(1 - y[sel].mean() if len(sel) else 0.0)
    assert np.mean(sizes) > 20
    assert np.mean(fdp) <= 0.2 + 2.5 * np.std(fdp) / np.sqrt(300)


def test_selected_units_lie_in_unaudited_clusters():
    cluster, s, y = clustered_pool(2)
    pi = np.full(cluster.max() + 1, 0.2)
    res, audited = audit_clusters(cluster, s, y, pi, 0.2, np.random.default_rng(0))
    assert not set(res.selected) & set(audited)


def test_zero_probability_clusters_are_never_selected():
    cluster, s, y = clustered_pool(3)
    pi = np.full(cluster.max() + 1, 0.2)
    pi[:100] = 0.0
    res, audited = audit_clusters(cluster, s, y, pi, 0.2, np.random.default_rng(0))
    assert not np.isin(cluster[res.selected], np.arange(100)).any()


def test_pooled_ebh_across_two_rounds_controls_fdr():
    """Theorem 6 on synthetic rounds: pooled e-BH with retraction, c = 1."""
    from auditmatml.audit import audit_select
    from auditmatml.designs import uniform_design

    rng = np.random.default_rng(7)
    fdp = []
    for _ in range(150):
        pooled, truth = [], []
        for N, base in ((3000, -2.5), (1500, -3.0)):
            s = rng.normal(size=N)
            y = rng.binomial(1, 1 / (1 + np.exp(-(base + 2 * s))))
            out = audit_select(s, y, uniform_design(N, 150), 0.2, rng)
            e = np.zeros(N)
            e[out.test] = out.evalues
            # retraction: a random tenth of the nulls is found unstable later
            e[(y == 0) & (rng.uniform(size=N) < 0.1)] = 0.0
            pooled.append(e)
            truth.append(y)
        e, y = np.concatenate(pooled), np.concatenate(truth)
        sel = ebh(e, 0.2)
        fdp.append(1 - y[sel].mean() if len(sel) else 0.0)
    assert np.mean(fdp) <= 0.2 + 2.5 * np.std(fdp) / np.sqrt(150)


def test_unweighted_cluster_counterexample_vs_candidate_weighted_repair():
    """Exact regression check for the 1,000-null + 20-singleton counterexample (Theorem 5 / S2).

    Under a common threshold T_0 = 0.0 with 1 cluster of 1,000 nulls (vhat = -1.0)
    and 20 singleton hit clusters (vhat = -0.5, v_cal = +5.0) audited independently
    at pi = 0.5 and q = 0.10:
      - Unweighted cluster fractions give e = c + 1 when the 1,000-null cluster is
        unaudited and c singletons are audited, selecting all 1,020 - c test units for
        c >= 9 and incurring exact FDR = 0.370789 > 0.10.
      - Candidate-weighted cluster e-values (`candidate_weighted_cluster_ebh`) maintain
        exact FDR = 0.0000100 <= 0.10 across all 2^21 outcomes, and remain <= q across
        arbitrary unequal cluster sizes and unequal inclusion probabilities.
    """
    from fractions import Fraction
    from math import comb

    analytic_unweighted = sum(
        Fraction(comb(20, c), 2**21) * Fraction(1000, 1020 - c)
        for c in range(9, 21)
    )
    enum_unweighted = (
        sum(1000.0 / (1020 - mask.bit_count()) for mask in range(1 << 20) if mask.bit_count() >= 9)
        / float(1 << 21)
    )
    assert abs(float(analytic_unweighted) - enum_unweighted) < 1e-12
    assert pytest.approx(float(analytic_unweighted), abs=1e-6) == 0.370789

    # Verify exact FDR of repaired `candidate_weighted_cluster_ebh` over all c = 0..20
    cluster = np.array([0] * 1000 + list(range(1, 21)), dtype=int)
    y = np.array([0] * 1000 + [1] * 20, dtype=int)
    s = np.array([1.0] * 1000 + [0.5] * 20, dtype=float)
    vhat = -s
    v_cal = 6.0 * y - s
    pi = np.full(21, 0.5)

    exact_fdr_repaired = 0.0
    # When cluster 0 is audited (prob 1/2), all unaudited units are true hits -> FDP = 0
    for c in range(21):
        audited = np.zeros(21, dtype=bool)
        audited[1 : 1 + c] = True  # symmetry across identical singletons
        res = candidate_weighted_cluster_ebh(cluster, audited, v_cal, vhat, pi, 0.10, threshold=0.0)
        sel = res.selected
        fdp_c = float((y[sel] == 0).sum()) / len(sel) if len(sel) else 0.0
        exact_fdr_repaired += (comb(20, c) / float(1 << 21)) * fdp_c
    assert exact_fdr_repaired <= 0.10
    assert exact_fdr_repaired < 1e-4

    # Also verify exact enumeration on a small unequal-size, unequal-pi pool (all 2^6 draws)
    cl_small = np.array([0] * 12 + [1] * 8 + [2, 3, 4, 5], dtype=int)
    y_small = np.array([0] * 12 + [0] * 6 + [1, 1] + [1, 1, 1, 0], dtype=int)
    s_small = np.linspace(2.0, 0.1, len(y_small))
    pi_small = np.array([0.35, 0.45, 0.70, 0.80, 0.65, 0.50])
    v_cal_sm = 10.0 * y_small - s_small
    fdr_sm = 0.0
    for mask in range(1 << 6):
        aud = np.array([(mask >> g) & 1 for g in range(6)], dtype=bool)
        prob = float(np.prod(np.where(aud, pi_small, 1.0 - pi_small)))
        r_sm = candidate_weighted_cluster_ebh(cl_small, aud, v_cal_sm, -s_small, pi_small, 0.10, threshold=0.0)
        if len(r_sm.selected):
            fdr_sm += prob * float((y_small[r_sm.selected] == 0).mean())
    assert fdr_sm <= 0.10 + 1e-12


def test_multi_round_named_null_vs_aggregate_expectation():
    """Exact 3-unit example for Theorem 6 / Theorem S1: named null E[e_0] = 4/3 > 1, aggregate <= m."""
    from fractions import Fraction
    from auditmatml.selection import wcs

    scores = np.array([2.0, 1.0, 0.0])
    labels = np.array([0, 1, 1])
    q = 0.5
    named_null_e = []
    agg_null_e_over_m = []
    fdps = []
    for audited in range(3):
        cal = np.array([audited])
        test = np.delete(np.arange(3), audited)
        res = wcs(10.0 * labels[cal] - scores[cal], np.ones(1), -scores[test], np.ones(2), q, prune="dtm")
        sel_units = test[res.selected]
        if 0 in test:
            assert set(sel_units) == set(test)
            pos0 = int(np.nonzero(test == 0)[0][0])
            assert pytest.approx(res.evalues[pos0]) == 2.0
            named_null_e.append(Fraction(2, 1))
            agg_null_e_over_m.append(Fraction(2, 2))
            fdps.append(Fraction(1, 2))
        else:
            named_null_e.append(Fraction(0, 1))
            agg_null_e_over_m.append(Fraction(0, 2))
            fdps.append(Fraction(0, 1))

    assert sum(named_null_e) / 3 == Fraction(4, 3)  # > 1 for individual named null
    assert sum(agg_null_e_over_m) / 3 == Fraction(2, 3) <= 1  # conditional aggregate <= 1
    assert sum(fdps) / 3 == Fraction(1, 3) <= Fraction(1, 2)

