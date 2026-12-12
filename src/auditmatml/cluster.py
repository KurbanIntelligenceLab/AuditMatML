"""Cluster audit: sample whole chemical systems, relax every member, certify
units in unsampled systems with conformal e-values and e-BH.

Design: cluster c is audited with probability pi_c, independently. A unit in
an audited cluster is labelled against a hull that includes its own cluster,
which is exact for what a campaign can know. Weights w_c = (1 - pi_c) / pi_c
are design constants, as in Theorem 1, and enter at the cluster level.

Exact finite-sample validity under unequal cluster sizes (Theorem 5 / Theorem S2)
requires candidate-count weighting A_k(t) = sum_{i in k} 1{V_{k,i} < t}, the
m / |T| normalization, and a threshold T_j invariant to permuting j with C on the
leave-one-cluster-out set (`candidate_weighted_cluster_ebh`). The adaptive grid
scan in `cluster_ebh` uses unweighted cluster fractions and calibration-dependent
thresholds, which is an equal-size / heuristic approximation.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class ClusterResult:
    selected: np.ndarray
    evalues: np.ndarray
    thresholds: dict


def cluster_weights(pi):
    return (1 - pi) / np.where(pi > 0, pi, 1)


def ebh(e, alpha):
    """Rejection set of e-BH at level alpha on compound e-values."""
    m = len(e)
    order = np.argsort(-e)
    ranks = np.arange(1, m + 1)
    passing = np.nonzero(e[order] >= m / (alpha * ranks))[0]
    if len(passing) == 0:
        return np.zeros(0, dtype=int)
    k = passing[-1] + 1
    return np.sort(order[:k])


def cluster_ebh(cluster, audited, v_cal, vhat, pi, q, level_shrink=0.9):
    """e-BH over test units with cluster-level weights.

    cluster: cluster id per unit (0..C-1); audited: bool per cluster;
    v_cal: calibration score per unit (used only where its cluster is audited);
    vhat: null-hypothesis score per unit (used where its cluster is not audited);
    pi: inclusion probability per cluster. Low scores are promising.
    """
    cluster = np.asarray(cluster)
    C = len(pi)
    w = cluster_weights(np.asarray(pi, float))
    cal_clusters = np.nonzero(audited)[0]
    test_clusters = np.nonzero(~audited & (np.asarray(pi) > 0))[0]
    test_units = np.nonzero(np.isin(cluster, test_clusters))[0]
    m = len(test_units)
    if m == 0 or len(cal_clusters) == 0:
        return ClusterResult(np.zeros(0, dtype=int), np.zeros(0), {})
    # candidate thresholds: the test scores themselves, ascending
    grid = np.unique(vhat[test_units])
    # per calibration cluster, fraction of units below each grid point
    sizes = np.bincount(cluster, minlength=C)
    a = np.zeros((len(cal_clusters), len(grid)))
    for row, k in enumerate(cal_clusters):
        members = v_cal[cluster == k]
        a[row] = np.searchsorted(np.sort(members), grid, side="left") / sizes[k]
    W_cal = w[cal_clusters].sum()
    weighted_null = (w[cal_clusters][:, None] * a).sum(0)  # sum_k w_k a_k(t)
    # count of test units below each grid point, by cluster, for leave-one-out
    below_all = np.searchsorted(np.sort(vhat[test_units]), grid, side="left")
    e = np.zeros(m)
    thresholds = {}
    unit_cluster = cluster[test_units]
    for j in test_clusters:
        own = vhat[test_units[unit_cluster == j]]
        below_own = np.searchsorted(np.sort(own), grid, side="left")
        denom = (weighted_null + w[j]) / (W_cal + w[j])
        fdp_hat = m * denom / np.maximum(1, below_all - below_own)
        ok = np.nonzero(fdp_hat <= level_shrink * q)[0]
        if len(ok) == 0:
            thresholds[j] = -np.inf
            continue
        t_idx = ok[-1]
        thresholds[j] = grid[t_idx]
        mask = unit_cluster == j
        e[mask] = (vhat[test_units[mask]] < grid[t_idx]) / denom[t_idx]
    # scores equal to the threshold are not below it; use <= semantics via grid shift
    selected = test_units[ebh(e, q)]
    return ClusterResult(selected, e, thresholds)


def candidate_weighted_cluster_ebh(cluster, audited, v_cal, vhat, pi, q, threshold):
    """Exact finite-sample valid candidate-weighted cluster e-BH (Theorem 5 / Theorem S2).

    `threshold` may be a scalar fixed prior to the main draw (e.g. from a prior or
    excluded pilot of clusters) or a callable `threshold(test_other_mask, vhat)`
    depending only on `T \\ {j}` and the full pool's `vhat` vector.
    """
    cluster = np.asarray(cluster, dtype=int)
    audited = np.asarray(audited, dtype=bool)
    v_cal = np.asarray(v_cal, dtype=float)
    vhat = np.asarray(vhat, dtype=float)
    pi = np.asarray(pi, dtype=float)
    C_tot = len(pi)
    w = cluster_weights(pi)
    cal_clusters = np.nonzero(audited & (pi > 0))[0]
    test_clusters = np.nonzero((~audited) & (pi > 0))[0]
    test_units = np.nonzero(np.isin(cluster, test_clusters))[0]
    m = len(test_units)
    n_test_clusters = len(test_clusters)
    if m == 0 or n_test_clusters == 0:
        return ClusterResult(np.zeros(0, dtype=int), np.zeros(0), {})

    sizes = np.bincount(cluster, minlength=C_tot)
    W_cal = float(w[cal_clusters].sum()) if len(cal_clusters) else 0.0
    cal_sorted = [np.sort(v_cal[cluster == k]) for k in cal_clusters]
    unit_cluster = cluster[test_units]
    e = np.zeros(m, dtype=float)
    thresholds = {}
    callable_thr = callable(threshold)
    for j in test_clusters:
        if callable_thr:
            other_mask = np.zeros(C_tot, dtype=bool)
            other_mask[test_clusters[test_clusters != j]] = True
            t_j = float(threshold(other_mask, vhat))
        else:
            t_j = float(threshold)
        thresholds[int(j)] = t_j
        if len(cal_clusters):
            counts = np.array(
                [np.searchsorted(arr, t_j, side="left") for arr in cal_sorted],
                dtype=float,
            )
            weighted_count = float(np.dot(w[cal_clusters], counts))
        else:
            weighted_count = 0.0
        denom = weighted_count + w[j] * sizes[j]
        if denom <= 0.0:
            continue
        mult = (m / n_test_clusters) * (W_cal + w[j]) / denom
        mask = unit_cluster == j
        e[mask] = (vhat[test_units[mask]] < t_j).astype(float) * mult
    selected = test_units[ebh(e, q)]
    return ClusterResult(selected, e, thresholds)


def audit_clusters(cluster, s, y_exact, pi, q, rng, big=None):
    """Draw the cluster audit and certify. y_exact is the label a unit would get
    once its own cluster is relaxed; it is read only for audited clusters and to
    score the outcome."""
    cluster, s = np.asarray(cluster), np.asarray(s, float)
    audited = rng.uniform(size=len(pi)) < np.asarray(pi)
    big = big or 2 * np.abs(s).max() + 1
    v_cal = big * np.asarray(y_exact) - s
    res = cluster_ebh(cluster, audited, v_cal, -s, pi, q)
    audited_units = np.nonzero(audited[cluster])[0]
    return res, audited_units
