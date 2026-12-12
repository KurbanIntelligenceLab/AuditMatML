"""Simultaneous high-probability FDP bounds for conformal selection with equal
weights, after Song, Jin and Candes (arXiv 2605.20726).

Under a uniform audit inside the screen, the null conformal p-values have the
exchangeable joint law, which depends only on (n, m). An envelope G over the
empirical CDF of those p-values is simulated from that law once, and then

    FDP(t) <= m G(t) / max(1, |R(t)|)   for every threshold t at once,

with probability at least 1 - delta. The practitioner may cut the shortlist
anywhere after seeing the p-values and keep a certified FDP.
"""

import numpy as np


def simulate_null_pvalues(n, m, B, rng):
    """B draws of m conformal p-values of nulls against n calibration nulls."""
    return simulate_null_ranks(n, m, B, rng) / (n + 1)


def simulate_null_ranks(n, m, B, rng):
    """Integer ranks k in 1..n+1 with p = k / (n + 1)."""
    out = np.empty((B, m), dtype=np.int32)
    for b in range(B):
        u_cal = np.sort(rng.uniform(size=n))
        out[b] = np.searchsorted(u_cal, rng.uniform(size=m), side="right") + 1
    return out


def null_cdf_draws(n, m, B, rng):
    """Empirical CDF of the null p-values on the grid k/(n+1), one row per draw."""
    ranks = simulate_null_ranks(n, m, B, rng)
    F = np.empty((B, n + 1))
    for b in range(B):
        F[b] = np.cumsum(np.bincount(ranks[b], minlength=n + 2)[1:]) / m
    return F


class Envelope:
    """G(t) with P(F(t) <= G(t) for all t) >= 1 - delta, F the null empirical CDF.

    Higher-criticism shape sigma(t) = sqrt(t (1 - t)) on [lo, hi]; beyond hi the
    envelope is 1, below lo it is the value at lo.
    """

    def __init__(self, n, m, delta=0.05, B=2000, lo=None, hi=0.5, rng=None):
        rng = rng or np.random.default_rng(0)
        self.n, self.m = n, m
        self.grid = np.arange(1, n + 2) / (n + 1)
        lo = lo or self.grid[0]
        keep = (self.grid >= lo) & (self.grid <= hi)
        F = null_cdf_draws(n, m, B, rng)[:, keep]
        # null conformal p-values are uniform on the grid, so E F(t) = t exactly
        self.mu = self.grid[keep]
        self.sigma = np.sqrt(self.grid[keep] * (1 - self.grid[keep])) + 1e-9
        stat = ((F - self.mu) / self.sigma).max(1)
        k = int(np.ceil((1 - delta) * (B + 1)))
        self.T = np.inf if k > B else np.sort(stat)[k - 1]
        self.keep = keep
        self.G_grid = np.minimum(self.mu + self.T * self.sigma, 1.0)

    def G(self, t):
        t = np.atleast_1d(np.asarray(t, float))
        g = self.grid[self.keep]
        idx = np.searchsorted(g, t, side="right") - 1
        out = np.where(idx < 0, self.G_grid[0], self.G_grid[np.clip(idx, 0, len(g) - 1)])
        return np.where(t > g[-1], 1.0, out)


def fdp_bound(pvalues, envelope, thresholds=None):
    """Bound on FDP(R(t)) for each threshold t, valid simultaneously."""
    p = np.asarray(pvalues, float)
    t = np.sort(np.unique(p)) if thresholds is None else np.atleast_1d(thresholds)
    R = np.searchsorted(np.sort(p), t, side="right")
    return t, R, np.minimum(1.0, envelope.m * envelope.G(t) / np.maximum(1, R))


def p2e_calibrator(n, alpha, tol=1e-10):
    """Set-preserving p-to-e calibrator of arXiv 2606.03600 for conformal
    p-values on the grid k/(n+1): F(p) = (1/alpha) (1 + exp(C (alpha - s))) /
    (1 + exp(C (p - s))), with s just above alpha and C chosen so that the
    null mean over the grid is exactly 1. F is decreasing, equals 1/alpha at
    p = alpha, and stays positive above it, so e-values vary with p.
    """
    grid = np.arange(1, n + 2) / (n + 1)
    s = (alpha + np.ceil(alpha * (n + 1)) / (n + 1)) / 2

    def F(p, C):
        p = np.asarray(p, float)
        log_num = np.logaddexp(0.0, C * (alpha - s))
        log_den = np.logaddexp(0.0, C * (p - s))
        return np.exp(log_num - log_den) / alpha

    def mean_null(C):
        return F(grid, C).mean()

    lo, hi = 1e-6, 1.0
    while mean_null(hi) > 1:
        hi *= 2
        if hi > 1e9:
            break
    for _ in range(200):
        mid = (lo + hi) / 2
        if mean_null(mid) > 1:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    C = (lo + hi) / 2
    return lambda p: F(np.asarray(p, float), C)


def focused_bh(pvalues, groups, scores, q):
    """Focused BH (Katsevich, Sabatti and Bogomolov, JASA 2023) with the one-per-group
    filter: from any rejection set keep the highest-scoring unit of each group (for
    instance one structure per chemical system). The threshold is the largest t with
    m t / |U(t)| <= q, where U(t) is the filtered set of {p <= t}. The filter is fixed
    in advance and its size is monotone in the rejection set, so with PRDS p-values,
    which unweighted conformal p-values are, the filtered list has FDR at most q.
    Returns indices into pvalues of the filtered list."""
    p = np.asarray(pvalues, float)
    groups = np.asarray(groups)
    scores = np.asarray(scores, float)
    m = len(p)
    order = np.lexsort((-scores, p))  # by p, then best score first
    seen, distinct = set(), np.zeros(m, int)
    for k, i in enumerate(order):
        seen.add(groups[i])
        distinct[k] = len(seen)
    p_sorted = p[order]
    best = -1
    for k in range(m):
        if k + 1 < m and p_sorted[k + 1] == p_sorted[k]:
            continue  # thresholds sit at the end of a tie block
        if m * p_sorted[k] <= q * distinct[k]:
            best = k
    if best < 0:
        return np.zeros(0, int)
    R = order[: best + 1]
    keep = {}
    for i in R:
        g = groups[i]
        if g not in keep or scores[i] > scores[keep[g]]:
            keep[g] = i
    return np.sort(np.fromiter(keep.values(), int))
