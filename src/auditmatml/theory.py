"""Deterministic-limit predictions for the screened uniform audit (Theorem 4).

The pool is ordered by score. f(R) is the null fraction among the top R units.
With n labels spread uniformly over the top K, conformal BH certifies the
unaudited units among the top R*, where R* is the largest R with

    f(R) + K / (n R) <= q (1 + 1/n).

The second term is the granularity of the conformal p-value (Lemma 2).
"""

import numpy as np


def null_fraction(y_by_rank):
    """f(R) for R = 1..N from labels sorted by decreasing score."""
    y = np.asarray(y_by_rank, float)
    return np.cumsum(1 - y) / np.arange(1, len(y) + 1)


def screen_shortlist(y_by_rank, K, n, q):
    """Predicted certified shortlist for a uniform audit of n among the top K."""
    K = min(int(K), len(y_by_rank))
    f = null_fraction(y_by_rank)[:K]
    R = np.arange(1, K + 1)
    ok = f + K / (n * R) <= q * (1 + 1 / n)
    if not ok.any():
        return 0.0, 0
    Rstar = int(np.nonzero(ok)[0][-1] + 1)
    return (1 - n / K) * Rstar, Rstar


def best_screen(y_by_rank, n, q, grid):
    """The K in grid with the largest predicted shortlist."""
    preds = {K: screen_shortlist(y_by_rank, K, n, q)[0] for K in grid if K > n}
    K = max(preds, key=preds.get)
    return K, preds[K], preds


def certifiable_size(y_by_rank, q):
    """k*: the largest R with null fraction at most q, with no granularity term."""
    ok = null_fraction(y_by_rank) <= q
    return int(np.nonzero(ok)[0][-1] + 1) if ok.any() else 0


def asymptotic_best_K(kstar, slope, n, q):
    """Corollary 2: with f(R) = q + slope (R - k*) past k*, the K that maximises
    (1 - n/K)(k* + q/(n slope) - K/(n slope k*)) is sqrt(n A / B)."""
    A = kstar + q / (n * slope)
    B = 1 / (n * slope * kstar)
    return float(np.sqrt(n * A / B))


def screen_shortlist_hp(y_by_rank, K, n, q, delta=0.05):
    """High-probability version of Theorem 4 (Proposition 6).

    The audited null count above rank R is hypergeometric with mean
    mu = n f(R) R / K and is at least as concentrated as Binomial(n, f(R) R / K).
    Bernstein's inequality gives P(count >= mu + t) <= exp(-t^2 / (2 (mu + t/3))).
    For a fixed R the list has at least (1 - n/K) R units with probability at
    least 1 - delta whenever mu + t_delta(R) stays under the BH budget
    q R (n+1) / K - 1. No union over ranks is needed: the claim is for the one
    rank R* chosen in advance, the deepest at which it holds.
    """
    K = min(int(K), len(y_by_rank))
    f = null_fraction(y_by_rank)[:K]
    R = np.arange(1, K + 1)
    mu = n * f * R / K
    L = np.log(1 / delta)
    # solve t^2 = 2 L (mu + t/3): t = (L/3) + sqrt((L/3)^2 + 2 L mu)
    t = L / 3 + np.sqrt((L / 3) ** 2 + 2 * L * mu)
    ok = mu + t <= q * R * (n + 1) / K - 1
    if not ok.any():
        return 0.0, 0
    Rstar = int(np.nonzero(ok)[0][-1] + 1)
    return (1 - n / K) * Rstar, Rstar


# ---------------------------------------------------------------------------
# Finite-sample Theorem 4: the law of the certified list under the design.
#
# Theorem 4 evaluates the BH condition at the mean of the audited null count.
# BH itself takes the deepest rank at which the random count sits below the
# line, so the list is a first-passage event of the design's random walk along
# the score order, not a pointwise one. For a uniform audit inside the screen
# the walk has independent (Poisson) or hypergeometric (fixed-size) increments,
# so the probability that the list reaches a given size is an exact dynamic
# programme over (audited count, audited null count) along the ranks.
# ---------------------------------------------------------------------------


def list_size_probability(null_prob_by_rank, K, n, q, S, fixed_size=True):
    """P(certified list has at least S units) for a uniform audit of n among the
    top K, by exact dynamic programming over the ranks.

    null_prob_by_rank[r] is the probability that the unit at rank r is a null:
    0 or 1 when the labels are known, 1 - m(s) under a working model. With
    fixed_size the audit is a uniform random subset of size n; otherwise it is
    Poisson with rate n/K and the result mixes the fixed-size law over the
    binomial audit size.

    A test unit at pool rank r has p-value (A_r + 1) / (n + 1) with A_r the
    audited nulls above it, and BH rejects the top T_r test units whenever
    (A_r + 1) / (n + 1) <= q T_r / m. The list has at least S units iff this
    holds at some test rank with T_r >= S.
    """
    g = np.asarray(null_prob_by_rank, float)[: int(K)]
    K = len(g)
    if S <= 0:
        return 1.0
    if not fixed_size:
        from math import lgamma

        pi = n / K
        sizes = np.arange(0, K + 1)
        logw = np.array([lgamma(K + 1) - lgamma(k + 1) - lgamma(K - k + 1) for k in sizes]) + sizes * np.log(pi) + (K - sizes) * np.log1p(-pi)
        w = np.exp(logw - logw.max())
        w /= w.sum()
        return float(sum(w[k] * list_size_probability(g, K, int(k), q, S, True) for k in sizes if w[k] > 1e-6 and 0 < k < K))
    n = int(n)
    m = K - n
    if n <= 0 or m <= 0 or S > m:
        return 0.0
    P = np.zeros((n + 1, n + 1))  # (audited count c, audited null count a), not yet succeeded
    P[0, 0] = 1.0
    success = 0.0
    c = np.arange(n + 1)
    a = np.arange(n + 1)
    lo, hi = 0, 0  # rows of c that carry mass; the audited count concentrates, so the window is narrow
    for i in range(K):
        r = i + 1
        W = P[lo:hi + 1]
        p_aud = np.clip((n - c[lo:hi + 1]) / (K - i), 0.0, 1.0)
        Pa = W * p_aud[:, None]
        Pt = W - Pa
        # test unit at rank r: success if T_r = r - c >= S and (a + 1)/(n + 1) <= q T_r / m
        T = r - c[lo:hi + 1]
        ok = (T[:, None] >= S) & ((a[None, :] + 1) / (n + 1) <= q * T[:, None] / m)
        success += Pt[ok].sum()
        Pt[ok] = 0.0
        P[lo:hi + 1] = Pt
        top = min(hi + 1, n)  # audited transitions move mass one row down
        rows = top - lo
        P[lo + 1:top + 1, 1:] += Pa[:rows, :-1] * g[i]
        P[lo + 1:top + 1, :] += Pa[:rows, :] * (1 - g[i])
        hi = top
        while lo < hi and P[lo].sum() < 1e-15:
            P[lo] = 0.0
            lo += 1
    return float(success)


def list_size_quantile(null_prob_by_rank, K, n, q, delta=0.05, fixed_size=True):
    """Largest S with P(list >= S) >= 1 - delta: the list size certified with
    probability at least 1 - delta before the draw. Binary search on S."""
    lo, hi = 0, int(min(K, len(null_prob_by_rank))) - int(n)
    if list_size_probability(null_prob_by_rank, K, n, q, 1, fixed_size) < 1 - delta:
        return 0
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if list_size_probability(null_prob_by_rank, K, n, q, mid, fixed_size) >= 1 - delta:
            lo = mid
        else:
            hi = mid
    if list_size_probability(null_prob_by_rank, K, n, q, hi, fixed_size) >= 1 - delta:
        return hi
    return lo


def simulate_list_sizes(null_prob_by_rank, K, n, q, B, rng, fixed_size=True, randomised=False):
    """Monte Carlo of the same quantity: B draws of the design, with labels drawn
    from null_prob_by_rank, and the BH list size read from the counts. With
    randomised the p-values are (A_j + U_j) / (n + 1) (Proposition 7)."""
    g = np.asarray(null_prob_by_rank, float)[: int(K)]
    K = len(g)
    out = np.empty(B, dtype=int)
    for b in range(B):
        if fixed_size:
            d = np.zeros(K, bool)
            d[rng.choice(K, size=int(n), replace=False)] = True
        else:
            d = rng.uniform(size=K) < n / K
        h = rng.uniform(size=K) < g
        n_cal, m = int(d.sum()), int((~d).sum())
        if n_cal == 0 or m == 0:
            out[b] = 0
            continue
        A = np.cumsum(d & h)
        if randomised:
            p = (A[~d] + rng.uniform(size=m)) / (n_cal + 1)
            passing = np.nonzero(np.sort(p) <= q * np.arange(1, m + 1) / m)[0]
            out[b] = passing[-1] + 1 if len(passing) else 0
        else:
            T = np.arange(1, K + 1) - np.cumsum(d)
            ok = (~d) & ((A + 1) / (n_cal + 1) <= q * T / m)
            out[b] = T[ok].max() if ok.any() else 0
    return out


def make_screen_crn(n, max_K, B, rng):
    """Common random numbers coupling Monte Carlo list-size draws across candidate screens K."""
    n_cal = max(int(n), 1)
    max_small = max(min(int(max_K), 8 * n_cal), 1)
    return {
        "u_small": rng.uniform(size=(B, max_small)),
        "u_quant": np.sort(rng.uniform(size=(B, n_cal)), axis=1),
        "u_lbl": rng.uniform(size=(B, n_cal)),
        "aux_seed": int(rng.integers(0, 2**31 - 1)),
    }


def mc_list_sizes(null_prob_or_fn, K, n, q, B, rng, fixed_size=True, randomised=True, crn=None):
    """Exact O(B * n) Monte Carlo list-size sampler for a uniform audit inside top K.

    Avoids O(B * K) full-screen allocation by sampling only the n audited ranks
    and evaluating uniform order statistics only inside candidate crossing blocks.
    `null_prob_or_fn` may be a 1-D array of null probabilities in score order or
    a callable `idx -> (B, n)` returning posterior null probabilities at `idx`.
    When `crn` (from `make_screen_crn`) is supplied, couples audit rank quantiles
    and null realisations across candidate screen sizes K to eliminate Monte Carlo
    winner's-curse bias during screen selection.
    """
    K = int(K)
    if not fixed_size and not callable(null_prob_or_fn):
        return simulate_list_sizes(null_prob_or_fn, K, n, q, B, rng, fixed_size=False, randomised=randomised)
    n_cal = min(int(n), K)
    m = K - n_cal
    if n_cal <= 0 or m <= 0:
        return np.zeros(B, dtype=int)
    rng_aux = np.random.default_rng(crn["aux_seed"]) if crn is not None else rng
    if K <= 8 * n_cal:
        u_sm = crn["u_small"][:, :K] if (crn is not None and crn["u_small"].shape[1] >= K) else rng_aux.uniform(size=(B, K))
        idx = np.argpartition(u_sm, n_cal - 1, axis=1)[:, :n_cal]
        idx.sort(axis=1)
    elif crn is not None:
        idx = np.minimum((crn["u_quant"][:, :n_cal] * K).astype(np.int64), K - 1)
        bad = np.nonzero((np.diff(idx, axis=1) <= 0).any(axis=1))[0]
        for b in bad:
            idx[b] = np.sort(rng_aux.choice(K, size=n_cal, replace=False))
    else:
        idx = rng.integers(0, K, size=(B, n_cal))
        idx.sort(axis=1)
        bad = np.nonzero((np.diff(idx, axis=1) == 0).any(axis=1))[0]
        for b in bad:
            idx[b] = np.sort(rng.choice(K, size=n_cal, replace=False))

    g_cal = null_prob_or_fn(idx) if callable(null_prob_or_fn) else np.asarray(null_prob_or_fn, float)[idx]
    u_lbl = crn["u_lbl"][:, :n_cal] if crn is not None else rng.uniform(size=(B, n_cal))
    h = (u_lbl < g_cal).astype(np.int32)

    r_next = np.empty((B, n_cal + 1), dtype=np.int32)
    r_next[:, :n_cal] = idx
    r_next[:, n_cal] = K
    T_end = r_next - np.arange(n_cal + 1, dtype=np.int32)[None, :]

    A = np.zeros((B, n_cal + 1), dtype=np.int32)
    A[:, 1:] = np.cumsum(h, axis=1)
    slope = q * (n_cal + 1) / m

    if not randomised:
        T_prev = np.zeros_like(T_end)
        T_prev[:, 1:] = T_end[:, :-1]
        ok = (T_end > T_prev) & ((A + 1) <= slope * T_end + 1e-12)
        return np.where(ok, T_end, 0).max(axis=1)

    is_end = np.zeros((B, n_cal + 1), dtype=bool)
    is_end[:, :n_cal] = (h == 1)
    is_end[:, n_cal] = True

    slack_end = slope * T_end - A
    out = np.where(is_end & (slack_end >= 1.0), T_end, 0).max(axis=1)

    end_T = np.where(is_end, T_end, 0)
    prev_max = np.maximum.accumulate(end_T, axis=1)
    T_start = np.empty_like(T_end)
    T_start[:, 0] = 0
    T_start[:, 1:] = prev_max[:, :-1]

    cand_b, cand_j = np.nonzero(
        is_end & (slack_end > 0.0) & (slack_end < 1.0) & (T_end > out[:, None]) & (T_end > T_start)
    )
    if len(cand_b) == 0:
        return out

    max_C = int((T_end[cand_b, cand_j] - T_start[cand_b, cand_j]).max())
    slope_steps = slope * np.arange(1, max_C + 1, dtype=np.float64)
    for b, j in zip(cand_b, cand_j):
        t_end = int(T_end[b, j])
        if t_end <= out[b]:
            continue
        t_start = int(T_start[b, j])
        C = t_end - t_start
        u = rng_aux.uniform(size=C)
        u.sort()
        thresh = (slope * t_start - int(A[b, j])) + slope_steps[:C]
        pass_idx = np.flatnonzero(u <= thresh)
        if len(pass_idx):
            cand_out = t_start + int(pass_idx[-1]) + 1
            if cand_out > out[b]:
                out[b] = cand_out
    return out


def screen_grid(N, n_main, k_hat):
    """Candidate screen sizes combining geometric multiples of n_main and k_hat."""
    N, n_main, k_hat = int(N), int(n_main), int(k_hat)
    if N <= n_main:
        return []
    cands = set()
    for mult_n in (1.25, 1.5, 2.0, 3.0, 4.5, 7.0, 10.0, 15.0, 25.0, 40.0, 65.0, 100.0):
        K = int(min(max(round(mult_n * n_main), n_main + 1), N))
        if K > n_main:
            cands.add(K)
    if k_hat > 0:
        for mult_k in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0):
            K = int(min(max(round(mult_k * k_hat), n_main + 1), N))
            if K > n_main:
                cands.add(K)
    cands.add(N)
    return sorted(cands)


def choose_screen(null_prob_by_rank, k_hat, n, q, rng, multiples=(0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0),
                  draws=100, margin=2.0, confidence=0.8, fixed_size=True, randomised=True, quantile=None):
    """Screen size from the law of the list under a working model.

    Candidates are multiples of the plug-in BH point k_hat, each at least 2n and
    at most the pool. For each, the Monte Carlo law of the list (same draw and
    p-values as the audit that follows) gives the mean list and P(list >= margin
    granularity floors). The chosen K has the largest mean (or, with quantile,
    the largest that quantile of the simulated list, which penalises screens that
    are often empty) among the candidates that reach confidence; when none does,
    the candidate with the largest simulated yield is returned with its
    probability, and the level is not feasible. Returns (K, p_reach).
    """
    g = np.asarray(null_prob_by_rank, float)
    N = len(g)
    if N <= n:
        return N, 0.0
    grid = sorted({int(min(max(mult * k_hat, min(2 * n, N)), N)) for mult in multiples})
    best, best_mean, p_best = None, -1.0, 0.0
    best_any, best_any_val, p_any = grid[0], -1.0, 0.0
    for K in grid:
        sizes = mc_list_sizes(g, K, n, q, draws, rng, fixed_size, randomised)
        floor = (K - n) / (q * (n + 1))
        p_reach = float((sizes >= margin * floor).mean())
        value = float(sizes.mean()) if quantile is None else float(np.quantile(sizes, quantile))
        if value > best_any_val:
            best_any, best_any_val, p_any = K, value, p_reach
        if p_reach >= confidence and value > best_mean:
            best, best_mean, p_best = K, value, p_reach
    return (best, p_best) if best is not None else (best_any, p_any)


def choose_screen_bayesian(g_or_fn, N, k_hat, n, q, rng, draws=250, min_nonempty=0.25, trim_hi=0.0,
                           fixed_size=True, randomised=True, quantile=None, crn=None):
    """Direct posterior expected-shortlist screen selection over `screen_grid`.

    Maximises expected certified list size using common random numbers across K
    (optionally trimming the top `trim_hi` fraction of Monte Carlo draws, or using
    `quantile` if specified) without an artificial granularity-floor veto.
    Returns `(K_star, feasible, p_nonempty)`.
    """
    grid = screen_grid(N, n, k_hat)
    if not grid:
        return int(N), False, 0.0
    if crn is None and fixed_size:
        crn = make_screen_crn(n, grid[-1], draws, rng)
    default_compact = int(min(max(2 * max(int(k_hat), int(n)), int(n) + 1), int(N)))
    best_K, best_val, best_p_ne = default_compact, 0.0, 0.0
    cut = int(round((1.0 - trim_hi) * draws))
    for K in grid:
        sizes = mc_list_sizes(g_or_fn, K, n, q, draws, rng, fixed_size=fixed_size, randomised=randomised, crn=crn)
        if quantile is not None:
            val = float(np.quantile(sizes, quantile))
        elif trim_hi > 0:
            val = float(np.sort(sizes)[:cut].mean())
        else:
            val = float(sizes.mean())
        if val > best_val or (val == best_val and val > 0.0 and K > best_K):
            best_val = val
            best_K = K
            best_p_ne = float((sizes > 0).mean())
    return best_K, bool(best_p_ne >= min_nonempty), best_p_ne


def screen_grid_dense(N, n_main, k_hat):
    """Dense multiplicative grid of candidate screen sizes around `n_main` and `k_hat`."""
    N, n_main, k_hat = int(N), int(n_main), int(k_hat)
    if N <= n_main:
        return []
    cands = set()
    for mult_n in (1.15, 1.3, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.5, 7.5, 10.0, 14.0, 20.0, 30.0, 45.0, 70.0, 100.0, 140.0):
        K = int(min(max(round(mult_n * n_main), n_main + 1), N))
        if K > n_main:
            cands.add(K)
    if k_hat > 0:
        for mult_k in (0.4, 0.6, 0.8, 0.95, 1.1, 1.25, 1.45, 1.7, 2.0, 2.5, 3.2):
            K = int(min(max(round(mult_k * k_hat), n_main + 1), N))
            if K > n_main:
                cands.add(K)
    cands.add(N)
    return sorted(cands)


def choose_screen_feasible_trimmed(
    g_or_fn,
    N,
    k_hat,
    n,
    q,
    rng,
    draws=250,
    min_nonempty=0.15,
    trim_hi=0.10,
    fixed_size=True,
    randomised=True,
    crn=None,
):
    """Feasible upper-tail-trimmed posterior Thompson screen selection with CRN.

    Evaluates candidate screens K across `screen_grid_dense(N, n, k_hat)` using
    common random numbers (`make_screen_crn`), restricts to screens satisfying
    `P(|S_hat(K)| > 0) >= min_nonempty` whenever at least one candidate screen is
    feasible, and maximises the upper-`trim_hi`-trimmed mean certified list size.
    Returns `(K_star, feasible, p_nonempty)`.
    """
    grid = screen_grid_dense(N, n, k_hat)
    if not grid:
        return int(N), False, 0.0
    if crn is None and fixed_size:
        crn = make_screen_crn(n, grid[-1], draws, rng)
    default_compact = int(min(max(2 * max(int(k_hat), int(n)), int(n) + 1), int(N)))
    cut = max(1, int(round((1.0 - float(trim_hi)) * draws)))

    feas_best_K, feas_best_val, feas_best_p = None, -1.0, 0.0
    any_best_K, any_best_val, any_best_p = default_compact, 0.0, 0.0

    for K in grid:
        sizes = mc_list_sizes(g_or_fn, K, n, q, draws, rng, fixed_size=fixed_size, randomised=randomised, crn=crn)
        p_ne = float((sizes > 0).mean())
        val = float(np.sort(sizes)[:cut].mean()) if trim_hi > 0 else float(sizes.mean())
        if val > any_best_val or (val == any_best_val and val > 0.0 and K > any_best_K):
            any_best_val, any_best_K, any_best_p = val, K, p_ne
        if p_ne >= min_nonempty and (val > feas_best_val or (val == feas_best_val and val > 0.0 and K > feas_best_K)):
            feas_best_val, feas_best_K, feas_best_p = val, K, p_ne

    if feas_best_K is not None and feas_best_val > 0.0:
        return int(feas_best_K), True, feas_best_p
    return int(any_best_K), bool(any_best_p >= min_nonempty), any_best_p
