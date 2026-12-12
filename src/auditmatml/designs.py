"""Audit designs. A design is a vector of inclusion probabilities, one per unit."""

import numpy as np
from scipy.special import expit


def uniform_design(N, n):
    return np.full(N, n / N)


def screen_design(s, K, n):
    """Uniform audit of the K highest scores. All other units leave the pool."""
    K = min(int(K), len(s))
    pi = np.zeros(len(s))
    if K > 0:
        pi[np.argsort(-s, kind="stable")[:K]] = min(1.0, n / K)
    return pi


def banded_design(s, bands, masses):
    """Piecewise-constant design: bands are score-rank cut points, masses the
    expected number of labels in each band. Units past the last cut leave the pool."""
    pi = np.zeros(len(s))
    order = np.argsort(-s)
    start = 0
    for stop, mass in zip(bands, masses):
        if mass > stop - start:
            raise ValueError(f"band of {stop - start} units cannot take {mass} labels")
        pi[order[start:stop]] = mass / (stop - start)
        start = stop
    return pi


def tilted_screen(s, m, K, n, gamma, cap=0.5):
    """Top-K screen with pi proportional to (1 - m)^gamma inside it. gamma = 0 is
    the uniform screen, 0.5 the Neyman shape without its floor."""
    K = min(int(K), len(s))
    pi = np.zeros(len(s))
    if K == 0 or n <= 0:
        return pi
    top = np.argsort(-s, kind="stable")[:K]
    eff_cap = max(float(cap), min(1.0, n / K))
    pi[top] = water_fill(np.clip(1.0 - m[top], 0.0, 1.0) ** gamma, min(float(n), float(K)), 0.0, eff_cap)
    return pi


def water_fill(x, n, floor=0.0, cap=1.0):
    """pi = clip(lambda x, floor, cap) with sum(pi) = n, found by bisection."""
    x = np.asarray(x, float)
    m = len(x)
    if m == 0:
        return np.zeros(0, float)
    fl = np.broadcast_to(np.asarray(floor, float), m)
    cp = np.broadcast_to(np.asarray(cap, float), m)
    if (fl > cp + 1e-12).any():
        raise ValueError("floor exceeds cap")
    if n <= 0:
        if fl.sum() > 1e-9:
            raise ValueError(f"sum(floor)={fl.sum():.4g} exceeds budget {n}")
        return fl.copy()
    if n > cp.sum() + 1e-9:
        raise ValueError(f"sum(cap)={cp.sum():.4g} cannot reach budget {n}")
    if n < fl.sum() - 1e-9:
        raise ValueError(f"sum(floor)={fl.sum():.4g} exceeds budget {n}")
    pos = x > 0
    max_reach = float(np.where(pos, cp, fl).sum())
    if max_reach <= n + 1e-12:
        out = np.where(pos, cp, fl).astype(float)
        rem = float(n - cp[pos].sum())
        z = ~pos
        if z.any() and rem > fl[z].sum() + 1e-12:
            lo, hi = float(fl[z].min()), float(cp[z].max())
            for _ in range(100):
                mid = (lo + hi) / 2.0
                if np.clip(mid, fl[z], cp[z]).sum() < rem:
                    lo = mid
                else:
                    hi = mid
            out[z] = np.clip(hi, fl[z], cp[z])
        return out
    lo, hi = 0.0, 1.0
    while np.clip(hi * x, fl, cp).sum() < n:
        hi *= 2.0
    for _ in range(100):
        mid = (lo + hi) / 2.0
        if np.clip(mid * x, fl, cp).sum() < n:
            lo = mid
        else:
            hi = mid
    return np.clip(hi * x, fl, cp)


def population_threshold(s, m, pi, q, order=None):
    """Plug-in BH point: top-k size and p* = F/M under working model m."""
    if order is None:
        order = np.argsort(-s)
    keep = 1 - pi[order]
    nulls = np.cumsum(keep * (1 - m[order]))
    counts = np.cumsum(keep)
    passing = np.nonzero(nulls <= q * counts)[0]
    k = passing[-1] + 1 if len(passing) else 0
    pstar = nulls[k - 1] / keep.sum() if k else 0.0
    return k, pstar


def _water_fill_head_tail(x_head, fl_head, cp_head, n_tail: int, x_tail: float, fl_tail: float, cp_tail: float, n: float):
    """Exact O(|head|) bisection when all `n_tail` tail units share `(x_tail, fl_tail, cp_tail)`."""
    lo, hi = 0.0, 1.0
    while (np.clip(hi * x_head, fl_head, cp_head).sum() + n_tail * np.clip(hi * x_tail, fl_tail, cp_tail)) < n:
        hi *= 2.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        tot = float(np.clip(mid * x_head, fl_head, cp_head).sum()) + n_tail * float(np.clip(mid * x_tail, fl_tail, cp_tail))
        if tot < n:
            lo = mid
        else:
            hi = mid
    return np.clip(hi * x_head, fl_head, cp_head), float(np.clip(hi * x_tail, fl_tail, cp_tail))


def neyman_design(s, m, n, q, floor=0.0, cap=0.3, iterations=12, slack=10.0):
    """The constrained variance-optimal design of Theorem 2 under working model m.

    Top-k units get sqrt((1-m)(1-p*)^2 + m p*^2), the rest get p*. t* and p*
    depend on the design through the test set, so iterate to a fixed point with
    damping. The cap leaves test units above t*; at pi = 1 a whole score band
    leaves the test set and the fixed point can collapse. Units near or above t*
    keep pi >= slack / (1 + q k), so that w_j is at most q k / slack and the
    self-weight in the p-value (Lemma 2) cannot block them.
    """
    N = len(s)
    pi = uniform_design(N, n)
    order = np.argsort(-s)
    for _ in range(iterations):
        k, pstar = population_threshold(s, m, pi, q, order=order)
        if k == 0:
            return uniform_design(N, n)
        m_head = min(N, max(k, int(1.5 * k)))
        n_tail = N - m_head
        if N > 4096 and n_tail > 0 and pstar > 0.0 and (N * float(cap) > n + 1e-9) and (N * float(floor) <= n):
            top = order[:k]
            a_head = np.full(m_head, pstar**2)
            a_head[:k] = (1 - m[top]) * (1 - pstar) ** 2 + m[top] * pstar**2
            fl_head = np.full(m_head, min(cap, max(floor, slack / (1 + q * k))), dtype=float)
            w_head, w_tail = _water_fill_head_tail(
                np.sqrt(a_head), fl_head, float(cap), n_tail, float(pstar), float(floor), float(cap), float(n)
            )
            wf = np.full(N, w_tail, dtype=float)
            wf[order[:m_head]] = w_head
            pi = 0.5 * (pi + wf)
        else:
            a = np.full(N, pstar**2)
            top = order[:k]
            a[top] = (1 - m[top]) * (1 - pstar) ** 2 + m[top] * pstar**2
            lower = np.full(N, floor, dtype=float)
            lower[order[:m_head]] = min(cap, max(floor, slack / (1 + q * k)))
            pi = (pi + water_fill(np.sqrt(a), n, lower, cap)) / 2
    return pi


def draw_poisson(pi, rng):
    return rng.uniform(size=len(pi)) < pi


def draw_fixed_size(pi, n, rng, max_tries=100000):
    """Conditional Poisson (rejective) sampling: Poisson draws until the size is n."""
    for _ in range(max_tries):
        d = draw_poisson(pi, rng)
        if d.sum() == n:
            return d
    raise RuntimeError("rejective sampling did not reach the requested size")


def isotonic_fit(s, y, shrink=0.5):
    """Pool-adjacent-violators fit of P(Y=1 | s), returned as a step function.

    shrink adds that many pseudo-counts of each class to every block, so that a
    pilot cannot report a working probability of exactly 0 or 1.
    """
    order = np.argsort(s)
    xs, ys = np.asarray(s, float)[order], np.asarray(y, float)[order]
    blocks = []
    for x, v in zip(xs, ys):
        blocks.append([v, 1.0, x])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] >= blocks[-1][0] / blocks[-1][1]:
            total, count, right = blocks.pop()
            blocks[-1] = [blocks[-1][0] + total, blocks[-1][1] + count, right]
    rights = np.array([b[2] for b in blocks])
    fitted = np.array([(b[0] + shrink) / (b[1] + 2 * shrink) for b in blocks])

    def predict(t):
        return fitted[np.minimum(np.searchsorted(rights, t, side="left"), len(fitted) - 1)]

    return predict


def logistic_fit(X, y, ridge=0.01, iterations=200):
    """Logistic regression P(Y=1 | X) by Newton steps with a weak ridge.

    Columns of X are standardised inside; an intercept is added. Returns a
    predict function taking a matrix with the same columns.
    """
    X, y = np.atleast_2d(np.asarray(X, float)), np.asarray(y, float)
    if X.shape[0] == 1 and X.shape[1] == len(y) and len(y) > 1:
        X = X.T
    mu, sd = X.mean(0), X.std(0) + 1e-12
    Z = np.column_stack([np.ones(len(y)), (X - mu) / sd])
    beta = np.zeros(Z.shape[1])
    beta[0] = np.log((y.mean() + 0.01) / (1 - y.mean() + 0.01))
    for _ in range(iterations):
        p = expit(Z @ beta)
        g = Z.T @ (p - y) + ridge * beta
        h = (Z * (p * (1 - p))[:, None]).T @ Z + ridge * np.eye(len(beta))
        step = np.linalg.solve(h, g)
        beta -= step
        if np.abs(step).max() < 1e-8:
            break

    def predict(T):
        T = np.atleast_2d(np.asarray(T, float))
        if T.shape[1] != len(mu):
            T = T.T
        return expit(np.column_stack([np.ones(len(T)), (T - mu) / sd]) @ beta)

    return predict


def choose_pilot_size(N, n_labels, q0, pilot_share=0.18, max_pilot=25):
    """Compression-aware pilot size depending only on design-known (N, n_labels, q0).

    Scales the pilot cap with log2(N / 6B) so small-to-medium pools (such as N ~ 1000,
    B ~ 100) spend ~8-10 labels instead of depleting top discoveries, while large pools
    (N ~ 50,000) retain up to `max_pilot` labels. Steps down by 1-2 if doing so crosses
    an integer null boundary in (n_main + 1) * q0.
    """
    lo = min(7, max(1, int(n_labels) // 3))
    ratio = max(float(N) / max(int(n_labels), 1), 1.0)
    comp_cap = int(round(6.0 + 3.5 * np.log2(max(ratio / 6.0, 1.0))))
    hi = min(int(max_pilot), max(lo, comp_cap), max(1, int(n_labels) // 2))
    n_p = int(np.clip(round(pilot_share * n_labels), lo, hi))
    base_int = int(np.floor((n_labels - n_p + 1) * q0 + 1e-9))
    for delta in (1, 2):
        cand = n_p - delta
        if cand >= lo and int(np.floor((n_labels - cand + 1) * q0 + 1e-9)) > base_int:
            return cand
    return n_p


_SYSTEM_COUNTS_CACHE = []


def _system_multiplicity(systems):
    """Return `counts[inv]` (system multiplicity per candidate), cached by array identity."""
    for ref, mult in _SYSTEM_COUNTS_CACHE:
        if systems is ref:
            return mult
    arr = np.asarray(systems)
    _, inv, counts = np.unique(arr, return_inverse=True, return_counts=True)
    mult = counts[inv]
    if len(_SYSTEM_COUNTS_CACHE) >= 16:
        _SYSTEM_COUNTS_CACHE.pop(0)
    _SYSTEM_COUNTS_CACHE.append((systems, mult))
    return mult


def stratified_pilot(s, n_pilot, rng, u0=0.03, systems=None, sys_power=0.5):
    """Scale-free log-quantile stratified pilot without replacement.

    Partitions the rank quantile u = r / N into n_pilot equal-mass strata under
    density proportional to 1 / (u + u0), drawing one candidate per stratum so
    both the top ranks and the transition cliff are covered at any pool size N.
    When `systems` is provided, weights candidates within each stratum by
    `c_i ** (-sys_power)` (where `c_i` is pre-draw chemical-system multiplicity)
    to reduce system-complete mate-relaxation overhead.
    """
    return stratified_pilot_protected(
        s, n_pilot, rng, u0=u0, r_protect=0, systems=systems, sys_power=sys_power
    )


def tail_probe_rule(q0, max_probe=4):
    """Curtailed tail-probe parameters `(k_max, min_pos)` for primary FDR target `q0`."""
    k_max = int(max_probe)
    if k_max <= 0:
        return 0, 0
    min_pos = int(np.clip(np.ceil(k_max * (1.0 - 5.0 * float(q0))), 2, k_max))
    return k_max, min_pos


def sequential_stratified_pilot(s, n_pilot, q0, rng, label_fn, u0=0.03, systems=None, sys_power=0.5, max_probe=4):
    """Subset-consistent curtailed tail-first sequential pilot (Corollary 1).

    Pre-draws the `n_pilot` log-quantile stratified candidates ordered from head
    to tail, then queries up to `max_probe` deepest tail strata first via `label_fn`.
    If at least `min_pos` tail units are positive (halting as soon as `min_pos` is
    reached or becomes algebraically unreachable), stops the pilot early (`stopped=True`)
    so top-rank discoveries remain untouched in the test pool and the remaining budget
    calibrates `rest` without truncation. Otherwise queries the remaining pre-drawn
    strata, recovering the exact `stratified_pilot` set (`stopped=False`).
    """
    cand = stratified_pilot(s, n_pilot, rng, u0=u0, systems=systems, sys_power=sys_power)
    k_max, min_pos = tail_probe_rule(q0, max_probe=max_probe)
    if len(cand) <= k_max or k_max <= 0:
        yp = np.array([int(label_fn(int(i))) for i in cand], dtype=int)
        return cand, yp, False

    tail_cands = cand[::-1][:k_max]
    queried = {}
    pos = 0
    stopped = False
    for step, idx in enumerate(tail_cands, start=1):
        yi = int(label_fn(int(idx)))
        queried[int(idx)] = yi
        pos += yi
        rem = k_max - step
        if pos >= min_pos:
            stopped = True
            break
        if pos + rem < min_pos:
            break

    if stopped:
        pilot = np.array(list(queried.keys()), dtype=int)
        yp = np.array(list(queried.values()), dtype=int)
        return pilot, yp, True

    yp = np.array([queried[int(i)] if int(i) in queried else int(label_fn(int(i))) for i in cand], dtype=int)
    return cand, yp, False


def monotone_logit_rank_fit(s_all, s_fit, y, ridge=0.05, intercept_ridge=0.02, clip_quantile=0.90):
    """Monotone non-increasing Bayesian logistic working model on clipped logit-rank.

    Fits P(Y=1 | u) = expit(beta_0 + beta_1 z(u)) projected onto the monotone
    cone beta_1 <= 0, where z(u) standardises logit(min(u, clip_quantile)).
    Attaches `predict.posterior_null_fn(t_ordered, draws, rng)` returning a fast
    indexer over Laplace posterior draws truncated to beta_1 <= 0.
    """
    s_all = np.asarray(s_all, float)
    N = len(s_all)
    srt = np.sort(s_all)

    def feat(t):
        r = N - np.searchsorted(srt, np.asarray(t, float), side="left")
        u = np.clip((r - 0.5) / N, 0.5 / N, 1.0 - 0.5 / N)
        uc = np.minimum(u, clip_quantile)
        return np.log(uc / (1.0 - uc))

    x = feat(s_fit)
    y = np.asarray(y, float)
    mu = float(x.mean()) if len(x) else 0.0
    sd = max(float(x.std()), 0.25) if len(x) else 1.0
    z = (x - mu) / sd
    Z = np.column_stack([np.ones(len(y)), z])

    p0 = (y.sum() + 0.5) / (len(y) + 1.0)
    beta_prior = np.array([np.log(p0 / (1.0 - p0)), -1.0])
    prec = np.diag([intercept_ridge, ridge])
    beta = beta_prior.copy()

    for _ in range(50):
        p = expit(Z @ beta)
        grad = Z.T @ (p - y) + prec @ (beta - beta_prior)
        H = (Z * (p * (1.0 - p))[:, None]).T @ Z + prec
        step = np.linalg.solve(H, grad)
        beta = beta - step
        if beta[1] > 0.0:
            beta[1] = 0.0
        if np.abs(step).max() < 1e-7:
            break

    if beta[1] == 0.0 and len(y) > 0:
        for _ in range(25):
            p = expit(beta[0] * np.ones(len(y)))
            g0 = (p - y).sum() + prec[0, 0] * (beta[0] - beta_prior[0])
            h0 = (p * (1.0 - p)).sum() + prec[0, 0]
            beta[0] -= g0 / h0

    p_fin = expit(Z @ beta)
    H_fin = (Z * (p_fin * (1.0 - p_fin))[:, None]).T @ Z + prec
    cov = np.linalg.inv(H_fin)

    def predict(t):
        zt = (feat(t) - mu) / sd
        return expit(beta[0] + beta[1] * zt)

    def posterior_null_fn(t_ordered, draws, rng):
        zt = (feat(t_ordered) - mu) / sd
        samples = rng.multivariate_normal(beta, cov, size=draws)
        samples[:, 1] = np.minimum(samples[:, 1], 0.0)
        b0 = samples[:, 0:1]
        b1 = samples[:, 1:2]
        return lambda idx: 1.0 - expit(b0 + b1 * zt[idx])

    predict.posterior_null_fn = posterior_null_fn
    return predict


def platt_fit(s, y, **kw):
    """Two-parameter logistic fit of P(Y=1 | s)."""
    fit = logistic_fit(np.asarray(s, float)[:, None], y, **kw)
    return lambda t: fit(np.asarray(t, float)[:, None])


def log_rank_fit(s_all, s_fit, y, **kw):
    """Logistic fit of P(Y=1 | log rank quantile of s within the pool s_all).

    The rank transform makes the model's shape follow the pool rather than the
    score's units, which predicts the certifiable region better from a pilot.
    Returns a predict function on raw scores.
    """
    s_all = np.asarray(s_all, float)
    sorted_desc = np.sort(s_all)[::-1]

    def feature(t):
        t = np.asarray(t, float)
        rank = len(s_all) - np.searchsorted(np.sort(s_all), t, side="left")
        return np.log(rank / len(s_all) + 1e-4)[:, None]

    fit = logistic_fit(feature(np.asarray(s_fit, float)), y, **kw)
    return lambda t: fit(feature(t))


def fdp_log_variance(pi, H, region):
    """First-order design variance of log FDP-hat at a fixed threshold.

    H marks nulls above the threshold and region marks all units above it,
    both on the fixed pool (Theorem 2, equation for V).
    """
    w = (1 - pi) / pi
    F = ((1 - pi) * H).mean()
    M = (1 - pi).mean()
    G = ((1 - pi) * region).mean()
    c = w * H / F - 1 / (pi * M) + region / G
    return (pi * (1 - pi) * c**2).sum() / len(pi) ** 2


def carried_model(s_old_pool, s_old_labelled, y_old, s_new_pool, **kw):
    """P(stable) for a new pool from an earlier round's labels.

    Logistic fit of the label on the log rank quantile of the score within the
    earlier round's own pool, read at the new pool's units' quantiles within the new
    pool. The rank scale carries the shape of the null fraction down the ranking from
    one pool to the next even when the pools differ in size. Fixed before the new
    round's draw, so the new round's audit is covered by Theorem 1.
    """
    def feature(pool, t):
        srt = np.sort(np.asarray(pool, float))
        rank = len(srt) - np.searchsorted(srt, np.asarray(t, float), side="left")
        return np.log(np.maximum(rank, 1) / len(srt) + 1e-4)[:, None]

    fit = logistic_fit(feature(s_old_pool, s_old_labelled), y_old, **kw)
    return fit(feature(s_new_pool, s_new_pool))


def lcb_score(scores_matrix, lam=1.0, winsor_min=True):
    """Label-free epistemic lower-confidence-bound (LCB) ensemble score.

    Given an (N, M) matrix of candidate scores across M predictors (higher is more
    promising), computes mu_i - lam * sigma_i so high-disagreement out-of-distribution
    extrapolations are demoted below agreed-upon discoveries before any audit draw
    (preserving exact finite-sample FDR control by Theorem 1). When `winsor_min=True`
    and M >= 4, clamps each candidate's single lowest outlier to its second-lowest
    model score s_{i,(2)} so one lagging model family cannot veto agreed discoveries.
    """
    X = np.asarray(scores_matrix, dtype=float)
    if X.ndim == 1:
        return X.copy()
    if X.ndim != 2 or X.shape[1] == 0:
        raise ValueError("scores_matrix must have shape (N, M) with M >= 1")
    keep_cols = ~np.isnan(X).all(axis=0)
    X = X[:, keep_cols].copy()
    if X.shape[1] == 0:
        raise ValueError("all columns in scores_matrix are NaN")
    if np.isnan(X).any():
        col_min = np.nanmin(X, axis=0)
        nan_rows, nan_cols = np.nonzero(np.isnan(X))
        X[nan_rows, nan_cols] = col_min[nan_cols]
    if X.shape[1] == 1:
        return X[:, 0]
    if winsor_min and X.shape[1] >= 4:
        second_min = np.partition(X, 1, axis=1)[:, 1:2]
        X = np.maximum(X, second_min)
    return X.mean(axis=1) - float(lam) * X.std(axis=1)


def choose_pilot_size_intbh(N: int, B: int, q0: float, pilot_share: float = 0.18, max_pilot: int = 25) -> int:
    """Integer-BH granularity-aware pilot cap.

    Caps `n_pilot` so `(B - n_pilot + 1) * q0 >= 1.0` whenever `(B - lo + 1) * q0 >= 1.0`,
    preventing pilot allocation from pushing the main calibration set across an integer
    multiple of `1 / q0`.
    """
    N, B = int(N), int(B)
    if B <= 2 or N <= B:
        return 0
    lo = min(6, max(1, B // 3)) if (B - 6 + 1) * float(q0) >= 2.0 else min(4, max(1, B // 4))
    raw = int(round(pilot_share * B))
    cap_bh = int(np.floor(B + 1.0 - 1.0 / float(q0) + 1e-9))
    if cap_bh >= lo:
        n_p = min(max_pilot, max(lo, min(raw, cap_bh)))
    else:
        n_p = min(max_pilot, lo)
    return min(n_p, B - 1, max(0, N - B - 1))


def stratified_pilot_protected(s, n_pilot: int, rng, u0: float = 0.03, r_protect: int = 0, systems=None, sys_power: float = 0.5) -> np.ndarray:
    """Crown-jewel-protected log-quantile stratified pilot without replacement.

    Reserves the top `r_protect` candidates untouched in the unlabelled pool while
    partitioning `[r_protect, N)` into `n_pilot` equal-mass strata under `1 / (u + u0)`.
    """
    s = np.asarray(s, dtype=float)
    N = len(s)
    r_prot = 0 if int(r_protect) <= 0 else min(int(r_protect), max(0, N - int(n_pilot) - 2))
    n_pilot = min(int(n_pilot), N - r_prot)
    if n_pilot <= 0:
        return np.zeros(0, dtype=int)
    order = np.argsort(-s, kind="stable")
    avail = np.arange(r_prot, N, dtype=int)
    u = (avail + 1.0) / float(N)
    w = 1.0 / (u + float(u0))
    cdf = np.cumsum(w)
    cdf /= cdf[-1]
    if systems is not None and sys_power > 0:
        mw = (1.0 / (_system_multiplicity(systems) ** sys_power))[order]
        wmw = w * mw[avail]
    else:
        wmw = w
    edges = np.linspace(0.0, 1.0, n_pilot + 1)
    picks = np.empty(n_pilot, dtype=int)
    used_avail = np.zeros(len(avail), dtype=bool)
    for k in range(n_pilot):
        lo_i = int(np.searchsorted(cdf, edges[k], side="left"))
        hi_i = min(max(int(np.searchsorted(cdf, edges[k + 1], side="left")), lo_i), len(avail) - 1)
        rel = np.flatnonzero(~used_avail[lo_i : hi_i + 1]) + lo_i
        if len(rel) == 0:
            rel = np.flatnonzero(~used_avail)
        cw = wmw[rel]
        sel_pos = int(rel[int(rng.choice(len(rel), p=cw / cw.sum()))])
        used_avail[sel_pos] = True
        picks[k] = int(avail[sel_pos])
    return order[picks]


def dyadic_pilot_order(indices: list[int]) -> list[int]:
    """Breadth-first dyadic midpoint permutation spanning the rank range in minimal steps."""
    m = len(indices)
    if m <= 2:
        return list(indices)
    out = []
    queue = [(0, m - 1)]
    seen = set()
    for end_i in (0, m - 1):
        out.append(indices[end_i])
        seen.add(end_i)
    while queue:
        lo, hi = queue.pop(0)
        if hi - lo <= 1:
            continue
        mid = (lo + hi) // 2
        if mid not in seen:
            out.append(indices[mid])
            seen.add(mid)
        queue.append((lo, mid))
        queue.append((mid, hi))
    for i in range(m):
        if i not in seen:
            out.append(indices[i])
    return out


def dual_cone_logit_fit(
    s_all,
    s_fit,
    y,
    ridge_logit: float = 0.06,
    ridge_lin: float = 0.60,
    intercept_ridge: float = 0.04,
    clip_quantile: float = 0.92,
    s_sorted=None,
):
    """Dual-basis monotone non-increasing Bayesian logistic working model.

    Fits `P(Y=1 | u) = expit(b0 + b1 * z_logit(u) + b2 * z_lin(u))` over the
    monotone cone `b1 <= 0, b2 <= 0`, combining heavy-tailed log-odds decay (`b1`)
    with sharp finite-rank cliff curvature (`b2`, strongly shrunk toward 0 on small
    pilots via `ridge_lin`). Attaches `predict.posterior_null_fn(t_ordered, draws, rng)`.
    """
    s_all = np.asarray(s_all, dtype=float)
    N = len(s_all)
    srt = np.sort(s_all) if s_sorted is None else np.asarray(s_sorted, dtype=float)

    def _raw_feats(t):
        r = N - np.searchsorted(srt, np.asarray(t, dtype=float), side="left")
        u = np.clip((r - 0.5) / N, 0.5 / N, 1.0 - 0.5 / N)
        uc = np.minimum(u, clip_quantile)
        return np.log(uc / (1.0 - uc)), u

    x1, x2 = _raw_feats(s_fit)
    y = np.asarray(y, dtype=float)
    mu1 = float(x1.mean()) if len(x1) else 0.0
    sd1 = max(float(x1.std()), 0.25) if len(x1) else 1.0
    mu2 = float(x2.mean()) if len(x2) else 0.5
    sd2 = max(float(x2.std()), 0.10) if len(x2) else 0.289

    z1 = (x1 - mu1) / sd1
    z2 = (x2 - mu2) / sd2
    Z = np.column_stack([np.ones(len(y)), z1, z2])

    p0 = (y.sum() + 0.5) / (len(y) + 1.0)
    beta_prior = np.array([np.log(p0 / (1.0 - p0)), -1.0, 0.0])
    prec = np.diag([intercept_ridge, ridge_logit, ridge_lin])
    beta = beta_prior.copy()

    for _ in range(60):
        p = expit(Z @ beta)
        grad = Z.T @ (p - y) + prec @ (beta - beta_prior)
        H = (Z * (p * (1.0 - p))[:, None]).T @ Z + prec
        step = np.linalg.solve(H, grad)
        beta_new = beta - step
        beta_new[1] = min(beta_new[1], 0.0)
        beta_new[2] = min(beta_new[2], 0.0)
        active = np.array([True, beta_new[1] < 0.0 or grad[1] > 0.0, beta_new[2] < 0.0 or grad[2] > 0.0])
        if not active.all():
            Za = Z[:, active]
            pa = prec[np.ix_(active, active)]
            ga = Za.T @ (p - y) + pa @ (beta[active] - beta_prior[active])
            Ha = (Za * (p * (1.0 - p))[:, None]).T @ Za + pa
            beta_sub = beta.copy()
            beta_sub[active] = beta[active] - np.linalg.solve(Ha, ga)
            beta_sub[1] = min(beta_sub[1], 0.0)
            beta_sub[2] = min(beta_sub[2], 0.0)
            beta_new = beta_sub
        if np.abs(beta_new - beta).max() < 1e-7:
            beta = beta_new
            break
        beta = beta_new

    p_fin = expit(Z @ beta)
    H_fin = (Z * (p_fin * (1.0 - p_fin))[:, None]).T @ Z + prec
    cov = np.linalg.inv(H_fin)

    def predict(t):
        f1_t, f2_t = _raw_feats(t)
        return expit(beta[0] + beta[1] * ((f1_t - mu1) / sd1) + beta[2] * ((f2_t - mu2) / sd2))

    def posterior_null_fn(t_ordered, draws, rng):
        f1_t, f2_t = _raw_feats(t_ordered)
        zt1 = (f1_t - mu1) / sd1
        zt2 = (f2_t - mu2) / sd2
        samples = rng.multivariate_normal(beta, cov, size=draws)
        samples[:, 1] = np.minimum(samples[:, 1], 0.0)
        samples[:, 2] = np.minimum(samples[:, 2], 0.0)
        b0 = samples[:, 0:1]
        b1 = samples[:, 1:2]
        b2 = samples[:, 2:3]
        return lambda idx: 1.0 - expit(b0 + b1 * zt1[idx] + b2 * zt2[idx])

    predict.posterior_null_fn = posterior_null_fn
    return predict


def run_shell_peel(
    s_j: np.ndarray,
    B: int,
    q: float,
    rng_pilot,
    query_fn,
    systems=None,
    sys_power: float = 0.5,
) -> tuple[np.ndarray, int]:
    """Outside-in geometric shell peeler for single-error starvation `(B + 1) * q < 2.0`.

    Peels geometric outer shells `(K_next, K_cur]` (`K_next = round(0.68 * K_cur)`)
    using 1 probe per shell until hitting a positive (`y == 1`) or reaching `max_probes`,
    bisecting the upper half of the boundary shell when `(B - max_probes + 1) * q < 1.5`.
    Every queried probe leaves `rest` permanently (Corollary 1) with zero head deletion.
    """
    N = len(s_j)
    order_all = np.argsort(-s_j, kind="stable")
    if systems is not None and sys_power > 0:
        mult_w = (1.0 / (_system_multiplicity(systems) ** sys_power))[order_all]
    else:
        mult_w = np.ones(N, dtype=float)

    max_probes = min(4, max(2, B // 4))
    if (B - 2 + 1) * float(q) >= 1.0:
        max_for_bh1 = int(np.floor(B + 1.0 - 1.0 / float(q) + 1e-9))
        max_probes = max(2, min(max_probes, max_for_bh1))
    max_probes = min(max_probes, max(0, B - 1), max(0, N - B - 1))
    if max_probes <= 0:
        return np.zeros(0, dtype=int), N

    queried_idx = []
    queried_ranks = set()
    used_rank_mask = np.zeros(N, dtype=bool)

    def _probe_range(r_lo: int, r_hi: int) -> int:
        cands = np.flatnonzero(~used_rank_mask[r_lo:r_hi]) + r_lo
        if len(cands) == 0:
            return 1
        w = mult_w[cands]
        pick_r = int(cands[int(rng_pilot.choice(len(cands), p=w / w.sum()))])
        queried_ranks.add(pick_r)
        used_rank_mask[pick_r] = True
        idx = int(order_all[pick_r])
        queried_idx.append(idx)
        return int(query_fn(idx))

    K_min = max(B + 2, int(round(1.35 * B)))
    K_cur = N

    if N > 14 * B and len(queried_idx) < max_probes:
        y_far = _probe_range(14 * B, N)
        if y_far == 1 and len(queried_idx) < max_probes:
            y_far2 = _probe_range(max(14 * B, int(0.55 * N)), N)
            if y_far2 == 1:
                pilot = np.array(queried_idx, dtype=int)
                return pilot, N - len(pilot)
        K_cur = min(N, 14 * B)

    need_two_pos = ((B - max_probes + 1) * float(q) < 1.5) and (max_probes >= 3)

    while len(queried_idx) < max_probes and K_cur > K_min:
        K_next = max(K_min, int(round(0.68 * K_cur)))
        if K_cur - K_next < 2:
            break
        yi = _probe_range(K_next, K_cur)
        if yi == 1:
            if (not need_two_pos) or (len(queried_idx) >= max_probes):
                break
            k_mid_shell = (K_next + K_cur) // 2
            yi2 = _probe_range(max(K_next, k_mid_shell), K_cur)
            if yi2 == 1:
                break
            K_cur = max(K_min, k_mid_shell)
            break
        else:
            K_cur = K_next

    pilot = np.array(queried_idx, dtype=int)
    below_cur = sum(1 for r in queried_ranks if r < K_cur)
    K_star = max(B - len(pilot) + 1, K_cur - below_cur)
    return pilot, int(K_star)



def compute_pool_lcb_scores(pool_df, sc_df, lam=1.0, seed=4):
    """Zero-label epistemic LCB across all available MLIP hull-distance columns."""
    sc_df = sc_df.reindex(pool_df.index)
    ehull_cols = [c for c in sc_df.columns if c.startswith("e_hull_")]
    if ehull_cols:
        mat = -sc_df[ehull_cols].to_numpy(float)
        valid = np.isfinite(mat).any(axis=1)
        raw = np.full(len(sc_df), np.nan, dtype=float)
        if valid.any():
            raw[valid] = lcb_score(
                mat[valid],
                lam=lam,
                winsor_min=(mat.shape[1] >= 5),
            )
        floor = float(np.nanmin(raw) - 1.0) if np.isfinite(raw).any() else -1.0
        base_s = np.where(np.isfinite(raw), raw, floor)
    else:
        sc = sc_df["score"]
        base_s = sc.fillna(sc.min() - 1.0).to_numpy(float)
    return base_s + 1e-9 * np.random.default_rng(seed).uniform(size=len(base_s))
