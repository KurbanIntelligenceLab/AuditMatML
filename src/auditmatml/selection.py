"""Weighted conformalized selection (Algorithm 1 of Jin and Candes, arXiv 2307.09291).

Uses the non-randomised p-values of their equation (5), with ties counted
against the unit. Low scores are promising: a test unit is selected when few
calibration nulls score below it.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit
from scipy.stats import norm, rankdata


@dataclass
class WCSResult:
    selected: np.ndarray
    first_step: np.ndarray
    pvalues: np.ndarray
    evalues: np.ndarray = None


def binary_scores(s, y):
    """Clipped score for Y in {0, 1}: V(x, y) = M y - s(x), selecting Y = 1.

    Returns (V(x, y), V(x, 0)). M exceeds 2 max|s| so that every non-null
    calibration unit scores above every test unit.
    """
    s = np.asarray(s, dtype=float)
    big = 2 * np.abs(s).max() + 1
    return big * np.asarray(y, dtype=float) - s, -s


def conformal_pvalues(v_cal, w_cal, vhat, w_test, u=None):
    """Weighted conformal p-values, equation (5), with ties counted against the
    unit. With u (one uniform per test unit) the randomised form of equation (4)
    of Jin and Candes (JMLR 2023): the self weight and the tied calibration mass
    enter multiplied by u_j, so a null p-value is exactly uniform on its block."""
    order = np.argsort(v_cal)
    sorted_v = v_cal[order]
    cum = np.concatenate([[0.0], np.cumsum(w_cal[order])])
    below = cum[np.searchsorted(sorted_v, vhat, side="right")]
    if u is None:
        return (below + w_test) / (cum[-1] + w_test)
    strict = cum[np.searchsorted(sorted_v, vhat, side="left")]
    return (strict + np.asarray(u, float) * (below - strict + w_test)) / (cum[-1] + w_test)


def bh_threshold_count(p, q):
    """Number of rejections of BH at level q."""
    m = len(p)
    passing = np.nonzero(np.sort(p) <= q * np.arange(1, m + 1) / m)[0]
    return passing[-1] + 1 if len(passing) else 0


def weighted_bh(v_cal, w_cal, vhat, w_test, q):
    """BH on the weighted p-values. Fast, but not finite-sample valid."""
    p = conformal_pvalues(v_cal, w_cal, vhat, w_test)
    k = bh_threshold_count(p, q)
    return np.sort(np.argsort(p)[:k]), p


def conformal_bh(v_cal, vhat, q, u=None):
    """BH at level q on conformal p-values with equal weights: the certified list
    of a uniform audit inside a screen. With u the p-values are randomised,
    (A_j + u_j) / (n + 1) without ties, and the list contains the deterministic
    one (Proposition 7: FDR at most q on any fixed pool under a uniform Poisson or
    fixed-size design). Returns the selected test positions and the p-values."""
    v_cal, vhat = np.asarray(v_cal, float), np.asarray(vhat, float)
    p = conformal_pvalues(v_cal, np.ones(len(v_cal)), vhat, np.ones(len(vhat)), u)
    k = bh_threshold_count(p, q)
    return np.sort(np.argsort(p, kind="stable")[:k]), p


def _auxiliary_sizes(v_cal, w_cal, vhat, w_test, q, candidates, p_cand=None):
    """|R_{j->0}| for each candidate j.

    Sorted by vhat, the auxiliary p-values of equation (6) stay sorted for every
    j, since j only adds w_j to the units at or above it. For t > pos, the step-up
    condition (A[t] + w_j) / (W + w_j) <= q (t + 1) / m rearranges to w_j <= B3[t]
    with B3 independent of j, so suffix-maximum binary search resolves interior
    candidates in O(m log m) while remaining exact on boundary ties.
    """
    candidates = np.asarray(candidates, dtype=int)
    if len(candidates) == 0:
        return np.zeros(0, dtype=int)
    m = len(vhat)
    W = float(w_cal.sum())
    order = np.argsort(vhat, kind="stable")
    sorted_vhat = vhat[order]
    cal_order = np.argsort(v_cal)
    cum = np.concatenate([[0.0], np.cumsum(w_cal[cal_order])])
    A = cum[np.searchsorted(v_cal[cal_order], sorted_vhat, side="right")]
    position = np.empty(m, dtype=int)
    position[order] = np.arange(m)

    limit = int(np.searchsorted(A, q * (W + w_test.max()), side="right"))
    sizes = np.ones(len(candidates), dtype=int)
    if limit == 0:
        return sizes

    t_all = np.arange(limit)
    frac3 = q * (t_all + 1.0) / m
    denom3 = 1.0 - frac3
    B3 = np.where(denom3 > 1e-15, (frac3 * W - A[:limit]) / np.maximum(denom3, 1e-15), np.inf)
    # Suffix maximum S3[u] = max_{v >= u} B3[v] (monotone non-increasing)
    S3 = np.maximum.accumulate(B3[::-1])[::-1]
    neg_S3 = -S3

    cand_pos = position[candidates]
    cand_w = w_test[candidates]
    has_after = (cand_pos + 1 < limit) & (S3[np.minimum(cand_pos + 1, limit - 1)] >= cand_w)
    if has_after.any():
        # Last index u in [0, limit-1] with S3[u] >= w_j <=> neg_S3[u] <= -w_j
        u_last = np.searchsorted(neg_S3, -cand_w[has_after], side="right") - 1
        sizes[has_after] = u_last + 1

    # When ~has_after, sizes[idx] <= pos + 1; if p_cand > q (pos + 1) / m it can never pass step 1.
    rem_mask = ~has_after
    if p_cand is not None:
        rem_mask = rem_mask & (p_cand <= q * (cand_pos + 1.0) / m + 1e-15)
    rem_idx = np.nonzero(rem_mask)[0]
    for idx in rem_idx:
        j = candidates[idx]
        pos = int(cand_pos[idx])
        upper = min(pos, limit)
        if upper <= 0:
            continue
        first_tie = int(np.searchsorted(sorted_vhat, vhat[j], side="left"))
        t = t_all[:upper]
        wj = float(cand_w[idx])
        aux = (A[:upper] + wj * (t >= first_tie)) / (W + wj)
        passing = aux <= q * (t + 2) / m
        hits = np.nonzero(passing)[0]
        if len(hits):
            sizes[idx] = int(hits[-1]) + 2
    return sizes


def _prune(values):
    """Largest r with #{values <= r} >= r, and the mask of values at or below it."""
    if len(values) == 0:
        return np.zeros(0, dtype=bool)
    ordered = np.sort(values)
    r = np.arange(1, len(values) + 1)
    passing = np.nonzero(np.searchsorted(ordered, r, side="right") >= r)[0]
    rstar = int(passing[-1] + 1) if len(passing) else 0
    return values <= rstar


def wcs(v_cal, w_cal, vhat, w_test, q, prune="dtm", rng=None):
    """Run WCS at level q with pruning 'dtm', 'hete' or 'homo'."""
    v_cal, w_cal = np.asarray(v_cal, float), np.asarray(w_cal, float)
    vhat, w_test = np.asarray(vhat, float), np.asarray(w_test, float)
    m = len(vhat)
    p = conformal_pvalues(v_cal, w_cal, vhat, w_test)
    candidates = np.nonzero(p <= q)[0]
    sizes = _auxiliary_sizes(v_cal, w_cal, vhat, w_test, q, candidates, p_cand=p[candidates])
    keep = p[candidates] <= q * sizes / m
    first, first_sizes = candidates[keep], sizes[keep].astype(float)
    # deterministic pruning is e-BH on these e-values: m / (q |R_j|) on the
    # first-step set, 0 elsewhere; each null one has expectation at most 1
    evalues = np.zeros(m)
    evalues[first] = m / (q * first_sizes)
    if prune == "dtm":
        mask = _prune(first_sizes)
    elif prune == "hete":
        mask = _prune(first_sizes * rng.uniform(size=len(first)))
    elif prune == "homo":
        mask = _prune(first_sizes * rng.uniform())
    else:
        raise ValueError(prune)
    return WCSResult(first[mask], first, p, evalues)


FORBIDDEN_NON_ML_KEYS = frozenset({
    "pbe_d3bj",
    "pbe_pm_delta",
    "hle17",
    "hse06_10hf",
    "gfn2_xtb",
    "xtb_delta_hgbdt",
    "sp_top5",
    "sp_top1",
    "f1",
    "cheap_f1",
})

_DERIVED_ENSEMBLE_KEYS = frozenset({
    "consensus",
    "lcb",
    "ensemble_mptrj",
    "ensemble_mptrj_lcb",
    "ensemble_open",
    "ensemble_open_lcb",
    "consensus_oc",
    "lcb_oc",
    "consensus_ml",
    "lcb_ml",
    "consensus_2d",
    "lcb_2d",
})


def extract_screen_feature_matrix(scores_dict: dict, pool_indices: np.ndarray, s_init_pool: np.ndarray) -> np.ndarray | None:
    """Build a zero-label permutation-equivariant rank-normal feature matrix on `pool_indices`.

    Columns: `[z(s_init_pool), z(median_base), z(-IQR_base), z(model_1), ..., z(model_M)]`,
    retaining all zero-cost ML and physical/stoichiometric descriptors while strictly
    excluding paid quantum surrogates (`FORBIDDEN_NON_ML_KEYS`) and redundant ensemble
    summaries. Depends exclusively on the unordered index set `pool_indices` (such as
    `S = C u T` or `S u P_tau`, never distinguishing `C` from `T`).
    """
    K = len(pool_indices)
    if K < 18:
        return None
    skip = FORBIDDEN_NON_ML_KEYS | _DERIVED_ENSEMBLE_KEYS
    base_keys = [k for k in sorted(scores_dict.keys()) if k not in skip]
    if len(base_keys) < 2:
        return None

    base_raw = []
    for k in base_keys:
        v = np.asarray(scores_dict[k], dtype=float)[pool_indices]
        if np.all(np.isfinite(v)) and np.ptp(v) > 1e-12:
            base_raw.append(v)
    if len(base_raw) < 2:
        return None

    def _to_rn(vec):
        r = rankdata(vec, method="average")
        return norm.ppf(np.clip((r - 0.5) / K, 1e-4, 1.0 - 1e-4))

    Z_models = np.column_stack([_to_rn(v) for v in base_raw])
    z_med = _to_rn(np.median(Z_models, axis=1))
    iqr = np.percentile(Z_models, 75, axis=1) - np.percentile(Z_models, 25, axis=1)
    z_agree = _to_rn(-iqr if np.ptp(iqr) > 1e-12 else -Z_models.std(axis=1))
    z_init = _to_rn(s_init_pool)
    return np.column_stack([z_init, z_med, z_agree, Z_models])


def pu_logit_sym_optcs(
    s_init_pool: np.ndarray,
    X_screen: np.ndarray | None,
    cal_local_mask: np.ndarray,
    y_cal: np.ndarray,
    l2_reg: float = 6.0,
    l1_se: float = 0.55,
    X_pilot: np.ndarray | None = None,
    y_pilot: np.ndarray | None = None,
    *,
    pilot_rel_floor: float = 0.65,
    screen_gain_margin: float = -0.01,
    strong_scr_gain: float = 0.04,
    strong_pil_floor: float = 0.35,
    max_rho_no_pilot: float = 0.55,
    max_rho_with_pilot: float = 0.82,
    pilot_weight_mult: float = 1.15,
) -> np.ndarray:
    """Positive-contrasted elastic-net PU logistic refinement inside uniform screen `S = C u T`.

    Contrasts audited positives `C_1 = {i in C : y_i = 1}` against the pooled unconfirmed
    set `U_0 = S \\ C_1 = C_0 u T` via non-negative elastic-net logistic regression centered
    at `w_prior = e_0` (`z(s_init_pool)`), optionally augmented with exact binary labels
    `(X_pilot, y_pilot)` from the disjoint excluded pilot `P_tau` (`P_tau n S = empty`).
    Screens out weak/legacy predictors whose separation on the untruncated pilot `P_tau`
    or in-screen contrast `(C_1, U_0)` lags `z(s_init_pool)`, and skips unanchored
    refinement when screen purity `|C_1| / |C|` already saturates the screen.

    Finite-sample FDR guarantee (Theorem 7 + Corollary 1):
      Conditional on `(P_tau, y_{P_tau}, S, T')` where `T' c S` has size `m - 1` and
      `W = S \\ T'` has size `n + 1`, let `W_1 = {i in W : y_i = 1}` and `U_0^{(W)} = S \\ W_1`.
      Whenever the left-out unit `L in W` is a true null (`y_L = 0`), `C_1 = W_1`,
      `U_0 = U_0^{(W)}`, `|C| = n`, and `(X_pilot, y_pilot)` is fixed outside `S`, so
      all feature-screening statistics and `s_screen` equal a single `L`-invariant vector
      across all null realizations of `L`, and conformal BH controls unconditional
      `E[FDP] <= q` in exact finite samples.
    """
    if X_screen is None:
        return s_init_pool
    K, M = X_screen.shape
    cal_idx = np.nonzero(cal_local_mask)[0]
    n_cal = max(len(cal_idx), 1)
    c1_idx = cal_idx[np.asarray(y_cal, dtype=int) == 1]
    n_pos_scr = len(c1_idx)
    n_u0 = K - n_pos_scr
    rho_scr = float(n_pos_scr) / float(n_cal)

    has_pilot = (
        X_pilot is not None
        and y_pilot is not None
        and len(y_pilot) >= 4
        and (0 < int(np.sum(y_pilot)) < len(y_pilot))
    )
    if (not has_pilot) and (n_cal >= 18) and (rho_scr > max_rho_no_pilot):
        return s_init_pool
    if has_pilot and (rho_scr > max_rho_with_pilot):
        return s_init_pool

    n_pos_pil = int(np.sum(y_pilot)) if has_pilot else 0
    n_tot_pos = n_pos_scr + n_pos_pil

    if n_tot_pos < 6 or n_u0 < 12:
        return s_init_pool
    if (not has_pilot) and (n_pos_scr < 8 or n_u0 < 14):
        return s_init_pool

    y_pu = np.zeros(K, dtype=float)
    y_pu[c1_idx] = 1.0
    u0_mask = y_pu < 0.5
    if n_pos_scr > 0 and u0_mask.any():
        delta_scr = X_screen[c1_idx].mean(axis=0) - X_screen[u0_mask].mean(axis=0)
    else:
        delta_scr = np.zeros(M, dtype=float)
    delta_scr_0 = float(delta_scr[0])

    keep_cols = np.ones(M, dtype=bool)
    if has_pilot:
        yp_b = np.asarray(y_pilot, dtype=int) == 1
        delta_pil = X_pilot[yp_b].mean(axis=0) - X_pilot[~yp_b].mean(axis=0)
        delta_pil_0 = max(float(delta_pil[0]), 0.0)
        for j in range(1, M):
            pil_ok = delta_pil[j] >= pilot_rel_floor * delta_pil_0
            scr_ok = delta_scr[j] >= delta_scr_0 + screen_gain_margin
            strong_ok = (delta_scr[j] >= delta_scr_0 + strong_scr_gain) and (
                delta_pil[j] >= strong_pil_floor * delta_pil_0
            )
            if not ((pil_ok and scr_ok) or strong_ok):
                keep_cols[j] = False
    else:
        for j in range(1, M):
            if delta_scr[j] < delta_scr_0 + screen_gain_margin:
                keep_cols[j] = False

    if not keep_cols[1:].any():
        return s_init_pool

    sw_scr = np.where(y_pu > 0.5, 1.0, float(n_pos_scr) / float(n_u0)) if n_pos_scr > 0 else np.zeros(K, dtype=float)

    if has_pilot:
        yp_f = np.asarray(y_pilot, dtype=float)
        n_neg_pil = max(len(yp_f) - n_pos_pil, 1)
        sw_pil = float(pilot_weight_mult) * np.where(yp_f > 0.5, 1.0, float(max(n_pos_pil, 2)) / float(n_neg_pil))
        X_fit = np.vstack([X_screen, X_pilot])
        y_fit = np.concatenate([y_pu, yp_f])
        sw = np.concatenate([sw_scr, sw_pil])
    else:
        X_fit, y_fit, sw = X_screen, y_pu, sw_scr

    w_prior = np.zeros(M, dtype=float)
    w_prior[0] = 1.0
    l1_vec = np.full(M, float(l1_se) * 0.55 * np.sqrt(float(max(n_tot_pos, 1))), dtype=float)
    l1_vec[0] = 0.0
    l1_vec[~keep_cols] = 1e9

    b0 = 0.75
    w = w_prior.copy()

    for _ in range(25):
        eta = b0 + X_fit @ w
        p = expit(eta)
        res = sw * (p - y_fit)
        g_b0 = float(res.sum()) + 0.5 * (b0 - 0.75)
        g_w = X_fit.T @ res + l2_reg * (w - w_prior) + l1_vec

        wt = sw * p * (1.0 - p)
        h_b0 = float(wt.sum()) + 0.5
        b0 -= 0.8 * (g_b0 / max(h_b0, 1e-6))

        active = keep_cols & ((w > 0.0) | (g_w < 0.0))
        if not active.any():
            break
        Xa = X_fit[:, active]
        Ha = (Xa * wt[:, None]).T @ Xa + l2_reg * np.eye(int(active.sum()))
        step_a = np.linalg.solve(Ha, g_w[active])
        w_new = w.copy()
        w_new[active] = np.maximum(0.0, w[active] - 0.8 * step_a)
        if max(abs(0.8 * g_b0 / max(h_b0, 1e-6)), float(np.abs(w_new - w).max())) < 1e-5:
            w = w_new
            break
        w = w_new

    if np.linalg.norm(w) <= 1e-12 or np.allclose(w[1:], 0.0):
        return s_init_pool
    w = w / np.linalg.norm(w)

    alpha_cap = 0.70 if has_pilot else 0.65
    denom_c = 16.0 if has_pilot else 18.0
    alpha = min(alpha_cap, float(n_tot_pos) / float(n_tot_pos + denom_c))
    s_ref = (1.0 - alpha) * X_screen[:, 0] + alpha * (X_screen @ w)
    span_i = np.ptp(s_init_pool) if np.ptp(s_init_pool) > 0 else 1.0
    return s_ref + 1e-9 * (s_init_pool - s_init_pool.min()) / span_i
