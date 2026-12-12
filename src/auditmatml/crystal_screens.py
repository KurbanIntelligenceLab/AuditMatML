"""Exact hypergeometric single-band and two-band crystal screening rules,
robust block-quartile two-band optimization, sequential greedy acquisition,
direct score-to-DFT verification, and outcome-blind nested pool slicing.

All screening methods operate strictly through `MeteredOracle` (or `QEMeteredOracle`)
without inspecting hidden target labels prior to querying, and return unaudited
shortlists disjoint from all queried calibration/pilot indices.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import hashlib
from math import comb

import numpy as np
from scipy.stats import hypergeom, norm, rankdata

from .benchmark import conformal_bh
from .designs import (
    choose_pilot_size_intbh,
    dual_cone_logit_fit,
    logistic_fit,
    population_threshold,
    stratified_pilot_protected,
    uniform_design,
)
from .harness import AuditMatMLConfig, MeteredOracle, _paired_streams, _run_audit_dft_core
from .selection import extract_screen_feature_matrix, pu_logit_sym_optcs
from .theory import choose_screen_feasible_trimmed, make_screen_crn


HYBRID_AUDITMATML_CONFIG = AuditMatMLConfig(unscreened_mult=10.5)


def exact_risk(k: int, n: int, t: int, bad: int) -> float:
    """Exact E[1{X <= t} * (bad - X) / (k - n)] under SRSWOR of n from k with `bad` misses."""
    k, n, t, bad = int(k), int(n), int(t), int(bad)
    if not (0 < n < k):
        raise ValueError(f"Require 0 < n < k, got n={n}, k={k}.")
    if bad <= 0 or t < 0:
        return 0.0
    if bad > k:
        raise ValueError(f"bad={bad} cannot exceed k={k}.")
    if t >= n:
        # Band always passes; E[(bad - X)/(k - n)] = bad / k identically.
        return float(bad) / float(k)
    return (float(bad) / float(k)) * float(hypergeom.cdf(t, k - 1, bad - 1, n))


def independent_point_risk_pmf(k: int, n: int, t: int, bad: int) -> float:
    """Independent PMF summation for exact_risk without using hypergeom.cdf."""
    k, n, t, bad = int(k), int(n), int(t), int(bad)
    if bad <= 0 or t < 0:
        return 0.0
    x_max = min(t, n, bad)
    xs = np.arange(0, x_max + 1, dtype=int)
    probs = hypergeom.pmf(xs, k, bad, n)
    rem_fdp = (bad - xs) / float(k - n)
    return float(np.dot(probs, rem_fdp))


@lru_cache(maxsize=4096)
def cutoff(k: int, n: int, q: float = 0.10) -> int:
    """Largest miss threshold `t` in `{-1, 0, ..., n}` with worst-case FDP <= q across all `bad`."""
    k, n = int(k), int(n)
    q_f = float(q)
    if not (0 < n < k):
        return -1
    bad = np.arange(1, k + 1)
    best_t = -1
    for t in range(n + 1):
        risks = (bad / float(k)) * hypergeom.cdf(t, k - 1, bad - 1, n)
        worst_idx = int(np.argmax(risks))
        worst = float(risks[worst_idx])
        if abs(worst - q_f) <= 1e-9:
            # Verify top candidates around argmax with independent PMF summation
            lo = max(1, (worst_idx + 1) - 3)
            hi = min(k, (worst_idx + 1) + 3)
            worst = max(independent_point_risk_pmf(k, n, t, b_chk) for b_chk in range(lo, hi + 1))
        if worst <= q_f + 1e-13:
            if worst > q_f and k <= 60:
                # Exact rational check on small pools
                b_star = worst_idx + 1
                num = sum(
                    comb(b_star, x) * comb(k - b_star, n - x) * (b_star - x)
                    for x in range(0, min(t, n, b_star) + 1)
                )
                den = comb(k, n) * (k - n)
                if Fraction(num, den) > Fraction(str(q_f)):
                    return best_t
            best_t = t
        else:
            return best_t
    return best_t


@lru_cache(maxsize=4096)
def band_laws(k: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return `(P, R)` arrays of shape `(n + 1, k + 1)` over thresholds `t` and miss totals `d`."""
    k, n = int(k), int(n)
    if not (0 < n < k):
        raise ValueError(f"Require 0 < n < k, got n={n}, k={k}.")
    bad = np.arange(k + 1)
    t = np.arange(n + 1)[:, None]
    p = np.asarray(hypergeom.cdf(t, k, bad, n), dtype=float)
    risk = np.zeros_like(p)
    risk[:, 1:] = (bad[1:] / float(k)) * hypergeom.cdf(t, k - 1, bad[1:] - 1, n)
    return p, risk


def two_band_risk(
    p1: np.ndarray,
    r1: np.ndarray,
    p2: np.ndarray,
    r2: np.ndarray,
    w: float,
) -> np.ndarray:
    """Exact 2D expected FDP matrix over `(d1, d2)` for two-band nested release."""
    return r1[:, None] * (1.0 - w * p2[None, :]) + w * p1[:, None] * r2[None, :]


def independent_two_band_point_risk(
    k1: int,
    k2: int,
    n1: int,
    n2: int,
    a: int,
    b: int,
    d1: int,
    d2: int,
) -> float:
    """Independent PMF computation of two-band expected FDP at `(d1, d2)` without `band_laws`."""
    x1 = np.arange(0, min(n1, d1) + 1, dtype=int)
    pmf1 = hypergeom.pmf(x1, k1, d1, n1)
    pass1 = x1 <= a
    if not np.any(pass1):
        return 0.0
    x2 = np.arange(0, min(n2, d2) + 1, dtype=int)
    pmf2 = hypergeom.pmf(x2, k2, d2, n2)
    pass2 = x2 <= b

    p_pass2 = float(pmf2[pass2].sum())
    p_fail2 = 1.0 - p_pass2
    m1 = float(k1 - n1)
    m12 = float(k1 + k2 - n1 - n2)

    # When band 1 passes with x1 misses:
    # - if band 2 fails (prob p_fail2): FDP = (d1 - x1) / m1
    # - if band 2 passes with x2 misses: FDP = (d1 + d2 - x1 - x2) / m12
    e_rem2_on_pass = float(np.dot(pmf2[pass2], d2 - x2[pass2])) if np.any(pass2) else 0.0
    total = 0.0
    for pr1, x1_v in zip(pmf1[pass1], x1[pass1]):
        rem1 = float(d1 - x1_v)
        term_fail2 = p_fail2 * (rem1 / m1)
        term_pass2 = (p_pass2 * rem1 + e_rem2_on_pass) / m12
        total += float(pr1) * (term_fail2 + term_pass2)
    return total


def max_two_band_risk_chunked(
    p1_a: np.ndarray,
    r1_a: np.ndarray,
    p2_b: np.ndarray,
    r2_b: np.ndarray,
    w: float,
    chunk_size: int = 256,
) -> tuple[float, int, int]:
    """Return `(worst_fdr, argmax_d1, argmax_d2)` over all `(d1, d2)` in memory-bounded chunks."""
    len1 = len(p1_a)
    best_val = -1.0
    best_d1 = 0
    best_d2 = 0
    one_minus_wp2 = 1.0 - w * p2_b[None, :]
    wr2 = w * r2_b[None, :]
    for s in range(0, len1, chunk_size):
        e = min(len1, s + chunk_size)
        blk = r1_a[s:e, None] * one_minus_wp2 + p1_a[s:e, None] * wr2
        flat_idx = int(np.argmax(blk))
        r_loc, c_loc = divmod(flat_idx, blk.shape[1])
        val = float(blk[r_loc, c_loc])
        if val > best_val:
            best_val = val
            best_d1 = s + r_loc
            best_d2 = c_loc
    return best_val, best_d1, best_d2


@lru_cache(maxsize=4096)
def safe_thresholds(k1: int, k2: int, n1: int, n2: int, q: float = 0.10) -> tuple[tuple[int, int], ...]:
    """All threshold pairs `(a, b)` (`0 <= a <= n1`, `0 <= b < n2`) with worst-case FDP <= q."""
    k1, k2, n1, n2 = int(k1), int(k2), int(n1), int(n2)
    q_f = float(q)
    if not (0 < n1 < k1 and 0 < n2 < k2):
        return ()
    p1, r1 = band_laws(k1, n1)
    p2, r2 = band_laws(k2, n2)
    w = float(k2 - n2) / float(k1 + k2 - n1 - n2)
    safe = []
    for a in range(n1 + 1):
        if float(r1[a].max()) > q_f + 1e-13:
            continue
        if abs(float(r1[a].max()) - q_f) <= 1e-9:
            d1_chk = int(np.argmax(r1[a]))
            if independent_point_risk_pmf(k1, n1, a, d1_chk) > q_f + 1e-14:
                continue
        for b in range(n2):
            worst, d1_star, d2_star = max_two_band_risk_chunked(p1[a], r1[a], p2[b], r2[b], w)
            if abs(worst - q_f) <= 1e-9:
                worst = independent_two_band_point_risk(k1, k2, n1, n2, a, b, d1_star, d2_star)
            if worst <= q_f:
                safe.append((a, b))
    return tuple(safe)


@dataclass(frozen=True)
class TwoBandDesign:
    """Frozen two-band policy (or pre-declared single-screen fallback when infeasible)."""

    fallback_to_single: bool
    k1: int
    k2: int
    n1: int
    n2: int
    a: int
    b: int
    single_width: int
    worst_case_fdr: float


def certify_single_window_offline(
    score: np.ndarray,
    y: np.ndarray,
    k: int,
    n: int,
    q: float,
    seed: int,
    rule: str = "rank",
) -> np.ndarray:
    """Offline helper used strictly on `Train` source labels when fitting `choose_tuned_width`."""
    sj, _, _, u, rand = _paired_streams(score, n, seed)
    pool = np.argsort(-sj, kind="stable")[:k]
    perm = pool[np.argsort(u[pool])]
    cal, rest = perm[:n], perm[n:]
    if rule == "block":
        t_cut = cutoff(k, n, q)
        return rest if int(np.count_nonzero(y[cal] == 0)) <= t_cut else rest[:0]
    idx, _ = conformal_bh(sj[cal], y[cal], sj[rest], float(q), rand[rest])
    return rest[idx]


def _source_cache_key(score: np.ndarray, y: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.asarray(score, dtype=np.float64).tobytes())
    h.update(np.asarray(y, dtype=np.int8).tobytes())
    return h.hexdigest()


_TUNED_WIDTH_CACHE: dict[tuple, int] = {}
_TWO_BAND_CACHE: dict[tuple, TwoBandDesign] = {}


def choose_tuned_width(
    train_score: np.ndarray,
    train_y: np.ndarray,
    target_n: int,
    n: int,
    q: float = 0.10,
    rule: str = "rank",
    mc_seeds: int = 64,
) -> int:
    """Choose frozen single-screen width `K` on `Train` maximizing expected unaudited hits."""
    train_score = np.asarray(train_score, dtype=float)
    train_y = np.asarray(train_y, dtype=int)
    target_n, n = int(target_n), int(n)
    if target_n <= n + 1 or len(train_y) <= n + 1:
        return max(n + 1, target_n)
    ck = (_source_cache_key(train_score, train_y), target_n, n, float(q), str(rule), int(mc_seeds))
    if ck in _TUNED_WIDTH_CACHE:
        return _TUNED_WIDTH_CACHE[ck]

    widths = [int(np.ceil(n * m)) for m in (1.25, 1.5, 2, 3, 4, 6, 10, 16)]
    widths = sorted({k for k in widths if n < k < target_n} | {target_n})
    train_order = np.argsort(-train_score, kind="stable")
    best_val = -1.0
    best_k = target_n

    eval_by_train_k: dict[int, float] = {}
    for k in widths:
        train_k = min(len(train_y), max(n + 1, round(k * len(train_y) / target_n)))
        if train_k not in eval_by_train_k:
            if rule == "block":
                good = int(train_y[train_order[:train_k]].sum())
                bad = train_k - good
                t_cut = cutoff(train_k, n, q)
                if good > 0 and t_cut >= 0:
                    val = (
                        good
                        * (train_k - n)
                        / float(train_k)
                        * float(hypergeom.cdf(t_cut, train_k - 1, bad, n))
                    )
                else:
                    val = 0.0
            else:
                val = float(
                    np.mean(
                        [
                            train_y[certify_single_window_offline(train_score, train_y, train_k, n, q, sd, rule)].sum()
                            for sd in range(mc_seeds)
                        ]
                    )
                )
            eval_by_train_k[train_k] = val
        # Scale train expected yield back to target_n scale when two target widths map to distinct k
        value = eval_by_train_k[train_k]
        if value > best_val:
            best_val = value
            best_k = k

    _TUNED_WIDTH_CACHE[ck] = int(best_k)
    return int(best_k)


def learn_two_band_policy(
    train_score: np.ndarray,
    train_y: np.ndarray,
    target_n: int,
    n: int,
    q: float = 0.10,
) -> TwoBandDesign:
    """Learn exact worst-case-valid two-band design on `Train`, with pre-declared single-screen fallback."""
    train_score = np.asarray(train_score, dtype=float)
    train_y = np.asarray(train_y, dtype=int)
    target_n, n = int(target_n), int(n)
    q_f = float(q)
    ck = ("pooled", _source_cache_key(train_score, train_y), target_n, n, q_f)
    if ck in _TWO_BAND_CACHE:
        return _TWO_BAND_CACHE[ck]

    order = np.argsort(-train_score, kind="stable")
    failures = np.r_[0, np.cumsum(1 - train_y[order])]
    best_value = -1.0
    best_tuple = None
    best_worst = 0.0

    for frac in (0.5, 2.0 / 3.0):
        n1 = int(round(n * frac))
        n2 = n - n1
        if n1 <= 0 or n2 <= 0:
            continue
        for k1 in [int(round(n * v)) for v in (1, 1.5, 2, 3)]:
            if k1 <= n1:
                continue
            for k2 in [n, 2 * n, 4 * n]:
                if k2 <= n2 or (k1 + k2) > target_n:
                    continue
                e1 = min(len(train_y), max(1, int(round(k1 * len(train_y) / target_n))))
                e2 = min(len(train_y), max(e1 + 1, int(round((k1 + k2) * len(train_y) / target_n))))
                if e2 <= e1:
                    continue
                d1 = int(np.clip(round(k1 * failures[e1] / float(e1)), 0, k1))
                d2 = int(np.clip(round(k2 * (failures[e2] - failures[e1]) / float(e2 - e1)), 0, k2))
                safe = safe_thresholds(k1, k2, n1, n2, q_f)
                if not safe:
                    continue
                p1, r1 = band_laws(k1, n1)
                p2, r2 = band_laws(k2, n2)
                w = float(k2 - n2) / float(k1 + k2 - n1 - n2)
                for a, b in safe:
                    h1 = (k1 - n1) * (p1[a, d1] - r1[a, d1])
                    h2 = (k2 - n2) * (p2[b, d2] - r2[b, d2])
                    val = float(h1 + p1[a, d1] * h2)
                    if val > best_value:
                        best_value = val
                        best_tuple = (k1, k2, n1, n2, a, b)
                        best_worst, _, _ = max_two_band_risk_chunked(p1[a], r1[a], p2[b], r2[b], w)

    if best_tuple is None:
        fb_w = choose_tuned_width(train_score, train_y, target_n, n, q_f, rule="rank")
        design = TwoBandDesign(True, 0, 0, 0, 0, -1, -1, fb_w, q_f)
    else:
        k1, k2, n1, n2, a, b = best_tuple
        design = TwoBandDesign(False, k1, k2, n1, n2, a, b, 0, float(best_worst))

    _TWO_BAND_CACHE[ck] = design
    return design


def learn_robust_two_band_policy(
    train_score: np.ndarray,
    train_y: np.ndarray,
    target_n: int,
    n: int,
    q: float = 0.10,
    train_groups=None,
    n_blocks: int = 8,
) -> TwoBandDesign:
    """Choose exact-risk-valid two-band design maximizing lower-quartile expected yield across `Train` blocks."""
    train_score = np.asarray(train_score, dtype=float)
    train_y = np.asarray(train_y, dtype=int)
    target_n, n = int(target_n), int(n)
    q_f = float(q)
    grp_hash = ""
    if train_groups is not None:
        g_arr = np.asarray(train_groups, dtype=str)
        grp_hash = hashlib.sha256("\n".join(g_arr.tolist()).encode("utf-8")).hexdigest()[:16]
    ck = ("robust", _source_cache_key(train_score, train_y), grp_hash, target_n, n, q_f, int(n_blocks))
    if ck in _TWO_BAND_CACHE:
        return _TWO_BAND_CACHE[ck]

    if train_groups is not None:
        g_arr = np.asarray(train_groups, dtype=str)
        buckets = np.array([hashlib.sha256(("RB:" + s).encode("utf-8")).digest()[0] % n_blocks for s in g_arr])
    else:
        buckets = np.array([hashlib.sha256(f"IDX:{i}".encode("utf-8")).digest()[0] % n_blocks for i in range(len(train_y))])

    block_failures = []
    for b_id in range(n_blocks):
        m = buckets == b_id
        if int(m.sum()) < 25:
            continue
        ord_b = np.argsort(-train_score[m], kind="stable")
        yb = train_y[m][ord_b]
        block_failures.append(np.r_[0, np.cumsum(1 - yb)])
    if not block_failures:
        return learn_two_band_policy(train_score, train_y, target_n, n, q_f)

    best_key = None
    best_tuple = None
    best_worst = 0.0

    for frac in (0.5, 2.0 / 3.0):
        n1 = int(round(n * frac))
        n2 = n - n1
        if n1 <= 0 or n2 <= 0:
            continue
        for k1 in [int(round(n * v)) for v in (1, 1.5, 2, 3)]:
            if k1 <= n1:
                continue
            for k2 in [n, 2 * n, 4 * n]:
                if k2 <= n2 or (k1 + k2) > target_n:
                    continue
                safe = safe_thresholds(k1, k2, n1, n2, q_f)
                if not safe:
                    continue
                d_pairs = []
                for f_cum in block_failures:
                    nb = len(f_cum) - 1
                    e1 = min(nb, max(1, int(round(k1 * nb / target_n))))
                    e2 = min(nb, max(e1 + 1, int(round((k1 + k2) * nb / target_n))))
                    if e2 <= e1:
                        continue
                    d1_b = int(np.clip(round(k1 * f_cum[e1] / float(e1)), 0, k1))
                    d2_b = int(np.clip(round(k2 * (f_cum[e2] - f_cum[e1]) / float(e2 - e1)), 0, k2))
                    d_pairs.append((d1_b, d2_b))
                if not d_pairs:
                    continue
                d1_arr = np.array([p[0] for p in d_pairs], dtype=int)
                d2_arr = np.array([p[1] for p in d_pairs], dtype=int)

                p1, r1 = band_laws(k1, n1)
                p2, r2 = band_laws(k2, n2)
                w = float(k2 - n2) / float(k1 + k2 - n1 - n2)
                for a, b in safe:
                    h1 = (k1 - n1) * (p1[a, d1_arr] - r1[a, d1_arr])
                    h2 = (k2 - n2) * (p2[b, d2_arr] - r2[b, d2_arr])
                    vals = h1 + p1[a, d1_arr] * h2
                    q25 = float(np.quantile(vals, 0.25))
                    mean_v = float(vals.mean())
                    score_pair = (round(q25, 10), round(mean_v, 10))
                    if best_key is None or score_pair > best_key:
                        best_key = score_pair
                        best_tuple = (k1, k2, n1, n2, a, b)
                        best_worst, _, _ = max_two_band_risk_chunked(p1[a], r1[a], p2[b], r2[b], w)

    if best_tuple is None:
        fb_w = choose_tuned_width(train_score, train_y, target_n, n, q_f, rule="rank")
        design = TwoBandDesign(True, 0, 0, 0, 0, -1, -1, fb_w, q_f)
    else:
        k1, k2, n1, n2, a, b = best_tuple
        design = TwoBandDesign(False, k1, k2, n1, n2, a, b, 0, float(best_worst))

    _TWO_BAND_CACHE[ck] = design
    return design


def execute_two_band_via_oracle(
    s: np.ndarray,
    oracle: MeteredOracle,
    design: TwoBandDesign,
    q: float,
    seed: int,
) -> np.ndarray:
    """Execute a frozen `TwoBandDesign` strictly through `MeteredOracle`."""
    N, B = len(s), oracle.budget
    if N <= B or B <= 0:
        return np.zeros(0, dtype=int)
    if design.fallback_to_single:
        k = min(N, max(B + 1, int(design.single_width)))
        sj, _, _, u, rand = _paired_streams(s, B, seed)
        window = np.argsort(-sj, kind="stable")[:k]
        perm = window[np.argsort(u[window])]
        cal, rest = perm[:B], perm[B:]
        y_cal = oracle.query(cal)
        idx, _ = conformal_bh(sj[cal], y_cal, sj[rest], float(q), rand[rest])
        return rest[idx]

    k1, k2, n1, n2, a, b = design.k1, design.k2, design.n1, design.n2, design.a, design.b
    sj, _, _, u, _ = _paired_streams(s, n1 + n2, seed)
    order = np.argsort(-sj, kind="stable")
    band1 = order[:k1]
    band2 = order[k1 : k1 + k2]
    perm1 = band1[np.argsort(u[band1])]
    perm2 = band2[np.argsort(u[band2])]
    aud1, rest1 = perm1[:n1], perm1[n1:]
    aud2, rest2 = perm2[:n2], perm2[n2:]

    y_both = oracle.query(np.concatenate([aud1, aud2]))
    y_aud1 = y_both[:n1]
    y_aud2 = y_both[n1:]
    pass1 = int(np.count_nonzero(y_aud1 == 0)) <= a
    pass2 = int(np.count_nonzero(y_aud2 == 0)) <= b
    if not pass1:
        return np.zeros(0, dtype=int)
    if pass2:
        return np.concatenate([rest1, rest2])
    return rest1


def method_tuned_single_screen(scores_dict: dict, oracle: MeteredOracle, q: float, seed: int, ctx: dict) -> np.ndarray:
    """Metered tuned single-screen conformal BH arm learned strictly from `source_prior`."""
    key = ctx.get("lcb_predictor") or ctx["primary_predictor"]
    s = np.asarray(scores_dict[key], dtype=float)
    N, B = len(s), oracle.budget
    if N <= B or B <= 0:
        return np.zeros(0, dtype=int)
    src = ctx.get("source_prior")
    if src is None or len(src[0]) < 20:
        k = min(N, max(B + 1, 5 * B))
    else:
        k = choose_tuned_width(src[0], src[1], N, B, float(q), rule="rank")
    k = min(N, max(B + 1, int(k)))
    sj, _, _, u, rand = _paired_streams(s, B, seed)
    pool = np.argsort(-sj, kind="stable")[:k]
    perm = pool[np.argsort(u[pool])]
    cal, rest = perm[:B], perm[B:]
    y_cal = oracle.query(cal)
    idx, _ = conformal_bh(sj[cal], y_cal, sj[rest], float(q), rand[rest])
    return rest[idx]


def method_tuned_block_screen(scores_dict: dict, oracle: MeteredOracle, q: float, seed: int, ctx: dict) -> np.ndarray:
    """Metered single-window hypergeometric block acceptance arm (`rule='block'`)."""
    key = ctx.get("lcb_predictor") or ctx["primary_predictor"]
    s = np.asarray(scores_dict[key], dtype=float)
    N, B = len(s), oracle.budget
    if N <= B or B <= 0:
        return np.zeros(0, dtype=int)
    src = ctx.get("source_prior")
    if src is None or len(src[0]) < 20:
        k = min(N, max(B + 1, 3 * B))
    else:
        k = choose_tuned_width(src[0], src[1], N, B, float(q), rule="block")
    k = min(N, max(B + 1, int(k)))
    t_cut = cutoff(k, B, float(q))
    sj, _, _, u, _ = _paired_streams(s, B, seed)
    pool = np.argsort(-sj, kind="stable")[:k]
    perm = pool[np.argsort(u[pool])]
    cal, rest = perm[:B], perm[B:]
    y_cal = oracle.query(cal)
    if t_cut < 0:
        return np.zeros(0, dtype=int)
    return rest if int(np.count_nonzero(y_cal == 0)) <= t_cut else np.zeros(0, dtype=int)


def method_two_band_screen(scores_dict: dict, oracle: MeteredOracle, q: float, seed: int, ctx: dict) -> np.ndarray:
    """Metered two-band exact-risk screening arm learned strictly from `source_prior`."""
    key = ctx.get("lcb_predictor") or ctx["primary_predictor"]
    s = np.asarray(scores_dict[key], dtype=float)
    N, B = len(s), oracle.budget
    if N <= B or B <= 0:
        return np.zeros(0, dtype=int)
    src = ctx.get("source_prior")
    if src is None or len(src[0]) < 20:
        return method_tuned_single_screen(scores_dict, oracle, q, seed, ctx)
    design = learn_two_band_policy(src[0], src[1], N, B, float(q))
    if isinstance(ctx, dict) and "policy_log" in ctx and isinstance(ctx["policy_log"], list):
        ctx["policy_log"].append(design)
    return execute_two_band_via_oracle(s, oracle, design, float(q), seed)


def method_robust_two_band(scores_dict: dict, oracle: MeteredOracle, q: float, seed: int, ctx: dict) -> np.ndarray:
    """Metered lower-quartile block-robust two-band screening arm learned strictly from `source_prior`."""
    key = ctx.get("lcb_predictor") or ctx["primary_predictor"]
    s = np.asarray(scores_dict[key], dtype=float)
    N, B = len(s), oracle.budget
    if N <= B or B <= 0:
        return np.zeros(0, dtype=int)
    src = ctx.get("source_prior")
    if src is None or len(src[0]) < 20:
        return method_tuned_single_screen(scores_dict, oracle, q, seed, ctx)
    src_groups = ctx.get("source_prior_groups")
    design = learn_robust_two_band_policy(src[0], src[1], N, B, float(q), train_groups=src_groups)
    if isinstance(ctx, dict) and "policy_log" in ctx and isinstance(ctx["policy_log"], list):
        ctx["policy_log"].append(design)
    return execute_two_band_via_oracle(s, oracle, design, float(q), seed)


def _sequential_feature_matrix(scores_dict: dict, anchor_key: str) -> np.ndarray:
    """Build deterministic rank-normal feature matrix across shared initial model scores."""
    s0 = np.asarray(scores_dict[anchor_key], dtype=float)
    n = len(s0)
    cols = [norm.ppf(np.clip((rankdata(s0, method="average") - 0.5) / max(n, 1), 1e-4, 1.0 - 1e-4))]
    for k in sorted(scores_dict.keys()):
        if k == anchor_key:
            continue
        arr = np.asarray(scores_dict[k], dtype=float)
        if len(arr) == n and np.all(np.isfinite(arr)):
            cols.append(norm.ppf(np.clip((rankdata(arr, method="average") - 0.5) / max(n, 1), 1e-4, 1.0 - 1e-4)))
        if len(cols) >= 8:
            break
    return np.column_stack(cols)


def method_direct_score_to_dft(scores_dict: dict, oracle: MeteredOracle, q: float, seed: int, ctx: dict) -> np.ndarray:
    """Zero-audit-overhead direct verification in descending frozen score order (shortlist inapplicable)."""
    key = ctx.get("lcb_predictor") or ctx["primary_predictor"]
    s = np.asarray(scores_dict[key], dtype=float)
    n = min(oracle.budget, len(s))
    if n > 0:
        # Deterministic candidate-index tie breaking (`kind='stable'` on indices 0..N-1)
        top = np.argsort(-s, kind="stable")[:n]
        oracle.query(top)
    return np.zeros(0, dtype=int)


def method_sequential_greedy(
    scores_dict: dict,
    oracle: MeteredOracle,
    q: float,
    seed: int,
    ctx: dict,
    batch_size: int = 5,
    ridge: float = 2.0,
) -> np.ndarray:
    """Batch-updated regularized logistic greedy acquisition policy (unconstrained physical yield).

    Cold-start and single-class behavior: acquires highest-ranked unqueried candidates by the
    shared initial LCB score until at least 5 labels and both classes (`0` and `1`) are observed,
    then updates an L2-regularized logistic model over the shared initial model score features
    after every batch of `batch_size` labels. Returns empty certified shortlist.
    """
    key = ctx.get("lcb_predictor") or ctx["primary_predictor"]
    s0 = np.asarray(scores_dict[key], dtype=float)
    N, B = len(s0), oracle.budget
    if N == 0 or B <= 0:
        return np.zeros(0, dtype=int)

    X = _sequential_feature_matrix(scores_dict, key)
    init_order = np.argsort(-s0, kind="stable")
    queried_mask = np.zeros(N, dtype=bool)
    obs_idx: list[int] = []
    obs_y: list[int] = []

    while oracle.remaining > 0 and len(obs_idx) < N:
        step = min(int(batch_size), oracle.remaining, N - len(obs_idx))
        unqueried = init_order[~queried_mask[init_order]]
        y_arr = np.asarray(obs_y, dtype=int)
        if len(obs_idx) < 5 or y_arr.min() == y_arr.max():
            chosen = unqueried[:step]
        else:
            obs_arr = np.asarray(obs_idx, dtype=int)
            post_fn = logistic_fit(X[obs_arr], y_arr, ridge=float(ridge))
            p_unq = post_fn(X[unqueried])
            # `unqueried` is already ordered by descending s0, so `kind='stable'` breaks ties deterministically
            chosen = unqueried[np.argsort(-p_unq, kind="stable")[:step]]
        y_new = oracle.query(chosen)
        queried_mask[chosen] = True
        obs_idx.extend(int(i) for i in chosen.tolist())
        obs_y.extend(int(v) for v in y_new.tolist())

    return np.zeros(0, dtype=int)


def method_auditmatml_hybrid(scores_dict: dict, oracle: MeteredOracle, q: float, seed: int, ctx: dict) -> np.ndarray:
    """Prior-informed low-budget + shift-adaptive `AuditMatML` hybrid (frozen strictly on Train + Val).

    Regimes (determined strictly before drawing the main audit under Corollary 1):
      1. Compact pool (`N <= 10.5 * B` when `(B + 1) * q >= 2.0`): zero pilot, full-pool
         `LCB + OptCS` randomized conformal BH (`n_main = B`).
      2. Single-error starvation (`(B + 1) * q < 2.0`, e.g. `B = 10` at `q = 0.10`): zero pilot
         (`n_main = B`), sizing window `K*` strictly from `source_prior` via `choose_tuned_width`
         when available, followed by `LCB + OptCS` randomized conformal BH.
      3. Tight transitional budget (`2.0 <= (B + 1) * q < 3.5`, e.g. `B = 25` at `q = 0.10`)
         with `N > 10.5 * B` and `source_prior`: runs a curtailed 3-probe shift check in
         ranks `[0.07 * N, 0.18 * N]` (halting as soon as 2 hits or 2 misses are observed).
         If `< 2` hits are observed, executes the `source_prior`-tuned window on `rest`; if
         `>= 2` hits are observed (upward prevalence shift), completes a protected pilot up to
         `choose_pilot_size_intbh` and sizes `K*` via `dual_cone_logit_fit` + `OptCS`.
      4. Standard and high budgets (`(B + 1) * q >= 3.5`, e.g. `B >= 50` at `q = 0.10`):
         executes `_run_audit_dft_core` (`LCB + OptCS`, `unscreened_mult = 10.5`).
    """
    key = ctx.get("lcb_predictor") or ctx["primary_predictor"]
    s_init = np.asarray(scores_dict[key], dtype=float)
    systems = ctx.get("systems")
    N, B = len(s_init), oracle.budget
    q_f = float(q)
    if N <= 1 or B <= 0 or N <= B:
        return np.zeros(0, dtype=int)

    src = ctx.get("source_prior")
    has_src = (src is not None) and (len(src[0]) >= 20) and (np.unique(src[1]).size >= 2)

    if (N <= 10.5 * B) and ((B + 1) * q_f >= 2.0):
        return _run_audit_dft_core(
            scores_dict, oracle, q_f, seed, ctx, use_lcb=True, use_optcs=True, config=HYBRID_AUDITMATML_CONFIG
        )

    if (B + 1) * q_f < 2.0:
        if not has_src:
            return _run_audit_dft_core(
                scores_dict, oracle, q_f, seed, ctx, use_lcb=True, use_optcs=True, config=HYBRID_AUDITMATML_CONFIG
            )
        sj, _, _, u, rand = _paired_streams(s_init, B, seed, tie_jitter=1e-11)
        k = choose_tuned_width(src[0], src[1], N, B, q_f, rule="rank")
        k = min(N, max(B + 1, int(k)))
        pool = np.argsort(-sj, kind="stable")[:k]
        d = np.zeros(k, dtype=bool)
        d[np.argsort(u[pool])[:B]] = True
        cal, test = pool[d], pool[~d]
        y_cal = oracle.query(cal)
        X_scr = extract_screen_feature_matrix(scores_dict, pool, sj[pool])
        s_scr = pu_logit_sym_optcs(sj[pool], X_scr, d, y_cal)
        idx, _ = conformal_bh(s_scr[d], y_cal, s_scr[~d], q_f, rand[test])
        return test[idx]

    if ((B + 1) * q_f < 3.5) and has_src:
        sj, rng_pilot, rng_mc, u_main, u_rand = _paired_streams(s_init, B, seed, tie_jitter=1e-11)
        order_full = np.argsort(-sj, kind="stable")
        lo_r = max(B, int(round(0.07 * N)))
        hi_r = min(N, max(lo_r + 6, int(round(0.18 * N))))
        band_cands = order_full[lo_r:hi_r]
        probe_set = rng_pilot.choice(band_cands, size=min(3, len(band_cands)), replace=False)

        p_list, y_list = [], []
        pos_cnt, neg_cnt = 0, 0
        for idx_p in probe_set:
            yv = int(oracle.query([int(idx_p)])[0])
            p_list.append(int(idx_p))
            y_list.append(yv)
            if yv == 1:
                pos_cnt += 1
            else:
                neg_cnt += 1
            if pos_cnt >= 2 or neg_cnt >= 2:
                break

        pilot = np.array(p_list, dtype=int)
        yp = np.array(y_list, dtype=int)
        rest = np.setdiff1d(np.arange(N), pilot)
        n_rem = B - len(pilot)

        if pos_cnt < 2:
            ord_r = np.argsort(-sj[rest], kind="stable")
            k = choose_tuned_width(src[0], src[1], len(rest), n_rem, q_f, rule="rank")
            k = min(len(rest), max(n_rem + 1, int(k)))
            pool = rest[ord_r[:k]]
            d = np.zeros(k, dtype=bool)
            d[np.argsort(u_main[pool])[:n_rem]] = True
            cal, test = pool[d], pool[~d]
            y_cal = oracle.query(cal)
            X_scr = extract_screen_feature_matrix(scores_dict, pool, sj[pool])
            s_scr = pu_logit_sym_optcs(sj[pool], X_scr, d, y_cal)
            idx, _ = conformal_bh(s_scr[d], y_cal, s_scr[~d], q_f, u_rand[test])
            return test[idx]

        target_pil = choose_pilot_size_intbh(N, B, q_f)
        extra_need = max(0, target_pil - len(pilot))
        if extra_need > 0:
            r_prot = min(int(0.20 * B), len(rest) // 10)
            u0_eff = min(0.03, max(2.0 * float(B) / float(len(rest)), 1e-4))
            extra_loc = stratified_pilot_protected(
                sj[rest],
                extra_need,
                rng_pilot,
                u0=u0_eff,
                r_protect=r_prot,
                systems=(systems[rest] if systems is not None else None),
                sys_power=0.5,
            )
            extra_idx = rest[extra_loc]
            y_ex = oracle.query(extra_idx)
            pilot = np.concatenate([pilot, extra_idx])
            yp = np.concatenate([yp, y_ex])
            rest = np.setdiff1d(np.arange(N), pilot)
            n_rem = B - len(pilot)

        ord_r = np.argsort(-sj[rest], kind="stable")
        if int(yp.sum()) == len(yp) and len(yp) >= 3:
            K_star = len(rest)
        else:
            fit = dual_cone_logit_fit(sj, sj[pilot], yp)
            m_hat = fit(sj[rest])
            g_eval = fit.posterior_null_fn(sj[rest][ord_r], 250, rng_mc)
            crn = make_screen_crn(n_rem, len(rest), 250, rng_mc)
            k_hat, _ = population_threshold(sj[rest], m_hat, uniform_design(len(rest), n_rem), q_f)
            K_star, _, _ = choose_screen_feasible_trimmed(
                g_eval, len(rest), k_hat, n_rem, q_f, rng_mc, draws=250, min_nonempty=0.15, trim_hi=0.10, crn=crn
            )
        pool = rest[ord_r[:K_star]]
        d = np.zeros(len(pool), dtype=bool)
        d[np.argsort(u_main[pool])[: min(n_rem, len(pool))]] = True
        cal, test = pool[d], pool[~d]
        if len(cal) == 0 or len(test) == 0:
            return np.zeros(0, dtype=int)
        y_cal = oracle.query(cal)
        if len(pilot) >= 4 and (0 < int(yp.sum()) < len(pilot)):
            u_idx = np.concatenate([pool, pilot])
            X_u = extract_screen_feature_matrix(scores_dict, u_idx, sj[u_idx])
            X_scr = X_u[: len(pool)] if X_u is not None else None
            X_pil = X_u[len(pool) :] if X_u is not None else None
            s_scr = pu_logit_sym_optcs(sj[pool], X_scr, d, y_cal, X_pilot=X_pil, y_pilot=yp)
        else:
            X_scr = extract_screen_feature_matrix(scores_dict, pool, sj[pool])
            s_scr = pu_logit_sym_optcs(sj[pool], X_scr, d, y_cal)
        idx, _ = conformal_bh(s_scr[d], y_cal, s_scr[~d], q_f, u_rand[test])
        return test[idx]

    return _run_audit_dft_core(
        scores_dict, oracle, q_f, seed, ctx, use_lcb=True, use_optcs=True, config=HYBRID_AUDITMATML_CONFIG
    )


def nested_outcome_blind_indices(
    n_total: int,
    systems=None,
    seed_tag: str = "AUDITMATML_NESTED_V1",
) -> np.ndarray:
    """Deterministic outcome-blind permutation grouping whole chemical systems together.

    Taking `perm[:N_sub]` for `N_sub in (500, 1000, 2000, 5000)` produces strictly nested
    sub-pools (`S_500 subset S_1000 subset S_2000 subset S_5000 subset full`) without ever
    inspecting outcomes `y` or model predictions `scores`.
    """
    if systems is None:
        keys = [
            (hashlib.sha256(f"{seed_tag}:IDX:{i}".encode("utf-8")).hexdigest(), i)
            for i in range(int(n_total))
        ]
    else:
        sys_arr = np.asarray(systems, dtype=str)
        keys = [
            (
                hashlib.sha256(f"{seed_tag}:SYS:{sys_arr[i]}".encode("utf-8")).hexdigest(),
                str(sys_arr[i]),
                hashlib.sha256(f"{seed_tag}:CAND:{i}".encode("utf-8")).hexdigest(),
                i,
            )
            for i in range(int(n_total))
        ]
    keys.sort()
    return np.array([k[-1] for k in keys], dtype=int)
