"""Certified discovery as a benchmark metric.

For a pool whose labels are already known (a retrospective benchmark such as
Matbench Discovery's WBM test set), simulate the adopted campaign protocol of
checkpoint 22 many times and report what it certifies for each model's score:

    certified discoveries per DFT label at false discovery rate q

The protocol is the one `protocol.run_round` runs on a live campaign, written on
arrays so that thousands of draws take seconds: a pilot of a quarter of the
budget leaning to the top tenth, a log-rank working model, the screen chosen by
the Monte Carlo law of the list among multiples of the plug-in BH point, the
level kept when P(list >= 2 granularity floors) >= 0.8, a fixed-size uniform
draw inside the screen, and randomised conformal p-values (Proposition 7). With
`design_model` given there is no pilot and the screen maximises the 20%
quantile of the simulated list (checkpoint 22, two rounds).

Every quantity a reader of a leaderboard needs comes out of one call:
`leaderboard({name: score}, y)`.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from .designs import (
    choose_pilot_size,
    lcb_score,
    log_rank_fit,
    monotone_logit_rank_fit,
    population_threshold,
    sequential_stratified_pilot,
    stratified_pilot,
    uniform_design,
)
from .hull import _subsystems
from .theory import choose_screen_bayesian, list_size_probability, make_screen_crn, mc_list_sizes, screen_grid

MULTS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0)
STRONG_MODELS = ("orb_v3", "esen_30m_oam", "grace_2l_oam", "mattersim_v1_5m", "eqv2_s_dens_mp")


@dataclass(frozen=True)
class Protocol:
    """Design constants of the AuditDFT campaign protocol."""

    levels: tuple = (0.1, 0.2)
    pilot_share: float = 0.18
    max_pilot: int = 25
    pilot_mode: str = "stratified"  # "stratified" (log-quantile strata) or "top_share"
    min_compression: float = 6.5  # skip pilot and set K* = N when N <= min_compression * B
    tail_probe: int = 4  # curtailed tail-first sequential probe size (0 disables early tail stopping)
    sys_power: float = 0.5  # c_i ** (-sys_power) multiplicity weighting in pilot strata when systems given
    top_share: float = 0.1  # used when pilot_mode == "top_share"
    margin: float = 2.0  # used when screen in ("law", "double")
    confidence: float = 0.8  # used when screen in ("law", "double")
    min_nonempty: float = 0.15  # primary-level retention threshold when screen == "bayesian"
    trim_hi: float = 0.0  # optional upper-tail trim fraction on Monte Carlo list sizes
    tie_jitter: float = 1e-11  # pre-draw deterministic tie break relative to score span
    screen_draws: int = 250  # Monte Carlo / posterior draws for list-size evaluation
    screen: str = "bayesian"  # "bayesian", "law", or "double"
    fixed_size: bool = True
    randomised: bool = True


ADOPTED = Protocol()
LEGACY_ADOPTED = Protocol(
    levels=(0.1, 0.2),
    pilot_share=0.25,
    max_pilot=100_000,
    pilot_mode="top_share",
    min_compression=0.0,
    tail_probe=0,
    sys_power=0.0,
    top_share=0.1,
    margin=2.0,
    confidence=0.8,
    tie_jitter=0.0,
    screen_draws=100,
    screen="law",
    fixed_size=True,
    randomised=True,
)


def conformal_bh(s_cal, y_cal, s_test, q, U=None):
    """BH on conformal p-values inside a uniform screen.

    Deterministic: p_j = (A_j + 1) / (n + 1), A_j the audited nulls scoring at or
    above test unit j. Randomised (Proposition 7): p_j = (A_j^> + U_j (1 + ties_j)) / (n + 1).
    Returns the indices of the selected test units and the p-values."""
    n, m = len(s_cal), len(s_test)
    nulls = np.sort(np.asarray(s_cal)[np.asarray(y_cal) == 0])
    lo = np.searchsorted(nulls, s_test, side="left")
    hi = np.searchsorted(nulls, s_test, side="right")
    if U is None:
        p = (len(nulls) - lo + 1) / (n + 1)
    else:
        p = (len(nulls) - hi + U * (1 + hi - lo)) / (n + 1)
    order = np.argsort(p, kind="stable")
    passing = np.nonzero(p[order] <= q * np.arange(1, m + 1) / m)[0]
    k = passing[-1] + 1 if len(passing) else 0
    return order[:k], p


def simulated_list_sizes(g, K, n, q, B, rng, fixed=True, randomised=True):
    """List sizes over B draws of the design and of labels drawn from the working
    model; g is P(null) for the units in score order."""
    return mc_list_sizes(g, K, n, q, B, rng, fixed_size=fixed, randomised=randomised)


def choose_screen_size(g, k_hat, n, q, rng, protocol=ADOPTED, quantile=None):
    """(K, feasible) at level q. Supports `screen="bayesian"`, `"law"`, and `"double"`."""
    N = len(g)
    pr = protocol
    if N <= n:
        return N, False
    if pr.screen == "bayesian":
        K, ok, _ = choose_screen_bayesian(
            g, N, k_hat, n, q, rng, draws=pr.screen_draws, min_nonempty=pr.min_nonempty,
            trim_hi=pr.trim_hi, fixed_size=pr.fixed_size, randomised=pr.randomised, quantile=quantile,
        )
        return K, ok
    if pr.screen == "double":
        K = int(min(max(2 * k_hat, min(2 * n, N)), N))
        floor = (K - n) / (q * (n + 1))
        return K, list_size_probability(g, K, n, q, int(np.ceil(pr.margin * floor))) >= pr.confidence
    grid = screen_grid(N, n, k_hat)
    best, best_val = None, -1.0
    best_any, best_any_val = grid[0], -1.0
    for K in grid:
        sizes = simulated_list_sizes(g, K, n, q, pr.screen_draws, rng, pr.fixed_size, pr.randomised)
        floor = (K - n) / (q * (n + 1))
        val = float(sizes.mean()) if quantile is None else float(np.quantile(sizes, quantile))
        if val > best_any_val:
            best_any, best_any_val = K, val
        if (sizes >= pr.margin * floor).mean() >= pr.confidence and val > best_val:
            best, best_val = K, val
    return (best, True) if best is not None else (best_any, False)


def _rank_feature(x):
    """Log rank quantile of each column within the pool, high score first."""
    x = np.asarray(x, float)
    r = np.argsort(np.argsort(-x, axis=0, kind="stable"), axis=0)
    return -np.log((r + 1) / len(x))


def _auc(s, y):
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    r = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1
    return (r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def pilot_score(features, pilot, y_pilot, rule, ridge=1.0):
    """A score chosen on the pilot labels only (Corollary 1: fixed before the main draw).

    rule="pick": the feature with the highest pilot AUC.
    rule="logit": ridge logistic regression of the label on the log-rank
    quantiles of every feature, fitted on the pilot; the score is its linear
    predictor. Features are columns, high is promising."""
    F = _rank_feature(features)
    if rule == "pick":
        aucs = [_auc(F[pilot, j], y_pilot) for j in range(F.shape[1])]
        return F[:, int(np.argmax(aucs))], int(np.argmax(aucs))
    from .designs import logistic_fit

    mu, sd = F.mean(0), F.std(0) + 1e-12
    Z = (F - mu) / sd
    fit = logistic_fit(Z[pilot], y_pilot, ridge=ridge)
    p = fit(Z)
    return np.log(p + 1e-12) - np.log1p(-p + 1e-12), None


def recalibrate(prior_logit, pilot, y_pilot, ridge=2.0, iterations=50):
    """P(Y=1) = sigmoid(a + b * prior_logit), (a, b) fitted on the pilot with a
    ridge pulling them toward (0, 1), so a small pilot moves a prior learned on
    other pools only as far as its labels justify. A function of the pilot only."""
    z = np.asarray(prior_logit, float)
    Z = np.column_stack([np.ones(len(pilot)), z[pilot]])
    yp = np.asarray(y_pilot, float)
    beta0 = np.array([0.0, 1.0])
    beta = beta0.copy()
    for _ in range(iterations):
        p = expit(Z @ beta)
        g = Z.T @ (p - yp) + ridge * (beta - beta0)
        H = (Z * (p * (1 - p))[:, None]).T @ Z + ridge * np.eye(2)
        step = np.linalg.solve(H, g)
        beta -= step
        if np.abs(step).max() < 1e-9:
            break
    return expit(beta[0] + beta[1] * z)


_SUBSYSTEM_ID_CACHE = []
_SUBSYSTEM_CACHE = {}


def _subsystem_index(systems):
    for ref, val in _SUBSYSTEM_ID_CACHE:
        if systems is ref:
            return val
    key = tuple(systems)
    cached = _SUBSYSTEM_CACHE.get(key)
    if cached is not None:
        if len(_SUBSYSTEM_ID_CACHE) >= 16:
            _SUBSYSTEM_ID_CACHE.pop(0)
        _SUBSYSTEM_ID_CACHE.append((systems, cached))
        return cached
    uniq, inv, counts = np.unique(systems, return_inverse=True, return_counts=True)
    sys_to_u = {str(s): u for u, s in enumerate(uniq)}
    elem_sets = None
    adj = []
    for u, s in enumerate(uniq):
        s_str = str(s)
        els = s_str.split("-")
        if len(els) <= 10:
            subs = [sys_to_u[sub] for sub in _subsystems(s_str) if sub in sys_to_u]
        else:
            if elem_sets is None:
                elem_sets = [frozenset(str(x).split("-")) for x in uniq]
            cur = elem_sets[u]
            subs = [v for v, es in enumerate(elem_sets) if es <= cur]
        adj.append(np.array(subs, dtype=np.int32))
    if len(_SUBSYSTEM_CACHE) >= 8:
        _SUBSYSTEM_CACHE.clear()
    out = (inv, counts, adj)
    _SUBSYSTEM_CACHE[key] = out
    if len(_SUBSYSTEM_ID_CACHE) >= 16:
        _SUBSYSTEM_ID_CACHE.pop(0)
    _SUBSYSTEM_ID_CACHE.append((systems, out))
    return out


def subsystem_relaxation_count(systems, audited):
    """Total pool structures whose chemical system is a subset of any audited system."""
    systems = np.asarray(systems)
    audited = np.asarray(audited, dtype=int)
    if len(audited) == 0:
        return 0
    inv, counts, adj = _subsystem_index(systems)
    hit = np.zeros(len(counts), dtype=bool)
    for u in np.unique(inv[audited]):
        hit[adj[u]] = True
    return int(counts[hit].sum())


def _choose_pilot_size(n_labels, protocol, N=100_000):
    pr = protocol
    if pr.screen != "bayesian" and pr.pilot_mode != "stratified":
        return int(n_labels * pr.pilot_share)
    return choose_pilot_size(N, n_labels, min(pr.levels), pilot_share=pr.pilot_share, max_pilot=pr.max_pilot)


def simulate_campaign(s, y, n_labels, seed, systems=None, y_final=None, design_model=None,
                      protocol=ADOPTED, features=None, score_rule=None, prior_logit=None, one_class="skip",
                      subsystem_closure=False):
    """One draw of the protocol on a pool with known labels.

    s: score, high is promising. y: 1 for stable (the label certified against).
    systems: chemical system of each unit; relaxations count every unit of an
    audited system (system-complete audits). y_final: a second label to report
    against, such as the final hull. Returns a dict, or None when a pilot is
    all one class under `one_class="skip"` or when the pool cannot fit the audit."""
    s, y = np.asarray(s, float), np.asarray(y, int)
    y_final = y if y_final is None else np.asarray(y_final, int)
    pr = protocol
    N = len(s)
    if N <= 1 or n_labels <= 0 or N <= n_labels:
        return None
    rng_pilot = np.random.default_rng([seed, n_labels, 101])
    rng_mc = np.random.default_rng([seed, n_labels, 3])
    u_main = np.random.default_rng([seed, n_labels, 7]).uniform(size=N)
    U = np.random.default_rng([seed, n_labels, 11]).uniform(size=N)
    if pr.tie_jitter > 0:
        rng_tie = np.random.default_rng([seed, n_labels, 19])
        fin = s[np.isfinite(s)]
        span = np.ptp(fin) if len(fin) else 1.0
        s = s + (span if span > 0 else 1.0) * pr.tie_jitter * rng_tie.standard_normal(N)

    post_fn = None
    picked = None
    q_star = K_star = None
    use_seq = (design_model is None) and (score_rule is None) and (prior_logit is None) and (pr.pilot_mode == "stratified")

    if design_model is None:
        if use_seq and pr.min_compression > 0 and N <= pr.min_compression * n_labels:
            pilot = np.zeros(0, dtype=int)
            rest = np.arange(N)
            n_main = n_labels
            q_star, K_star = pr.levels[0], N
        else:
            n_pilot = _choose_pilot_size(n_labels, pr, N=N)
            if n_pilot <= 0 or n_pilot >= N or N - n_pilot <= n_labels - n_pilot or n_labels - n_pilot <= 0:
                return None
            stopped_tail = False
            if use_seq and pr.tail_probe > 0:
                pilot, yp, stopped_tail = sequential_stratified_pilot(
                    s, n_pilot, min(pr.levels), rng_pilot, lambda i: y[i],
                    u0=0.03, systems=systems, sys_power=pr.sys_power, max_probe=pr.tail_probe,
                )
            elif pr.pilot_mode == "stratified":
                pilot = stratified_pilot(s, n_pilot, rng_pilot, u0=0.03, systems=systems, sys_power=pr.sys_power)
                yp = y[pilot]
            else:
                rank = np.argsort(np.argsort(-s, kind="stable"))
                n_top = max(int(N * pr.top_share), n_pilot)
                base = np.where(rank < n_top, 0.75 / n_top, 0.25 / max(N - n_top, 1))
                pilot = rng_pilot.choice(N, size=n_pilot, replace=False, p=base / base.sum())
                yp = y[pilot]
            flat = len(yp) > 0 and (yp.min() == yp.max())
            if flat and one_class == "skip":
                return None
            if score_rule is not None:
                # the pilot chooses the score; everything after this is a function of the pilot
                s, picked = pilot_score(features, pilot, yp, score_rule)
                if pr.tie_jitter > 0:
                    rng_tie2 = np.random.default_rng([seed, n_labels, 23])
                    span2 = np.ptp(s)
                    s = s + (span2 if span2 > 0 else 1.0) * pr.tie_jitter * rng_tie2.standard_normal(N)
            n_main = n_labels - len(pilot)
            rest = np.setdiff1d(np.arange(N), pilot)
            if stopped_tail:
                q_star, K_star = pr.levels[0], len(rest)
            else:
                if prior_logit is not None:
                    m_hat = recalibrate(prior_logit, pilot, yp)[rest]
                elif pr.screen == "bayesian":
                    fit = monotone_logit_rank_fit(s, s[pilot], yp)
                    m_hat = fit(s[rest])
                    post_fn = fit.posterior_null_fn
                elif flat:
                    m_hat = np.full(len(rest), (yp.sum() + 0.5) / (len(pilot) + 1))
                else:
                    m_hat = log_rank_fit(s, s[pilot], yp)(s[rest])
                quantile = None
    else:
        pilot = np.zeros(0, dtype=int)
        n_main = n_labels
        rest = np.arange(N)
        m_hat = np.asarray(design_model, float)
        quantile = None if pr.screen == "bayesian" else 0.2

    order = np.argsort(-s[rest], kind="stable")
    if q_star is None:
        g = 1.0 - m_hat[order]
        g_eval = post_fn(s[rest][order], pr.screen_draws, rng_mc) if post_fn is not None else g
        crn = make_screen_crn(n_main, len(rest), pr.screen_draws, rng_mc) if (pr.screen == "bayesian" and pr.fixed_size) else None
        last_K = None
        for q in pr.levels:
            k_hat, _ = population_threshold(s[rest], m_hat, uniform_design(len(rest), n_main), q)
            if pr.screen == "bayesian":
                K, ok, _ = choose_screen_bayesian(
                    g_eval, len(rest), k_hat, n_main, q, rng_mc, draws=pr.screen_draws,
                    min_nonempty=pr.min_nonempty, trim_hi=pr.trim_hi, fixed_size=pr.fixed_size,
                    randomised=pr.randomised, quantile=quantile, crn=crn,
                )
                if len(pr.levels) == 1:
                    ok = True
            else:
                K, ok = choose_screen_size(g, k_hat, n_main, q, rng_mc, pr, quantile)
            last_K = K
            if ok:
                q_star, K_star = q, K
                break
        if q_star is None:
            q_star, K_star = pr.levels[-1], last_K
    pool = rest[order[:K_star]]
    u = u_main[pool]
    if pr.fixed_size:
        d = np.zeros(K_star, bool)
        d[np.argsort(u)[:min(n_main, K_star)]] = True
    else:
        d = u < n_main / K_star
    cal, test = pool[d], pool[~d]
    if len(cal) == 0 or len(test) == 0:
        return None
    idx, _ = conformal_bh(s[cal], y[cal], s[test], q_star, U[test] if pr.randomised else None)
    sel = test[idx]
    audited = np.concatenate([pilot, cal])
    if systems is None:
        relaxed = len(audited)
    elif subsystem_closure:
        relaxed = subsystem_relaxation_count(systems, audited)
    else:
        systems = np.asarray(systems)
        relaxed = int(np.isin(systems, systems[audited]).sum())
    # what the same relaxations find when spent on the top predictions
    top = np.argsort(-s)[:relaxed]
    return {"seed": seed, "labels": n_labels, "target_q": float(pr.levels[0]), "q": q_star, "K": int(K_star),
            "pilot_used": int(len(pilot)), "relaxed": relaxed,
            "certified": len(sel), "true_certified": int(y[sel].sum()), "final_certified": int(y_final[sel].sum()),
            "audited_hits": int(y[audited].sum()),
            "greedy_hits": int(y[top].sum()), "greedy_final": int(y_final[top].sum()),
            "picked": picked if score_rule is not None and design_model is None else None}


def summarise_draws(rows):
    """Mean over draws of the quantities a leaderboard reports."""
    import pandas as pd

    b = pd.DataFrame(rows)
    if len(b) == 0:
        return {"draws": 0, "kept_target": np.nan, "certified": 0.0, "certified_sem": 0.0,
                "true_certified": 0.0, "final_certified": 0.0, "fdr": 0.0, "fdr_sem": 0.0,
                "fdr_final": 0.0, "fdr_final_sem": 0.0,
                "empty": 1.0, "relaxed": 0.0, "greedy_hits": 0.0, "certified_per_label": 0.0,
                "true_per_relaxation": 0.0, "greedy_per_relaxation": 0.0}
    fdp = np.where(b.certified > 0, 1 - b.true_certified / b.certified.clip(lower=1), 0.0)
    fdp_fin = np.where(b.certified > 0, 1 - b.final_certified / b.certified.clip(lower=1), 0.0)
    n = len(b)
    if "target_q" in b.columns:
        kept_t = float(np.isclose(b.q, b.target_q).mean())
    else:
        kept_t = float((b.q == b.q.min()).mean())
    return {"draws": n, "kept_target": kept_t if n else np.nan,
            "certified": b.certified.mean(), "certified_sem": b.certified.std() / np.sqrt(n) if n > 1 else 0.0,
            "true_certified": b.true_certified.mean(), "final_certified": b.final_certified.mean(),
            "fdr": fdp.mean(), "fdr_sem": float(fdp.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
            "fdr_final": fdp_fin.mean(), "fdr_final_sem": float(fdp_fin.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
            "empty": float((b.certified == 0).mean()),
            "relaxed": b.relaxed.mean(), "greedy_hits": b.greedy_hits.mean(),
            "certified_per_label": b.certified.mean() / b.labels.iloc[0],
            "true_per_relaxation": b.true_certified.mean() / max(b.relaxed.mean(), 1e-9),
            "greedy_per_relaxation": b.greedy_hits.mean() / max(b.relaxed.mean(), 1e-9)}


def leaderboard(scores, y, n_labels=100, draws=50, systems=None, y_final=None, protocol=ADOPTED, seed0=0,
                one_class="flat", subsystem_closure=False):
    """One row per model: certified discoveries per DFT label and the rest.

    scores: {model name: score array, high is promising}. Draws share seeds
    across models, so differences between models are paired."""
    import pandas as pd

    rows = []
    for name, s in scores.items():
        draws_ = []
        skipped = 0
        for rep in range(seed0, seed0 + draws):
            r = simulate_campaign(s, y, n_labels, rep, systems, y_final, protocol=protocol, one_class=one_class,
                                  subsystem_closure=subsystem_closure)
            if r is None:
                skipped += 1
            else:
                draws_.append(r)
        row = {"model": name, "labels": n_labels, **summarise_draws(draws_), "one_class_pilots": skipped}
        rows.append(row)
    out = pd.DataFrame(rows).sort_values("certified_per_label", ascending=False).reset_index(drop=True)
    return out


def load_wbm_pool(data_dir="data", subsystem_closure=True):
    """The paper's WBM pool (steps 4 and 5) with every model's pool-aware score.

    When `subsystem_closure=True` (default), returns the subsystem-complete hull
    label (`e_hull_mp_plus_all <= 1e-6`), which by stoichiometric convexity equals
    the final merged-pool hull label; otherwise returns `e_hull_own_system <= 1e-6`.
    Returns `(scores dict, y, y_final, systems, ids)`.
    """
    import os
    import re

    import pandas as pd

    w = pd.read_csv(os.path.join(data_dir, "wbm_frame_slim.csv.gz"), index_col=0, usecols=["material_id", "formula", "step"])
    h = pd.read_csv(os.path.join(data_dir, "wbm_hulls.csv.gz"), index_col=0)
    ph = pd.read_csv(os.path.join(data_dir, "wbm_predhull_scores.csv.gz"), index_col=0)
    late = w[w.step.isin([4, 5])]
    late = late[late.index.isin(ph.index) & h.loc[late.index, "e_hull_own_system"].notna()]
    ids = late.index
    # a missing prediction (24 units for m3gnet, 7 for mace_mp_0) ranks last
    scores = {c.removeprefix("e_predhull_"): -ph.loc[ids, c].fillna(ph[c].max()).to_numpy() for c in ph.columns}
    if all(m in scores for m in STRONG_MODELS):
        scores["ensemble_lcb"] = lcb_score(np.column_stack([scores[m] for m in STRONG_MODELS]))
    y_own = (h.loc[ids, "e_hull_own_system"] <= 1e-6).to_numpy(int)
    y_fin = (h.loc[ids, "e_hull_mp_plus_all"] <= 1e-6).to_numpy(int)
    y = y_fin if subsystem_closure else y_own
    systems = late.formula.map(lambda f: "-".join(sorted(set(re.findall(r"[A-Z][a-z]?", f))))).to_numpy()
    return scores, y, y_fin, systems, np.asarray(ids)
