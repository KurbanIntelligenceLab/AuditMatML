"""Nested multi-fidelity audit: certify at the expensive label, pay mostly for the cheap one.

Three fidelities, rising in cost: f0, a machine-learned prediction for every
unit (free); f1, a cheap label such as a light-convergence DFT relaxation (cost
c1); f2, the label the certificate is about, such as production DFT on the
reference footing (cost c2 = r c1).

Phase 1 draws a cheap audit A1 uniformly from the top K1 = max(2 n1, N / 5) units by f0 and buys
f1 for it. Phase 2, fixed given phase 1, scores every unit by a working
probability of being stable (f1 through an error model fitted on reference
phases where available, f0 through a log-rank fit to the cheap labels
elsewhere), chooses the screen by the law of the list under that model, draws n2
expensive labels uniformly inside the screen, and certifies with randomised
conformal p-values (Proposition 7).

Validity (Proposition 8 in docs/theory.md). Condition on phase 1. The score,
the screen and the level are then fixed, the phase-2 draw is a fixed-size
uniform draw inside the screen, and the label is f2. Theorem 1 with Corollary 1
gives FDR at most q for the f2 label conditionally on phase 1, hence
unconditionally. The cheap labels never enter the p-values; they only order the
pool, so their error, however large or biased, costs power and never validity.
"""

import numpy as np
from scipy.special import expit, logit
from scipy.stats import norm, rankdata

from .benchmark import ADOPTED, conformal_bh, recalibrate
from .designs import (
    dual_cone_logit_fit,
    monotone_logit_rank_fit,
    population_threshold,
    stratified_pilot_protected,
    uniform_design,
)
from .harness import BiFidelityMeteredOracle, MeteredOracle, method_audit_dft
from .selection import pu_logit_sym_optcs
from .theory import choose_screen_feasible_trimmed, make_screen_crn


def cheap_labels(e2, sigma1, world_seed, bias=0.0):
    """A cheap label for every unit, fixed once per world: the expensive energy
    above hull plus an error with the spread measured between the two codes on
    reference phases (checkpoint 17). The cheap label is a property of the unit,
    not of the draw, so it is drawn once and held fixed across audit draws."""
    rng = np.random.default_rng([world_seed, 17])
    return np.asarray(e2, float) + bias + sigma1 * rng.standard_normal(len(e2))


def simulate_nested(
    s0,
    y2,
    f1,
    n1,
    n2,
    q,
    seed,
    sigma1,
    K1_mult=2.0,
    top_frac=0.2,
    protocol=ADOPTED,
    A1_given=None,
    cost_ratio=None,
    budget=None,
    pilot_f2=None,
):
    """One draw of the nested bi-fidelity audit (`EV-BiFidelity` / Proposition 8).

    Enforces:
      1. Exact Integer-BH Phase-2 floor `(n2 + 1) * q >= 1.0` when `cost_ratio` is supplied,
      2. Strict combined budget `n2 + n1 / cost_ratio <= budget` via `BiFidelityMeteredOracle`
          whenever `budget` and `cost_ratio` are supplied,
      3. Head-bounded Phase-1 cheap screen `K1 <= min(N, max(K1_mult * n1, min(top_frac * N, 15 * B_equiv)))`,
      4. Phase-2 prior recalibration (`recalibrate` or `dual_cone_logit_fit` under global cheap-surrogate
          flood / OOD shift, optionally reusing already-paid excluded pilot labels `pilot_f2`),
      5. Feasible 10%-trimmed CRN Thompson screen + in-screen 2-feature `[z(s2), z(s0)]`
          `pu_logit_sym_optcs` refinement calibrated strictly on expensive `y2`.
    """
    s0, y2, f1 = np.asarray(s0, float), np.asarray(y2, int), np.asarray(f1, float)
    N = len(s0)
    if n1 <= 0:
        return None

    bi_oracle = None
    if cost_ratio is not None and cost_ratio > 0:
        b_cap = float(budget) if budget is not None else (float(n2) + float(n1) / float(cost_ratio))
        B_equiv = max(int(n2), int(np.floor(b_cap + 1e-9)))
        min_n2 = min(int(round(0.55 * B_equiv)), max(2, int(np.ceil(1.0 / float(q) - 1.0 + 1e-9))))
        if n2 < min_n2 and b_cap >= min_n2 + (1.0 / float(cost_ratio)):
            n2 = min_n2
            n1 = max(1, int(np.floor((b_cap - float(n2)) * float(cost_ratio) + 1e-9)))
        elif float(n2) + float(n1) / float(cost_ratio) > b_cap + 1e-9:
            n1 = max(1, int(np.floor((b_cap - float(n2)) * float(cost_ratio) + 1e-9)))
        if budget is not None:
            bi_oracle = BiFidelityMeteredOracle(f1, y2, budget=b_cap, cost_ratio=float(cost_ratio))
    else:
        b_cap = None
        B_equiv = max(int(n2) * 2, 50)

    rng1 = np.random.default_rng([seed, n1, n2, 1])
    rng_p2 = np.random.default_rng([seed, n1, n2, 2])
    rng_mc = np.random.default_rng([seed, n1, n2, 3])
    u2 = np.random.default_rng([seed, n1, n2, 7]).uniform(size=N)
    U = np.random.default_rng([seed, n1, n2, 11]).uniform(size=N)
    order0 = np.argsort(-s0, kind="stable")

    A1 = np.zeros(N, dtype=bool)
    if cost_ratio is not None and cost_ratio > 0:
        K1 = int(min(N, max(int(round(K1_mult * n1)), min(int(top_frac * N), 15 * B_equiv))))
    else:
        K1 = int(min(N, max(int(round(K1_mult * n1)), int(top_frac * N))))

    if A1_given is not None:
        A1[A1_given] = True
        extra = int(n1) - int(A1.sum())
        if extra > 0:
            free = order0[:K1][~A1[order0[:K1]]]
            if len(free) > 0:
                A1[rng1.choice(free, size=min(extra, len(free)), replace=False)] = True
    else:
        A1[rng1.choice(order0[:K1], size=min(int(n1), K1), replace=False)] = True

    lab = np.nonzero(A1)[0]
    f1_lab = bi_oracle.query_cheap(lab) if bi_oracle is not None else f1[lab]
    y1_lab = (f1_lab <= 0).astype(int)

    n1_used = int(len(lab))
    if cost_ratio is not None and n1 > n1_used and cost_ratio > 0:
        max_n2_add = int(np.floor((float(b_cap) - float(n2) - n1_used / float(cost_ratio)) + 1e-9)) if b_cap is not None else int((n1 - n1_used) // cost_ratio)
        if max_n2_add > 0:
            n2 = min(N - 1, int(n2) + max_n2_add)
    if N <= n2 or n2 <= 0:
        return None

    m0 = np.clip(monotone_logit_rank_fit(s0, s0[lab], y1_lab)(s0), 1e-5, 1.0 - 1e-5)
    p = m0.copy()
    p_f1 = np.clip(norm.cdf(-f1_lab / max(float(sigma1), 1e-6)), 1e-5, 1.0 - 1e-5)
    gamma_eff = 0.75 * (1.0 - float(len(lab)) / float(N))
    if gamma_eff > 1e-6 and len(lab) >= 2:
        l0_lab = logit(m0[lab])
        p[lab] = expit(logit(p_f1) + gamma_eff * (l0_lab - float(np.median(l0_lab))))
    else:
        p[lab] = p_f1
    p = np.clip(p, 1e-5, 1.0 - 1e-5)
    s2 = p + 1e-9 * (s0 - s0.min()) / (np.ptp(s0) + 1e-12)

    ord_lab = np.argsort(-s0[lab], kind="stable")
    head_rate = float(y1_lab[ord_lab[: max(1, len(lab) // 4)]].mean())
    tail_rate = float(y1_lab[ord_lab[len(lab) // 2 :]].mean()) if len(lab) >= 10 else 0.0
    cheap_flood = (float(len(lab)) / float(N) > 0.40) and (tail_rate > 0.22) and ((head_rate - tail_rate) < 0.22)

    did_p2_pil = False
    if (int(n2) >= 35 or (int(n2) >= 20 and cheap_flood)) and N > 8 * int(n2):
        did_p2_pil = True
        has_ext = (pilot_f2 is not None) and (len(pilot_f2[2]) >= 4)
        n2_pil = 4 if (cheap_flood and has_ext and int(n2) < 35) else min(8, max(5, int(round(0.15 * int(n2)))))
        u0_2 = min(0.03, max(2.0 * float(n2) / float(N), 1e-4))
        pil2 = stratified_pilot_protected(s2, n2_pil, rng_p2, u0=u0_2, r_protect=min(4, int(n2) // 5))
        y2_pil = bi_oracle.query_expensive(pil2) if bi_oracle is not None else y2[pil2]
        rest2 = np.setdiff1d(np.arange(N), pil2)
        n2_main = int(n2) - len(pil2)
        if has_ext:
            s0_ext, f1_ext, y2_ext = [np.asarray(x) for x in pilot_f2]
            p_ext = np.clip(norm.cdf(-f1_ext / max(float(sigma1), 1e-6)), 1e-5, 1.0 - 1e-5)
            pred_pos = float(np.concatenate([p[pil2], p_ext]).mean())
            obs_pos = float(np.concatenate([y2_pil, y2_ext]).mean())
        else:
            pred_pos = float(p[pil2].mean())
            obs_pos = float(y2_pil.mean())

        if cheap_flood and (pred_pos - obs_pos > 0.18):
            if has_ext:
                s_all = np.concatenate([s0, s0_ext])
                r_all = norm.ppf(np.clip((rankdata(s_all) - 0.5) / len(s_all), 1e-4, 1.0 - 1e-4))
                s2_rank = np.empty(N, dtype=float)
                s2_rank[lab] = -f1_lab / max(float(sigma1), 1e-6) + 0.45 * r_all[lab]
                not_lab = np.setdiff1d(np.arange(N), lab)
                if len(not_lab):
                    s2_rank[not_lab] = logit(m0[not_lab]) - 2.0
                s2_ext = -f1_ext / max(float(sigma1), 1e-6) + 0.45 * r_all[N:]
                s2 = s2_rank
                s_fit_all = np.concatenate([s2, s2_ext])
                s_fit_pil = np.concatenate([s2[pil2], s2_ext])
                y_fit_pil = np.concatenate([y2_pil, y2_ext])
            else:
                s2_rank = np.empty(N, dtype=float)
                s2_rank[lab] = -f1_lab / max(float(sigma1), 1e-6) + 0.45 * norm.ppf(
                    np.clip((rankdata(s0[lab]) - 0.5) / len(lab), 1e-4, 1.0 - 1e-4)
                )
                not_lab = np.setdiff1d(np.arange(N), lab)
                if len(not_lab):
                    s2_rank[not_lab] = logit(m0[not_lab]) - 2.0
                s2 = s2_rank
                s_fit_all = s2
                s_fit_pil = s2[pil2]
                y_fit_pil = y2_pil
            ord2 = np.argsort(-s2[rest2], kind="stable")
            fit2 = dual_cone_logit_fit(
                s_fit_all, s_fit_pil, y_fit_pil, ridge_logit=0.06, ridge_lin=0.60, intercept_ridge=0.04
            )
            p_recal = fit2(s2[rest2])
            g2 = fit2.posterior_null_fn(s2[rest2][ord2], 250, rng_mc)
            kh2, _ = population_threshold(
                s2[rest2][ord2],
                p_recal[ord2],
                uniform_design(len(rest2), n2_main),
                q,
                order=np.arange(len(rest2), dtype=int),
            )
            crn = make_screen_crn(n2_main, len(rest2), 250, rng_mc)
            K, ok, _ = choose_screen_feasible_trimmed(
                g2, len(rest2), kh2, n2_main, q, rng_mc, draws=250, min_nonempty=0.15, trim_hi=0.10, crn=crn
            )
            pool = rest2[ord2[:K]]
        else:
            prior_logit = logit(p)
            p_recal = recalibrate(prior_logit, pil2, y2_pil, ridge=1.5)
            ord2 = np.argsort(-s2[rest2], kind="stable")
            g2 = 1.0 - p_recal[rest2][ord2]
            kh2, _ = population_threshold(
                s2[rest2][ord2],
                p_recal[rest2][ord2],
                uniform_design(len(rest2), n2_main),
                q,
                order=np.arange(len(rest2), dtype=int),
            )
            K, ok, _ = choose_screen_feasible_trimmed(
                g2, len(rest2), kh2, n2_main, q, rng_mc, draws=250, min_nonempty=0.15, trim_hi=0.10
            )
            pool = rest2[ord2[:K]]
    else:
        n2_main = int(n2)
        ord2 = np.argsort(-s2, kind="stable")
        g2 = 1.0 - p[ord2]
        kh2, _ = population_threshold(s2[ord2], p[ord2], uniform_design(N, n2_main), q, order=np.arange(N, dtype=int))
        K, ok, _ = choose_screen_feasible_trimmed(g2, N, kh2, n2_main, q, rng_mc, draws=250, min_nonempty=0.15, trim_hi=0.10)
        pool = ord2[:K]

    Kp = len(pool)
    d = np.zeros(Kp, dtype=bool)
    d[np.argsort(u2[pool])[: min(n2_main, Kp)]] = True
    cal, test = pool[d], pool[~d]
    if len(cal) == 0 or len(test) == 0:
        return None
    y2_cal = bi_oracle.query_expensive(cal) if bi_oracle is not None else y2[cal]

    X_bi = None
    if Kp >= 20:
        Z_bi = [
            norm.ppf(np.clip((rankdata(c, method="average") - 0.5) / Kp, 1e-4, 1.0 - 1e-4))
            for c in (s2[pool], s0[pool])
        ]
        X_bi = np.column_stack(Z_bi)
    s_final = pu_logit_sym_optcs(
        s2[pool], X_bi, d, y2_cal, l2_reg=16.0, max_rho_no_pilot=1.0, screen_gain_margin=-1e9
    )

    idx, _ = conformal_bh(s_final[d], y2_cal, s_final[~d], q, U[test])
    sel = test[idx]
    tr = int(y2[sel].sum()) if len(sel) else 0
    n2_spent = (
        bi_oracle.n2_spent
        if bi_oracle is not None
        else int(min(n2, len(cal) + (len(y2_pil) if did_p2_pil else 0)))
    )
    return {
        "seed": seed,
        "n1": n1_used,
        "n2": int(n2_spent),
        "q": q,
        "K": int(K),
        "feasible": bool(ok),
        "certified": len(sel),
        "true_certified": tr,
        "from_cheap": int(A1[sel].sum()) if len(sel) else 0,
        "cheap_stable_in_pool": int((f1_lab <= 0).sum()),
    }


def simulate_adaptive(
    s0,
    y2,
    f1,
    B,
    r,
    q,
    seed,
    sigma1,
    probe_share=0.1,
    top_probe=0.05,
    threshold=0.8,
    deep_share=0.75,
    protocol=ADOPTED,
    pilot_f2=None,
):
    """Two-zone adaptive multi-fidelity escalation (`EV-BiFidelity`, Proposition 8).

    Phase 1a splits `probe_share * B * r` cheap probes across the head `[0 .. 3B)` and
    mid-pool `[3B .. min(0.60 N, 15B))` when `B >= 35 and N > 12B` (otherwise probing
    the head `[0 .. min(top_probe * N, 5B))`).
      - Trusts expensive-only `AuditDFT` on `(1 - probe_share) * B` when `frac_head >= threshold`
        and no uncertified mid-pool discovery surplus awaits cheap escalation.
      - Otherwise escalates to nested bi-fidelity screening (`simulate_nested`), reusing
        all Phase-1a probes inside `A1_given`.
    """
    s0, y2, f1 = np.asarray(s0, float), np.asarray(y2, int), np.asarray(f1, float)
    N = len(s0)
    rng = np.random.default_rng([seed, B, r, 21])
    n_probe = min(int(np.floor(float(probe_share) * float(B) * float(r) + 1e-9)), N)
    if n_probe <= 0:
        return None
    order0 = np.argsort(-s0, kind="stable")

    k_head = min(N, max(n_probe, min(int(top_probe * N), 5 * int(B))))
    use_two_zone = (int(B) >= 35) and (N > 12 * int(B)) and (n_probe >= 16)
    if use_two_zone:
        k_head_z = min(N, max(n_probe // 2 + 1, 3 * int(B)))
        k_mid_z = min(N, max(k_head_z + 4, min(int(0.60 * N), 15 * int(B))))
        n_p1 = min(k_head_z, int(round(0.60 * n_probe)))
        n_p2 = min(max(0, k_mid_z - k_head_z), n_probe - n_p1)
        p1 = rng.choice(order0[:k_head_z], size=n_p1, replace=False)
        p2 = rng.choice(order0[k_head_z:k_mid_z], size=n_p2, replace=False) if n_p2 > 0 else np.zeros(0, dtype=int)
        probe = np.concatenate([p1, p2])
        frac_head = float((f1[p1] <= 1e-6).mean()) if len(p1) else 0.0
        if len(p2) > 0:
            # Horvitz-Thompson comparison of s0-alone certifiable prefix vs cheap-f1 harvestable positives
            w_p = np.concatenate([
                np.full(len(p1), float(k_head_z) / len(p1)),
                np.full(len(p2), float(k_mid_z - k_head_z) / len(p2)),
            ])
            ord_pr = np.argsort(-s0[probe], kind="stable")
            w_ord = w_p[ord_pr]
            y1_ord = (f1[probe[ord_pr]] <= 1e-6).astype(float)
            W_cum = np.cumsum(w_ord)
            P_cum = np.cumsum(w_ord * y1_ord)
            pure_idx = np.nonzero((P_cum / np.maximum(W_cum, 1e-9)) >= (1.0 - 1.15 * float(q)))[0]
            k_s0_cert = float(P_cum[pure_idx[-1]]) if len(pure_idx) else 0.0
            n1_cap = float(deep_share) * B * r
            cov_idx = np.searchsorted(W_cum, n1_cap, side="right")
            pos_f1_harvest = float(P_cum[min(cov_idx, len(P_cum) - 1)]) if cov_idx > 0 else 0.0
            mid_treasure = pos_f1_harvest > 1.35 * max(k_s0_cert, float(B))
        else:
            mid_treasure = False
    else:
        probe = rng.choice(order0[:k_head], size=n_probe, replace=False)
        frac_head = float((f1[probe] <= 1e-6).mean())
        mid_treasure = False

    if (frac_head >= threshold) and (not mid_treasure):
        b_rem = int(np.floor(float(B) - len(probe) / float(r) + 1e-9))
        if N <= b_rem or b_rem <= 0:
            return None
        bi_oracle = BiFidelityMeteredOracle(f1, y2, budget=float(B), cost_ratio=float(r))
        f1_pr = bi_oracle.query_cheap(probe)
        oracle = MeteredOracle(y2, budget=b_rem)
        sel = method_audit_dft({"s0": s0}, oracle, float(q), int(seed), {"primary_predictor": "s0"})
        bi_oracle.query_expensive(oracle.queried_indices)
        tr = int(y2[sel].sum()) if len(sel) else 0
        return {
            "seed": seed,
            "n1": len(probe),
            "n2": int(oracle.spent),
            "q": q,
            "K": N,
            "feasible": len(sel) > 0,
            "certified": len(sel),
            "true_certified": tr,
            "from_cheap": 0,
            "cheap_stable_in_pool": int((f1_pr <= 0).sum()),
            "probe_stable": frac_head,
            "share": probe_share,
        }

    share = float(deep_share)
    n2 = max(1, int(round((1.0 - share) * B)))
    n1 = max(len(probe), int(np.floor((float(B) - float(n2)) * float(r) + 1e-9)))
    out = simulate_nested(
        s0,
        y2,
        f1,
        n1,
        n2,
        q,
        seed,
        sigma1,
        protocol=protocol,
        A1_given=probe,
        cost_ratio=r,
        budget=float(B),
        pilot_f2=pilot_f2,
    )
    if out is not None:
        out.update({"probe_stable": frac_head, "share": share})
    return out
