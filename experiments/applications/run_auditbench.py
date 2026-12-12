"""Master parallel benchmark runner for AuditBench v3 (zero live QE runs).

Answers one unifying question across every track, metric, and split:
  "For a given model and verification budget, how many discoveries can you trust,
   and does that hold on data the model has not seen?"

Produces separated, standalone-reproducible CSV artifacts in `results/auditbench/`:
  1. Governance & Manifests:
     - `split_manifest.csv`, `leakage_cards.json`, `croissant.json`
       (35 Core pools across 4 tracks + 57 Extension pools across 2 extensions
        + 10 Train source pools + two-part `Blind-QE-Dev` / `Blind-QE-Challenge`
        with SHA-256 label commitments; zero cross-tier cluster overlap).
  2. Comparison A — Models Under One Fixed Reference Procedure (`fixed_top_k_conformal`):
     - `model_report_cards.csv`: ML regression/ranking metrics paired with
       separated `audited_hits`, `true_certified` (`q10/q50/q90`), `fdr`,
       `conditional_fdr_nonempty`, `empty`, `random_hits_at_b`, and gain over
       each track's classical domain baseline across `Val-ID`, `Val-OOD`,
       `Test-ID`, and `Test-OOD`.
     - `wbm_26models_summary.csv`: 26 WBM models (17 `MPtrj-Strict` incl.
       `voronoi_rf` + 9 `Open-Foundation`) + 4 consensus/LCB ensembles under
       both `fixed_top_k_conformal` and `audit_dft`.
  3. Comparison B — Audit Procedures on Fixed Predictions (13 deployable + ceiling):
     - `method_pool_summary.csv`, `method_domain_tier.csv`,
       `method_domain_significance.csv`, `method_tier_leaderboard.csv`,
       `method_significance.csv`, `method_q_sensitivity.csv`.
  4. Comparison C — Multi-Fidelity Pipelines, Compute Cost & Threshold Sweeps:
     - `multifidelity_real_benchmarks.csv` (`OC20-Dense` ML->SP->Dense DFT,
       `QMOF` PMTransformer->PBE->HSE06, `QMugs` 2D->GFN2-xTB->DFT, and
       `MF-PCBA` SD->DR extension).
     - `compute_cost_savings.csv`, `oqmd_bridge_adopted.csv`, and
       `threshold_sensitivity.csv`.
  5. Extensions Outside Headline Claims (`is_core_track=False`):
     - `extensions_pool_summary.csv` and `extensions_leaderboard.csv`
       (`MF-PCBA` 12 doubly-measured bioassays + `ProteinGym` 45 manual-cutoff assays).

Usage:
    python experiments/applications/run_auditbench.py [draws] [out_dir]
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import argparse
import time

import numpy as np
import pandas as pd

from auditmatml.designs import lcb_score
from auditmatml.harness import (
    ABLATION_METHODS,
    BENCHMARK_METHODS,
    compute_label_commitment_sha256,
    evaluate_method_draw,
    evaluate_model_predictions,
    hierarchical_bootstrap_ci,
    method_audit_dft,
    method_auditmatml,
    method_fixed_top_k_conformal,
    method_oracle_screen,
    paired_cluster_test,
    paired_stratified_domain_test,
    stratified_domain_bootstrap_ci,
    summarise_method_draws,
)

EVAL_METHODS = {
    **BENCHMARK_METHODS,
    "audit_dft": ABLATION_METHODS["audit_dft"],
    "audit_dft_lcb": ABLATION_METHODS["audit_dft_lcb"],
}
from auditmatml.multifidelity import simulate_adaptive, simulate_nested
from auditmatml.splits import (
    CORE_DOMAINS,
    MPTRJ_STRICT_MODELS,
    build_blind_qe_manifest_entries,
    export_croissant_metadata,
    load_all_benchmark_splits,
    prior_for_pool,
    qe_holdout_systems,
)

_POOLS = None
_PRIORS = None

BUDGET_TIERS = {
    "crystal_stability": {"low": 50, "standard": 100, "high": 250},
    "adsorption_search": {"low": 15, "standard": 25, "high": 40},
    "mof_escalation": {"low": 50, "standard": 100, "high": 250},
    "molecular_screening": {"low": 50, "standard": 100, "high": 250},
    "mf_pcba": {"low": 50, "standard": 100, "high": 250},
    "proteingym": {"low": 50, "standard": 100, "high": 250},
}


def _is_canonical_core_pool(p) -> bool:
    """Exclude `_open` duplicate mirrors of `_mptrj` WBM pools in procedure aggregations."""
    return bool(p.leakage.is_core_track) and (not p.pool_id.endswith("_open"))


def _eval_model_report_card_worker(args):
    pool_idx, budget_tier, budget, q, draws, seed0 = args
    p = _POOLS[pool_idx]
    if len(p.y) <= budget:
        return []
    cards = evaluate_model_predictions(
        p,
        budgets=(budget,),
        q=q,
        draws=draws,
        reference_method="fixed_top_k_conformal",
        seed0=seed0,
    )
    for c in cards:
        c["budget_tier"] = budget_tier
    return cards


def _eval_wbm_model_worker(args):
    pool_idx, model_name, budget, q, draws, seed0 = args
    p = _POOLS[pool_idx]
    s = p.scores[model_name]
    ehull_mae = float((p.ml_metrics or {}).get(model_name, np.nan))

    # 1. Method-neutral reference (`fixed_top_k_conformal`)
    ref_draws = [
        evaluate_method_draw(
            method_fixed_top_k_conformal,
            {model_name: s},
            p.y,
            budget,
            q,
            seed0 + sd,
            model_name,
            None,
            systems=p.systems,
            y_final=p.y_final,
            subsystem_closure=True,
        )
        for sd in range(draws)
    ]
    ref_sum = summarise_method_draws(ref_draws)
    ref_final = float(np.mean([r["final_certified"] for r in ref_draws]))

    # 2. First-principles `AuditDFT` (`method_audit_dft`, single predictor)
    ad_draws = [
        evaluate_method_draw(
            method_audit_dft,
            {model_name: s},
            p.y,
            budget,
            q,
            seed0 + sd,
            model_name,
            None,
            systems=p.systems,
            y_final=p.y_final,
            subsystem_closure=True,
        )
        for sd in range(draws)
    ]
    r_ad = summarise_method_draws(ad_draws)
    ad_final = float(np.mean([r["final_certified"] for r in ad_draws]))
    ad_fdr_final = float(np.mean([r["fdp_final"] for r in ad_draws]))

    if model_name == "voronoi_rf":
        track = "Classical-Baseline"
    elif model_name in ("ensemble_mptrj", "ensemble_mptrj_lcb", "ensemble_open", "ensemble_open_lcb"):
        track = "Ensemble"
    elif model_name in MPTRJ_STRICT_MODELS:
        track = "MPtrj-Strict"
    else:
        track = "Open-Foundation"

    return {
        "pool_id": p.pool_id,
        "tier": p.tier,
        "shift_scope": p.leakage.shift_scope,
        "model": model_name,
        "track": track,
        "N": len(p.y),
        "n_pos": int(p.y.sum()),
        "budget": budget,
        "q": float(q),
        "ehull_mae_ev": ehull_mae,
        # Reference procedure (`fixed_top_k_conformal`)
        "ref_audited_hits": float(ref_sum["audited_hits"]),
        "ref_certified": float(ref_sum["certified"]),
        "ref_certified_se": float(ref_sum["certified_sem"]),
        "ref_true_certified": float(ref_sum["true_certified"]),
        "ref_final_certified": ref_final,
        "ref_true_q50": float(ref_sum["true_q50"]),
        "ref_fdr": float(ref_sum["fdr"]),
        "ref_cond_fdr": float(ref_sum["conditional_fdr_nonempty"]),
        "ref_empty": float(ref_sum["empty"]),
        "ref_relaxed": float(ref_sum["relaxed"]),
        # Adaptive `AuditDFT` (`method_audit_dft`)
        "adopted_certified": float(r_ad["certified"]),
        "adopted_certified_se": float(r_ad["certified_sem"]),
        "adopted_true_certified": float(r_ad["true_certified"]),
        "adopted_final_certified": ad_final,
        "adopted_fdr": float(r_ad["fdr"]),
        "adopted_fdr_final": ad_fdr_final,
        "adopted_empty": float(r_ad["empty"]),
        "adopted_relaxed": float(r_ad["relaxed"]),
        "adopted_true_per_relaxation": float(r_ad["true_per_relaxation"]),
    }


def _eval_pool_methods_worker(args):
    pool_idx, budget_tier, budget, q, draws, seed0 = args[:6]
    matched_lcb = bool(args[6]) if len(args) > 6 else False
    p = _POOLS[pool_idx]
    if len(p.y) <= budget:
        return None
    src_prior = prior_for_pool(p, _PRIORS, matched_lcb=matched_lcb)
    all_methods = list(EVAL_METHODS.items()) + [("oracle_screen", ("Ceiling", method_oracle_screen))]

    out_rows = []
    draw_arrays = {}
    for mname, (fam, fn) in all_methods:
        is_ceil = (mname == "oracle_screen")
        recs = [
            evaluate_method_draw(
                fn,
                p.scores,
                p.y,
                budget,
                q,
                sd,
                p.primary_predictor,
                p.lcb_predictor,
                systems=p.systems,
                y_final=p.y_final,
                subsystem_closure=p.subsystem_closure,
                source_prior=src_prior,
                allow_oracle_ceiling=is_ceil,
                system_complete_cost=p.system_complete_cost,
                matched_lcb=matched_lcb,
            )
            for sd in range(seed0, seed0 + draws)
        ]
        s_dict = summarise_method_draws(recs)
        df_r = pd.DataFrame(recs)
        rec_vec = df_r["certified_recall"].to_numpy(float)
        tot_vec = df_r["total_recall"].to_numpy(float)
        fdp_vec = df_r["fdp"].to_numpy(float)
        draw_arrays[mname] = (rec_vec, tot_vec, fdp_vec)

        out_rows.append({
            "pool_id": p.pool_id,
            "domain": p.domain,
            "is_core_track": p.leakage.is_core_track,
            "is_canonical_core": _is_canonical_core_pool(p),
            "tier": p.tier,
            "shift_scope": p.leakage.shift_scope,
            "predictor_track": p.leakage.predictor_track,
            "model_exposure": p.leakage.model_exposure,
            "exposure": p.leakage.exposure,
            "is_hidden": p.leakage.is_hidden,
            "N": len(p.y),
            "n_pos": int(p.y.sum()),
            "has_lcb": p.lcb_predictor is not None,
            "budget_tier": budget_tier,
            "budget": budget,
            "q": float(q),
            "method": mname,
            "family": fam,
            "final_certified": float(df_r["final_certified"].mean()),
            "labels_spent": float(df_r["labels_spent"].mean()),
            "certified_se": float(s_dict["certified_sem"]),
            "fdr_se": float(s_dict["fdr_sem"]),
            **s_dict,
        })
    return p.pool_id, p.domain, p.tier, budget_tier, budget, q, out_rows, draw_arrays


def _eval_real_multifidelity_worker(args):
    pool_idx, B, draws, seed0 = args
    p = _POOLS[pool_idx]
    if p.cheap_f1 is None or p.initial_s0 is None or len(p.y) <= B:
        return []
    s0 = np.asarray(p.initial_s0, float)
    f1 = np.asarray(p.cheap_f1, float)
    sigma1 = float(p.cheap_sigma or 0.45)
    y2 = np.asarray(p.y, int)
    n_pos = max(int(y2.sum()), 1)

    if p.domain == "adsorption_search":
        ratios = (10, 25)
    elif p.domain == "mof_escalation":
        ratios = (10, 30)
    elif p.domain == "molecular_screening":
        ratios = (20, 50)
    else:
        ratios = (10, 20)
    r_hi = ratios[1]

    def _summarize(tag, recs_list, c_ratio=1, n1_default=0.0, n2_default=None):
        if n2_default is None:
            n2_default = float(B)
        certs = np.array([0.0 if r is None else float(r["certified"]) for r in recs_list], float)
        trues = np.array([0.0 if r is None else float(r["true_certified"]) for r in recs_list], float)
        n1_arr = np.array(
            [float(n1_default) if (r is None or "n1" not in r) else float(r["n1"]) for r in recs_list],
            float,
        )
        n2_arr = np.array(
            [
                (float(r["labels_spent"]) if (r is not None and "labels_spent" in r) else float(n2_default))
                if (r is None or "n2" not in r)
                else float(r["n2"])
                for r in recs_list
            ],
            float,
        )
        equiv_arr = n2_arr + (n1_arr / max(float(c_ratio), 1.0) if c_ratio > 1 else 0.0)
        fdps = np.where(certs > 0, 1.0 - trues / np.maximum(certs, 1.0), 0.0)
        nonempty = certs > 0
        cond_fdr = float(fdps[nonempty].mean()) if np.any(nonempty) else 0.0
        recs_v = trues / n_pos
        return {
            "pool_id": p.pool_id,
            "domain": p.domain,
            "is_core_track": p.leakage.is_core_track,
            "tier": p.tier,
            "shift_scope": p.leakage.shift_scope,
            "exposure": p.leakage.exposure,
            "N": len(y2),
            "n_pos": int(y2.sum()),
            "budget": B,
            "cost_ratio": c_ratio,
            "n1_cheap": float(n1_arr.mean()),
            "n2_expensive": float(n2_arr.mean()),
            "expensive_equiv_spent": float(equiv_arr.mean()),
            "method": tag,
            "certified": float(certs.mean()),
            "certified_se": float(certs.std(ddof=1) / np.sqrt(draws)) if draws > 1 else 0.0,
            "true_certified": float(trues.mean()),
            "true_q50": float(np.median(trues)),
            "certified_recall": float(recs_v.mean()),
            "median_recall": float(np.median(recs_v)),
            "fdr": float(fdps.mean()),
            "fdr_se": float(fdps.std(ddof=1) / np.sqrt(draws)) if draws > 1 else 0.0,
            "conditional_fdr_nonempty": cond_fdr,
            "empty": float((certs == 0).mean()),
        }

    rows = []
    # 1. Method-neutral single-fidelity reference on `s0` (`fixed_top_k_conformal`)
    ref_recs = [
        evaluate_method_draw(method_fixed_top_k_conformal, {"s0": s0}, y2, B, 0.10, seed0 + sd, "s0")
        for sd in range(draws)
    ]
    rows.append(_summarize("fixed_top_k_s0", ref_recs))

    # 2. Unscreened conformal on `s0`
    uns_recs = [
        evaluate_method_draw(BENCHMARK_METHODS["unscreened_conformal"][1], {"s0": s0}, y2, B, 0.10, seed0 + sd, "s0")
        for sd in range(draws)
    ]
    rows.append(_summarize("unscreened_s0", uns_recs))

    # 3. Single-fidelity expensive-only `AuditMatML` on `s0`
    exp_recs = [evaluate_method_draw(method_audit_dft, {"s0": s0}, y2, B, 0.10, seed0 + sd, "s0") for sd in range(draws)]
    rows.append(_summarize("expensive_only_s0", exp_recs))

    # 4. Naive uncalibrated cheap-surrogate cutoff (`f1 <= 0`, spending 0 expensive target labels)
    naive_sel = np.flatnonzero(f1 <= 0.0)
    naive_cert = float(len(naive_sel))
    naive_true = float(y2[naive_sel].sum()) if len(naive_sel) > 0 else 0.0
    rows.append(
        _summarize(
            "naive_cheap_threshold_no_f2",
            [{"certified": naive_cert, "true_certified": naive_true, "n1": len(y2), "n2": 0} for _ in range(draws)],
            c_ratio=r_hi,
            n1_default=len(y2),
            n2_default=0.0,
        )
    )

    # 5. Nested two-fidelity conformal escalation (Proposition 8)
    for r_cost in ratios:
        for sh in (0.50, 0.75):
            n2 = min(B - 1, max(5, int(round((1.0 - sh) * B))))
            n1 = max(1, int(np.floor((float(B) - float(n2)) * float(r_cost) + 1e-9)))
            nes_recs = [
                simulate_nested(s0, y2, f1, n1, n2, 0.10, seed0 + sd, sigma1, cost_ratio=r_cost, budget=float(B))
                for sd in range(draws)
            ]
            rows.append(_summarize(f"nested_c{r_cost}_s{int(sh * 100)}", nes_recs, c_ratio=r_cost, n1_default=n1, n2_default=n2))

    # 6. Adaptive two-zone multi-fidelity escalation (`AuditMatML`)
    adp_recs = [
        simulate_adaptive(s0, y2, f1, B, r_hi, 0.10, seed0 + sd, sigma1)
        for sd in range(draws)
    ]
    rows.append(_summarize(f"adaptive_c{r_hi}", adp_recs, c_ratio=r_hi))

    # 7. Full-pool cheap-surrogate reference (`AuditMatML` given pre-computed `-f1` + `s0` across all N candidates)
    s_f1_full = -f1
    full_f1_recs = [
        evaluate_method_draw(method_auditmatml, {"s_f1": s_f1_full, "s0": s0}, y2, B, 0.10, seed0 + sd, "s_f1", "s_f1")
        for sd in range(draws)
    ]
    rows.append(_summarize("full_pool_f1_ceiling", full_f1_recs, c_ratio=r_hi, n1_default=len(y2), n2_default=B))
    return rows


def _run_threshold_sensitivity(draws: int, workers: int) -> pd.DataFrame:
    """Continuous property threshold sweeps across OC20-Dense, QMOF, and QMugs."""
    tasks = []

    # 1. OC20-Dense: AdsorbML tolerance in {0.05, 0.10, 0.15, 0.20} eV & Chemisorption <= {-1.5, -1.8, -2.1} eV
    z_oc = np.load("data/oc20_dense/oc20_dense_auditbench_v3.npz", allow_pickle=True)
    tiers_oc = z_oc["tier"].astype(str)
    dft_min = z_oc["dft_min"].astype(float)
    e_gem = z_oc["gemnet_oc_2m"].astype(float)
    e_escn = z_oc["escn_2m"].astype(float)
    e_scn = z_oc["scn_2m"].astype(float)
    ens_err = np.std(np.vstack([e_gem, e_escn, e_scn]), axis=0)
    ens_mean = np.median(np.vstack([e_gem, e_escn, e_scn]), axis=0)
    for tr_nm in ("Test-ID", "Test-OOD"):
        mk = tiers_oc == tr_nm
        for tol in (0.05, 0.10, 0.15, 0.20):
            y_t = (np.abs(ens_mean[mk] - dft_min[mk]) <= tol).astype(int)
            if int(y_t.sum()) >= 10:
                tasks.append(("adsorption_search", f"oc20_adsorbml_{tr_nm.lower().replace('-', '_')}", tr_nm, "adsorbml_tol_eV", tol, -ens_err[mk], y_t, 25))
        for cut in (-1.5, -1.8, -2.1):
            y_c = (dft_min[mk] <= cut).astype(int)
            if int(y_c.sum()) >= 10:
                tasks.append(("adsorption_search", f"oc20_chemisorb_{tr_nm.lower().replace('-', '_')}", tr_nm, "chemisorb_max_eV", cut, cut - ens_mean[mk], y_c, 25))

    # 2. QMOF: HSE06 low-gap <= {2.0, 2.5, 3.0} eV & wide-gap >= {3.5, 4.0, 4.5} eV
    z_qm = np.load("data/qmof/qmof_auditbench_v3.npz", allow_pickle=True)
    tiers_qm = z_qm["tier"].astype(str)
    hse_gap = z_qm["hse06_gap"].astype(float)
    m_names_qm = [str(x) for x in z_qm["ml_model_names"]]
    pm_pred = z_qm["ml_preds"][:, m_names_qm.index("pmtransformer")].astype(float)
    delta_pred = z_qm["ml_preds"][:, m_names_qm.index("pbe_pm_delta")].astype(float)
    for tr_nm in ("Test-ID", "Test-OOD"):
        mk = tiers_qm == tr_nm
        for cut in (2.0, 2.5, 3.0):
            y_lo = (hse_gap[mk] <= cut).astype(int)
            if int(y_lo.sum()) >= 25:
                tasks.append(("mof_escalation", f"qmof_lowgap_pm_{tr_nm.lower().replace('-', '_')}", tr_nm, "hse06_lowgap_eV", cut, cut - pm_pred[mk], y_lo, 100))
                tasks.append(("mof_escalation", f"qmof_lowgap_pbe_delta_{tr_nm.lower().replace('-', '_')}", tr_nm, "hse06_lowgap_eV", cut, cut - delta_pred[mk], y_lo, 100))
        for cut in (3.5, 4.0, 4.5):
            y_hi = (hse_gap[mk] >= cut).astype(int)
            if int(y_hi.sum()) >= 25:
                tasks.append(("mof_escalation", f"qmof_widegap_pm_{tr_nm.lower().replace('-', '_')}", tr_nm, "hse06_widegap_eV", cut, pm_pred[mk] - cut, y_hi, 100))
                tasks.append(("mof_escalation", f"qmof_widegap_pbe_delta_{tr_nm.lower().replace('-', '_')}", tr_nm, "hse06_widegap_eV", cut, delta_pred[mk] - cut, y_hi, 100))

    # 3. QMugs: DFT gap <= {6.6, 6.8, 7.0, 7.2, 7.5} eV & dipole >= {7.0, 8.0, 9.0} D
    z_qg = np.load("data/qmugs/qmugs_auditbench_v3.npz", allow_pickle=True)
    tiers_qg = z_qg["tier"].astype(str)
    dft_gap = z_qg["dft_gap_ev"].astype(float)
    dft_dip = z_qg["dft_dipole"].astype(float)
    m_names_qg = [str(x) for x in z_qg["model_names"]]
    idx_2d = m_names_qg.index("morgan_hgbdt")
    idx_xtb = m_names_qg.index("xtb_delta_hgbdt")
    gap_2d = z_qg["gap_preds"][:, idx_2d].astype(float)
    gap_xtb = z_qg["gap_preds"][:, idx_xtb].astype(float)
    dip_2d = z_qg["dipole_preds"][:, idx_2d].astype(float)
    dip_xtb = z_qg["dipole_preds"][:, idx_xtb].astype(float)
    for tr_nm in ("Test-ID", "Test-OOD"):
        mk = tiers_qg == tr_nm
        for cut in (6.6, 6.8, 7.0, 7.2, 7.5):
            y_g = (dft_gap[mk] <= cut).astype(int)
            if int(y_g.sum()) >= 30:
                tasks.append(("molecular_screening", f"qmugs_gap_2d_{tr_nm.lower().replace('-', '_')}", tr_nm, "dft_gap_max_eV", cut, cut - gap_2d[mk], y_g, 100))
                tasks.append(("molecular_screening", f"qmugs_gap_xtb_{tr_nm.lower().replace('-', '_')}", tr_nm, "dft_gap_max_eV", cut, cut - gap_xtb[mk], y_g, 100))
        for cut in (7.0, 8.0, 9.0):
            y_d = (dft_dip[mk] >= cut).astype(int)
            if int(y_d.sum()) >= 30:
                tasks.append(("molecular_screening", f"qmugs_dipole_2d_{tr_nm.lower().replace('-', '_')}", tr_nm, "dft_dipole_min_D", cut, dip_2d[mk] - cut, y_d, 100))
                tasks.append(("molecular_screening", f"qmugs_dipole_xtb_{tr_nm.lower().replace('-', '_')}", tr_nm, "dft_dipole_min_D", cut, dip_xtb[mk] - cut, y_d, 100))

    rows = []
    n_d = min(draws, 100)
    for dom, tag, tr_nm, th_name, th_val, s_vec, y_vec, B in tasks:
        for m_nm, m_fn in (("fixed_top_k_conformal", method_fixed_top_k_conformal), ("audit_dft", method_audit_dft)):
            recs = [
                evaluate_method_draw(m_fn, {"s": s_vec}, y_vec, B, 0.10, 70_000 + sd, "s")
                for sd in range(n_d)
            ]
            sm = summarise_method_draws(recs)
            rows.append({
                "domain": dom,
                "series": tag,
                "tier": tr_nm,
                "threshold_name": th_name,
                "threshold_value": float(th_val),
                "N": len(y_vec),
                "n_pos": int(y_vec.sum()),
                "pos_rate": float(y_vec.mean()),
                "budget": B,
                "method": m_nm,
                "audited_hits": sm["audited_hits"],
                "true_certified": sm["true_certified"],
                "certified_recall": sm["certified_recall"],
                "fdr": sm["fdr"],
                "conditional_fdr_nonempty": sm["conditional_fdr_nonempty"],
                "empty": sm["empty"],
            })
    return pd.DataFrame(rows)


def _build_compute_cost_table(df_pool_sum: pd.DataFrame, df_mf: pd.DataFrame) -> pd.DataFrame:
    """Concrete first-principles compute accounting across all 4 core tracks."""
    rows = []

    # 1. Adsorption Search (`OC20-Dense`): measured VASP SCF steps from `oc20_dense_auditbench_v3.npz`
    z_oc = np.load("data/oc20_dense/oc20_dense_auditbench_v3.npz", allow_pickle=True)
    tiers_oc = z_oc["tier"].astype(str)
    dense_scf = z_oc["dense_scf"].astype(float)
    sp5_scf = z_oc["sp_top5_scf"].astype(float)
    for pid, tr_nm in (
        ("oc20_adsorbml_test_id", "Test-ID"),
        ("oc20_adsorbml_test_ood", "Test-OOD"),
        ("oc20_chemisorb_test_id", "Test-ID"),
        ("oc20_chemisorb_test_ood", "Test-OOD"),
    ):
        mk = tiers_oc == tr_nm
        mean_dense_scf = float(dense_scf[mk].mean())
        mean_sp5_scf = float(sp5_scf[mk].mean())
        for m_nm in ("fixed_top_k_conformal", "audit_dft_lcb", "auditmatml"):
            sub = df_pool_sum[(df_pool_sum["pool_id"] == pid) & (df_pool_sum["budget"] == 25) & (df_pool_sum["method"] == m_nm)]
            if sub.empty:
                continue
            r = sub.iloc[0]
            spent_scf = float(r["labels_spent"]) * mean_dense_scf
            rows.append({
                "domain": "adsorption_search",
                "pool_id": pid,
                "tier": tr_nm,
                "method": m_nm,
                "cost_unit": "VASP_SCF_steps",
                "unit_expensive_cost": round(mean_dense_scf, 1),
                "unit_cheap_cost": round(mean_sp5_scf, 1),
                "budget_expensive_equiv": 25,
                "total_cost_spent": round(spent_scf, 1),
                "verified_plus_certified_hits": round(float(r["audited_hits"]) + float(r["true_certified"]), 2),
                "avoided_shortlist_verification_cost": round(float(r["certified"]) * mean_dense_scf, 1),
                "net_verified_true_cost_saved": round(max(0.0, float(r["true_certified"]) * mean_dense_scf - spent_scf), 1),
                "net_cost_saved_for_certified_list": round(max(0.0, float(r["certified"]) * mean_dense_scf - spent_scf), 1),
                "true_discoveries_per_expensive_equiv": round(float(r["true_certified"]) / max(float(r["labels_spent"]), 1.0), 3),
                "effective_speedup_ratio": round((float(r["audited_hits"]) + float(r["true_certified"])) / max(float(r["labels_spent"]), 1.0), 2),
            })

    # 2. MOF Escalation (`QMOF`): PBE (~12 CPU-h) vs HSE06 (~360 CPU-h, 30x)
    for pid, tr_nm in (("qmof_hse06_widegap_test_id", "Test-ID"), ("qmof_hse06_widegap_test_ood", "Test-OOD")):
        for m_nm in ("fixed_top_k_s0", "expensive_only_s0", "nested_c30_s75", "adaptive_c30"):
            sub = df_mf[(df_mf["pool_id"] == pid) & (df_mf["budget"] == 100) & (df_mf["method"] == m_nm)]
            if sub.empty:
                continue
            r = sub.iloc[0]
            eq_spent = float(r.get("expensive_equiv_spent", 100.0))
            spent_cpuh = eq_spent * 360.0
            saved_cpuh = max(0.0, float(r["certified"]) * 360.0 - spent_cpuh)
            true_saved_cpuh = max(0.0, float(r["true_certified"]) * 360.0 - spent_cpuh)
            rows.append({
                "domain": "mof_escalation",
                "pool_id": pid,
                "tier": tr_nm,
                "method": m_nm,
                "cost_unit": "CPU_hours_HSE06_equiv",
                "unit_expensive_cost": 360.0,
                "unit_cheap_cost": 12.0,
                "budget_expensive_equiv": 100,
                "total_cost_spent": round(spent_cpuh, 1),
                "verified_plus_certified_hits": round(float(r["true_certified"]), 2),
                "avoided_shortlist_verification_cost": round(float(r["certified"]) * 360.0, 1),
                "net_verified_true_cost_saved": round(true_saved_cpuh, 1),
                "net_cost_saved_for_certified_list": round(saved_cpuh, 1),
                "true_discoveries_per_expensive_equiv": round(float(r["true_certified"]) / max(eq_spent, 1.0), 3),
                "effective_speedup_ratio": round(float(r["true_certified"]) / max(eq_spent, 1.0), 2),
            })

    # 3. Molecular Screening (`QMugs`): GFN2-xTB (~0.008 CPU-h) vs omegaB97X-D/def2-SVP DFT (~0.40 CPU-h, 50x)
    for pid, tr_nm in (("qmugs_highdipole_test_id", "Test-ID"), ("qmugs_highdipole_test_ood", "Test-OOD")):
        for m_nm in ("fixed_top_k_s0", "expensive_only_s0", "nested_c50_s75", "adaptive_c50"):
            sub = df_mf[(df_mf["pool_id"] == pid) & (df_mf["budget"] == 100) & (df_mf["method"] == m_nm)]
            if sub.empty:
                continue
            r = sub.iloc[0]
            eq_spent = float(r.get("expensive_equiv_spent", 100.0))
            spent_cpuh = eq_spent * 0.40
            saved_cpuh = max(0.0, float(r["certified"]) * 0.40 - spent_cpuh)
            true_saved_cpuh = max(0.0, float(r["true_certified"]) * 0.40 - spent_cpuh)
            rows.append({
                "domain": "molecular_screening",
                "pool_id": pid,
                "tier": tr_nm,
                "method": m_nm,
                "cost_unit": "CPU_hours_DFT_equiv",
                "unit_expensive_cost": 0.40,
                "unit_cheap_cost": 0.008,
                "budget_expensive_equiv": 100,
                "total_cost_spent": round(spent_cpuh, 1),
                "verified_plus_certified_hits": round(float(r["true_certified"]), 2),
                "avoided_shortlist_verification_cost": round(float(r["certified"]) * 0.40, 1),
                "net_verified_true_cost_saved": round(true_saved_cpuh, 1),
                "net_cost_saved_for_certified_list": round(saved_cpuh, 1),
                "true_discoveries_per_expensive_equiv": round(float(r["true_certified"]) / max(eq_spent, 1.0), 3),
                "effective_speedup_ratio": round(float(r["true_certified"]) / max(eq_spent, 1.0), 2),
            })

    # 4. Crystal Stability (`WBM` & `OQMD`): VASP relaxations (~24 CPU-h per structure, accounting for subsystem mates)
    for pid, tr_nm in (("wbm_test_id_mptrj", "Test-ID"), ("wbm_test_ood_5f6p_mptrj", "Test-OOD"), ("oqmd_test_ood", "Test-OOD")):
        for m_nm in ("fixed_top_k_conformal", "audit_dft_lcb", "auditmatml"):
            sub = df_pool_sum[(df_pool_sum["pool_id"] == pid) & (df_pool_sum["budget"] == 100) & (df_pool_sum["method"] == m_nm)]
            if sub.empty:
                continue
            r = sub.iloc[0]
            spent_cpuh = float(r["relaxed"]) * 24.0
            saved_cpuh = max(0.0, float(r["certified"]) * 24.0 - spent_cpuh)
            true_saved_cpuh = max(0.0, float(r["final_certified"]) * 24.0 - spent_cpuh)
            rows.append({
                "domain": "crystal_stability",
                "pool_id": pid,
                "tier": tr_nm,
                "method": m_nm,
                "cost_unit": "CPU_hours_VASP_relax",
                "unit_expensive_cost": 24.0,
                "unit_cheap_cost": 0.0,
                "budget_expensive_equiv": 100,
                "total_cost_spent": round(spent_cpuh, 1),
                "verified_plus_certified_hits": round(float(r["audited_hits"]) + float(r["final_certified"]), 2),
                "avoided_shortlist_verification_cost": round(float(r["certified"]) * 24.0, 1),
                "net_verified_true_cost_saved": round(true_saved_cpuh, 1),
                "net_cost_saved_for_certified_list": round(saved_cpuh, 1),
                "true_discoveries_per_expensive_equiv": round(float(r["final_certified"]) / max(float(r["relaxed"]), 1.0), 3),
                "effective_speedup_ratio": round((float(r["audited_hits"]) + float(r["final_certified"])) / max(float(r["relaxed"]), 1.0), 2),
            })

    return pd.DataFrame(rows)


def _eval_escalation_pool_worker(args):
    from auditmatml.harness import (
        MeteredOracle,
        _paired_streams,
        choose_pilot_size_intbh,
        choose_screen_feasible_trimmed,
        conformal_bh,
        dual_cone_logit_fit,
        extract_screen_feature_matrix,
        make_screen_crn,
        mc_list_sizes,
        population_threshold,
        pu_logit_sym_optcs,
        stratified_pilot_protected,
        uniform_design,
    )

    pool_idx, B, draws, seed0 = args
    p = _POOLS[pool_idx]
    if len(p.y) <= B:
        return None
    N = len(p.y)
    y = np.asarray(p.y, int)
    n_pos = max(int(y.sum()), 1)
    s_sf = np.asarray(p.scores[p.lcb_predictor or p.primary_predictor], float)
    s0 = np.asarray(p.initial_s0 if p.initial_s0 is not None else s_sf, float)
    has_f1 = (p.cheap_f1 is not None) and (p.initial_s0 is not None)
    f1 = np.asarray(p.cheap_f1, float) if has_f1 else None
    sigma1 = float(p.cheap_sigma or 0.45)
    if p.domain == "adsorption_search":
        r_hi = 25
    elif p.domain == "mof_escalation":
        r_hi = 30
    elif p.domain == "molecular_screening":
        r_hi = 50
    else:
        r_hi = 1

    # Pure single-fidelity and pure multi-fidelity references on the same seeds
    sf_recs = [
        evaluate_method_draw(
            method_auditmatml,
            p.scores,
            y,
            B,
            0.10,
            seed0 + sd,
            p.primary_predictor,
            p.lcb_predictor,
            systems=p.systems,
            subsystem_closure=p.subsystem_closure,
            system_complete_cost=p.system_complete_cost,
        )
        for sd in range(draws)
    ]
    sf_sum = summarise_method_draws(sf_recs)

    if has_f1:
        mf_recs = [simulate_adaptive(s0, y, f1, B, r_hi, 0.10, seed0 + sd, sigma1) for sd in range(draws)]
        mf_certs = np.array([0.0 if r is None else float(r["certified"]) for r in mf_recs], float)
        mf_trues = np.array([0.0 if r is None else float(r["true_certified"]) for r in mf_recs], float)
        mf_fdps = np.where(mf_certs > 0, 1.0 - mf_trues / np.maximum(mf_certs, 1.0), 0.0)
        mf_true_mean = float(mf_trues.mean())
        mf_fdr_mean = float(mf_fdps.mean())
    else:
        mf_true_mean = np.nan
        mf_fdr_mean = np.nan

    # Budget-honest post-pilot diagnostic + auto-escalation policy on `rest = [N] \\ pilot`
    p_spent, top_pr, pred_s, pred_frac, pred_mult_list, pred_emp, esc_flags = [], [], [], [], [], [], []
    pol_true, pol_fdp, pol_eq_spent = [], [], []

    for sd in range(draws):
        seed = seed0 + sd
        s_j, rng_pilot, rng_mc, u_main, u_rand = _paired_streams(s_sf, B, seed, tie_jitter=1e-11)
        if (N <= 6.5 * B) and ((B + 1) * 0.10 >= 2.0):
            pilot = np.zeros(0, dtype=int)
            yp = np.zeros(0, dtype=int)
            top_pr.append(np.nan)
            rest = np.arange(N)
            B_rem = B
            order_rest = np.argsort(-s_j, kind="stable")
            K_star = N
            fit = dual_cone_logit_fit(s_j, s_j[pilot], yp, ridge_logit=0.06, ridge_lin=0.60, intercept_ridge=0.04)
            g_eval = fit.posterior_null_fn(s_j[order_rest], 150, rng_mc)
            crn = make_screen_crn(B_rem, N, 150, rng_mc)
            s_vec = mc_list_sizes(g_eval, K_star, B_rem, 0.10, 150, rng_mc, fixed_size=True, randomised=True, crn=crn)
            ps = float(s_vec.mean())
            pe = float((s_vec == 0).mean())
            pf = ps / float(N)
            pm = ps / float(B)
            rec_esc = False
        else:
            n_p = min(max(6, choose_pilot_size_intbh(N, B, 0.10, pilot_share=0.18, max_pilot=25)), B // 3)
            r_prot = min(int(0.20 * B), N // 10) if B >= 20 else 0
            order_all = np.argsort(-s_j, kind="stable")
            k_tail = min(4, max(1, n_p // 4))
            if N > 30 * B and n_p > k_tail + 2:
                K_hor = min(N, 25 * B)
                n_head_p = n_p - k_tail
                u0_h = min(0.03, max(2.0 * float(B) / float(K_hor), 1e-4))
                head_sub = stratified_pilot_protected(
                    s_j[order_all[:K_hor]],
                    n_head_p,
                    rng_pilot,
                    u0=u0_h,
                    r_protect=r_prot,
                    systems=(p.systems[order_all[:K_hor]] if p.systems is not None else None),
                    sys_power=0.5,
                )
                tail_sub = stratified_pilot_protected(
                    s_j[order_all[K_hor:]],
                    k_tail,
                    rng_pilot,
                    u0=0.10,
                    r_protect=0,
                    systems=(p.systems[order_all[K_hor:]] if p.systems is not None else None),
                    sys_power=0.5,
                )
                pilot = np.concatenate([order_all[:K_hor][head_sub], order_all[K_hor:][tail_sub]])
            else:
                u0_eff = min(0.03, max(2.0 * float(B) / float(N), 1e-4))
                pilot = stratified_pilot_protected(
                    s_j, n_p, rng_pilot, u0=u0_eff, r_protect=r_prot, systems=p.systems, sys_power=0.5
                )
            yp = y[pilot]
            ranks_all = np.empty(N, dtype=float)
            ranks_all[order_all] = (np.arange(N) + 0.5) / N
            pr = ranks_all[pilot]
            top_m = pr <= np.median(pr)
            top_pr.append(float(yp[top_m].mean()) if top_m.any() else float(yp.mean()))

            rest = np.setdiff1d(np.arange(N), pilot)
            B_rem = B - len(pilot)
            order_rest = np.argsort(-s_j[rest], kind="stable")
            clip_q = min(0.92, max(0.05, 30.0 * float(B) / float(N))) if (N > 30 * B) else 0.92
            fit = dual_cone_logit_fit(
                s_j,
                s_j[pilot],
                yp,
                ridge_logit=0.06,
                ridge_lin=0.60,
                intercept_ridge=0.04,
                clip_quantile=clip_q,
                s_sorted=s_j[order_all[::-1]],
            )
            m_hat = fit(s_j[rest])
            g_eval = fit.posterior_null_fn(s_j[rest][order_rest], 150, rng_mc)
            crn = make_screen_crn(B_rem, len(rest), 150, rng_mc)
            k_hat, _ = population_threshold(s_j[rest], m_hat, uniform_design(len(rest), B_rem), 0.10)
            K_star, _, _ = choose_screen_feasible_trimmed(
                g_eval, len(rest), k_hat, B_rem, 0.10, rng_mc, draws=150, min_nonempty=0.15, trim_hi=0.10, crn=crn
            )
            s_vec = mc_list_sizes(g_eval, K_star, B_rem, 0.10, 150, rng_mc, fixed_size=True, randomised=True, crn=crn)
            ps = float(s_vec.mean())
            pe = float((s_vec == 0).mean())
            pf = ps / float(N)
            pm = ps / float(B)

            # Frozen Val-calibrated scale-free criterion: escalate when predicted empty rate > 0.22 or yield < 1.5x B
            rec_esc = bool((pe > 0.22) or (pm < 1.5))
        p_spent.append(len(pilot))
        pred_s.append(ps)
        pred_frac.append(pf)
        pred_mult_list.append(pm)
        pred_emp.append(pe)
        esc_flags.append(rec_esc)

        if rec_esc and has_f1 and B_rem >= 10:
            pil_f2 = (s0[pilot], f1[pilot], yp) if len(pilot) >= 4 else None
            out_mf = simulate_adaptive(
                s0[rest], y[rest], f1[rest], B_rem, r_hi, 0.10, seed + 700_000, sigma1, pilot_f2=pil_f2
            )
            c_cnt = 0.0 if out_mf is None else float(out_mf["certified"])
            t_cnt = 0.0 if out_mf is None else float(out_mf["true_certified"])
            eq_sp = float(len(pilot)) + (
                0.0 if out_mf is None else float(out_mf["n2"]) + float(out_mf["n1"]) / float(r_hi)
            )
        else:
            pool_scr = rest[order_rest[:K_star]]
            d = np.zeros(K_star, dtype=bool)
            d[np.argsort(u_main[pool_scr])[: min(B_rem, K_star)]] = True
            cal, test = pool_scr[d], pool_scr[~d]
            if len(cal) == 0 or len(test) == 0:
                c_cnt, t_cnt = 0.0, 0.0
            else:
                y_cal = y[cal]
                if len(pilot) >= 4 and (0 < int(yp.sum()) < len(pilot)):
                    union_idx = np.concatenate([pool_scr, pilot])
                    X_union = extract_screen_feature_matrix(p.scores, union_idx, s_j[union_idx])
                    if X_union is not None:
                        X_scr = X_union[: len(pool_scr)]
                        X_pil = X_union[len(pool_scr) :]
                    else:
                        X_scr, X_pil = None, None
                    s_screen = pu_logit_sym_optcs(s_j[pool_scr], X_scr, d, y_cal, X_pilot=X_pil, y_pilot=yp)
                else:
                    X_scr = extract_screen_feature_matrix(p.scores, pool_scr, s_j[pool_scr])
                    s_screen = pu_logit_sym_optcs(s_j[pool_scr], X_scr, d, y_cal)
                idx, _ = conformal_bh(s_screen[d], y_cal, s_screen[~d], 0.10, u_rand[test])
                chosen = test[idx]
                c_cnt = float(len(chosen))
                t_cnt = float(y[chosen].sum()) if len(chosen) else 0.0
            eq_sp = float(len(pilot) + min(B_rem, K_star))

        pol_true.append(t_cnt)
        pol_fdp.append((1.0 - t_cnt / c_cnt) if c_cnt > 0 else 0.0)
        pol_eq_spent.append(eq_sp)

    return {
        "pool_id": p.pool_id,
        "domain": p.domain,
        "tier": p.tier,
        "N": N,
        "n_pos": int(y.sum()),
        "budget": B,
        "has_cheap_surrogate": has_f1,
        "cost_ratio": r_hi,
        "pilot_labels_spent": float(np.mean(p_spent)),
        "pilot_top_pos_rate": float(np.nanmean(top_pr)) if np.isfinite(top_pr).any() else np.nan,
        "pilot_pred_shortlist": float(np.mean(pred_s)),
        "pilot_pred_shortlist_frac": float(np.mean(pred_frac)),
        "pilot_pred_budget_mult": float(np.mean(pred_mult_list)),
        "pilot_pred_empty_prob": float(np.mean(pred_emp)),
        "recommend_escalation_rate": float(np.mean(esc_flags)),
        "single_fidelity_true_certified": float(sf_sum["true_certified"]),
        "single_fidelity_recall": float(sf_sum["certified_recall"]),
        "single_fidelity_fdr": float(sf_sum["fdr"]),
        "multifidelity_true_certified": mf_true_mean,
        "multifidelity_recall": (mf_true_mean / n_pos) if np.isfinite(mf_true_mean) else np.nan,
        "multifidelity_fdr": mf_fdr_mean,
        "policy_true_certified": float(np.mean(pol_true)),
        "policy_recall": float(np.mean(pol_true)) / n_pos,
        "policy_fdr": float(np.mean(pol_fdp)),
        "policy_expensive_equiv_spent": float(np.mean(pol_eq_spent)),
    }


def _eval_crystaljev_cell_worker(args):
    pool_idx, pred_key, B, draws, seed0 = args
    p = _POOLS[pool_idx]
    if pred_key not in p.scores or len(p.y) <= B:
        return []
    s_single = {pred_key: p.scores[pred_key]}
    methods_cmp = [
        ("crystaljev_conformal_slice", BENCHMARK_METHODS["unscreened_conformal"][1], s_single, pred_key, None),
        ("crystaljev_plugin_slice", BENCHMARK_METHODS["plug_in_slice"][1], s_single, pred_key, None),
        ("crystaljev_fixed_top5b", method_fixed_top_k_conformal, s_single, pred_key, None),
        ("auditmatml_single_model", method_audit_dft, s_single, pred_key, None),
    ]
    if pred_key == (p.lcb_predictor or p.primary_predictor):
        methods_cmp.append(("auditmatml_full", method_auditmatml, p.scores, p.primary_predictor, p.lcb_predictor))

    out = []
    for m_tag, fn, sc_in, prim_k, lcb_k in methods_cmp:
        recs = [
            evaluate_method_draw(
                fn,
                sc_in,
                p.y,
                B,
                0.10,
                seed0 + sd,
                prim_k,
                lcb_k,
                systems=p.systems,
                y_final=p.y_final,
                subsystem_closure=p.subsystem_closure,
                system_complete_cost=p.system_complete_cost,
            )
            for sd in range(draws)
        ]
        sm = summarise_method_draws(recs)
        df_r = pd.DataFrame(recs)
        out.append({
            "pool_id": p.pool_id,
            "tier": p.tier,
            "N": len(p.y),
            "n_pos": int(p.y.sum()),
            "predictor": pred_key,
            "budget": B,
            "method": m_tag,
            "certified": float(sm["certified"]),
            "true_certified": float(sm["true_certified"]),
            "final_certified": float(df_r["final_certified"].mean()),
            "certified_recall": float(sm["certified_recall"]),
            "fdr": float(sm["fdr"]),
            "fdr_se": float(sm["fdr_sem"]),
            "empty": float(sm["empty"]),
            "labels_spent": float(df_r["labels_spent"].mean()),
            "relaxed": float(sm["relaxed"]),
        })
    return out


def run_all(draws: int = 200, out_dir: str = "results/auditbench", workers: int = 16):
    global _POOLS, _PRIORS
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()

    print("1. Loading and verifying firewalled whole-cluster AuditBench v3 splits...", flush=True)
    _POOLS, _PRIORS = load_all_benchmark_splits()
    hold_sys = qe_holdout_systems()
    n_core = sum(p.leakage.is_core_track for p in _POOLS)
    n_ext = sum(not p.leakage.is_core_track for p in _POOLS)
    n_train_srcs = sum(not k.endswith("_lcb") for k in _PRIORS)
    print(
        f"   Loaded {n_core} Core pools + {n_ext} Extension pools + {n_train_srcs} Train source pools; "
        f"QE firewall={len(hold_sys)} chemical systems.",
        flush=True,
    )

    prior_domain_map = {
        "crystals_mptrj": "crystal_stability",
        "crystals_open": "crystal_stability",
        "oc20_adsorbml": "adsorption_search",
        "oc20_chemisorb": "adsorption_search",
        "qmof_hse06_lowgap": "mof_escalation",
        "qmof_hse06_widegap": "mof_escalation",
        "qmugs_lowgap": "molecular_screening",
        "qmugs_highdipole": "molecular_screening",
        "mf_pcba": "mf_pcba",
        "proteingym": "proteingym",
    }

    manifest_rows = []
    leakage_list = []
    for k_tr, (s_tr, y_tr) in sorted(_PRIORS.items()):
        if k_tr.endswith("_lcb"):
            continue
        dom_tr = prior_domain_map.get(k_tr, k_tr)
        manifest_rows.append({
            "pool_id": f"train_{k_tr}",
            "domain": dom_tr,
            "is_core_track": dom_tr in CORE_DOMAINS,
            "tier": "Train",
            "shift_scope": "in_domain",
            "N": len(y_tr),
            "n_positives": int(y_tr.sum()),
            "pos_rate": round(float(y_tr.mean()), 5),
            "n_clusters": -1,
            "n_predictors": 1,
            "split_unit": "train_source_clusters",
            "ood_shift_axis": "none (source training/calibration)",
            "predictor_track": "Source-Train",
            "model_training_provenance": "Held-out Train partition",
            "model_exposure": "train_fit",
            "pretraining_overlap": "source_only",
            "qe_holdout_firewalled": True,
            "exposure": "tuned_on",
            "is_hidden": False,
            "label_commitment_sha256": "",
        })
    for p in _POOLS:
        manifest_rows.append({
            "pool_id": p.pool_id,
            "domain": p.domain,
            "is_core_track": p.leakage.is_core_track,
            "tier": p.tier,
            "shift_scope": p.leakage.shift_scope,
            "N": len(p.y),
            "n_positives": int(p.y.sum()),
            "pos_rate": round(float(p.y.mean()), 5),
            "n_clusters": int(pd.Series(p.cluster_ids).nunique()),
            "n_predictors": len(p.scores),
            "split_unit": p.leakage.split_unit,
            "ood_shift_axis": p.leakage.ood_shift_axis,
            "predictor_track": p.leakage.predictor_track,
            "model_training_provenance": p.leakage.model_training_provenance,
            "model_exposure": p.leakage.model_exposure,
            "pretraining_overlap": p.leakage.pretraining_overlap,
            "qe_holdout_firewalled": p.leakage.qe_holdout_firewalled,
            "exposure": p.leakage.exposure,
            "is_hidden": p.leakage.is_hidden,
            "label_commitment_sha256": compute_label_commitment_sha256(p.y),
        })
        leakage_list.append(p.leakage.to_dict())

    blind_cards = build_blind_qe_manifest_entries()
    commit_path = Path(out_dir) / "blind_qe_commitment.json"
    if not commit_path.exists():
        commit_path = Path("results/auditbench/blind_qe_commitment.json")
    blind_meta = json.loads(commit_path.read_text())["splits"]
    chal_reg_path = Path("dft/challenge/registration.json")
    chal_census_path = Path("dft/challenge/census_counts.json")
    chal_reg = json.loads(chal_reg_path.read_text()) if chal_reg_path.exists() else {}
    chal_census = json.loads(chal_census_path.read_text()) if chal_census_path.exists() else {}

    for bc in blind_cards:
        if bc.pool_id == "blind_qe_prospective_challenge":
            n_cand_b = int(chal_reg.get("pool_size_N", 484))
            n_sys_b = int(chal_census.get("stratum_9_to_12_sites", {}).get("selected_unique_chemical_systems", 366))
            sha_b = str(chal_reg.get("file_sha256s", {}).get("selectable_targets_json", ""))
        else:
            part_key = "Blind-QE-Dev" if "dev" in bc.pool_id else "Blind-QE-Challenge"
            p_info = blind_meta[part_key]
            n_cand_b = int(p_info["n_candidates"])
            n_sys_b = int(p_info["n_systems"])
            sha_b = str(p_info["candidate_ids_sha256"])
        manifest_rows.append({
            "pool_id": bc.pool_id,
            "domain": bc.domain,
            "is_core_track": True,
            "tier": bc.tier,
            "shift_scope": bc.shift_scope,
            "N": n_cand_b,
            "n_positives": -1,
            "pos_rate": np.nan,
            "n_clusters": n_sys_b,
            "n_predictors": 2,
            "split_unit": bc.split_unit,
            "ood_shift_axis": bc.ood_shift_axis,
            "predictor_track": bc.predictor_track,
            "model_training_provenance": bc.model_training_provenance,
            "model_exposure": bc.model_exposure,
            "pretraining_overlap": bc.pretraining_overlap,
            "qe_holdout_firewalled": True,
            "exposure": bc.exposure,
            "is_hidden": bc.is_hidden,
            "label_commitment_sha256": sha_b,
        })
        leakage_list.append(bc.to_dict())

    pd.DataFrame(manifest_rows).to_csv(os.path.join(out_dir, "split_manifest.csv"), index=False)
    with open(os.path.join(out_dir, "leakage_cards.json"), "w") as f:
        json.dump(leakage_list, f, indent=2)
    export_croissant_metadata(_POOLS, blind_cards, os.path.join(out_dir, "croissant.json"))
    if os.environ.get("AUDITBENCH_MANIFESTS_ONLY") == "1":
        print("Benchmark manifests written.", flush=True)
        return


    # ------------------------------------------------------------------
    # 2. Comparison A: Models Under One Fixed Reference Procedure (`fixed_top_k_conformal`)
    # ------------------------------------------------------------------
    card_jobs = sorted(
        [
            (
                idx,
                b_tier,
                BUDGET_TIERS[p.domain][b_tier],
                0.10,
                draws,
                10_000 if p.tier.startswith("Test") else 0,
            )
            for idx, p in enumerate(_POOLS)
            if p.leakage.is_core_track
            for b_tier in ("low", "standard", "high")
        ],
        key=lambda x: -len(_POOLS[x[0]].y),
    )
    print(
        f"2. Comparison A — Evaluating Model Report Cards under fixed_top_k_conformal ({len(card_jobs)} cells)...",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=workers) as ex:
        card_parts = list(ex.map(_eval_model_report_card_worker, card_jobs))
    df_cards = pd.DataFrame([r for sub in card_parts for r in sub])
    df_cards.round(6).to_csv(os.path.join(out_dir, "model_report_cards.csv"), index=False)

    # Dedicated 26-model + 4-ensemble WBM evaluation across Val-ID, Val-OOD, Test-ID, Test-OOD
    wbm_open_indices = [idx for idx, p in enumerate(_POOLS) if p.pool_id.startswith("wbm_") and p.pool_id.endswith("_open")]
    wbm_models_all = list(_POOLS[wbm_open_indices[0]].scores.keys())
    wbm_jobs = [
        (idx, m, B, 0.10, draws, 30_000 if _POOLS[idx].tier.startswith("Test") else 25_000)
        for idx in wbm_open_indices
        for m in wbm_models_all
        for B in (50, 100, 250)
    ]
    print(
        f"   Benchmarking all {len(wbm_models_all)} WBM models/ensembles across Val-ID, Val-OOD, Test-ID & Test-OOD ({len(wbm_jobs)} cells)...",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=workers) as ex:
        wbm_rows = list(ex.map(_eval_wbm_model_worker, wbm_jobs))
    pd.DataFrame(wbm_rows).round(6).to_csv(os.path.join(out_dir, "wbm_26models_summary.csv"), index=False)

    def _aggregate_core_method_results(raw_res):
        p_sum_rows = []
        d_tier_draws = {}
        p_draws_id = {}
        for pid, dom, tier, b_tier, B, q, rows_p, d_arrs in raw_res:
            p_sum_rows.extend(rows_p)
            p_draws_id[(pid, b_tier, q)] = d_arrs
            if pid.endswith("_open"):
                continue
            for mname, (rec_v, tot_v, fdp_v) in d_arrs.items():
                d_tier_draws.setdefault((dom, tier, b_tier, mname), []).append((pid, rec_v, tot_v, fdp_v))

        df_ps = pd.DataFrame(p_sum_rows)
        df_cps = df_ps[df_ps["is_canonical_core"]].copy()

        d_tier_rows = []
        for (dom, tier, b_tier, mname), plist in sorted(d_tier_draws.items()):
            rec_mat = np.array([x[1] for x in plist])
            tot_mat = np.array([x[2] for x in plist])
            fdp_mat = np.array([x[3] for x in plist])
            rec_pt, rec_lo, rec_hi = hierarchical_bootstrap_ci(rec_mat, n_boot=2000, seed=11)
            tot_pt, tot_lo, tot_hi = hierarchical_bootstrap_ci(tot_mat, n_boot=2000, seed=12)
            fdr_pt, fdr_lo, fdr_hi = hierarchical_bootstrap_ci(fdp_mat, n_boot=2000, seed=13)
            med_rec = float(np.median(rec_mat, axis=1).mean())
            max_pool_fdr = float(fdp_mat.mean(axis=1).max())
            sub_ps = df_cps[
                (df_cps["domain"] == dom)
                & (df_cps["tier"] == tier)
                & (df_cps["budget_tier"] == b_tier)
                & (df_cps["method"] == mname)
            ]
            n_viol_dom = int(((sub_ps["fdr"] - 3.5 * sub_ps["fdr_se"]) > sub_ps["q"]).sum())
            fam = "Ceiling" if mname == "oracle_screen" else EVAL_METHODS[mname][0]
            d_tier_rows.append({
                "domain": dom,
                "tier": tier,
                "budget_tier": b_tier,
                "budget": int(BUDGET_TIERS[dom][b_tier]),
                "method": mname,
                "family": fam,
                "n_pools": len(plist),
                "empirically_fdr_valid": (n_viol_dom == 0),
                "n_pool_fdr_violations": n_viol_dom,
                "audited_hits": float(sub_ps["audited_hits"].mean()),
                "true_certified": float(sub_ps["true_certified"].mean()),
                "certified_recall": rec_pt,
                "certified_recall_ci_lo": rec_lo,
                "certified_recall_ci_hi": rec_hi,
                "median_draw_recall": med_rec,
                "total_recall": tot_pt,
                "total_recall_ci_lo": tot_lo,
                "total_recall_ci_hi": tot_hi,
                "fdr": fdr_pt,
                "fdr_ci_lo": fdr_lo,
                "fdr_ci_hi": fdr_hi,
                "conditional_fdr_nonempty": float(sub_ps["conditional_fdr_nonempty"].mean()),
                "empty": float(sub_ps["empty"].mean()),
                "max_pool_fdr": max_pool_fdr,
            })
        df_dt = pd.DataFrame(d_tier_rows)

        all_mnames = list(EVAL_METHODS.keys()) + ["oracle_screen"]
        d_sig_rows = []
        for b_tier in ("low", "standard", "high"):
            for dom in CORE_DOMAINS:
                for split_pair, id_tier, ood_tier in (("Val", "Val-ID", "Val-OOD"), ("Test", "Test-ID", "Test-OOD")):
                    for ref_m in ("fixed_top_k_conformal", "audit_dft_lcb", "auditmatml"):
                        ref_id = np.array([x[1] for x in d_tier_draws[(dom, id_tier, b_tier, ref_m)]])
                        ref_ood = np.array([x[1] for x in d_tier_draws[(dom, ood_tier, b_tier, ref_m)]])
                        for m in all_mnames:
                            if m in (ref_m, "oracle_screen"):
                                continue
                            cmp_id = paired_cluster_test(
                                ref_id,
                                np.array([x[1] for x in d_tier_draws[(dom, id_tier, b_tier, m)]]),
                                n_boot=2000,
                                seed=41,
                            )
                            cmp_ood = paired_cluster_test(
                                ref_ood,
                                np.array([x[1] for x in d_tier_draws[(dom, ood_tier, b_tier, m)]]),
                                n_boot=2000,
                                seed=42,
                            )
                            d_sig_rows.append({
                                "domain": dom,
                                "split_group": split_pair,
                                "budget_tier": b_tier,
                                "reference": ref_m,
                                "competitor": m,
                                "n_id_pools": len(ref_id),
                                "id_diff": cmp_id["mean_diff"],
                                "id_diff_ci_lo": cmp_id["ci_low"],
                                "id_diff_ci_hi": cmp_id["ci_high"],
                                "id_p_value": cmp_id["p_value"],
                                "id_p_value_pool": cmp_id["p_value_pool"],
                                "id_p_value_draw": cmp_id["p_value_draw"],
                                "id_win_rate": cmp_id["win_rate"],
                                "n_ood_pools": len(ref_ood),
                                "ood_diff": cmp_ood["mean_diff"],
                                "ood_diff_ci_lo": cmp_ood["ci_low"],
                                "ood_diff_ci_hi": cmp_ood["ci_high"],
                                "ood_p_value": cmp_ood["p_value"],
                                "ood_p_value_pool": cmp_ood["p_value_pool"],
                                "ood_p_value_draw": cmp_ood["p_value_draw"],
                                "ood_win_rate": cmp_ood["win_rate"],
                            })
        df_dsig = pd.DataFrame(d_sig_rows)

        t_lb_rows = []
        s_rows = []
        for b_tier in ("low", "standard", "high"):
            sub_b = df_dt[df_dt["budget_tier"] == b_tier]
            for split_pair, id_tier, ood_tier in (("Val", "Val-ID", "Val-OOD"), ("Test", "Test-ID", "Test-OOD")):
                ps_pair = df_cps[(df_cps["budget_tier"] == b_tier) & (df_cps["tier"].isin((id_tier, ood_tier)))]
                id_by_dom = {
                    m: {d: np.array([x[1] for x in d_tier_draws[(d, id_tier, b_tier, m)]]) for d in CORE_DOMAINS}
                    for m in all_mnames
                }
                ood_by_dom = {
                    m: {d: np.array([x[1] for x in d_tier_draws[(d, ood_tier, b_tier, m)]]) for d in CORE_DOMAINS}
                    for m in all_mnames
                }
                ood_fdp_by_dom = {
                    m: {d: np.array([x[3] for x in d_tier_draws[(d, ood_tier, b_tier, m)]]) for d in CORE_DOMAINS}
                    for m in all_mnames
                }

                for m in all_mnames:
                    fam = "Ceiling" if m == "oracle_screen" else EVAL_METHODS[m][0]
                    s_id = sub_b[(sub_b["tier"] == id_tier) & (sub_b["method"] == m)].set_index("domain")
                    s_ood = sub_b[(sub_b["tier"] == ood_tier) & (sub_b["method"] == m)].set_index("domain")

                    rec_id_macro, id_lo, id_hi = stratified_domain_bootstrap_ci(id_by_dom[m], n_boot=2000, seed=21)
                    rec_ood_macro, ood_lo, ood_hi = stratified_domain_bootstrap_ci(ood_by_dom[m], n_boot=2000, seed=22)
                    fdr_ood_macro, fdr_ood_lo, fdr_ood_hi = stratified_domain_bootstrap_ci(ood_fdp_by_dom[m], n_boot=2000, seed=23)

                    ps_m = ps_pair[ps_pair["method"] == m]
                    ps_m_ood_model = ps_m[(ps_m["tier"] == ood_tier) & (ps_m["shift_scope"] == "model_side")]
                    ps_m_ood_proc = ps_m[(ps_m["tier"] == ood_tier) & (ps_m["shift_scope"] == "procedure_side")]
                    n_viol = int(((ps_m["fdr"] - 3.5 * ps_m["fdr_se"]) > ps_m["q"]).sum())

                    row_lb = {
                        "split_group": split_pair,
                        "budget_tier": b_tier,
                        "method": m,
                        "family": fam,
                        "empirically_fdr_valid": (n_viol == 0),
                        "n_pool_fdr_violations": n_viol,
                        "id_certified_recall": rec_id_macro,
                        "id_pool_ci_lo": id_lo,
                        "id_pool_ci_hi": id_hi,
                        "ood_certified_recall": rec_ood_macro,
                        "ood_pool_ci_lo": ood_lo,
                        "ood_pool_ci_hi": ood_hi,
                        "model_side_ood_recall": float(ps_m_ood_model["certified_recall"].mean()) if not ps_m_ood_model.empty else np.nan,
                        "procedure_side_ood_recall": float(ps_m_ood_proc["certified_recall"].mean()) if not ps_m_ood_proc.empty else np.nan,
                        "id_median_recall": float(s_id["median_draw_recall"].mean()),
                        "ood_median_recall": float(s_ood["median_draw_recall"].mean()),
                        "id_total_recall": float(s_id["total_recall"].mean()),
                        "ood_total_recall": float(s_ood["total_recall"].mean()),
                        "overall_macro_recall": 0.5 * (rec_id_macro + rec_ood_macro),
                        "id_fdr": float(s_id["fdr"].mean()),
                        "ood_fdr": fdr_ood_macro,
                        "ood_fdr_pool_ci_lo": fdr_ood_lo,
                        "ood_fdr_pool_ci_hi": fdr_ood_hi,
                        "id_cond_fdr": float(s_id["conditional_fdr_nonempty"].mean()),
                        "ood_cond_fdr": float(s_ood["conditional_fdr_nonempty"].mean()),
                        "id_empty": float(s_id["empty"].mean()),
                        "ood_empty": float(s_ood["empty"].mean()),
                        "max_domain_fdr": float(max(s_id["fdr"].max(), s_ood["fdr"].max())),
                        "max_pool_fdr": float(max(s_id["max_pool_fdr"].max(), s_ood["max_pool_fdr"].max())),
                    }
                    for d in CORE_DOMAINS:
                        row_lb[f"id_{d}"] = float(s_id.loc[d, "certified_recall"])
                        row_lb[f"ood_{d}"] = float(s_ood.loc[d, "certified_recall"])
                    t_lb_rows.append(row_lb)

                    for ref_m in ("fixed_top_k_conformal", "audit_dft_lcb", "auditmatml"):
                        if m in (ref_m, "oracle_screen"):
                            continue
                        cmp_ood = paired_stratified_domain_test(ood_by_dom[ref_m], ood_by_dom[m], n_boot=2000, seed=31)
                        cmp_id = paired_stratified_domain_test(id_by_dom[ref_m], id_by_dom[m], n_boot=2000, seed=32)
                        s_rows.append({
                            "split_group": split_pair,
                            "budget_tier": b_tier,
                            "reference": ref_m,
                            "competitor": m,
                            "ood_macro_diff": cmp_ood["mean_diff"],
                            "ood_diff_ci_lo": cmp_ood["ci_low"],
                            "ood_diff_ci_hi": cmp_ood["ci_high"],
                            "ood_p_value": cmp_ood["p_value"],
                            "ood_p_value_draw": cmp_ood["p_value_draw"],
                            "ood_pool_win_rate": cmp_ood["pool_win_rate"],
                            "ood_domain_win_rate": cmp_ood["domain_win_rate"],
                            "id_macro_diff": cmp_id["mean_diff"],
                            "id_diff_ci_lo": cmp_id["ci_low"],
                            "id_diff_ci_hi": cmp_id["ci_high"],
                            "id_p_value": cmp_id["p_value"],
                            "id_p_value_draw": cmp_id["p_value_draw"],
                            "id_win_rate": cmp_id["pool_win_rate"],
                            "id_domain_win_rate": cmp_id["domain_win_rate"],
                        })
        return df_ps, df_cps, df_dt, df_dsig, pd.DataFrame(t_lb_rows), pd.DataFrame(s_rows), p_draws_id

    # ------------------------------------------------------------------
    # 3. Comparison B: Audit Procedures on Fixed Predictions (4 Core Tracks)
    # ------------------------------------------------------------------
    core_method_jobs = sorted(
        [
            (
                idx,
                b_tier,
                BUDGET_TIERS[p.domain][b_tier],
                0.10,
                draws,
                10_000 if p.tier.startswith("Test") else 0,
                False,
            )
            for idx, p in enumerate(_POOLS)
            if p.leakage.is_core_track
            for b_tier in ("low", "standard", "high")
        ],
        key=lambda x: -len(_POOLS[x[0]].y),
    )
    print(
        f"3. Comparison B — Evaluating 14 procedures across {len(core_method_jobs)} Core (pool, budget) cells ({draws} paired draws)...",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=workers) as ex:
        raw_core_res = [r for r in ex.map(_eval_pool_methods_worker, core_method_jobs) if r is not None]

    df_pool_sum, df_canon_ps, df_dom_tier, df_dom_sig, df_tier_lb, df_sig, pool_draws_by_id = (
        _aggregate_core_method_results(raw_core_res)
    )
    df_pool_sum.round(6).to_csv(os.path.join(out_dir, "method_pool_summary.csv"), index=False)
    df_dom_tier.round(6).to_csv(os.path.join(out_dir, "method_domain_tier.csv"), index=False)
    df_dom_sig.round(6).to_csv(os.path.join(out_dir, "method_domain_significance.csv"), index=False)
    df_tier_lb.round(6).to_csv(os.path.join(out_dir, "method_tier_leaderboard.csv"), index=False)
    df_sig.round(6).to_csv(os.path.join(out_dir, "method_significance.csv"), index=False)

    # Comparison B2: Matched-Score Evaluation (every baseline given the exact same `lcb_predictor` & Train LCB prior)
    matched_method_jobs = sorted(
        [
            (
                idx,
                b_tier,
                BUDGET_TIERS[p.domain][b_tier],
                0.10,
                draws,
                10_000 if p.tier.startswith("Test") else 0,
                True,
            )
            for idx, p in enumerate(_POOLS)
            if _is_canonical_core_pool(p)
            for b_tier in ("low", "standard", "high")
        ],
        key=lambda x: -len(_POOLS[x[0]].y),
    )
    print(
        f"   Comparison B2 (Matched LCB Score) — Evaluating all procedures on identical lcb_predictor across {len(matched_method_jobs)} canonical cells...",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=workers) as ex:
        raw_matched_res = [r for r in ex.map(_eval_pool_methods_worker, matched_method_jobs) if r is not None]
    (
        df_m_pool_sum,
        _,
        df_m_dom_tier,
        _,
        df_m_tier_lb,
        df_m_sig,
        _,
    ) = _aggregate_core_method_results(raw_matched_res)
    df_m_pool_sum.round(6).to_csv(os.path.join(out_dir, "method_matched_lcb_pool_summary.csv"), index=False)
    df_m_dom_tier.round(6).to_csv(os.path.join(out_dir, "method_matched_lcb_domain_tier.csv"), index=False)
    df_m_tier_lb.round(6).to_csv(os.path.join(out_dir, "method_matched_lcb_leaderboard.csv"), index=False)
    df_m_sig.round(6).to_csv(os.path.join(out_dir, "method_matched_lcb_significance.csv"), index=False)

    # Multi-q sensitivity (`q in {0.05, 0.10, 0.20}`) across representative Test-ID & Test-OOD Core pools
    q_pool_ids = {
        "wbm_test_id_mptrj",
        "wbm_test_ood_5f6p_mptrj",
        "oqmd_test_ood",
        "oc20_adsorbml_test_ood",
        "oc20_chemisorb_test_ood",
        "qmof_hse06_widegap_test_id",
        "qmof_hse06_widegap_test_ood",
        "qmugs_lowgap_test_ood",
        "qmugs_highdipole_test_ood",
    }
    q_jobs = [
        (idx, "standard", BUDGET_TIERS[p.domain]["standard"], q_val, draws, 20_000)
        for idx, p in enumerate(_POOLS)
        if p.pool_id in q_pool_ids
        for q_val in (0.05, 0.20)
    ]
    print(f"   Evaluating multi-FDR q in {{0.05, 0.20}} across {len(q_jobs)} Core Test cells...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        q_res = [r for r in ex.map(_eval_pool_methods_worker, q_jobs) if r is not None]
    q_rows = [row for _, _, _, _, _, _, rlist, _ in q_res for row in rlist]
    q_std_rows = df_canon_ps[
        (df_canon_ps["pool_id"].isin(q_pool_ids)) & (df_canon_ps["budget_tier"] == "standard")
    ].to_dict("records")
    pd.DataFrame(q_rows + q_std_rows).round(6).to_csv(os.path.join(out_dir, "method_q_sensitivity.csv"), index=False)

    # ------------------------------------------------------------------
    # 4. Comparison C: Multi-Fidelity Escalation, Compute Cost, Bridge & Thresholds
    # ------------------------------------------------------------------
    mf_jobs = sorted(
        [
            (idx, BUDGET_TIERS[p.domain][b_tier], draws, 50_000)
            for idx, p in enumerate(_POOLS)
            if p.cheap_f1 is not None and p.initial_s0 is not None
            for b_tier in (("low", "standard", "high") if p.leakage.is_core_track else ("standard",))
            if len(p.y) > BUDGET_TIERS[p.domain][b_tier]
        ],
        key=lambda x: -len(_POOLS[x[0]].y),
    )
    print(
        f"4. Comparison C — Evaluating real two-fidelity escalation across OC20-Dense, QMOF, QMugs & MF-PCBA ({len(mf_jobs)} cells)...",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=workers) as ex:
        mf_parts = list(ex.map(_eval_real_multifidelity_worker, mf_jobs))
    df_mf = pd.DataFrame([r for sub in mf_parts for r in sub])
    df_mf.round(6).to_csv(os.path.join(out_dir, "multifidelity_real_benchmarks.csv"), index=False)

    print("   Building concrete compute-cost accounting & OQMD zero-label footing bridge tables...", flush=True)
    df_cost = _build_compute_cost_table(df_pool_sum, df_mf)
    df_cost.to_csv(os.path.join(out_dir, "compute_cost_savings.csv"), index=False)

    esc_jobs = [
        (idx, BUDGET_TIERS[p.domain]["standard"], draws, 55_000)
        for idx, p in enumerate(_POOLS)
        if _is_canonical_core_pool(p) and len(p.y) > BUDGET_TIERS[p.domain]["standard"]
    ]
    print(f"   Evaluating post-pilot escalation diagnostic & auto-escalation policy ({len(esc_jobs)} canonical pools)...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        esc_rows = [r for r in ex.map(_eval_escalation_pool_worker, esc_jobs) if r is not None]
    pd.DataFrame(esc_rows).round(6).to_csv(os.path.join(out_dir, "escalation_diagnostic.csv"), index=False)

    cje_models = (
        "orb_v3", "esen_30m_oam", "mattersim_v1_5m", "grace_2l_oam",
        "mace_mp_0", "sevennet_0", "chgnet", "m3gnet",
        "ensemble_mptrj_lcb", "ensemble_open_lcb",
    )
    cje_jobs = [
        (idx, m_key, b_val, draws, 65_000)
        for idx, p in enumerate(_POOLS)
        if p.pool_id in ("wbm_test_id_open", "wbm_test_ood_5f6p_open")
        for m_key in cje_models
        if m_key in p.scores
        for b_val in (50, 100, 250, 595)
    ]
    print(f"   Evaluating matched-budget CrystalJev comparison on WBM Test-ID & Test-OOD ({len(cje_jobs)} cells)...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        cje_parts = list(ex.map(_eval_crystaljev_cell_worker, cje_jobs))
    pd.DataFrame([r for sub in cje_parts for r in sub]).round(6).to_csv(
        os.path.join(out_dir, "crystaljev_matched.csv"), index=False
    )

    # OQMD zero-label bridge under BOTH `fixed_top_k_conformal` and frozen `ADOPTED`
    d_oqmd = pd.read_csv("data/oqmd_frame.csv.gz")
    d_oqmd_fw = d_oqmd[~d_oqmd["chemsys"].isin(hold_sys)].reset_index(drop=True)
    y_oq = (d_oqmd_fw["e_hull"].to_numpy(float) <= 1e-6).astype(int)
    oq_models = ["mace_mp0", "chgnet", "sevennet0", "orb_mptrj", "mace_mp0b3"]
    unb_mat = -d_oqmd_fw[oq_models].to_numpy(float)
    bri_mat = -d_oqmd_fw[[f"{m}_bridged" for m in oq_models]].to_numpy(float)
    oq_scores = {
        "consensus_unbridged": -d_oqmd_fw["consensus"].to_numpy(float),
        "consensus_bridged": -d_oqmd_fw["consensus_bridged"].to_numpy(float),
        "lcb_unbridged": lcb_score(unb_mat, lam=1.0, winsor_min=True),
        "lcb_bridged": lcb_score(bri_mat, lam=1.0, winsor_min=True),
    }
    for m in oq_models:
        oq_scores[f"{m}_unbridged"] = -d_oqmd_fw[m].to_numpy(float)
        oq_scores[f"{m}_bridged"] = -d_oqmd_fw[f"{m}_bridged"].to_numpy(float)
    oq_sys = d_oqmd_fw["chemsys"].to_numpy()
    oq_rows = []
    for B in (50, 100, 300):
        for m_full in sorted(oq_scores.keys()):
            base_m, scale_tag = m_full.rsplit("_", 1)
            ref_d = [
                evaluate_method_draw(
                    method_fixed_top_k_conformal,
                    {m_full: oq_scores[m_full]},
                    y_oq,
                    B,
                    0.10,
                    60_000 + sd,
                    m_full,
                    systems=oq_sys,
                )
                for sd in range(draws)
            ]
            ad_d = [
                evaluate_method_draw(
                    method_audit_dft,
                    {m_full: oq_scores[m_full]},
                    y_oq,
                    B,
                    0.10,
                    60_000 + sd,
                    m_full,
                    systems=oq_sys,
                )
                for sd in range(draws)
            ]
            ref_s = summarise_method_draws(ref_d)
            r = summarise_method_draws(ad_d)
            oq_rows.append({
                "N": len(y_oq),
                "n_pos": int(y_oq.sum()),
                "budget": B,
                "predictor": base_m,
                "footing": scale_tag,
                "ref_certified": float(ref_s["certified"]),
                "ref_certified_se": float(ref_s["certified_sem"]),
                "ref_true_certified": float(ref_s["true_certified"]),
                "ref_fdr": float(ref_s["fdr"]),
                "certified": float(r["certified"]),
                "certified_sem": float(r["certified_sem"]),
                "true_certified": float(r["true_certified"]),
                "fdr": float(r["fdr"]),
                "fdr_sem": float(r["fdr_sem"]),
                "empty": float(r["empty"]),
            })
    pd.DataFrame(oq_rows).round(6).to_csv(os.path.join(out_dir, "oqmd_bridge_adopted.csv"), index=False)

    print("   Evaluating continuous property threshold sensitivity across OC20-Dense, QMOF & QMugs...", flush=True)
    df_thresh = _run_threshold_sensitivity(draws=draws, workers=workers)
    df_thresh.round(6).to_csv(os.path.join(out_dir, "threshold_sensitivity.csv"), index=False)

    # ------------------------------------------------------------------
    # 5. Extensions (`MF-PCBA` & Manual-Cutoff `ProteinGym`, Strictly Outside Headline Claims)
    # ------------------------------------------------------------------
    ext_jobs = sorted(
        [
            (idx, "standard", 100, 0.10, draws, 10_000 if p.tier.startswith("Test") else 0)
            for idx, p in enumerate(_POOLS)
            if not p.leakage.is_core_track and len(p.y) > 100
        ],
        key=lambda x: -len(_POOLS[x[0]].y),
    )
    print(
        f"5. Extensions — Evaluating 14 procedures across {len(ext_jobs)} MF-PCBA & ProteinGym pools (B=100, q=0.10)...",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=workers) as ex:
        raw_ext_res = [r for r in ex.map(_eval_pool_methods_worker, ext_jobs) if r is not None]

    ext_pool_rows = []
    ext_draws = {}
    for pid, dom, tier, b_tier, B, q, rows_p, d_arrs in raw_ext_res:
        ext_pool_rows.extend(rows_p)
        for mname, (rec_v, tot_v, fdp_v) in d_arrs.items():
            ext_draws.setdefault((dom, tier, mname), []).append((pid, rec_v, tot_v, fdp_v))

    df_ext_pool = pd.DataFrame(ext_pool_rows)
    df_ext_pool.round(6).to_csv(os.path.join(out_dir, "extensions_pool_summary.csv"), index=False)

    ext_lb_rows = []
    for (dom, tier, mname), plist in sorted(ext_draws.items()):
        rec_mat = np.array([x[1] for x in plist])
        fdp_mat = np.array([x[3] for x in plist])
        rec_pt, rec_lo, rec_hi = hierarchical_bootstrap_ci(rec_mat, n_boot=2000, seed=51)
        fdr_pt, fdr_lo, fdr_hi = hierarchical_bootstrap_ci(fdp_mat, n_boot=2000, seed=52)
        sub_e = df_ext_pool[(df_ext_pool["domain"] == dom) & (df_ext_pool["tier"] == tier) & (df_ext_pool["method"] == mname)]
        n_viol_e = int(((sub_e["fdr"] - 3.5 * sub_e["fdr_se"]) > sub_e["q"]).sum())
        fam = "Ceiling" if mname == "oracle_screen" else EVAL_METHODS[mname][0]
        ext_lb_rows.append({
            "domain": dom,
            "tier": tier,
            "budget": 100,
            "method": mname,
            "family": fam,
            "n_pools": len(plist),
            "empirically_fdr_valid": (n_viol_e == 0),
            "n_pool_fdr_violations": n_viol_e,
            "audited_hits": float(sub_e["audited_hits"].mean()),
            "true_certified": float(sub_e["true_certified"].mean()),
            "certified_recall": rec_pt,
            "certified_recall_ci_lo": rec_lo,
            "certified_recall_ci_hi": rec_hi,
            "fdr": fdr_pt,
            "conditional_fdr_nonempty": float(sub_e["conditional_fdr_nonempty"].mean()),
            "empty": float(sub_e["empty"].mean()),
        })
    pd.DataFrame(ext_lb_rows).round(6).to_csv(os.path.join(out_dir, "extensions_leaderboard.csv"), index=False)

    elapsed = time.time() - t_start
    print(f"\nCompleted full AuditBench v3 evaluation in {elapsed:.1f}s -> {out_dir}", flush=True)

    print("\n=== CORE UNTOUCHED TEST PER-TRACK LEADERBOARD (standard budget, q = 0.10) ===")
    for dom in CORE_DOMAINS:
        print(f"\n--- Core Track: {dom} (B={BUDGET_TIERS[dom]['standard']}) ---")
        sub_id = df_dom_tier[(df_dom_tier["domain"] == dom) & (df_dom_tier["tier"] == "Test-ID") & (df_dom_tier["budget_tier"] == "standard")].set_index("method")
        sub_ood = df_dom_tier[(df_dom_tier["domain"] == dom) & (df_dom_tier["tier"] == "Test-OOD") & (df_dom_tier["budget_tier"] == "standard")].set_index("method")
        comb = pd.DataFrame({
            "family": sub_ood["family"],
            "valid": sub_id["empirically_fdr_valid"] & sub_ood["empirically_fdr_valid"],
            "Test-ID": sub_id["certified_recall"],
            "Test-OOD": sub_ood["certified_recall"],
            "ID_FDR": sub_id["fdr"],
            "OOD_FDR": sub_ood["fdr"],
            "OOD_CondFDR": sub_ood["conditional_fdr_nonempty"],
            "OOD_Empty": sub_ood["empty"],
        }).sort_values(["valid", "Test-OOD"], ascending=[False, False])
        print(comb.round(4).to_string())

    print("\n=== CORE UNTOUCHED TEST 4-TRACK SUMMARY (standard budget, q = 0.10) ===")
    t_std = df_tier_lb[(df_tier_lb["split_group"] == "Test") & (df_tier_lb["budget_tier"] == "standard")].sort_values(
        ["empirically_fdr_valid", "overall_macro_recall"], ascending=[False, False]
    )
    cols_show = [
        "method", "family", "empirically_fdr_valid", "id_certified_recall",
        "ood_certified_recall", "model_side_ood_recall", "id_fdr", "ood_fdr", "ood_cond_fdr", "ood_empty"
    ]
    print(t_std[cols_show].round(4).to_string(index=False))

    print("\n=== CORE UNTOUCHED TEST 4-TRACK MATCHED-LCB SUMMARY (all baselines given identical lcb_predictor) ===")
    m_std = df_m_tier_lb[(df_m_tier_lb["split_group"] == "Test") & (df_m_tier_lb["budget_tier"] == "standard")].sort_values(
        ["empirically_fdr_valid", "overall_macro_recall"], ascending=[False, False]
    )
    print(m_std[cols_show].round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate AuditMatML-Bench on prepared splits.")
    parser.add_argument("draws", nargs="?", type=int, default=200)
    parser.add_argument("out_dir", nargs="?", default="results/auditbench")
    parser.add_argument("--workers", type=int, default=min(16, max(1, (os.cpu_count() or 8) - 4)))
    args = parser.parse_args()
    n_draws, out_d, n_workers = args.draws, args.out_dir, args.workers
    run_all(draws=n_draws, out_dir=out_d, workers=n_workers)
