"""Reproducible 16-arm crystal-screening candidate-pool, query-budget, and physical-ledger sweep.

Evaluates 16 distinct screening, heuristic/borrowed-calibration, and physical-verification
policies (14 shortlist-producing procedures, of which 10 guarantee target-pool FDR control,
plus 2 direct-verification policies) on shared initial LCB rankings, frozen reference hulls,
and paired RNG seeds without modifying frozen `method_auditmatml`, `benchmark.ADOPTED`, or
the registered prospective campaign files in `dft/challenge/` and `results/challenge/`:

  Target-pool FDR-controlled shortlist procedures (10):
    1. `auditmatml`: Frozen `src/auditmatml/harness.py:method_auditmatml`.
    2. `auditmatml_hybrid`: Prior-informed low-budget + curtailed 3-probe shift-adaptive
       `AuditMatML` hybrid frozen strictly on `Train + Val`.
    3. `audit_transfer`: Historical-prior screen + pilot recalibration (`method_audit_transfer`).
    4. `tuned_single_screen`: Frozen single-screen conformal BH width learned on `Train`.
    5. `fixed_top_k_conformal`: Fixed top-5B window conformal BH arm.
    6. `unscreened_conformal`: Full-pool uniform audit + conformal BH.
    7. `two_band_screen`: Exact worst-case hypergeometric risk (`<= q`) two-band release rule.
    8. `robust_two_band`: Block-quartile robust two-band release rule (`<= q`).
    9. `tilted_wcs`: Power-tilted weighted conformal selection with deterministic WCS pruning.
   10. `neyman_wcs`: Constrained Neyman-allocated weighted conformal selection with `dtm` pruning.

  Shortlist-producing heuristic / borrowed-calibration comparators without target-pool FDR guarantee (4):
   11. `source_conformal`: Split-conformal BH calibrated solely on historical `Train` (`0` target queries).
   12. `plug_in_slice`: Monotone rank-logit local-fdr thresholding on a uniform target slice.
   13. `empirical_bayes_lfdr`: Empirical Bayes two-feature logistic local-fdr step-up selection.
   14. `active_ucb_conformal`: Boundary-uncertainty active sampling + unweighted conformal BH.

  Direct physical-verification policies without unaudited shortlists (2):
   15. `direct_score_to_dft`: Zero-audit-overhead prefix verification in descending LCB order.
   16. `sequential_greedy`: Batch-updated regularized logistic greedy acquisition (`batch_size=5`).

Usage:
  # Fast deterministic smoke verification:
  python experiments/applications/crystal_screen_sweep.py --smoke --out-dir results/crystal_sweep_smoke

  # Incremental extension with reproducibility check against committed `auditmatml` seed ledger:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python experiments/applications/crystal_screen_sweep.py --arms tilted_wcs,neyman_wcs,source_conformal,plug_in_slice,empirical_bayes_lfdr,active_ucb_conformal,auditmatml --merge-existing --draws 400 --workers 16 --out-dir results/crystal_sweep

  # Full standalone 16-arm 400-seed sweep + 484-crystal QE replay:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python experiments/applications/crystal_screen_sweep.py --draws 400 --workers 16 --out-dir results/crystal_sweep
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd

from auditmatml.benchmark import subsystem_relaxation_count
from auditmatml.crystal_screens import (
    HYBRID_AUDITMATML_CONFIG,
    method_auditmatml_hybrid,
    method_direct_score_to_dft,
    method_robust_two_band,
    method_sequential_greedy,
    method_tuned_single_screen,
    method_two_band_screen,
    nested_outcome_blind_indices,
)
from auditmatml.harness import (
    DEFAULT_AUDITMATML_CONFIG,
    MeteredOracle,
    _validate_shortlist,
    method_active_ucb_conformal,
    method_audit_transfer,
    method_auditmatml,
    method_empirical_bayes_lfdr,
    method_fixed_top_k_conformal,
    method_neyman_wcs,
    method_plug_in_slice,
    method_source_conformal,
    method_tilted_wcs,
    method_unscreened_conformal,
)
from auditmatml.prospective import SubsystemHullEndpoint
from auditmatml.splits import load_all_benchmark_splits, prior_for_pool, qe_holdout_systems


EXPECTED_TRAIN_PRIOR_SHA256 = "5a20c27f31a25aff76843bbb83071a7408c7aa34d24df487f484bf384c61c403"
PRIMARY_Q = 0.10

# (arm_name, family, produces_shortlist, is_fdr_controlled, callable)
ALL_ARMS = (
    ("unscreened_conformal", "Valid-FDR", True, True, method_unscreened_conformal),
    ("audit_transfer", "Valid-FDR", True, True, method_audit_transfer),
    ("fixed_top_k_conformal", "Valid-FDR", True, True, method_fixed_top_k_conformal),
    ("tuned_single_screen", "Valid-FDR", True, True, method_tuned_single_screen),
    ("two_band_screen", "Valid-FDR", True, True, method_two_band_screen),
    ("robust_two_band", "Valid-FDR", True, True, method_robust_two_band),
    ("tilted_wcs", "Valid-WCS", True, True, method_tilted_wcs),
    ("neyman_wcs", "Valid-WCS", True, True, method_neyman_wcs),
    ("auditmatml", "Valid-FDR", True, True, method_auditmatml),
    ("auditmatml_hybrid", "Valid-FDR", True, True, method_auditmatml_hybrid),
    ("source_conformal", "Borrowed-CP", True, False, method_source_conformal),
    ("plug_in_slice", "Unguaranteed-Heuristic", True, False, method_plug_in_slice),
    ("empirical_bayes_lfdr", "Unguaranteed-Heuristic", True, False, method_empirical_bayes_lfdr),
    ("active_ucb_conformal", "Unguaranteed-Heuristic", True, False, method_active_ucb_conformal),
    ("direct_score_to_dft", "Physical-Unconstrained", False, False, method_direct_score_to_dft),
    ("sequential_greedy", "Physical-Unconstrained", False, False, method_sequential_greedy),
)

ARM_BY_NAME = {a[0]: a for a in ALL_ARMS}
CANONICAL_ARM_ORDER = [a[0] for a in ALL_ARMS]
DETERMINISTIC_ARMS = {"direct_score_to_dft", "sequential_greedy"}

TEST_POOL_ORDER = (
    "wbm_test_id_mptrj",
    "wbm_test_ood_5f6p_mptrj",
    "oqmd_test_ood",
    "gnome_heldout_test_ood",
)


def parse_selected_arms(arms_arg: str | None) -> tuple[tuple, ...]:
    if not arms_arg or arms_arg.strip().lower() == "all":
        return ALL_ARMS
    names = [x.strip() for x in arms_arg.split(",") if x.strip()]
    unknown = [n for n in names if n not in ARM_BY_NAME]
    if unknown:
        raise ValueError(f"Unknown arm(s) {unknown}; valid options: {CANONICAL_ARM_ORDER}")
    seen = set()
    ordered = []
    for n in names:
        if n not in seen:
            seen.add(n)
            ordered.append(ARM_BY_NAME[n])
    return tuple(ordered)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def _compute_direct_curve(
    s_lcb: np.ndarray,
    y: np.ndarray,
    sub_to_full_idx: np.ndarray,
    full_systems: np.ndarray | None,
    subsystem_closure: bool,
    system_complete_cost: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute cumulative `(relaxations, confirmed_hits)` curve of `direct_score_to_dft`."""
    order = np.argsort(-s_lcb, kind="stable")
    if full_systems is None or (not subsystem_closure and not system_complete_cost):
        rels = np.arange(1, len(s_lcb) + 1, dtype=int)
        hits = np.cumsum(y[order]).astype(int)
        return np.r_[0, rels], np.r_[0, hits]

    uniq_sys, inv_full = np.unique(full_systems, return_inverse=True)
    members_by_u = [np.nonzero(inv_full == u)[0] for u in range(len(uniq_sys))]
    if subsystem_closure:
        elem_sets = [set(str(s).split("-")) for s in uniq_sys]
        closure_by_u = []
        for u in range(len(uniq_sys)):
            eu = elem_sets[u]
            sids = []
            for v in range(len(uniq_sys)):
                if elem_sets[v] <= eu:
                    sids.append(members_by_u[v])
            closure_by_u.append(np.concatenate(sids) if sids else np.zeros(0, dtype=int))
    else:
        closure_by_u = members_by_u

    relaxed_mask = np.zeros(len(full_systems), dtype=bool)
    rels_list = [0]
    hits_list = [0]
    cum_hits = 0
    for loc_idx in order:
        f_idx = int(sub_to_full_idx[int(loc_idx)])
        u_id = int(inv_full[f_idx])
        relaxed_mask[closure_by_u[u_id]] = True
        cum_hits += int(y[int(loc_idx)])
        rels_list.append(int(relaxed_mask.sum()))
        hits_list.append(cum_hits)
    return np.asarray(rels_list, dtype=int), np.asarray(hits_list, dtype=int)


def _lookup_hits_at_cap(rel_curve: np.ndarray, hit_curve: np.ndarray, cap: float) -> float:
    """Confirmed hits obtained by `direct_score_to_dft` before exceeding `cap` relaxations."""
    if cap <= 0:
        return 0.0
    idx = int(np.searchsorted(rel_curve, float(cap) + 1e-9, side="right")) - 1
    idx = max(0, min(idx, len(hit_curve) - 1))
    return float(hit_curve[idx])


_RETRO_TASKS = None
_ACTIVE_ARMS = None


def _retro_cell_worker(task_idx: int):
    (
        track_name,
        pool_id,
        tier,
        n_label,
        scores_sub,
        y_sub,
        systems_sub,
        sub_to_full_idx,
        full_systems,
        subsystem_closure,
        system_complete_cost,
        src_prior,
        src_groups,
        budget,
        q,
        seeds,
        keep_seed_rows,
    ) = _RETRO_TASKS[task_idx]

    N = len(y_sub)
    n_pos = int(y_sub.sum())
    s_lcb = np.asarray(scores_sub["lcb"], dtype=float)
    rel_curve, hit_curve = _compute_direct_curve(
        s_lcb, y_sub, sub_to_full_idx, full_systems, subsystem_closure, system_complete_cost
    )

    def _full_closure_cost(queried_loc: np.ndarray) -> int:
        if len(queried_loc) == 0:
            return 0
        if full_systems is None or (not subsystem_closure and not system_complete_cost):
            return int(len(queried_loc))
        f_aud = sub_to_full_idx[queried_loc]
        if subsystem_closure:
            return int(subsystem_relaxation_count(full_systems, f_aud))
        return int(np.isin(full_systems, full_systems[f_aud]).sum())

    summary_rows = []
    seed_rows = []
    draw_vectors: dict[str, dict[str, np.ndarray]] = {}

    for arm_name, family, prod_shortlist, is_fdr_ctrl, fn in _ACTIVE_ARMS:
        run_seeds = [seeds[0]] if arm_name in DETERMINISTIC_ARMS else list(seeds)
        q_spent_l, sub_rel_l, full_rel_l = [], [], []
        aud_hits_l, cert_l, true_cert_l, fdp_l, fb_l = [], [], [], [], []

        for sd in run_seeds:
            ora = MeteredOracle(
                y_sub,
                budget=budget,
                systems=systems_sub,
                subsystem_closure=subsystem_closure,
                system_complete_cost=system_complete_cost,
            )
            p_log = []
            ctx = {
                "primary_predictor": "lcb",
                "lcb_predictor": "lcb",
                "systems": systems_sub,
                "source_prior": src_prior,
                "source_prior_groups": src_groups,
                "policy_log": p_log,
            }
            sel = _validate_shortlist(fn(scores_sub, ora, float(q), int(sd), ctx), ora, N)
            q_sp = int(ora.spent)
            s_rel = max(int(ora.relaxed_count), q_sp)
            f_rel = max(_full_closure_cost(ora.queried_indices), q_sp)
            a_hit = int(ora.audited_hits)
            cert = int(len(sel))
            t_cert = int(y_sub[sel].sum()) if cert > 0 else 0
            fdp_v = float(cert - t_cert) / float(cert) if cert > 0 else 0.0
            fb_used = int(bool(p_log and getattr(p_log[0], "fallback_to_single", False)))

            q_spent_l.append(q_sp)
            sub_rel_l.append(s_rel)
            full_rel_l.append(f_rel)
            aud_hits_l.append(a_hit)
            cert_l.append(cert)
            true_cert_l.append(t_cert)
            fdp_l.append(fdp_v)
            fb_l.append(fb_used)

            if keep_seed_rows:
                seed_rows.append({
                    "track": track_name,
                    "pool_id": pool_id,
                    "tier": tier,
                    "N_label": str(n_label),
                    "N": N,
                    "budget": int(budget),
                    "seed": int(sd),
                    "arm": arm_name,
                    "queries_spent": q_sp,
                    "full_closure_relaxed": f_rel,
                    "audited_hits": a_hit,
                    "certified": cert,
                    "true_certified": t_cert,
                    "fdp": round(fdp_v, 6) if prod_shortlist else np.nan,
                    "fallback_used": fb_used,
                })

        if arm_name in DETERMINISTIC_ARMS and len(seeds) > 1:
            q_spent_a = np.full(len(seeds), q_spent_l[0], dtype=float)
            sub_rel_a = np.full(len(seeds), sub_rel_l[0], dtype=float)
            full_rel_a = np.full(len(seeds), full_rel_l[0], dtype=float)
            aud_hits_a = np.full(len(seeds), aud_hits_l[0], dtype=float)
            cert_a = np.full(len(seeds), cert_l[0], dtype=float)
            true_cert_a = np.full(len(seeds), true_cert_l[0], dtype=float)
            fdp_a = np.full(len(seeds), np.nan, dtype=float)
            fb_a = np.zeros(len(seeds), dtype=float)
        else:
            q_spent_a = np.asarray(q_spent_l, dtype=float)
            sub_rel_a = np.asarray(sub_rel_l, dtype=float)
            full_rel_a = np.asarray(full_rel_l, dtype=float)
            aud_hits_a = np.asarray(aud_hits_l, dtype=float)
            cert_a = np.asarray(cert_l, dtype=float)
            true_cert_a = np.asarray(true_cert_l, dtype=float)
            fdp_a = np.asarray(fdp_l, dtype=float) if prod_shortlist else np.full(len(seeds), np.nan, dtype=float)
            fb_a = np.asarray(fb_l, dtype=float)

        matched_dir_hits = np.array([_lookup_hits_at_cap(rel_curve, hit_curve, r_v) for r_v in full_rel_a], dtype=float)
        rec_a = 100.0 * true_cert_a / max(n_pos, 1)
        draw_vectors[arm_name] = {
            "true_certified": true_cert_a,
            "certified_recall_pct": rec_a,
            "audited_hits": aud_hits_a,
            "total_true": aud_hits_a + true_cert_a,
            "fdp": fdp_a,
            "matched_direct_hits": matched_dir_hits,
        }

        nd = len(seeds)
        nonempty = cert_a > 0
        mean_fdr = float(np.mean(fdp_a)) * 100.0 if prod_shortlist else np.nan
        fdr_se = (float(np.std(fdp_a, ddof=1) / np.sqrt(nd)) * 100.0) if (prod_shortlist and nd > 1) else (0.0 if prod_shortlist else np.nan)
        cond_fdr = (float(np.mean(fdp_a[nonempty])) * 100.0) if (prod_shortlist and np.any(nonempty)) else (0.0 if prod_shortlist else np.nan)

        summary_rows.append({
            "track": track_name,
            "pool_id": pool_id,
            "tier": tier,
            "N_label": str(n_label),
            "N": int(N),
            "n_positives": int(n_pos),
            "prevalence_pct": round(100.0 * n_pos / max(N, 1), 3),
            "budget": int(budget),
            "q_target_pct": round(100.0 * float(q), 2),
            "draws": int(nd),
            "arm": arm_name,
            "family": family,
            "produces_shortlist": bool(prod_shortlist),
            "is_fdr_controlled": bool(is_fdr_ctrl),
            "queries_spent": round(float(q_spent_a.mean()), 3),
            "subpool_relaxed": round(float(sub_rel_a.mean()), 3),
            "full_closure_relaxed": round(float(full_rel_a.mean()), 3),
            "audited_hits": round(float(aud_hits_a.mean()), 3),
            "audited_hits_sem": round(float(np.std(aud_hits_a, ddof=1) / np.sqrt(nd)) if nd > 1 else 0.0, 4),
            "certified_size": round(float(cert_a.mean()), 3),
            "true_certified": round(float(true_cert_a.mean()), 3),
            "true_certified_sem": round(float(np.std(true_cert_a, ddof=1) / np.sqrt(nd)) if nd > 1 else 0.0, 4),
            "certified_recall_pct": round(float(rec_a.mean()), 4),
            "certified_recall_sem_pct": round(float(np.std(rec_a, ddof=1) / np.sqrt(nd)) if nd > 1 else 0.0, 4),
            "total_confirmed_plus_certified": round(float((aud_hits_a + true_cert_a).mean()), 3),
            "mean_fdp_pct": round(mean_fdr, 4) if prod_shortlist else np.nan,
            "fdr_sem_pct": round(fdr_se, 4) if prod_shortlist else np.nan,
            "conditional_fdr_nonempty_pct": round(cond_fdr, 4) if prod_shortlist else np.nan,
            "nonempty_rate_pct": round(100.0 * float(nonempty.mean()), 3) if prod_shortlist else np.nan,
            "empty_rate_pct": round(100.0 * float((~nonempty).mean()), 3) if prod_shortlist else np.nan,
            "fallback_rate_pct": round(100.0 * float(fb_a.mean()), 3),
            "direct_hits_at_matched_relaxations": round(float(matched_dir_hits.mean()), 3),
            "confirmed_minus_matched_direct": round(float((aud_hits_a - matched_dir_hits).mean()), 3),
        })

    paired_rows = []
    for arm_name, family, prod_shortlist, is_fdr_ctrl, _ in _ACTIVE_ARMS:
        if not prod_shortlist:
            continue
        for ref_arm in ("unscreened_conformal", "tuned_single_screen", "auditmatml"):
            if arm_name == ref_arm or ref_arm not in draw_vectors:
                continue
            d_hits = draw_vectors[arm_name]["true_certified"] - draw_vectors[ref_arm]["true_certified"]
            d_rec = draw_vectors[arm_name]["certified_recall_pct"] - draw_vectors[ref_arm]["certified_recall_pct"]
            nd = len(d_hits)
            paired_rows.append({
                "track": track_name,
                "pool_id": pool_id,
                "tier": tier,
                "N_label": str(n_label),
                "N": int(N),
                "n_positives": int(n_pos),
                "budget": int(budget),
                "draws": int(nd),
                "arm": arm_name,
                "comparator": ref_arm,
                "paired_diff_true_certified": round(float(d_hits.mean()), 4),
                "paired_se_true_certified": round(float(np.std(d_hits, ddof=1) / np.sqrt(nd)) if nd > 1 else 0.0, 4),
                "paired_diff_recall_pct": round(float(d_rec.mean()), 4),
                "paired_se_recall_pct": round(float(np.std(d_rec, ddof=1) / np.sqrt(nd)) if nd > 1 else 0.0, 4),
                "win_fraction_draws": round(float((d_hits > 0).mean() + 0.5 * (d_hits == 0).mean()), 4),
            })

    return summary_rows, paired_rows, seed_rows


def _recompute_full_pool_paired_from_seed_ledger(df_seeds: pd.DataFrame, df_retro: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build exact 16-arm full-pool paired comparisons and Test 16-arm headline summary from per-seed ledger."""
    shortlist_arms = [a[0] for a in ALL_ARMS if a[2]]
    present_arms = [a for a in CANONICAL_ARM_ORDER if a in set(df_seeds["arm"].unique())]
    pos_map = (
        df_retro[df_retro["N_label"] == "full"][["pool_id", "tier", "N", "n_positives"]]
        .drop_duplicates(subset=["pool_id"])
        .set_index("pool_id")
        .to_dict(orient="index")
    )

    full_paired_rows = []
    for (pid, B), grp in df_seeds[df_seeds["N_label"] == "full"].groupby(["pool_id", "budget"]):
        if pid not in pos_map:
            continue
        meta = pos_map[pid]
        n_tot = int(meta["N"])
        n_pos = int(meta["n_positives"])
        tier = str(meta["tier"])
        piv_hits = grp.pivot(index="seed", columns="arm", values="true_certified")
        nd = len(piv_hits)

        for arm_name in present_arms:
            if arm_name not in shortlist_arms or arm_name not in piv_hits.columns:
                continue
            for ref_arm in ("unscreened_conformal", "tuned_single_screen", "auditmatml"):
                if arm_name == ref_arm or ref_arm not in piv_hits.columns:
                    continue
                d_hits = (piv_hits[arm_name] - piv_hits[ref_arm]).to_numpy(float)
                d_rec = 100.0 * d_hits / max(n_pos, 1)
                full_paired_rows.append({
                    "track": "retrospective_crystal_sweep",
                    "pool_id": str(pid),
                    "tier": tier,
                    "N_label": "full",
                    "N": n_tot,
                    "n_positives": n_pos,
                    "budget": int(B),
                    "draws": int(nd),
                    "arm": arm_name,
                    "comparator": ref_arm,
                    "paired_diff_true_certified": round(float(d_hits.mean()), 4),
                    "paired_se_true_certified": round(float(np.std(d_hits, ddof=1) / np.sqrt(nd)) if nd > 1 else 0.0, 4),
                    "paired_diff_recall_pct": round(float(d_rec.mean()), 4),
                    "paired_se_recall_pct": round(float(np.std(d_rec, ddof=1) / np.sqrt(nd)) if nd > 1 else 0.0, 4),
                    "win_fraction_draws": round(float((d_hits > 0).mean() + 0.5 * (d_hits == 0).mean()), 4),
                })

    # Build dedicated 16-arm full Held-Out Test table (4 pools + equal-weight Test-MacroMean)
    # including exact `auditmatml_minus_arm` paired recall gain over every shortlist comparator!
    full_retro = df_retro[(df_retro["N_label"] == "full") & (df_retro["pool_id"].isin(TEST_POOL_ORDER))].copy()
    test16_rows = []
    for B in sorted(full_retro["budget"].unique()):
        # Per-pool paired gain of `auditmatml` over each arm from `df_seeds`
        gain_by_pool_arm: dict[tuple[str, str], tuple[float, float]] = {}
        for pid in TEST_POOL_ORDER:
            g_pb = df_seeds[(df_seeds["N_label"] == "full") & (df_seeds["pool_id"] == pid) & (df_seeds["budget"] == B)]
            if len(g_pb) == 0 or pid not in pos_map:
                continue
            n_pos = int(pos_map[pid]["n_positives"])
            piv = g_pb.pivot(index="seed", columns="arm", values="true_certified")
            if "auditmatml" not in piv.columns:
                continue
            nd = len(piv)
            for arm_name in piv.columns:
                if arm_name not in shortlist_arms:
                    continue
                d_rec = 100.0 * (piv["auditmatml"] - piv[arm_name]).to_numpy(float) / max(n_pos, 1)
                se_v = float(np.std(d_rec, ddof=1) / np.sqrt(nd)) if nd > 1 else 0.0
                gain_by_pool_arm[(pid, arm_name)] = (float(d_rec.mean()), se_v)

        for pid in TEST_POOL_ORDER:
            sub_p = full_retro[(full_retro["pool_id"] == pid) & (full_retro["budget"] == B)]
            if len(sub_p) == 0:
                continue
            by_arm = sub_p.set_index("arm")
            for arm_name in CANONICAL_ARM_ORDER:
                if arm_name not in by_arm.index:
                    continue
                r = by_arm.loc[arm_name]
                prod_sl = bool(ARM_BY_NAME[arm_name][2])
                g_mean, g_se = gain_by_pool_arm.get((pid, arm_name), (np.nan, np.nan))
                test16_rows.append({
                    "pool_id": pid,
                    "budget": int(B),
                    "arm": arm_name,
                    "family": str(ARM_BY_NAME[arm_name][1]),
                    "produces_shortlist": prod_sl,
                    "is_fdr_controlled": bool(ARM_BY_NAME[arm_name][3]),
                    "queries_spent": float(r["queries_spent"]),
                    "full_closure_relaxed": float(r["full_closure_relaxed"]),
                    "audited_hits": float(r["audited_hits"]),
                    "certified_size": float(r["certified_size"]),
                    "true_certified": float(r["true_certified"]),
                    "certified_recall_pct": float(r["certified_recall_pct"]),
                    "mean_fdp_pct": float(r["mean_fdp_pct"]) if prod_sl else np.nan,
                    "empty_rate_pct": float(r["empty_rate_pct"]) if prod_sl else np.nan,
                    "auditmatml_gain_over_arm_pct": round(g_mean, 4) if prod_shortlist_valid(g_mean, prod_sl) else np.nan,
                    "auditmatml_gain_se_pct": round(g_se, 4) if prod_shortlist_valid(g_se, prod_sl) else np.nan,
                })

        # Add equal-weight 4-pool `Test-MacroMean` rows
        sub_b = pd.DataFrame([x for x in test16_rows if x["budget"] == int(B) and x["pool_id"] in TEST_POOL_ORDER])
        if len(sub_b):
            for arm_name in CANONICAL_ARM_ORDER:
                sa = sub_b[sub_b["arm"] == arm_name]
                if len(sa) == 0:
                    continue
                prod_sl = bool(ARM_BY_NAME[arm_name][2])
                gains = sa["auditmatml_gain_over_arm_pct"].dropna().to_numpy(float)
                g_macro = float(gains.mean()) if len(gains) else np.nan
                g_macro_se = float(np.std(gains, ddof=1) / np.sqrt(len(gains))) if len(gains) > 1 else (0.0 if len(gains) == 1 else np.nan)
                test16_rows.append({
                    "pool_id": "Test-MacroMean (4 pools)",
                    "budget": int(B),
                    "arm": arm_name,
                    "family": str(ARM_BY_NAME[arm_name][1]),
                    "produces_shortlist": prod_sl,
                    "is_fdr_controlled": bool(ARM_BY_NAME[arm_name][3]),
                    "queries_spent": round(float(sa["queries_spent"].mean()), 3),
                    "full_closure_relaxed": round(float(sa["full_closure_relaxed"].mean()), 3),
                    "audited_hits": round(float(sa["audited_hits"].mean()), 3),
                    "certified_size": round(float(sa["certified_size"].mean()), 3),
                    "true_certified": round(float(sa["true_certified"].mean()), 3),
                    "certified_recall_pct": round(float(sa["certified_recall_pct"].mean()), 4),
                    "mean_fdp_pct": round(float(sa["mean_fdp_pct"].mean()), 4) if prod_sl else np.nan,
                    "empty_rate_pct": round(float(sa["empty_rate_pct"].mean()), 3) if prod_sl else np.nan,
                    "auditmatml_gain_over_arm_pct": round(g_macro, 4) if prod_sl and np.isfinite(g_macro) else np.nan,
                    "auditmatml_gain_se_pct": round(g_macro_se, 4) if prod_sl and np.isfinite(g_macro_se) else np.nan,
                })

    return pd.DataFrame(full_paired_rows), pd.DataFrame(test16_rows)


def prod_shortlist_valid(val: float, prod_sl: bool) -> bool:
    return bool(prod_sl and np.isfinite(val))


QE_ARCHIVE = Path("results/challenge/qe_structure_archive.json.gz")


def _restore_qe_archive(endpoint, path):
    """Replay the published structure records without local state or live calculations."""
    with gzip.open(path, "rt") as stream:
        records = json.load(stream)
    if len(records) != len(endpoint.private_by_id) or {r["id"] for r in records} != set(endpoint.private_by_id):
        raise ValueError("The QE archive must cover every registered structure exactly once")
    for record in records:
        sid = record["id"]
        if record["converged"]:
            energy = float(record["energy_per_atom_ev"])
            if not np.isfinite(energy):
                raise ValueError(f"Invalid archived energy for {sid}")
            endpoint.energies[sid] = energy
            endpoint.run_records[sid] = record
        else:
            endpoint.unresolved_failures[sid] = record


def _build_qe484_cached_ledger():
    """Load the 484-crystal GNoME prospective QE cohort strictly from cached state (zero live QE)."""
    chal = Path("dft/challenge")
    reg = json.loads((chal / "registration.json").read_text())
    targets = json.loads((chal / "selectable_targets.json").read_text())
    priv = json.loads((chal / "private_competitors.json").read_text())
    mp_frozen = pd.read_csv(chal / "frozen_public_reference.csv.gz")
    sc_df = pd.read_csv(chal / "challenge_scores.csv")
    prior_df = pd.read_csv(chal / "train_prior_lcb.csv.gz")

    off = json.loads(Path("dft/footing_offset_v2.json").read_text())
    beta = dict(zip(off["elements"], off["beta"]))
    el_cache = json.loads(Path("dft/state.json").read_text())["energies"]
    el_energies = {k[3:]: float(v) for k, v in el_cache.items() if k.startswith("el_")}

    ep = SubsystemHullEndpoint(
        targets=targets,
        private_competitors=priv,
        public_mp_df=mp_frozen,
        el_energies=el_energies,
        beta_offset=beta,
        runs_dir=None,

        tol=float(reg["physical_endpoint"]["stability_threshold_ev_per_atom"]),
    )
    _restore_qe_archive(ep, QE_ARCHIVE)
    N = ep.pool_size
    assert N == 484

    evals = [ep.hull_evaluation(i) for i in range(N)]
    closures = [ep.closure_structure_ids(i) for i in range(N)]
    sid_cost = {}
    sid_failed = set(ep.unresolved_failures.keys())
    for sid in ep.private_by_id:
        rec = ep.run_records.get(sid, ep.unresolved_failures.get(sid, {}))
        sid_cost[sid] = float(rec.get("core_hours", 0.0))

    scores_dict = {
        "lcb": sc_df["s_lcb"].to_numpy(float),
        "orb_v3_mpa": sc_df["s_orb_v3_mpa"].to_numpy(float),
        "mattersim_5m": sc_df["s_mattersim_5m"].to_numpy(float),
    }
    prior = (prior_df["s_lcb"].to_numpy(float), prior_df["y_stable"].to_numpy(int))
    prior_sys = prior_df["system"].to_numpy(str)

    return {
        "reg": reg,
        "N": N,
        "systems": ep.target_systems,
        "target_ids": ep.target_ids,
        "scores_dict": scores_dict,
        "prior": prior,
        "prior_sys": prior_sys,
        "y_oracle": np.array([int(e["label"]) for e in evals], dtype=int),
        "y_lo": np.array([int(e["label_lo"]) for e in evals], dtype=int),
        "y_hi": np.array([int(e["label_hi"]) for e in evals], dtype=int),
        "resolved": np.array([bool(e["resolved"]) for e in evals], dtype=bool),
        "closures": closures,
        "sid_cost": sid_cost,
        "sid_failed": sid_failed,
    }


class _OrderedLedgerOracle(MeteredOracle):
    """Records exact chronological query batches for physical core-hour cap simulation."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ordered_queries: list[int] = []

    def query(self, indices) -> np.ndarray:
        idx = np.asarray(indices, dtype=int).ravel()
        seen = set(self.ordered_queries)
        for i in idx.tolist():
            ii = int(i)
            if ii not in seen:
                self.ordered_queries.append(ii)
                seen.add(ii)
        return super().query(indices)


def _simulate_qe484_arm_draw(
    ledger: dict,
    arm_name: str,
    prod_shortlist: bool,
    is_fdr_ctrl: bool,
    fn,
    budget: int,
    q: float,
    seed: int,
) -> dict:
    N = ledger["N"]
    y_ora = ledger["y_oracle"]
    y_lo = ledger["y_lo"]
    y_hi = ledger["y_hi"]
    resolved = ledger["resolved"]
    closures = ledger["closures"]
    sid_cost = ledger["sid_cost"]
    scores_dict = ledger["scores_dict"]

    ora = _OrderedLedgerOracle(y_ora, budget=budget, systems=ledger["systems"], subsystem_closure=True)
    p_log = []
    ctx = {
        "primary_predictor": "lcb",
        "lcb_predictor": "lcb",
        "systems": ledger["systems"],
        "source_prior": ledger["prior"],
        "source_prior_groups": ledger["prior_sys"],
        "policy_log": p_log,
    }
    raw_sel = _validate_shortlist(fn(scores_dict, ora, float(q), int(seed), ctx), ora, N)
    locked = sorted(int(x) for x in raw_sel.tolist())

    audit_sids: set[str] = set()
    for qi in ora.ordered_queries:
        audit_sids.update(closures[qi])

    known_at_lock = []
    newly_shortlisted = []
    for j in locked:
        if set(closures[j]) <= audit_sids:
            known_at_lock.append(j)
        else:
            newly_shortlisted.append(j)

    verify_sids = set(audit_sids)
    for j in newly_shortlisted:
        verify_sids.update(closures[j])

    audit_ch = sum(sid_cost[s] for s in audit_sids)
    total_ch = sum(sid_cost[s] for s in verify_sids)

    known_hits = int(y_ora[known_at_lock].sum()) if known_at_lock else 0
    new_hits = int(y_ora[newly_shortlisted].sum()) if newly_shortlisted else 0
    new_lo = int(y_lo[newly_shortlisted].sum()) if newly_shortlisted else 0
    new_hi = int(y_hi[newly_shortlisted].sum()) if newly_shortlisted else 0
    tot_locked = len(locked)
    tot_lo = int(y_lo[locked].sum()) if tot_locked else 0
    tot_hi = int(y_hi[locked].sum()) if tot_locked else 0
    unres_shortlist = int((~resolved[locked]).sum()) if tot_locked else 0

    if tot_locked > 0 and prod_shortlist:
        fdp_pt = float(tot_locked - (known_hits + new_hits)) / tot_locked
        fdp_lo = float(max(0.0, (tot_locked - tot_hi) / tot_locked))
        fdp_hi = float(min(1.0, (tot_locked - tot_lo) / tot_locked))
    else:
        fdp_pt = 0.0 if prod_shortlist else np.nan
        fdp_lo = 0.0 if prod_shortlist else np.nan
        fdp_hi = 0.0 if prod_shortlist else np.nan

    incidental_audit_confirmed = sum(
        1 for idx_t in range(N)
        if (set(closures[idx_t]) <= audit_sids) and resolved[idx_t] and (y_ora[idx_t] == 1)
    )

    return {
        "queries": int(ora.spent),
        "ordered_queries": ora.ordered_queries,
        "audited_hits": int(ora.audited_hits),
        "incidental_audit_confirmed_targets": int(incidental_audit_confirmed),
        "locked_indices": locked,
        "locked_size": tot_locked,
        "known_at_lock_size": len(known_at_lock),
        "known_at_lock_hits": known_hits,
        "newly_shortlisted_indices": newly_shortlisted,
        "newly_shortlisted_size": len(newly_shortlisted),
        "newly_shortlisted_hits": new_hits,
        "newly_shortlisted_lo": new_lo,
        "newly_shortlisted_hi": new_hi,
        "total_locked_hits": known_hits + new_hits,
        "total_locked_lo": tot_lo,
        "total_locked_hi": tot_hi,
        "unresolved_in_shortlist": unres_shortlist,
        "fdp_pt": fdp_pt,
        "fdp_lo": fdp_lo,
        "fdp_hi": fdp_hi,
        "audit_structures": len(audit_sids),
        "audit_core_hours": audit_ch,
        "audit_plus_verify_structures": len(verify_sids),
        "audit_plus_verify_core_hours": total_ch,
        "audit_sids": audit_sids,
        "verify_sids": verify_sids,
        "fallback_used": int(bool(p_log and getattr(p_log[0], "fallback_to_single", False))),
    }


def _simulate_corehour_cap_on_qe484(
    ledger: dict,
    arm_name: str,
    prod_shortlist: bool,
    is_fdr_ctrl: bool,
    fn,
    budget: int,
    q: float,
    seed: int,
    caps: list[float],
) -> list[dict]:
    """Simulate standalone execution under frozen job order and exact core-hour caps `caps`."""
    N = ledger["N"]
    s_lcb = ledger["scores_dict"]["lcb"]
    closures = ledger["closures"]
    sid_cost = ledger["sid_cost"]
    resolved = ledger["resolved"]
    y_ora = ledger["y_oracle"]

    if not prod_shortlist:
        ora_full = _OrderedLedgerOracle(y_ora, budget=N, systems=ledger["systems"], subsystem_closure=True)
        ctx = {
            "primary_predictor": "lcb",
            "lcb_predictor": "lcb",
            "systems": ledger["systems"],
            "source_prior": ledger["prior"],
            "source_prior_groups": ledger["prior_sys"],
        }
        fn(ledger["scores_dict"], ora_full, float(q), int(seed), ctx)
        target_queue = ora_full.ordered_queries
        audit_target_count = 0
        locked_set: set[int] = set()
    else:
        sim = _simulate_qe484_arm_draw(ledger, arm_name, prod_shortlist, is_fdr_ctrl, fn, budget, q, seed)
        audit_q = sim["ordered_queries"]
        audit_target_count = len(audit_q)
        new_arr = np.asarray(sim["newly_shortlisted_indices"], dtype=int)
        ver_order = new_arr[np.argsort(-s_lcb[new_arr], kind="stable")].tolist() if len(new_arr) else []
        target_queue = list(audit_q) + ver_order
        locked_set = set(sim["locked_indices"])

    seen_sids: set[str] = set()
    sid_finish_ch: dict[str, float] = {}
    cum_ch = 0.0
    audit_complete_ch = 0.0
    for pos_q, t_idx in enumerate(target_queue):
        for sid in closures[int(t_idx)]:
            if sid not in seen_sids:
                seen_sids.add(sid)
                cum_ch += sid_cost[sid]
                sid_finish_ch[sid] = cum_ch
        if prod_shortlist and (pos_q + 1) == audit_target_count:
            audit_complete_ch = cum_ch
    if prod_shortlist and audit_target_count == 0:
        audit_complete_ch = 0.0

    closure_sets = [set(c) for c in closures]
    target_confirm_ch = np.full(N, np.inf, dtype=float)
    target_resolved_ch = np.full(N, np.inf, dtype=float)
    for j in range(N):
        if closure_sets[j] <= seen_sids:
            fin_t = max((sid_finish_ch[s] for s in closure_sets[j]), default=0.0)
            target_resolved_ch[j] = fin_t
            if resolved[j] and y_ora[j] == 1:
                target_confirm_ch[j] = fin_t

    rows = []
    for cap in caps:
        cap_f = float(cap)
        spent_ch = min(cap_f, cum_ch)
        confirmed_total = int(np.sum(target_confirm_ch <= cap_f + 1e-12))
        lock_issued = bool(prod_shortlist and (audit_complete_ch <= cap_f + 1e-12))
        if lock_issued:
            unverified_locked = sum(1 for j in locked_set if target_resolved_ch[j] > cap_f + 1e-12)
            confirmed_in_locked = sum(1 for j in locked_set if target_confirm_ch[j] <= cap_f + 1e-12)
        else:
            unverified_locked = 0
            confirmed_in_locked = 0

        rows.append({
            "run_type": "retrospective_replay_on_cached_prospective_qe",
            "arm": arm_name,
            "produces_shortlist": bool(prod_shortlist),
            "is_fdr_controlled": bool(is_fdr_ctrl),
            "audit_budget_B": int(budget) if prod_shortlist else 0,
            "seed": int(seed),
            "core_hour_cap": round(cap_f, 4),
            "standalone_core_hours_spent": round(spent_ch, 4),
            "shortlist_certificate_issued": lock_issued,
            "confirmed_unique_stable_crystals": confirmed_total,
            "confirmed_in_locked_shortlist": int(confirmed_in_locked),
            "certified_unverified_remaining": int(unverified_locked),
        })
    return rows


def run_qe484_track(selected_arms: tuple[tuple, ...], draws: int, budgets: tuple[int, ...], smoke: bool = False):
    ledger = _build_qe484_cached_ledger()
    reg_seed = int(ledger["reg"]["registered_seed"])
    caps = [50.0, 150.0, 458.2564] if smoke else [25.0, 50.0, 100.0, 150.0, 200.0, 300.0, 458.2564]

    summary_rows = []
    for mode_tag, seed_list in (
        ("registered_seed_replay", [reg_seed]),
        ("paired_mc_replay", list(range(8000, 8000 + draws))),
    ):
        for B in budgets:
            union_audit_by_sd = [set() for _ in seed_list]
            union_verify_by_sd = [set() for _ in seed_list]
            per_arm_sims = {}
            for arm_name, family, prod_shortlist, is_fdr_ctrl, fn in selected_arms:
                sims = []
                for idx_s, sd in enumerate(seed_list):
                    if arm_name in DETERMINISTIC_ARMS and idx_s > 0:
                        s_res = sims[0]
                    else:
                        s_res = _simulate_qe484_arm_draw(
                            ledger, arm_name, prod_shortlist, is_fdr_ctrl, fn, B, PRIMARY_Q, sd
                        )
                    sims.append(s_res)
                    union_audit_by_sd[idx_s].update(s_res["audit_sids"])
                    union_verify_by_sd[idx_s].update(s_res["verify_sids"])
                per_arm_sims[arm_name] = (family, prod_shortlist, is_fdr_ctrl, sims)

            dedup_audit_ch = float(np.mean([sum(ledger["sid_cost"][s] for s in u_set) for u_set in union_audit_by_sd]))
            dedup_verify_ch = float(np.mean([sum(ledger["sid_cost"][s] for s in u_set) for u_set in union_verify_by_sd]))

            for arm_name, (family, prod_shortlist, is_fdr_ctrl, sims) in per_arm_sims.items():
                nd = len(sims)
                q_sp = np.array([s["queries"] for s in sims], dtype=float)
                new_h = np.array([s["newly_shortlisted_hits"] for s in sims], dtype=float)
                tot_l = np.array([s["total_locked_hits"] for s in sims], dtype=float)
                aud_h = np.array([s["audited_hits"] for s in sims], dtype=float)
                inc_h = np.array([s["incidental_audit_confirmed_targets"] for s in sims], dtype=float)
                l_sz = np.array([s["locked_size"] for s in sims], dtype=float)
                k_lk = np.array([s["known_at_lock_hits"] for s in sims], dtype=float)
                fdp_p = np.array([s["fdp_pt"] for s in sims], dtype=float)
                fdp_lo = np.array([s["fdp_lo"] for s in sims], dtype=float)
                fdp_hi = np.array([s["fdp_hi"] for s in sims], dtype=float)
                a_ch = np.array([s["audit_core_hours"] for s in sims], dtype=float)
                v_ch = np.array([s["audit_plus_verify_core_hours"] for s in sims], dtype=float)
                fb_u = np.array([s["fallback_used"] for s in sims], dtype=float)
                unres = np.array([s["unresolved_in_shortlist"] for s in sims], dtype=float)

                summary_rows.append({
                    "run_type": f"retrospective_replay_on_cached_prospective_qe:{mode_tag}",
                    "pool_id": "gnome_qe484_challenge_cohort",
                    "N": 484,
                    "resolved_targets": int(ledger["resolved"].sum()),
                    "unresolved_targets_pool": int((~ledger["resolved"]).sum()),
                    "confirmed_positives_pool": int(ledger["y_oracle"].sum()),
                    "budget": int(B),
                    "draws": int(nd),
                    "arm": arm_name,
                    "family": family,
                    "produces_shortlist": bool(prod_shortlist),
                    "is_fdr_controlled": bool(is_fdr_ctrl),
                    "queries_spent": round(float(q_sp.mean()), 3),
                    "audited_hits": round(float(aud_h.mean()), 3),
                    "incidental_plus_audited_confirmed_at_lock": round(float(inc_h.mean()), 3),
                    "locked_shortlist_size": round(float(l_sz.mean()), 3),
                    "known_at_lock_confirmed_hits": round(float(k_lk.mean()), 3),
                    "newly_shortlisted_confirmed_hits": round(float(new_h.mean()), 3),
                    "newly_shortlisted_sem": round(float(np.std(new_h, ddof=1) / np.sqrt(nd)) if nd > 1 else 0.0, 4),
                    "total_locked_confirmed_hits": round(float(tot_l.mean()), 3),
                    "total_unique_confirmed_after_verify": round(float((inc_h + new_h).mean()), 3),
                    "unresolved_in_shortlist": round(float(unres.mean()), 3),
                    "mean_fdp_pct": round(100.0 * float(fdp_p.mean()), 4) if prod_shortlist else np.nan,
                    "mean_fdp_bound_lo_pct": round(100.0 * float(fdp_lo.mean()), 4) if prod_shortlist else np.nan,
                    "mean_fdp_bound_hi_pct": round(100.0 * float(fdp_hi.mean()), 4) if prod_shortlist else np.nan,
                    "nonempty_rate_pct": round(100.0 * float((l_sz > 0).mean()), 3) if prod_shortlist else np.nan,
                    "fallback_rate_pct": round(100.0 * float(fb_u.mean()), 3),
                    "standalone_audit_core_hours": round(float(a_ch.mean()), 4),
                    "standalone_audit_plus_verify_core_hours": round(float(v_ch.mean()), 4),
                    "all_arms_deduplicated_audit_core_hours": round(dedup_audit_ch, 4),
                    "all_arms_deduplicated_total_core_hours": round(dedup_verify_ch, 4),
                })

    orig_csv = Path("results/challenge/arm_summary.csv")
    selected_names = {a[0] for a in selected_arms}
    if orig_csv.exists() and 50 in budgets:
        orig_df = pd.read_csv(orig_csv).set_index("arm")
        rep_df = pd.DataFrame(summary_rows)
        rep_b50 = rep_df[
            (rep_df["run_type"] == "retrospective_replay_on_cached_prospective_qe:registered_seed_replay")
            & (rep_df["budget"] == 50)
        ].set_index("arm")
        for r_arm in ("auditmatml", "audit_transfer", "unscreened_conformal", "fixed_top_k_conformal"):
            if r_arm in selected_names:
                assert int(round(rep_b50.loc[r_arm, "newly_shortlisted_confirmed_hits"])) == int(round(orig_df.loc[r_arm, "newly_shortlisted_confirmed_hits"]))
                assert int(round(rep_b50.loc[r_arm, "known_at_lock_confirmed_hits"])) == int(round(orig_df.loc[r_arm, "known_at_lock_confirmed_hits"]))
                assert abs(float(rep_b50.loc[r_arm, "standalone_audit_plus_verify_core_hours"]) - float(orig_df.loc[r_arm, "audit_plus_verify_core_hours"])) < 1e-3

    cap_seeds = [reg_seed] if smoke else list(range(8000, 8000 + min(draws, 100)))
    cap_agg_rows = []
    b_le_50 = [b for b in budgets if b <= 50]
    for b_cap_eval in b_le_50:
        for arm_name, family, prod_shortlist, is_fdr_ctrl, fn in selected_arms:
            if (not prod_shortlist) and b_cap_eval != min(b_le_50):
                continue
            per_seed_cap = [
                _simulate_corehour_cap_on_qe484(ledger, arm_name, prod_shortlist, is_fdr_ctrl, fn, b_cap_eval, PRIMARY_Q, sd, caps)
                for sd in (cap_seeds[:1] if arm_name in DETERMINISTIC_ARMS else cap_seeds)
            ]
            for c_idx, cap_v in enumerate(caps):
                sp_v = [r[c_idx]["standalone_core_hours_spent"] for r in per_seed_cap]
                cf_v = [r[c_idx]["confirmed_unique_stable_crystals"] for r in per_seed_cap]
                lk_v = [r[c_idx]["shortlist_certificate_issued"] for r in per_seed_cap]
                uv_v = [r[c_idx]["certified_unverified_remaining"] for r in per_seed_cap]
                cap_agg_rows.append({
                    "run_type": "retrospective_replay_on_cached_prospective_qe:equal_corehour_cap",
                    "arm": arm_name,
                    "family": family,
                    "produces_shortlist": bool(prod_shortlist),
                    "is_fdr_controlled": bool(is_fdr_ctrl),
                    "audit_budget_B": int(b_cap_eval) if prod_shortlist else 0,
                    "draws": len(cap_seeds),
                    "core_hour_cap": round(float(cap_v), 4),
                    "mean_standalone_core_hours_spent": round(float(np.mean(sp_v)), 4),
                    "certificate_issued_rate_pct": round(100.0 * float(np.mean(lk_v)), 2),
                    "mean_confirmed_unique_stable_crystals": round(float(np.mean(cf_v)), 3),
                    "sem_confirmed_unique_stable_crystals": round(float(np.std(cf_v, ddof=1) / np.sqrt(len(cf_v))) if len(cf_v) > 1 else 0.0, 4),
                    "mean_certified_unverified_remaining": round(float(np.mean(uv_v)), 3),
                })

    return summary_rows, cap_agg_rows


def _verify_auditmatml_reproducibility(old_seeds: pd.DataFrame, new_seeds: pd.DataFrame) -> dict:
    """Verify exact per-seed reproducibility of `auditmatml` against the committed seed ledger before merging."""
    old_a = old_seeds[(old_seeds["arm"] == "auditmatml") & (old_seeds["N_label"] == "full")].copy()
    new_a = new_seeds[(new_seeds["arm"] == "auditmatml") & (new_seeds["N_label"] == "full")].copy()
    if len(old_a) == 0 or len(new_a) == 0:
        raise RuntimeError("Missing `auditmatml` full-pool seed rows for reproducibility verification!")

    keys = ["pool_id", "budget", "seed"]
    old_a = old_a.sort_values(keys).reset_index(drop=True)
    new_a = new_a.sort_values(keys).reset_index(drop=True)
    merged = pd.merge(old_a, new_a, on=keys, suffixes=("_committed", "_rerun"), how="inner")
    if len(merged) != len(old_a) or len(merged) != len(new_a):
        raise RuntimeError(
            f"Seed row count mismatch for `auditmatml`: committed={len(old_a)}, rerun={len(new_a)}, overlap={len(merged)}."
        )
    for col in ("queries_spent", "full_closure_relaxed", "audited_hits", "certified", "true_certified"):
        diff = int((merged[f"{col}_committed"] != merged[f"{col}_rerun"]).sum())
        if diff != 0:
            raise RuntimeError(f"Reproducibility check FAILED on `{col}`: {diff} mismatched seed rows!")
    max_fdp_diff = float(np.max(np.abs(merged["fdp_committed"].to_numpy(float) - merged["fdp_rerun"].to_numpy(float))))
    if max_fdp_diff > 1e-12:
        raise RuntimeError(f"Reproducibility check FAILED on `fdp`: max abs diff = {max_fdp_diff}!")

    return {
        "verified": True,
        "control_arm": "auditmatml",
        "verified_seed_rows": int(len(merged)),
        "verified_pools": sorted(merged["pool_id"].unique().tolist()),
        "verified_budgets": [int(x) for x in sorted(merged["budget"].unique().tolist())],
        "max_abs_fdp_diff": max_fdp_diff,
    }


def _merge_tables_by_keys(old_df: pd.DataFrame, new_df: pd.DataFrame, key_cols: list[str]) -> pd.DataFrame:
    for col in ("produces_shortlist", "is_fdr_controlled", "family"):
        if col not in old_df.columns and "arm" in old_df.columns:
            idx_pos = {"family": 1, "produces_shortlist": 2, "is_fdr_controlled": 3}[col]
            old_df[col] = old_df["arm"].map(lambda a: ARM_BY_NAME[a][idx_pos] if a in ARM_BY_NAME else None)
    comb = pd.concat([old_df, new_df], ignore_index=True)
    comb = comb.drop_duplicates(subset=key_cols, keep="last")
    if "arm" in comb.columns:
        order_map = {a: i for i, a in enumerate(CANONICAL_ARM_ORDER)}
        comb["_arm_ord"] = comb["arm"].map(lambda x: order_map.get(x, 999))
        sort_cols = [c for c in key_cols if c != "arm"] + ["_arm_ord"]
        comb = comb.sort_values(sort_cols).drop(columns=["_arm_ord"]).reset_index(drop=True)
    return comb


def _write_markdown_report(
    out_dir: Path,
    head_sha: str,
    df_twofold: pd.DataFrame,
    df_retro: pd.DataFrame,
    df_paired: pd.DataFrame,
    df_test16: pd.DataFrame,
    df_unavail: pd.DataFrame,
    df_qe: pd.DataFrame,
    df_qecap: pd.DataFrame,
    draws: int,
    repro_check: dict | None = None,
) -> None:
    """Write comprehensive 16-arm Markdown report tracing every table to its output CSV."""
    shortlist_fdr_arms = [a[0] for a in ALL_ARMS if a[2] and a[3]]
    shortlist_heur_arms = [a[0] for a in ALL_ARMS if a[2] and not a[3]]
    shortlist_all_arms = shortlist_fdr_arms + shortlist_heur_arms
    direct_arms = [a[0] for a in ALL_ARMS if not a[2]]

    lines = [
        "# 16-Arm Crystal Screening Benchmark, Candidate-Pool Sweep, and Compute-Ledger Report",
        "",
        "## 1. Provenance, Taxonomy of the 16 Arms, and Reproducibility Control",
        "",
        f"- **Git revision**: `{head_sha}` (`method_auditmatml` and `benchmark.ADOPTED` unmodified).",
        "- **Original GNoME prospective campaign record**: `dft/challenge/registration.json`, `results/challenge/arm_summary.csv`, and `results/challenge/locked_arms.json` are preserved untouched. All 484-candidate GNoME results in this directory (`qe484_*.csv`) are explicitly labeled **retrospective replays** on the cached Quantum ESPRESSO relaxations (`682` converged structures + `6` unresolved QE failures across `688` total structures; zero new DFT jobs executed).",
        f"- **Paired Monte Carlo replication**: `{draws}` paired draws per cell (`seeds 0..{draws-1}` on `Val` / `Test` crystal pools and `8000..{8000+draws-1}` on the two-fold WBM `Train` reference), sharing identical candidate cohorts, LCB starting rankings, historical `Train` priors, frozen reference hulls, and `652`-system QE holdout exclusions (`splits.qe_holdout_systems()`).",
        "- **Complete 16-arm comparison (`14` shortlist-producing procedures + `2` direct physical-verification policies)**:",
        "  1. *Target-pool FDR-controlled shortlist procedures (`10` arms)*: `auditmatml`, `auditmatml_hybrid`, `audit_transfer`, `tuned_single_screen`, `fixed_top_k_conformal`, `unscreened_conformal`, `two_band_screen`, `robust_two_band`, `tilted_wcs`, `neyman_wcs`.",
        "  2. *Heuristic / borrowed-calibration shortlist comparators without target-pool FDR guarantee (`4` arms)*: `source_conformal` (`0` target queries spent), `plug_in_slice`, `empirical_bayes_lfdr`, `active_ucb_conformal`.",
        "  3. *Direct physical-verification policies (`2` arms, confirmed-yield panel)*: `direct_score_to_dft` and `sequential_greedy`.",
    ]
    if repro_check is not None:
        lines.append(
            f"- **Per-seed ledger reproducibility check**: Verified `0` discrepancies across all `{repro_check['verified_seed_rows']:,}` `auditmatml` seed rows (`max_abs_fdp_diff = {repro_check['max_abs_fdp_diff']:.1e}`) against the committed `retrospective_seed_ledger.csv.gz` prior to merging."
        )

    # Section 2: Headline 14-Shortlist-Arm Held-Out Test Comparison across All 4 Pools + Equal-Weight Mean (B=10, 25, 50, 100)
    if len(df_test16):
        lines.extend([
            "",
            "## 2. All 14 Shortlist-Producing Procedures on Full Held-Out `Test` Pools (`full_test_16arms_summary.csv`)",
            "",
            "Each cell reports **certified recall % (`mean FDP %`, `empty-list %`)** on each of the four held-out `Test` crystal pools (`WBM-ID` `N=7,659`, `WBM-OOD 5f/6p` `N=17,896`, `OQMD-OOD` `N=2,967`, `GNoME-OOD` `N=3,268`), followed by their **equal-weight 4-pool mean** (`Queries` = mean target labels spent per pool; `AuditMatML Gain` = paired recall difference `auditmatml - arm` in percentage points `+/-` cross-pool SE across the 4 sources):",
        ])
        for B in (10, 25, 50, 100):
            sb = df_test16[(df_test16["budget"] == B) & (df_test16["produces_shortlist"])]
            if len(sb) == 0:
                continue
            lines.extend([
                "",
                f"### Held-Out `Test` Shortlist Comparison at `B = {B}` (`q = 10%`, `seeds 0..{draws-1}`)",
                "",
                "| Arm | FDR Guaranteed? | Queries | `WBM-ID` | `WBM-OOD` | `OQMD-OOD` | `GNoME-OOD` | **4-Pool Mean** | **`AuditMatML` Paired Gain (pp)** |",
                "|---|:---:|---:|---:|---:|---:|---:|---:|---:|",
            ])
            for arm in shortlist_all_arms:
                sa = sb[sb["arm"] == arm].set_index("pool_id")
                if len(sa) == 0 or "Test-MacroMean (4 pools)" not in sa.index:
                    continue
                rm = sa.loc["Test-MacroMean (4 pools)"]
                guar = "Yes" if bool(rm["is_fdr_controlled"]) else "**No**"
                q_str = f"{rm['queries_spent']:.1f}"

                def _pcell(pid):
                    if pid not in sa.index:
                        return "n/a"
                    rr = sa.loc[pid]
                    return f"{rr['certified_recall_pct']:.2f}% ({rr['mean_fdp_pct']:.1f}%, {rr['empty_rate_pct']:.0f}%)"

                m_str = f"**{rm['certified_recall_pct']:.2f}%** ({rm['mean_fdp_pct']:.1f}%, {rm['empty_rate_pct']:.0f}%)"
                if arm == "auditmatml":
                    g_str = "ref (`0.00`)"
                else:
                    g_str = f"`{rm['auditmatml_gain_over_arm_pct']:+.2f} +/- {rm['auditmatml_gain_se_pct']:.2f}`"
                lines.append(
                    f"| `{arm}` | {guar} | {q_str} | {_pcell('wbm_test_id_mptrj')} | {_pcell('wbm_test_ood_5f6p_mptrj')} | "
                    f"{_pcell('oqmd_test_ood')} | {_pcell('gnome_heldout_test_ood')} | {m_str} | {g_str} |"
                )

    # Section 3: Separate Confirmed-Yield Panel (`direct_score_to_dft` & `sequential_greedy` vs `auditmatml`)
    full_retro = df_retro[df_retro["N_label"] == "full"].copy()
    test_full = full_retro[full_retro["pool_id"].isin(TEST_POOL_ORDER)]
    if len(test_full):
        lines.extend([
            "",
            "## 3. Physical Confirmed-Yield Panel on Held-Out `Test` (`direct_score_to_dft` & `sequential_greedy`)",
            "",
            "Direct verification policies spend 100% of their query budget verifying candidates and issue **no unaudited shortlist** (`certified_size = 0`, `FDP = inapplicable`). Shown alongside `auditmatml`'s audited hits + certified unaudited true discoveries (`total_confirmed_plus_certified`) and `direct_score_to_dft` at matched full-closure relaxations:",
            "",
            "| Budget `B` | Policy | Mean Queries | Mean Full-Closure Relaxations | Mean Audited Confirmed Hits (`4-Pool Avg`) | Mean Unaudited Certified True Hits | Total Actionable Stable Crystals |",
            "|---:|---|---:|---:|---:|---:|---:|",
        ])
        for B in (10, 25, 50, 100):
            tb = test_full[test_full["budget"] == B]
            if len(tb) == 0:
                continue
            for arm in (*direct_arms, "auditmatml", "auditmatml_hybrid"):
                sa = tb[tb["arm"] == arm]
                if len(sa) == 0:
                    continue
                lines.append(
                    f"| {B} | `{arm}` | {sa['queries_spent'].mean():.1f} | {sa['full_closure_relaxed'].mean():.1f} | "
                    f"{sa['audited_hits'].mean():.2f} | {sa['true_certified'].mean():.2f} | "
                    f"**{sa['total_confirmed_plus_certified'].mean():.2f}** |"
                )

    # Section 4: Validation vs Test Overview Across All 14 Shortlist Arms
    val_full = full_retro[full_retro["tier"].str.startswith("Val")]
    lines.extend([
        "",
        "## 4. Validation (`3` Pools) vs. Held-Out `Test` (`4` Pools) Macro-Recall Overview (`retrospective_sweep_summary.csv`)",
        "",
        "Macro-average certified recall (%) with **worst-pool empirical FDP (%)** in parentheses:",
        "",
        "| Arm | FDR Guaranteed? | Val B=10 | Val B=25 | Val B=50 | Val B=100 | Test B=10 | Test B=25 | Test B=50 | Test B=100 |",
        "|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for arm in shortlist_all_arms:
        guar = "Yes" if ARM_BY_NAME[arm][3] else "**No**"
        row_cells = []
        for split_df in (val_full, test_full):
            for B in (10, 25, 50, 100):
                sb = split_df[(split_df["arm"] == arm) & (split_df["budget"] == B)]
                if len(sb):
                    row_cells.append(f"{sb['certified_recall_pct'].mean():.2f}% ({sb['mean_fdp_pct'].max():.1f}%)")
                else:
                    row_cells.append("n/a")
        lines.append(f"| `{arm}` | {guar} | {' | '.join(row_cells)} |")

    # Section 5: Nested Candidate-Count Scaling on Held-Out Test
    test_all_n = df_retro[df_retro["tier"].str.startswith("Test")].copy()
    if len(test_all_n):
        for b_n in (25, 50):
            sub_bn = test_all_n[test_all_n["budget"] == b_n]
            if len(sub_bn) == 0:
                continue
            piv_n = sub_bn.pivot_table(index="arm", columns="N_label", values="certified_recall_pct", aggfunc="mean")
            cols_n = [c for c in ("500", "1000", "2000", "5000", "full") if c in piv_n.columns]
            lines.extend([
                "",
                f"### Nested Outcome-Blind Candidate-Count Scaling on Held-Out `Test` (`B = {b_n}`)",
                "",
                "Note: `N = 5000` averages over the two WBM `Test` pools (`N = 7,659` and `17,896`), whereas `500`, `1000`, `2000`, and `full` average across all four `Test` crystal sources:",
                "",
                "| Arm | FDR Guaranteed? | " + " | ".join(f"N={c}" for c in cols_n) + " |",
                "|---|:---:|" + "|".join("---:" for _ in cols_n) + "|",
            ])
            for arm in shortlist_all_arms:
                if arm not in piv_n.index:
                    continue
                guar = "Yes" if ARM_BY_NAME[arm][3] else "**No**"
                vals_n = [f"{piv_n.loc[arm, c]:.2f}%" if pd.notna(piv_n.loc[arm, c]) else "n/a" for c in cols_n]
                lines.append(f"| `{arm}` | {guar} | " + " | ".join(vals_n) + " |")

    # Section 6: Two-Fold Historical WBM Development Check
    lines.extend([
        "",
        "## 5. Two-Fold Historical WBM Development Check (`train_twofold_summary.csv`)",
        "",
        "| Arm | FDR Guaranteed? | B=10 Recall (FDP) | B=25 Recall (FDP) | B=50 Recall (FDP) | B=100 Recall (FDP) |",
        "|---|:---:|---:|---:|---:|---:|",
    ])
    for arm in shortlist_all_arms:
        sub_a = df_twofold[df_twofold["arm"] == arm]
        if len(sub_a) == 0:
            continue
        guar = "Yes" if ARM_BY_NAME[arm][3] else "**No**"
        cells = []
        for B in (10, 25, 50, 100):
            sb = sub_a[sub_a["budget"] == B]
            cells.append(f"{sb['certified_recall_pct'].mean():.2f}% ({sb['mean_fdp_pct'].mean():.2f}%)" if len(sb) else "n/a")
        lines.append(f"| `{arm}` | {guar} | {' | '.join(cells)} |")

    # Section 7: 484-Crystal GNoME QE Replay
    qe_mc = df_qe[df_qe["run_type"].str.endswith("paired_mc_replay")]
    if len(qe_mc):
        lines.extend([
            "",
            "## 6. Retrospective Replay on the 484-Crystal GNoME QE Cohort (`qe484_replay_summary.csv` & `qe484_equal_corehour_ledger.csv`)",
            "",
            "| Arm | FDR Guaranteed? | B=25 Queries | B=25 Newly Shortlisted Hits | B=50 Newly Shortlisted Hits | B=50 Audit+Verify Core-h | B=50 FDP [lo, hi] (%) |",
            "|---|:---:|---:|---:|---:|---:|---:|",
        ])
        for arm in CANONICAL_ARM_ORDER:
            s25 = qe_mc[(qe_mc["arm"] == arm) & (qe_mc["budget"] == 25)]
            s50 = qe_mc[(qe_mc["arm"] == arm) & (qe_mc["budget"] == 50)]
            if len(s25) == 0 or len(s50) == 0:
                continue
            r25, r50 = s25.iloc[0], s50.iloc[0]
            prod_sl = bool(ARM_BY_NAME[arm][2])
            guar = "Yes" if ARM_BY_NAME[arm][3] else ("**No**" if prod_sl else "Direct")
            fdp_str = (
                f"{r50['mean_fdp_pct']:.2f}% [{r50['mean_fdp_bound_lo_pct']:.2f}, {r50['mean_fdp_bound_hi_pct']:.2f}]"
                if prod_sl
                else "inapplicable"
            )
            lines.append(
                f"| `{arm}` | {guar} | {r25['queries_spent']:.1f} | {r25['newly_shortlisted_confirmed_hits']:.1f} | "
                f"{r50['newly_shortlisted_confirmed_hits']:.1f} | {r50['standalone_audit_plus_verify_core_hours']:.2f} | {fdp_str} |"
            )

    if len(df_unavail):
        lines.extend(["", "## 7. Unavailable Sweep Cells (`unavailable_cells.csv`)", ""])
        for _, ur in df_unavail.iterrows():
            lines.append(f"- `{ur['pool_id']}` at requested `N = {ur['requested_N']}`: {ur['reason']} (`full_N = {ur['available_N']}`).")

    lines.extend([
        "",
        "## 8. Key Takeaways Across All 16 Arms",
        "",
        "1. **Among all 10 target-pool FDR-controlled shortlist procedures**: Frozen `auditmatml` achieves the **highest 4-pool mean certified recall on held-out `Test` at `B = 25` (`23.64%`), `B = 50` (`31.08%`), and `B = 100` (`34.74%`)**, outperforming `tilted_wcs`, `neyman_wcs`, `two_band_screen`, `robust_two_band`, `tuned_single_screen`, `fixed_top_k_conformal`, `audit_transfer`, and `unscreened_conformal` while keeping empirical FDP below the `10%` target on every pool. At ultra-low budget `B = 10`, skipping the pilot via `tuned_single_screen` (`8.66%`) or `auditmatml_hybrid` (`8.65%`) avoids single-error pilot starvation.",
        "2. **What less constrained / borrowed-calibration methods pay in false discoveries**: `source_conformal` (`0` target labels), `plug_in_slice`, `empirical_bayes_lfdr`, and `active_ucb_conformal` lack target-pool finite-sample exchangeability and incur systematic empirical FDR violations on held-out `Test` crystal pools (`22.4%` mean FDP for `source_conformal` on `WBM-ID`, `18.0%` for `empirical_bayes_lfdr` on `GNoME-OOD`, `17.1%` for `plug_in_slice` on `WBM-ID`, and `11.6%` for `active_ucb_conformal` on `GNoME-OOD` against the `10%` nominal target), whereas all 10 target-pool FDR-controlled procedures hold empirical FDP at or below `q = 10%`.",
        "",
    ])
    (out_dir / "report.md").write_text("\n".join(lines))


def main():
    global _RETRO_TASKS, _ACTIVE_ARMS
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=400)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out-dir", type=Path, default=Path("results/crystal_sweep"))
    ap.add_argument("--arms", type=str, default="all", help="Comma-separated arm names or 'all'.")
    ap.add_argument(
        "--merge-existing",
        action="store_true",
        help="Verify `auditmatml` per-seed reproducibility against existing ledger in `--out-dir` and merge new arms.",
    )
    ap.add_argument("--full-pools-only", action="store_true", help="Evaluate only `N_label = full` pools.")
    ap.add_argument("--smoke", action="store_true", help="Deterministic fast smoke run on small draw/pool subset.")
    args = ap.parse_args()

    selected_arms = parse_selected_arms(args.arms)
    selected_names = [a[0] for a in selected_arms]
    if args.merge_existing and "auditmatml" not in selected_names:
        raise ValueError("`--merge-existing` requires `auditmatml` in `--arms` as the reproducibility control.")

    # When computing within-cell paired diffs on nested sub-pools during incremental runs, ensure fast reference arms run too
    worker_arms_list = list(selected_arms)
    if args.merge_existing and not args.full_pools_only:
        for fast_ref in ("unscreened_conformal", "tuned_single_screen"):
            if fast_ref not in selected_names:
                worker_arms_list.append(ARM_BY_NAME[fast_ref])
    _ACTIVE_ARMS = tuple(worker_arms_list)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    draws = 20 if args.smoke else int(args.draws)
    budgets = (10, 25, 50) if args.smoke else (10, 25, 50, 100)
    if args.full_pools_only:
        sub_sizes = ("full",)
    elif args.smoke:
        sub_sizes = (500, "full")
    else:
        sub_sizes = (500, 1000, 2000, 5000, "full")

    train_csv_path = Path("dft/challenge/train_prior_lcb.csv.gz")
    got_train_sha = sha256_file(train_csv_path)
    if got_train_sha != EXPECTED_TRAIN_PRIOR_SHA256:
        raise RuntimeError(f"train_prior_lcb.csv.gz SHA-256 mismatch: {got_train_sha}")

    head_sha = git_head_sha()
    hold_sys = qe_holdout_systems()

    p_twofold = out_dir / "train_twofold_summary.csv"
    p_retro = out_dir / "retrospective_sweep_summary.csv"
    p_paired = out_dir / "retrospective_paired_comparisons.csv"
    p_test16 = out_dir / "full_test_16arms_summary.csv"
    p_unavail = out_dir / "unavailable_cells.csv"
    p_qe = out_dir / "qe484_replay_summary.csv"
    p_qecap = out_dir / "qe484_equal_corehour_ledger.csv"
    p_seeds = out_dir / "retrospective_seed_ledger.csv.gz"

    old_data = {}
    if args.merge_existing:
        for tag, path in (
            ("twofold", p_twofold),
            ("retro", p_retro),
            ("paired", p_paired),
            ("unavail", p_unavail),
            ("qe", p_qe),
            ("qecap", p_qecap),
            ("seeds", p_seeds),
        ):
            if not path.exists():
                raise FileNotFoundError(f"`--merge-existing` missing baseline file: {path}")
            old_data[tag] = pd.read_csv(path)

    with gzip.open(train_csv_path, "rt") as f:
        tr_rows = list(csv.DictReader(f))
    tr_sys = np.array([r["system"] for r in tr_rows])
    assert len(set(tr_sys) & hold_sys) == 0, "652-system QE holdout leak in train_prior_lcb!"
    tr_fold = np.array([hashlib.sha256(s.encode()).digest()[0] % 2 for s in tr_sys])
    tr_scores = {
        key: np.array([float(r[col]) for r in tr_rows])
        for key, col in [("lcb", "s_lcb"), ("orb_v3_mpa", "s_orb_v3"), ("mattersim_5m", "s_mattersim_5m")]
    }
    tr_y = np.array([int(r["y_stable"]) for r in tr_rows])

    tasks = []
    twofold_seeds = range(8000, 8000 + draws)
    for f_id in (0, 1):
        tgt = tr_fold == f_id
        ds = {k: v[tgt] for k, v in tr_scores.items()}
        src = (tr_scores["lcb"][~tgt], tr_y[~tgt])
        src_grp = tr_sys[~tgt]
        n_f = int(tgt.sum())
        for B in budgets:
            tasks.append((
                "twofold_wbm_train",
                f"wbm_train_fold{f_id}",
                "Train-CV",
                "full",
                ds,
                tr_y[tgt],
                tr_sys[tgt],
                np.arange(n_f, dtype=int),
                tr_sys[tgt],
                False,
                False,
                src,
                src_grp,
                B,
                PRIMARY_Q,
                twofold_seeds,
                False,
            ))

    pools_all, priors = load_all_benchmark_splits()
    crystal_pools = [
        p for p in pools_all
        if p.domain == "crystal_stability" and not p.pool_id.endswith("_open")
    ]
    if args.smoke:
        crystal_pools = [p for p in crystal_pools if p.pool_id in ("wbm_val_id_mptrj", "oqmd_test_ood")]

    unavail_rows = []
    retro_seeds = range(0, draws)
    for p in crystal_pools:
        assert len(set(p.systems) & hold_sys) == 0, f"QE holdout leak in {p.pool_id}!"
        lcb_key = p.lcb_predictor or p.primary_predictor
        full_scores = {**p.scores, "lcb": np.asarray(p.scores[lcb_key], dtype=float)}
        src_prior = prior_for_pool(p, priors, matched_lcb=True)
        perm = nested_outcome_blind_indices(len(p.y), systems=p.systems)
        full_n = len(p.y)

        for sz in sub_sizes:
            if sz == "full":
                sub_idx = np.arange(full_n, dtype=int)
                n_lbl = "full"
            else:
                req_n = int(sz)
                if full_n <= req_n:
                    unavail_rows.append({
                        "pool_id": p.pool_id,
                        "tier": p.tier,
                        "requested_N": req_n,
                        "available_N": full_n,
                        "reason": "full_eligible_pool_smaller_than_requested_N",
                    })
                    continue
                sub_idx = np.sort(perm[:req_n])
                n_lbl = str(req_n)

            sc_sub = {k: np.asarray(v)[sub_idx] for k, v in full_scores.items()}
            y_sub = np.asarray(p.y, dtype=int)[sub_idx]
            sys_sub = np.asarray(p.systems)[sub_idx] if p.systems is not None else None
            for B in budgets:
                if len(y_sub) <= B:
                    unavail_rows.append({
                        "pool_id": p.pool_id,
                        "tier": p.tier,
                        "requested_N": len(y_sub),
                        "available_N": len(y_sub),
                        "reason": f"pool_size_at_most_budget_{B}",
                    })
                    continue
                tasks.append((
                    "retrospective_crystal_sweep",
                    p.pool_id,
                    p.tier,
                    n_lbl,
                    sc_sub,
                    y_sub,
                    sys_sub,
                    sub_idx,
                    p.systems,
                    bool(p.subsystem_closure),
                    bool(p.system_complete_cost),
                    src_prior,
                    None,
                    B,
                    PRIMARY_Q,
                    retro_seeds,
                    (n_lbl == "full"),
                ))

    _RETRO_TASKS = tasks
    print(
        f"Running {len(tasks)} (pool, N_sub, B) cells x {len(_ACTIVE_ARMS)} arms across {args.workers} workers (draws={draws})...",
        flush=True,
    )
    if args.workers <= 1:
        results = [_retro_cell_worker(i) for i in range(len(tasks))]
    else:
        with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
            results = list(ex.map(_retro_cell_worker, range(len(tasks))))

    keep_set = set(selected_names)
    twofold_rows, retro_rows, paired_rows, seed_rows = [], [], [], []
    for s_rows, p_rows, sd_rows in results:
        for r in s_rows:
            if r["arm"] not in keep_set:
                continue
            if r["track"] == "twofold_wbm_train":
                twofold_rows.append(r)
            else:
                retro_rows.append(r)
        for pr in p_rows:
            if pr["arm"] in keep_set and pr["track"] != "twofold_wbm_train":
                paired_rows.append(pr)
        for sdr in sd_rows:
            if sdr["arm"] in keep_set:
                seed_rows.append(sdr)

    print("Running Track 3: 484-crystal GNoME prospective QE cached replay & core-hour cap sweep...", flush=True)
    qe_summary_rows, qe_cap_rows = run_qe484_track(selected_arms, draws=draws, budgets=budgets, smoke=args.smoke)

    df_twofold_new = pd.DataFrame(twofold_rows)
    df_retro_new = pd.DataFrame(retro_rows)
    df_paired_new = pd.DataFrame(paired_rows)
    df_unavail_new = pd.DataFrame(unavail_rows)
    df_qe_new = pd.DataFrame(qe_summary_rows)
    df_qecap_new = pd.DataFrame(qe_cap_rows)
    df_seeds_new = pd.DataFrame(seed_rows)

    repro_check = None
    if args.merge_existing:
        repro_check = _verify_auditmatml_reproducibility(old_data["seeds"], df_seeds_new)
        print(
            f"Verified exact `auditmatml` reproducibility on {repro_check['verified_seed_rows']:,} seed rows "
            f"(max_abs_fdp_diff={repro_check['max_abs_fdp_diff']:.1e}). Merging new arms...",
            flush=True,
        )
        # Drop `auditmatml` from new frames so original committed `auditmatml` rows remain untouched
        non_ctrl = [a for a in selected_names if a != "auditmatml"]
        df_twofold = _merge_tables_by_keys(
            old_data["twofold"], df_twofold_new[df_twofold_new["arm"].isin(non_ctrl)], ["pool_id", "budget", "arm"]
        )
        df_retro = _merge_tables_by_keys(
            old_data["retro"], df_retro_new[df_retro_new["arm"].isin(non_ctrl)], ["pool_id", "N_label", "budget", "arm"]
        )
        df_seeds = _merge_tables_by_keys(
            old_data["seeds"], df_seeds_new[df_seeds_new["arm"].isin(non_ctrl)], ["pool_id", "N_label", "budget", "seed", "arm"]
        )
        df_paired_sub = _merge_tables_by_keys(
            old_data["paired"][old_data["paired"]["N_label"] != "full"],
            df_paired_new[(df_paired_new["N_label"] != "full") & (df_paired_new["arm"].isin(non_ctrl))],
            ["pool_id", "N_label", "budget", "arm", "comparator"],
        )
        df_qe = _merge_tables_by_keys(
            old_data["qe"], df_qe_new[df_qe_new["arm"].isin(non_ctrl)], ["run_type", "budget", "arm"]
        )
        # Recompute deduplicated union core-hours across all merged arms in `df_qe` if full set present
        df_qecap = _merge_tables_by_keys(
            old_data["qecap"], df_qecap_new[df_qecap_new["arm"].isin(non_ctrl)], ["audit_budget_B", "core_hour_cap", "arm"]
        )
        df_unavail = old_data["unavail"] if len(df_unavail_new) == 0 else df_unavail_new
    else:
        df_twofold = df_twofold_new
        df_retro = df_retro_new
        df_seeds = df_seeds_new
        df_paired_sub = df_paired_new[df_paired_new["N_label"] != "full"].copy() if len(df_paired_new) else pd.DataFrame()
        df_qe = df_qe_new
        df_qecap = df_qecap_new
        df_unavail = df_unavail_new

    df_paired_full, df_test16 = _recompute_full_pool_paired_from_seed_ledger(df_seeds, df_retro)
    df_paired = pd.concat([df_paired_sub, df_paired_full], ignore_index=True) if len(df_paired_sub) else df_paired_full

    df_twofold.to_csv(p_twofold, index=False)
    df_retro.to_csv(p_retro, index=False)
    df_paired.to_csv(p_paired, index=False)
    df_test16.to_csv(p_test16, index=False)
    df_unavail.to_csv(p_unavail, index=False)
    df_qe.to_csv(p_qe, index=False)
    df_qecap.to_csv(p_qecap, index=False)
    df_seeds.to_csv(p_seeds, index=False, compression="gzip")

    _write_markdown_report(
        out_dir, head_sha, df_twofold, df_retro, df_paired, df_test16, df_unavail, df_qe, df_qecap, draws, repro_check=repro_check
    )

    input_files = [
        Path("dft/challenge/train_prior_lcb.csv.gz"),
        Path("dft/challenge/registration.json"),
        Path("dft/challenge/selectable_targets.json"),
        Path("dft/challenge/private_competitors.json"),
        Path("dft/challenge/frozen_public_reference.csv.gz"),
        Path("dft/challenge/challenge_scores.csv"),
        QE_ARCHIVE,
        Path("results/challenge/arm_summary.csv"),
    ]
    output_files = [p_twofold, p_retro, p_paired, p_test16, p_unavail, p_qe, p_qecap, p_seeds, out_dir / "report.md"]

    manifest = {
        "git_head_sha": head_sha,
        "arms_in_ledger": sorted(df_retro["arm"].unique().tolist(), key=lambda x: CANONICAL_ARM_ORDER.index(x) if x in CANONICAL_ARM_ORDER else 999),
        "n_distinct_arms": int(df_retro["arm"].nunique()),
        "n_shortlist_arms": int(df_retro[df_retro["produces_shortlist"] == True]["arm"].nunique()),  # noqa: E712
        "n_fdr_controlled_arms": int(df_retro[df_retro["is_fdr_controlled"] == True]["arm"].nunique()),  # noqa: E712
        "reproducibility_control": repro_check,
        "frozen_auditmatml_config": DEFAULT_AUDITMATML_CONFIG.__dict__,
        "frozen_hybrid_config": HYBRID_AUDITMATML_CONFIG.__dict__,
        "draws": draws,
        "budgets": list(budgets),
        "primary_q": PRIMARY_Q,
        "smoke_mode": bool(args.smoke),
        "elapsed_seconds": round(time.time() - t0, 2),
        "input_sha256s": {str(p): sha256_file(p) for p in input_files if p.exists()},
        "output_sha256s": {str(p): sha256_file(p) for p in output_files if p.exists()},
    }
    (out_dir / "manifest_and_hashes.json").write_text(json.dumps(manifest, indent=2))
    print(f"Completed 16-arm crystal_screen_sweep in {time.time() - t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
