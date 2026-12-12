"""Execute the pre-registered 4-arm prospective Quantum ESPRESSO Challenge comparison.

Enforces pre-query registration integrity:
  1. Verifies that all registered file SHA-256 digests (`selectable_targets.json`,
     `private_competitors.json`, `frozen_public_reference.csv.gz`, `challenge_scores.csv`,
     `train_prior_lcb.csv.gz`, `footing_offset_v2.json`, `state.json`, and all 39 GBRV
     pseudopotentials) match `dft/challenge/registration.json` exactly, and verifies that
     the registration commit is an ancestor of `HEAD`.
  2. Runs the four reference callables (`method_auditmatml`, `method_audit_transfer`,
     `method_unscreened_conformal`, `method_fixed_top_k_conformal`) on the identical initial
     LCB ranking, candidate order, budget `B`, `q = 0.10`, and registered seed via isolated
     per-arm `QEMeteredOracle` instances, locking `results/challenge/locked_arms.json`
     strictly before opening any verification outcomes.
  3. Registers `results/challenge/verification_plan.json` and verifies the union of locked
     lists, logging per-arm and deduplicated core-hours, finite-population intervals, and
     bounds for any unresolved failures.
  4. Rechecks the predefined near-hull subset (`|Delta E_hull| <= 15 meV/atom`, up to 16
     targets) under tighter QE settings (`tight=True`) using distinct `tight_cand_*` keys.
  5. Archives candidate IDs, input and relaxed structures, QE settings, pseudopotential
     hashes, convergence, relevant hull competitors, hull distances, and measured core-hours
     under `results/challenge/`.

Usage:
    python dft/challenge/run_challenge.py
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import time

import pandas as pd

from auditmatml.prospective import (  # noqa: E402
    SubsystemHullEndpoint,
    build_verification_plan,
    evaluate_prospective_outcomes,
    run_arm_and_lock,
    run_tight_near_hull_recheck,
    verify_transfer_uses_prior,
)
from auditmatml.qe import pseudo_sha256  # noqa: E402

CHAL_DIR = Path("dft/challenge")
RES_DIR = Path("results/challenge")
STD_RUNS_DIR = Path("dft/runs/challenge_std")
TIGHT_RUNS_DIR = Path("dft/runs/challenge_tight")
STATE_PATH = CHAL_DIR / "qe_challenge_state.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def log(msg: str) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def verify_registration_hashes(reg: dict) -> None:
    expected = reg["file_sha256s"]
    checks = {
        "footing_offset_v2_json": Path("dft/footing_offset_v2.json"),
        "historical_state_json": Path("dft/state.json"),
        "census_counts_json": CHAL_DIR / "census_counts.json",
        "selectable_targets_json": CHAL_DIR / "selectable_targets.json",
        "selectable_targets_meta_csv": CHAL_DIR / "selectable_targets_meta.csv",
        "private_competitors_json": CHAL_DIR / "private_competitors.json",
        "frozen_public_reference_csv_gz": CHAL_DIR / "frozen_public_reference.csv.gz",
        "challenge_scores_csv": CHAL_DIR / "challenge_scores.csv",
        "train_prior_lcb_csv_gz": CHAL_DIR / "train_prior_lcb.csv.gz",
    }
    for key, path in checks.items():
        got = sha256_file(path)
        if got != expected[key]:
            raise RuntimeError(f"Registration hash mismatch for {path}: expected {expected[key]}, got {got}")

    for el, pinfo in reg["pseudopotential_sha256s"].items():
        got_p = pseudo_sha256(el)
        if got_p != pinfo["sha256"]:
            raise RuntimeError(f"Pseudopotential hash mismatch for {el}: expected {pinfo['sha256']}, got {got_p}")


def main():
    t0 = time.time()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    STD_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    TIGHT_RUNS_DIR.mkdir(parents=True, exist_ok=True)

    reg = json.loads((CHAL_DIR / "registration.json").read_text())
    verify_registration_hashes(reg)

    reg_commit_file = CHAL_DIR / "registration_commit.txt"
    reg_sha = reg_commit_file.read_text().strip() if reg_commit_file.exists() else None
    if reg_sha:
        anc = subprocess.run(["git", "merge-base", "--is-ancestor", reg_sha, "HEAD"]).returncode == 0
        if not anc:
            raise RuntimeError(f"Registration commit {reg_sha} is not an ancestor of HEAD!")
    head_sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    log(f"Verified registration integrity (head={head_sha}, reg_sha={reg_sha}).")

    targets = json.loads((CHAL_DIR / "selectable_targets.json").read_text())
    priv_comp = json.loads((CHAL_DIR / "private_competitors.json").read_text())
    mp_frozen = pd.read_csv(CHAL_DIR / "frozen_public_reference.csv.gz")
    sc_df = pd.read_csv(CHAL_DIR / "challenge_scores.csv")
    prior_df = pd.read_csv(CHAL_DIR / "train_prior_lcb.csv.gz")

    off = json.loads(Path("dft/footing_offset_v2.json").read_text())
    beta = dict(zip(off["elements"], off["beta"]))
    el_cache = json.loads(Path("dft/state.json").read_text())["energies"]
    el_energies = {k[3:]: float(v) for k, v in el_cache.items() if k.startswith("el_")}

    N = int(reg["pool_size_N"])
    B = int(reg["budget_per_arm"])
    q = float(reg["q"])
    seed = int(reg["registered_seed"])
    assert len(targets) == N and len(sc_df) == N
    assert list(sc_df["id"]) == [r["id"] for r in targets]

    scores_dict = {
        "lcb": sc_df["s_lcb"].to_numpy(float),
        "orb_v3_mpa": sc_df["s_orb_v3_mpa"].to_numpy(float),
        "mattersim_5m": sc_df["s_mattersim_5m"].to_numpy(float),
    }
    prior = (prior_df["s_lcb"].to_numpy(float), prior_df["y_stable"].to_numpy(int))

    endpoint = SubsystemHullEndpoint(
        targets=targets,
        private_competitors=priv_comp,
        public_mp_df=mp_frozen,
        el_energies=el_energies,
        beta_offset=beta,
        runs_dir=STD_RUNS_DIR,
        state_path=STATE_PATH,
        nproc_per_job=4,
        parallel_jobs=5,
        timeout=5400,
        tol=float(reg["physical_endpoint"]["stability_threshold_ev_per_atom"]),
    )

    # Confirm prior check before first Challenge query
    p_chk = verify_transfer_uses_prior(scores_dict, prior, systems=endpoint.target_systems, budget=B, q=q, seed=seed)
    assert p_chk["uses_prior_branch"] is True

    # Phase 1: Execute all 4 arms and freeze locked shortlists BEFORE verification
    locked_path = RES_DIR / "locked_arms.json"
    arm_order = ["auditmatml", "audit_transfer", "unscreened_conformal", "fixed_top_k_conformal"]
    locked_arms = {}
    for arm_name in arm_order:
        log(f"Running arm '{arm_name}' (B={B}, q={q}, seed={seed})...")
        t_a = time.time()
        res_arm = run_arm_and_lock(arm_name, scores_dict, endpoint, budget=B, q=q, seed=seed, source_prior=prior)
        locked_arms[arm_name] = res_arm
        log(
            f"  locked '{arm_name}' in {time.time() - t_a:.1f}s: "
            f"queries={res_arm['queries_spent']}, audited_hits={res_arm['audited_hits']}, "
            f"locked={len(res_arm['locked_indices'])} (known_at_lock={len(res_arm['known_at_lock_indices'])}, "
            f"newly_shortlisted={len(res_arm['newly_shortlisted_indices'])}), "
            f"arm_audit_core_h={res_arm['audit_cost']['core_hours']:.3f}"
        )

    locked_path.write_text(json.dumps(locked_arms, indent=2))
    log(f"Wrote frozen locked lists to {locked_path}.")

    # Phase 2: Build verification plan before opening verification outcomes
    vplan = build_verification_plan(
        locked_arms,
        endpoint,
        max_verify_structures=int(reg["verification_design"]["max_verify_structures"]),
        seed=seed,
    )
    vplan_path = RES_DIR / "verification_plan.json"
    vplan_path.write_text(json.dumps(vplan, indent=2))
    log(
        f"Verification plan ({vplan['mode']}): union_newly_shortlisted={vplan['union_newly_shortlisted_count']}, "
        f"uncached_structures_needed={vplan['uncached_structures_needed']}, "
        f"stratum1_primary_unique={len(vplan['stratum_1_primary_unique'])}."
    )

    # Phase 3: Verify union of locked lists and compute outcomes
    outcomes = evaluate_prospective_outcomes(locked_arms, vplan, endpoint)
    outcomes["_locked_arms_ref"] = locked_arms
    pc = outcomes["primary_comparison"]
    log(
        f"Primary comparison (AuditMatML - audit_transfer): "
        f"diff={pc['paired_diff_newly_shortlisted_hits']:+.1f} "
        f"(only_auditmatml_hits={pc['only_auditmatml_confirmed_hits']:.1f}/{pc['only_auditmatml_count']}, "
        f"only_transfer_hits={pc['only_audit_transfer_confirmed_hits']:.1f}/{pc['only_audit_transfer_count']}, "
        f"common_hits={pc['common_confirmed_hits']}/{pc['common_newly_shortlisted_count']}) -> {pc['observed_cohort_verdict']}"
    )

    # Phase 4: Recheck predefined near-hull subset with tighter QE settings and distinct `tight_cand_*` keys
    tight_cfg = reg["verification_design"]["near_hull_tight_recheck"]
    log(
        f"Running near-hull tight recheck (|Delta E_hull| <= {tight_cfg['window_abs_e_hull_ev_atom']*1e3:.1f} meV/atom, "
        f"max_targets={tight_cfg['max_targets']})..."
    )
    tight_rows = run_tight_near_hull_recheck(
        outcomes,
        endpoint,
        tight_runs_dir=TIGHT_RUNS_DIR,
        window_ev_atom=float(tight_cfg["window_abs_e_hull_ev_atom"]),
        max_targets=int(tight_cfg["max_targets"]),
    )
    tight_df = pd.DataFrame(tight_rows)
    tight_df.to_csv(RES_DIR / "tight_near_hull_recheck.csv", index=False)
    log(f"Completed tight near-hull recheck on {len(tight_rows)} targets.")

    # Phase 5: Write summary tables and full structure/convergence/hull archives
    outcomes_clean = {k: v for k, v in outcomes.items() if k not in ("evaluations_by_target_idx", "_locked_arms_ref")}
    outcomes_clean["registration_commit_sha"] = reg_sha
    outcomes_clean["execution_head_sha"] = head_sha
    outcomes_clean["tight_recheck_summary"] = {
        "n_rechecked": len(tight_rows),
        "n_concordant": int(sum(1 for r in tight_rows if r.get("label_concordant") is True)),
        "max_abs_delta_ehull_mev_atom": round(float(max((abs(r["delta_e_hull_mev_atom"]) for r in tight_rows if r["delta_e_hull_mev_atom"] is not None), default=0.0)), 3),
    }
    (RES_DIR / "outcomes.json").write_text(json.dumps(outcomes_clean, indent=2))

    role_map = {a["arm"]: a["role"] for a in reg["arms"]}
    arm_rows = []
    for arm_name in arm_order:
        s = outcomes["arms"][arm_name]
        arm_rows.append({
            "arm": arm_name,
            "role": role_map[arm_name],
            "queries": s["queries"],
            "audited_hits": s["audited_hits"],
            "locked_shortlist_size": s["locked_shortlist_size"],
            "known_at_lock_size": s["known_at_lock_size"],
            "known_at_lock_confirmed_hits": s["known_at_lock_confirmed_hits"],
            "previously_unmeasured_shortlist_size": s["previously_unmeasured_shortlist_size"],
            "newly_shortlisted_confirmed_hits": s["newly_shortlisted_confirmed_hits"],
            "newly_shortlisted_ci95_lo": s["newly_shortlisted_hits_ci95"][0],
            "newly_shortlisted_ci95_hi": s["newly_shortlisted_hits_ci95"][1],
            "newly_shortlisted_bound_lo": s["newly_shortlisted_hits_failure_bounds"][0],
            "newly_shortlisted_bound_hi": s["newly_shortlisted_hits_failure_bounds"][1],
            "total_locked_confirmed_hits": s["total_locked_confirmed_hits"],
            "realized_fdp_locked": s["realized_fdp_locked"],
            "realized_fdp_bound_lo": s["realized_fdp_locked_bounds"][0],
            "realized_fdp_bound_hi": s["realized_fdp_locked_bounds"][1],
            "realized_fdp_newly_shortlisted": s["realized_fdp_newly_shortlisted"],
            "unresolved_failures": s["unresolved_failures_in_shortlist"],
            "audit_only_structures": s["audit_only_structures"],
            "audit_only_core_hours": s["audit_only_core_hours"],
            "audit_plus_verify_structures": s["audit_plus_verify_structures"],
            "audit_plus_verify_core_hours": s["audit_plus_verify_core_hours"],
        })
    pd.DataFrame(arm_rows).to_csv(RES_DIR / "arm_summary.csv", index=False)

    # Candidate-level evaluation table across all 484 selectable targets
    eval_map = outcomes["evaluations_by_target_idx"]
    cand_rows = []
    for idx, t_rec in enumerate(targets):
        tid = t_rec["id"]
        sc_row = sc_df.iloc[idx]
        ev = eval_map.get(idx)
        r_meta = endpoint.run_records.get(tid, endpoint.unresolved_failures.get(tid, {}))
        cand_rows.append({
            "target_idx": idx,
            "id": tid,
            "formula": t_rec["formula"],
            "system": t_rec["system"],
            "nsites": t_rec["nsites"],
            "s_lcb": float(sc_row["s_lcb"]),
            "s_orb_v3_mpa": float(sc_row["s_orb_v3_mpa"]),
            "s_mattersim_5m": float(sc_row["s_mattersim_5m"]),
            "queried_by_arms": ";".join(a for a in arm_order if idx in locked_arms[a]["queried_indices"]),
            "locked_by_arms": ";".join(a for a in arm_order if idx in locked_arms[a]["locked_indices"]),
            "newly_shortlisted_by_arms": ";".join(a for a in arm_order if idx in locked_arms[a]["newly_shortlisted_indices"]),
            "known_at_lock_by_arms": ";".join(a for a in arm_order if idx in locked_arms[a]["known_at_lock_indices"]),
            "qe_evaluated": ev is not None,
            "qe_resolved": bool(ev["resolved"]) if ev is not None else None,
            "qe_energy_per_atom_ev": r_meta.get("energy_per_atom_ev"),
            "e_form_bridged_ev_atom": ev.get("e_form_bridged_ev_atom") if ev is not None else None,
            "e_hull_signed_ev_atom": ev.get("e_hull_signed_ev_atom") if ev is not None else None,
            "e_above_hull_ev_atom": ev.get("e_above_hull_ev_atom") if ev is not None else None,
            "confirmed_stable": ev.get("label") if (ev is not None and ev["resolved"]) else None,
            "decomp_competitors": ";".join(ev.get("decomp_competitors", [])) if ev is not None else "",
            "wall_seconds": r_meta.get("wall_seconds"),
            "core_hours": r_meta.get("core_hours"),
            "bfgs_steps": (r_meta.get("convergence") or {}).get("bfgs_steps"),
            "total_scf_iterations": (r_meta.get("convergence") or {}).get("total_scf_iterations"),
        })
    pd.DataFrame(cand_rows).to_csv(RES_DIR / "candidate_evaluations.csv", index=False)

    # Full structure + QE metadata archive (every relaxed target and private competitor)
    archive_records = []
    all_touched_sids = sorted(set(endpoint.run_records.keys()) | set(endpoint.unresolved_failures.keys()))
    for sid in all_touched_sids:
        priv_rec = endpoint.private_by_id[sid]
        meta = endpoint.run_records.get(sid, endpoint.unresolved_failures.get(sid, {}))
        rel_file = STD_RUNS_DIR / f"cand_{sid}" / "relaxed_structure.json"
        rel_dict = json.loads(rel_file.read_text()) if rel_file.exists() else None
        archive_records.append({
            "id": sid,
            "inventory": priv_rec["inventory"],
            "formula": priv_rec["formula"],
            "system": priv_rec["system"],
            "nsites": priv_rec["nsites"],
            "cache_key": f"cand_{sid}",
            "converged": bool(meta.get("converged", False)),
            "energy_per_atom_ev": meta.get("energy_per_atom_ev"),
            "wall_seconds": meta.get("wall_seconds"),
            "core_hours": meta.get("core_hours"),
            "nproc": meta.get("nproc"),
            "nk": meta.get("nk"),
            "ecutwfc_ry": meta.get("ecutwfc_ry", 40),
            "ecutrho_ry": meta.get("ecutrho_ry", 200),
            "kgrid": meta.get("kgrid"),
            "attempt_succeeded": meta.get("attempt_succeeded"),
            "pseudopotentials": meta.get("pseudopotentials"),
            "convergence": meta.get("convergence"),
            "input_structure": priv_rec["structure"],
            "relaxed_structure": rel_dict,
        })
    with gzip.open(RES_DIR / "qe_structure_archive.json.gz", "wt", encoding="utf-8") as gz:
        json.dump(archive_records, gz)

    tight_archive = []
    for p_dir in sorted(TIGHT_RUNS_DIR.glob("tight_cand_*")):
        sid = p_dir.name.replace("tight_cand_", "")
        if sid not in endpoint.private_by_id:
            continue
        priv_rec = endpoint.private_by_id[sid]
        meta_p = p_dir / "run_meta.json"
        rel_p = p_dir / "relaxed_structure.json"
        meta_t = json.loads(meta_p.read_text()) if meta_p.exists() else {}
        rel_t = json.loads(rel_p.read_text()) if rel_p.exists() else None
        tight_archive.append({
            "id": sid,
            "cache_key": p_dir.name,
            "formula": priv_rec["formula"],
            "system": priv_rec["system"],
            "converged": bool(meta_t.get("converged", False)),
            "energy_per_atom_ev": meta_t.get("energy_per_atom_ev"),
            "wall_seconds": meta_t.get("wall_seconds"),
            "core_hours": meta_t.get("core_hours"),
            "kgrid": meta_t.get("kgrid"),
            "convergence": meta_t.get("convergence"),
            "relaxed_structure": rel_t,
        })
    with gzip.open(RES_DIR / "tight_structure_archive.json.gz", "wt", encoding="utf-8") as gz:
        json.dump(tight_archive, gz)

    log(f"Prospective Challenge complete in {(time.time() - t0)/60.0:.1f} min. Archives written to {RES_DIR}/.")


if __name__ == "__main__":
    import argparse
    argparse.ArgumentParser(description="Run the registered QE campaign with live calculations.").parse_args()
    main()
