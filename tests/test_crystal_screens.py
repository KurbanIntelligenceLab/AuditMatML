import csv
import gzip
import hashlib
import itertools
from pathlib import Path

import numpy as np
import pytest

from auditmatml.crystal_screens import (
    band_laws,
    cutoff,
    exact_risk,
    independent_point_risk_pmf,
    independent_two_band_point_risk,
    learn_two_band_policy,
    max_two_band_risk_chunked,
    method_auditmatml_hybrid,
    method_direct_score_to_dft,
    method_robust_two_band,
    method_sequential_greedy,
    method_tuned_single_screen,
    method_two_band_screen,
    nested_outcome_blind_indices,
    safe_thresholds,
    two_band_risk,
)
from auditmatml.harness import (
    MeteredOracle,
)


def test_single_band_hypergeom_matches_brute_force_enumeration():
    q = 0.10
    for k in range(3, 12):
        for n in range(1, k):
            samples = list(itertools.combinations(range(k), n))
            t_star = cutoff(k, n, q)
            for bad in range(k + 1):
                x = np.array([sum(i < bad for i in s) for s in samples])
                for t in range(-1, n + 1):
                    by_enum = float(np.mean((x <= t) * (bad - x) / float(k - n)))
                    analytic = exact_risk(k, n, t, bad)
                    by_pmf = independent_point_risk_pmf(k, n, t, bad)
                    assert abs(by_enum - analytic) < 1e-12
                    assert abs(by_enum - by_pmf) < 1e-12
                assert exact_risk(k, n, t_star, bad) <= q + 1e-12


def test_two_band_risk_matches_joint_enumeration_and_chunked_check():
    for k1, k2, n1, n2 in ((5, 6, 2, 3), (6, 5, 4, 2)):
        w = (k2 - n2) / float(k1 + k2 - n1 - n2)
        p1, r1 = band_laws(k1, n1)
        p2, r2 = band_laws(k2, n2)
        for d1, d2 in itertools.product(range(k1 + 1), range(k2 + 1)):
            c1 = np.array([sum(i < d1 for i in sub) for sub in itertools.combinations(range(k1), n1)])
            c2 = np.array([sum(i < d2 for i in sub) for sub in itertools.combinations(range(k2), n2)])
            x1, x2 = np.meshgrid(c1, c2, indexing="ij")
            for a, b in itertools.product(range(n1 + 1), range(n2 + 1)):
                fdp_mat = np.where(
                    x2 <= b,
                    (d1 + d2 - x1 - x2) / float(k1 + k2 - n1 - n2),
                    (d1 - x1) / float(k1 - n1),
                )
                direct = float(np.mean(np.where(x1 <= a, fdp_mat, 0.0)))
                analytic = float(two_band_risk(p1[a], r1[a], p2[b], r2[b], w)[d1, d2])
                indep = independent_two_band_point_risk(k1, k2, n1, n2, a, b, d1, d2)
                assert abs(direct - analytic) < 1e-12
                assert abs(direct - indep) < 1e-12

        for a in range(n1 + 1):
            for b in range(n2 + 1):
                dense_max = float(two_band_risk(p1[a], r1[a], p2[b], r2[b], w).max())
                chunk_max, d1_s, d2_s = max_two_band_risk_chunked(p1[a], r1[a], p2[b], r2[b], w, chunk_size=2)
                assert abs(dense_max - chunk_max) < 1e-14
                assert abs(dense_max - independent_two_band_point_risk(k1, k2, n1, n2, a, b, d1_s, d2_s)) < 1e-12

        for a, b in safe_thresholds(k1, k2, n1, n2, q=0.10):
            assert float(two_band_risk(p1[a], r1[a], p2[b], r2[b], w).max()) <= 0.10 + 1e-13


def test_minimum_budget_infeasible_fallback_and_ties_and_hidden_outcome_invariance():
    rng = np.random.default_rng(42)
    train_s = rng.normal(size=400)
    train_y = (train_s + rng.normal(0, 0.5, size=400) > 0.8).astype(int)

    # At n = 4, splitting into (2, 2) leaves n1 <= 3 where even a=0 exceeds 10% risk -> must cleanly fall back!
    design_b4 = learn_two_band_policy(train_s, train_y, target_n=120, n=4, q=0.10)
    assert design_b4.fallback_to_single is True
    assert design_b4.single_width > 4

    # Design learned on Train is 100% invariant to hidden target outcomes (all-zero, all-one, random)
    target_s = np.repeat(np.linspace(2.0, -2.0, 30), 4)  # heavy ties across 120 units
    y_all_zero = np.zeros(120, dtype=int)
    y_all_one = np.ones(120, dtype=int)
    ctx = {"primary_predictor": "lcb", "lcb_predictor": "lcb", "source_prior": (train_s, train_y)}

    for fn in (method_tuned_single_screen, method_two_band_screen, method_robust_two_band):
        for B in (4, 10, 25):
            log_z, log_o = [], []
            ora_z = MeteredOracle(y_all_zero, budget=B)
            ora_o = MeteredOracle(y_all_one, budget=B)
            sel_z = fn({"lcb": target_s}, ora_z, 0.10, 99, {**ctx, "policy_log": log_z})
            sel_o = fn({"lcb": target_s}, ora_o, 0.10, 99, {**ctx, "policy_log": log_o})
            # Exact budget spent, disjoint audited & shortlisted IDs, identical queried set (non-adaptive to target y!)
            assert ora_z.spent == B and ora_o.spent == B
            assert np.array_equal(ora_z.queried_indices, ora_o.queried_indices)
            assert len(np.intersect1d(sel_z, ora_z.queried_indices)) == 0
            assert len(np.intersect1d(sel_o, ora_o.queried_indices)) == 0
            if log_z:
                assert log_z[0] == log_o[0]
            # On all-zero pool at B=10 or B=25, average FDP over 200 draws must be <= 0.10 + Monte Carlo SE
            if B in (10, 25):
                fdps = []
                for sd in range(200):
                    ora = MeteredOracle(y_all_zero, budget=B)
                    s_out = fn({"lcb": target_s}, ora, 0.10, sd, ctx)
                    assert len(np.intersect1d(s_out, ora.queried_indices)) == 0
                    fdps.append(1.0 if len(s_out) > 0 else 0.0)
                assert float(np.mean(fdps)) <= 0.10 + 2.5 * np.std(fdps) / np.sqrt(200)


def test_direct_and_sequential_greedy_and_nested_slicing():
    rng = np.random.default_rng(11)
    N = 1200
    systems = np.array([f"Sys-{i // 3}" for i in range(N)])
    s_lcb = rng.normal(size=N)
    s_aux = s_lcb + rng.normal(0, 0.4, size=N)
    y = (s_aux > 1.0).astype(int)
    scores = {"lcb": s_lcb, "aux": s_aux}
    ctx = {"primary_predictor": "lcb", "lcb_predictor": "lcb"}

    ora_dir = MeteredOracle(y, budget=25)
    sel_dir = method_direct_score_to_dft(scores, ora_dir, 0.10, 0, ctx)
    assert len(sel_dir) == 0 and ora_dir.spent == 25
    assert set(ora_dir.queried_indices) == set(np.argsort(-s_lcb, kind="stable")[:25])

    # One-class behavior (all zeros) stays well-defined and spends exact budget
    ora_seq0 = MeteredOracle(np.zeros(N, dtype=int), budget=25)
    sel_seq0 = method_sequential_greedy(scores, ora_seq0, 0.10, 0, ctx)
    assert len(sel_seq0) == 0 and ora_seq0.spent == 25

    ora_seq = MeteredOracle(y, budget=25)
    sel_seq = method_sequential_greedy(scores, ora_seq, 0.10, 0, ctx)
    assert len(sel_seq) == 0 and ora_seq.spent == 25

    # Outcome-blind nested slicing preserves nesting and ignores y
    p1 = nested_outcome_blind_indices(N, systems=systems)
    assert len(p1) == N and len(set(p1)) == N
    assert set(p1[:500]).issubset(set(p1[:1000]))


def test_reproduce_two_fold_wbm_reference():
    """Verify exact SHA-256 and reproduce the 2-fold WBM numbers on train_prior_lcb.csv.gz."""
    csv_path = Path("dft/challenge/train_prior_lcb.csv.gz")
    if not csv_path.exists():
        pytest.skip("train_prior_lcb.csv.gz not present")
    digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    assert digest == "5a20c27f31a25aff76843bbb83071a7408c7aa34d24df487f484bf384c61c403"

    with gzip.open(csv_path, "rt") as f:
        rows = list(csv.DictReader(f))
    systems = np.array([r["system"] for r in rows])
    fold = np.array([hashlib.sha256(s.encode()).digest()[0] % 2 for s in systems])
    scores = {
        key: np.array([float(r[col]) for r in rows])
        for key, col in [("lcb", "s_lcb"), ("orb_v3_mpa", "s_orb_v3"), ("mattersim_5m", "s_mattersim_5m")]
    }
    labels = np.array([int(r["y_stable"]) for r in rows])
    assert int((fold == 0).sum()) == 1902 and int((fold == 1).sum()) == 2023

    # Check exact two-band & tuned-single policies on both folds and verify 64-seed quick agreement
    fold_recalls_25 = {"two_band": [], "tuned_single": []}
    for f_id in (0, 1):
        tgt = fold == f_id
        y_t, y_tr = labels[tgt], labels[~tgt]
        ds = {k: v[tgt] for k, v in scores.items()}
        s_tr = scores["lcb"][~tgt]
        ctx = {"primary_predictor": "lcb", "lcb_predictor": "lcb", "systems": systems[tgt], "source_prior": (s_tr, y_tr)}
        pol25 = learn_two_band_policy(s_tr, y_tr, len(y_t), 25, 0.10)
        pol50 = learn_two_band_policy(s_tr, y_tr, len(y_t), 50, 0.10)
        assert 0.089 <= pol25.worst_case_fdr <= 0.095
        assert 0.089 <= pol50.worst_case_fdr <= 0.095

        for arm_name, fn in (("two_band", method_two_band_screen), ("tuned_single", method_tuned_single_screen)):
            hits = []
            for sd in range(8000, 8060):
                ora = MeteredOracle(y_t, budget=25)
                idx = fn(ds, ora, 0.10, sd, ctx)
                hits.append(int(y_t[idx].sum()))
            fold_recalls_25[arm_name].append(100.0 * np.mean(hits) / float(y_t.sum()))

    assert 37.0 <= np.mean(fold_recalls_25["two_band"]) <= 42.5
    assert 34.5 <= np.mean(fold_recalls_25["tuned_single"]) <= 39.5


def test_auditmatml_hybrid_budget_disjointness_and_all_null_fdr():
    rng = np.random.default_rng(71)
    train_s = rng.normal(size=500)
    train_y = (train_s > 0.9).astype(int)
    N = 600
    s_tgt = {"lcb": rng.normal(size=N), "m2": rng.normal(size=N)}
    y_null = np.zeros(N, dtype=int)
    ctx = {"primary_predictor": "lcb", "lcb_predictor": "lcb", "source_prior": (train_s, train_y)}

    for B in (10, 25, 50, 100):
        fdps = []
        for sd in range(150):
            ora = MeteredOracle(y_null, budget=B)
            sel = method_auditmatml_hybrid(s_tgt, ora, 0.10, sd, ctx)
            assert ora.spent <= B
            assert len(np.intersect1d(sel, ora.queried_indices)) == 0
            fdps.append(1.0 if len(sel) > 0 else 0.0)
        assert float(np.mean(fdps)) <= 0.10 + 2.5 * np.std(fdps) / np.sqrt(150)


def test_sweep_driver_16_arm_registry_and_cli_selector():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "crystal_screen_sweep", Path("experiments/applications/crystal_screen_sweep.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ALL_ARMS, parse_selected_arms = mod.ALL_ARMS, mod.parse_selected_arms

    assert len(ALL_ARMS) == 16
    assert sum(1 for a in ALL_ARMS if a[2]) == 14  # 14 shortlist-producing arms
    assert sum(1 for a in ALL_ARMS if a[2] and a[3]) == 10  # 10 target-pool FDR-controlled shortlist arms
    assert sum(1 for a in ALL_ARMS if not a[2]) == 2  # 2 direct verification policies

    sub = parse_selected_arms("tilted_wcs,neyman_wcs,source_conformal,auditmatml")
    assert [x[0] for x in sub] == ["tilted_wcs", "neyman_wcs", "source_conformal", "auditmatml"]
    with pytest.raises(ValueError):
        parse_selected_arms("nonexistent_arm")


