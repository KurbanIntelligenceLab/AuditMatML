"""Functional tests for AuditBench whole-cluster splits, QE holdout firewall,
QE convergence parser, Round-4 pre-QE filters, MeteredOracle, and LadderGuard."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from auditmatml.harness import (
    ALL_REGISTERED_METHODS,
    BENCHMARK_METHODS,
    BudgetExceededError,
    CommitmentMismatchError,
    LadderGuard,
    MeteredOracle,
    SubmissionCapExceededError,
    compute_label_commitment_sha256,
    evaluate_method_draw,
    evaluate_method_isolated,
    evaluate_model_predictions,
    hierarchical_bootstrap_ci,
    paired_cluster_test,
    paired_stratified_domain_test,
    stratified_domain_bootstrap_ci,
    summarise_method_draws,
)
from auditmatml.multifidelity import simulate_adaptive, simulate_nested
from auditmatml.selection import extract_screen_feature_matrix, pu_logit_sym_optcs
from auditmatml.qe import RY, parse_final_energy, pw_input
from auditmatml.splits import (
    ALL_26_WBM_MODELS,
    CORE_DOMAINS,
    EXTENSION_DOMAINS,
    POOL_RULES,
    BenchmarkPool,
    LeakageCard,
    build_blind_qe_manifest_entries,
    build_blind_qe_manifest_entry,
    crystal_cation_cluster,
    export_croissant_metadata,
    load_all_benchmark_splits,
    qe_holdout_systems,
    sequence_kmer_clusters,
    verify_benchmark_invariants,
    verify_zero_cluster_leakage,
)


def test_qe_parse_final_energy_strict_convergence():
    scf_ok = """
     iteration #  8     ecut=    40.00 Ry     beta= 0.40
!    total energy              =    -112.50000000 Ry
     JOB DONE.
    """
    assert np.isclose(parse_final_energy(scf_ok), -112.5 * RY)

    vcrelax_ok = """
     number of bfgs steps    =  14
!    total energy              =    -210.10000000 Ry
     End of BFGS Geometry Optimization
     Final energy =    -210.12500000 Ry
!    total energy              =    -210.12500000 Ry
     JOB DONE.
    """
    assert np.isclose(parse_final_energy(vcrelax_ok), -210.125 * RY)

    vcrelax_unconverged = """
     number of bfgs steps    =  60
!    total energy              =    -210.05000000 Ry
     The maximum number of steps has been reached.
     JOB DONE.
    """
    with pytest.raises(RuntimeError, match="BFGS"):
        parse_final_energy(vcrelax_unconverged)

    crashed_mpi = "!    total energy              =    -210.05000000 Ry\n"
    with pytest.raises(RuntimeError, match="JOB DONE"):
        parse_final_energy(crashed_mpi)

    scf_unconverged = """
     convergence NOT achieved after 200 iterations: stopping
!    total energy              =    -210.05000000 Ry
     JOB DONE.
    """
    with pytest.raises(RuntimeError, match="SCF"):
        parse_final_energy(scf_unconverged)


def test_qe_pw_input_nstep_raised(monkeypatch, tmp_path):
    from pymatgen.core import Lattice, Structure
    import auditmatml.qe as qe_mod

    (tmp_path / "si_pbe_v1.UPF").write_text("UPF")
    monkeypatch.setattr(qe_mod, "PSEUDO_DIR", tmp_path)
    st = Structure(Lattice.cubic(5.43), ["Si", "Si"], [[0, 0, 0], [0.25, 0.25, 0.25]])
    inp_std = pw_input(st, "x")
    inp_tight = pw_input(st, "x", tight=True)
    assert "nstep=60" in inp_std
    assert "nstep=80" in inp_tight


def test_round4_pre_qe_filter_and_lcb_scores():
    from auditmatml.designs import compute_pool_lcb_scores
    from auditmatml.footing import filter_mp2020_compatible

    recs = json.load(open("dft/pool4.json"))
    kept, dropped = filter_mp2020_compatible(recs)
    assert len(recs) == 1101
    assert set(dropped) == {"gnome-2c5de9258f", "gnome-4bc2017664", "gnome-9d2168d9ac"}
    assert len(kept) == 1098

    pool_df = pd.DataFrame(kept).set_index("id")
    sc_df = pd.read_csv("dft/pool4_scores.csv", index_col="id")
    scores = compute_pool_lcb_scores(pool_df, sc_df)
    assert scores.shape == (1098,)
    assert np.isfinite(scores).all()
    assert np.ptp(scores) > 0.05


def test_qe_holdout_firewall_and_cluster_leakage_detector():
    hold = qe_holdout_systems()
    assert len(hold) >= 1475
    assert crystal_cation_cluster("Ba-F-O-Ti") == crystal_cation_cluster("Ba-O-Ti")

    # Sequence homology clustering groups mutated variants of the same protein together
    wt = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAAVRESVPSLL"
    mut = wt[:40] + "W" + wt[41:120] + "A" + wt[121:]
    unrel = "ACDEFGHIKLMNPQRSTVWY" * 15
    c = sequence_kmer_clusters([wt, mut, unrel], k=5, jaccard_threshold=0.08)
    assert c[0] == c[1]
    assert c[0] != c[2]

    card = LeakageCard("p", "prot", "Val-ID", "fam", "none", "PLM", "none", 0, False, True, "run_once")
    p1 = BenchmarkPool("p1", "prot", "Val-ID", {"m": np.ones(5)}, "m", None, np.ones(5, int), None, None, np.array(["C1"] * 5), False, card)
    p2 = BenchmarkPool("p2", "prot", "Test-ID", {"m": np.ones(5)}, "m", None, np.ones(5, int), None, None, np.array(["C1"] * 5), False, card)
    overlaps = verify_zero_cluster_leakage([p1, p2])
    assert "prot:Test-ID&Val-ID" in overlaps


def test_metered_oracle_isolation_budget_and_optcs_null_swap_invariance():
    rng = np.random.default_rng(42)
    N = 900
    s1 = rng.normal(size=N)
    s2 = s1 + 0.35 * rng.normal(size=N)
    s3 = rng.normal(size=N)
    y = (rng.uniform(size=N) < (1.0 / (1.0 + np.exp(-1.8 * (s1 - 0.5))))).astype(int)

    oracle = MeteredOracle(y, budget=60)
    assert "y" not in oracle.__dict__
    assert "_y" not in oracle.__dict__
    lbl = oracle.query([0, 1, 2, 2])
    assert len(lbl) == 4
    assert oracle.spent == 3
    with pytest.raises(BudgetExceededError):
        oracle.query(np.arange(3, 70))

    # Disjointness check: returning an audited index inside unaudited shortlist must raise ValueError
    def cheating_method(sc, ora, q, sd, ctx):
        ora.query([0, 1, 2])
        return np.array([1, 5])

    with pytest.raises(ValueError, match="already-audited"):
        evaluate_method_draw(cheating_method, {"m": s1}, y, 20, 0.10, 0, "m")

    # Exact null-swap invariance of PU-Logit SymOptCS: swapping any true null between
    # C_0 and T_0 leaves C_1 and U_0 = S \ C_1 identical, hence bit-identical scores!
    pool = np.arange(180)
    sc_dict = {"m1": s1, "m2": s2, "m3": s3, "gfn2_xtb": y.astype(float)}
    X_scr = extract_screen_feature_matrix(sc_dict, pool, s1[pool])
    assert X_scr is not None and X_scr.shape == (180, 6)  # gfn2_xtb strictly excluded!
    d = np.zeros(180, dtype=bool)
    d[:35] = True
    c0_pos = int(np.nonzero(d & (y[pool] == 0))[0][0])
    t0_pos = int(np.nonzero((~d) & (y[pool] == 0))[0][0])
    d_swapped = d.copy()
    d_swapped[c0_pos] = False
    d_swapped[t0_pos] = True
    s_orig = pu_logit_sym_optcs(s1[pool], X_scr, d, y[pool][d])
    s_swap = pu_logit_sym_optcs(s1[pool], X_scr, d_swapped, y[pool][d_swapped])
    assert np.allclose(s_orig, s_swap, atol=1e-12)


def test_ladder_guard_and_hierarchical_bootstrap():
    guard = LadderGuard(target_q=0.10, max_submissions=3, step_mult=2.0)
    rng = np.random.default_rng(7)
    base_rec = rng.normal(0.30, 0.02, size=200)
    valid_fdp = rng.uniform(0.04, 0.11, size=200)
    invalid_fdp = rng.uniform(0.18, 0.30, size=200)

    # Invalid FDR submission cannot claim leader
    r1 = guard.submit("teamA", "plug_in", base_rec + 0.15, invalid_fdp)
    assert not r1.fdr_valid
    assert not r1.updated_leader

    # First valid submission sets leader
    r2 = guard.submit("teamA", "unscreened", base_rec, valid_fdp)
    assert r2.fdr_valid and r2.updated_leader

    # Tiny noise improvement (< 2 SE) does not update public leader
    r3 = guard.submit("teamA", "tweaked", base_rec + 0.0001 * rng.normal(size=200), valid_fdp)
    assert r3.fdr_valid and not r3.updated_leader

    with pytest.raises(SubmissionCapExceededError):
        guard.submit("teamA", "fourth_try", base_rec + 0.10, valid_fdp)

    # Strong valid improvement from another team updates leader
    r_win = guard.submit("teamB", "audit_dft_lcb", base_rec + 0.08, valid_fdp)
    assert r_win.fdr_valid and r_win.updated_leader
    assert r_win.public_recall > r2.public_recall

    mat_a = rng.normal(0.45, 0.05, size=(15, 50))
    mat_b = mat_a - 0.06
    pt, lo, hi = hierarchical_bootstrap_ci(mat_a, n_boot=500, seed=1)
    assert lo < pt < hi
    cmp = paired_cluster_test(mat_a, mat_b, n_boot=500, seed=1)
    assert cmp["mean_diff"] > 0.04
    assert cmp["ci_low"] > 0.0
    assert cmp["p_value"] < 0.01


def test_all_valid_methods_control_fdr_under_shift():
    rng = np.random.default_rng(123)
    N = 1200
    # Target pool has strong OOD shift relative to source pool
    s_src = rng.normal(0.5, 1.0, size=1500)
    y_src = (rng.uniform(size=1500) < 1.0 / (1.0 + np.exp(-2.0 * s_src))).astype(int)

    s1 = rng.normal(0.0, 1.0, size=N)
    # Inject OOD mirage decoys where s1 is high but s2 disagrees
    mirage = np.arange(45)
    s1[mirage] = 2.8
    s2 = s1 + 0.25 * rng.normal(size=N)
    s2[mirage] = -1.5
    prob = 1.0 / (1.0 + np.exp(-2.2 * (s1 - 0.9)))
    prob[mirage] = 0.0
    y = (rng.uniform(size=N) < prob).astype(int)
    from auditmatml.designs import lcb_score
    scores = {
        "m": s1,
        "m2": s2,
        "lcb": lcb_score(np.column_stack([s1, s2]), lam=1.0, winsor_min=False),
    }

    valid_names = (
        "unscreened_conformal",
        "fixed_top_k_conformal",
        "tilted_wcs",
        "neyman_wcs",
        "audit_transfer",
        "auditmatml_single_model",
        "auditmatml_no_rerank",
        "auditmatml",
    )
    for mname in valid_names:
        fn = ALL_REGISTERED_METHODS[mname][1]
        fdps = np.array([
            evaluate_method_draw(fn, scores, y, 80, 0.10, sd, "m", "lcb", source_prior=(s_src, y_src))["fdp"]
            for sd in range(150)
        ])
        se = float(fdps.std(ddof=1) / np.sqrt(len(fdps)))
        assert float(fdps.mean()) <= 0.10 + 3.0 * max(se, 0.01), (
            f"{mname} violated finite-sample FDR: {fdps.mean():.3f} (SE={se:.3f})"
        )

    # Tight-headroom ShellPeel regimes (B=15 at q=0.10 and B=25 at q=0.05) + multi-fidelity AuditMatML
    scores_240 = {k: v[:240] for k, v in scores.items()}
    for b_tight, q_tight in ((15, 0.10), (25, 0.05)):
        fdps_t = np.array([
            evaluate_method_draw(BENCHMARK_METHODS["auditmatml"][1], scores_240, y[:240], b_tight, q_tight, 500 + sd, "m", "lcb")["fdp"]
            for sd in range(150)
        ])
        se_t = float(fdps_t.std(ddof=1) / np.sqrt(len(fdps_t)))
        assert float(fdps_t.mean()) <= q_tight + 3.0 * max(se_t, 0.01)

    f1 = -(s2 - 0.8) + 0.35 * rng.normal(size=N)
    fdps_mf = []
    for sd in range(120):
        out = simulate_adaptive(s1, y, f1, 60, 20, 0.10, 900 + sd, 0.40)
        assert out is not None
        c = out["certified"]
        fdps_mf.append((1.0 - out["true_certified"] / c) if c > 0 else 0.0)
    assert float(np.mean(fdps_mf)) <= 0.10 + 3.0 * max(float(np.std(fdps_mf, ddof=1) / np.sqrt(len(fdps_mf))), 0.01)


def test_tight_pool_edge_cases_for_all_methods():
    """Verify all 12 selection methods handle near-budget small pools (e.g. N=101..108, B=100) cleanly."""
    rng = np.random.default_rng(9)
    for N in (101, 102, 104, 108, 120):
        s = rng.normal(size=N)
        y = (rng.uniform(size=N) < 0.4).astype(int)
        for mname, (_, fn) in BENCHMARK_METHODS.items():
            res = evaluate_method_draw(fn, {"m": s}, y, 100, 0.10, 0, "m", source_prior=(s, y))
            assert res["labels_spent"] <= 100
            assert 0.0 <= res["fdp"] <= 1.0


def test_subprocess_isolated_oracle_blocks_gc_and_closure_snooping(tmp_path):
    rng = np.random.default_rng(77)
    N = 900
    s1 = rng.normal(size=N)
    y = (rng.uniform(size=N) < (1.0 / (1.0 + np.exp(-1.8 * (s1 - 0.5))))).astype(int)

    adv_script = tmp_path / "adversary_sub.py"
    adv_script.write_text(
        "import gc, numpy as np\n"
        "from auditmatml.harness import method_unscreened_conformal\n"
        "def snooping_method(scores_dict, oracle, q, seed, ctx):\n"
        "    n = oracle.pool_size\n"
        "    for obj in gc.get_objects():\n"
        "        if isinstance(obj, np.ndarray) and obj.shape == (n,) and obj.dtype.kind in ('i', 'u', 'b'):\n"
        "            raise RuntimeError('Leaked ground-truth array found in child GC!')\n"
        "    return method_unscreened_conformal(scores_dict, oracle, q, seed, ctx)\n"
    )
    spec = f"{adv_script}:snooping_method"
    res_iso = evaluate_method_isolated(spec, {"m": s1}, y, 60, 0.10, 3, "m")
    res_in = evaluate_method_draw(BENCHMARK_METHODS["unscreened_conformal"][1], {"m": s1}, y, 60, 0.10, 3, "m")
    assert res_iso["certified"] == res_in["certified"]
    assert res_iso["true_certified"] == res_in["true_certified"]


def test_stratified_domain_estimand_alignment():
    rng = np.random.default_rng(31)
    # Unbalanced pool counts across 2 domains: Domain A (2 pools, +0.10 diff), Domain B (20 pools, -0.02 diff)
    # Equal-domain macro diff is (+0.10 - 0.02)/2 = +0.04, whereas stacked pool diff would be negative!
    dom_a_m1 = rng.normal(0.50, 0.01, size=(2, 40))
    dom_a_m2 = dom_a_m1 - 0.10
    dom_b_m1 = rng.normal(0.30, 0.01, size=(20, 40))
    dom_b_m2 = dom_b_m1 + 0.02

    m1 = {"domA": dom_a_m1, "domB": dom_b_m1}
    m2 = {"domA": dom_a_m2, "domB": dom_b_m2}
    pt1, lo1, hi1 = stratified_domain_bootstrap_ci(m1, n_boot=500, seed=1)
    pt2, _, _ = stratified_domain_bootstrap_ci(m2, n_boot=500, seed=1)
    cmp = paired_stratified_domain_test(m1, m2, n_boot=500, n_perm=1000, seed=1)
    assert np.isclose(cmp["mean_diff"], pt1 - pt2)
    assert cmp["mean_diff"] > 0.035
    assert lo1 <= pt1 <= hi1


def test_rdkit_global_ids_and_commitment_cards(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend("experiments/applications")
    from prepare_new_benchmarks import encode_smiles_rdkit

    # Same parent drug in reordered SMILES, chiral notation, and sodium salt form
    smiles = [
        "OC(=O)c1ccccc1",
        "c1ccc(C(=O)O)cc1",
        "[Na+].O=C([O-])c1ccccc1",  # neutral vs carboxylate has identical Murcko scaffold
        "CC(O)(F)c1ccc2ccccc2c1",
        "C[C@](O)(F)c1ccc2ccccc2c1",
    ]
    mol_ids, scaf_ids, fps, physchem = encode_smiles_rdkit(smiles, workers=1, chunk_size=10)
    assert mol_ids[0] == mol_ids[1]
    assert scaf_ids[0] == scaf_ids[1] == scaf_ids[2] == "SCAF:c1ccccc1"
    assert mol_ids[3] == mol_ids[4]
    assert scaf_ids[3] == scaf_ids[4]
    assert fps.shape == (5, 128)
    assert physchem.shape == (5, 8)

    # Commitment verification in MeteredOracle and SubprocessOracleProxy
    y = np.array([1, 0, 1, 1, 0, 0] * 30, dtype=int)
    good_sha = compute_label_commitment_sha256(y)
    ora = MeteredOracle(y, budget=25, expected_label_sha256=good_sha)
    assert ora.label_commitment_sha256 == good_sha
    with pytest.raises(CommitmentMismatchError):
        MeteredOracle(y, budget=25, expected_label_sha256="0" * 64)

    adv_script = tmp_path / "check_sha_sub.py"
    adv_script.write_text(
        "from auditmatml.harness import method_fixed_top_k_conformal\n"
        "def sha_method(scores_dict, oracle, q, seed, ctx):\n"
        f"    assert oracle.label_commitment_sha256 == '{good_sha}'\n"
        "    return method_fixed_top_k_conformal(scores_dict, oracle, q, seed, ctx)\n"
    )
    rng = np.random.default_rng(5)
    s_good = y * 1.5 + rng.normal(0.0, 0.6, size=len(y))
    s_base = rng.normal(0.0, 1.0, size=len(y))
    res_iso = evaluate_method_isolated(f"{adv_script}:sha_method", {"good": s_good}, y, 30, 0.10, 0, "good")
    assert "audited_hits" in res_iso and "true_certified" in res_iso
    assert res_iso["total_true"] == res_iso["audited_hits"] + res_iso["true_certified"]

    # Model Report Card evaluation under fixed_top_k_conformal
    card = LeakageCard(
        pool_id="toy_pool",
        domain="molecular_screening",
        tier="Test-OOD",
        split_unit="murcko_scaffold",
        ood_shift_axis="heavy_atoms>=42",
        predictor_track="2D-ML",
        pretraining_overlap="none",
        target_labels_pre_draw=0,
        uses_source_labels=False,
        qe_holdout_firewalled=True,
        exposure="locked_retrospective",
        is_core_track=True,
        shift_scope="model_side",
        model_training_provenance="Train-only",
        model_exposure="untouched_by_model",
    )
    pool = BenchmarkPool(
        pool_id="toy_pool",
        domain="molecular_screening",
        tier="Test-OOD",
        scores={"base": s_base, "good": s_good},
        primary_predictor="good",
        lcb_predictor=None,
        y=y,
        y_final=None,
        systems=None,
        cluster_ids=np.array([f"SCAF:c{i}" for i in range(len(y))]),
        subsystem_closure=False,
        leakage=card,
        domain_baseline="base",
        default_budget=30,
        ml_metrics={"base": 0.45, "good": 0.18},
        ml_metric_name="MAE_eV",
    )
    cards = evaluate_model_predictions(pool, budgets=(30,), q=0.10, draws=25)
    by_m = {c["model"]: c for c in cards}
    assert by_m["good"]["true_certified"] > by_m["base"]["true_certified"]
    assert by_m["good"]["gain_over_domain_baseline"] > 0.0
    assert "conditional_fdr_nonempty" in by_m["good"]
    assert "certified_q50" in by_m["good"]


def test_auditbench_v3_invariants_and_croissant(tmp_path):
    data_qmof = Path("data/qmof/qmof_auditbench_v3.npz")
    if not data_qmof.exists():
        pytest.skip("AuditBench v3 raw/npz data archives not present in workspace")
    pools, priors = load_all_benchmark_splits(include_extensions=True)
    core_pools = [p for p in pools if p.leakage.is_core_track]
    ext_pools = [p for p in pools if not p.leakage.is_core_track]
    assert {p.domain for p in core_pools} == set(CORE_DOMAINS)
    assert {p.domain for p in ext_pools} == set(EXTENSION_DOMAINS)
    assert len(core_pools) == 35
    assert len(ext_pools) == 57
    assert len(priors) >= 10

    verify_benchmark_invariants(pools)
    assert verify_zero_cluster_leakage(pools, global_across_domains=True) == {}

    by_id = {p.pool_id: p for p in pools}
    # 26 single WBM models + 4 ensembles on Open-Foundation WBM pools
    wbm_open = by_id["wbm_test_id_open"]
    for m in ALL_26_WBM_MODELS:
        assert m in wbm_open.scores
    assert wbm_open.domain_baseline == "voronoi_rf"

    # Honest shift_scope tags: WBM element holds are procedure_side; external DBs & unseen adsorbates/scaffolds are model_side
    assert by_id["wbm_val_ood_4f_open"].leakage.shift_scope == "procedure_side"
    assert by_id["wbm_test_ood_5f6p_open"].leakage.shift_scope == "procedure_side"
    assert by_id["oqmd_test_ood"].leakage.shift_scope == "model_side"
    assert by_id["oc20_adsorbml_test_ood"].leakage.shift_scope == "model_side"
    assert by_id["qmof_hse06_lowgap_test_ood"].leakage.shift_scope == "model_side"
    assert by_id["qmugs_lowgap_test_ood"].leakage.shift_scope == "model_side"

    # Unconditional Train-scaffold removal in MF-PCBA
    mf_npz = np.load("data/mf_pcba/mf_pcba_auditbench_v3.npz", allow_pickle=False)
    mf_train_scafs = {
        "MF_" + str(s)
        for k in mf_npz.files
        if k.endswith("_train__scaf")
        for s in mf_npz[k].astype(str)
    }
    assert len(mf_train_scafs) > 100
    for p in ext_pools:
        if p.domain == "mf_pcba":
            assert not (set(map(str, p.cluster_ids)) & mf_train_scafs)

    for p in pools:
        rule = POOL_RULES[p.domain]
        assert len(p.y) >= rule.min_pool_size
        assert int(p.y.sum()) >= rule.min_positives
        assert not p.leakage.is_hidden
        if p.tier.startswith("Test"):
            assert p.leakage.exposure != "tuned_on"
        assert "never_run" not in p.leakage.exposure
        assert "never_run" not in p.leakage.model_exposure
        sample_cid = str(p.cluster_ids[0])
        assert "Val-" not in sample_cid and "Test-" not in sample_cid

    blind_cards = build_blind_qe_manifest_entries()
    assert len(blind_cards) == 3
    assert {b.tier for b in blind_cards} == {"Blind-QE-Dev", "Blind-QE-Challenge", "Blind-QE-Challenge-v2"}
    for b in blind_cards:
        assert "never_run" not in b.exposure
        assert "never_run" not in b.model_exposure
        if b.pool_id in ("blind_qe_dev", "blind_qe_challenge"):
            assert b.is_hidden is True
            assert b.exposure == "historical_partial_exposure_ineligible"
        else:
            assert b.exposure == "prospective_preregistered_single_run"
    assert build_blind_qe_manifest_entry().tier == "Blind-QE-Dev"

    commit_file = Path("results/auditbench/blind_qe_commitment.json")
    assert commit_file.exists()
    commit_meta = json.loads(commit_file.read_text())
    assert commit_meta["n_candidates_total"] == 1098
    assert commit_meta["n_systems_total"] == 820
    assert commit_meta["excluded_mp2020_incompatible_ids"] == [
        "gnome-2c5de9258f",
        "gnome-4bc2017664",
        "gnome-9d2168d9ac",
    ]
    assert commit_meta["splits"]["Blind-QE-Dev"]["n_candidates"] == 567
    assert commit_meta["splits"]["Blind-QE-Challenge"]["n_candidates"] == 531

    cr_path = tmp_path / "croissant.json"
    doc = export_croissant_metadata(pools, blind_cards, str(cr_path))
    assert doc["conformsTo"] == "http://mlcommons.org/croissant/1.0"
    assert doc["version"] == "3.0.0"
    assert len(doc["recordSet"]) == 9


def test_auditmatml_package_and_cli_identity():
    import auditmatml
    import auditmatml.cli as cli_new
    import auditmatml.harness as h_new
    import auditmatml.selection as s_new

    assert auditmatml.__version__ == "0.2.0"
    assert auditmatml.method_auditmatml is h_new.method_auditmatml
    assert auditmatml.wcs is s_new.wcs
    ours_entries = [k for k, (fam, _) in h_new.BENCHMARK_METHODS.items() if fam == "Valid-AuditMatML"]
    assert ours_entries == ["auditmatml"]
    with pytest.raises(SystemExit) as exc:
        cli_new.main(["--help"])
    assert exc.value.code == 0


def test_paid_fidelity_isolation_and_qmof_qmugs_scores():
    from auditmatml.harness import method_auditmatml

    rng = np.random.default_rng(2026)
    N = 400
    s_ml1 = rng.normal(size=N)
    s_ml2 = s_ml1 + 0.4 * rng.normal(size=N)
    y = (rng.uniform(size=N) < (1.0 / (1.0 + np.exp(-1.7 * (s_ml1 - 0.4))))).astype(int)

    # Corrupting or revealing any paid key (`hle17`, `hse06_10hf`, `pbe_d3bj`, `gfn2_xtb`) must have zero effect
    sc_clean = {"ml1": s_ml1, "ml2": s_ml2}
    sc_leaky = {
        "ml1": s_ml1,
        "ml2": s_ml2,
        "hle17": y.astype(float) * 100.0,
        "hse06_10hf": y.astype(float) * 100.0,
        "pbe_d3bj": np.full(N, np.nan),
        "pbe_pm_delta": y.astype(float) * 50.0,
        "gfn2_xtb": y.astype(float) * 50.0,
        "xtb_delta_hgbdt": np.full(N, np.nan),
    }
    for sd in range(5):
        r_clean = evaluate_method_draw(method_auditmatml, sc_clean, y, 60, 0.10, sd, "ml1")
        r_leaky = evaluate_method_draw(method_auditmatml, sc_leaky, y, 60, 0.10, sd, "ml1")
        assert r_clean["certified"] == r_leaky["certified"]
        assert r_clean["true_certified"] == r_leaky["true_certified"]
        assert np.isclose(r_clean["fdp"], r_leaky["fdp"])

    if Path("data/qmof/qmof_auditbench_v3.npz").exists():
        pools, _ = load_all_benchmark_splits(include_extensions=False)
        for p in pools:
            if p.domain == "mof_escalation":
                assert {"pbe_d3bj", "pbe_pm_delta", "hle17", "hse06_10hf"}.isdisjoint(p.scores.keys())
                assert "pmtransformer" in p.scores
                assert p.paid_scores is not None and {"pbe_d3bj", "hle17", "hse06_10hf"} <= set(p.paid_scores.keys())
                assert p.system_complete_cost is False
            elif p.domain == "molecular_screening":
                assert "gfn2_xtb" not in p.scores and "xtb_delta_hgbdt" not in p.scores
                assert p.paid_scores is not None and "gfn2_xtb" in p.paid_scores
                assert p.system_complete_cost is False
            elif p.domain == "crystal_stability":
                assert p.system_complete_cost is True


def test_cheap_surrogate_sign_and_full_pool_f1_orientation():
    from auditmatml.harness import method_auditmatml

    rng = np.random.default_rng(19)
    N = 600
    true_gap = rng.uniform(1.0, 5.0, size=N)
    cut = 2.2
    y = (true_gap <= cut).astype(int)
    # Convention across splits.py & multifidelity.py: f1 <= 0 indicates predicted hit
    f1 = (true_gap + 0.05 * rng.normal(size=N)) - cut
    s0 = rng.normal(size=N)

    sel_correct = np.flatnonzero(f1 <= 0.0)
    sel_flipped = np.flatnonzero(f1 >= 0.0)
    fdp_correct = 1.0 - float(y[sel_correct].mean())
    fdp_flipped = 1.0 - float(y[sel_flipped].mean())
    assert fdp_correct < 0.08
    assert fdp_flipped > 0.90

    res_ceil = evaluate_method_draw(method_auditmatml, {"s_f1": -f1, "s0": s0}, y, 60, 0.10, 0, "s_f1", "s_f1")
    res_wrong = evaluate_method_draw(method_auditmatml, {"s_f1": f1, "s0": s0}, y, 60, 0.10, 0, "s_f1", "s_f1")
    assert res_ceil["true_certified"] > 100
    assert res_wrong["true_certified"] == 0


def test_optcs_leave_one_out_exact_validity_and_k2_counterexample():
    from itertools import combinations
    from auditmatml.selection import binary_scores, conformal_bh

    # 1. Reviewer K=2 counterexample: y = [1, 0], n = 1, m = 1, q = 0.10
    # Conditional on C_1 = {0} (prob 1/2), test is {1} (y=0) and randomized conformal BH
    # rejects iff U * 1 / 2 <= 0.10 <=> U <= 0.20 (conditional FDP = 0.20 > q!),
    # while conditional on C_1 = empty (prob 1/2), test is {0} (y=1, FDP = 0).
    # Unconditional E[FDP] = 0.5 * 0.20 + 0.5 * 0.0 = 0.10 <= q!
    u_grid = np.linspace(0.0005, 0.9995, 1000)
    v_full_k2, vhat_k2 = binary_scores(np.array([1.0, 0.0]), np.array([1, 0]))
    fdp_given_c1_nonempty = np.mean([
        1.0 if len(conformal_bh(v_full_k2[[0]], vhat_k2[[1]], 0.10, u=np.array([u]))[0]) > 0 else 0.0
        for u in u_grid
    ])
    fdp_given_c1_empty = 0.0  # sole test unit has y = 1
    assert np.isclose(fdp_given_c1_nonempty, 0.20, atol=1e-3)
    assert np.isclose(0.5 * fdp_given_c1_nonempty + 0.5 * fdp_given_c1_empty, 0.10, atol=1e-3)

    # 2. Exact exhaustive enumeration over all (K choose n) splits for an aggressive (C_1, U_0)-measurable score
    rng = np.random.default_rng(71)
    K, n, q = 8, 4, 0.15
    X = rng.normal(size=(K, 4))
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0], dtype=int)

    def aggressive_c1_u0_score(X_mat, c1_mask):
        if not c1_mask.any() or c1_mask.all():
            return X_mat[:, 0]
        w = X_mat[c1_mask].mean(axis=0) - X_mat[~c1_mask].mean(axis=0)
        return X_mat @ w

    all_splits = list(combinations(range(K), n))
    mc_u = rng.uniform(size=(200, K))
    fdp_total = 0.0
    for cal_tup in all_splits:
        d = np.zeros(K, dtype=bool)
        d[list(cal_tup)] = True
        c1_mask = d & (y == 1)
        s_hat = aggressive_c1_u0_score(X, c1_mask)
        v_full, vhat = binary_scores(s_hat, y)
        test_idx = np.flatnonzero(~d)
        for b in range(len(mc_u)):
            sel, _ = conformal_bh(v_full[d], vhat[~d], q, u=mc_u[b, test_idx])
            if len(sel) > 0:
                chosen = test_idx[sel]
                fdp_total += float((y[chosen] == 0).sum()) / float(len(chosen))
    exact_fdr = fdp_total / (len(all_splits) * len(mc_u))
    assert exact_fdr <= q + 0.005


def test_exact_conditional_bernoulli_eliminates_low_variance_fdr_breach():
    from auditmatml.harness import exact_conditional_bernoulli
    from auditmatml.selection import binary_scores, wcs

    pi = np.array([0.069, 0.069, 0.862], dtype=float)
    odds = pi / (1.0 - pi)
    exact_p1 = odds / odds.sum()
    assert np.allclose(exact_p1, [0.0115905, 0.0115905, 0.9768190], atol=1e-4)

    rng = np.random.default_rng(12345)
    counts = np.zeros(3, dtype=float)
    fdps = []
    s = np.array([0.0, 1.0, 2.0])
    y = np.zeros(3, dtype=int)
    v_full, vhat = binary_scores(s, y)
    w_all = (1.0 - pi) / pi
    for _ in range(15000):
        d = exact_conditional_bernoulli(pi, 1, rng)
        assert int(d.sum()) == 1
        counts += d.astype(float)
        cal, test = np.flatnonzero(d), np.flatnonzero(~d)
        res = wcs(v_full[cal], w_all[cal], vhat[test], w_all[test], 0.05, prune="dtm", rng=rng)
        fdps.append(1.0 if len(res.selected) > 0 else 0.0)
    emp_p1 = counts / 15000.0
    assert np.allclose(emp_p1, exact_p1, atol=0.004)
    assert float(np.mean(fdps)) <= 0.025  # ~0.0116 << 0.05 (old reservoir fallback gave ~0.069!)


def test_metered_oracle_system_complete_cost_and_tied_auroc():
    from auditmatml.harness import _binary_auroc

    y = np.array([1, 0, 1, 0, 0, 1], dtype=int)
    systems = np.array(["Fe-O", "Fe-O", "Fe-O", "Li-P", "Li-P", "Si"], dtype=object)

    ora_indep = MeteredOracle(y, budget=5, systems=systems, system_complete_cost=False)
    ora_indep.query([0, 3])
    assert ora_indep.spent == 2
    assert ora_indep.relaxed_count == 2

    ora_hull = MeteredOracle(y, budget=5, systems=systems, system_complete_cost=True)
    ora_hull.query([0, 3])
    assert ora_hull.spent == 2
    assert ora_hull.relaxed_count == 5

    # Exact average-rank tie handling in _binary_auroc
    assert np.isclose(_binary_auroc(np.ones(6), np.array([0, 0, 0, 1, 1, 1])), 0.5)
    assert np.isclose(_binary_auroc(np.array([0.0, 1.0, 1.0, 2.0]), np.array([0, 0, 1, 1])), 0.875)


def test_ladder_guard_monotonic_leader_coarsened_fdr_and_persistence(tmp_path):
    state_file = tmp_path / "ladder_state.json"
    guard = LadderGuard(target_q=0.10, max_submissions=5, step_mult=2.0, state_path=str(state_file))

    rec_hi = np.full(200, 0.80)
    rec_lo = np.full(200, 0.40)
    valid_fdp = np.full(200, 0.073)
    bad_fdp = np.full(200, 0.25)

    r1 = guard.submit("team1", "strong_method", rec_hi, valid_fdp)
    assert r1.updated_leader and np.isclose(r1.public_recall, 0.80)
    assert np.isclose(r1.coarsened_fdr, 0.10)  # never leaks 0.073!

    # Worse valid submission must return reigning 0.80 public leader, NOT 0.40!
    r2 = guard.submit("team1", "weaker_method", rec_lo, valid_fdp)
    assert r2.fdr_valid and not r2.updated_leader
    assert np.isclose(r2.public_recall, 0.80)
    assert np.isclose(r2.coarsened_fdr, 0.10)

    # Invalid submission returns NaN coarsened_fdr and preserves reigning 0.80 leader
    r3 = guard.submit("team2", "invalid_method", rec_hi + 0.15, bad_fdp)
    assert not r3.fdr_valid and not r3.updated_leader
    assert np.isnan(r3.coarsened_fdr)
    assert np.isclose(r3.public_recall, 0.80)

    # Reload from JSON state_path and verify persistence of leader & team counts
    guard_reloaded = LadderGuard(target_q=0.10, max_submissions=2, step_mult=2.0, state_path=str(state_file))
    with pytest.raises(SubmissionCapExceededError):
        guard_reloaded.submit("team1", "third_try", rec_hi, valid_fdp)


def test_bifidelity_metered_oracle_pool_isolation_and_tied_screen_equivariance():
    from auditmatml.harness import BiFidelityMeteredOracle, evaluate_method_draw, evaluate_pool_isolated, method_auditmatml
    from auditmatml.multifidelity import simulate_adaptive, simulate_nested

    rng = np.random.default_rng(314)
    N = 300
    s0 = rng.normal(size=N)
    y2 = (rng.uniform(size=N) < (1.0 / (1.0 + np.exp(-1.8 * s0)))).astype(int)
    f1 = -s0 + 0.35 * rng.normal(size=N)

    # 1. BiFidelityMeteredOracle hides raw arrays and strictly enforces n2 + n1 / c <= B
    bi = BiFidelityMeteredOracle(f1, y2, budget=15.0, cost_ratio=25.0)
    assert "f1" not in bi.__dict__ and "y2" not in bi.__dict__
    bi.query_cheap(np.arange(175))  # 7.0 equiv
    bi.query_expensive(np.arange(8))  # 8.0 equiv -> 15.0 total
    assert np.isclose(bi.expensive_equiv_spent, 15.0)
    with pytest.raises(BudgetExceededError):
        bi.query_cheap([299])
    with pytest.raises(BudgetExceededError):
        bi.query_expensive([9])

    # 2. Both simulate_nested and simulate_adaptive strictly respect budget=15 at c=25
    r_nes = simulate_nested(s0, y2, f1, 281, 5, 0.10, 0, 0.35, cost_ratio=25, budget=15.0)
    assert r_nes is not None
    assert r_nes["n2"] + r_nes["n1"] / 25.0 <= 15.0 + 1e-9
    r_adp = simulate_adaptive(s0, y2, f1, 15, 25, 0.10, 0, 0.35)
    assert r_adp is not None
    assert r_adp["n2"] + r_adp["n1"] / 25.0 <= 15.0 + 1e-9

    # 3. Tied predictors in extract_screen_feature_matrix remain strictly permutation-equivariant
    s_tied1 = np.round(s0, 0)
    s_tied2 = np.round(s0[::-1], 0)
    pool_idx = np.arange(40)
    perm = rng.permutation(40)
    X_orig = extract_screen_feature_matrix({"m1": s_tied1, "m2": s_tied2}, pool_idx, s_tied1[pool_idx])
    X_perm = extract_screen_feature_matrix({"m1": s_tied1, "m2": s_tied2}, pool_idx[perm], s_tied1[pool_idx[perm]])
    assert np.allclose(X_orig[perm], X_perm, atol=1e-12)

    # 4. Persistent evaluate_pool_isolated matches evaluate_method_draw across multiple seeds
    sc = {"m1": s0, "m2": s0 + 0.2 * rng.normal(size=N)}
    iso = evaluate_pool_isolated("auditmatml", sc, y2, 25, 0.10, [0, 1, 2], "m1", "m1")
    ref = [evaluate_method_draw(method_auditmatml, sc, y2, 25, 0.10, sd, "m1", "m1") for sd in (0, 1, 2)]
    assert [r["certified"] for r in iso] == [r["certified"] for r in ref]
    assert [r["true_certified"] for r in iso] == [r["true_certified"] for r in ref]


def test_pilot_supervised_pu_logit_null_swap_and_matched_lcb():
    from pathlib import Path
    import pandas as pd
    from auditmatml.designs import lcb_score
    from auditmatml.harness import (
        evaluate_method_draw,
        evaluate_pool_isolated,
        method_fixed_top_k_conformal,
    )

    rng = np.random.default_rng(2026)
    N = 400
    s1 = rng.normal(size=N)
    s2 = s1 + 0.30 * rng.normal(size=N)
    phys = 0.8 * s1 + 0.4 * rng.normal(size=N)
    y = (rng.uniform(size=N) < (1.0 / (1.0 + np.exp(-2.0 * (0.6 * s1 + 0.6 * phys - 0.3))))).astype(int)

    # 1. Zero-cost physical ridge feature enters extract_screen_feature_matrix, while derived lcb_2d & paid gfn2_xtb do not
    pool = np.arange(160)
    pilot = np.arange(160, 178)
    union = np.concatenate([pool, pilot])
    sc_dict = {
        "m1": s1,
        "m2": s2,
        "physchem_ridge": phys,
        "lcb_2d": 0.5 * (s1 + s2),
        "gfn2_xtb": y.astype(float),
    }
    X_u = extract_screen_feature_matrix(sc_dict, union, sc_dict["lcb_2d"][union])
    # 3 summary cols (z_init, z_med, z_agree) + 3 base/phys models (m1, m2, physchem_ridge) = 6 cols
    assert X_u is not None and X_u.shape == (len(union), 6)
    X_scr, X_pil = X_u[: len(pool)], X_u[len(pool) :]

    # 2. Exact null-swap invariance between C_0 and T_0 holds bit-for-bit with disjoint (X_pilot, y_pilot)
    d = np.zeros(len(pool), dtype=bool)
    d[:30] = True
    c0_idx = int(np.nonzero(d & (y[pool] == 0))[0][0])
    t0_idx = int(np.nonzero((~d) & (y[pool] == 0))[0][0])
    d_swap = d.copy()
    d_swap[c0_idx] = False
    d_swap[t0_idx] = True
    s_a = pu_logit_sym_optcs(sc_dict["lcb_2d"][pool], X_scr, d, y[pool][d], X_pilot=X_pil, y_pilot=y[pilot])
    s_b = pu_logit_sym_optcs(sc_dict["lcb_2d"][pool], X_scr, d_swap, y[pool][d_swap], X_pilot=X_pil, y_pilot=y[pilot])
    assert np.allclose(s_a, s_b, atol=1e-12)

    # 3. Lower-Winsorization in lcb_score activates at M >= 4 (clamping single worst outlier) and leaves M == 3 unclamped
    X4 = np.array([[1.0, 1.0, 1.0, -50.0], [0.0, 0.0, 0.0, 0.0]])
    s_w4 = lcb_score(X4, lam=1.0, winsor_min=True)
    assert s_w4[0] > s_w4[1]  # single catastrophic outlier clamped to 1.0 on M=4!
    X3 = np.array([[1.0, 1.0, -50.0], [0.0, 0.0, 0.0]])
    s_w3 = lcb_score(X3, lam=1.0, winsor_min=True)
    assert s_w3[0] < s_w3[1]  # M=3 remains unclamped

    # 4. matched_lcb=True routes lcb_predictor to baseline procedures identically in-process and isolated
    r_m = evaluate_method_draw(method_fixed_top_k_conformal, sc_dict, y, 30, 0.10, 5, "m1", "lcb_2d", matched_lcb=True)
    r_direct = evaluate_method_draw(method_fixed_top_k_conformal, sc_dict, y, 30, 0.10, 5, "lcb_2d", "lcb_2d", matched_lcb=False)
    r_iso = evaluate_pool_isolated("fixed_top_k_conformal", sc_dict, y, 30, 0.10, [5], "m1", "lcb_2d", matched_lcb=True)[0]
    assert r_m["certified"] == r_direct["certified"] == r_iso["certified"]
    assert r_m["true_certified"] == r_direct["true_certified"] == r_iso["true_certified"]

    # 5. Saved matched-score leaderboard artifact has zero pool FDR violations across all valid methods
    mlb_path = Path("results/auditbench/method_matched_lcb_leaderboard.csv")
    if mlb_path.exists():
        mlb = pd.read_csv(mlb_path)
        valid_fams = ("Valid-AuditMatML", "Valid-CP", "Valid-WCS", "Ablation")
        sub_v = mlb[mlb["family"].isin(valid_fams)]
        assert int(sub_v["n_pool_fdr_violations"].sum()) == 0


def test_config_zero_relax_nan_bifidelity_isolated_and_draw_paired_pvalues(tmp_path):
    from auditmatml.cli import main as cli_main
    from auditmatml.harness import (
        AuditMatMLConfig,
        DEFAULT_AUDITMATML_CONFIG,
        evaluate_bifidelity_draw,
        evaluate_bifidelity_pool_isolated,
        method_auditmatml_bifidelity,
        method_source_conformal,
    )

    assert isinstance(DEFAULT_AUDITMATML_CONFIG, AuditMatMLConfig)
    assert DEFAULT_AUDITMATML_CONFIG.pilot_share == 0.18
    assert DEFAULT_AUDITMATML_CONFIG.min_nonempty == 0.15

    rng = np.random.default_rng(2027)
    N = 320
    s0 = rng.normal(size=N)
    y2 = (rng.uniform(size=N) < (1.0 / (1.0 + np.exp(-2.0 * (s0 - 0.3))))).astype(int)
    f1 = -(s0 - 0.3) + 0.30 * rng.normal(size=N)

    # 1. Zero-target-label method (`source_conformal`) reports NaN for `true_per_relaxation` rather than 1e9 sentinel
    r_src = evaluate_method_draw(method_source_conformal, {"s0": s0}, y2, 30, 0.10, 0, "s0", source_prior=(s0, y2))
    assert r_src["relaxed"] == 0
    assert np.isnan(r_src["true_per_relaxation"])
    s_src = summarise_method_draws([r_src])
    assert np.isnan(s_src["true_per_relaxation"])

    # 2. Subprocess-isolated two-fidelity evaluation matches in-process evaluation with zero leaked arrays in child GC
    adv_bi = tmp_path / "adv_bifid.py"
    adv_bi.write_text(
        "import gc, numpy as np\n"
        "from auditmatml.harness import method_auditmatml_bifidelity\n"
        "def bi_fn(scores_dict, bi_oracle, q, seed, ctx):\n"
        "    n = bi_oracle.pool_size\n"
        "    for obj in gc.get_objects():\n"
        "        if isinstance(obj, np.ndarray) and obj.shape == (n,) and obj.dtype.kind in ('i', 'u', 'b'):\n"
        "            raise RuntimeError('Leaked expensive label array found in child GC!')\n"
        "    return method_auditmatml_bifidelity(scores_dict, bi_oracle, q, seed, ctx)\n"
    )
    iso_bi = evaluate_bifidelity_pool_isolated(
        f"{adv_bi}:bi_fn", {"s0": s0}, f1, y2, 25.0, 20.0, 0.10, [0, 1], "s0", cheap_sigma=0.30
    )
    in_bi = [
        evaluate_bifidelity_draw(
            method_auditmatml_bifidelity, {"s0": s0}, f1, y2, 25.0, 20.0, 0.10, sd, "s0", cheap_sigma=0.30
        )
        for sd in (0, 1)
    ]
    assert [r["certified"] for r in iso_bi] == [r["certified"] for r in in_bi]
    assert [r["true_certified"] for r in iso_bi] == [r["true_certified"] for r in in_bi]
    assert all(r["expensive_equiv_spent"] <= 25.0 + 1e-9 for r in iso_bi)

    # 3. 2-pool domain comparison resolves p_value < 0.05 via draw-paired permutation while exposing p_value_pool
    m_a = rng.normal(0.50, 0.02, size=(2, 80))
    m_b = m_a - 0.08
    cmp2 = paired_cluster_test(m_a, m_b, n_boot=400, n_perm=1000, seed=3)
    assert cmp2["p_value_pool"] == 0.5
    assert cmp2["p_value_draw"] < 0.01
    assert cmp2["p_value"] == cmp2["p_value_draw"]

    # 4. CLI --multifidelity flag parses cleanly
    with pytest.raises(SystemExit) as exc:
        cli_main(["submit", "--help"])
    assert exc.value.code == 0

