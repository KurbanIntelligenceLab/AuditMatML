"""Functional tests for the metered Quantum ESPRESSO prospective comparison adapter."""

import json
from pathlib import Path
import pytest

import numpy as np
import pandas as pd

from auditmatml.designs import lcb_score
from auditmatml.harness import MeteredOracle
from auditmatml.hull import chemsys
from auditmatml.prospective import (
    PROSPECTIVE_ARMS,
    SubsystemHullEndpoint,
    build_verification_plan,
    evaluate_prospective_outcomes,
    run_arm_and_lock,
    verify_transfer_uses_prior,
)
from auditmatml.qe import nk_pools


class _RecordingMeteredOracle(MeteredOracle):
    """Reference `MeteredOracle` recording ordered `query_batches` for parity checks."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.query_batches = []

    def query(self, indices):
        idx = np.asarray(indices, dtype=int).ravel()
        self.query_batches.append([int(x) for x in idx.tolist()])
        return super().query(indices)


def test_nk_pools_always_divides_nproc():
    for nproc in range(1, 25):
        nk = nk_pools(nproc)
        assert 1 <= nk <= 4
        assert nproc % nk == 0


@pytest.mark.skipif(not Path("data/mp/mp-energies.csv.gz").exists(), reason="Requires the separate reference data archive")
def test_qe_adapter_reproduces_all_four_reference_callables_on_labelled_dev_data():
    """Confirm QE adapter reproduces exact query batches and selected IDs on labelled dev data."""
    pool4 = json.load(open("dft/pool4.json"))[:380]
    sc4 = pd.read_csv("dft/pool4_scores.csv").set_index("id")
    off = json.load(open("dft/footing_offset_v2.json"))
    beta = dict(zip(off["elements"], off["beta"]))
    st_cache = json.load(open("dft/state.json"))["energies"]
    el_energies = {k[3:]: float(v) for k, v in st_cache.items() if k.startswith("el_")}

    mp = pd.read_csv("data/mp/mp-energies.csv.gz", keep_default_na=False)
    mp = mp[mp.energy_type.isin(["GGA", "GGA+U"])].copy()
    mp["system"] = mp.formula.map(chemsys)

    from auditmatml.footing import filter_mp2020_compatible

    targets, _ = filter_mp2020_compatible(pool4[:360])
    priv_comp, _ = filter_mp2020_compatible(pool4[360:380])
    t_ids = [r["id"] for r in targets]

    s_orb = -sc4.loc[t_ids, "e_hull_orb_v3_mpa"].to_numpy(float)
    s_ms = -sc4.loc[t_ids, "e_hull_mattersim_5m"].to_numpy(float)
    s_lcb = lcb_score(np.column_stack([s_orb, s_ms]), lam=1.0, winsor_min=False)
    scores_dict = {"lcb": s_lcb, "orb_v3_mpa": s_orb, "mattersim_5m": s_ms}

    # Build deterministic synthetic-dev total energies on the historical 380 dev structures
    # so approx 55% of top-ranked structures sit on the physical subsystem-complete hull
    all_priv = {r["id"]: r for r in (targets + priv_comp)}
    rng_dev = np.random.default_rng(12345)
    preloaded_e = {}
    from pymatgen.core import Composition, Structure
    from pymatgen.entries.computed_entries import ComputedEntry
    from pymatgen.analysis.phase_diagram import PhaseDiagram

    mp_by_sys = {}
    for row in mp.itertuples():
        mp_by_sys.setdefault(str(row.system), []).append((str(row.formula), float(row.formation_energy_per_atom)))

    for sid, rec in all_priv.items():
        s_obj = Structure.from_dict(rec["structure"])
        els = rec["system"].split("-")
        ref_e = [ComputedEntry(Composition(e), 0.0) for e in els]
        from auditmatml.hull import _subsystems
        for sub in _subsystems(rec["system"]):
            for fm, ef in mp_by_sys.get(sub, ()):
                c = Composition(fm)
                ref_e.append(ComputedEntry(c, ef * c.num_atoms))
        pd_ref = PhaseDiagram(ref_e)
        hull_ef = pd_ref.get_hull_energy_per_atom(s_obj.composition)
        pred_margin = float(-sc4.loc[sid, "e_hull_orb_v3_mpa"]) if sid in sc4.index else 0.0
        # Shift around hull_ef depending on predicted margin + dev noise
        target_ef = hull_ef - (0.015 if (pred_margin > -0.005 and rng_dev.uniform() < 0.65) else -0.035)
        c = s_obj.composition
        el_sum = sum(c.get_atomic_fraction(e) * el_energies[e.symbol] for e in c.elements)
        off_sum = sum(c.get_atomic_fraction(e) * beta.get(e.symbol, 0.0) for e in c.elements)
        preloaded_e[sid] = float(target_ef + el_sum + off_sum)

    endpoint = SubsystemHullEndpoint(
        targets=targets,
        private_competitors=priv_comp,
        public_mp_df=mp,
        el_energies=el_energies,
        beta_offset=beta,
        preloaded_energies=preloaded_e,
    )

    # Ground-truth binary vector from the physical endpoint
    y_true = np.array([endpoint.hull_evaluation(i)["label"] for i in range(len(targets))], dtype=int)
    assert 0.15 < y_true.mean() < 0.85

    # Training-only prior on the identical 2-model LCB score scale from WBM
    ph = pd.read_csv("data/wbm_predhull_scores.csv.gz").iloc[:1500]
    wh = pd.read_csv("data/wbm_hulls.csv.gz").set_index("material_id").loc[ph["material_id"]]
    s_src = lcb_score(
        np.column_stack([-ph["e_predhull_orb_v3"].to_numpy(float), -ph["e_predhull_mattersim_v1_5m"].to_numpy(float)]),
        lam=1.0,
        winsor_min=False,
    )
    y_src = (wh["e_hull_own_system"].to_numpy(float) <= 1e-6).astype(int)
    prior = (s_src, y_src)

    prior_check = verify_transfer_uses_prior(scores_dict, prior, systems=endpoint.target_systems, budget=50, q=0.10, seed=20261118)
    assert prior_check["pilot_queries_differ_from_noprior"] is True

    locked_arms = {}
    for arm_name, fn in PROSPECTIVE_ARMS.items():
        ref_ora = _RecordingMeteredOracle(y_true, budget=50, systems=endpoint.target_systems, subsystem_closure=True)
        ctx = {
            "primary_predictor": "lcb",
            "lcb_predictor": "lcb",
            "systems": endpoint.target_systems,
            "source_prior": prior,
        }
        ref_sel = np.sort(fn(scores_dict, ref_ora, 0.10, 20261118, ctx))
        ref_ids = [t_ids[int(x)] for x in ref_sel.tolist()]

        arm_res = run_arm_and_lock(arm_name, scores_dict, endpoint, budget=50, q=0.10, seed=20261118, source_prior=prior)
        locked_arms[arm_name] = arm_res

        assert arm_res["query_batches"] == ref_ora.query_batches, f"Batch mismatch on {arm_name}"
        assert arm_res["queried_indices"] == ref_ora.queried_indices.tolist(), f"Queried indices mismatch on {arm_name}"
        assert arm_res["locked_ids"] == ref_ids, f"Selected IDs mismatch on {arm_name}"
        assert set(arm_res["known_at_lock_indices"]) | set(arm_res["newly_shortlisted_indices"]) == set(arm_res["locked_indices"])
        assert not (set(arm_res["known_at_lock_indices"]) & set(arm_res["newly_shortlisted_indices"]))

    vplan = build_verification_plan(locked_arms, endpoint, max_verify_structures=500, seed=20261118)
    assert vplan["mode"] == "exhaustive_union"
    outcomes = evaluate_prospective_outcomes(locked_arms, vplan, endpoint)
    assert "paired_diff_newly_shortlisted_hits" in outcomes["primary_comparison"]
    for arm_name in PROSPECTIVE_ARMS:
        assert outcomes["arms"][arm_name]["queries"] == 50


def test_archived_challenge_outcomes_and_registration_invariants():
    """Verify frozen Challenge registration SHA-256 digests and locked outcome invariants."""
    import hashlib
    from pathlib import Path

    reg = json.loads(Path("dft/challenge/registration.json").read_text())
    reg_sha = Path("dft/challenge/registration_commit.txt").read_text().strip()
    assert reg_sha == "854b98a7b9761da15f24a03707def6046b12ac19"
    assert reg["pool_size_N"] == 484
    assert reg["budget_per_arm"] == 50
    assert reg["q"] == 0.10
    assert reg["registered_seed"] == 20261118

    tracked_files = {
        "footing_offset_v2_json": Path("dft/footing_offset_v2.json"),
        "historical_state_json": Path("dft/state.json"),
        "census_counts_json": Path("dft/challenge/census_counts.json"),
        "selectable_targets_json": Path("dft/challenge/selectable_targets.json"),
        "selectable_targets_meta_csv": Path("dft/challenge/selectable_targets_meta.csv"),
        "private_competitors_json": Path("dft/challenge/private_competitors.json"),
        "frozen_public_reference_csv_gz": Path("dft/challenge/frozen_public_reference.csv.gz"),
        "challenge_scores_csv": Path("dft/challenge/challenge_scores.csv"),
        "train_prior_lcb_csv_gz": Path("dft/challenge/train_prior_lcb.csv.gz"),
    }
    for k, p in tracked_files.items():
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        assert got == reg["file_sha256s"][k], f"Registration digest changed for {p}"

    oc = json.loads(Path("results/challenge/outcomes.json").read_text())
    assert oc["registration_commit_sha"] == reg_sha
    for arm_k, a in oc["arms"].items():
        assert a["queries"] == 50
        assert a["known_at_lock_size"] + a["previously_unmeasured_shortlist_size"] == a["locked_shortlist_size"]
        assert a["newly_shortlisted_hits_failure_bounds"][0] <= a["newly_shortlisted_confirmed_hits"] <= a["newly_shortlisted_hits_failure_bounds"][1]

    pc = oc["primary_comparison"]
    assert pc["paired_diff_newly_shortlisted_hits"] == 314.0
    assert pc["paired_diff_failure_bounds"] == [314, 337]
    assert pc["observed_cohort_verdict"] == "win"


def test_registered_methods_resolve():
    from auditmatml.harness import _resolve_callable_spec, ALL_REGISTERED_METHODS

    registration = json.loads(Path("dft/challenge/registration.json").read_text())
    for arm in registration["arms"]:
        assert _resolve_callable_spec(arm["callable"]) is ALL_REGISTERED_METHODS[arm["arm"]][1]


def test_offline_structure_replay(monkeypatch):
    monkeypatch.syspath_prepend("experiments/applications")
    import crystal_screen_sweep as sweep

    def forbid_live_run(*args, **kwargs):
        pytest.fail("Archived replay tried to launch a calculation")

    monkeypatch.setattr(SubsystemHullEndpoint, "_relax_one_private", forbid_live_run)
    ledger = sweep._build_qe484_cached_ledger()
    candidates = pd.read_csv("results/challenge/candidate_evaluations.csv")
    assert list(ledger["target_ids"]) == candidates.id.tolist()
    np.testing.assert_array_equal(ledger["resolved"], candidates.qe_resolved)
    np.testing.assert_array_equal(ledger["y_oracle"], candidates.confirmed_stable.fillna(0))
    assert sum(ledger["sid_cost"].values()) == pytest.approx(458.2564, abs=0.0001)
    assert len(ledger["sid_failed"]) == 6


def test_incomplete_structure_archive_is_rejected(tmp_path, monkeypatch):
    import gzip
    from types import SimpleNamespace

    monkeypatch.syspath_prepend("experiments/applications")
    from crystal_screen_sweep import _restore_qe_archive

    archive = tmp_path / "partial.json.gz"
    archive.write_bytes(gzip.compress(b"[]"))
    with pytest.raises(ValueError, match="every registered structure"):
        _restore_qe_archive(SimpleNamespace(private_by_id={"missing": {}}), archive)
