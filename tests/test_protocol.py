import numpy as np
import pytest

pytest.importorskip("pymatgen")

from auditmatml.hull import ReferenceHull, chemsys, own_system_e_hull, subsystem_e_hull
from auditmatml.protocol import run_round

ELEMENTS = ["Li", "Na", "Mg", "Al", "Si", "O", "S", "Cl", "Fe", "Cu"]


def synthetic_campaign(seed, N=1500, n_ref=300):
    """Random binary and ternary candidates with a hidden DFT truth."""
    rng = np.random.default_rng(seed)

    def formula():
        els = rng.choice(ELEMENTS, size=rng.integers(2, 4), replace=False)
        counts = rng.integers(1, 4, size=len(els))
        return " ".join(f"{e}{c}" for e, c in zip(els, counts))

    ref_f = [formula() for _ in range(n_ref)]
    ref_e = rng.uniform(-2.0, 0.0, n_ref)
    ref = ReferenceHull(ref_f, ref_e)
    pool_f = [formula() for _ in range(N)]
    truth = rng.uniform(-2.5, 0.2, N)
    pred = truth + rng.normal(0, 0.08, N)  # a good but imperfect potential
    return ref, pool_f, truth, pred


def test_round_runs_and_controls_fdr_on_the_own_system_label():
    ref, formulas, truth, pred = synthetic_campaign(0)
    y_true = (own_system_e_hull(ref, formulas, truth) <= 1e-6).astype(int)
    fdp, sizes = [], []
    for seed in range(8):
        rng = np.random.default_rng(seed)
        rd = run_round(formulas, pred, ref, lambda ids: truth[ids], n_labels=150, q_max=0.1, rng=rng,
                       envelope_draws=200)
        assert rd.level in (0.1, 0.2)
        assert not set(rd.certified) & set(rd.audited)
        assert all(y_true[i] == 1 for i in set(rd.certified) & set(rd.relaxed))
        assert not set(rd.free_discoveries) & set(rd.certified)
        sizes.append(len(rd.certified))
        fdp.append(1 - y_true[rd.certified].mean() if len(rd.certified) else 0.0)
        assert np.all(rd.bound_fdp <= 1.0) and len(rd.bound_cuts) == len(rd.bound_fdp)
        assert all(y_true[i] == 1 for i in rd.free_discoveries)
    assert np.mean(sizes) > 0
    assert np.mean(fdp) <= 0.2 + 0.1


def test_reference_after_round_contains_relaxed_systems():
    ref, formulas, truth, pred = synthetic_campaign(1, N=600, n_ref=100)
    rd = run_round(formulas, pred, ref, lambda ids: truth[ids], n_labels=60, q_max=0.1,
                   rng=np.random.default_rng(0), envelope_draws=100)
    sys_relaxed = {chemsys(formulas[i]) for i in rd.relaxed}
    assert all(s in rd.reference_after.by_system for s in sys_relaxed)
    assert len(rd.dft_e_form) == len(rd.relaxed)


def test_exact_feasibility_and_one_per_system_outputs():
    ref, formulas, truth, pred = synthetic_campaign(2)
    y_true = (own_system_e_hull(ref, formulas, truth) <= 1e-6).astype(int)
    systems = np.array([chemsys(f) for f in formulas])
    for seed in range(4):
        rd = run_round(formulas, pred, ref, lambda ids: truth[ids], n_labels=150, q_max=0.1,
                       rng=np.random.default_rng(seed), envelope_draws=100)
        assert 0.0 <= rd.p_reach <= 1.0
        assert 0 <= rd.forecast_95 <= len(rd.test)
        # one structure per chemical system, none audited
        assert len(set(systems[rd.one_per_system])) == len(rd.one_per_system)
        assert not set(rd.one_per_system) & set(rd.audited)
        old = run_round(formulas, pred, ref, lambda ids: truth[ids], n_labels=150, q_max=0.1,
                        rng=np.random.default_rng(seed), envelope_draws=100, feasibility="bootstrap")
        assert old.level in (0.1, 0.2)


def test_new_defaults_and_a_design_model_without_pilot():
    ref, formulas, truth, pred = synthetic_campaign(3)
    y_true = (own_system_e_hull(ref, formulas, truth) <= 1e-6).astype(int)
    rd = run_round(formulas, pred, ref, lambda ids: truth[ids], n_labels=150, q_max=0.1,
                   rng=np.random.default_rng(0), envelope_draws=100)
    assert len(rd.audited) == 150 - len(rd.pilot)  # fixed-size main draw
    assert all(y_true[i] == 1 for i in set(rd.certified) & set(rd.relaxed))
    # a design model from "earlier data": no pilot, every label in the main audit
    model = 1 / (1 + np.exp((pred + 0.3) / 0.1))
    rd2 = run_round(formulas, pred, ref, lambda ids: truth[ids], n_labels=150, q_max=0.1,
                    rng=np.random.default_rng(0), envelope_draws=100, design_model=model)
    assert len(rd2.pilot) == 0 and len(rd2.audited) == 150
    assert rd2.level in (0.1, 0.2) and 0.0 <= rd2.p_reach <= 1.0
    # round 2 designed from round 1's labels (pilot and audit), no pilot
    from auditmatml.designs import carried_model

    s1 = -np.asarray(pred, float)
    lab = np.concatenate([rd.pilot, rd.audited])
    y1 = y_true[lab]
    model2 = carried_model(s1, s1[lab], y1, s1)
    rd4 = run_round(formulas, pred, ref, lambda ids: truth[ids], n_labels=150, q_max=0.1,
                    rng=np.random.default_rng(1), envelope_draws=100, design_model=model2)
    assert len(rd4.pilot) == 0 and rd4.level in (0.1, 0.2)
    assert all(y_true[i] == 1 for i in set(rd4.certified) & set(rd4.relaxed))
    # the earlier design path still runs
    rd3 = run_round(formulas, pred, ref, lambda ids: truth[ids], n_labels=150, q_max=0.1,
                    rng=np.random.default_rng(0), envelope_draws=100, screen="double", draw="poisson",
                    randomise=False)
    assert rd3.level in (0.1, 0.2)


def test_subsystem_closure_matches_final_merged_hull_identically():
    from pymatgen.analysis.phase_diagram import PhaseDiagram
    from pymatgen.core import Composition
    from pymatgen.entries.computed_entries import ComputedEntry

    ref = ReferenceHull(["Li2O", "FeO"], [-0.5, -0.4])
    # Pool contains a deep binary Li2O (-2.2 eV/atom) that undercuts ternary Li2FeO2 (-1.2 eV/atom)
    formulas = ["Li2O", "FeO", "Li2FeO2", "LiFe2O3", "CuO"]
    truth = np.array([-2.2, -0.6, -1.2, -0.9, -0.8])
    own = own_system_e_hull(ref, formulas, truth)
    sub = subsystem_e_hull(ref, formulas, truth)

    # Full merged PhaseDiagram over all elements + ref + entire pool
    els = sorted({el.symbol for f in ["Li2O", "FeO"] + formulas for el in Composition(f).elements})
    entries = [ComputedEntry(Composition(el), 0.0) for el in els]
    for sys_entries in ref.by_system.values():
        for comp, energy in sys_entries:
            entries.append(ComputedEntry(comp, energy))
    for f, e in zip(formulas, truth):
        comp = Composition(f)
        entries.append(ComputedEntry(comp, float(e) * comp.num_atoms))
    pd_full = PhaseDiagram(entries)
    full = np.array([
        pd_full.get_e_above_hull(ComputedEntry(Composition(f), float(e) * Composition(f).num_atoms), allow_negative=True)
        for f, e in zip(formulas, truth)
    ])
    assert np.allclose(sub, full, atol=1e-10)
    # Exact-system misses the pool binary Li2O undercutting ternary Li2FeO2, whereas subsystem_e_hull catches it
    assert own[2] <= 1e-6 and sub[2] > 0.1

    ref2, f2, t2, p2 = synthetic_campaign(7, N=400, n_ref=80)
    y_final = (subsystem_e_hull(ref2, f2, t2) <= 1e-6).astype(int)
    rd = run_round(f2, p2, ref2, lambda ids: t2[ids], n_labels=50, q_max=0.1,
                   rng=np.random.default_rng(7), envelope_draws=100, subsystem_closure=True)
    # Every strict-subsystem mate of any audited structure must be relaxed
    aud_sets = [set(chemsys(f2[i]).split("-")) for i in np.concatenate([rd.pilot, rd.audited])]
    expected_cl = {j for j in range(len(f2)) if any(set(chemsys(f2[j]).split("-")) <= a for a in aud_sets)}
    assert expected_cl <= set(rd.relaxed)
    assert all(y_final[i] == 1 for i in set(rd.certified) & set(rd.relaxed))

