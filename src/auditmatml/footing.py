"""Energy footings: putting predictions and labels on the same scale.

A potential trained on one database predicts on that database's footing. When the
campaign's labels come from another code or database and no raw total energies are
available to substitute, the two scales differ by an error that is close to linear in
composition. The bridge fits that error on phases computed in both footings, before
any candidate is drawn, so the corrected score is fixed before the audit and Theorem 1
applies as it stands.
"""

import numpy as np


def composition_matrix(formulas):
    """Atomic fractions, one column per element present in any formula."""
    from pymatgen.core import Composition

    fr = [Composition(f).fractional_composition.get_el_amt_dict() for f in formulas]
    els = sorted({e for d in fr for e in d})
    col = {e: j for j, e in enumerate(els)}
    X = np.zeros((len(fr), len(els)))
    for i, d in enumerate(fr):
        for e, x in d.items():
            X[i, col[e]] = x
    return X, els


def footing_bridge(formulas, e_target, e_base, ridge=10.0, clip=0.3, huber=0.1, rounds=3):
    """Per-element offset beta with e_target - e_base ~ X beta on phases known in both.

    Pairs whose difference lies more than `clip` from the median are dropped (failed or
    mismatched calculations), and the ridge fit is repeated `rounds` times on the pairs
    within `huber` of the current fit. Returns {element: offset} and the residual RMSE
    before and after on the retained pairs.
    """
    r = np.asarray(e_target, float) - np.asarray(e_base, float)
    ok = np.isfinite(r)
    ok &= np.abs(r - np.median(r[ok])) < clip
    X, els = composition_matrix([f for f, k in zip(formulas, ok) if k])
    r = r[ok]
    I = ridge * np.eye(X.shape[1])
    beta = np.linalg.solve(X.T @ X + I, X.T @ r)
    for _ in range(rounds):
        keep = np.abs(r - X @ beta) < huber
        beta = np.linalg.solve(X[keep].T @ X[keep] + I, X[keep].T @ r[keep])
    rmse = (float(np.sqrt(np.mean(r**2))), float(np.sqrt(np.mean((r - X @ beta) ** 2))))
    return dict(zip(els, beta)), rmse


def apply_bridge(formulas, beta):
    """The per-formula offset sum_e x_e beta_e; elements absent from the fit get zero."""
    X, els = composition_matrix(formulas)
    b = np.array([beta.get(e, 0.0) for e in els])
    return X @ b


def mp2020_compatibility_shift(formulas):
    """Deterministic per-atom MaterialsProject2020Compatibility shift (in eV/atom).

    Uses zero target-hull labels: evaluates published MP2020 anion, GGA/GGA+U mixing,
    and diatomic gas corrections on each unique formula so MP2020-corrected formation
    energies can be placed onto uncorrected PBE convex hulls before any audit draw.
    """
    import warnings

    from pymatgen.core import Composition
    from pymatgen.entries.compatibility import MaterialsProject2020Compatibility
    from pymatgen.entries.computed_entries import ComputedEntry

    formulas = list(formulas)
    uniq = sorted(set(formulas))
    compat = MaterialsProject2020Compatibility(check_potcar=False)
    cache = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for f in uniq:
            comp = Composition(f)
            entry = ComputedEntry(comp, 0.0, parameters={"run_type": "GGA", "hubbards": {}, "potcar_symbols": []})
            proc = compat.process_entry(entry, clean=True)
            cache[f] = 0.0 if proc is None else float(proc.correction / comp.num_atoms)
    return np.array([cache[f] for f in formulas], dtype=float)


def filter_mp2020_compatible(records, compat=None):
    """Pre-draw deterministic filter removing Hubbard-U incompatible fluorides/oxides.

    In `MaterialsProject2020Compatibility`, pure-GGA entries mixing fluoride with a
    GGA+U transition metal (such as Mo-F or W-F) return `None` from `process_entry`,
    which would drop the anion correction. Filtering depends strictly on formula
    composition before any draw, preserving Theorem 1.
    Returns `(kept_records, dropped_ids)`.
    """
    import warnings

    from pymatgen.core import Composition
    from pymatgen.entries.compatibility import MaterialsProject2020Compatibility
    from pymatgen.entries.computed_entries import ComputedEntry

    compat = compat or MaterialsProject2020Compatibility(check_potcar=False)
    ok_by_formula = {}
    kept, dropped = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for r in records:
            f = str(r["formula"])
            if f not in ok_by_formula:
                comp = Composition(f)
                ent = ComputedEntry(comp, 0.0, parameters={"run_type": "GGA", "hubbards": {}, "potcar_symbols": []})
                ok_by_formula[f] = compat.process_entry(ent, clean=True) is not None
            if ok_by_formula[f]:
                kept.append(r)
            else:
                dropped.append(str(r["id"]))
    return kept, dropped


def gnome_bridged_score(formulas, e_claim_vs_alex, e_decomp_mp_oqmd):
    """Label-free GNoME score bridged onto uncorrected PBE convex hulls.

    Subtracts the published MP2020 compatibility shift from `e_claim_vs_alex` and
    penalises cross-database epistemic discrepancy against the pre-audit MP+OQMD
    decomposition energy (`|e_bridged - e_decomp_mp_oqmd|`), using zero Alexandria
    target-hull labels so Theorem 1 and Corollary 1 hold identically.
    """
    e_bridged = np.asarray(e_claim_vs_alex, float) - mp2020_compatibility_shift(formulas)
    discrepancy = np.abs(e_bridged - np.asarray(e_decomp_mp_oqmd, float))
    return -(e_bridged + discrepancy)

