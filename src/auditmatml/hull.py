"""Convex hulls from formation energies, one chemical system at a time.

A reference set is a table of (formula, formation energy per atom). Energy
above hull for a query is computed against the hull of every reference entry
whose elements lie inside the query's chemical system, with the elements
themselves at zero. This is Theorem 3's fixed reference set A in code.
"""

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import numpy as np


def chemsys(formula):
    from pymatgen.core import Composition

    return "-".join(sorted(el.symbol for el in Composition(formula).elements))


def _subsystems(system):
    els = system.split("-")
    for r in range(1, len(els) + 1):
        for combo in combinations(els, r):
            yield "-".join(sorted(combo))


class ReferenceHull:
    """Reference entries grouped by chemical system, ready for lookups."""

    def __init__(self, formulas, e_form_per_atom):
        from pymatgen.core import Composition

        self.by_system = {}
        for f, e in zip(formulas, e_form_per_atom):
            if not np.isfinite(e):
                continue
            comp = Composition(f)
            self.by_system.setdefault(chemsys(f), []).append((comp, float(e) * comp.num_atoms))

    def entries_for(self, system):
        from pymatgen.core import Composition
        from pymatgen.entries.computed_entries import ComputedEntry

        out = [ComputedEntry(Composition(el), 0.0) for el in system.split("-")]
        for sub in _subsystems(system):
            for comp, energy in self.by_system.get(sub, ()):
                out.append(ComputedEntry(comp, energy))
        return out

    def e_above_hull(self, formulas, e_form_per_atom):
        """Energy above the reference hull for each query, in eV/atom."""
        from pymatgen.analysis.phase_diagram import PhaseDiagram
        from pymatgen.core import Composition
        from pymatgen.entries.computed_entries import ComputedEntry

        formulas, e_form_per_atom = list(formulas), np.asarray(e_form_per_atom, float)
        groups = {}
        for i, f in enumerate(formulas):
            groups.setdefault(chemsys(f), []).append(i)
        result = np.full(len(formulas), np.nan)
        for system, idx in groups.items():
            pd_ = PhaseDiagram(self.entries_for(system))
            for i in idx:
                comp = Composition(formulas[i])
                entry = ComputedEntry(comp, e_form_per_atom[i] * comp.num_atoms)
                result[i] = pd_.get_e_above_hull(entry, allow_negative=True)
        return result


def phase_separation_energy(ref, formulas, e_form_per_atom, extra_formulas, extra_energies):
    """Decomposition margin per atom for queries that sit on a hull built from the
    reference plus the extra entries (the queries themselves among them). Negative
    for hull points: the energy below the hull of all other entries."""
    from pymatgen.analysis.phase_diagram import PhaseDiagram
    from pymatgen.core import Composition
    from pymatgen.entries.computed_entries import ComputedEntry

    groups = {}
    for i, f in enumerate(formulas):
        groups.setdefault(chemsys(f), []).append(i)
    extra_by_system = {}
    for f, e in zip(extra_formulas, extra_energies):
        comp = Composition(f)
        extra_by_system.setdefault(chemsys(f), []).append(ComputedEntry(comp, float(e) * comp.num_atoms))
    result = np.full(len(formulas), np.nan)
    for system, idx in groups.items():
        entries = ref.entries_for(system)
        for sub in _subsystems(system):
            entries += extra_by_system.get(sub, [])
        pd_ = PhaseDiagram(entries)
        for i in idx:
            comp = Composition(formulas[i])
            entry = ComputedEntry(comp, e_form_per_atom[i] * comp.num_atoms)
            result[i] = pd_.get_phase_separation_energy(entry, stable_only=False)
    return result


def _worker(args):
    ref, formulas, energies = args
    return ref.e_above_hull(formulas, energies)


def e_above_hull_parallel(ref, formulas, e_form_per_atom, chunks=64):
    """Split queries by chemical system across processes."""
    formulas, e_form_per_atom = np.asarray(formulas, dtype=object), np.asarray(e_form_per_atom, float)
    systems = np.array([chemsys(f) for f in formulas])
    order = np.argsort(systems, kind="stable")
    parts = np.array_split(order, chunks)
    out = np.full(len(formulas), np.nan)
    with ProcessPoolExecutor() as ex:
        for part, res in zip(parts, ex.map(_worker, [(ref, formulas[p], e_form_per_atom[p]) for p in parts])):
            out[part] = res
    return out


def own_system_e_hull(ref, formulas, e_form_per_atom):
    """Energy above the hull of the reference plus the query's own exact
    chemical system (all queries in that system are added). The label a
    campaign has once it relaxes a whole system."""
    from pymatgen.analysis.phase_diagram import PhaseDiagram
    from pymatgen.core import Composition
    from pymatgen.entries.computed_entries import ComputedEntry

    formulas, e_form_per_atom = list(formulas), np.asarray(e_form_per_atom, float)
    groups = {}
    for i, f in enumerate(formulas):
        groups.setdefault(chemsys(f), []).append(i)
    out = np.full(len(formulas), np.nan)
    for system, idx in groups.items():
        extra = []
        for i in idx:
            comp = Composition(formulas[i])
            extra.append(ComputedEntry(comp, e_form_per_atom[i] * comp.num_atoms))
        pd_ = PhaseDiagram(ref.entries_for(system) + extra)
        for i, entry in zip(idx, extra):
            out[i] = pd_.get_e_above_hull(entry, allow_negative=True)
    return out


def subsystem_e_hull(ref, formulas, e_form_per_atom):
    """Energy above the hull of the reference plus every pool member whose
    chemical system is a subset of the query's chemical system. By convexity on
    the composition simplex, this equals the full merged-pool hull distance."""
    from pymatgen.analysis.phase_diagram import PhaseDiagram
    from pymatgen.core import Composition
    from pymatgen.entries.computed_entries import ComputedEntry

    formulas, e_form_per_atom = list(formulas), np.asarray(e_form_per_atom, float)
    groups = {}
    entries_by_sys = {}
    for i, f in enumerate(formulas):
        sys_ = chemsys(f)
        groups.setdefault(sys_, []).append(i)
        comp = Composition(f)
        entries_by_sys.setdefault(sys_, []).append(ComputedEntry(comp, float(e_form_per_atom[i]) * comp.num_atoms))
    out = np.full(len(formulas), np.nan)
    for system, idx in groups.items():
        extra = []
        for sub in _subsystems(system):
            extra.extend(entries_by_sys.get(sub, ()))
        pd_ = PhaseDiagram(ref.entries_for(system) + extra)
        for i in idx:
            comp = Composition(formulas[i])
            entry = ComputedEntry(comp, float(e_form_per_atom[i]) * comp.num_atoms)
            out[i] = pd_.get_e_above_hull(entry, allow_negative=True)
    return out


def pool_aware_score(ref, formulas, pred_e_form):
    """Predicted energy above the hull of the reference plus every pool
    member's predicted energy, with the decomposition margin as tiebreak on
    the hull. Lower is better. Label-free."""
    formulas, pred_e_form = list(formulas), np.asarray(pred_e_form, float)
    joint = ReferenceHull([], [])
    joint.by_system = {k: list(v) for k, v in ref.by_system.items()}
    from pymatgen.core import Composition

    for f, e in zip(formulas, pred_e_form):
        comp = Composition(f)
        joint.by_system.setdefault(chemsys(f), []).append((comp, float(e) * comp.num_atoms))
    e = joint.e_above_hull(formulas, pred_e_form)
    on_hull = e <= 1e-6
    if on_hull.any():
        margin = phase_separation_energy(
            ref, [formulas[i] for i in np.nonzero(on_hull)[0]], pred_e_form[on_hull], formulas, pred_e_form
        )
        e = e.copy()
        e[on_hull] = np.minimum(margin, 0.0)
    return e
