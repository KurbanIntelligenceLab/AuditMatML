"""Metered Quantum ESPRESSO prospective multi-arm comparison harness.

Executes the exact reference callables from `auditmatml.harness` against a physical
subsystem-complete convex-hull endpoint with strict per-arm oracle isolation,
shared relaxation caching, per-arm and deduplicated core-hour accounting, locked
shortlist partitioning (`known_at_lock` vs. `newly_shortlisted`), stratified
verification planning with finite-population intervals, unresolved-failure bounds,
and tighter-setting near-hull rechecks.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import threading
import warnings

import numpy as np
import pandas as pd

from .harness import (
    BudgetExceededError,
    MeteredOracle,
    _validate_shortlist,
    method_audit_transfer,
    method_auditmatml,
    method_fixed_top_k_conformal,
    method_unscreened_conformal,
)
from .hull import _subsystems
from .qe import relax_detailed

PROSPECTIVE_ARMS = {
    "auditmatml": method_auditmatml,
    "audit_transfer": method_audit_transfer,
    "unscreened_conformal": method_unscreened_conformal,
    "fixed_top_k_conformal": method_fixed_top_k_conformal,
}


def verify_transfer_uses_prior(scores_dict: dict, source_prior: tuple[np.ndarray, np.ndarray], systems=None, budget: int = 50, q: float = 0.10, seed: int = 20261118) -> dict:
    """Confirm `source_prior` is valid and actively drives `method_audit_transfer`."""
    from .designs import carried_model

    if source_prior is None or len(source_prior) != 2:
        raise ValueError("source_prior must be a (s_src, y_src) tuple.")
    s_src = np.asarray(source_prior[0], dtype=float)
    y_src = np.asarray(source_prior[1], dtype=int)
    if len(s_src) < 20 or np.unique(y_src).size < 2:
        raise ValueError("source_prior has insufficient samples or single class.")
    s_tgt = np.asarray(scores_dict["lcb"], dtype=float)
    p_prior = np.clip(carried_model(s_src, s_src, y_src, s_tgt), 1e-5, 1.0 - 1e-5)
    prior_logit = np.log(p_prior / (1.0 - p_prior))
    if not (np.all(np.isfinite(prior_logit)) and np.ptp(prior_logit) > 0.1):
        raise RuntimeError("Constructed prior_logit is degenerate or non-finite.")

    # Verify on score-monotone synthetic labels that `method_audit_transfer` enters the
    # `prior_logit is not None` batch-pilot + recalibration path (2 batch calls vs sequential probes)
    rng = np.random.default_rng(seed)
    order = np.argsort(-s_tgt, kind="stable")
    ranks = np.empty(len(s_tgt), dtype=float)
    ranks[order] = np.linspace(0.0, 1.0, len(s_tgt))
    y_syn = (rng.uniform(size=len(s_tgt)) < (0.85 - 0.65 * ranks)).astype(int)

    batches_with, batches_without = [], []

    class _BatchProbeOracle(MeteredOracle):
        def __init__(self, log_list, *a, **kw):
            super().__init__(*a, **kw)
            self._log_list = log_list

        def query(self, indices):
            self._log_list.append(int(len(np.asarray(indices).ravel())))
            return super().query(indices)

    ora_with = _BatchProbeOracle(batches_with, y_syn, budget=budget, systems=systems, subsystem_closure=True)
    ora_without = _BatchProbeOracle(batches_without, y_syn, budget=budget, systems=systems, subsystem_closure=True)
    ctx_with = {"primary_predictor": "lcb", "lcb_predictor": "lcb", "systems": systems, "source_prior": (s_src, y_src)}
    ctx_without = {"primary_predictor": "lcb", "lcb_predictor": "lcb", "systems": systems, "source_prior": None}
    sel_with = method_audit_transfer(scores_dict, ora_with, q, seed, ctx_with)
    sel_without = method_audit_transfer(scores_dict, ora_without, q, seed, ctx_without)
    return {
        "n_source": int(len(s_src)),
        "source_pos_rate": float(y_src.mean()),
        "source_score_min": float(s_src.min()),
        "source_score_max": float(s_src.max()),
        "target_score_min": float(s_tgt.min()),
        "target_score_max": float(s_tgt.max()),
        "prior_prob_top": float(p_prior.max()),
        "prior_prob_bottom": float(p_prior.min()),
        "prior_logit_span": float(np.ptp(prior_logit)),
        "batch_sizes_with_prior": batches_with,
        "batch_sizes_without_prior": batches_without,
        "uses_prior_branch": (len(batches_with) == 2 and len(batches_without) > 2),
        "pilot_queries_differ_from_noprior": (batches_with != batches_without)
        or (not np.array_equal(ora_with.queried_indices, ora_without.queried_indices))
        or (not np.array_equal(sel_with, sel_without)),
    }


class SubsystemHullEndpoint:
    """Subsystem-complete convex-hull physical endpoint with shared QE caching.

    Separates:
      1. `targets`: selectable Challenge candidates (`0..N-1`),
      2. `private_competitors`: required private competing structures outside `targets`,
      3. `public_mp_df`: frozen public Materials Project GGA/GGA+U reference phases,
      4. `el_energies` & `beta_offset`: frozen elemental references and 420-phase bridge.
    """

    def __init__(
        self,
        targets: list[dict],
        private_competitors: list[dict],
        public_mp_df: pd.DataFrame,
        el_energies: dict[str, float],
        beta_offset: dict[str, float],
        *,
        runs_dir: str | Path | None = None,
        state_path: str | Path | None = None,
        nproc_per_job: int = 4,
        parallel_jobs: int = 5,
        timeout: int = 7200,
        tol: float = 1e-6,
        preloaded_energies: dict[str, float] | None = None,
    ):
        from pymatgen.core import Structure
        from pymatgen.entries.compatibility import MaterialsProject2020Compatibility

        self.targets = list(targets)
        self.private_competitors = list(private_competitors)
        self.public_mp_df = public_mp_df.copy()
        self.el_energies = {str(k): float(v) for k, v in el_energies.items()}
        self.beta_offset = {str(k): float(v) for k, v in beta_offset.items()}
        self.runs_dir = Path(runs_dir) if runs_dir is not None else None
        self.state_path = Path(state_path) if state_path is not None else None
        self.nproc_per_job = int(nproc_per_job)
        self.parallel_jobs = max(1, int(parallel_jobs))
        self.timeout = int(timeout)
        self.tol = float(tol)
        self.compat = MaterialsProject2020Compatibility(check_potcar=False)

        self.target_ids = [str(r["id"]) for r in self.targets]
        self.target_systems = np.array([str(r["system"]) for r in self.targets], dtype=object)

        # Unified private structure registry (targets + outside-selectable private competitors)
        self.private_by_id: dict[str, dict] = {}
        for r in self.targets:
            self.private_by_id[str(r["id"])] = {**r, "inventory": "selectable_target"}
        for r in self.private_competitors:
            sid = str(r["id"])
            if sid not in self.private_by_id:
                self.private_by_id[sid] = {**r, "inventory": "private_competitor"}

        self._structures_cache: dict[str, object] = {
            sid: Structure.from_dict(rec["structure"])
            for sid, rec in self.private_by_id.items()
            if "structure" in rec and rec["structure"] is not None
        }

        self.private_ids_by_sys: dict[str, list[str]] = {}
        for sid, rec in self.private_by_id.items():
            self.private_ids_by_sys.setdefault(str(rec["system"]), []).append(sid)
        for sys_k in self.private_ids_by_sys:
            self.private_ids_by_sys[sys_k].sort()

        self.mp_by_sys: dict[str, list[tuple[str, str, float]]] = {}
        for row in self.public_mp_df.itertuples():
            mid = str(getattr(row, "material_id", ""))
            self.mp_by_sys.setdefault(str(row.system), []).append(
                (mid, str(row.formula), float(row.formation_energy_per_atom))
            )

        self._lock = threading.Lock()
        self.energies: dict[str, float] = {}
        self.run_records: dict[str, dict] = {}
        self.unresolved_failures: dict[str, dict] = {}
        self.arm_required_structures: dict[str, set[str]] = {}

        if preloaded_energies is not None:
            for k, v in preloaded_energies.items():
                self.energies[str(k)] = float(v)
                self.run_records.setdefault(
                    str(k),
                    {"id": str(k), "energy_per_atom_ev": float(v), "converged": True, "core_hours": 0.0, "wall_seconds": 0.0},
                )

        if self.state_path is not None and self.state_path.exists():
            saved = json.loads(self.state_path.read_text())
            for k, v in saved.get("energies", {}).items():
                if v is not None:
                    self.energies[str(k)] = float(v)
            for k, v in saved.get("run_records", {}).items():
                self.run_records[str(k)] = dict(v)
            for k, v in saved.get("unresolved_failures", {}).items():
                self.unresolved_failures[str(k)] = dict(v)

    @property
    def pool_size(self) -> int:
        return len(self.targets)

    def _persist_state(self) -> None:
        if self.state_path is None:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "energies": self.energies,
            "run_records": self.run_records,
            "unresolved_failures": self.unresolved_failures,
        }
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2))
        tmp.replace(self.state_path)

    def closure_structure_ids(self, target_idx: int) -> list[str]:
        """All private structure IDs (targets + outside competitors) in `target_idx`'s subsystem closure."""
        sys_str = str(self.target_systems[int(target_idx)])
        subs = _subsystems(sys_str)
        out = []
        for sub in subs:
            out.extend(self.private_ids_by_sys.get(sub, ()))
        return sorted(set(out))

    def _relax_one_private(self, sid: str, cache_prefix: str = "cand", workdir: Path | None = None, tight: bool = False) -> tuple[str, float | None, dict]:
        with self._lock:
            if not tight and sid in self.energies:
                return sid, self.energies[sid], self.run_records.get(sid, {"id": sid, "core_hours": 0.0, "wall_seconds": 0.0})
            if not tight and sid in self.unresolved_failures:
                return sid, None, self.unresolved_failures[sid]

        wdir = workdir if workdir is not None else self.runs_dir
        if wdir is None:
            raise RuntimeError(f"Structure '{sid}' not in preloaded energies and runs_dir is None.")
        struct = self._structures_cache[sid]
        run_name = f"{cache_prefix}_{sid}"
        try:
            meta = relax_detailed(
                struct,
                run_name,
                wdir,
                nproc=self.nproc_per_job,
                magnetic=False,
                timeout=self.timeout,
                tight=tight,
                max_retries=1,
                clean_scratch=True,
            )
            e_pa = float(meta["energy_per_atom_ev"])
            rec = {"id": sid, "cache_key": run_name, **meta}
            if not tight:
                with self._lock:
                    self.energies[sid] = e_pa
                    self.run_records[sid] = rec
                    self._persist_state()
            return sid, e_pa, rec
        except Exception as exc:
            fail_path = Path(wdir) / run_name / "failed_meta.json"
            fmeta = json.loads(fail_path.read_text()) if fail_path.exists() else {"error": str(exc), "core_hours": 0.0, "wall_seconds": 0.0}
            rec = {"id": sid, "cache_key": run_name, "converged": False, **fmeta}
            if not tight:
                with self._lock:
                    self.unresolved_failures[sid] = rec
                    self._persist_state()
            return sid, None, rec

    def ensure_structures_relaxed(self, sids: list[str]) -> None:
        """Relax all uncached structure IDs in `sids` using up to `parallel_jobs` workers."""
        with self._lock:
            todo = [sid for sid in sorted(set(sids)) if (sid not in self.energies) and (sid not in self.unresolved_failures)]
        if not todo:
            return
        if self.parallel_jobs <= 1 or len(todo) == 1:
            for sid in todo:
                self._relax_one_private(sid)
            return
        with ThreadPoolExecutor(max_workers=min(self.parallel_jobs, len(todo))) as ex:
            futs = [ex.submit(self._relax_one_private, sid) for sid in todo]
            for f in as_completed(futs):
                f.result()

    def bridged_formation_energy_per_atom(self, sid: str, e_total_per_atom: float, structure=None) -> float:
        """MP2020-corrected + 420-phase elemental-offset formation energy per atom (eV/atom)."""
        from pymatgen.entries.computed_entries import ComputedStructureEntry

        s = structure if structure is not None else self._structures_cache[sid]
        c = s.composition
        form = float(e_total_per_atom) - sum(
            c.get_atomic_fraction(e) * self.el_energies[e.symbol] for e in c.elements
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            entry = ComputedStructureEntry(
                s,
                float(e_total_per_atom) * len(s),
                parameters={"run_type": "GGA", "hubbards": {}, "potcar_symbols": []},
            )
            try:
                pr = self.compat.process_entry(entry, clean=True)
                corr = float(pr.correction / len(s)) if pr is not None else 0.0
            except Exception:
                corr = 0.0
        offset = sum(c.get_atomic_fraction(e) * self.beta_offset.get(e.symbol, 0.0) for e in c.elements)
        return float(form + corr - offset)

    def hull_evaluation(self, target_idx: int, energy_override: dict[str, float] | None = None) -> dict:
        """Evaluate target `target_idx` against the frozen MP + private subsystem-complete hull."""
        from pymatgen.analysis.phase_diagram import PhaseDiagram
        from pymatgen.core import Composition
        from pymatgen.entries.computed_entries import ComputedEntry

        i = int(target_idx)
        tid = self.target_ids[i]
        sys_str = str(self.target_systems[i])
        subs = list(_subsystems(sys_str))
        els = sys_str.split("-")
        e_map = self.energies if energy_override is None else energy_override

        entries = [ComputedEntry(Composition(e), 0.0, entry_id=f"el:{e}") for e in els]
        for sub in subs:
            for mid, form_str, ef_pa in self.mp_by_sys.get(sub, ()):
                comp = Composition(form_str)
                entries.append(ComputedEntry(comp, float(ef_pa) * comp.num_atoms, entry_id=f"mp:{mid}"))

        closure_sids = self.closure_structure_ids(i)
        missing = [sid for sid in closure_sids if sid not in e_map]
        if missing:
            return {
                "target_idx": i,
                "id": tid,
                "system": sys_str,
                "resolved": False,
                "missing_structures": missing,
                "label": 0,
                "label_lo": 0,
                "label_hi": 1,
                "e_above_hull_ev_atom": None,
                "e_form_bridged_ev_atom": None,
                "decomp_competitors": [],
            }

        me_entry = None
        me_ef = None
        extra = []
        for sid in closure_sids:
            s_obj = self._structures_cache[sid]
            ef_pa = self.bridged_formation_energy_per_atom(sid, e_map[sid], structure=s_obj)
            ent = ComputedEntry(s_obj.composition, ef_pa * s_obj.num_sites, entry_id=sid)
            extra.append(ent)
            if sid == tid:
                me_entry = ent
                me_ef = ef_pa

        pd_ = PhaseDiagram(entries + extra)
        decomp, ehull = pd_.get_decomp_and_e_above_hull(me_entry, allow_negative=True)
        # Signed distance relative to hull excluding self
        others = [x for x in (entries + extra) if x.entry_id != tid]
        ehull_signed = float(PhaseDiagram(others).get_e_above_hull(me_entry, allow_negative=True))
        comp_ids = sorted(str(k.entry_id) for k, w in decomp.items() if w > 1e-6 and str(k.entry_id) != tid)
        y_val = int(ehull_signed <= self.tol)
        return {
            "target_idx": i,
            "id": tid,
            "system": sys_str,
            "resolved": True,
            "missing_structures": [],
            "label": y_val,
            "label_lo": y_val,
            "label_hi": y_val,
            "e_above_hull_ev_atom": float(ehull),
            "e_hull_signed_ev_atom": ehull_signed,
            "e_form_bridged_ev_atom": float(me_ef),
            "decomp_competitors": comp_ids,
        }

    def query_targets_for_arm(self, arm_name: str, target_indices: list[int]) -> np.ndarray:
        """Relax all required subsystem-closure structures for `target_indices`, log arm cost, and return 0/1 labels."""
        needed = []
        for idx in target_indices:
            c_ids = self.closure_structure_ids(int(idx))
            needed.extend(c_ids)
        with self._lock:
            arm_set = self.arm_required_structures.setdefault(str(arm_name), set())
            arm_set.update(needed)
        self.ensure_structures_relaxed(needed)
        out = []
        for idx in target_indices:
            ev = self.hull_evaluation(int(idx))
            out.append(int(ev["label"]))
        return np.array(out, dtype=int)

    def arm_cost_summary(self, arm_name: str) -> dict:
        sids = sorted(self.arm_required_structures.get(str(arm_name), set()))
        core_h = sum(float(self.run_records.get(s, self.unresolved_failures.get(s, {})).get("core_hours", 0.0)) for s in sids)
        wall_s = sum(float(self.run_records.get(s, self.unresolved_failures.get(s, {})).get("wall_seconds", 0.0)) for s in sids)
        n_unres = sum(1 for s in sids if s in self.unresolved_failures)
        return {
            "arm": str(arm_name),
            "required_structures": len(sids),
            "core_hours": round(core_h, 4),
            "wall_seconds_sum": round(wall_s, 2),
            "unresolved_structures": int(n_unres),
            "structure_ids": sids,
        }


class QEMeteredOracle:
    """Per-arm isolated metered oracle matching `MeteredOracle` exactly."""

    def __init__(self, endpoint: SubsystemHullEndpoint, budget: int, arm_name: str):
        self._endpoint = endpoint
        self._n_total = endpoint.pool_size
        self._budget = int(budget)
        self._arm_name = str(arm_name)
        queried: dict[int, int] = {}
        batches: list[list[int]] = []

        def _query_impl(indices) -> np.ndarray:
            idx = np.asarray(indices, dtype=int).ravel()
            batches.append([int(x) for x in idx.tolist()])
            if len(idx) == 0:
                return np.zeros(0, dtype=int)
            if (idx < 0).any() or (idx >= self._n_total).any():
                raise IndexError("Oracle query index out of pool bounds.")
            new_keys = sorted({int(i) for i in idx.tolist() if int(i) not in queried})
            if len(queried) + len(new_keys) > self._budget:
                raise BudgetExceededError(
                    f"Query of {len(new_keys)} new labels exceeds remaining budget "
                    f"{self._budget - len(queried)} (budget={self._budget})."
                )
            if new_keys:
                y_new = self._endpoint.query_targets_for_arm(self._arm_name, new_keys)
                for k, yv in zip(new_keys, y_new.tolist()):
                    queried[int(k)] = int(yv)
            return np.array([queried[int(i)] for i in idx.tolist()], dtype=int)

        self._query_impl = _query_impl
        self._queried_items = lambda: dict(queried)
        self._batches = lambda: list(batches)

    @property
    def pool_size(self) -> int:
        return self._n_total

    @property
    def budget(self) -> int:
        return self._budget

    @property
    def spent(self) -> int:
        return len(self._queried_items())

    @property
    def remaining(self) -> int:
        return self._budget - self.spent

    @property
    def queried_indices(self) -> np.ndarray:
        q = self._queried_items()
        return np.array(sorted(q.keys()), dtype=int) if q else np.zeros(0, dtype=int)

    @property
    def audited_hits(self) -> int:
        return int(sum(self._queried_items().values()))

    @property
    def query_batches(self) -> list[list[int]]:
        return self._batches()

    def query(self, indices) -> np.ndarray:
        return self._query_impl(indices)


def run_arm_and_lock(
    arm_name: str,
    scores_dict: dict,
    endpoint: SubsystemHullEndpoint,
    budget: int,
    q: float,
    seed: int,
    source_prior=None,
) -> dict:
    """Execute one callable from `PROSPECTIVE_ARMS` via an isolated `QEMeteredOracle` and lock its list."""
    fn = PROSPECTIVE_ARMS[str(arm_name)]
    ora = QEMeteredOracle(endpoint, budget=budget, arm_name=arm_name)
    ctx = {
        "primary_predictor": "lcb",
        "lcb_predictor": "lcb",
        "systems": endpoint.target_systems,
        "source_prior": source_prior,
    }
    raw_sel = _validate_shortlist(fn(scores_dict, ora, float(q), int(seed), ctx), ora, endpoint.pool_size)
    locked_idx = np.array(sorted(set(int(x) for x in raw_sel.tolist())), dtype=int)

    # Identify labels already known at lock strictly from THIS arm's own authorized relaxations
    arm_relaxed_sids = set(endpoint.arm_required_structures.get(str(arm_name), set()))
    known_at_lock = []
    newly_shortlisted = []
    known_labels = {}
    for j in locked_idx.tolist():
        c_sids = set(endpoint.closure_structure_ids(int(j)))
        if c_sids <= arm_relaxed_sids:
            known_at_lock.append(int(j))
            ev_j = endpoint.hull_evaluation(int(j))
            known_labels[int(j)] = int(ev_j["label"]) if ev_j["resolved"] else None
        else:
            newly_shortlisted.append(int(j))

    cost = endpoint.arm_cost_summary(arm_name)
    return {
        "arm": str(arm_name),
        "budget": int(budget),
        "q": float(q),
        "seed": int(seed),
        "queries_spent": int(ora.spent),
        "audited_hits": int(ora.audited_hits),
        "queried_indices": [int(x) for x in ora.queried_indices.tolist()],
        "queried_ids": [endpoint.target_ids[int(x)] for x in ora.queried_indices.tolist()],
        "query_batches": ora.query_batches,
        "locked_indices": [int(x) for x in locked_idx.tolist()],
        "locked_ids": [endpoint.target_ids[int(x)] for x in locked_idx.tolist()],
        "known_at_lock_indices": known_at_lock,
        "known_at_lock_ids": [endpoint.target_ids[int(x)] for x in known_at_lock],
        "known_at_lock_labels": {endpoint.target_ids[int(k)]: v for k, v in known_labels.items()},
        "newly_shortlisted_indices": newly_shortlisted,
        "newly_shortlisted_ids": [endpoint.target_ids[int(x)] for x in newly_shortlisted],
        "audit_cost": cost,
    }


def build_verification_plan(
    locked_arms: dict[str, dict],
    endpoint: SubsystemHullEndpoint,
    max_verify_structures: int = 700,
    seed: int = 20261118,
) -> dict:
    """Build pre-registered verification design over the union of newly shortlisted candidates.

    Prioritizes all IDs in `newly_shortlisted(auditmatml) ^ newly_shortlisted(audit_transfer)`
    (Stratum 1, since common hits cancel in the primary difference), followed by remaining
    union candidates (Stratum 2). When total uncached structures across the union is at most
    `max_verify_structures`, verifies 100% exhaustively (`inclusion_prob = 1.0`).
    """
    already_cached = set(endpoint.energies.keys()) | set(endpoint.unresolved_failures.keys())
    new_sets = {k: set(v["newly_shortlisted_indices"]) for k, v in locked_arms.items()}
    union_all = sorted(set().union(*new_sets.values()))

    prim_a = new_sets.get("auditmatml", set())
    prim_b = new_sets.get("audit_transfer", set())
    stratum_1 = sorted(prim_a ^ prim_b)
    stratum_2 = sorted(set(union_all) - set(stratum_1))

    all_needed_sids = set()
    for j in union_all:
        all_needed_sids.update(endpoint.closure_structure_ids(int(j)))
    uncached_all = sorted(all_needed_sids - already_cached)

    if len(uncached_all) <= int(max_verify_structures):
        return {
            "mode": "exhaustive_union",
            "max_verify_structures": int(max_verify_structures),
            "union_newly_shortlisted_count": len(union_all),
            "uncached_structures_needed": len(uncached_all),
            "stratum_1_primary_unique": stratum_1,
            "stratum_2_remaining": stratum_2,
            "selected_stratum_1": stratum_1,
            "selected_stratum_2": stratum_2,
            "pi_stratum_1": 1.0,
            "pi_stratum_2": 1.0,
        }

    # Registered Horvitz-Thompson SRSWOR fallback if uncached structures exceed cap
    rng = np.random.default_rng([int(seed), 909])
    avg_new_per_cand = max(1.0, len(uncached_all) / max(len(union_all), 1))
    target_cap = max(10, int(int(max_verify_structures) / avg_new_per_cand))
    if len(stratum_1) <= target_cap:
        sel_1 = stratum_1
        pi_1 = 1.0
        rem_cap = target_cap - len(sel_1)
        if rem_cap >= len(stratum_2):
            sel_2 = stratum_2
            pi_2 = 1.0
        elif rem_cap > 0 and len(stratum_2) > 0:
            sel_2 = sorted(int(x) for x in rng.choice(stratum_2, size=rem_cap, replace=False).tolist())
            pi_2 = float(rem_cap) / float(len(stratum_2))
        else:
            sel_2 = []
            pi_2 = 0.0
    else:
        sel_1 = sorted(int(x) for x in rng.choice(stratum_1, size=target_cap, replace=False).tolist())
        pi_1 = float(target_cap) / float(len(stratum_1))
        sel_2 = []
        pi_2 = 0.0

    return {
        "mode": "stratified_srswor",
        "max_verify_structures": int(max_verify_structures),
        "union_newly_shortlisted_count": len(union_all),
        "uncached_structures_needed": len(uncached_all),
        "stratum_1_primary_unique": stratum_1,
        "stratum_2_remaining": stratum_2,
        "selected_stratum_1": sel_1,
        "selected_stratum_2": sel_2,
        "pi_stratum_1": pi_1,
        "pi_stratum_2": pi_2,
    }


def _srswor_total_ci(y_sample: np.ndarray, N_stratum: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Horvitz-Thompson total estimate and finite-population 95% CI under SRSWOR."""
    n = len(y_sample)
    if N_stratum == 0:
        return 0.0, 0.0, 0.0
    if n == 0:
        return float("nan"), 0.0, float(N_stratum)
    mean_s = float(np.mean(y_sample))
    tot_hat = float(N_stratum) * mean_s
    if n >= N_stratum:
        return tot_hat, tot_hat, tot_hat
    s2 = float(np.var(y_sample, ddof=1)) if n > 1 else 0.25
    fpc = 1.0 - (float(n) / float(N_stratum))
    var_tot = (float(N_stratum) ** 2) * fpc * s2 / float(n)
    se = float(np.sqrt(max(0.0, var_tot)))
    return tot_hat, max(0.0, tot_hat - z * se), min(float(N_stratum), tot_hat + z * se)


def evaluate_prospective_outcomes(
    locked_arms: dict[str, dict],
    verification_plan: dict,
    endpoint: SubsystemHullEndpoint,
) -> dict:
    """Verify selected shortlist targets and compute confirmed hits, FDP, intervals, bounds, and costs."""
    ver_indices = sorted(
        set(verification_plan["selected_stratum_1"]) | set(verification_plan["selected_stratum_2"])
    )
    ver_sids = []
    for j in ver_indices:
        ver_sids.extend(endpoint.closure_structure_ids(int(j)))
    endpoint.ensure_structures_relaxed(ver_sids)

    # Evaluate hull outcomes on all audited + known_at_lock + verified indices
    all_eval_indices = set(ver_indices)
    for arm_rec in locked_arms.values():
        all_eval_indices.update(arm_rec["queried_indices"])
        all_eval_indices.update(arm_rec["known_at_lock_indices"])

    eval_by_idx: dict[int, dict] = {int(j): endpoint.hull_evaluation(int(j)) for j in sorted(all_eval_indices)}

    s1_set = set(verification_plan["stratum_1_primary_unique"])
    s2_set = set(verification_plan["stratum_2_remaining"])
    sel1_set = set(verification_plan["selected_stratum_1"])
    sel2_set = set(verification_plan["selected_stratum_2"])

    arm_summaries = {}
    for arm_name, rec in locked_arms.items():
        locked_idx = [int(x) for x in rec["locked_indices"]]
        known_idx = [int(x) for x in rec["known_at_lock_indices"]]
        new_idx = [int(x) for x in rec["newly_shortlisted_indices"]]

        # Known at lock counts & bounds
        known_hits_lo = sum(int(eval_by_idx[j]["label_lo"]) for j in known_idx)
        known_hits_hi = sum(int(eval_by_idx[j]["label_hi"]) for j in known_idx)
        known_hits = sum(int(eval_by_idx[j]["label"]) for j in known_idx)
        known_unres = sum(0 if eval_by_idx[j]["resolved"] else 1 for j in known_idx)

        # Newly shortlisted stratified totals (exact when mode == exhaustive_union)
        new_s1 = [j for j in new_idx if j in s1_set]
        new_s2 = [j for j in new_idx if j in s2_set]
        obs_s1 = [j for j in new_s1 if j in sel1_set]
        obs_s2 = [j for j in new_s2 if j in sel2_set]

        y_s1 = np.array([eval_by_idx[j]["label"] for j in obs_s1], dtype=float)
        y_s2 = np.array([eval_by_idx[j]["label"] for j in obs_s2], dtype=float)
        t1_hat, t1_lo, t1_hi = _srswor_total_ci(y_s1, len(new_s1))
        t2_hat, t2_lo, t2_hi = _srswor_total_ci(y_s2, len(new_s2))

        new_hits_hat = float(t1_hat + t2_hat)
        new_hits_ci_lo = float(t1_lo + t2_lo)
        new_hits_ci_hi = float(t1_hi + t2_hi)

        # Unresolved failure bounds on observed newly shortlisted items
        new_unres = sum(0 if eval_by_idx[j]["resolved"] else 1 for j in (obs_s1 + obs_s2))
        if len(obs_s1) == len(new_s1) and len(obs_s2) == len(new_s2):
            new_hits_bound_lo = int(sum(int(eval_by_idx[j]["label_lo"]) for j in new_idx))
            new_hits_bound_hi = int(sum(int(eval_by_idx[j]["label_hi"]) for j in new_idx))
        else:
            new_hits_bound_lo = float(new_hits_ci_lo)
            new_hits_bound_hi = float(new_hits_ci_hi + new_unres)

        tot_locked = len(locked_idx)
        tot_hits_hat = float(known_hits + new_hits_hat)
        tot_hits_lo = float(known_hits_lo + new_hits_bound_lo)
        tot_hits_hi = float(known_hits_hi + new_hits_bound_hi)

        if tot_locked > 0:
            fdp_locked_hat = float((tot_locked - tot_hits_hat) / tot_locked)
            fdp_locked_lo = float(max(0.0, (tot_locked - tot_hits_hi) / tot_locked))
            fdp_locked_hi = float(min(1.0, (tot_locked - tot_hits_lo) / tot_locked))
        else:
            fdp_locked_hat = fdp_locked_lo = fdp_locked_hi = 0.0

        if len(new_idx) > 0:
            fdp_new_hat = float((len(new_idx) - new_hits_hat) / len(new_idx))
        else:
            fdp_new_hat = 0.0

        # Total arm cost if run standalone INCLUDING verification of its own newly shortlisted list
        ver_arm_sids = set(rec["audit_cost"]["structure_ids"])
        for j in (obs_s1 + obs_s2):
            ver_arm_sids.update(endpoint.closure_structure_ids(int(j)))
        arm_ver_core_h = sum(
            float(endpoint.run_records.get(s, endpoint.unresolved_failures.get(s, {})).get("core_hours", 0.0))
            for s in ver_arm_sids
        )

        arm_summaries[arm_name] = {
            "arm": arm_name,
            "queries": int(rec["queries_spent"]),
            "audited_hits": int(rec["audited_hits"]),
            "locked_shortlist_size": int(tot_locked),
            "known_at_lock_size": int(len(known_idx)),
            "known_at_lock_confirmed_hits": int(known_hits),
            "previously_unmeasured_shortlist_size": int(len(new_idx)),
            "newly_shortlisted_verified_count": int(len(obs_s1) + len(obs_s2)),
            "newly_shortlisted_confirmed_hits": new_hits_hat,
            "newly_shortlisted_hits_ci95": [new_hits_ci_lo, new_hits_ci_hi],
            "newly_shortlisted_hits_failure_bounds": [new_hits_bound_lo, new_hits_bound_hi],
            "total_locked_confirmed_hits": tot_hits_hat,
            "total_locked_hits_failure_bounds": [tot_hits_lo, tot_hits_hi],
            "realized_fdp_locked": round(fdp_locked_hat, 6),
            "realized_fdp_locked_bounds": [round(fdp_locked_lo, 6), round(fdp_locked_hi, 6)],
            "realized_fdp_newly_shortlisted": round(fdp_new_hat, 6),
            "unresolved_failures_in_shortlist": int(known_unres + new_unres),
            "audit_only_structures": int(rec["audit_cost"]["required_structures"]),
            "audit_only_core_hours": float(rec["audit_cost"]["core_hours"]),
            "audit_plus_verify_structures": int(len(ver_arm_sids)),
            "audit_plus_verify_core_hours": round(arm_ver_core_h, 4),
        }

    # Primary outcome: paired difference AuditMatML minus audit_transfer in newly shortlisted confirmed hits
    a_new = set(locked_arms["auditmatml"]["newly_shortlisted_indices"])
    b_new = set(locked_arms["audit_transfer"]["newly_shortlisted_indices"])
    only_a = sorted(a_new - b_new)
    only_b = sorted(b_new - a_new)
    common_ab = sorted(a_new & b_new)

    obs_only_a = [j for j in only_a if j in sel1_set]
    obs_only_b = [j for j in only_b if j in sel1_set]
    ya_u = np.array([eval_by_idx[j]["label"] for j in obs_only_a], dtype=float)
    yb_u = np.array([eval_by_idx[j]["label"] for j in obs_only_b], dtype=float)
    ta_hat, ta_lo, ta_hi = _srswor_total_ci(ya_u, len(only_a))
    tb_hat, tb_lo, tb_hi = _srswor_total_ci(yb_u, len(only_b))
    diff_hat = float(ta_hat - tb_hat)
    diff_ci_lo = float(ta_lo - tb_hi)
    diff_ci_hi = float(ta_hi - tb_lo)

    if len(obs_only_a) == len(only_a) and len(obs_only_b) == len(only_b):
        diff_bound_lo = int(sum(int(eval_by_idx[j]["label_lo"]) for j in only_a) - sum(int(eval_by_idx[j]["label_hi"]) for j in only_b))
        diff_bound_hi = int(sum(int(eval_by_idx[j]["label_hi"]) for j in only_a) - sum(int(eval_by_idx[j]["label_lo"]) for j in only_b))
    else:
        diff_bound_lo, diff_bound_hi = diff_ci_lo, diff_ci_hi

    if diff_bound_lo >= 1:
        verdict = "win"
    elif diff_bound_hi <= -1:
        verdict = "loss"
    elif diff_hat >= 1.0 and diff_bound_lo == diff_bound_hi:
        verdict = "win"
    elif diff_hat <= -1.0 and diff_bound_lo == diff_bound_hi:
        verdict = "loss"
    elif diff_hat == 0.0 and diff_bound_lo == 0 and diff_bound_hi == 0:
        verdict = "tie"
    else:
        verdict = "indeterminate_within_bounds"

    all_relaxed_sids = sorted(set(endpoint.run_records.keys()) | set(endpoint.unresolved_failures.keys()))
    audit_union_sids = sorted(set().union(*(set(r["audit_cost"]["structure_ids"]) for r in locked_arms.values())))
    dedup_audit_core_h = sum(
        float(endpoint.run_records.get(s, endpoint.unresolved_failures.get(s, {})).get("core_hours", 0.0))
        for s in audit_union_sids
    )
    dedup_total_core_h = sum(
        float(endpoint.run_records.get(s, endpoint.unresolved_failures.get(s, {})).get("core_hours", 0.0))
        for s in all_relaxed_sids
    )
    dedup_total_wall_s = sum(
        float(endpoint.run_records.get(s, endpoint.unresolved_failures.get(s, {})).get("wall_seconds", 0.0))
        for s in all_relaxed_sids
    )

    return {
        "arms": arm_summaries,
        "primary_comparison": {
            "proposed": "auditmatml",
            "primary_baseline": "audit_transfer",
            "only_auditmatml_count": len(only_a),
            "only_audit_transfer_count": len(only_b),
            "common_newly_shortlisted_count": len(common_ab),
            "only_auditmatml_confirmed_hits": ta_hat,
            "only_audit_transfer_confirmed_hits": tb_hat,
            "common_confirmed_hits": sum(int(eval_by_idx[j]["label"]) for j in common_ab if j in eval_by_idx),
            "paired_diff_newly_shortlisted_hits": diff_hat,
            "paired_diff_ci95": [diff_ci_lo, diff_ci_hi],
            "paired_diff_failure_bounds": [diff_bound_lo, diff_bound_hi],
            "observed_cohort_verdict": verdict,
        },
        "campaign_cost": {
            "deduplicated_audit_structures": len(audit_union_sids),
            "deduplicated_audit_core_hours": round(dedup_audit_core_h, 4),
            "deduplicated_total_structures": len(all_relaxed_sids),
            "deduplicated_total_core_hours": round(dedup_total_core_h, 4),
            "deduplicated_sum_job_wall_seconds": round(dedup_total_wall_s, 2),
            "total_unresolved_structure_failures": len(endpoint.unresolved_failures),
        },
        "evaluations_by_target_idx": eval_by_idx,
    }


def run_tight_near_hull_recheck(
    outcomes: dict,
    endpoint: SubsystemHullEndpoint,
    tight_runs_dir: str | Path,
    window_ev_atom: float = 0.015,
    max_targets: int = 16,
) -> list[dict]:
    """Recheck predefined near-hull verified shortlist subset with `tight=True` and distinct `tight_cand_*` keys."""
    tight_dir = Path(tight_runs_dir)
    tight_dir.mkdir(parents=True, exist_ok=True)
    eval_map = outcomes["evaluations_by_target_idx"]

    # Collect union of all locked shortlist indices that were resolved
    union_locked = sorted({
        int(j)
        for s_name, arm_d in outcomes.get("_locked_arms_ref", {}).items()
        for j in arm_d["locked_indices"]
    }) if "_locked_arms_ref" in outcomes else sorted(eval_map.keys())

    near_cands = []
    for j in union_locked:
        ev = eval_map.get(int(j))
        if ev is None or not ev.get("resolved"):
            continue
        eh_sig = float(ev["e_hull_signed_ev_atom"])
        if abs(eh_sig) <= float(window_ev_atom):
            near_cands.append((abs(eh_sig), int(j), ev))
    near_cands.sort(key=lambda t: (t[0], t[1]))
    chosen = near_cands[: int(max_targets)]
    if not chosen:
        return []

    # Collect all private closure structures needed by the near-hull subset
    needed_sids = sorted({sid for _, j, _ in chosen for sid in endpoint.closure_structure_ids(j)})
    tight_energies: dict[str, float] = {}
    tight_meta: dict[str, dict] = {}

    if endpoint.parallel_jobs <= 1 or len(needed_sids) == 1:
        for sid in needed_sids:
            _, e_t, m_t = endpoint._relax_one_private(sid, cache_prefix="tight_cand", workdir=tight_dir, tight=True)
            if e_t is not None:
                tight_energies[sid] = e_t
            tight_meta[sid] = m_t
    else:
        with ThreadPoolExecutor(max_workers=min(endpoint.parallel_jobs, len(needed_sids))) as ex:
            futs = {
                ex.submit(endpoint._relax_one_private, sid, "tight_cand", tight_dir, True): sid
                for sid in needed_sids
            }
            for fut in as_completed(futs):
                sid, e_t, m_t = fut.result()
                if e_t is not None:
                    tight_energies[sid] = e_t
                tight_meta[sid] = m_t

    rows = []
    for _, j, std_ev in chosen:
        tid = endpoint.target_ids[j]
        t_ev = endpoint.hull_evaluation(j, energy_override=tight_energies)
        rows.append({
            "target_idx": j,
            "id": tid,
            "system": std_ev["system"],
            "std_cache_key": f"cand_{tid}",
            "tight_cache_key": f"tight_cand_{tid}",
            "std_e_hull_signed_ev_atom": round(float(std_ev["e_hull_signed_ev_atom"]), 6),
            "tight_e_hull_signed_ev_atom": round(float(t_ev["e_hull_signed_ev_atom"]), 6) if t_ev["resolved"] else None,
            "delta_e_hull_mev_atom": round(1e3 * (float(t_ev["e_hull_signed_ev_atom"]) - float(std_ev["e_hull_signed_ev_atom"])), 3) if t_ev["resolved"] else None,
            "std_label": int(std_ev["label"]),
            "tight_label": int(t_ev["label"]) if t_ev["resolved"] else None,
            "label_concordant": (int(std_ev["label"]) == int(t_ev["label"])) if t_ev["resolved"] else None,
            "tight_resolved": bool(t_ev["resolved"]),
            "tight_core_hours_target": float(tight_meta.get(tid, {}).get("core_hours", 0.0)),
        })
    return rows
