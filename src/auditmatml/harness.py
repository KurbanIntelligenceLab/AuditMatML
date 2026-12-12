"""Metered evaluation harness, Ladder holdout guard, cross-pool
bootstrap inference, and multi-paradigm selection baselines for AuditBench.
"""

from dataclasses import asdict, dataclass
import hashlib
import importlib
import importlib.util
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from .benchmark import (
    ADOPTED,
    Protocol,
    choose_screen_size,
    conformal_bh,
    recalibrate,
    subsystem_relaxation_count,
)
from .designs import (
    carried_model,
    choose_pilot_size,
    choose_pilot_size_intbh,
    dual_cone_logit_fit,
    dyadic_pilot_order,
    log_rank_fit,
    logistic_fit,
    monotone_logit_rank_fit,
    neyman_design,
    population_threshold,
    run_shell_peel,
    stratified_pilot,
    stratified_pilot_protected,
    tail_probe_rule,
    uniform_design,
)
from .selection import extract_screen_feature_matrix, pu_logit_sym_optcs, wcs
from .theory import choose_screen_bayesian, choose_screen_feasible_trimmed, make_screen_crn, mc_list_sizes, screen_grid_dense


class BudgetExceededError(RuntimeError):
    """Raised when a selection method queries more target labels than its budget."""


class SubmissionCapExceededError(RuntimeError):
    """Raised when a submitter exceeds the holdout query limit on LadderGuard."""


class CommitmentMismatchError(RuntimeError):
    """Raised when an oracle's hidden labels do not match a pre-committed SHA-256 hash."""


def compute_label_commitment_sha256(y) -> str:
    """Deterministic SHA-256 commitment over a 0/1 label vector."""
    y_bin = (np.asarray(y).ravel() != 0).astype(np.uint8)
    n = len(y_bin)
    if n == 0:
        return hashlib.sha256(b"").hexdigest()
    buf = np.empty(2 * n - 1, dtype=np.uint8)
    buf[0::2] = 48 + y_bin  # ord('0') == 48, ord('1') == 49
    buf[1::2] = 44  # ord(',') == 44
    return hashlib.sha256(buf.tobytes()).hexdigest()


class MeteredOracle:
    """Budget-metered label oracle for trusted in-process simulation loops.

    For untrusted external callables (`auditmatml submit`) or private `Blind-QE`
    evaluations, use `evaluate_method_isolated(...)` or `evaluate_pool_isolated(...)`,
    which spawn a separate OS child process (`SubprocessOracleProxy`) whose address
    space contains zero ground-truth label arrays (blocking closure and
    `gc.get_objects()` inspection with zero hosted-server infrastructure).
    """

    def __init__(
        self,
        y,
        budget: int,
        systems=None,
        subsystem_closure: bool = False,
        expected_label_sha256: str | None = None,
        system_complete_cost: bool | None = None,
        _precomputed_sha256: str | None = None,
    ):
        y_arr = np.asarray(y, dtype=int).copy()
        y_arr.setflags(write=False)
        commit_hash = _precomputed_sha256
        if expected_label_sha256 is not None:
            if commit_hash is None:
                commit_hash = compute_label_commitment_sha256(y_arr)
            if commit_hash != str(expected_label_sha256):
                raise CommitmentMismatchError(
                    f"Label SHA-256 mismatch: expected {expected_label_sha256}, got {commit_hash}."
                )
        n_total = len(y_arr)
        queried = {}

        def _query_impl(indices):
            idx = np.asarray(indices, dtype=int).ravel()
            if len(idx) == 0:
                return np.zeros(0, dtype=int)
            if (idx < 0).any() or (idx >= n_total).any():
                raise IndexError("Oracle query index out of pool bounds.")
            new_keys = {int(i) for i in idx.tolist() if int(i) not in queried}
            if len(queried) + len(new_keys) > int(budget):
                raise BudgetExceededError(
                    f"Query of {len(new_keys)} new labels exceeds remaining budget "
                    f"{int(budget) - len(queried)} (budget={int(budget)})."
                )
            for k in new_keys:
                queried[k] = int(y_arr[k])
            return np.array([queried[int(i)] for i in idx.tolist()], dtype=int)

        def _queried_items():
            return dict(queried)

        def _get_commit_hash():
            nonlocal commit_hash
            if commit_hash is None:
                commit_hash = compute_label_commitment_sha256(y_arr)
            return commit_hash

        self._n_total = n_total
        self._budget = int(budget)
        self._systems = None if systems is None else np.asarray(systems)
        self._subsystem_closure = bool(subsystem_closure)
        self._system_complete_cost = bool(subsystem_closure) if system_complete_cost is None else bool(system_complete_cost)
        self._get_commit_hash = _get_commit_hash
        self._query_impl = _query_impl
        self._queried_items = _queried_items

    @property
    def label_commitment_sha256(self) -> str:
        return self._get_commit_hash()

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
    def relaxed_count(self) -> int:
        aud = self.queried_indices
        if len(aud) == 0:
            return 0
        if self._systems is None or (not self._system_complete_cost and not self._subsystem_closure):
            return int(len(aud))
        if self._subsystem_closure:
            return subsystem_relaxation_count(self._systems, aud)
        return int(np.isin(self._systems, self._systems[aud]).sum())

    def query(self, indices) -> np.ndarray:
        """Query binary ground-truth labels for `indices`, charging new units to budget."""
        return self._query_impl(indices)

    def __repr__(self) -> str:
        return f"MeteredOracle(pool_size={self._n_total}, budget={self._budget}, spent={self.spent})"


class BiFidelityMeteredOracle:
    """Two-fidelity metered oracle enforcing `n2_expensive + n1_cheap / cost_ratio <= budget`.

    Stores cheap surrogate `f1` and expensive target `y2` inside private closures
    (excluded from `self.__dict__`) and charges each unique cheap query `1 / cost_ratio`
    expensive-equivalent units and each unique expensive query `1.0` unit.
    """

    def __init__(self, f1, y2, budget: float, cost_ratio: float):
        f1_arr = np.asarray(f1, dtype=float).copy()
        y2_arr = np.asarray(y2, dtype=int).copy()
        if len(f1_arr) != len(y2_arr):
            raise ValueError("Cheap and expensive arrays must have identical pool length.")
        if float(cost_ratio) <= 0:
            raise ValueError("cost_ratio must be positive.")
        f1_arr.setflags(write=False)
        y2_arr.setflags(write=False)
        n_total = len(y2_arr)
        b_cap = float(budget)
        c_ratio = float(cost_ratio)
        q_cheap = {}
        q_exp = {}

        def _spent_equiv() -> float:
            return float(len(q_exp)) + float(len(q_cheap)) / c_ratio

        def _query_cheap(indices) -> np.ndarray:
            idx = np.asarray(indices, dtype=int).ravel()
            if len(idx) == 0:
                return np.zeros(0, dtype=float)
            if (idx < 0).any() or (idx >= n_total).any():
                raise IndexError("Cheap oracle query index out of pool bounds.")
            new_keys = {int(i) for i in idx.tolist() if int(i) not in q_cheap}
            proj = _spent_equiv() + len(new_keys) / c_ratio
            if proj > b_cap + 1e-9:
                raise BudgetExceededError(
                    f"Cheap query of {len(new_keys)} units (cost_ratio={c_ratio:g}) brings "
                    f"expensive-equivalent spend to {proj:.4f} > budget {b_cap:g}."
                )
            for k in new_keys:
                q_cheap[k] = float(f1_arr[k])
            return np.array([q_cheap[int(i)] for i in idx.tolist()], dtype=float)

        def _query_exp(indices) -> np.ndarray:
            idx = np.asarray(indices, dtype=int).ravel()
            if len(idx) == 0:
                return np.zeros(0, dtype=int)
            if (idx < 0).any() or (idx >= n_total).any():
                raise IndexError("Expensive oracle query index out of pool bounds.")
            new_keys = {int(i) for i in idx.tolist() if int(i) not in q_exp}
            proj = _spent_equiv() + float(len(new_keys))
            if proj > b_cap + 1e-9:
                raise BudgetExceededError(
                    f"Expensive query of {len(new_keys)} units brings expensive-equivalent "
                    f"spend to {proj:.4f} > budget {b_cap:g}."
                )
            for k in new_keys:
                q_exp[k] = int(y2_arr[k])
            return np.array([q_exp[int(i)] for i in idx.tolist()], dtype=int)

        self._n_total = n_total
        self._budget = b_cap
        self._cost_ratio = c_ratio
        self._query_cheap = _query_cheap
        self._query_exp = _query_exp
        self._counts = lambda: (len(q_cheap), len(q_exp), _spent_equiv())
        self._cheap_keys = lambda: np.array(sorted(q_cheap.keys()), dtype=int) if q_cheap else np.zeros(0, dtype=int)
        self._exp_keys = lambda: np.array(sorted(q_exp.keys()), dtype=int) if q_exp else np.zeros(0, dtype=int)
        self._exp_hits = lambda: int(sum(q_exp.values()))
        self._commit_hash = compute_label_commitment_sha256(y2_arr)

    @property
    def label_commitment_sha256(self) -> str:
        return self._commit_hash

    @property
    def pool_size(self) -> int:
        return self._n_total

    @property
    def budget(self) -> float:
        return self._budget

    @property
    def cost_ratio(self) -> float:
        return self._cost_ratio

    @property
    def n1_spent(self) -> int:
        return self._counts()[0]

    @property
    def n2_spent(self) -> int:
        return self._counts()[1]

    @property
    def expensive_equiv_spent(self) -> float:
        return self._counts()[2]

    @property
    def remaining(self) -> float:
        return max(0.0, self._budget - self._counts()[2])

    @property
    def audited_hits(self) -> int:
        return self._exp_hits()

    @property
    def queried_cheap_indices(self) -> np.ndarray:
        return self._cheap_keys()

    @property
    def queried_expensive_indices(self) -> np.ndarray:
        return self._exp_keys()

    @property
    def queried_indices(self) -> np.ndarray:
        return self._exp_keys()

    def query_cheap(self, indices) -> np.ndarray:
        return self._query_cheap(indices)

    def query_expensive(self, indices) -> np.ndarray:
        return self._query_exp(indices)


class SubprocessBiFidelityOracleProxy:
    """IPC two-fidelity oracle proxy inside a spawned child process containing zero cheap or expensive labels."""

    def __init__(self, conn, pool_size: int, budget: float, cost_ratio: float, label_commitment_sha256: str = ""):
        self._conn = conn
        self._n_total = int(pool_size)
        self._budget = float(budget)
        self._cost_ratio = float(cost_ratio)
        self._label_commitment_sha256 = str(label_commitment_sha256)
        self._q_cheap = {}
        self._q_exp = {}

    @property
    def label_commitment_sha256(self) -> str:
        return self._label_commitment_sha256

    @property
    def pool_size(self) -> int:
        return self._n_total

    @property
    def budget(self) -> float:
        return self._budget

    @property
    def cost_ratio(self) -> float:
        return self._cost_ratio

    @property
    def n1_spent(self) -> int:
        return len(self._q_cheap)

    @property
    def n2_spent(self) -> int:
        return len(self._q_exp)

    @property
    def expensive_equiv_spent(self) -> float:
        return float(len(self._q_exp)) + float(len(self._q_cheap)) / self._cost_ratio

    @property
    def remaining(self) -> float:
        return max(0.0, self._budget - self.expensive_equiv_spent)

    @property
    def audited_hits(self) -> int:
        return int(sum(self._q_exp.values()))

    @property
    def queried_cheap_indices(self) -> np.ndarray:
        return np.array(sorted(self._q_cheap.keys()), dtype=int) if self._q_cheap else np.zeros(0, dtype=int)

    @property
    def queried_expensive_indices(self) -> np.ndarray:
        return np.array(sorted(self._q_exp.keys()), dtype=int) if self._q_exp else np.zeros(0, dtype=int)

    @property
    def queried_indices(self) -> np.ndarray:
        return self.queried_expensive_indices

    def query_cheap(self, indices) -> np.ndarray:
        idx = np.asarray(indices, dtype=int).ravel()
        if len(idx) == 0:
            return np.zeros(0, dtype=float)
        self._conn.send(("QUERY_CHEAP", idx))
        tag, payload = self._conn.recv()
        if tag == "BUDGET_ERR":
            raise BudgetExceededError(payload)
        if tag == "INDEX_ERR":
            raise IndexError(payload)
        if tag != "OK":
            raise RuntimeError(f"BiFidelityOracle IPC error: {payload}")
        vals = np.asarray(payload, dtype=float)
        for i, v in zip(idx, vals):
            self._q_cheap[int(i)] = float(v)
        return vals

    def query_expensive(self, indices) -> np.ndarray:
        idx = np.asarray(indices, dtype=int).ravel()
        if len(idx) == 0:
            return np.zeros(0, dtype=int)
        self._conn.send(("QUERY_EXP", idx))
        tag, payload = self._conn.recv()
        if tag == "BUDGET_ERR":
            raise BudgetExceededError(payload)
        if tag == "INDEX_ERR":
            raise IndexError(payload)
        if tag != "OK":
            raise RuntimeError(f"BiFidelityOracle IPC error: {payload}")
        vals = np.asarray(payload, dtype=int)
        for i, v in zip(idx, vals):
            self._q_exp[int(i)] = int(v)
        return vals

    def __repr__(self) -> str:
        return (
            f"SubprocessBiFidelityOracleProxy(pool_size={self._n_total}, budget={self._budget:g}, "
            f"cost_ratio={self._cost_ratio:g}, n1_spent={self.n1_spent}, n2_spent={self.n2_spent})"
        )


class SubprocessOracleProxy:
    """IPC oracle proxy inside a spawned child process containing zero ground-truth labels."""

    def __init__(self, conn, pool_size: int, budget: int, label_commitment_sha256: str = ""):
        self._conn = conn
        self._n_total = int(pool_size)
        self._budget = int(budget)
        self._label_commitment_sha256 = str(label_commitment_sha256)
        self._queried = {}

    @property
    def label_commitment_sha256(self) -> str:
        return self._label_commitment_sha256

    @property
    def pool_size(self) -> int:
        return self._n_total

    @property
    def budget(self) -> int:
        return self._budget

    @property
    def spent(self) -> int:
        return len(self._queried)

    @property
    def remaining(self) -> int:
        return self._budget - len(self._queried)

    @property
    def queried_indices(self) -> np.ndarray:
        return np.array(sorted(self._queried.keys()), dtype=int) if self._queried else np.zeros(0, dtype=int)

    @property
    def audited_hits(self) -> int:
        return int(sum(self._queried.values()))

    def query(self, indices) -> np.ndarray:
        idx = np.asarray(indices, dtype=int).ravel()
        if len(idx) == 0:
            return np.zeros(0, dtype=int)
        self._conn.send(("QUERY", idx))
        tag, payload = self._conn.recv()
        if tag == "BUDGET_ERR":
            raise BudgetExceededError(payload)
        if tag == "INDEX_ERR":
            raise IndexError(payload)
        if tag != "OK":
            raise RuntimeError(f"Oracle IPC error: {payload}")
        vals = np.asarray(payload, dtype=int)
        for i, v in zip(idx, vals):
            self._queried[int(i)] = int(v)
        return vals

    def __repr__(self) -> str:
        return f"SubprocessOracleProxy(pool_size={self._n_total}, budget={self._budget}, spent={self.spent})"


def _resolve_callable_spec(spec):
    if callable(spec):
        return spec
    if spec in ALL_REGISTERED_METHODS:
        return ALL_REGISTERED_METHODS[spec][1]
    if isinstance(spec, str) and ":" in spec:
        mod_part, fn_name = spec.rsplit(":", 1)
        # The frozen registration predates the package rename.
        if mod_part == "audit_cs.harness" and fn_name in {
            "method_auditmatml", "method_audit_transfer",
            "method_unscreened_conformal", "method_fixed_top_k_conformal",
        }:
            return globals()[fn_name]
        p = Path(mod_part)
        if p.exists():
            mod_spec = importlib.util.spec_from_file_location("submitted_method", p)
            mod = importlib.util.module_from_spec(mod_spec)
            mod_spec.loader.exec_module(mod)
        else:
            mod = importlib.import_module(mod_part)
        return getattr(mod, fn_name)
    raise ValueError(f"Cannot resolve method callable from {spec!r}")


def _isolated_oracle_worker(conn, method_spec, scores_dict, pool_size, budget, q, seed, ctx, commit_hash):
    try:
        fn = _resolve_callable_spec(method_spec)
        proxy = SubprocessOracleProxy(conn, pool_size=pool_size, budget=budget, label_commitment_sha256=commit_hash)
        sel = np.asarray(fn(scores_dict, proxy, q, seed, ctx), dtype=int).ravel()
        conn.send(("RESULT", sel))
    except BudgetExceededError as exc:
        conn.send(("EXC_BUDGET", str(exc)))
    except Exception as exc:
        conn.send(("EXC_OTHER", f"{type(exc).__name__}: {exc}"))
    finally:
        conn.close()


def _isolated_pool_worker(conn, method_spec, scores_dict, pool_size, budget, q, ctx, commit_hash):
    """Persistent isolated subprocess worker evaluating multiple draw seeds on one pool."""
    try:
        fn = _resolve_callable_spec(method_spec)
        conn.send(("READY", None))
        while True:
            msg_tag, msg_val = conn.recv()
            if msg_tag == "STOP":
                break
            if msg_tag != "RUN_SEED":
                conn.send(("EXC_OTHER", f"Unknown worker command: {msg_tag}"))
                break
            seed = int(msg_val)
            proxy = SubprocessOracleProxy(conn, pool_size=pool_size, budget=budget, label_commitment_sha256=commit_hash)
            try:
                sel = np.asarray(fn(scores_dict, proxy, q, seed, ctx), dtype=int).ravel()
                conn.send(("RESULT", sel))
            except BudgetExceededError as exc:
                conn.send(("EXC_BUDGET", str(exc)))
            except Exception as exc:
                conn.send(("EXC_OTHER", f"{type(exc).__name__}: {exc}"))
    except Exception as exc:
        try:
            conn.send(("EXC_INIT", f"{type(exc).__name__}: {exc}"))
        except Exception:
            pass
    finally:
        conn.close()


@dataclass
class LadderReceipt:
    """Public response from LadderGuard after evaluating a holdout submission."""

    team_id: str
    method_name: str
    submission_number: int
    fdr_valid: bool
    public_recall: float
    updated_leader: bool
    coarsened_fdr: float


class LadderGuard:
    """Holdout leaderboard guard (Blum & Hardt, The Ladder, ICML 2015).

    Protects private holdout labels (`Blind-QE`) from adaptive query overfitting by:
      1. Capping submissions per team (`max_submissions`),
      2. Enforcing a finite-sample FDR validity gate (`fdr <= q + slack_se * fdr_se`),
      3. Releasing a new public recall high-water mark only when the improvement over
         the reigning valid entry exceeds `step_mult * paired_se` (retaining the
         previously released high-water mark on non-improving submissions and never
         exposing submission-specific FDR or recall estimates).
    """

    def __init__(
        self,
        target_q: float = 0.10,
        max_submissions: int = 3,
        step_mult: float = 2.0,
        slack_se: float = 2.0,
        state_path: str | Path | None = None,
    ):
        self.target_q = float(target_q)
        self.max_submissions = int(max_submissions)
        self.step_mult = float(step_mult)
        self.slack_se = float(slack_se)
        self.state_path = Path(state_path) if state_path is not None else None
        self._counts = {}
        self._best_draws = None
        self._best_public_recall = 0.0
        self._history = []
        if self.state_path is not None and self.state_path.exists():
            self._load_state()

    def _load_state(self) -> None:
        raw = json.loads(self.state_path.read_text())
        self._counts = {str(k): int(v) for k, v in raw.get("counts", {}).items()}
        self._best_public_recall = float(raw.get("best_public_recall", 0.0))
        bd = raw.get("best_draws")
        self._best_draws = np.asarray(bd, dtype=float) if bd is not None else None
        self._history = [LadderReceipt(**r) for r in raw.get("history", [])]

    def _save_state(self) -> None:
        if self.state_path is None:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "target_q": self.target_q,
            "max_submissions": self.max_submissions,
            "step_mult": self.step_mult,
            "slack_se": self.slack_se,
            "counts": self._counts,
            "best_public_recall": self._best_public_recall,
            "best_draws": self._best_draws.tolist() if self._best_draws is not None else None,
            "history": [asdict(r) for r in self._history],
        }
        self.state_path.write_text(json.dumps(payload, indent=2))

    def submit(self, team_id: str, method_name: str, recall_draws, fdp_draws) -> LadderReceipt:
        used = self._counts.get(team_id, 0)
        if used >= self.max_submissions:
            raise SubmissionCapExceededError(
                f"Team '{team_id}' reached maximum allowed holdout submissions ({self.max_submissions})."
            )
        self._counts[team_id] = used + 1
        rec = np.asarray(recall_draws, dtype=float)
        fdp = np.asarray(fdp_draws, dtype=float)
        n = len(rec)
        mean_rec = float(rec.mean()) if n else 0.0
        mean_fdp = float(fdp.mean()) if n else 0.0
        se_fdp = float(fdp.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
        fdr_valid = bool(mean_fdp <= (self.target_q + self.slack_se * se_fdp))

        updated = False
        if fdr_valid:
            if self._best_draws is None:
                self._best_draws = rec.copy()
                self._best_public_recall = round(mean_rec, 4)
                updated = True
            else:
                diff = rec - self._best_draws
                paired_se = float(diff.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
                threshold = max(self.step_mult * paired_se, 1e-4)
                if mean_rec > float(self._best_draws.mean()) + threshold:
                    self._best_draws = rec.copy()
                    self._best_public_recall = round(mean_rec, 4)
                    updated = True

        # Strict Blum & Hardt (2015) Ladder release: non-improving submissions see only
        # the reigning public high-water mark and a binary FDR gate (never raw scores).
        shown_recall = float(self._best_public_recall)
        gate_fdr = float(self.target_q) if fdr_valid else float("nan")
        receipt = LadderReceipt(
            team_id=team_id,
            method_name=method_name,
            submission_number=used + 1,
            fdr_valid=fdr_valid,
            public_recall=shown_recall,
            updated_leader=updated,
            coarsened_fdr=gate_fdr,
        )
        self._history.append(receipt)
        self._save_state()
        return receipt


def hierarchical_bootstrap_ci(matrix, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Cross-pool hierarchical bootstrap confidence interval (BetterBench, NeurIPS 2024).

    `matrix` may be shape `(n_pools, n_draws)` (resamples pools with replacement
    and draws within pools with replacement) or 1D `(n_pools,)` pool means.
    Returns `(point_estimate, ci_low, ci_high)`.
    """
    arr = np.asarray(matrix, dtype=float)
    rng = np.random.default_rng(seed)
    if arr.ndim == 1:
        if len(arr) == 0:
            return 0.0, 0.0, 0.0
        pt = float(arr.mean())
        if len(arr) == 1:
            return pt, pt, pt
        idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
        boots = arr[idx].mean(axis=1)
        return pt, float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))

    n_pools, n_draws = arr.shape
    pt = float(arr.mean())
    if n_pools == 1:
        d_idx = rng.integers(0, n_draws, size=(n_boot, n_draws))
        boots = arr[0][d_idx].mean(axis=1)
        return pt, float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))

    # Vectorised two-stage cluster + draw bootstrap
    p_idx = rng.integers(0, n_pools, size=(n_boot, n_pools))
    d_idx = rng.integers(0, n_draws, size=(n_boot, n_pools, n_draws))
    boots = arr[p_idx[:, :, None], d_idx].mean(axis=(1, 2))
    return pt, float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def paired_cluster_test(a, b, n_boot: int = 2000, n_perm: int = 4000, seed: int = 0) -> dict:
    """Paired cross-pool comparison of `a - b` with cluster bootstrap CI, pool sign-flip, and draw-paired p-values."""
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    diff = a_arr - b_arr
    mean_diff, ci_lo, ci_hi = hierarchical_bootstrap_ci(diff, n_boot=n_boot, seed=seed)
    pool_diffs = diff.mean(axis=1) if (diff.ndim == 2 and diff.shape[0] >= 1) else diff.ravel()
    rng = np.random.default_rng([seed, 99])
    m = len(pool_diffs)
    if m == 0 or np.allclose(pool_diffs, 0.0):
        pval_pool = 1.0
    elif m <= 12:
        # Exact 2^m sign-flip test across pool means
        signs = np.array(np.meshgrid(*[(-1.0, 1.0)] * m)).T.reshape(-1, m)
        null_means = np.abs((signs * pool_diffs[None, :]).mean(axis=1))
        pval_pool = float((null_means >= abs(pool_diffs.mean()) - 1e-12).mean())
    else:
        signs = rng.choice((-1.0, 1.0), size=(n_perm, m))
        null_means = np.abs((signs * pool_diffs[None, :]).mean(axis=1))
        pval_pool = float((1 + (null_means >= abs(pool_diffs.mean()) - 1e-12).sum()) / (n_perm + 1))

    if diff.ndim == 2 and diff.shape[1] > 1:
        draw_diffs = diff.mean(axis=0)
        d_len = len(draw_diffs)
        if np.allclose(draw_diffs, 0.0):
            pval_draw = 1.0
        elif d_len <= 12:
            d_signs = np.array(np.meshgrid(*[(-1.0, 1.0)] * d_len)).T.reshape(-1, d_len)
            d_null = np.abs((d_signs * draw_diffs[None, :]).mean(axis=1))
            pval_draw = float((d_null >= abs(draw_diffs.mean()) - 1e-12).mean())
        else:
            d_signs = rng.choice((-1.0, 1.0), size=(n_perm, d_len))
            d_null = np.abs((d_signs * draw_diffs[None, :]).mean(axis=1))
            pval_draw = float((1 + (d_null >= abs(draw_diffs.mean()) - 1e-12).sum()) / (n_perm + 1))
    else:
        pval_draw = pval_pool

    # When m <= 4 (e.g. 1..3 pools in a single domain), 2^m pool sign-flipping has a discrete floor
    # of 2 / 2^m >= 0.125..0.50; use the paired draw-seed permutation p-value for full resolution.
    pval = pval_draw if (m <= 4 and diff.ndim == 2 and diff.shape[1] > 1) else pval_pool
    win_rate = float((pool_diffs > 0).mean() + 0.5 * (pool_diffs == 0).mean()) if m else 0.5
    return {
        "mean_diff": mean_diff,
        "ci_low": ci_lo,
        "ci_high": ci_hi,
        "p_value": pval,
        "p_value_pool": pval_pool,
        "p_value_draw": pval_draw,
        "win_rate": win_rate,
    }


def stratified_domain_bootstrap_ci(domain_matrices, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Equal-domain macro-mean bootstrap CI stratified within each scientific domain.

    `domain_matrices` is a dict `{domain: matrix}` or list of `(n_pools_d, n_draws)` arrays.
    Resamples pools with replacement and draws with replacement independently inside each
    domain, then averages the domain means equally so the CI matches the macro-mean estimand.
    """
    mats = list(domain_matrices.values()) if isinstance(domain_matrices, dict) else list(domain_matrices)
    mats = [np.asarray(m, dtype=float) for m in mats if len(m) > 0]
    if not mats:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    dom_pts = []
    dom_boots = np.zeros((len(mats), n_boot), dtype=float)
    for d_idx, arr in enumerate(mats):
        if arr.ndim == 1:
            dom_pts.append(float(arr.mean()))
            if len(arr) == 1:
                dom_boots[d_idx] = float(arr[0])
            else:
                p_idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
                dom_boots[d_idx] = arr[p_idx].mean(axis=1)
        else:
            n_p, n_d = arr.shape
            dom_pts.append(float(arr.mean()))
            if n_p == 1:
                dr_idx = rng.integers(0, n_d, size=(n_boot, n_d))
                dom_boots[d_idx] = arr[0][dr_idx].mean(axis=1)
            else:
                p_idx = rng.integers(0, n_p, size=(n_boot, n_p))
                dr_idx = rng.integers(0, n_d, size=(n_boot, n_p, n_d))
                dom_boots[d_idx] = arr[p_idx[:, :, None], dr_idx].mean(axis=(1, 2))
    pt = float(np.mean(dom_pts))
    macro_boots = dom_boots.mean(axis=0)
    return pt, float(np.quantile(macro_boots, alpha / 2)), float(np.quantile(macro_boots, 1 - alpha / 2))


def paired_stratified_domain_test(domain_a: dict, domain_b: dict, n_boot: int = 2000, n_perm: int = 4000, seed: int = 0) -> dict:
    """Paired equal-domain macro-mean comparison of `domain_a - domain_b`."""
    doms = sorted(domain_a.keys())
    diff_by_dom = {d: np.asarray(domain_a[d], dtype=float) - np.asarray(domain_b[d], dtype=float) for d in doms}
    mean_diff, ci_lo, ci_hi = stratified_domain_bootstrap_ci(diff_by_dom, n_boot=n_boot, seed=seed)

    weighted_diffs = []
    raw_pool_diffs = []
    draw_dom_series = []
    n_dom = max(len(doms), 1)
    dom_wins = 0.0
    for d in doms:
        arr = diff_by_dom[d]
        p_d = arr.mean(axis=1) if (arr.ndim == 2 and arr.shape[0] >= 1) else arr.ravel()
        raw_pool_diffs.append(p_d)
        weighted_diffs.append(p_d / (n_dom * max(len(p_d), 1)))
        if arr.ndim == 2 and arr.shape[1] > 1:
            draw_dom_series.append(arr.mean(axis=0))
        d_mean = float(p_d.mean())
        dom_wins += 1.0 if d_mean > 0 else (0.5 if d_mean == 0 else 0.0)

    w_vec = np.concatenate(weighted_diffs) if weighted_diffs else np.zeros(0)
    raw_vec = np.concatenate(raw_pool_diffs) if raw_pool_diffs else np.zeros(0)
    m = len(w_vec)
    rng = np.random.default_rng([seed, 199])
    if m == 0 or np.allclose(w_vec, 0.0):
        pval = 1.0
    elif m <= 12:
        signs = np.array(np.meshgrid(*[(-1.0, 1.0)] * m)).T.reshape(-1, m)
        null_macro = np.abs((signs * w_vec[None, :]).sum(axis=1))
        pval = float((null_macro >= abs(mean_diff) - 1e-12).mean())
    else:
        signs = rng.choice((-1.0, 1.0), size=(n_perm, m))
        null_macro = np.abs((signs * w_vec[None, :]).sum(axis=1))
        pval = float((1 + (null_macro >= abs(mean_diff) - 1e-12).sum()) / (n_perm + 1))

    if len(draw_dom_series) == len(doms) and len(doms) > 0 and len({len(x) for x in draw_dom_series}) == 1:
        macro_draw_diffs = np.mean(draw_dom_series, axis=0)
        d_len = len(macro_draw_diffs)
        if np.allclose(macro_draw_diffs, 0.0):
            pval_draw = 1.0
        elif d_len <= 12:
            d_signs = np.array(np.meshgrid(*[(-1.0, 1.0)] * d_len)).T.reshape(-1, d_len)
            d_null = np.abs((d_signs * macro_draw_diffs[None, :]).mean(axis=1))
            pval_draw = float((d_null >= abs(mean_diff) - 1e-12).mean())
        else:
            d_signs = rng.choice((-1.0, 1.0), size=(n_perm, d_len))
            d_null = np.abs((d_signs * macro_draw_diffs[None, :]).mean(axis=1))
            pval_draw = float((1 + (d_null >= abs(mean_diff) - 1e-12).sum()) / (n_perm + 1))
    else:
        pval_draw = pval

    pool_win_rate = float((raw_vec > 0).mean() + 0.5 * (raw_vec == 0).mean()) if m else 0.5
    return {
        "mean_diff": mean_diff,
        "ci_low": ci_lo,
        "ci_high": ci_hi,
        "p_value": pval,
        "p_value_pool": pval,
        "p_value_draw": pval_draw,
        "pool_win_rate": pool_win_rate,
        "domain_win_rate": dom_wins / n_dom,
    }


def _paired_streams(s, budget: int, seed: int, tie_jitter: float = ADOPTED.tie_jitter):
    """Canonical paired RNG streams matching `benchmark.simulate_campaign`."""
    s = np.asarray(s, dtype=float)
    N = len(s)
    rng_pilot = np.random.default_rng([seed, budget, 101])
    rng_mc = np.random.default_rng([seed, budget, 3])
    u_main = np.random.default_rng([seed, budget, 7]).uniform(size=N)
    u_rand = np.random.default_rng([seed, budget, 11]).uniform(size=N)
    if tie_jitter > 0:
        rng_tie = np.random.default_rng([seed, budget, 19])
        fin = s[np.isfinite(s)]
        span = np.ptp(fin) if len(fin) else 1.0
        s = s + (span if span > 0 else 1.0) * tie_jitter * rng_tie.standard_normal(N)
    return s, rng_pilot, rng_mc, u_main, u_rand


def exact_conditional_bernoulli(pi: np.ndarray, n_target: int, rng) -> np.ndarray:
    """Exact log-space dynamic-programming sampler from `P(D = d | sum D_i = n_target)`.

    Samples from the exact conditional Bernoulli (rejective) law with odds
    `r_i = pi_i / (1 - pi_i)` in `O(m * n_target)` time with zero overflow/underflow
    and zero approximate fallback, even when `sum pi_i (1 - pi_i)` is arbitrarily small.
    """
    pi_c = np.clip(np.asarray(pi, dtype=float).ravel(), 1e-12, 1.0 - 1e-12)
    m = len(pi_c)
    k = min(max(int(n_target), 0), m)
    out = np.zeros(m, dtype=bool)
    if k == 0:
        return out
    if k == m:
        out[:] = True
        return out

    log_r = np.log(pi_c) - np.log1p(-pi_c)
    log_R = np.full((m + 1, k + 1), -np.inf, dtype=float)
    log_R[:, 0] = 0.0
    for j in range(1, m + 1):
        c_max = min(j, k)
        log_R[j, 1 : c_max + 1] = np.logaddexp(
            log_R[j - 1, 1 : c_max + 1],
            log_R[j - 1, 0:c_max] + log_r[j - 1],
        )

    rem = k
    for j in range(m, 0, -1):
        if rem == 0:
            break
        if rem == j:
            out[:j] = True
            break
        log_p = log_R[j - 1, rem - 1] + log_r[j - 1] - log_R[j, rem]
        p_take = float(np.exp(min(0.0, log_p)))
        if rng.uniform() < p_take:
            out[j - 1] = True
            rem -= 1
    return out


def _conditional_poisson_fixed(pi, n_target: int, rng, max_batches: int = 8, batch_size: int = 32) -> np.ndarray:
    """Exact conditional Poisson (rejective) draw of size `n_target` on `pi > 0`."""
    pi_arr = np.asarray(pi, dtype=float).ravel()
    m = len(pi_arr)
    n_target = min(int(n_target), m)
    if n_target <= 0:
        return np.zeros(m, dtype=bool)
    if n_target >= m:
        return np.ones(m, dtype=bool)
    var = float((pi_arr * (1.0 - pi_arr)).sum())
    if var >= 1.0:
        for _ in range(max_batches):
            draws = rng.uniform(size=(batch_size, m)) < pi_arr[None, :]
            hits = np.nonzero(draws.sum(axis=1) == n_target)[0]
            if len(hits):
                return draws[int(hits[0])]
    # Exact log-space DP sampler whenever variance < 1.0 or rejection batches miss
    return exact_conditional_bernoulli(pi_arr, n_target, rng)


# ---------------------------------------------------------------------------
# Multi-Paradigm Selection Method Suite (all operating strictly on MeteredOracle)
# ---------------------------------------------------------------------------

def method_greedy_top_b(scores_dict, oracle: MeteredOracle, q: float, seed: int, ctx: dict) -> np.ndarray:
    """Direct top-B verification without statistical shortlist certification."""
    s = scores_dict[ctx["primary_predictor"]]
    n = min(oracle.budget, len(s))
    top = np.argsort(-s, kind="stable")[:n]
    oracle.query(top)
    return np.zeros(0, dtype=int)


def method_plug_in_slice(scores_dict, oracle: MeteredOracle, q: float, seed: int, ctx: dict) -> np.ndarray:
    """Parametric monotone rank-logit fdr thresholding on a uniform random slice."""
    s = scores_dict[ctx["primary_predictor"]]
    N, B = len(s), oracle.budget
    if N <= B or B <= 0:
        return np.zeros(0, dtype=int)
    s_j, _, _, u_main, _ = _paired_streams(s, B, seed)
    d = np.zeros(N, dtype=bool)
    d[np.argsort(u_main)[:B]] = True
    cal, test = np.nonzero(d)[0], np.nonzero(~d)[0]
    y_cal = oracle.query(cal)
    fit = monotone_logit_rank_fit(s_j, s_j[cal], y_cal)
    test_ord = test[np.argsort(-s_j[test], kind="stable")]
    cum_fdr = np.cumsum(1.0 - fit(s_j[test_ord])) / np.arange(1, len(test_ord) + 1)
    passing = np.nonzero(cum_fdr <= q)[0]
    return test_ord[: passing[-1] + 1] if len(passing) else np.zeros(0, dtype=int)


def method_empirical_bayes_lfdr(scores_dict, oracle: MeteredOracle, q: float, seed: int, ctx: dict) -> np.ndarray:
    """Empirical Bayes local-fdr step-up selection (Efron 2008; Sun & Cai, JASA 2007)."""
    s = scores_dict[ctx["primary_predictor"]]
    N, B = len(s), oracle.budget
    if N <= B or B <= 2:
        return np.zeros(0, dtype=int)
    s_j, rng_pilot, _, _, _ = _paired_streams(s, B, seed)
    cal = stratified_pilot(s_j, B, rng_pilot, u0=0.05)
    y_cal = oracle.query(cal)
    test = np.setdiff1d(np.arange(N), cal)
    # Fit two-feature rank +standardized-score logistic posterior for local fdr = P(Y=0 | s)
    order_all = np.argsort(np.argsort(-s_j, kind="stable"))
    u_rank = (order_all + 0.5) / N
    X_all = np.column_stack([np.log(u_rank / (1.0 - u_rank)), (s_j - np.median(s_j)) / (np.std(s_j) + 1e-9)])
    if y_cal.min() == y_cal.max():
        lfdr_test = np.full(len(test), 1.0 - (y_cal.sum() + 0.5) / (len(y_cal) + 1.0))
    else:
        post_fn = logistic_fit(X_all[cal], y_cal, ridge=0.25)
        lfdr_test = np.clip(1.0 - post_fn(X_all[test]), 0.0, 1.0)
    ord_t = np.argsort(lfdr_test, kind="stable")
    cum_lfdr = np.cumsum(lfdr_test[ord_t]) / np.arange(1, len(test) + 1)
    passing = np.nonzero(cum_lfdr <= q)[0]
    return test[ord_t[: passing[-1] + 1]] if len(passing) else np.zeros(0, dtype=int)


def method_active_ucb_conformal(scores_dict, oracle: MeteredOracle, q: float, seed: int, ctx: dict) -> np.ndarray:
    """Adaptive uncertainty/boundary active sampling followed by unweighted conformal BH."""
    s = scores_dict[ctx["primary_predictor"]]
    N, B = len(s), oracle.budget
    if N <= B or B <= 2:
        return np.zeros(0, dtype=int)
    s_j, rng_pilot, _, _, u_rand = _paired_streams(s, B, seed)
    n0 = max(2, B // 2)
    c0 = stratified_pilot(s_j, n0, rng_pilot, u0=0.05)
    y0 = oracle.query(c0)
    rem_pool = np.setdiff1d(np.arange(N), c0)
    fit = monotone_logit_rank_fit(s_j, s_j[c0], y0)
    m_rem = fit(s_j[rem_pool])
    # Actively sample candidates closest to the critical target purity 1 - q
    n1 = min(B - len(c0), len(rem_pool) - 1)
    acq = -np.abs(m_rem - (1.0 - q)) + 0.15 * m_rem
    c1 = rem_pool[np.argsort(-acq, kind="stable")[:n1]]
    y1 = oracle.query(c1)
    cal = np.concatenate([c0, c1])
    y_cal = np.concatenate([y0, y1])
    test = np.setdiff1d(np.arange(N), cal)
    idx, _ = conformal_bh(s_j[cal], y_cal, s_j[test], q, u_rand[test])
    return test[idx]


def _rank_quantile_score(v):
    v = np.asarray(v, dtype=float)
    r = np.argsort(np.argsort(-v, kind="stable"))
    return 1.0 - (r + 0.5) / max(len(v), 1)


def method_source_conformal(scores_dict, oracle: MeteredOracle, q: float, seed: int, ctx: dict) -> np.ndarray:
    """Borrowed split-conformal BH calibrated on historical `Train` source data (0 target labels)."""
    s = scores_dict[ctx["primary_predictor"]]
    N = len(s)
    src = ctx.get("source_prior")
    if src is None or len(src[0]) < 20:
        return np.zeros(0, dtype=int)
    s_src, y_src = src
    # Subsample at most 4,000 source calibration points deterministically for speed
    if len(s_src) > 4000:
        rng_s = np.random.default_rng([seed, 404])
        take = rng_s.choice(len(s_src), size=4000, replace=False)
        s_src, y_src = s_src[take], y_src[take]
    q_cal = _rank_quantile_score(s_src)
    q_test = _rank_quantile_score(s)
    u_rand = np.random.default_rng([seed, oracle.budget, 11]).uniform(size=N)
    idx, _ = conformal_bh(q_cal, y_src, q_test, q, u_rand)
    return idx


def method_unscreened_conformal(scores_dict, oracle: MeteredOracle, q: float, seed: int, ctx: dict) -> np.ndarray:
    """Target-pool uniform split-conformal BH (Jin & Candes, JMLR 2023)."""
    s = scores_dict[ctx["primary_predictor"]]
    N, B = len(s), oracle.budget
    if N <= B or B <= 0:
        return np.zeros(0, dtype=int)
    s_j, _, _, u_main, u_rand = _paired_streams(s, B, seed)
    d = np.zeros(N, dtype=bool)
    d[np.argsort(u_main)[:B]] = True
    cal, test = np.nonzero(d)[0], np.nonzero(~d)[0]
    y_cal = oracle.query(cal)
    idx, _ = conformal_bh(s_j[cal], y_cal, s_j[test], q, u_rand[test])
    return test[idx]


def method_fixed_top_k_conformal(scores_dict, oracle: MeteredOracle, q: float, seed: int, ctx: dict) -> np.ndarray:
    """Simple method-neutral reference audit: uniform audit inside fixed top-5B window + conformal BH.

    Used as the transparent reference procedure when benchmarking predictive models
    (`evaluate_model_predictions` / `auditmatml submit-predictions`) so model comparisons
    do not depend on an adaptive pilot or learned working model.
    """
    s = scores_dict[ctx["primary_predictor"]]
    N, B = len(s), oracle.budget
    if N <= B or B <= 0:
        return np.zeros(0, dtype=int)
    mult = int(ctx.get("fixed_window_mult", 5))
    K = min(N, max(B + 1, mult * B))
    s_j, _, _, u_main, u_rand = _paired_streams(s, B, seed)
    window = np.argsort(-s_j, kind="stable")[:K]
    d = np.zeros(K, dtype=bool)
    d[np.argsort(u_main[window])[:B]] = True
    cal, test = window[d], window[~d]
    y_cal = oracle.query(cal)
    idx, _ = conformal_bh(s_j[cal], y_cal, s_j[test], q, u_rand[test])
    return test[idx]


def _run_protocol_via_oracle(s, oracle: MeteredOracle, q: float, seed: int, protocol: Protocol, systems=None, prior_logit=None) -> np.ndarray:
    """Execute any `Protocol` (`ADOPTED` or `LEGACY_ADOPTED`) strictly through `MeteredOracle`."""
    N, B = len(s), oracle.budget
    if N <= 1 or B <= 0 or N <= B:
        return np.zeros(0, dtype=int)
    pr = Protocol(**{**protocol.__dict__, "levels": (float(q),)})
    s_j, rng_pilot, rng_mc, u_main, u_rand = _paired_streams(s, B, seed, tie_jitter=pr.tie_jitter)

    post_fn = None
    q_star = K_star = None
    use_seq = (prior_logit is None) and (pr.pilot_mode == "stratified")

    if use_seq and pr.min_compression > 0 and N <= pr.min_compression * B:
        pilot = np.zeros(0, dtype=int)
        rest = np.arange(N)
        n_main = B
        q_star, K_star = float(q), N
    else:
        if pr.screen != "bayesian" and pr.pilot_mode != "stratified":
            n_pilot = int(B * pr.pilot_share)
        else:
            n_pilot = choose_pilot_size(N, B, float(q), pilot_share=pr.pilot_share, max_pilot=pr.max_pilot)
        if n_pilot <= 0 or n_pilot >= N or (N - n_pilot) <= (B - n_pilot) or (B - n_pilot) <= 0:
            return np.zeros(0, dtype=int)

        stopped_tail = False
        if use_seq and pr.tail_probe > 0:
            cand = stratified_pilot(s_j, n_pilot, rng_pilot, u0=0.03, systems=systems, sys_power=pr.sys_power)
            k_max, min_pos = tail_probe_rule(float(q), max_probe=pr.tail_probe)
            if len(cand) <= k_max or k_max <= 0:
                yp = oracle.query(cand)
                pilot = cand
            else:
                tail_cands = cand[::-1][:k_max]
                queried_map = {}
                pos = 0
                for step, idx_c in enumerate(tail_cands, start=1):
                    yi = int(oracle.query([int(idx_c)])[0])
                    queried_map[int(idx_c)] = yi
                    pos += yi
                    rem = k_max - step
                    if pos >= min_pos:
                        stopped_tail = True
                        break
                    if pos + rem < min_pos:
                        break
                if stopped_tail:
                    pilot = np.array(list(queried_map.keys()), dtype=int)
                    yp = np.array(list(queried_map.values()), dtype=int)
                else:
                    rem_cand = [int(i) for i in cand if int(i) not in queried_map]
                    if rem_cand:
                        y_rem = oracle.query(rem_cand)
                        for idx_r, yr in zip(rem_cand, y_rem):
                            queried_map[int(idx_r)] = int(yr)
                    pilot = cand
                    yp = np.array([queried_map[int(i)] for i in cand], dtype=int)
        elif pr.pilot_mode == "stratified":
            pilot = stratified_pilot(s_j, n_pilot, rng_pilot, u0=0.03, systems=systems, sys_power=pr.sys_power)
            yp = oracle.query(pilot)
        else:
            rank = np.argsort(np.argsort(-s_j, kind="stable"))
            n_top = max(int(N * pr.top_share), n_pilot)
            base = np.where(rank < n_top, 0.75 / n_top, 0.25 / max(N - n_top, 1))
            pilot = rng_pilot.choice(N, size=n_pilot, replace=False, p=base / base.sum())
            yp = oracle.query(pilot)

        flat = len(yp) > 0 and (yp.min() == yp.max())
        n_main = B - len(pilot)
        rest = np.setdiff1d(np.arange(N), pilot)
        if stopped_tail:
            q_star, K_star = float(q), len(rest)
        else:
            if prior_logit is not None:
                m_hat = recalibrate(prior_logit, pilot, yp)[rest]
            elif pr.screen == "bayesian":
                fit = monotone_logit_rank_fit(s_j, s_j[pilot], yp)
                m_hat = fit(s_j[rest])
                post_fn = fit.posterior_null_fn
            elif flat:
                m_hat = np.full(len(rest), (yp.sum() + 0.5) / (len(pilot) + 1.0))
            else:
                m_hat = log_rank_fit(s_j, s_j[pilot], yp)(s_j[rest])

    order = np.argsort(-s_j[rest], kind="stable")
    if q_star is None:
        g = 1.0 - m_hat[order]
        g_eval = post_fn(s_j[rest][order], pr.screen_draws, rng_mc) if post_fn is not None else g
        crn = make_screen_crn(n_main, len(rest), pr.screen_draws, rng_mc) if (pr.screen == "bayesian" and pr.fixed_size) else None
        k_hat, _ = population_threshold(s_j[rest], m_hat, uniform_design(len(rest), n_main), float(q))
        if pr.screen == "bayesian":
            K_star, _, _ = choose_screen_bayesian(
                g_eval, len(rest), k_hat, n_main, float(q), rng_mc, draws=pr.screen_draws,
                min_nonempty=pr.min_nonempty, trim_hi=pr.trim_hi, fixed_size=pr.fixed_size,
                randomised=pr.randomised, crn=crn,
            )
        else:
            K_star, _ = choose_screen_size(g, k_hat, n_main, float(q), rng_mc, pr)
        q_star = float(q)

    pool = rest[order[:K_star]]
    u = u_main[pool]
    if pr.fixed_size:
        d = np.zeros(K_star, dtype=bool)
        d[np.argsort(u)[: min(n_main, K_star)]] = True
    else:
        d = u < (n_main / K_star)
        if int(d.sum()) > n_main:
            d = _conditional_poisson_fixed(np.full(K_star, n_main / K_star), n_main, rng_mc)
    cal, test = pool[d], pool[~d]
    if len(cal) == 0 or len(test) == 0:
        return np.zeros(0, dtype=int)
    y_cal = oracle.query(cal)
    idx, _ = conformal_bh(s_j[cal], y_cal, s_j[test], q_star, u_rand[test] if pr.randomised else None)
    return test[idx]


@dataclass(frozen=True)
class AuditMatMLConfig:
    """Frozen configuration for the first-principles AuditMatML selection pipeline (`_run_audit_dft_core`)."""

    pilot_share: float = 0.18
    max_pilot: int = 25
    unscreened_mult: float = 6.5
    horizon_trigger_mult: float = 30.0
    horizon_cap_mult: int = 25
    tail_probes: int = 4
    ridge_logit: float = 0.06
    ridge_lin: float = 0.60
    intercept_ridge: float = 0.04
    clip_quantile_max: float = 0.92
    screen_draws: int = 250
    evpi_draws: int = 100
    evpi_min_frac: float = 0.60
    evpi_tol_scale: float = 0.45
    min_nonempty: float = 0.15
    trim_hi: float = 0.10


DEFAULT_AUDITMATML_CONFIG = AuditMatMLConfig()


def _run_audit_dft_core(
    scores_dict: dict,
    oracle: MeteredOracle,
    q: float,
    seed: int,
    ctx: dict,
    *,
    use_lcb: bool = False,
    use_optcs: bool = False,
    prior_logit: np.ndarray | None = None,
    config: AuditMatMLConfig = DEFAULT_AUDITMATML_CONFIG,
) -> np.ndarray:
    """First-principles AuditDFT selection pipeline (derived strictly on Train/Val).

    Combines:
      1. Outside-in geometric shell peeling (`run_shell_peel`) under integer-BH
         single-error starvation `(B + 1) * q < 2.0`,
      2. Crown-jewel-protected dyadic EVPI sequential pilot (restricted to the
         certifiable horizon `K_hor = min(N, 25 * B)` when `N > 30 * B`) +
         dual-basis monotone cone working model (`dual_cone_logit_fit`) +
         feasible 10%-trimmed CRN Thompson screen selection
         (`choose_screen_feasible_trimmed`) when `(B + 1) * q >= 2.0`,
      3. Optional pilot-supervised, positive-contrasted elastic-net PU-Logit
         in-screen multi-model refinement (`pu_logit_sym_optcs` when
         `use_optcs=True`), preserving exact finite-sample leave-one-out null
         exchangeability (`E[FDP] <= q`).
    """
    cfg = config
    key = (ctx.get("lcb_predictor") or ctx["primary_predictor"]) if use_lcb else ctx["primary_predictor"]
    s_init = scores_dict[key]
    systems = ctx.get("systems")
    N, B = len(s_init), oracle.budget
    if N <= 1 or B <= 0 or N <= B:
        return np.zeros(0, dtype=int)

    s_j, rng_pilot, rng_mc, u_main, u_rand = _paired_streams(s_init, B, seed, tie_jitter=1e-11)
    order = None
    yp = np.zeros(0, dtype=int)

    if (prior_logit is None) and ((B + 1) * float(q) < 2.0):
        pilot, K_star = run_shell_peel(
            s_j,
            B,
            float(q),
            rng_pilot,
            lambda idx: int(oracle.query([int(idx)])[0]),
            systems=systems,
            sys_power=0.5,
        )
        rest = np.setdiff1d(np.arange(N), pilot) if len(pilot) else np.arange(N)
        n_main = B - len(pilot)
        if n_main <= 0 or len(rest) <= n_main:
            return np.zeros(0, dtype=int)
        K_star = min(len(rest), max(n_main + 1, K_star))
    elif (N <= cfg.unscreened_mult * B) and ((B + 1) * float(q) >= 2.0):
        pilot = np.zeros(0, dtype=int)
        rest = np.arange(N)
        n_main = B
        K_star = N
    else:
        n_pilot_max = choose_pilot_size_intbh(N, B, float(q), pilot_share=cfg.pilot_share, max_pilot=cfg.max_pilot)
        if n_pilot_max <= 0 or n_pilot_max >= N or (N - n_pilot_max) <= (B - n_pilot_max) or (B - n_pilot_max) <= 0:
            return np.zeros(0, dtype=int)
        r_prot = min(int(0.20 * B), N // 10) if B >= 20 else 0

        if prior_logit is not None:
            u0_eff = min(0.03, max(2.0 * float(B) / float(N), 1e-4))
            cand = stratified_pilot_protected(
                s_j, n_pilot_max, rng_pilot, u0=u0_eff, r_protect=r_prot, systems=systems, sys_power=0.5
            )
            yp = oracle.query(cand)
            pilot = cand
            n_main = B - len(pilot)
            rest = np.setdiff1d(np.arange(N), pilot)
            order = np.argsort(-s_j[rest], kind="stable")
            m_hat = recalibrate(prior_logit, pilot, yp)[rest]
            g_eval = 1.0 - m_hat[order]
            crn = make_screen_crn(n_main, len(rest), cfg.screen_draws, rng_mc)
            k_hat, _ = population_threshold(s_j[rest], m_hat, uniform_design(len(rest), n_main), float(q))
            K_star, _, _ = choose_screen_feasible_trimmed(
                g_eval,
                len(rest),
                k_hat,
                n_main,
                float(q),
                rng_mc,
                draws=cfg.screen_draws,
                min_nonempty=cfg.min_nonempty,
                trim_hi=cfg.trim_hi,
                crn=crn,
            )
        else:
            k_max = int(cfg.tail_probes)
            if N > cfg.horizon_trigger_mult * B and n_pilot_max > k_max + 2:
                order_full = np.argsort(-s_j, kind="stable")
                K_hor = min(N, int(cfg.horizon_cap_mult * B))
                n_head_p = n_pilot_max - k_max
                u0_h = min(0.03, max(2.0 * float(B) / float(K_hor), 1e-4))
                head_sub = stratified_pilot_protected(
                    s_j[order_full[:K_hor]],
                    n_head_p,
                    rng_pilot,
                    u0=u0_h,
                    r_protect=r_prot,
                    systems=(systems[order_full[:K_hor]] if systems is not None else None),
                    sys_power=0.5,
                )
                head_cand = order_full[:K_hor][head_sub]
                tail_sub = stratified_pilot_protected(
                    s_j[order_full[K_hor:]],
                    k_max,
                    rng_pilot,
                    u0=0.10,
                    r_protect=0,
                    systems=(systems[order_full[K_hor:]] if systems is not None else None),
                    sys_power=0.5,
                )
                tail_cand = order_full[K_hor:][tail_sub]
                cand = np.concatenate([head_cand, tail_cand])
            else:
                u0_eff = min(0.03, max(2.0 * float(B) / float(N), 1e-4))
                cand = stratified_pilot_protected(
                    s_j, n_pilot_max, rng_pilot, u0=u0_eff, r_protect=r_prot, systems=systems, sys_power=0.5
                )

            need_strict = ((B - k_max + 1) * float(q) < 2.0) or (N > cfg.horizon_cap_mult * B)
            min_pos = int(np.clip(np.ceil(k_max * (1.0 - float(q))), 2, k_max)) if need_strict else tail_probe_rule(float(q), k_max)[1]
            stopped_tail = False
            qmap = {}
            if len(cand) > k_max and k_max > 0:
                pos = 0
                for step, ic in enumerate(cand[::-1][:k_max], start=1):
                    yi = int(oracle.query([int(ic)])[0])
                    qmap[int(ic)] = yi
                    pos += yi
                    if pos >= min_pos:
                        stopped_tail = True
                        break
                    if pos + (k_max - step) < min_pos:
                        break
            clip_q = (
                min(cfg.clip_quantile_max, max(0.05, cfg.horizon_trigger_mult * float(B) / float(N)))
                if (N > cfg.horizon_trigger_mult * B)
                else cfg.clip_quantile_max
            )
            s_j_sorted = None
            if not stopped_tail:
                order_all_d = np.argsort(-s_j, kind="stable")
                s_j_sorted = s_j[order_all_d[::-1]]
                rem_list = dyadic_pilot_order([int(i) for i in cand if int(i) not in qmap])
                min_ev = max(8, int(np.ceil(cfg.evpi_min_frac * n_pilot_max)))
                for idx_next in rem_list:
                    if len(qmap) in (min_ev, min_ev + 4) and n_pilot_max >= 11:
                        p_cur = np.array(list(qmap.keys()), dtype=int)
                        y_cur = np.array(list(qmap.values()), dtype=int)
                        n_rem = B - len(p_cur)
                        fit_tmp = dual_cone_logit_fit(
                            s_j,
                            s_j[p_cur],
                            y_cur,
                            ridge_logit=cfg.ridge_logit,
                            ridge_lin=cfg.ridge_lin,
                            intercept_ridge=cfg.intercept_ridge,
                            clip_quantile=clip_q,
                            s_sorted=s_j_sorted,
                        )
                        keep_m = np.ones(N, dtype=bool)
                        keep_m[p_cur] = False
                        rest_sorted = order_all_d[keep_m[order_all_d]]
                        rng_ev = np.random.default_rng([seed, B, len(p_cur), 77])
                        g_post = fit_tmp.posterior_null_fn(s_j[rest_sorted], cfg.evpi_draws, rng_ev)
                        m_tmp = fit_tmp(s_j[rest_sorted])
                        kh_tmp, _ = population_threshold(
                            s_j[rest_sorted], m_tmp, uniform_design(len(rest_sorted), n_rem), float(q),
                            order=np.arange(len(rest_sorted), dtype=int),
                        )
                        grid_tmp = screen_grid_dense(len(rest_sorted), n_rem, kh_tmp)
                        if grid_tmp:
                            crn_tmp = make_screen_crn(n_rem, grid_tmp[-1], cfg.evpi_draws, rng_ev)
                            mat = np.column_stack([
                                mc_list_sizes(g_post, K, n_rem, float(q), cfg.evpi_draws, rng_ev, fixed_size=True, randomised=True, crn=crn_tmp)
                                for K in grid_tmp
                            ])
                            feas = (mat > 0).mean(axis=0) >= cfg.min_nonempty
                            if feas.any():
                                mf = mat[:, feas]
                                best_c = float(mf.mean(axis=0).max())
                                evpi = max(0.0, float(mf.max(axis=1).mean()) - best_c)
                                if evpi <= cfg.evpi_tol_scale * ((best_c / max(n_rem, 1)) + 0.5):
                                    break
                    qmap[int(idx_next)] = int(oracle.query([int(idx_next)])[0])
            pilot = np.array([int(i) for i in cand if int(i) in qmap], dtype=int)
            yp = np.array([qmap[int(i)] for i in pilot], dtype=int)
            n_main = B - len(pilot)
            rest = np.setdiff1d(np.arange(N), pilot)
            order = np.argsort(-s_j[rest], kind="stable")
            if stopped_tail:
                K_star = len(rest)
            else:
                fit = dual_cone_logit_fit(
                    s_j,
                    s_j[pilot],
                    yp,
                    ridge_logit=cfg.ridge_logit,
                    ridge_lin=cfg.ridge_lin,
                    intercept_ridge=cfg.intercept_ridge,
                    clip_quantile=clip_q,
                    s_sorted=s_j_sorted,
                )
                m_hat = fit(s_j[rest])
                g_eval = fit.posterior_null_fn(s_j[rest][order], cfg.screen_draws, rng_mc)
                crn = make_screen_crn(n_main, len(rest), cfg.screen_draws, rng_mc)
                k_hat, _ = population_threshold(s_j[rest], m_hat, uniform_design(len(rest), n_main), float(q))
                K_star, _, _ = choose_screen_feasible_trimmed(
                    g_eval,
                    len(rest),
                    k_hat,
                    n_main,
                    float(q),
                    rng_mc,
                    draws=cfg.screen_draws,
                    min_nonempty=cfg.min_nonempty,
                    trim_hi=cfg.trim_hi,
                    crn=crn,
                )

    if order is None:
        order = np.argsort(-s_j[rest], kind="stable")
    pool = rest[order[:K_star]]
    u = u_main[pool]
    d = np.zeros(K_star, dtype=bool)
    d[np.argsort(u)[: min(n_main, K_star)]] = True
    cal, test = pool[d], pool[~d]
    if len(cal) == 0 or len(test) == 0:
        return np.zeros(0, dtype=int)
    y_cal = oracle.query(cal)

    if use_optcs:
        if len(pilot) >= 4 and (0 < int(yp.sum()) < len(pilot)):
            union_idx = np.concatenate([pool, pilot])
            X_union = extract_screen_feature_matrix(scores_dict, union_idx, s_j[union_idx])
            if X_union is not None:
                X_scr = X_union[: len(pool)]
                X_pil = X_union[len(pool) :]
            else:
                X_scr, X_pil = None, None
            s_screen = pu_logit_sym_optcs(s_j[pool], X_scr, d, y_cal, X_pilot=X_pil, y_pilot=yp)
        else:
            X_scr = extract_screen_feature_matrix(scores_dict, pool, s_j[pool])
            s_screen = pu_logit_sym_optcs(s_j[pool], X_scr, d, y_cal)
        idx, _ = conformal_bh(s_screen[d], y_cal, s_screen[~d], float(q), u_rand[test])
    else:
        idx, _ = conformal_bh(s_j[cal], y_cal, s_j[test], float(q), u_rand[test])
    return test[idx]


def method_tilted_wcs(scores_dict, oracle: MeteredOracle, q: float, seed: int, ctx: dict) -> np.ndarray:
    """Pilot + power-tilted WCS (`gamma=0.5`, Jin & Candes arXiv:2307.09291) with finite-sample `dtm` pruning."""
    s = scores_dict[ctx["primary_predictor"]]
    N, B = len(s), oracle.budget
    if N <= B or B <= 2:
        return np.zeros(0, dtype=int)
    s_j, rng_pilot, rng_mc, _, _ = _paired_streams(s, B, seed)
    n_pilot = choose_pilot_size(N, B, q)
    if n_pilot <= 0 or n_pilot >= B or (N - n_pilot) <= (B - n_pilot):
        return np.zeros(0, dtype=int)
    pilot = stratified_pilot(s_j, n_pilot, rng_pilot, u0=0.03, systems=ctx.get("systems"))
    yp = oracle.query(pilot)
    rest = np.setdiff1d(np.arange(N), pilot)
    n_main = B - len(pilot)
    s_rest = s_j[rest]
    m_hat = monotone_logit_rank_fit(s_j, s_j[pilot], yp)(s_rest)
    k_hat, _ = population_threshold(s_rest, m_hat, uniform_design(len(rest), n_main), q)
    K = min(len(rest), max(2 * k_hat, 2 * n_main))
    if n_main >= K:
        return np.zeros(0, dtype=int)
    # Enforce Lemma-2 self-weight floor inside top-K so pi_i cannot vanish when m_hat -> 1
    top = np.argsort(-s_rest, kind="stable")[:K]
    avg_pi = n_main / K
    eff_cap = min(1.0 - 1e-6, max(0.5, min(0.95, 1.5 * avg_pi), 0.5 * (avg_pi + 1.0)))
    eff_floor = min(0.35 * avg_pi, 4.0 / (1.0 + float(q) * max(k_hat, 1)))
    from .designs import water_fill
    pi = np.zeros(len(s_rest), dtype=float)
    pi[top] = water_fill(np.clip(1.0 - m_hat[top], 0.0, 1.0) ** 0.5, float(n_main), eff_floor, eff_cap)
    active = np.nonzero(pi > 0)[0]
    if len(active) <= n_main:
        return np.zeros(0, dtype=int)
    d = _conditional_poisson_fixed(pi[active], n_main, rng_mc)
    cal_loc, test_loc = active[d], active[~d]
    if len(cal_loc) == 0 or len(test_loc) == 0:
        return np.zeros(0, dtype=int)
    y_cal = oracle.query(rest[cal_loc])
    w = (1.0 - pi) / np.where(pi > 0, pi, 1.0)
    big = 2.0 * np.abs(s_rest).max() + 1.0
    res = wcs(big * y_cal - s_rest[cal_loc], w[cal_loc], -s_rest[test_loc], w[test_loc], q, prune="dtm")
    return rest[test_loc[res.selected]]


def method_neyman_wcs(scores_dict, oracle: MeteredOracle, q: float, seed: int, ctx: dict) -> np.ndarray:
    """Pilot + Theorem 2 constrained Neyman WCS with finite-sample `dtm` pruning."""
    s = scores_dict[ctx["primary_predictor"]]
    N, B = len(s), oracle.budget
    if N <= B or B <= 2:
        return np.zeros(0, dtype=int)
    s_j, rng_pilot, rng_mc, _, _ = _paired_streams(s, B, seed)
    n_pilot = choose_pilot_size(N, B, q)
    if n_pilot <= 0 or n_pilot >= B or (N - n_pilot) <= (B - n_pilot):
        return np.zeros(0, dtype=int)
    pilot = stratified_pilot(s_j, n_pilot, rng_pilot, u0=0.03, systems=ctx.get("systems"))
    yp = oracle.query(pilot)
    rest = np.setdiff1d(np.arange(N), pilot)
    n_main = B - len(pilot)
    s_rest = s_j[rest]
    if n_main >= len(s_rest):
        return np.zeros(0, dtype=int)
    m_hat = monotone_logit_rank_fit(s_j, s_j[pilot], yp)(s_rest)
    avg_pi = n_main / len(s_rest)
    eff_cap = min(1.0 - 1e-6, max(0.35, min(0.95, 1.6 * avg_pi), 0.5 * (avg_pi + 1.0)))
    eff_slack = min(10.0, 0.5 * n_main * float(q))
    pi = neyman_design(s_rest, m_hat, n_main, q, floor=0.0, cap=eff_cap, slack=eff_slack)
    active = np.nonzero(pi > 0)[0]
    if len(active) <= n_main:
        return np.zeros(0, dtype=int)
    d = _conditional_poisson_fixed(pi[active], n_main, rng_mc)
    cal_loc, test_loc = active[d], active[~d]
    if len(cal_loc) == 0 or len(test_loc) == 0:
        return np.zeros(0, dtype=int)
    y_cal = oracle.query(rest[cal_loc])
    w = (1.0 - pi) / np.where(pi > 0, pi, 1.0)
    big = 2.0 * np.abs(s_rest).max() + 1.0
    res = wcs(big * y_cal - s_rest[cal_loc], w[cal_loc], -s_rest[test_loc], w[test_loc], q, prune="dtm")
    return rest[test_loc[res.selected]]


def method_audit_transfer(scores_dict, oracle: MeteredOracle, q: float, seed: int, ctx: dict) -> np.ndarray:
    """Source-prior screen baseline (`carried_model` from Train + target pilot `recalibrate`)."""
    s = scores_dict[ctx["primary_predictor"]]
    src = ctx.get("source_prior")
    prior_logit = None
    if src is not None and len(src[0]) >= 20 and np.unique(src[1]).size >= 2:
        s_src, y_src = src
        if len(s_src) > 6000:
            rng_s = np.random.default_rng([seed, 505])
            take = rng_s.choice(len(s_src), size=6000, replace=False)
            s_src, y_src = s_src[take], y_src[take]
        p_prior = np.clip(carried_model(s_src, s_src, y_src, s), 1e-5, 1.0 - 1e-5)
        prior_logit = np.log(p_prior / (1.0 - p_prior))
    return _run_audit_dft_core(scores_dict, oracle, q, seed, ctx, use_lcb=False, use_optcs=False, prior_logit=prior_logit)


def method_audit_dft(scores_dict, oracle: MeteredOracle, q: float, seed: int, ctx: dict) -> np.ndarray:
    """Ablation: `AuditMatML` screen design on a single base predictor (no ensemble LCB or in-screen re-ranking)."""
    return _run_audit_dft_core(scores_dict, oracle, q, seed, ctx, use_lcb=False, use_optcs=False)


def method_audit_dft_lcb(scores_dict, oracle: MeteredOracle, q: float, seed: int, ctx: dict) -> np.ndarray:
    """Ablation: `AuditMatML` with epistemic ensemble `lcb_score` (without in-screen PU-Logit re-ranking)."""
    return _run_audit_dft_core(scores_dict, oracle, q, seed, ctx, use_lcb=True, use_optcs=False)


def method_auditmatml(scores_dict, oracle: MeteredOracle, q: float, seed: int, ctx: dict) -> np.ndarray:
    """`AuditMatML`: unified adaptive screen design + epistemic LCB + positive-contrasted in-screen score refinement."""
    return _run_audit_dft_core(scores_dict, oracle, q, seed, ctx, use_lcb=True, use_optcs=True)


# Backward-compatible callable aliases
method_audit_dft_optcs = method_auditmatml
method_auditmatml_no_rerank = method_audit_dft_lcb
method_auditmatml_single_model = method_audit_dft


def method_oracle_screen(scores_dict, oracle: MeteredOracle, q: float, seed: int, ctx: dict) -> np.ndarray:
    """Non-deployable theoretical reference using true `m_hat = y` for screen sizing only."""
    lcb_key = ctx.get("lcb_predictor") or ctx["primary_predictor"]
    s = scores_dict[lcb_key]
    y_true = ctx["oracle_y_for_ceiling"]
    N, B = len(s), oracle.budget
    if N <= B or B <= 0:
        return np.zeros(0, dtype=int)
    s_j, _, rng_mc, u_main, u_rand = _paired_streams(s, B, seed, tie_jitter=1e-11)
    order = np.argsort(-s_j, kind="stable")
    m_hat = y_true.astype(float)
    g = 1.0 - m_hat[order]
    crn = make_screen_crn(B, N, 250, rng_mc)
    k_hat, _ = population_threshold(s_j, m_hat, uniform_design(N, B), float(q))
    K_star, _, _ = choose_screen_feasible_trimmed(
        g, N, k_hat, B, float(q), rng_mc, draws=250, min_nonempty=0.15, trim_hi=0.10, crn=crn
    )
    pool = order[:K_star]
    d = np.zeros(K_star, dtype=bool)
    d[np.argsort(u_main[pool])[: min(B, K_star)]] = True
    cal, test = pool[d], pool[~d]
    if len(cal) == 0 or len(test) == 0:
        return np.zeros(0, dtype=int)
    y_cal = oracle.query(cal)
    idx, _ = conformal_bh(s_j[cal], y_cal, s_j[test], float(q), u_rand[test])
    return test[idx]


BENCHMARK_METHODS = {
    "greedy_top_b": ("Unguaranteed", method_greedy_top_b),
    "plug_in_slice": ("Unguaranteed", method_plug_in_slice),
    "empirical_bayes_lfdr": ("Unguaranteed", method_empirical_bayes_lfdr),
    "active_ucb_conformal": ("Unguaranteed", method_active_ucb_conformal),
    "source_conformal": ("Borrowed-CP", method_source_conformal),
    "unscreened_conformal": ("Valid-CP", method_unscreened_conformal),
    "fixed_top_k_conformal": ("Valid-CP", method_fixed_top_k_conformal),
    "audit_transfer": ("Valid-CP", method_audit_transfer),
    "tilted_wcs": ("Valid-WCS", method_tilted_wcs),
    "neyman_wcs": ("Valid-WCS", method_neyman_wcs),
    "auditmatml": ("Valid-AuditMatML", method_auditmatml),
}

ABLATION_METHODS = {
    "auditmatml_single_model": ("Ablation", method_auditmatml_single_model),
    "auditmatml_no_rerank": ("Ablation", method_auditmatml_no_rerank),
    "audit_dft": ("Ablation", method_audit_dft),
    "audit_dft_lcb": ("Ablation", method_audit_dft_lcb),
    "audit_dft_optcs": ("Valid-AuditMatML", method_auditmatml),
}

def method_auditmatml_bifidelity(scores_dict: dict, bi_oracle, q: float, seed: int, ctx: dict) -> np.ndarray:
    """Metered two-fidelity `AuditMatML` pipeline operating strictly through `BiFidelityMeteredOracle` / `SubprocessBiFidelityOracleProxy`."""
    from scipy.special import expit, logit
    from .designs import dual_cone_logit_fit, monotone_logit_rank_fit, population_threshold, stratified_pilot_protected, uniform_design
    from .theory import choose_screen_feasible_trimmed, make_screen_crn

    key = ctx.get("lcb_predictor") or ctx["primary_predictor"]
    s0 = np.asarray(scores_dict[key], dtype=float)
    N = len(s0)
    B = float(bi_oracle.budget)
    r = float(bi_oracle.cost_ratio)
    sigma1 = float(ctx.get("cheap_sigma", 0.45))
    if N <= 2 or B <= 0 or r <= 0:
        return np.zeros(0, dtype=int)

    probe_share = 0.10
    top_probe = 0.05
    threshold = 0.80
    deep_share = 0.75
    rng = np.random.default_rng([seed, int(round(B)), int(round(r)), 21])
    n_probe = min(int(np.floor(probe_share * B * r + 1e-9)), N)
    if n_probe <= 0:
        return np.zeros(0, dtype=int)
    order0 = np.argsort(-s0, kind="stable")

    k_head = min(N, max(n_probe, min(int(top_probe * N), 5 * int(round(B)))))
    use_two_zone = (int(round(B)) >= 35) and (N > 12 * int(round(B))) and (n_probe >= 16)
    if use_two_zone:
        k_head_z = min(N, max(n_probe // 2 + 1, 3 * int(round(B))))
        k_mid_z = min(N, max(k_head_z + 4, min(int(0.60 * N), 15 * int(round(B)))))
        n_p1 = min(k_head_z, int(round(0.60 * n_probe)))
        n_p2 = min(max(0, k_mid_z - k_head_z), n_probe - n_p1)
        p1 = rng.choice(order0[:k_head_z], size=n_p1, replace=False)
        p2 = rng.choice(order0[k_head_z:k_mid_z], size=n_p2, replace=False) if n_p2 > 0 else np.zeros(0, dtype=int)
        probe = np.concatenate([p1, p2])
        f1_probe = bi_oracle.query_cheap(probe)
        f1_p1 = f1_probe[: len(p1)]
        frac_head = float((f1_p1 <= 1e-6).mean()) if len(p1) else 0.0
        if len(p2) > 0:
            w_p = np.concatenate([
                np.full(len(p1), float(k_head_z) / len(p1)),
                np.full(len(p2), float(k_mid_z - k_head_z) / len(p2)),
            ])
            ord_pr = np.argsort(-s0[probe], kind="stable")
            w_ord = w_p[ord_pr]
            y1_ord = (f1_probe[ord_pr] <= 1e-6).astype(float)
            W_cum = np.cumsum(w_ord)
            P_cum = np.cumsum(w_ord * y1_ord)
            pure_idx = np.nonzero((P_cum / np.maximum(W_cum, 1e-9)) >= (1.0 - 1.15 * float(q)))[0]
            k_s0_cert = float(P_cum[pure_idx[-1]]) if len(pure_idx) else 0.0
            n1_cap = float(deep_share) * B * r
            cov_idx = np.searchsorted(W_cum, n1_cap, side="right")
            pos_f1_harvest = float(P_cum[min(cov_idx, len(P_cum) - 1)]) if cov_idx > 0 else 0.0
            mid_treasure = pos_f1_harvest > 1.35 * max(k_s0_cert, float(B))
        else:
            mid_treasure = False
    else:
        probe = rng.choice(order0[:k_head], size=n_probe, replace=False)
        f1_probe = bi_oracle.query_cheap(probe)
        frac_head = float((f1_probe <= 1e-6).mean())
        mid_treasure = False

    if (frac_head >= threshold) and (not mid_treasure):
        b_rem = int(np.floor(float(B) - len(probe) / float(r) + 1e-9))
        if N <= b_rem or b_rem <= 0:
            return np.zeros(0, dtype=int)

        class _ExpAdapter:
            budget = b_rem
            def query(self, indices):
                return bi_oracle.query_expensive(indices)

        return _run_audit_dft_core({"s0": s0}, _ExpAdapter(), float(q), int(seed), {"primary_predictor": "s0"})

    n2 = max(1, int(round((1.0 - deep_share) * B)))
    B_equiv = max(int(n2), int(np.floor(B + 1e-9)))
    min_n2 = min(int(round(0.55 * B_equiv)), max(2, int(np.ceil(1.0 / float(q) - 1.0 + 1e-9))))
    if n2 < min_n2 and B >= min_n2 + (1.0 / r):
        n2 = min_n2
    n1 = max(len(probe), int(np.floor((B - float(n2)) * r + 1e-9)))

    rng1 = np.random.default_rng([seed, n1, n2, 1])
    rng_p2 = np.random.default_rng([seed, n1, n2, 2])
    rng_mc = np.random.default_rng([seed, n1, n2, 3])
    u2 = np.random.default_rng([seed, n1, n2, 7]).uniform(size=N)
    U = np.random.default_rng([seed, n1, n2, 11]).uniform(size=N)

    A1 = np.zeros(N, dtype=bool)
    K1 = int(min(N, max(int(round(2.0 * n1)), min(int(0.2 * N), 15 * B_equiv))))
    A1[probe] = True
    extra = int(n1) - int(A1.sum())
    if extra > 0:
        free = order0[:K1][~A1[order0[:K1]]]
        if len(free) > 0:
            A1[rng1.choice(free, size=min(extra, len(free)), replace=False)] = True

    lab = np.nonzero(A1)[0]
    f1_lab = bi_oracle.query_cheap(lab)
    y1_lab = (f1_lab <= 0).astype(int)
    n1_used = int(len(lab))
    if n1 > n1_used:
        max_n2_add = int(np.floor((B - float(n2) - n1_used / r) + 1e-9))
        if max_n2_add > 0:
            n2 = min(N - 1, int(n2) + max_n2_add)
    if N <= n2 or n2 <= 0:
        return np.zeros(0, dtype=int)

    m0 = np.clip(monotone_logit_rank_fit(s0, s0[lab], y1_lab)(s0), 1e-5, 1.0 - 1e-5)
    p = m0.copy()
    p_f1 = np.clip(norm.cdf(-f1_lab / max(sigma1, 1e-6)), 1e-5, 1.0 - 1e-5)
    gamma_eff = 0.75 * (1.0 - float(len(lab)) / float(N))
    if gamma_eff > 1e-6 and len(lab) >= 2:
        l0_lab = logit(m0[lab])
        p[lab] = expit(logit(p_f1) + gamma_eff * (l0_lab - float(np.median(l0_lab))))
    else:
        p[lab] = p_f1
    p = np.clip(p, 1e-5, 1.0 - 1e-5)
    s2 = p + 1e-9 * (s0 - s0.min()) / (np.ptp(s0) + 1e-12)

    ord_lab = np.argsort(-s0[lab], kind="stable")
    head_rate = float(y1_lab[ord_lab[: max(1, len(lab) // 4)]].mean())
    tail_rate = float(y1_lab[ord_lab[len(lab) // 2 :]].mean()) if len(lab) >= 10 else 0.0
    cheap_flood = (float(len(lab)) / float(N) > 0.40) and (tail_rate > 0.22) and ((head_rate - tail_rate) < 0.22)

    if (int(n2) >= 35 or (int(n2) >= 20 and cheap_flood)) and N > 8 * int(n2):
        n2_pil = min(8, max(5, int(round(0.15 * int(n2)))))
        u0_2 = min(0.03, max(2.0 * float(n2) / float(N), 1e-4))
        pil2 = stratified_pilot_protected(s2, n2_pil, rng_p2, u0=u0_2, r_protect=min(4, int(n2) // 5))
        y2_pil = bi_oracle.query_expensive(pil2)
        rest2 = np.setdiff1d(np.arange(N), pil2)
        n2_main = int(n2) - len(pil2)
        if cheap_flood and (float(p[pil2].mean()) - float(y2_pil.mean()) > 0.18):
            s2_rank = np.empty(N, dtype=float)
            s2_rank[lab] = -f1_lab / max(sigma1, 1e-6) + 0.45 * norm.ppf(
                np.clip((rankdata(s0[lab]) - 0.5) / len(lab), 1e-4, 1.0 - 1e-4)
            )
            not_lab = np.setdiff1d(np.arange(N), lab)
            if len(not_lab):
                s2_rank[not_lab] = logit(m0[not_lab]) - 2.0
            s2 = s2_rank
            ord2 = np.argsort(-s2[rest2], kind="stable")
            fit2 = dual_cone_logit_fit(s2, s2[pil2], y2_pil, ridge_logit=0.06, ridge_lin=0.60, intercept_ridge=0.04)
            p_recal = fit2(s2[rest2])
            g2 = fit2.posterior_null_fn(s2[rest2][ord2], 250, rng_mc)
            kh2, _ = population_threshold(
                s2[rest2][ord2], p_recal[ord2], uniform_design(len(rest2), n2_main), q,
                order=np.arange(len(rest2), dtype=int),
            )
            crn = make_screen_crn(n2_main, len(rest2), 250, rng_mc)
            K, _, _ = choose_screen_feasible_trimmed(
                g2, len(rest2), kh2, n2_main, q, rng_mc, draws=250, min_nonempty=0.15, trim_hi=0.10, crn=crn
            )
            pool = rest2[ord2[:K]]
        else:
            prior_logit = logit(p)
            p_recal = recalibrate(prior_logit, pil2, y2_pil, ridge=1.5)
            ord2 = np.argsort(-s2[rest2], kind="stable")
            g2 = 1.0 - p_recal[rest2][ord2]
            kh2, _ = population_threshold(
                s2[rest2][ord2], p_recal[rest2][ord2], uniform_design(len(rest2), n2_main), q,
                order=np.arange(len(rest2), dtype=int),
            )
            K, _, _ = choose_screen_feasible_trimmed(g2, len(rest2), kh2, n2_main, q, rng_mc, draws=250, min_nonempty=0.15, trim_hi=0.10)
            pool = rest2[ord2[:K]]
    else:
        n2_main = int(n2)
        ord2 = np.argsort(-s2, kind="stable")
        g2 = 1.0 - p[ord2]
        kh2, _ = population_threshold(s2[ord2], p[ord2], uniform_design(N, n2_main), q, order=np.arange(N, dtype=int))
        K, _, _ = choose_screen_feasible_trimmed(g2, N, kh2, n2_main, q, rng_mc, draws=250, min_nonempty=0.15, trim_hi=0.10)
        pool = ord2[:K]

    Kp = len(pool)
    d = np.zeros(Kp, dtype=bool)
    d[np.argsort(u2[pool])[: min(n2_main, Kp)]] = True
    cal, test = pool[d], pool[~d]
    if len(cal) == 0 or len(test) == 0:
        return np.zeros(0, dtype=int)
    y2_cal = bi_oracle.query_expensive(cal)
    X_bi = None
    if Kp >= 20:
        Z_bi = [
            norm.ppf(np.clip((rankdata(c, method="average") - 0.5) / Kp, 1e-4, 1.0 - 1e-4))
            for c in (s2[pool], s0[pool])
        ]
        X_bi = np.column_stack(Z_bi)
    s_final = pu_logit_sym_optcs(
        s2[pool], X_bi, d, y2_cal, l2_reg=16.0, max_rho_no_pilot=1.0, screen_gain_margin=-1e9
    )
    idx, _ = conformal_bh(s_final[d], y2_cal, s_final[~d], q, U[test])
    return test[idx]


BIFIDELITY_METHODS = {
    "auditmatml_bifidelity": ("Valid-BiFidelity", method_auditmatml_bifidelity),
}

ALL_REGISTERED_METHODS = {**BENCHMARK_METHODS, **ABLATION_METHODS, **BIFIDELITY_METHODS}


def _pack_draw_metrics(
    seed: int,
    budget: int,
    q: float,
    oracle: MeteredOracle,
    sel: np.ndarray,
    y: np.ndarray,
    y_fin: np.ndarray,
) -> dict:
    cert = int(len(sel))
    tr = int(y[sel].sum()) if cert else 0
    fin = int(y_fin[sel].sum()) if cert else 0
    fdp = (1.0 - tr / cert) if cert > 0 else 0.0
    fdp_fin = (1.0 - fin / cert) if cert > 0 else 0.0
    n_pos_total = max(int(y.sum()), 1)
    aud_hits = oracle.audited_hits
    rel = max(oracle.relaxed_count, int(oracle.spent))
    random_hits = min(int(budget), len(y)) * (float(y.sum()) / max(len(y), 1))
    return {
        "seed": int(seed),
        "budget": int(budget),
        "q": float(q),
        "labels_spent": int(oracle.spent),
        "relaxed": int(rel),
        "certified": cert,
        "true_certified": tr,
        "final_certified": fin,
        "audited_hits": int(aud_hits),
        "total_true": int(aud_hits + tr),
        "random_hits_at_b": float(random_hits),
        "certified_recall": tr / n_pos_total,
        "total_recall": (aud_hits + tr) / n_pos_total,
        "certified_share": cert / max(len(y), 1),
        "fdp": float(fdp),
        "fdp_final": float(fdp_fin),
        "fdp_nonempty": float(fdp) if cert > 0 else np.nan,
        "empty": bool(cert == 0),
        "certified_per_label": cert / max(int(budget), 1),
        "true_per_relaxation": (tr / float(rel)) if rel > 0 else np.nan,
        "label_commitment_sha256": oracle.label_commitment_sha256,
    }


def summarise_method_draws(draw_rows: list[dict], pool_size: int | None = None, n_positives: int | None = None) -> dict:
    """Aggregate draw-level outputs with separated audited vs certified hits, quantiles, and conditional FDR."""
    if not draw_rows:
        return {}
    cert = np.array([r["certified"] for r in draw_rows], dtype=float)
    tr = np.array([r["true_certified"] for r in draw_rows], dtype=float)
    aud = np.array([r["audited_hits"] for r in draw_rows], dtype=float)
    tot = np.array([r["total_true"] for r in draw_rows], dtype=float)
    fdp = np.array([r["fdp"] for r in draw_rows], dtype=float)
    emp = np.array([r["empty"] for r in draw_rows], dtype=float)
    rec = np.array([r["certified_recall"] for r in draw_rows], dtype=float)
    rel = np.array([r["relaxed"] for r in draw_rows], dtype=float)
    rnd = np.array([r["random_hits_at_b"] for r in draw_rows], dtype=float)

    n = len(draw_rows)
    nonempty = cert > 0
    cond_fdr = float(fdp[nonempty].mean()) if nonempty.any() else 0.0
    cond_fdr_sem = float(fdp[nonempty].std(ddof=1) / np.sqrt(nonempty.sum())) if nonempty.sum() > 1 else 0.0

    out = {
        "draws": n,
        "budget": int(draw_rows[0]["budget"]),
        "q": float(draw_rows[0]["q"]),
        "audited_hits": float(aud.mean()),
        "audited_hits_sem": float(aud.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
        "certified": float(cert.mean()),
        "certified_sem": float(cert.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
        "certified_q10": float(np.quantile(cert, 0.10)),
        "certified_q50": float(np.quantile(cert, 0.50)),
        "certified_q90": float(np.quantile(cert, 0.90)),
        "true_certified": float(tr.mean()),
        "true_certified_sem": float(tr.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
        "true_q10": float(np.quantile(tr, 0.10)),
        "true_q50": float(np.quantile(tr, 0.50)),
        "true_q90": float(np.quantile(tr, 0.90)),
        "total_true": float(tot.mean()),
        "random_hits_at_b": float(rnd.mean()),
        "certified_recall": float(rec.mean()),
        "certified_recall_q50": float(np.quantile(rec, 0.50)),
        "fdr": float(fdp.mean()),
        "fdr_sem": float(fdp.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
        "conditional_fdr_nonempty": cond_fdr,
        "conditional_fdr_sem": cond_fdr_sem,
        "n_nonempty_draws": int(nonempty.sum()),
        "empty": float(emp.mean()),
        "relaxed": float(rel.mean()),
        "certified_per_label": float(cert.mean()) / max(int(draw_rows[0]["budget"]), 1),
        "true_per_label": float(tr.mean()) / max(int(draw_rows[0]["budget"]), 1),
        "true_per_relaxation": (float(tr.mean()) / float(rel.mean())) if float(rel.mean()) > 0 else np.nan,
    }
    if pool_size is not None:
        out["N"] = int(pool_size)
    if n_positives is not None:
        out["n_positives"] = int(n_positives)
    return out


def _validate_shortlist(sel: np.ndarray, oracle: MeteredOracle, n_total: int) -> np.ndarray:
    sel = np.asarray(sel, dtype=int).ravel()
    if len(sel) == 0:
        return sel
    sel = np.unique(sel)
    if (sel < 0).any() or (sel >= n_total).any():
        raise IndexError("Selected index out of bounds.")
    queried_set = set(oracle.queried_indices.tolist())
    if any(int(i) in queried_set for i in sel.tolist()):
        raise ValueError("Method returned already-audited indices inside its unaudited shortlist.")
    return sel


def evaluate_method_draw(
    method_fn,
    scores_dict: dict,
    y: np.ndarray,
    budget: int,
    q: float,
    seed: int,
    primary_predictor: str,
    lcb_predictor: str | None = None,
    systems=None,
    y_final=None,
    subsystem_closure: bool = False,
    source_prior=None,
    allow_oracle_ceiling: bool = False,
    expected_label_sha256: str | None = None,
    system_complete_cost: bool | None = None,
    matched_lcb: bool = False,
) -> dict:
    """Run one metered evaluation draw and verify disjointness of certified test indices."""
    y = np.asarray(y, dtype=int)
    y_fin = y if y_final is None else np.asarray(y_final, dtype=int)
    oracle = MeteredOracle(
        y,
        budget=budget,
        systems=systems,
        subsystem_closure=subsystem_closure,
        expected_label_sha256=expected_label_sha256,
        system_complete_cost=system_complete_cost,
    )
    eff_primary = lcb_predictor if (matched_lcb and lcb_predictor is not None) else primary_predictor
    ctx = {
        "primary_predictor": eff_primary,
        "lcb_predictor": lcb_predictor,
        "systems": systems,
        "source_prior": source_prior,
    }
    if allow_oracle_ceiling:
        ctx["oracle_y_for_ceiling"] = y

    sel = _validate_shortlist(method_fn(scores_dict, oracle, q, seed, ctx), oracle, len(y))
    return _pack_draw_metrics(seed, budget, q, oracle, sel, y, y_fin)


def _serve_oracle_ipc(parent_conn, proc, oracle: MeteredOracle, timeout: float) -> np.ndarray:
    while True:
        if not parent_conn.poll(timeout):
            proc.terminate()
            raise TimeoutError(f"Isolated method evaluation timed out after {timeout}s.")
        tag, payload = parent_conn.recv()
        if tag == "QUERY":
            try:
                ans = oracle.query(payload)
                parent_conn.send(("OK", ans))
            except BudgetExceededError as exc:
                parent_conn.send(("BUDGET_ERR", str(exc)))
            except IndexError as exc:
                parent_conn.send(("INDEX_ERR", str(exc)))
        elif tag == "RESULT":
            return np.asarray(payload, dtype=int).ravel()
        elif tag == "EXC_BUDGET":
            raise BudgetExceededError(payload)
        elif tag in ("EXC_OTHER", "EXC_INIT"):
            raise RuntimeError(payload)
        else:
            raise RuntimeError(f"Unexpected IPC message: {tag}")


def evaluate_pool_isolated(
    method_spec,
    scores_dict: dict,
    y: np.ndarray,
    budget: int,
    q: float,
    seeds,
    primary_predictor: str,
    lcb_predictor: str | None = None,
    systems=None,
    y_final=None,
    subsystem_closure: bool = False,
    source_prior=None,
    timeout: float = 120.0,
    expected_label_sha256: str | None = None,
    system_complete_cost: bool | None = None,
    matched_lcb: bool = False,
) -> list[dict]:
    """Evaluate multiple draw seeds on one pool using a single spawned child process.

    Keeps zero ground-truth labels inside the child process address space while
    amortising Python interpreter startup and score serialization across all seeds.
    """
    seed_list = [int(s) for s in seeds]
    if not seed_list:
        return []
    y = np.asarray(y, dtype=int)
    y_fin = y if y_final is None else np.asarray(y_final, dtype=int)
    commit_hash = compute_label_commitment_sha256(y)
    if expected_label_sha256 is not None and commit_hash != str(expected_label_sha256):
        raise CommitmentMismatchError(
            f"Label SHA-256 mismatch: expected {expected_label_sha256}, got {commit_hash}."
        )
    eff_primary = lcb_predictor if (matched_lcb and lcb_predictor is not None) else primary_predictor
    ctx = {
        "primary_predictor": eff_primary,
        "lcb_predictor": lcb_predictor,
        "systems": systems,
        "source_prior": source_prior,
    }

    mp_ctx = mp.get_context("spawn")
    parent_conn, child_conn = mp_ctx.Pipe(duplex=True)
    proc = mp_ctx.Process(
        target=_isolated_pool_worker,
        args=(child_conn, method_spec, scores_dict, len(y), int(budget), float(q), ctx, commit_hash),
    )
    proc.start()
    child_conn.close()

    rows = []
    try:
        if not parent_conn.poll(timeout):
            proc.terminate()
            raise TimeoutError(f"Isolated worker startup timed out after {timeout}s.")
        init_tag, init_payload = parent_conn.recv()
        if init_tag != "READY":
            raise RuntimeError(init_payload)

        for sd in seed_list:
            oracle = MeteredOracle(
                y,
                budget=budget,
                systems=systems,
                subsystem_closure=subsystem_closure,
                system_complete_cost=system_complete_cost,
                _precomputed_sha256=commit_hash,
            )
            parent_conn.send(("RUN_SEED", sd))
            raw_sel = _serve_oracle_ipc(parent_conn, proc, oracle, timeout)
            sel = _validate_shortlist(raw_sel, oracle, len(y))
            rows.append(_pack_draw_metrics(sd, budget, q, oracle, sel, y, y_fin))

        parent_conn.send(("STOP", None))
    finally:
        parent_conn.close()
        proc.join(timeout=5.0)
        if proc.is_alive():
            proc.kill()
    return rows


def evaluate_method_isolated(
    method_spec,
    scores_dict: dict,
    y: np.ndarray,
    budget: int,
    q: float,
    seed: int,
    primary_predictor: str,
    lcb_predictor: str | None = None,
    systems=None,
    y_final=None,
    subsystem_closure: bool = False,
    source_prior=None,
    timeout: float = 120.0,
    expected_label_sha256: str | None = None,
    system_complete_cost: bool | None = None,
    matched_lcb: bool = False,
) -> dict:
    """Evaluate an external method inside a spawned subprocess with zero ground-truth labels in memory."""
    return evaluate_pool_isolated(
        method_spec,
        scores_dict,
        y,
        budget,
        q,
        (int(seed),),
        primary_predictor,
        lcb_predictor=lcb_predictor,
        systems=systems,
        y_final=y_final,
        subsystem_closure=subsystem_closure,
        source_prior=source_prior,
        timeout=timeout,
        expected_label_sha256=expected_label_sha256,
        system_complete_cost=system_complete_cost,
        matched_lcb=matched_lcb,
    )[0]


def _pack_bifidelity_draw_metrics(
    seed: int,
    budget: float,
    cost_ratio: float,
    q: float,
    bi_oracle: BiFidelityMeteredOracle,
    sel: np.ndarray,
    y2: np.ndarray,
) -> dict:
    cert = int(len(sel))
    tr = int(y2[sel].sum()) if cert else 0
    fdp = (1.0 - tr / cert) if cert > 0 else 0.0
    n_pos_total = max(int(y2.sum()), 1)
    aud_hits = bi_oracle.audited_hits
    n2_sp = int(bi_oracle.n2_spent)
    eq_sp = float(bi_oracle.expensive_equiv_spent)
    random_hits = min(int(round(budget)), len(y2)) * (float(y2.sum()) / max(len(y2), 1))
    return {
        "seed": int(seed),
        "budget": int(round(budget)),
        "cost_ratio": float(cost_ratio),
        "q": float(q),
        "n1_cheap": int(bi_oracle.n1_spent),
        "n2_expensive": n2_sp,
        "expensive_equiv_spent": eq_sp,
        "labels_spent": n2_sp,
        "relaxed": n2_sp,
        "certified": cert,
        "true_certified": tr,
        "final_certified": tr,
        "audited_hits": int(aud_hits),
        "total_true": int(aud_hits + tr),
        "random_hits_at_b": float(random_hits),
        "certified_recall": tr / n_pos_total,
        "total_recall": (aud_hits + tr) / n_pos_total,
        "certified_share": cert / max(len(y2), 1),
        "fdp": float(fdp),
        "fdp_final": float(fdp),
        "fdp_nonempty": float(fdp) if cert > 0 else np.nan,
        "empty": bool(cert == 0),
        "certified_per_label": cert / max(float(budget), 1.0),
        "true_per_relaxation": (tr / float(n2_sp)) if n2_sp > 0 else np.nan,
        "label_commitment_sha256": bi_oracle.label_commitment_sha256,
    }


def evaluate_bifidelity_draw(
    method_fn,
    scores_dict: dict,
    f1: np.ndarray,
    y2: np.ndarray,
    budget: float,
    cost_ratio: float,
    q: float,
    seed: int,
    primary_predictor: str,
    lcb_predictor: str | None = None,
    cheap_sigma: float = 0.45,
) -> dict:
    """Run one metered two-fidelity evaluation draw and verify disjointness from expensive audited indices."""
    f1_arr = np.asarray(f1, dtype=float)
    y2_arr = np.asarray(y2, dtype=int)
    bi_oracle = BiFidelityMeteredOracle(f1_arr, y2_arr, budget=float(budget), cost_ratio=float(cost_ratio))
    ctx = {
        "primary_predictor": primary_predictor,
        "lcb_predictor": lcb_predictor,
        "cheap_sigma": float(cheap_sigma),
        "cost_ratio": float(cost_ratio),
    }
    sel = _validate_shortlist(method_fn(scores_dict, bi_oracle, q, seed, ctx), bi_oracle, len(y2_arr))
    return _pack_bifidelity_draw_metrics(seed, budget, cost_ratio, q, bi_oracle, sel, y2_arr)


def _isolated_bifidelity_pool_worker(conn, method_spec, scores_dict, pool_size, budget, cost_ratio, q, ctx, commit_hash):
    """Persistent isolated subprocess worker for two-fidelity methods with zero cheap or expensive labels in memory."""
    try:
        fn = _resolve_callable_spec(method_spec)
        conn.send(("READY", None))
        while True:
            msg_tag, msg_val = conn.recv()
            if msg_tag == "STOP":
                break
            if msg_tag != "RUN_SEED":
                conn.send(("EXC_OTHER", f"Unknown worker command: {msg_tag}"))
                break
            seed = int(msg_val)
            proxy = SubprocessBiFidelityOracleProxy(
                conn,
                pool_size=pool_size,
                budget=budget,
                cost_ratio=cost_ratio,
                label_commitment_sha256=commit_hash,
            )
            try:
                sel = np.asarray(fn(scores_dict, proxy, q, seed, ctx), dtype=int).ravel()
                conn.send(("RESULT", sel))
            except BudgetExceededError as exc:
                conn.send(("EXC_BUDGET", str(exc)))
            except Exception as exc:
                conn.send(("EXC_OTHER", f"{type(exc).__name__}: {exc}"))
    except Exception as exc:
        try:
            conn.send(("EXC_INIT", f"{type(exc).__name__}: {exc}"))
        except Exception:
            pass
    finally:
        conn.close()


def _serve_bifidelity_oracle_ipc(parent_conn, proc, bi_oracle: BiFidelityMeteredOracle, timeout: float) -> np.ndarray:
    while True:
        if not parent_conn.poll(timeout):
            proc.terminate()
            raise TimeoutError(f"Isolated bi-fidelity method evaluation timed out after {timeout}s.")
        tag, payload = parent_conn.recv()
        if tag == "QUERY_CHEAP":
            try:
                ans = bi_oracle.query_cheap(payload)
                parent_conn.send(("OK", ans))
            except BudgetExceededError as exc:
                parent_conn.send(("BUDGET_ERR", str(exc)))
            except IndexError as exc:
                parent_conn.send(("INDEX_ERR", str(exc)))
        elif tag == "QUERY_EXP":
            try:
                ans = bi_oracle.query_expensive(payload)
                parent_conn.send(("OK", ans))
            except BudgetExceededError as exc:
                parent_conn.send(("BUDGET_ERR", str(exc)))
            except IndexError as exc:
                parent_conn.send(("INDEX_ERR", str(exc)))
        elif tag == "RESULT":
            return np.asarray(payload, dtype=int).ravel()
        elif tag == "EXC_BUDGET":
            raise BudgetExceededError(payload)
        elif tag in ("EXC_OTHER", "EXC_INIT"):
            raise RuntimeError(payload)
        else:
            raise RuntimeError(f"Unexpected BiFidelity IPC message: {tag}")


def evaluate_bifidelity_pool_isolated(
    method_spec,
    scores_dict: dict,
    f1: np.ndarray,
    y2: np.ndarray,
    budget: float,
    cost_ratio: float,
    q: float,
    seeds,
    primary_predictor: str,
    lcb_predictor: str | None = None,
    cheap_sigma: float = 0.45,
    timeout: float = 120.0,
) -> list[dict]:
    """Evaluate a two-fidelity method across draw seeds in an isolated subprocess containing zero cheap or expensive labels."""
    seed_list = [int(s) for s in seeds]
    if not seed_list:
        return []
    f1_arr = np.asarray(f1, dtype=float)
    y2_arr = np.asarray(y2, dtype=int)
    commit_hash = compute_label_commitment_sha256(y2_arr)
    ctx = {
        "primary_predictor": primary_predictor,
        "lcb_predictor": lcb_predictor,
        "cheap_sigma": float(cheap_sigma),
        "cost_ratio": float(cost_ratio),
    }

    mp_ctx = mp.get_context("spawn")
    parent_conn, child_conn = mp_ctx.Pipe(duplex=True)
    proc = mp_ctx.Process(
        target=_isolated_bifidelity_pool_worker,
        args=(child_conn, method_spec, scores_dict, len(y2_arr), float(budget), float(cost_ratio), float(q), ctx, commit_hash),
    )
    proc.start()
    child_conn.close()

    rows = []
    try:
        if not parent_conn.poll(timeout):
            proc.terminate()
            raise TimeoutError(f"Isolated bi-fidelity worker startup timed out after {timeout}s.")
        init_tag, init_payload = parent_conn.recv()
        if init_tag != "READY":
            raise RuntimeError(init_payload)

        for sd in seed_list:
            bi_oracle = BiFidelityMeteredOracle(f1_arr, y2_arr, budget=float(budget), cost_ratio=float(cost_ratio))
            parent_conn.send(("RUN_SEED", sd))
            raw_sel = _serve_bifidelity_oracle_ipc(parent_conn, proc, bi_oracle, timeout)
            sel = _validate_shortlist(raw_sel, bi_oracle, len(y2_arr))
            rows.append(_pack_bifidelity_draw_metrics(sd, budget, cost_ratio, q, bi_oracle, sel, y2_arr))

        parent_conn.send(("STOP", None))
    finally:
        parent_conn.close()
        proc.join(timeout=5.0)
        if proc.is_alive():
            proc.kill()
    return rows


def _binary_auroc(s: np.ndarray, y: np.ndarray) -> float:
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    r = rankdata(np.concatenate([pos, neg]), method="average")
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def evaluate_model_predictions(
    pool,
    model_scores: dict | None = None,
    budgets: tuple[int, ...] | None = None,
    q: float = 0.10,
    draws: int = 100,
    reference_method: str = "fixed_top_k_conformal",
    seed0: int = 0,
) -> list[dict]:
    """Generate Model Report Cards under a fixed, method-neutral reference audit procedure.

    Allows ML practitioners to submit raw prediction arrays (`{model_name: score_array}`)
    without writing any audit/selection code, reporting standard ML metrics (MAE & AUROC)
    side-by-side with certified discoveries, audited top-B hits, conditional FDR, empty
    rate, random/domain baselines, and shift-scope provenance.
    """
    ref_fn = BENCHMARK_METHODS[reference_method][1]
    if model_scores is None:
        scores_to_eval = {**pool.scores, **(getattr(pool, "paid_scores", None) or {})}
    else:
        scores_to_eval = model_scores
    if budgets is None:
        b0 = int(getattr(pool, "default_budget", 100))
        budgets = (b0,)

    y = np.asarray(pool.y, dtype=int)
    n_tot = len(y)
    n_pos = int(y.sum())
    ml_map = getattr(pool, "ml_metrics", None) or {}
    ml_name = getattr(pool, "ml_metric_name", "AUROC")
    dom_base = getattr(pool, "domain_baseline", None)

    cards = []
    for b in budgets:
        if int(b) >= n_tot:
            continue
        base_true = None
        if dom_base and dom_base in scores_to_eval:
            b_draws = [
                evaluate_method_draw(
                    ref_fn,
                    {dom_base: np.asarray(scores_to_eval[dom_base], float)},
                    y,
                    int(b),
                    q,
                    sd,
                    dom_base,
                    systems=pool.systems,
                    y_final=pool.y_final,
                    subsystem_closure=pool.subsystem_closure,
                )
                for sd in range(seed0, seed0 + draws)
            ]
            base_true = float(np.mean([r["true_certified"] for r in b_draws]))

        for m_name, s_raw in scores_to_eval.items():
            s_arr = np.asarray(s_raw, dtype=float)
            if len(s_arr) != n_tot:
                raise ValueError(f"Model '{m_name}' score length {len(s_arr)} != pool size {n_tot}.")
            d_rows = [
                evaluate_method_draw(
                    ref_fn,
                    {m_name: s_arr},
                    y,
                    int(b),
                    q,
                    sd,
                    m_name,
                    systems=pool.systems,
                    y_final=pool.y_final,
                    subsystem_closure=pool.subsystem_closure,
                )
                for sd in range(seed0, seed0 + draws)
            ]
            agg = summarise_method_draws(d_rows, pool_size=n_tot, n_positives=n_pos)
            top_b = np.argsort(-s_arr, kind="stable")[: int(b)]
            prec_at_b = float(y[top_b].mean())
            auroc = _binary_auroc(s_arr, y)
            cards.append({
                "pool_id": pool.pool_id,
                "domain": pool.domain,
                "tier": pool.tier,
                "shift_scope": pool.leakage.shift_scope,
                "ood_shift_axis": pool.leakage.ood_shift_axis,
                "model_training_provenance": pool.leakage.model_training_provenance,
                "reference_procedure": reference_method,
                "model": m_name,
                "is_domain_baseline": bool(m_name == dom_base),
                "ml_metric_name": ml_name,
                "ml_metric_value": float(ml_map[m_name]) if m_name in ml_map else np.nan,
                "auroc": auroc,
                "precision_at_b": prec_at_b,
                "domain_baseline_true_certified": base_true if base_true is not None else np.nan,
                "gain_over_domain_baseline": (agg["true_certified"] - base_true) if base_true is not None else np.nan,
                **agg,
            })
    return cards
