"""Command line: `auditmatml leaderboard`, `auditmatml simulate`, `auditmatml submit`,
and `auditmatml submit-predictions`.

    auditmatml leaderboard --data-dir data --labels 100 --draws 100 --out results/leaderboard_wbm_100.csv
    auditmatml simulate pool.csv --score score --label stable --labels 100 --draws 100
    auditmatml submit my_method.py:my_fn --tier Val-OOD --domain core --draws 50
    auditmatml submit-predictions preds.csv --pool-id wbm_test_id_open --score-col pred_score --draws 50
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .benchmark import ADOPTED, Protocol, leaderboard, load_wbm_pool


def _one(args):
    name, s, y, n, draws, systems, y_final, protocol, subsystem_closure = args
    return leaderboard({name: s}, y, n, draws, systems, y_final, protocol, subsystem_closure=subsystem_closure)


def run_leaderboard(scores, y, n_labels, draws, systems=None, y_final=None, protocol=ADOPTED, workers=4,
                    subsystem_closure=False):
    import pandas as pd

    jobs = [(k, v, y, n_labels, draws, systems, y_final, protocol, subsystem_closure) for k, v in scores.items()]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        parts = list(ex.map(_one, jobs))
    return pd.concat(parts).sort_values("certified_per_label", ascending=False).reset_index(drop=True)


def _load_submitted_callable(spec: str):
    """Resolve either a built-in method name in `ALL_REGISTERED_METHODS` or `file_or_mod:fn`."""
    from .harness import ALL_REGISTERED_METHODS, _resolve_callable_spec

    fn = _resolve_callable_spec(spec)
    if spec in ALL_REGISTERED_METHODS:
        return spec, fn
    name = spec.rsplit(":", 1)[1] if ":" in str(spec) else getattr(fn, "__name__", str(spec))
    return name, fn


def main(argv=None):
    ap = argparse.ArgumentParser(prog="auditmatml")
    sub = ap.add_subparsers(dest="cmd", required=True)

    lb = sub.add_parser("leaderboard", help="certified discoveries per verification label for every model on WBM")
    lb.add_argument("--data-dir", default="data")

    sim = sub.add_parser("simulate", help="the same metric on a CSV pool of your own")
    sim.add_argument("csv")
    sim.add_argument("--score", required=True)
    sim.add_argument("--label", required=True)
    sim.add_argument("--system", default=None)
    sim.add_argument("--name", default="pool")

    subm = sub.add_parser("submit", help="evaluate an audit/selection method via MeteredOracle on AuditMatML-Bench splits")
    subm.add_argument("entrypoint", help="built-in method name (e.g. auditmatml) or 'path/to/script.py:select_fn'")
    subm.add_argument("--data-dir", default="data")
    subm.add_argument("--tier", default="Val-OOD", choices=["Val-ID", "Val-OOD", "Test-ID", "Test-OOD"])
    subm.add_argument(
        "--domain",
        default="core",
        choices=[
            "core",
            "extensions",
            "all",
            "crystal_stability",
            "adsorption_search",
            "mof_escalation",
            "molecular_screening",
            "mf_pcba",
            "proteingym",
        ],
    )
    subm.add_argument(
        "--isolated",
        action="store_true",
        help="run each draw inside a spawned subprocess with zero ground-truth labels in memory",
    )
    subm.add_argument(
        "--matched-lcb",
        action="store_true",
        help="evaluate on the matched lcb_predictor score and Train LCB source prior across all methods",
    )
    subm.add_argument(
        "--multifidelity",
        action="store_true",
        help="evaluate a two-fidelity method via BiFidelityMeteredOracle on pools with cheap surrogates",
    )
    subm.add_argument(
        "--cost-ratio",
        type=float,
        default=0.0,
        help="override domain default expensive-to-cheap cost ratio c2/c1 when --multifidelity is active",
    )

    subp = sub.add_parser(
        "submit-predictions",
        help="evaluate raw model predictions under a fixed reference audit procedure and emit a Model Report Card",
    )
    subp.add_argument("predictions", nargs="?", default=None, help="CSV or .npy file with model scores (omit when --model is built-in)")
    subp.add_argument("--pool-id", required=True, help="target AuditMatML-Bench pool_id (e.g. wbm_test_id_open, qmof_hse06_lowgap_test_ood)")
    subp.add_argument("--score-col", default="score", help="column name when predictions is a CSV")
    subp.add_argument("--model", default="submitted_model", help="model name for report card or built-in model key")
    subp.add_argument("--reference-method", default="fixed_top_k_conformal", help="fixed reference audit procedure")
    subp.add_argument("--data-dir", default="data")

    for p in (lb, sim, subm, subp):
        p.add_argument("--labels", type=int, default=0 if p is subm else 100)
        p.add_argument("--draws", type=int, default=100)
        p.add_argument("--q", type=float, default=0.1)
        p.add_argument("--workers", type=int, default=4)
        p.add_argument("--out", default=None)

    a = ap.parse_args(argv)

    if a.cmd == "submit-predictions":
        import pandas as pd
        from .harness import evaluate_model_predictions
        from .splits import load_all_benchmark_splits

        pools, _ = load_all_benchmark_splits(data_dir=a.data_dir, include_extensions=True)
        matched = [p for p in pools if p.pool_id == a.pool_id]
        if not matched:
            raise ValueError(f"Unknown pool_id '{a.pool_id}'.")
        pool = matched[0]
        if a.predictions is not None:
            pred_path = Path(a.predictions)
            if pred_path.suffix == ".npy":
                s_vec = np.load(pred_path).astype(float).ravel()
            else:
                df_pred = pd.read_csv(pred_path)
                s_vec = df_pred[a.score_col].to_numpy(float)
            m_scores = dict(pool.scores)
            m_scores[a.model] = s_vec
            target_models = {a.model: s_vec}
            if pool.domain_baseline and pool.domain_baseline in pool.scores:
                target_models[pool.domain_baseline] = pool.scores[pool.domain_baseline]
        else:
            all_pool_scores = {**pool.scores, **(getattr(pool, "paid_scores", None) or {})}
            if a.model == "all":
                target_models = all_pool_scores
            elif a.model in all_pool_scores:
                target_models = {a.model: all_pool_scores[a.model]}
                if pool.domain_baseline and pool.domain_baseline in all_pool_scores:
                    target_models[pool.domain_baseline] = all_pool_scores[pool.domain_baseline]
            else:
                raise ValueError(f"Model '{a.model}' not found in pool '{pool.pool_id}' and no prediction file supplied.")

        b_use = int(a.labels) if int(a.labels) > 0 else int(pool.default_budget)
        cards = evaluate_model_predictions(
            pool,
            model_scores=target_models,
            budgets=(b_use,),
            q=a.q,
            draws=a.draws,
            reference_method=a.reference_method,
        )
        out = pd.DataFrame(cards)
        show_cols = [
            "pool_id", "tier", "shift_scope", "model", "ml_metric_name", "ml_metric_value",
            "auroc", "budget", "audited_hits", "true_certified", "true_q50",
            "fdr", "conditional_fdr_nonempty", "empty", "random_hits_at_b", "gain_over_domain_baseline",
        ]
        print(out[[c for c in show_cols if c in out]].round(4).to_string(index=False))
        if a.out:
            out.round(6).to_csv(a.out, index=False)
        return 0

    if a.cmd == "submit":
        import pandas as pd
        from .harness import (
            ALL_REGISTERED_METHODS,
            evaluate_bifidelity_draw,
            evaluate_bifidelity_pool_isolated,
            evaluate_method_draw,
            evaluate_pool_isolated,
            hierarchical_bootstrap_ci,
            stratified_domain_bootstrap_ci,
            summarise_method_draws,
        )
        from .splits import CORE_DOMAINS, EXTENSION_DOMAINS, load_all_benchmark_splits, prior_for_pool

        mname, fn = _load_submitted_callable(a.entrypoint)
        use_iso = a.isolated or (a.entrypoint not in ALL_REGISTERED_METHODS)
        inc_ext = a.domain in ("extensions", "all", *EXTENSION_DOMAINS)
        pools, priors = load_all_benchmark_splits(data_dir=a.data_dir, include_extensions=inc_ext)

        def _dom_ok(p):
            if a.domain == "core":
                return p.domain in CORE_DOMAINS
            if a.domain == "extensions":
                return p.domain in EXTENSION_DOMAINS
            if a.domain == "all":
                return True
            return p.domain == a.domain

        sel_pools = [
            p for p in pools
            if p.tier == a.tier and _dom_ok(p) and not p.pool_id.endswith("_open")
            and ((not a.multifidelity) or (p.cheap_f1 is not None and p.initial_s0 is not None))
        ]
        default_ratios = {
            "adsorption_search": 25.0,
            "mof_escalation": 30.0,
            "molecular_screening": 50.0,
            "mf_pcba": 20.0,
        }
        dom_rec, dom_fdp, rows = {}, {}, []
        for p in sel_pools:
            b_pool = int(a.labels) if int(a.labels) > 0 else int(p.default_budget)
            if len(p.y) <= b_pool:
                continue
            if a.multifidelity:
                c_ratio = float(a.cost_ratio) if float(a.cost_ratio) > 0 else default_ratios.get(p.domain, 25.0)
                s_dict = {"s0": np.asarray(p.initial_s0, dtype=float), **p.scores}
                sig1 = float(p.cheap_sigma or 0.45)
                if use_iso:
                    d_rows = evaluate_bifidelity_pool_isolated(
                        a.entrypoint, s_dict, p.cheap_f1, p.y, float(b_pool), c_ratio, a.q, range(a.draws),
                        "s0", None, cheap_sigma=sig1,
                    )
                else:
                    d_rows = [
                        evaluate_bifidelity_draw(
                            fn, s_dict, p.cheap_f1, p.y, float(b_pool), c_ratio, a.q, sd,
                            "s0", None, cheap_sigma=sig1,
                        )
                        for sd in range(a.draws)
                    ]
            else:
                src_pr = prior_for_pool(p, priors, matched_lcb=a.matched_lcb)
                if use_iso:
                    d_rows = evaluate_pool_isolated(
                        a.entrypoint, p.scores, p.y, b_pool, a.q, range(a.draws), p.primary_predictor, p.lcb_predictor,
                        systems=p.systems, y_final=p.y_final, subsystem_closure=p.subsystem_closure,
                        source_prior=src_pr, system_complete_cost=p.system_complete_cost,
                        matched_lcb=a.matched_lcb,
                    )
                else:
                    d_rows = [
                        evaluate_method_draw(
                            fn, p.scores, p.y, b_pool, a.q, sd, p.primary_predictor, p.lcb_predictor,
                            systems=p.systems, y_final=p.y_final, subsystem_closure=p.subsystem_closure,
                            source_prior=src_pr, system_complete_cost=p.system_complete_cost,
                            matched_lcb=a.matched_lcb,
                        )
                        for sd in range(a.draws)
                    ]
            agg = summarise_method_draws(d_rows, pool_size=len(p.y), n_positives=int(p.y.sum()))
            r_v = np.array([r["certified_recall"] for r in d_rows], dtype=float)
            f_v = np.array([r["fdp"] for r in d_rows], dtype=float)
            dom_rec.setdefault(p.domain, []).append(r_v)
            dom_fdp.setdefault(p.domain, []).append(f_v)
            rows.append({
                "pool_id": p.pool_id,
                "domain": p.domain,
                "tier": p.tier,
                "shift_scope": p.leakage.shift_scope,
                "exposure": p.leakage.exposure,
                **agg,
            })
        out = pd.DataFrame(rows)
        dom_rec_arr = {d: np.array(v) for d, v in dom_rec.items()}
        dom_fdp_arr = {d: np.array(v) for d, v in dom_fdp.items()}
        print(f"AuditBench [{a.tier}, domain={a.domain}, q={a.q}, isolated={use_iso}] method={mname} ({len(rows)} pools):")
        for d in sorted(dom_rec_arr):
            rp, rl, rh = hierarchical_bootstrap_ci(dom_rec_arr[d], seed=0)
            fp, fl, fh = hierarchical_bootstrap_ci(dom_fdp_arr[d], seed=1)
            print(f"  [{d:20s}] Recall={rp:.4f} [{rl:.4f}, {rh:.4f}] | FDR={fp:.4f} [{fl:.4f}, {fh:.4f}] ({len(dom_rec_arr[d])} pools)")
        if len(dom_rec_arr) > 1:
            mp_r, ml_r, mh_r = stratified_domain_bootstrap_ci(dom_rec_arr, seed=0)
            mp_f, ml_f, mh_f = stratified_domain_bootstrap_ci(dom_fdp_arr, seed=1)
            print(f"  [Equal-Track Macro   ] Recall={mp_r:.4f} [{ml_r:.4f}, {mh_r:.4f}] | FDR={mp_f:.4f} [{ml_f:.4f}, {mh_f:.4f}]")
        if a.out:
            out.round(6).to_csv(a.out, index=False)
        return 0

    protocol = Protocol(levels=(a.q,))
    if a.cmd == "leaderboard":
        scores, y, y_fin, systems, _ = load_wbm_pool(a.data_dir, subsystem_closure=True)
        out = run_leaderboard(scores, y, a.labels, a.draws, systems, y_fin, protocol, a.workers,
                              subsystem_closure=True)
    else:
        import pandas as pd

        df = pd.read_csv(a.csv)
        systems = df[a.system].to_numpy() if a.system else None
        out = leaderboard({a.name: df[a.score].to_numpy(float)}, df[a.label].to_numpy(int), a.labels, a.draws,
                          systems, None, protocol)
    cols = ["model", "labels", "certified_per_label", "certified", "certified_sem", "true_certified",
            "fdr", "fdr_sem", "fdr_final", "fdr_final_sem", "empty", "kept_target", "relaxed",
            "true_per_relaxation", "greedy_per_relaxation"]
    print(out[[c for c in cols if c in out]].round(3).to_string(index=False))
    if a.out:
        out.round(5).to_csv(a.out, index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
