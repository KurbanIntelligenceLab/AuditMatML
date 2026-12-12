"""Evaluate AuditMatML on five expensive functional-DFT Matbench benchmarks across crystal GNNs.

Benchmarks (excluding all chemical systems in data/dft_holdout.csv):
  - matbench_jdft2d     exfoliation energy <= 100 meV/atom (~80 CPU-h/structure vdW DFT)
  - matbench_phonons    highest optical phonon peak >= 700 cm^-1 (~500 CPU-h/structure DFPT)
  - matbench_dielectric refractive index n >= 2.4 (~200 CPU-h/structure DFPT)
  - matbench_log_gvrh   VRH shear modulus G >= 80 GPa (~150 CPU-h/structure 24-strain DFT)
  - matbench_log_kvrh   VRH bulk modulus K >= 180 GPa (~150 CPU-h/structure 24-strain DFT)

    python experiments/applications/matbench_functional.py [draws] [out_dir]
writes results/applications/matbench_functional.csv
"""

from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import os
import argparse

import numpy as np
import pandas as pd

from auditmatml.benchmark import ADOPTED, LEGACY_ADOPTED, Protocol, conformal_bh, simulate_campaign
from auditmatml.designs import lcb_score
from auditmatml.harness import _paired_streams
from auditmatml.theory import certifiable_size

MODELS = {
    "coNGN": "matbench_v0.1_coNGN",
    "coGN": "matbench_v0.1_coGN",
    "ALIGNN": "matbench_v0.1_alignn",
    "MODNet": "matbench_v0.1_modnet_v0.1.12",
    "CGCNN": "matbench_v0.1_cgcnnv2019",
}

TASKS = (
    ("matbench_jdft2d", "2D_Exfoliable_<=100meV", lambda y: y <= 100.0, -1.0, 80.0),
    ("matbench_phonons", "DFPT_Phonon_>=700cm-1", lambda y: y >= 700.0, +1.0, 500.0),
    ("matbench_dielectric", "DFPT_Refractive_n>=2.4", lambda y: y >= 2.4, +1.0, 200.0),
    ("matbench_log_gvrh", "Elastic_Shear_G>=80GPa", lambda y: y >= np.log10(80.0), +1.0, 150.0),
    ("matbench_log_kvrh", "Elastic_Bulk_K>=180GPa", lambda y: y >= np.log10(180.0), +1.0, 150.0),
)

TUNED_LEGACY = Protocol(
    levels=(0.1, 0.2),
    pilot_share=0.15,
    max_pilot=10_000,
    pilot_mode="top_share",
    min_compression=0.0,
    tail_probe=0,
    top_share=0.1,
    margin=1.0,
    confidence=0.6,
    screen="law",
    tie_jitter=0.0,
)


def chemsys_from_struct_dict(sdict):
    els = sorted({site["species"][0]["element"] for site in sdict["sites"]})
    return "-".join(els)


def load_matbench_pools(data_dir="data"):
    hold = set(pd.read_csv(os.path.join(data_dir, "dft_holdout.csv")).system)
    model_jsons = {}
    for m, fn in MODELS.items():
        path = os.path.join(data_dir, "matbench", "preds", f"{fn}.json.gz")
        if os.path.exists(path):
            model_jsons[m] = json.load(gzip.open(path, "rt"))
    suites = {}
    for ds, label_name, y_fn, sign, cpu_h in TASKS:
        d = json.load(gzip.open(os.path.join(data_dir, "matbench", f"{ds}.json.gz"), "rt"))
        n_raw = len(d["data"])
        y_raw = np.array([row[1] for row in d["data"]], float)
        sys_raw = np.array([chemsys_from_struct_dict(row[0]) for row in d["data"]])
        keep = ~pd.Series(sys_raw).isin(hold).to_numpy()
        y_bin = y_fn(y_raw[keep]).astype(int)

        preds_dict = {}
        for m, mj in model_jsons.items():
            if ds not in mj.get("tasks", {}):
                continue
            p_map = {}
            for fold in mj["tasks"][ds]["results"].values():
                p_map.update(fold["data"])
            arr = np.full(n_raw, np.nan)
            for k, val in p_map.items():
                idx0 = int(k.rsplit("-", 1)[1]) - 1
                if 0 <= idx0 < n_raw:
                    arr[idx0] = val
            if np.isnan(arr).all():
                continue
            if np.isnan(arr).any():
                arr = np.where(np.isnan(arr), np.nanmedian(arr), arr)
            preds_dict[m] = sign * arr[keep]

        top3 = [preds_dict[m] for m in ("coNGN", "coGN", "ALIGNN") if m in preds_dict]
        if top3:
            z3 = [(v - np.median(v)) / (np.percentile(v, 75) - np.percentile(v, 25) + 1e-9) for v in top3]
            preds_dict["Consensus_GNN"] = np.mean(z3, axis=0)
            preds_dict["Consensus_GNN_LCB"] = lcb_score(np.column_stack(z3))
        suites[label_name] = {"y": y_bin, "scores": preds_dict, "cpu_h": cpu_h, "N": int(keep.sum())}
    return suites


def simulate_unscreened(s, y, n, seed, q=0.1, tie_jitter=ADOPTED.tie_jitter):
    y = np.asarray(y, int)
    n_pool = len(s)
    if n_pool <= n:
        return None
    s_j, _, _, u, u_rand = _paired_streams(s, n, seed, tie_jitter=tie_jitter)
    d = np.zeros(n_pool, bool)
    d[np.argsort(u)[:n]] = True
    idx, _ = conformal_bh(s_j[d], y[d], s_j[~d], q, u_rand[~d])
    sel = np.nonzero(~d)[0][idx]
    return {"q": q, "certified": len(sel), "true_certified": int(y[sel].sum())}


def eval_job(args):
    task_name, model_name, s, y, cpu_h, n, seed0, draws = args
    n_pool = len(s)
    pr_oracle = Protocol(**{**ADOPTED.__dict__, "levels": (0.1,)})
    rows = []
    for seed in range(seed0, seed0 + draws):
        r_un = simulate_unscreened(s, y, n, seed, q=0.1)
        r_lg = simulate_campaign(s, y, n, seed, protocol=LEGACY_ADOPTED, one_class="flat")
        r_tu = simulate_campaign(s, y, n, seed, protocol=TUNED_LEGACY, one_class="flat")
        r_ad = simulate_campaign(s, y, n, seed, protocol=ADOPTED, one_class="flat")
        r_or = simulate_campaign(s, y, n, seed, design_model=y.astype(float), protocol=pr_oracle, one_class="flat")
        for mname, r in (
            ("unscreened", r_un),
            ("legacy_adopted", r_lg),
            ("tuned", r_tu),
            ("adopted", r_ad),
            ("oracle_100", r_or),
        ):
            if r is None:
                kept, cert, tr = True, 0, 0
            else:
                kept = bool(np.isclose(r["q"], 0.1))
                cert = r["certified"] if kept else 0
                tr = r["true_certified"] if kept else 0
            fdp = (1.0 - tr / cert) if cert > 0 else 0.0
            rows.append({
                "task": task_name,
                "predictor": model_name,
                "N": n_pool,
                "cpu_h_per_dft": cpu_h,
                "labels": n,
                "method": mname,
                "cert10": cert,
                "true10": tr,
                "share10": cert / n_pool,
                "fdp10": fdp,
                "kept_10": kept,
                "cpu_h_saved": (tr - n) * cpu_h,
                "net_shortlist_cpu_h": (cert - n) * cpu_h,
                "gross_cpu_h": cert * cpu_h,
            })
    return rows


def eval_job_q05(args):
    task_name, model_name, s, y, cpu_h, n, seed0, draws = args
    n_pool = len(s)
    pr_ad05 = Protocol(**{**ADOPTED.__dict__, "levels": (0.05,)})
    rows = []
    for seed in range(seed0, seed0 + draws):
        r = simulate_campaign(s, y, n, seed, protocol=pr_ad05, one_class="flat")
        cert = 0 if r is None else r["certified"]
        tr = 0 if r is None else r["true_certified"]
        fdp = (1.0 - tr / cert) if cert > 0 else 0.0
        rows.append({
            "task": task_name,
            "predictor": model_name,
            "N": n_pool,
            "cpu_h_per_dft": cpu_h,
            "labels": n,
            "cert05": cert,
            "true05": tr,
            "share05": cert / n_pool,
            "fdp05": fdp,
            "cpu_h_saved": (tr - n) * cpu_h,
            "net_shortlist_cpu_h": (cert - n) * cpu_h,
            "gross_cpu_h": cert * cpu_h,
        })
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate five functional Matbench tasks.")
    parser.add_argument("draws", nargs="?", type=int, default=500)
    parser.add_argument("out_dir", nargs="?", default="results/applications")
    args = parser.parse_args()
    draws, out_dir = args.draws, args.out_dir
    suites = load_matbench_pools()
    n_pools = sum(len(v["scores"]) for v in suites.values())
    print(f"Matbench functional DFT suite: {len(suites)} tasks, {n_pools} holdout-cleaned pools, {draws} draws")
    for tname, info in suites.items():
        y = info["y"]
        s_c = info["scores"]["Consensus_GNN"]
        s_l = info["scores"]["Consensus_GNN_LCB"]
        k10 = certifiable_size(y[np.argsort(-s_c)], 0.10)
        k05_c = certifiable_size(y[np.argsort(-s_c)], 0.05)
        k05_l = certifiable_size(y[np.argsort(-s_l)], 0.05)
        print(
            f"  {tname:26s}: N={info['N']:5d}, pos={y.sum():4d} ({y.mean():.1%}), "
            f"k*(10%)={k10:4d}, k*(5%): Cons={k05_c:4d} -> LCB={k05_l:4d}"
        )

    jobs = [
        (tname, mname, sc, info["y"], info["cpu_h"], n, 30_000, draws)
        for tname, info in suites.items()
        for mname, sc in info["scores"].items()
        for n in (50, 100)
    ]
    jobs_q05 = [
        (tname, mname, info["scores"][mname], info["y"], info["cpu_h"], n, 30_000, draws)
        for tname, info in suites.items()
        for mname in ("Consensus_GNN", "Consensus_GNN_LCB")
        if mname in info["scores"]
        for n in (50, 100)
    ]
    workers = min(16, os.cpu_count() or 4)
    with ProcessPoolExecutor(workers) as ex:
        df = pd.DataFrame([r for sub in ex.map(eval_job, jobs) for r in sub])
        df05 = pd.DataFrame([r for sub in ex.map(eval_job_q05, jobs_q05) for r in sub])

    os.makedirs(out_dir, exist_ok=True)
    g = df.groupby(["task", "predictor", "labels", "method"], sort=False)
    summary = g.agg(
        N=("N", "first"),
        cpu_h_per_dft=("cpu_h_per_dft", "first"),
        cert10=("cert10", "mean"),
        cert10_se=("cert10", "sem"),
        true10=("true10", "mean"),
        share10=("share10", "mean"),
        fdr10=("fdp10", "mean"),
        fdr10_se=("fdp10", "sem"),
        kept_10=("kept_10", "mean"),
        cpu_h_saved=("cpu_h_saved", "mean"),
        net_shortlist_cpu_h=("net_shortlist_cpu_h", "mean"),
        gross_cpu_h=("gross_cpu_h", "mean"),
        draws=("kept_10", "size"),
    ).reset_index()
    out_path = os.path.join(out_dir, "matbench_functional.csv")
    summary.round(5).to_csv(out_path, index=False)

    g05 = df05.groupby(["task", "predictor", "labels"], sort=False)
    sum05 = g05.agg(
        N=("N", "first"),
        cpu_h_per_dft=("cpu_h_per_dft", "first"),
        cert05=("cert05", "mean"),
        cert05_se=("cert05", "sem"),
        true05=("true05", "mean"),
        share05=("share05", "mean"),
        fdr05=("fdp05", "mean"),
        fdr05_se=("fdp05", "sem"),
        cpu_h_saved=("cpu_h_saved", "mean"),
        net_shortlist_cpu_h=("net_shortlist_cpu_h", "mean"),
        gross_cpu_h=("gross_cpu_h", "mean"),
        draws=("cert05", "size"),
    ).reset_index()
    sum05.round(5).to_csv(os.path.join(out_dir, "matbench_functional_q05.csv"), index=False)

    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 20)
    by_task = summary.groupby(["task", "labels", "method"], sort=False).agg(
        share10=("share10", "mean"),
        cert10=("cert10", "mean"),
        fdr10=("fdr10", "mean"),
        cpu_h_saved=("cpu_h_saved", "mean"),
    ).unstack("method")
    cols = ["unscreened", "legacy_adopted", "tuned", "adopted", "oracle_100"]
    print("\nMean share10 across all predictors:")
    print(by_task["share10"][cols].round(4).to_string())
    print("\nEmpirical FDR at q=0.10 across all predictors:")
    print(by_task["fdr10"][cols].round(4).to_string())
    print(f"\nSaved summary to {out_path}")
