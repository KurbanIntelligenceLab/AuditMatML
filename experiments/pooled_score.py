"""A score learned from many labels on other systems or other databases
against the fixed consensus. Our own DFT set is held out:
every chemical system of the historical campaign (data/dft_holdout.csv) is removed
from every training and evaluation row.

within WBM: split the late WBM pool by chemical system into a training half and
an evaluation half (5 splits). Fit a ridge logistic regression of the
own-system label on the potentials' predicted energies above the hull
(clipped to +-0.5 eV/atom) and their spread on the training half; run the
adopted protocol on the evaluation half with that score and with the strong
ensemble.

across databases: fit the same model on the three potentials WBM shares with
the Alexandria and OQMD pools (CHGNet, MACE-MP-0, SevenNet-0) on all of WBM,
and run the protocol on Alexandria and on OQMD against their consensus score.

    python experiments/pooled_score.py
writes results/pooled/pooled_score.csv and pooled_score_draws.csv
"""

import os
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from auditmatml.benchmark import STRONG_MODELS, Protocol, simulate_campaign
from auditmatml.designs import lcb_score, logistic_fit

P = Protocol(levels=(0.1,))
CLIP = 0.5
DRAWS, SPLITS = 200, 5


def sysname(f):
    return "-".join(sorted(set(re.findall(r"[A-Z][a-z]?", f))))


def features(E):
    E = np.clip(E, -CLIP, CLIP)
    return np.column_stack([E, E.std(1)])


def load_pools():
    hold = set(pd.read_csv("data/dft_holdout.csv").system)
    w = pd.read_csv("data/wbm_frame_slim.csv.gz", index_col=0, usecols=["material_id", "formula", "step"])
    h = pd.read_csv("data/wbm_hulls.csv.gz", index_col=0)
    ph = pd.read_csv("data/wbm_predhull_scores.csv.gz", index_col=0)
    late = w[w.step.isin([4, 5])]
    late = late[late.index.isin(ph.index) & h.loc[late.index, "e_hull_own_system"].notna()]
    late = late.assign(system=late.formula.map(sysname))
    late = late[~late.system.isin(hold)]
    POT = [c for c in ph.columns if not c.startswith("e_predhull_ensemble")]
    STRONG_POT = [f"e_predhull_{m}" for m in STRONG_MODELS]
    E_w = ph.loc[late.index, POT].apply(lambda c: c.fillna(c.max())).to_numpy(float)
    E_strong = ph.loc[late.index, STRONG_POT].apply(lambda c: c.fillna(c.max())).to_numpy(float)
    ens_w = -ph.loc[late.index, "e_predhull_ensemble_strong"].to_numpy(float)
    lcb_w = lcb_score(-E_strong)
    y_w = (h.loc[late.index, "e_hull_mp_plus_all"] <= 1e-6).to_numpy(int)
    sys_w = late.system.to_numpy()

    SHARED_W = ["e_predhull_chgnet", "e_predhull_mace_mp_0", "e_predhull_sevennet_0"]
    SHARED_X = ["chgnet", "mace_mp0", "sevennet0"]
    MPTRJ_X = ["mace_mp0", "chgnet", "sevennet0", "orb_mptrj", "mace_mp0b3"]
    E_ws = ph.loc[late.index, SHARED_W].apply(lambda c: c.fillna(c.max())).to_numpy(float)
    fit_x = logistic_fit(features(E_ws), y_w, ridge=1.0)

    POOLS = {}
    rng = np.random.default_rng(2026)
    usys = np.unique(sys_w)
    for k in range(SPLITS):
        train_sys = set(rng.choice(usys, size=len(usys) // 2, replace=False))
        tr = np.array([s in train_sys for s in sys_w])
        fit = logistic_fit(features(E_w[tr]), y_w[tr], ridge=1.0)
        fit_strong = logistic_fit(features(E_strong[tr]), y_w[tr], ridge=1.0)
        ev = ~tr
        p = np.clip(fit(features(E_w[ev])), 1e-12, 1.0 - 1e-12)
        p_s = np.clip(fit_strong(features(E_strong[ev])), 1e-12, 1.0 - 1e-12)
        POOLS[f"wbm_split{k}"] = {"y": y_w[ev], "systems": sys_w[ev],
                                  "scores": {"consensus": ens_w[ev],
                                             "learned_strong": np.log(p_s) - np.log1p(-p_s),
                                             "learned": np.log(p) - np.log1p(-p),
                                             "lcb": lcb_w[ev]}}
    for name in ("alexandria", "oqmd"):
        d = pd.read_csv(f"data/{name}_frame.csv.gz")
        d = d[~d.chemsys.isin(hold)]
        shared_cols = [f"{c}_bridged" if f"{c}_bridged" in d.columns else c for c in SHARED_X]
        mptrj_cols = [f"{c}_bridged" if f"{c}_bridged" in d.columns else c for c in MPTRJ_X]
        cons_col = "consensus_bridged" if "consensus_bridged" in d.columns else "consensus"
        p = np.clip(fit_x(features(d[shared_cols].to_numpy(float))), 1e-12, 1.0 - 1e-12)
        POOLS[name] = {"y": (d.e_hull <= 1e-6).to_numpy(int), "systems": d.chemsys.to_numpy(),
                       "scores": {"consensus": -d[cons_col].to_numpy(float),
                                  "learned": np.log(p) - np.log1p(-p),
                                  "lcb_shared3": lcb_score(-d[shared_cols].to_numpy(float)),
                                  "lcb": lcb_score(-d[mptrj_cols].to_numpy(float))}}
    return POOLS


def init_worker(pools):
    global POOLS
    POOLS = pools


def one(args):
    pool, rule, n, rep = args
    c = POOLS[pool]
    r = simulate_campaign(c["scores"][rule], c["y"], n, rep, c["systems"], protocol=P,
                          subsystem_closure=pool.startswith("wbm_"))
    return None if r is None else {"pool": pool, "rule": rule, **r}


if __name__ == "__main__":
    import argparse
    argparse.ArgumentParser(description="Evaluate pooled scores on WBM, Alexandria and OQMD.").parse_args()
    POOLS = load_pools()
    os.makedirs("results/pooled", exist_ok=True)
    workers = min(16, os.cpu_count() or 4)
    jobs = [(pool, rule, n, rep) for pool, c in POOLS.items() for rule in c["scores"] for n in (50, 100) for rep in range(DRAWS)]
    with ProcessPoolExecutor(workers, initializer=init_worker, initargs=(POOLS,)) as ex:
        b = pd.DataFrame([r for r in ex.map(one, jobs, chunksize=8) if r])
    b["fdp"] = np.where(b.certified > 0, 1 - b.true_certified / b.certified.clip(lower=1), 0.0)
    b.to_csv("results/pooled/pooled_score_draws.csv", index=False)
    b["family"] = b.pool.str.replace(r"_split\d", "", regex=True)
    g = b.groupby(["family", "labels", "rule"])
    out = pd.DataFrame({"draws": g.size(), "certified": g.certified.mean(), "sem": g.certified.std() / np.sqrt(g.size()),
                        "fdr": g.fdp.mean(), "fdr_sem": g.fdp.std() / np.sqrt(g.size()),
                        "empty": g.certified.apply(lambda v: (v == 0).mean())}).reset_index()
    out.round(4).to_csv("results/pooled/pooled_score.csv", index=False)
    print(out.round(3).to_string())
