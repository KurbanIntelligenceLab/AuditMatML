"""Prepare leakage-free, whole-cluster benchmark archives for AuditBench v3.

Builds deterministic processed caches under `data/` (gitignored) and the public
`Blind-QE` commitment manifest under `results/auditbench/blind_qe_commitment.json`:
  1. `WBM` extra 13 models (`data/wbm_extra_predhull_scores.csv.gz`): exact
     pool-aware convex-hull distances (`ReferenceHull` + `phase_separation_energy`)
     expanding Crystal Stability to 26 models including `voronoi_rf`.
  2. `OC20-Dense` (`data/oc20_dense/oc20_dense_auditbench_v3.npz`): 953
     adsorbate-surface systems as the statistical unit, with exact OC20 training
     provenance (`ID`, `OOD-Ads`, `OOD-Cat`, `OOD-Both`), disjoint `mpid` and OOD
     `adsorbate` clusters across tiers, and measured VASP SCF steps.
  3. `QMOF` (`data/qmof/qmof_auditbench_v3.npz`): 10,810 `HSE06`-labelled MOFs
     partitioned whole-reticular-topology (`TOPO:<top>`), scored by self-supervised
     multimodal `PMTransformer` and `MOFTransformer` `[CLS]` embeddings + `Train`-only
     regression heads, structural/stoichiometric baselines, and `PBE -> HSE06`
     multi-fidelity DFT.
  4. `QMugs` (`data/qmugs/qmugs_auditbench_v3.npz`): 665,911 unique drug-like
     ChEMBL molecules encoded with a versioned RDKit pipeline (canonical achiral
     molecule IDs, canonical Murcko scaffolds, Morgan radius-3 fingerprints, and
     physicochemical descriptors), split whole-scaffold with molecular-size OOD
     shift (`<=35` vs `36-41` vs `>=42` heavy atoms), `Train`-only 2D property and
     `xTB -> DFT` delta-learning models, and paired `GFN2-xTB` / `DFT` labels.
  5. `MF-PCBA` (`data/mf_pcba/mf_pcba_auditbench_v3.npz`): 14 doubly-measured
     `(SD, DR)` HTS bioassays with versioned RDKit global molecule and Murcko
     scaffold IDs and unconditional cross-tier / `Train`-scaffold removal.
  6. `Blind-QE` (`results/auditbench/blind_qe_commitment.json`): deterministic
     whole-system split of `dft/pool4.json` into `Blind-QE-Dev` and
     `Blind-QE-Challenge` with SHA-256 commitments.
"""

from concurrent.futures import ProcessPoolExecutor
import glob
import hashlib
import json
import os
import pickle
import re
import time
import warnings

import numpy as np
import pandas as pd
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.neural_network import MLPRegressor

from auditmatml.hull import ReferenceHull, pool_aware_score

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

HARTREE_TO_EV = 27.211386245988
RDKIT_VERSION = rdkit.__version__


def _bucket(key: str, mod: int = 1000) -> int:
    return int(hashlib.sha256(str(key).encode("utf-8")).hexdigest()[:12], 16) % mod


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _qe_holdout_systems(data_dir: str = "data", dft_dir: str = "dft") -> set[str]:
    systems = set()
    csv_path = os.path.join(data_dir, "dft_holdout.csv")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        if "system" in df.columns:
            systems.update(df["system"].dropna().astype(str))
    for p4_path in sorted(glob.glob(os.path.join(dft_dir, "pool4*.json"))):
        recs = json.load(open(p4_path))
        if isinstance(recs, list):
            for r in recs:
                if isinstance(r, dict):
                    if "system" in r:
                        systems.add(str(r["system"]))
                    elif "formula" in r:
                        els = sorted(set(re.findall(r"[A-Z][a-z]?", str(r["formula"]))))
                        if els:
                            systems.add("-".join(els))
    return systems


# ---------------------------------------------------------------------------
# Versioned RDKit Molecular Standardization, Global ID, Murcko Scaffold & FP
# ---------------------------------------------------------------------------

def _rdkit_worker(smi_chunk: list[str]):
    RDLogger.DisableLog("rdApp.*")
    fpg = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=1024)
    n = len(smi_chunk)
    mol_ids = []
    scaf_ids = []
    packed_fps = np.zeros((n, 128), dtype=np.uint8)
    physchem = np.zeros((n, 8), dtype=np.float32)

    for idx, smi in enumerate(smi_chunk):
        mol = Chem.MolFromSmiles(str(smi)) if smi else None
        if mol is None:
            h = hashlib.sha1(str(smi).encode("utf-8")).hexdigest()[:16]
            mol_ids.append(f"MOL:INVALID_{h}")
            scaf_ids.append(f"SCAF:INVALID_{h}")
            continue
        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
        if len(frags) > 1:
            mol = max(frags, key=lambda m: (m.GetNumHeavyAtoms(), m.GetNumAtoms()))
        can_achiral = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
        mol_hash = hashlib.sha1(can_achiral.encode("utf-8")).hexdigest()[:16]
        mol_ids.append(f"MOL:{mol_hash}")

        scaf_mol = MurckoScaffold.GetScaffoldForMol(mol)
        scaf_smi = Chem.MolToSmiles(scaf_mol, isomericSmiles=False, canonical=True) if scaf_mol is not None else ""
        if scaf_smi:
            scaf_ids.append(f"SCAF:{scaf_smi}")
        else:
            scaf_ids.append(f"ACYC:{can_achiral}")

        bits = fpg.GetFingerprintAsNumPy(mol)
        packed_fps[idx] = np.packbits(bits)
        physchem[idx] = (
            Descriptors.MolWt(mol) / 500.0,
            Descriptors.MolLogP(mol) / 5.0,
            Descriptors.TPSA(mol) / 150.0,
            Descriptors.NumHDonors(mol) / 5.0,
            Descriptors.NumHAcceptors(mol) / 10.0,
            Descriptors.NumRotatableBonds(mol) / 10.0,
            Descriptors.RingCount(mol) / 5.0,
            Descriptors.FractionCSP3(mol),
        )
    return mol_ids, scaf_ids, packed_fps, physchem


def encode_smiles_rdkit(smiles_list: list[str], workers: int = 18, chunk_size: int = 10000):
    if not smiles_list:
        return [], [], np.zeros((0, 128), dtype=np.uint8), np.zeros((0, 8), dtype=np.float32)
    chunks = [smiles_list[i : i + chunk_size] for i in range(0, len(smiles_list), chunk_size)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        parts = list(ex.map(_rdkit_worker, chunks))
    mol_ids = [m for p in parts for m in p[0]]
    scaf_ids = [s for p in parts for s in p[1]]
    packed_fps = np.vstack([p[2] for p in parts])
    physchem = np.vstack([p[3] for p in parts])
    return mol_ids, scaf_ids, packed_fps, physchem


_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)


def _packed_tanimoto(fps_a: np.ndarray, fps_b: np.ndarray) -> np.ndarray:
    pop_a = _POPCOUNT_LUT[fps_a].sum(axis=1).astype(np.float32)
    pop_b = _POPCOUNT_LUT[fps_b].sum(axis=1).astype(np.float32)
    out = np.zeros((len(fps_a), len(fps_b)), dtype=np.float32)
    for j in range(len(fps_b)):
        inter = _POPCOUNT_LUT[np.bitwise_and(fps_a, fps_b[j])].sum(axis=1).astype(np.float32)
        denom = pop_a + pop_b[j] - inter
        out[:, j] = np.where(denom > 0, inter / denom, 0.0)
    return out


# ---------------------------------------------------------------------------
# 1. Extra 13 WBM Models Convex-Hull Scores (`wbm_extra_predhull_scores.csv.gz`)
# ---------------------------------------------------------------------------

EXTRA_WBM_MODELS = (
    "voronoi_rf",
    "cgcnn",
    "wrenformer",
    "grace_2l_mptrj",
    "orb_v2_mptrj",
    "sevennet_l3i5",
    "nequix_mp_1",
    "allegro_mp_l",
    "mace_mpa_0",
    "sevennet_mf_ompa",
    "allegro_oam_l",
    "pet_oam_xl",
    "tace_oam_l",
)


def _wbm_hull_worker(args):
    model, csv_path, base_ref, late_ids, late_formulas = args
    df_m = pd.read_csv(csv_path, index_col=0)
    pred = df_m.reindex(late_ids)["e_form_per_atom"]
    ok = pred.notna().to_numpy()
    ok_ids = np.asarray(late_ids)[ok]
    ok_formulas = [late_formulas[i] for i in np.nonzero(ok)[0]]
    ok_e = pred.to_numpy(float)[ok]
    e = pool_aware_score(base_ref, ok_formulas, ok_e)
    return model, ok_ids, e


def prepare_extra_wbm_models(data_dir: str = "data", workers: int = 13):
    out_path = os.path.join(data_dir, "wbm_extra_predhull_scores.csv.gz")
    if os.path.exists(out_path):
        ex = pd.read_csv(out_path, index_col=0, nrows=5)
        if all(f"e_predhull_{m}" in ex.columns for m in EXTRA_WBM_MODELS):
            print("Extra WBM predhull scores already complete:", out_path)
            return out_path

    t0 = time.time()
    w_slim = pd.read_csv(
        os.path.join(data_dir, "wbm_frame_slim.csv.gz"),
        index_col=0,
        usecols=["material_id", "formula", "step"],
    )
    w_sum = pd.read_csv(
        os.path.join(data_dir, "wbm", "wbm-summary.csv.gz"),
        index_col=0,
        usecols=["material_id", "e_form_per_atom_mp2020_corrected"],
    )
    ph_orig = pd.read_csv(os.path.join(data_dir, "wbm_predhull_scores.csv.gz"), index_col=0, usecols=["material_id"])
    mp = pd.read_csv(os.path.join(data_dir, "mp", "mp-energies.csv.gz"), keep_default_na=False)
    mp = mp[mp["energy_type"].isin(["GGA", "GGA+U"])]

    src_idx = w_slim[w_slim["step"].isin([1, 2, 3])].index
    src_e = w_sum.loc[src_idx, "e_form_per_atom_mp2020_corrected"]
    src_ok = src_e.notna()
    src_idx = src_idx[src_ok]

    base_formulas = list(mp["formula"].astype(str)) + list(w_slim.loc[src_idx, "formula"].astype(str))
    base_energies = list(mp["formation_energy_per_atom"].astype(float)) + list(src_e.loc[src_idx].astype(float))
    print(f"Building shared ReferenceHull on {len(base_formulas)} MP + WBM source entries...", flush=True)
    base_ref = ReferenceHull(base_formulas, base_energies)

    late_ids = list(ph_orig.index)
    late_formulas = list(w_slim.loc[late_ids, "formula"].astype(str))

    tasks = [
        (
            m,
            os.path.join(data_dir, "wbm_extra_models", f"{m}.csv.gz"),
            base_ref,
            late_ids,
            late_formulas,
        )
        for m in EXTRA_WBM_MODELS
    ]
    print(f"Computing pool-aware ReferenceHull scores for {len(tasks)} extra WBM models...", flush=True)
    out = pd.DataFrame(index=pd.Index(late_ids, name="material_id"))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for model, ok_ids, e_vals in ex.map(_wbm_hull_worker, tasks):
            out.loc[ok_ids, f"e_predhull_{model}"] = e_vals
            print(f"  [{model:18s}] predicted-stable={(e_vals <= 1e-6).sum():5d}", flush=True)

    out.to_csv(out_path, compression="gzip")
    print(f"Saved {out_path} in {time.time() - t0:.1f}s")
    return out_path


# ---------------------------------------------------------------------------
# 2. OC20-Dense System-Unit Archive (`oc20_dense_auditbench_v3.npz`)
# ---------------------------------------------------------------------------

def prepare_oc20_dense_v3(data_dir: str = "data"):
    oc_dir = os.path.join(data_dir, "oc20_dense")
    targets = pickle.load(open(os.path.join(oc_dir, "oc20dense_targets.pkl"), "rb"))
    compute = pickle.load(open(os.path.join(oc_dir, "oc20dense_compute.pkl"), "rb"))
    ml_rel = pickle.load(open(os.path.join(oc_dir, "ml_relaxed_dft_targets.pkl"), "rb"))
    mapping = pickle.load(open(os.path.join(oc_dir, "oc20dense_mapping.pkl"), "rb"))
    sp_res = pickle.load(open(os.path.join(oc_dir, "gemnet_oc_ml+sp_sample_results.pkl"), "rb"))
    oc_map = pickle.load(open(os.path.join(oc_dir, "oc20_data_mapping.pkl"), "rb"))

    tr_ads, tr_mpid = set(), set()
    mpid_symbols = {}
    for v in oc_map.values():
        mpid_symbols.setdefault(v["bulk_mpid"], str(v.get("bulk_symbols", "")))
        if v.get("split") == "train":
            tr_ads.add(str(v["ads_symbols"]))
            tr_mpid.add(str(v["bulk_mpid"]))

    sys_meta = {}
    for v in mapping.values():
        sys_meta.setdefault(str(v["system_id"]), (str(v["adsorbate"]), str(v["mpid"])))

    models_oc = ("gemnet-oc-2M", "escn-2M", "scn-2M")
    rows = []
    for sid in sorted(targets.keys()):
        confs = targets[sid]
        if not confs or sid not in sys_meta:
            continue
        ads, mpid = sys_meta[sid]
        dft_min = float(min(e for _, e in confs))
        dense_scf = int(sum(int(c.get("scf", 0) or 0) for c in compute.get(sid, {}).values()))
        dense_ionic = int(sum(int(c.get("ionic", 0) or 0) for c in compute.get(sid, {}).values()))

        m_vals = {}
        valid = True
        for m in models_oc:
            vals = [float(e) for e in ml_rel[m].get(sid, {}).values() if e is not None and float(e) < 1e9]
            if not vals:
                valid = False
                break
            m_vals[m] = min(vals)
        if not valid:
            continue

        sp_recs = [
            d for d in sp_res.get(sid, {}).values()
            if d.get("ml_energy") is not None and d.get("ml+dft_energy") is not None
        ]
        if not sp_recs:
            continue
        sp_sorted = sorted(sp_recs, key=lambda d: float(d["ml_energy"]))
        ml_only_min = float(sp_sorted[0]["ml_energy"])
        sp_top1_dft = float(sp_sorted[0]["ml+dft_energy"])
        sp_top1_scf = int(sp_sorted[0].get("scf_steps", 0) or 0)
        sp_top5_dft = float(min(float(d["ml+dft_energy"]) for d in sp_sorted[:5]))
        sp_top5_scf = int(sum(int(d.get("scf_steps", 0) or 0) for d in sp_sorted[:5]))

        in_ads = ads in tr_ads
        in_cat = mpid in tr_mpid
        if in_ads and in_cat:
            oc_cat = "ID"
        elif (not in_ads) and in_cat:
            oc_cat = "OOD-Ads"
        elif in_ads and (not in_cat):
            oc_cat = "OOD-Cat"
        else:
            oc_cat = "OOD-Both"

        rows.append({
            "system_id": sid,
            "adsorbate": ads,
            "mpid": mpid,
            "bulk_symbols": mpid_symbols.get(mpid, ""),
            "oc_category": oc_cat,
            "n_configs": len(confs),
            "dft_min": dft_min,
            "dense_scf": dense_scf,
            "dense_ionic": dense_ionic,
            "gemnet_ml_only": ml_only_min,
            "sp_top1_dft": sp_top1_dft,
            "sp_top1_scf": sp_top1_scf,
            "sp_top5_dft": sp_top5_dft,
            "sp_top5_scf": sp_top5_scf,
            **m_vals,
        })

    df = pd.DataFrame(rows).reset_index(drop=True)

    # Disjoint whole-cluster assignment on BOTH `BULK:<mpid>` AND OOD `ADS:<adsorbate>`:
    # Hold out 3 OOD adsorbates strictly for Val-OOD and 4 OOD adsorbates strictly for Test-OOD.
    val_ood_ads = {"*NH2", "*CHO", "*ONOH"}
    test_ood_ads = {"*CH", "*COH", "*COCH2OH", "*NH2N(CH3)2"}

    # Assign every `mpid` to a single tier so zero `BULK:<mpid>` crosses tiers!
    mpid_to_tier = {}
    for mpid, sub in df.groupby("mpid"):
        ads_set = set(sub["adsorbate"])
        cats = set(sub["oc_category"])
        if ads_set & test_ood_ads:
            mpid_to_tier[mpid] = "Test-OOD"
        elif ads_set & val_ood_ads:
            mpid_to_tier[mpid] = "Val-OOD"
        elif cats != {"ID"}:
            # OOD-Cat bulk (unseen in OC20 Train): split whole-mpid 40% Val-OOD / 60% Test-OOD
            mpid_to_tier[mpid] = "Val-OOD" if _bucket(f"OC_OOD_CAT:{mpid}") < 400 else "Test-OOD"
        else:
            b = _bucket(f"OC_ID_CAT:{mpid}")
            if b < 115:
                mpid_to_tier[mpid] = "Train"
            elif b < 560:
                mpid_to_tier[mpid] = "Val-ID"
            else:
                mpid_to_tier[mpid] = "Test-ID"

    df["tier"] = df["mpid"].map(mpid_to_tier)
    # Drop any rare conflict where a Val-OOD adsorbate sat on a Test-OOD mpid so BOTH mpid AND OOD-adsorbate are 100% disjoint!
    conflict = (df["tier"] == "Test-OOD") & df["adsorbate"].isin(val_ood_ads)
    if conflict.any():
        df = df[~conflict].reset_index(drop=True)

    # Fit a simple zero-DFT stoichiometric/slab Ridge domain baseline strictly on `Train`!
    def _ads_slab_feat(r):
        ads_s = r["adsorbate"]
        bs = r["bulk_symbols"]
        c_cnt = len(re.findall(r"C(?![a-z])", ads_s))
        o_cnt = len(re.findall(r"O(?![a-z])", ads_s))
        n_cnt = len(re.findall(r"N(?![a-z])", ads_s))
        h_cnt = sum(int(d or 1) for d in re.findall(r"H(\d*)", ads_s))
        star_cnt = ads_s.count("*")
        b_els = set(re.findall(r"[A-Z][a-z]?", bs))
        has_d = float(bool(b_els & {"Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Zr", "Nb", "Mo", "Ru", "Rh", "Pd", "Ag", "Pt", "Au"}))
        return [c_cnt, o_cnt, n_cnt, h_cnt, star_cnt, len(b_els), has_d, np.log1p(r["n_configs"])]

    X_heur = np.array([_ads_slab_feat(r) for _, r in df.iterrows()], dtype=float)
    tr_m = (df["tier"] == "Train").to_numpy()
    ridge_heur = Ridge(alpha=5.0).fit(X_heur[tr_m], df.loc[tr_m, "dft_min"].to_numpy(float))
    df["slab_stoich_ridge"] = ridge_heur.predict(X_heur)

    # Verify zero mpid overlap and zero OOD adsorbate overlap across tiers:
    for col_check, only_ood in (("mpid", False), ("adsorbate", True)):
        tier_sets = {}
        for t, sub in df.groupby("tier"):
            vals = set(sub[col_check]) if not only_ood else (set(sub[col_check]) - tr_ads)
            tier_sets[t] = vals
        t_list = sorted(tier_sets)
        for i in range(len(t_list)):
            for j in range(i + 1, len(t_list)):
                ov = tier_sets[t_list[i]] & tier_sets[t_list[j]]
                if ov:
                    raise RuntimeError(f"OC20-Dense {col_check} overlap {t_list[i]}&{t_list[j]}: {ov}")

    out_path = os.path.join(oc_dir, "oc20_dense_auditbench_v3.npz")
    np.savez_compressed(
        out_path,
        system_id=df["system_id"].to_numpy(str),
        adsorbate=df["adsorbate"].to_numpy(str),
        mpid=df["mpid"].to_numpy(str),
        cluster_id=np.array([f"BULK:{m}" for m in df["mpid"]], dtype=str),
        oc_category=df["oc_category"].to_numpy(str),
        tier=df["tier"].to_numpy(str),
        n_configs=df["n_configs"].to_numpy(np.int32),
        dft_min=df["dft_min"].to_numpy(np.float64),
        dense_scf=df["dense_scf"].to_numpy(np.int64),
        dense_ionic=df["dense_ionic"].to_numpy(np.int64),
        gemnet_ml_only=df["gemnet_ml_only"].to_numpy(np.float64),
        sp_top1_dft=df["sp_top1_dft"].to_numpy(np.float64),
        sp_top1_scf=df["sp_top1_scf"].to_numpy(np.int64),
        sp_top5_dft=df["sp_top5_dft"].to_numpy(np.float64),
        sp_top5_scf=df["sp_top5_scf"].to_numpy(np.int64),
        gemnet_oc_2m=df["gemnet-oc-2M"].to_numpy(np.float64),
        escn_2m=df["escn-2M"].to_numpy(np.float64),
        scn_2m=df["scn-2M"].to_numpy(np.float64),
        slab_stoich_ridge=df["slab_stoich_ridge"].to_numpy(np.float64),
    )
    print("Saved OC20-Dense archive:", out_path)
    for t in ("Train", "Val-ID", "Val-OOD", "Test-ID", "Test-OOD"):
        sub = df[df["tier"] == t]
        print(
            f"  OC20-Dense {t:10s}: N={len(sub):3d}, strong_bind(<=-1.0eV)={(sub['dft_min']<=-1.0).sum():3d}, "
            f"adsorbml_ens(<=0.10eV)={(sub[['gemnet-oc-2M','escn-2M','scn-2M']].min(axis=1) <= sub['dft_min']+0.10).sum():3d}"
        )
    return out_path


# ---------------------------------------------------------------------------
# 3. QMOF Multimodal Transformer + `Train`-Only ML + `PBE -> HSE06` Archive
# ---------------------------------------------------------------------------

_EL_PROP = {
    "H": (2.20, 1, 1), "Li": (0.98, 3, 1), "Be": (1.57, 4, 2), "B": (2.04, 5, 3), "C": (2.55, 6, 4),
    "N": (3.04, 7, 5), "O": (3.44, 8, 6), "F": (3.98, 9, 7), "Na": (0.93, 11, 1), "Mg": (1.31, 12, 2),
    "Al": (1.61, 13, 3), "Si": (1.90, 14, 4), "P": (2.19, 15, 5), "S": (2.58, 16, 6), "Cl": (3.16, 17, 7),
    "K": (0.82, 19, 1), "Ca": (1.00, 20, 2), "Sc": (1.36, 21, 3), "Ti": (1.54, 22, 4), "V": (1.63, 23, 5),
    "Cr": (1.66, 24, 6), "Mn": (1.55, 25, 7), "Fe": (1.83, 26, 8), "Co": (1.88, 27, 9), "Ni": (1.91, 28, 10),
    "Cu": (1.90, 29, 11), "Zn": (1.65, 30, 12), "Ga": (1.81, 31, 3), "Ge": (2.01, 32, 4), "As": (2.18, 33, 5),
    "Se": (2.55, 34, 6), "Br": (2.96, 35, 7), "Rb": (0.82, 37, 1), "Sr": (0.95, 38, 2), "Y": (1.22, 39, 3),
    "Zr": (1.33, 40, 4), "Nb": (1.60, 41, 5), "Mo": (2.16, 42, 6), "Ru": (2.20, 44, 8), "Rh": (2.28, 45, 9),
    "Pd": (2.20, 46, 10), "Ag": (1.93, 47, 11), "Cd": (1.69, 48, 12), "In": (1.78, 49, 3), "Sn": (1.96, 50, 4),
    "Sb": (2.05, 51, 5), "Te": (2.10, 52, 6), "I": (2.66, 53, 7), "Cs": (0.79, 55, 1), "Ba": (0.89, 56, 2),
    "La": (1.10, 57, 3), "Ce": (1.12, 58, 4), "Pr": (1.13, 59, 5), "Nd": (1.14, 60, 6), "Sm": (1.17, 62, 8),
    "Eu": (1.20, 63, 9), "Gd": (1.20, 64, 10), "Tb": (1.20, 65, 11), "Dy": (1.22, 66, 12), "Ho": (1.23, 67, 13),
    "Er": (1.24, 68, 14), "Tm": (1.25, 69, 15), "Yb": (1.10, 70, 16), "Lu": (1.27, 71, 3), "Hf": (1.30, 72, 4),
    "Ta": (1.50, 73, 5), "W": (2.36, 74, 6), "Re": (1.90, 75, 7), "Ir": (2.20, 77, 9), "Pt": (2.28, 78, 10),
    "Au": (2.54, 79, 11), "Hg": (2.00, 80, 12), "Tl": (1.62, 81, 3), "Pb": (2.33, 82, 4), "Bi": (2.02, 83, 5),
    "Th": (1.30, 90, 4), "U": (1.38, 92, 6),
}


def _formula_features(formula_str: str) -> np.ndarray:
    pairs = re.findall(r"([A-Z][a-z]?)(\d*)", str(formula_str))
    tot = 0.0
    en_w, z_w, val_w, fracs = [], [], [], []
    has_d = 0.0
    for el, cnt_s in pairs:
        c = float(cnt_s) if cnt_s else 1.0
        tot += c
        en, z, val = _EL_PROP.get(el, (1.8, 30, 4))
        en_w.append(en)
        z_w.append(z)
        val_w.append(val)
        fracs.append(c)
        if 21 <= z <= 30 or 39 <= z <= 48 or 72 <= z <= 80:
            has_d += c
    if tot <= 0:
        return np.zeros(10, dtype=float)
    w = np.array(fracs) / tot
    en_a, z_a, val_a = np.array(en_w), np.array(z_w), np.array(val_w)
    en_mean = float((w * en_a).sum())
    en_std = float(np.sqrt((w * (en_a - en_mean) ** 2).sum()))
    z_mean = float((w * z_a).sum())
    z_max = float(z_a.max())
    val_mean = float((w * val_a).sum())
    c_frac = sum(float(c or 1) for e, c in pairs if e == "C") / tot
    n_frac = sum(float(c or 1) for e, c in pairs if e == "N") / tot
    o_frac = sum(float(c or 1) for e, c in pairs if e == "O") / tot
    h_frac = sum(float(c or 1) for e, c in pairs if e == "H") / tot
    return np.array([en_mean, en_std, z_mean / 50.0, z_max / 80.0, val_mean / 10.0, has_d / tot, c_frac, n_frac, o_frac, h_frac])


def _mof_cls_worker(args):
    cif_names, root_dir, pm_ckpt, mof_ckpt, batch_size = args
    import copy
    import torch
    from moftransformer.config import config as mof_cfg_fn
    from moftransformer.datamodules.dataset import Dataset
    from moftransformer.modules.module import Module

    torch.set_num_threads(1)
    base_cfg = copy.deepcopy(mof_cfg_fn())
    base_cfg["root_dataset"] = root_dir
    base_cfg["loss_names"] = {
        "ggm": 0, "mpp": 0, "mtp": 0, "vfp": 0, "moc": 0, "bbc": 0,
        "regression": 0, "classification": 0,
    }
    cfg_pm = copy.deepcopy(base_cfg)
    cfg_pm["load_path"] = pm_ckpt
    mod_pm = Module(cfg_pm)
    mod_pm.eval()

    cfg_mof = copy.deepcopy(base_cfg)
    cfg_mof["load_path"] = mof_ckpt
    mod_mof = Module(cfg_mof)
    mod_mof.eval()

    ds = Dataset.__new__(Dataset)
    ds.data_dir = root_dir
    ds.split = "test"
    ds.nbr_fea_len = int(base_cfg["nbr_fea_len"])
    ds.draw_false_grid = False
    ds.tasks = {}

    img_size = int(base_cfg["img_size"])
    pm_feats = np.zeros((len(cif_names), 768), dtype=np.float32)
    mof_feats = np.zeros((len(cif_names), 768), dtype=np.float32)

    with torch.inference_mode():
        for start in range(0, len(cif_names), batch_size):
            sub_names = cif_names[start : start + batch_size]
            items = []
            for nm in sub_names:
                item = {"cif_id": nm, "target": 0.0}
                item.update(ds.get_grid_data(nm, draw_false_grid=False))
                item.update(ds.get_graph(nm))
                items.append(item)
            batch = Dataset.collate(items, img_size=img_size)
            pm_out = mod_pm.infer(batch)["cls_feats"].cpu().numpy()
            mof_out = mod_mof.infer(batch)["cls_feats"].cpu().numpy()
            pm_feats[start : start + len(sub_names)] = pm_out
            mof_feats[start : start + len(sub_names)] = mof_out
    return pm_feats, mof_feats


def prepare_qmof_v3(data_dir: str = "data", workers: int = 12):
    qmof_dir = os.path.join(data_dir, "qmof")
    df = pd.read_csv(os.path.join(qmof_dir, "qmof.csv"), low_memory=False)
    hold = _qe_holdout_systems(data_dir=data_dir)
    df["chemsys"] = df["info.formula_reduced"].map(
        lambda f: "-".join(sorted(set(re.findall(r"[A-Z][a-z]?", str(f)))))
    )
    df = df[~df["chemsys"].isin(hold)].dropna(subset=["outputs.hse06.bandgap"]).reset_index(drop=True)

    org = {"C", "H", "N", "O", "F", "Cl", "Br", "I", "S", "P", "Se", "B"}
    val_3d = {"V", "Cr", "Mn", "Ni", "Cu"}
    test_3d = {"Fe", "Co"}

    clusters, hints = [], []
    for els_s, top, cs in zip(
        df["chemsys"],
        df["info.mofid.topology"].fillna("").astype(str),
        df["info.symmetry.spacegroup_crystal"].fillna("unk").astype(str),
    ):
        els = set(els_s.split("-"))
        metals = sorted(els - org)
        m_key = "-".join(metals) if metals else "ORG"
        cid = f"TOPO:{top}" if (top and top not in ("nan", "ERROR", "UNKNOWN")) else f"SBU:{m_key}:{cs}"
        clusters.append(cid)
        if els & test_3d:
            hints.append("Test-OOD")
        elif els & val_3d:
            hints.append("Val-OOD")
        else:
            hints.append("ID")

    clust_status = {}
    for cid, h in zip(clusters, hints):
        prev = clust_status.get(cid, "ID")
        if h == "Test-OOD" or prev == "Test-OOD":
            clust_status[cid] = "Test-OOD"
        elif h == "Val-OOD" or prev == "Val-OOD":
            clust_status[cid] = "Val-OOD"
        else:
            clust_status[cid] = "ID"

    for c in sorted(k for k, v in clust_status.items() if v == "ID"):
        b = _bucket(c, 1000)
        clust_status[c] = "Train" if b < 200 else ("Val-ID" if b < 600 else "Test-ID")

    tiers = np.array([clust_status[c] for c in clusters], dtype=object)
    clusters_arr = np.array(clusters, dtype=object)  # Global unprefixed topology/SBU cluster IDs!

    # Extract or load cached 768-dim PMTransformer & MOFTransformer `[CLS]` features
    cls_cache = os.path.join(qmof_dir, "qmof_transformer_cls.npz")
    names = list(df["name"].astype(str))
    if os.path.exists(cls_cache):
        zc = np.load(cls_cache, allow_pickle=False)
        if list(zc["name"].astype(str)) == names:
            pm_cls = zc["pm_cls"].astype(np.float32)
            mof_cls = zc["mof_cls"].astype(np.float32)
            print("Loaded cached PMTransformer + MOFTransformer embeddings:", cls_cache)
        else:
            zc = None
    else:
        zc = None

    if zc is None:
        t0 = time.time()
        root_mt = os.path.join(qmof_dir, "moftransformer")
        pm_ckpt = os.path.join(root_mt, "pmtransformer.ckpt")
        mof_ckpt = os.path.join(root_mt, "moftransformer.ckpt")
        chunk_sz = int(np.ceil(len(names) / workers))
        tasks = [
            (names[i : i + chunk_sz], root_mt, pm_ckpt, mof_ckpt, 24)
            for i in range(0, len(names), chunk_sz)
        ]
        print(f"Extracting PMTransformer + MOFTransformer [CLS] on {len(names)} MOFs across {len(tasks)} workers...", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res = list(ex.map(_mof_cls_worker, tasks))
        pm_cls = np.vstack([r[0] for r in res])
        mof_cls = np.vstack([r[1] for r in res])
        np.savez_compressed(cls_cache, name=np.array(names, dtype=str), pm_cls=pm_cls, mof_cls=mof_cls)
        print(f"Saved transformer [CLS] cache ({cls_cache}) in {time.time() - t0:.1f}s", flush=True)

    # Fit zero-DFT ML models and PBE->HSE06 delta model strictly on `Train` topologies!
    f_chem = np.vstack([_formula_features(f) for f in df["info.formula_reduced"]])
    f_geom = np.column_stack([
        np.log1p(df["info.pld"].to_numpy(float)),
        np.log1p(df["info.lcd"].to_numpy(float)),
        df["info.density"].to_numpy(float),
        np.log1p(df["info.volume"].to_numpy(float) / np.maximum(df["info.natoms"].to_numpy(float), 1.0)),
        np.log1p(df["info.natoms"].to_numpy(float)),
        df["info.symmetry.spacegroup_number"].to_numpy(float) / 230.0,
    ])
    X_tab = np.hstack([f_chem, f_geom])
    tr_m = tiers == "Train"
    mu_t = X_tab[tr_m].mean(axis=0)
    sd_t = X_tab[tr_m].std(axis=0) + 1e-6
    X_tab_z = (X_tab - mu_t) / sd_t

    mu_pm, sd_pm = pm_cls[tr_m].mean(axis=0), pm_cls[tr_m].std(axis=0) + 1e-5
    X_pm_z = np.hstack([(pm_cls - mu_pm) / sd_pm, X_tab_z])
    mu_mf, sd_mf = mof_cls[tr_m].mean(axis=0), mof_cls[tr_m].std(axis=0) + 1e-5
    X_mf_z = np.hstack([(mof_cls - mu_mf) / sd_mf, X_tab_z])

    y_hse = df["outputs.hse06.bandgap"].to_numpy(float)
    y_pbe = df["outputs.pbe.bandgap"].to_numpy(float)

    alphas = np.logspace(0, 4, 15)
    pred_stoich_ridge = RidgeCV(alphas=np.logspace(-1, 3, 13)).fit(X_tab_z[tr_m], y_hse[tr_m]).predict(X_tab_z)
    pred_stoich_rf = RandomForestRegressor(n_estimators=250, min_samples_leaf=3, n_jobs=-1, random_state=2026).fit(
        X_tab_z[tr_m], y_hse[tr_m]
    ).predict(X_tab_z)
    pred_stoich_hgbdt = HistGradientBoostingRegressor(max_iter=250, max_depth=6, random_state=2026).fit(
        X_tab_z[tr_m], y_hse[tr_m]
    ).predict(X_tab_z)
    pred_geom_mlp = MLPRegressor(hidden_layer_sizes=(128, 64), alpha=1.0, max_iter=400, random_state=2026).fit(
        X_tab_z[tr_m], y_hse[tr_m]
    ).predict(X_tab_z)
    pred_moftransformer = RidgeCV(alphas=alphas).fit(X_mf_z[tr_m], y_hse[tr_m]).predict(X_mf_z)
    pred_pmtransformer = RidgeCV(alphas=alphas).fit(X_pm_z[tr_m], y_hse[tr_m]).predict(X_pm_z)

    # PBE + PMTransformer Delta-learning model fitted strictly on Train (`HSE06 - PBE`)
    delta_tr = y_hse[tr_m] - y_pbe[tr_m]
    X_delta = np.column_stack([X_pm_z, y_pbe])
    pred_pbe_pm_delta = y_pbe + RidgeCV(alphas=alphas).fit(X_delta[tr_m], delta_tr).predict(X_delta)

    ml_names = [
        "stoich_ridge",
        "stoich_rf",
        "stoich_hgbdt",
        "geom_mlp",
        "moftransformer",
        "pmtransformer",
        "pbe_pm_delta",
    ]
    ml_preds = np.column_stack([
        pred_stoich_ridge,
        pred_stoich_rf,
        pred_stoich_hgbdt,
        pred_geom_mlp,
        pred_moftransformer,
        pred_pmtransformer,
        pred_pbe_pm_delta,
    ]).astype(np.float32)

    out_path = os.path.join(qmof_dir, "qmof_auditbench_v3.npz")
    np.savez_compressed(
        out_path,
        qmof_id=df["qmof_id"].to_numpy(str),
        name=df["name"].to_numpy(str),
        chemsys=df["chemsys"].to_numpy(str),
        tier=tiers.astype(str),
        cluster_id=clusters_arr.astype(str),
        pbe_gap=y_pbe.astype(np.float64),
        hle17_gap=df["outputs.hle17.bandgap"].to_numpy(np.float64),
        hse06_10hf_gap=df["outputs.hse06_10hf.bandgap"].to_numpy(np.float64),
        hse06_gap=y_hse.astype(np.float64),
        ml_model_names=np.array(ml_names, dtype=str),
        ml_preds=ml_preds,
    )
    print("Saved QMOF v3 archive:", out_path)
    for j, nm in enumerate(ml_names):
        mae_id = float(np.abs(ml_preds[tiers == "Test-ID", j] - y_hse[tiers == "Test-ID"]).mean())
        mae_ood = float(np.abs(ml_preds[tiers == "Test-OOD", j] - y_hse[tiers == "Test-OOD"]).mean())
        print(f"  QMOF ML [{nm:16s}] Test-ID MAE={mae_id:.3f} eV, Test-OOD MAE={mae_ood:.3f} eV")
    return out_path


# ---------------------------------------------------------------------------
# 4. QMugs 665,911-Molecule Screening Archive (`qmugs_auditbench_v3.npz`)
# ---------------------------------------------------------------------------

def prepare_qmugs_v3(data_dir: str = "data", workers: int = 18):
    qmugs_dir = os.path.join(data_dir, "qmugs")
    out_path = os.path.join(qmugs_dir, "qmugs_auditbench_v3.npz")
    if os.path.exists(out_path):
        print("QMugs v3 archive already complete:", out_path)
        return out_path
    t0 = time.time()
    df = pd.read_csv(
        os.path.join(qmugs_dir, "summary.csv"),
        usecols=[
            "chembl_id",
            "conf_id",
            "smiles",
            "heavy_atoms",
            "GFN2_HOMO_LUMO_GAP",
            "DFT_HOMO_LUMO_GAP",
            "GFN2_DIPOLE_TOT",
            "DFT_DIPOLE_TOT",
        ],
    )
    df = df.sort_values(["chembl_id", "conf_id"]).drop_duplicates("chembl_id").reset_index(drop=True)
    df = df.dropna(
        subset=["smiles", "GFN2_HOMO_LUMO_GAP", "DFT_HOMO_LUMO_GAP", "GFN2_DIPOLE_TOT", "DFT_DIPOLE_TOT"]
    ).reset_index(drop=True)

    print(f"Encoding {len(df)} unique QMugs ChEMBL molecules with RDKit {RDKIT_VERSION}...", flush=True)
    mol_ids, scaf_ids, packed_fps, physchem = encode_smiles_rdkit(list(df["smiles"].astype(str)), workers=workers)
    valid = np.array([not m.startswith("MOL:INVALID_") for m in mol_ids], dtype=bool)
    df = df[valid].reset_index(drop=True)
    mol_ids = np.array(mol_ids, dtype=object)[valid]
    scaf_ids = np.array(scaf_ids, dtype=object)[valid]
    packed_fps = packed_fps[valid]
    physchem = physchem[valid]

    # Deduplicate any identical standardized achiral 2D graphs (`MOL:<hash>`)
    _, uniq_idx = np.unique(mol_ids, return_index=True)
    uniq_idx = np.sort(uniq_idx)
    df = df.iloc[uniq_idx].reset_index(drop=True)
    mol_ids = mol_ids[uniq_idx]
    scaf_ids = scaf_ids[uniq_idx]
    packed_fps = packed_fps[uniq_idx]
    physchem = physchem[uniq_idx]

    ha = df["heavy_atoms"].to_numpy(np.int32)
    # Whole-scaffold assignment with molecular size OOD shift (`<=35` ID, `36-41` Val-OOD, `>=42` Test-OOD)
    scaf_max_ha = {}
    for sc, h_val in zip(scaf_ids, ha):
        prev = scaf_max_ha.get(sc, 0)
        if h_val > prev:
            scaf_max_ha[sc] = int(h_val)

    scaf_tier = {}
    for sc, max_h in scaf_max_ha.items():
        if max_h >= 42:
            scaf_tier[sc] = "Test-OOD"
        elif max_h >= 36:
            scaf_tier[sc] = "Val-OOD"
        else:
            b = _bucket(sc, 1000)
            scaf_tier[sc] = "Train" if b < 160 else ("Val-ID" if b < 580 else "Test-ID")

    raw_tier = np.array([scaf_tier[sc] for sc in scaf_ids], dtype=object)
    # Keep clean size regimes on OOD scaffolds so Train/ID never exceeds 35 heavy atoms and OOD tests true size shift!
    keep_size = (
        ((raw_tier == "Train") & (ha <= 35))
        | ((raw_tier == "Val-ID") & (ha <= 35))
        | ((raw_tier == "Test-ID") & (ha <= 35))
        | ((raw_tier == "Val-OOD") & (ha >= 36) & (ha <= 41))
        | ((raw_tier == "Test-OOD") & (ha >= 42))
    )
    df = df[keep_size].reset_index(drop=True)
    mol_ids = mol_ids[keep_size]
    scaf_ids = scaf_ids[keep_size]
    packed_fps = packed_fps[keep_size]
    physchem = physchem[keep_size]
    ha = ha[keep_size]
    tiers = raw_tier[keep_size]

    gfn2_gap_ev = df["GFN2_HOMO_LUMO_GAP"].to_numpy(np.float64) * HARTREE_TO_EV
    dft_gap_ev = df["DFT_HOMO_LUMO_GAP"].to_numpy(np.float64) * HARTREE_TO_EV
    gfn2_dip = df["GFN2_DIPOLE_TOT"].to_numpy(np.float64)
    dft_dip = df["DFT_DIPOLE_TOT"].to_numpy(np.float64)

    # Fit `Train`-only 2D property models & `xTB -> DFT` delta models on `Train` (`ha <= 35`)!
    tr_idx = np.nonzero(tiers == "Train")[0]
    rng = np.random.default_rng(202603)
    fit_idx = rng.choice(tr_idx, size=min(45000, len(tr_idx)), replace=False)
    fit_idx.sort()

    X_pc_fit = physchem[fit_idx].astype(np.float32)
    X_fp_fit = np.hstack([np.unpackbits(packed_fps[fit_idx], axis=1).astype(np.float32), X_pc_fit])

    model_names = [
        "physchem_ridge",
        "morgan_ridge",
        "morgan_rf",
        "morgan_hgbdt",
        "morgan_mlp",
        "gfn2_xtb",
        "xtb_delta_ridge",
        "xtb_delta_hgbdt",
    ]

    def _fit_and_predict_all(y_target: np.ndarray, xtb_col: np.ndarray, label_tag: str) -> np.ndarray:
        print(f"  Fitting Train-only QMugs models for {label_tag} on {len(fit_idx)} Train molecules...", flush=True)
        y_fit = y_target[fit_idx]
        xtb_fit = xtb_col[fit_idx]
        delta_fit = y_fit - xtb_fit

        m_pc = Ridge(alpha=10.0).fit(X_pc_fit, y_fit)
        m_rg = Ridge(alpha=50.0).fit(X_fp_fit, y_fit)
        m_rf = RandomForestRegressor(
            n_estimators=80, max_depth=18, min_samples_leaf=5, max_features=0.25, n_jobs=-1, random_state=2026
        ).fit(X_fp_fit, y_fit)
        m_gb = HistGradientBoostingRegressor(max_iter=180, max_depth=8, random_state=2026).fit(X_fp_fit, y_fit)
        m_mlp = MLPRegressor(
            hidden_layer_sizes=(128, 64), alpha=2.0, batch_size=512, max_iter=25, early_stopping=True, random_state=2026
        ).fit(X_fp_fit, y_fit)

        X_d_fit = np.column_stack([X_fp_fit, xtb_fit.astype(np.float32)])
        m_drg = Ridge(alpha=50.0).fit(X_d_fit, delta_fit)
        m_dgb = HistGradientBoostingRegressor(max_iter=180, max_depth=8, random_state=2026).fit(X_d_fit, delta_fit)

        preds = np.zeros((len(y_target), len(model_names)), dtype=np.float32)
        preds[:, 5] = xtb_col.astype(np.float32)
        bs = 50000
        for start in range(0, len(y_target), bs):
            end = min(start + bs, len(y_target))
            X_pc_b = physchem[start:end].astype(np.float32)
            X_fp_b = np.hstack([np.unpackbits(packed_fps[start:end], axis=1).astype(np.float32), X_pc_b])
            X_d_b = np.column_stack([X_fp_b, xtb_col[start:end].astype(np.float32)])
            preds[start:end, 0] = m_pc.predict(X_pc_b)
            preds[start:end, 1] = m_rg.predict(X_fp_b)
            preds[start:end, 2] = m_rf.predict(X_fp_b)
            preds[start:end, 3] = m_gb.predict(X_fp_b)
            preds[start:end, 4] = m_mlp.predict(X_fp_b)
            preds[start:end, 6] = xtb_col[start:end] + m_drg.predict(X_d_b)
            preds[start:end, 7] = xtb_col[start:end] + m_dgb.predict(X_d_b)
        return preds

    gap_preds = _fit_and_predict_all(dft_gap_ev, gfn2_gap_ev, "DFT_HOMO_LUMO_GAP (eV)")
    dip_preds = _fit_and_predict_all(dft_dip, gfn2_dip, "DFT_DIPOLE_TOT (D)")

    out_path = os.path.join(qmugs_dir, "qmugs_auditbench_v3.npz")
    np.savez_compressed(
        out_path,
        rdkit_version=np.array(RDKIT_VERSION),
        chembl_id=df["chembl_id"].to_numpy(str),
        molecule_id=mol_ids.astype(str),
        cluster_id=scaf_ids.astype(str),
        heavy_atoms=ha,
        tier=tiers.astype(str),
        gfn2_gap_ev=gfn2_gap_ev.astype(np.float32),
        dft_gap_ev=dft_gap_ev.astype(np.float32),
        gfn2_dipole=gfn2_dip.astype(np.float32),
        dft_dipole=dft_dip.astype(np.float32),
        model_names=np.array(model_names, dtype=str),
        gap_preds=gap_preds,
        dipole_preds=dip_preds,
    )
    print(f"Saved QMugs v3 archive ({out_path}) in {time.time() - t0:.1f}s")
    for t in ("Train", "Val-ID", "Val-OOD", "Test-ID", "Test-OOD"):
        m = tiers == t
        print(
            f"  QMugs {t:10s}: N={m.sum():6d}, gap<=7.0eV={(dft_gap_ev[m]<=7.0).sum():5d}, "
            f"dip>=8.0D={(dft_dip[m]>=8.0).sum():5d}"
        )
    return out_path


# ---------------------------------------------------------------------------
# 5. MF-PCBA Doubly-Measured Extension (`mf_pcba_auditbench_v3.npz`)
# ---------------------------------------------------------------------------

# Plate-sharing bioassays are assigned to the SAME tier so shared compound plates never cross tiers,
# and ALL shared scaffolds across different tiers (including Train!) are unconditionally removed!
_MF_TIERS_V3 = {
    "449756-435005": "Train",
    "493248-485317": "Train",
    "434937-2237": "Val-ID",
    "434941-2227": "Val-ID",
    "434942-2247": "Val-ID",
    "1914-1662": "Val-OOD",
    "2382-2098": "Val-OOD",
    "1117362-1117319": "Test-ID",
    "1259418-1259416": "Test-ID",
    "434954-2097": "Test-ID",
    "463203-2650": "Test-ID",
    "435010-2221": "Test-OOD",
    "449749-2221": "Test-OOD",
    "449750-2221": "Test-OOD",
}


def prepare_mf_pcba_v3(data_dir: str = "data", workers: int = 8):
    out_path = os.path.join(data_dir, "mf_pcba", "mf_pcba_auditbench_v3.npz")
    if os.path.exists(out_path):
        print("MF-PCBA v3 archive already complete:", out_path)
        return out_path
    dfs = {}
    all_cids_smi = {}
    for name in sorted(_MF_TIERS_V3):
        p = os.path.join(data_dir, "mf_pcba", f"mfpcba_{name}.csv.gz")
        df = pd.read_csv(p).drop_duplicates("CID").reset_index(drop=True)
        dfs[name] = df
        for cid, smi in zip(df["CID"], df["smiles"].fillna("")):
            all_cids_smi.setdefault(int(cid), str(smi))

    u_cids = sorted(all_cids_smi.keys())
    u_smis = [all_cids_smi[c] for c in u_cids]
    mol_u, scaf_u, fps_u, _ = encode_smiles_rdkit(u_smis, workers=workers, chunk_size=4000)
    cid_map = {c: i for i, c in enumerate(u_cids)}

    # Global scaffold -> tier owner:
    # 1. Every scaffold in `Train` assays belongs strictly to `Train` (unconditionally removed from Val & Test!).
    # 2. Any remaining scaffold appearing in multiple evaluation tiers is deterministically assigned to ONE tier via hash!
    scaf_tiers_seen = {}
    for name, tier in _MF_TIERS_V3.items():
        for cid in dfs[name]["CID"]:
            sc = scaf_u[cid_map[int(cid)]]
            scaf_tiers_seen.setdefault(sc, set()).add(tier)

    scaf_owner = {}
    for sc, tset in scaf_tiers_seen.items():
        if "Train" in tset:
            scaf_owner[sc] = "Train"
        elif len(tset) == 1:
            scaf_owner[sc] = next(iter(tset))
        else:
            ordered = sorted(tset)
            scaf_owner[sc] = ordered[_bucket(f"MF_GLOBAL:{sc}", len(ordered))]

    train_active_fps = []
    for name, tier in _MF_TIERS_V3.items():
        if tier == "Train":
            df = dfs[name]
            act_idxs = [
                cid_map[int(c)]
                for c, y in zip(df["CID"], df["y_dr"])
                if int(y) == 1 and scaf_owner[scaf_u[cid_map[int(c)]]] == "Train"
            ]
            if act_idxs:
                train_active_fps.append(fps_u[act_idxs[:128]])
    ref_fps = np.vstack(train_active_fps) if train_active_fps else fps_u[:32]

    arrays_out = {"rdkit_version": np.array(RDKIT_VERSION)}
    for name, tier in sorted(_MF_TIERS_V3.items()):
        df = dfs[name]
        u_idx = np.array([cid_map[int(c)] for c in df["CID"]], dtype=np.int32)
        mol_arr = np.array([mol_u[i] for i in u_idx], dtype=object)
        scaf_arr = np.array([scaf_u[i] for i in u_idx], dtype=object)

        # UNCONDITIONAL global scaffold filtering — never skipped even if pool shrinks!
        keep = np.array([scaf_owner[s] == tier and not m.startswith("MOL:INVALID_") for s, m in zip(scaf_arr, mol_arr)], dtype=bool)
        df = df[keep].reset_index(drop=True)
        u_idx = u_idx[keep]
        mol_arr = mol_arr[keep]
        scaf_arr = scaf_arr[keep]

        # Deduplicate identical canonical 2D molecular graphs within the assay
        _, uniq_m = np.unique(mol_arr, return_index=True)
        uniq_m = np.sort(uniq_m)
        df = df.iloc[uniq_m].reset_index(drop=True)
        u_idx = u_idx[uniq_m]
        mol_arr = mol_arr[uniq_m]
        scaf_arr = scaf_arr[uniq_m]

        y_dr = df["y_dr"].to_numpy(np.int8)
        y_sd = df["y_sd"].to_numpy(np.int8)

        ignore_cols = {"CID", "smiles_dr", "dr_score", "y_dr", "PUBCHEM_EXT_DATASOURCE_SMILES", "y_sd", "smiles"}
        sd_num_cols = [c for c in df.columns if c not in ignore_cols]
        ref_sd = pd.to_numeric(df["PUBCHEM_ACTIVITY_SCORE"], errors="coerce").fillna(0.0).to_numpy(float)
        sc_cols = [ref_sd]
        sc_names = ["sd_pubchem_score"]
        for c in sd_num_cols:
            if c == "PUBCHEM_ACTIVITY_SCORE":
                continue
            v = pd.to_numeric(df[c], errors="coerce").to_numpy(float)
            if np.isfinite(v).sum() < 100 or np.nanstd(v) < 1e-9:
                continue
            med = float(np.nanmedian(v))
            v = np.where(np.isfinite(v), v, med)
            if np.std(ref_sd) > 1e-9:
                corr = np.corrcoef(v, ref_sd)[0, 1]
                if np.isfinite(corr) and corr < -0.05:
                    v = -v
            sc_cols.append(v)
            sc_names.append("sd_" + re.sub(r"[^A-Za-z0-9]+", "_", c).strip("_").lower()[:28])

        sc_mat = np.column_stack(sc_cols).astype(np.float32)
        sim_mat = _packed_tanimoto(fps_u[u_idx], ref_fps)
        chem_s0 = np.sort(sim_mat, axis=1)[:, -min(5, sim_mat.shape[1]) :].mean(axis=1).astype(np.float32)

        key = f"mfpcba_{name.replace('-', '_')}_{tier.lower().replace('-', '_')}"
        arrays_out[f"{key}__y_dr"] = y_dr
        arrays_out[f"{key}__y_sd"] = y_sd
        arrays_out[f"{key}__mol_id"] = mol_arr.astype(str)
        arrays_out[f"{key}__scaf"] = scaf_arr.astype(str)  # Global unprefixed RDKit scaffold IDs!
        arrays_out[f"{key}__scores"] = sc_mat
        arrays_out[f"{key}__preds"] = np.array(sc_names, dtype=str)
        arrays_out[f"{key}__chem_s0"] = chem_s0
        print(
            f"  MF-PCBA {key:36s}: N={len(y_dr):5d}, DR_pos={int(y_dr.sum()):4d}, SD_pos={int(y_sd.sum()):4d}"
        )

    out_path = os.path.join(data_dir, "mf_pcba", "mf_pcba_auditbench_v3.npz")
    np.savez_compressed(out_path, **arrays_out)
    print("Saved MF-PCBA v3 archive:", out_path)
    return out_path


# ---------------------------------------------------------------------------
# 6. Two-Part `Blind-QE` Split (`Blind-QE-Dev` & `Blind-QE-Challenge`) + SHA-256
# ---------------------------------------------------------------------------

def prepare_blind_qe_commitment(dft_dir: str = "dft", out_dir: str = "results/auditbench"):
    from auditmatml.footing import filter_mp2020_compatible

    p4_path = os.path.join(dft_dir, "pool4.json")
    raw_recs = json.load(open(p4_path))
    recs, dropped_ids = filter_mp2020_compatible(raw_recs)
    # Sort deterministically by candidate ID
    recs = sorted(recs, key=lambda r: str(r["id"]))
    systems = sorted({str(r["system"]) for r in recs})
    sys_split = {
        s: ("Blind-QE-Dev" if _bucket(f"BLIND_QE_V3:{s}", 1000) < 500 else "Blind-QE-Challenge")
        for s in systems
    }

    dev_ids, chal_ids = [], []
    split_rows = []
    for r in recs:
        cid = str(r["id"])
        sys_s = str(r["system"])
        sp = sys_split[sys_s]
        if sp == "Blind-QE-Dev":
            dev_ids.append(cid)
        else:
            chal_ids.append(cid)
        split_rows.append({
            "id": cid,
            "formula": str(r["formula"]),
            "system": sys_s,
            "nsites": int(r["nsites"]),
            "score": round(float(r["score"]), 10),
            "split": sp,
        })

    canonical_payload = json.dumps(split_rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    id_payload = "\n".join(r["id"] for r in split_rows).encode("utf-8")
    score_payload = ",".join(f"{r['id']}:{r['score']:.10f}" for r in split_rows).encode("utf-8")

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "blind_qe_commitment.json")
    doc = {
        "protocol_version": "AuditBench-v3.0",
        "source_file": "dft/pool4.json",
        "n_raw_candidates": len(raw_recs),
        "excluded_mp2020_incompatible_ids": sorted(dropped_ids),
        "n_candidates_total": len(split_rows),
        "n_systems_total": len(systems),
        "splits": {
            "Blind-QE-Dev": {
                "role": "Public prospective leaderboard evaluation split (rate-limited)",
                "n_candidates": len(dev_ids),
                "n_systems": sum(1 for v in sys_split.values() if v == "Blind-QE-Dev"),
                "candidate_ids_sha256": _sha256_bytes("\n".join(dev_ids).encode("utf-8")),
            },
            "Blind-QE-Challenge": {
                "role": "Held-back prospective evaluation split (untouched by leaderboard tuning)",
                "n_candidates": len(chal_ids),
                "n_systems": sum(1 for v in sys_split.values() if v == "Blind-QE-Challenge"),
                "candidate_ids_sha256": _sha256_bytes("\n".join(chal_ids).encode("utf-8")),
            },
        },
        "commitments": {
            "all_candidate_ids_sha256": _sha256_bytes(id_payload),
            "pre_draw_scores_sha256": _sha256_bytes(score_payload),
            "full_split_manifest_sha256": _sha256_bytes(canonical_payload),
        },
        "assignments": split_rows,
    }
    with open(out_path, "w") as f:
        json.dump(doc, f, indent=2)
    print(
        f"Saved Blind-QE commitment ({out_path}): Dev={len(dev_ids)} structs, Challenge={len(chal_ids)} structs"
    )
    return out_path


if __name__ == "__main__":
    import argparse
    argparse.ArgumentParser(description="Build benchmark archives from raw inputs.").parse_args()
    prepare_blind_qe_commitment()
    prepare_oc20_dense_v3()
    prepare_mf_pcba_v3()
    prepare_extra_wbm_models()
    prepare_qmugs_v3()
    prepare_qmof_v3()
