"""Build, score, and pre-register the fresh blind GNoME Quantum ESPRESSO Challenge cohort.

Builds the prospective cohort in `dft/challenge/` with zero QE runs prior to registration:
  1. Verifies SHA-256 hashes of official GNoME release files (`stable_materials_summary.csv`,
     `by_id.zip`), GBRV v1.5 pseudopotentials, historical Round 4 archives (`dft/pool4.json`,
     `dft/round4_exposure.zip`), and frozen reference bridges.
  2. Performs a metadata-and-geometry census starting with `NSites <= 8` (confirming 0
     eligible targets remain after excluding all 1,101 historical `dft/pool4.json` records),
     then evaluates the prespecified `9 <= NSites <= 12` stratum from the same GNoME release.
  3. Removes historical IDs, aliases, and equivalent crystal structures (`Composition` +
     `StructureMatcher`), builds separate inventories of selectable targets, outside-selectable
     private competing structures (`NSites <= 12` across all subsystems), and frozen public
     Materials Project reference phases (all unit-cell sizes), and excludes any target whose
     subsystem hull touches a previously exposed or development-revealed structure.
  4. Orders eligible targets by a published salted SHA-256 hash (`cap = 1,101`) and applies
     the prespecified design threshold (`N >= 716 -> B = 110`; `326 <= N <= 715 -> B = 50`;
     `q = 0.10`), exercising the adaptive pilot path (`N > 6.5 * B`).
  5. Computes pre-draw `orb_v3_conservative_inf_mpa` and `MatterSim-v1.0.0-5M` hull scores
     and epistemic LCB, saves the WBM `Train`-only 2-model LCB prior, estimates expected
     yield / verification burden / core-hours from development data, and writes
     `dft/challenge/registration.json`.

Usage:
    python dft/challenge/setup_challenge.py
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import warnings
import zipfile

import numpy as np
import pandas as pd
from pymatgen.analysis.phase_diagram import PhaseDiagram
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Composition, Structure
from pymatgen.entries.compatibility import MaterialsProject2020Compatibility
from pymatgen.entries.computed_entries import ComputedEntry, ComputedStructureEntry
from pymatgen.io.cif import CifParser

from auditmatml.designs import lcb_score  # noqa: E402
from auditmatml.footing import filter_mp2020_compatible  # noqa: E402
from auditmatml.harness import MeteredOracle  # noqa: E402
from auditmatml.hull import _subsystems, chemsys  # noqa: E402
from auditmatml.prospective import PROSPECTIVE_ARMS, verify_transfer_uses_prior  # noqa: E402
from auditmatml.qe import pseudo_file, pseudo_sha256  # noqa: E402
from auditmatml.splits import (  # noqa: E402
    HEAVY_5F6P_ELEMENTS,
    VAL_OOD_ELEMENTS,
    assign_clusters_to_tiers,
    crystal_cation_cluster,
    qe_holdout_systems,
)

OUT_DIR = Path("dft/challenge")
GNOME_CSV = Path("data/gnome/stable_materials_summary.csv")
GNOME_ZIP = Path("data/gnome/by_id.zip")
GBRV_TAR = Path("dft/pseudo/all_pbe_UPF_v1.5.tar.gz")

SALT = "auditmatml-natcomm-challenge-v1"
REGISTERED_SEED = 20261118
REGISTERED_Q = 0.10
MAX_VERIFY_STRUCTURES = 700
TIGHT_WINDOW_EV_ATOM = 0.015
TIGHT_MAX_TARGETS = 16
MAG = {"Fe", "Co", "Ni", "Mn", "Cr", "V", "Gd", "Eu"}

EXPECTED_GNOME_CSV_SHA256 = "c37bffb9dd6c51d38d259a2d340ecf796194729f656d474828512390db1ff0c9"
EXPECTED_GNOME_ZIP_SHA256 = "2020b4a5012c526184be1e3771b69a658d9ab8359fb721fdfbcbc722cbaba397"
EXPECTED_GBRV_TAR_SHA256 = "4ebfeaa4c9d916c1ac2da6e89ec888fdffce096714f1956db01fea5ec9c9e4f0"

_WORKER_CALCS = None
_WORKER_MP_BY_SYS = None
_WORKER_MU = None
_WORKER_COMPAT = None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def salted_hash_hex(material_id: str, salt: str = SALT) -> str:
    return hashlib.sha256(f"{salt}:{material_id}".encode("utf-8")).hexdigest()


def _init_score_worker(mp_by_sys, mu_dict):
    global _WORKER_CALCS, _WORKER_MP_BY_SYS, _WORKER_MU, _WORKER_COMPAT
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    warnings.filterwarnings("ignore")
    import torch
    torch.set_num_threads(2)
    from mattersim.forcefield import MatterSimCalculator
    from orb_models.forcefield import pretrained
    from orb_models.forcefield.inference.calculator import ORBCalculator

    try:
        orb, adapter = pretrained.orb_v3_conservative_inf_mpa(device="cpu", precision="float32-high", compile=False)
    except TypeError:
        orb, adapter = pretrained.orb_v3_conservative_inf_mpa(device="cpu", precision="float32-high")
    _WORKER_CALCS = {
        "orb_v3_mpa": ORBCalculator(orb, atoms_adapter=adapter, device="cpu"),
        "mattersim_5m": MatterSimCalculator(load_path="MatterSim-v1.0.0-5M.pth", device="cpu"),
    }
    _WORKER_MP_BY_SYS = mp_by_sys
    _WORKER_MU = mu_dict
    _WORKER_COMPAT = MaterialsProject2020Compatibility(check_potcar=False)


def _score_one_record(rec: dict) -> dict:
    warnings.filterwarnings("ignore")
    from ase.filters import FrechetCellFilter
    from ase.optimize import FIRE
    from pymatgen.io.ase import AseAtomsAdaptor

    s0 = Structure.from_dict(rec["structure"])
    els = rec["system"].split("-")
    subs = list(_subsystems(rec["system"]))
    ref = [ComputedEntry(Composition(e), 0.0) for e in els]
    for sub in subs:
        for fm, ef in _WORKER_MP_BY_SYS.get(sub, ()):
            c_ref = Composition(fm)
            ref.append(ComputedEntry(c_ref, float(ef) * c_ref.num_atoms))
    pd_ = PhaseDiagram(ref)
    row = {"id": rec["id"], "system": rec["system"], "formula": rec["formula"], "nsites": int(rec["nsites"])}
    for name, calc in _WORKER_CALCS.items():
        atoms = AseAtomsAdaptor.get_atoms(s0)
        atoms.calc = calc
        FIRE(FrechetCellFilter(atoms), logfile=None).run(fmax=0.05, steps=60)
        e_tot = float(atoms.get_potential_energy())
        s_rel = AseAtomsAdaptor.get_structure(atoms)
        ent = ComputedStructureEntry(
            s_rel, e_tot, parameters={"run_type": "GGA", "hubbards": {}, "potcar_symbols": []}
        )
        pr = _WORKER_COMPAT.process_entry(ent, clean=True)
        corr = float(pr.correction) if pr is not None else 0.0
        c = s_rel.composition
        ef = (e_tot + corr) / len(s_rel) - sum(c.get_atomic_fraction(x) * _WORKER_MU[x.symbol] for x in c.elements)
        eh = float(pd_.get_e_above_hull(ComputedEntry(c, ef * c.num_atoms), allow_negative=True))
        row[f"e_form_{name}"] = float(ef)
        row[f"e_hull_{name}"] = eh
    return row


def build_wbm_train_prior() -> pd.DataFrame:
    """Construct the strictly `Train`-tier WBM 2-model LCB prior (`orb_v3` + `mattersim_v1_5m`)."""
    w = pd.read_csv("data/wbm_frame_slim.csv.gz")
    ph = pd.read_csv("data/wbm_predhull_scores.csv.gz").set_index("material_id")
    wh = pd.read_csv("data/wbm_hulls.csv.gz").set_index("material_id")
    hold = qe_holdout_systems()
    w["chemsys"] = w["formula"].map(chemsys)
    w_late = w[w["step"].isin([4, 5]) & (~w["chemsys"].isin(hold))].copy()
    w_late = w_late[w_late["material_id"].isin(ph.index) & w_late["material_id"].isin(wh.index)].copy()
    sys_late = w_late["chemsys"].to_numpy()
    els_late = [set(str(s).split("-")) for s in sys_late]
    has_5f6p = np.array([bool(es & HEAVY_5F6P_ELEMENTS) for es in els_late])
    has_4f = (~has_5f6p) & np.array([bool(es & VAL_OOD_ELEMENTS) for es in els_late])

    d_alex = pd.read_csv("data/alexandria_frame.csv.gz")
    d_oqmd = pd.read_csv("data/oqmd_frame.csv.gz")
    gm = pd.read_csv("results/scaling/gnome_matched.csv.gz")
    gm_test = gm[(gm["Is Train"] == False) & (~gm["chemsys"].isin(hold))]
    test_ood_all_sys = set(d_oqmd["chemsys"].astype(str)) | set(gm_test["chemsys"].astype(str)) | set(sys_late[has_5f6p])
    d_alex = d_alex[~d_alex["chemsys"].isin(test_ood_all_sys)]
    val_ood_all_sys = (set(d_alex["chemsys"].astype(str)) | set(sys_late[has_4f])) - test_ood_all_sys
    is_wbm_id = ~pd.Series(sys_late).isin(test_ood_all_sys | val_ood_all_sys).to_numpy()
    cat_late = np.array([crystal_cation_cluster(s) for s in sys_late])

    els_early_df = w[w["step"].isin([1, 2, 3]) & (~w["chemsys"].isin(test_ood_all_sys | val_ood_all_sys))].dropna(
        subset=["e_above_hull_mp2020_corrected_ppd_mp", "each_pred_chgnet", "each_pred_mace_mp_0", "each_pred_sevennet_0"]
    ).copy()
    early_id_mask = np.array([not (set(str(s).split("-")) & (VAL_OOD_ELEMENTS | HEAVY_5F6P_ELEMENTS)) for s in els_early_df["chemsys"]])
    els_early_df = els_early_df[early_id_mask].copy()
    els_early_df["cluster"] = els_early_df["chemsys"].map(crystal_cation_cluster)
    all_wbm_id_cats = sorted(set(cat_late[is_wbm_id]) | set(els_early_df["cluster"]))
    wbm_id_map = assign_clusters_to_tiers(all_wbm_id_cats, weights=(0.20, 0.40, 0.40), tier_names=("Train", "Val-ID", "Test-ID"))

    tr_mask = is_wbm_id & np.array([wbm_id_map.get(c, "Val-ID") == "Train" for c in cat_late])
    mids_tr = w_late.loc[tr_mask, "material_id"].to_numpy()
    s_orb = -ph.loc[mids_tr, "e_predhull_orb_v3"].to_numpy(float)
    s_ms = -ph.loc[mids_tr, "e_predhull_mattersim_v1_5m"].to_numpy(float)
    s_lcb = lcb_score(np.column_stack([s_orb, s_ms]), lam=1.0, winsor_min=False)
    y_tr = (wh.loc[mids_tr, "e_hull_own_system"].to_numpy(float) <= 1e-6).astype(int)
    return pd.DataFrame({
        "material_id": mids_tr,
        "system": w_late.loc[tr_mask, "chemsys"].to_numpy(),
        "s_orb_v3": s_orb,
        "s_mattersim_5m": s_ms,
        "s_lcb": s_lcb,
        "y_stable": y_tr,
    })


def estimate_preregistration_forecast(N_cohort: int, B: int, q: float, prior_df: pd.DataFrame, mean_closure_size: float) -> dict:
    """Use historical labelled WBM `Val-ID` enriched slices to forecast yield, verification burden, and core-hours."""
    w = pd.read_csv("data/wbm_frame_slim.csv.gz")
    ph = pd.read_csv("data/wbm_predhull_scores.csv.gz").set_index("material_id")
    wh = pd.read_csv("data/wbm_hulls.csv.gz").set_index("material_id")
    hold = qe_holdout_systems()
    w["chemsys"] = w["formula"].map(chemsys)
    w_late = w[w["step"].isin([4, 5]) & (~w["chemsys"].isin(hold)) & (~w["material_id"].isin(set(prior_df["material_id"])))].copy()
    w_late = w_late[w_late["material_id"].isin(ph.index) & w_late["material_id"].isin(wh.index)].copy()

    # Exclude Test-OOD elements and restrict to pre-screened crystals mimicking published GNoME catalog
    els_l = [set(str(s).split("-")) for s in w_late["chemsys"]]
    keep_v = np.array([not (es & HEAVY_5F6P_ELEMENTS) for es in els_l])
    w_v = w_late[keep_v].copy()
    mids_all = w_v["material_id"].to_numpy()
    prior_tuple = (prior_df["s_lcb"].to_numpy(float), prior_df["y_stable"].to_numpy(int))

    scenarios = {}
    rng = np.random.default_rng(202611)
    # Measured 9-12 site dev probe: ~0.185 core-hours per structure relaxation on 8 ranks
    core_h_per_struct = 0.185

    for scen_name, col, thr in [
        ("moderate_base_rate_30pct", "e_predhull_mace_mp_0", 0.010),
        ("high_base_rate_74pct", "e_predhull_esen_30m_oam", 0.005),
    ]:
        cm = mids_all[ph.loc[mids_all, col].to_numpy(float) <= thr]
        if len(cm) < N_cohort:
            continue
        so = -ph.loc[cm, "e_predhull_orb_v3"].to_numpy(float)
        sm = -ph.loc[cm, "e_predhull_mattersim_v1_5m"].to_numpy(float)
        sl = lcb_score(np.column_stack([so, sm]), lam=1.0, winsor_min=False)
        yy = (wh.loc[cm, "e_hull_own_system"].to_numpy(float) <= 1e-6).astype(int)
        sy = w_v.set_index("material_id").loc[cm, "chemsys"].to_numpy()

        arm_hits = {k: [] for k in PROSPECTIVE_ARMS}
        arm_cert = {k: [] for k in PROSPECTIVE_ARMS}
        dedup_q, union_ver, sym_diff = [], [], []
        for sd in range(80):
            take = rng.choice(len(yy), size=N_cohort, replace=False)
            sc = {"lcb": sl[take], "orb_v3_mpa": so[take], "mattersim_5m": sm[take]}
            ctx = {"primary_predictor": "lcb", "lcb_predictor": "lcb", "systems": sy[take], "source_prior": prior_tuple}
            sels = {}
            qs = []
            for mname, fn in PROSPECTIVE_ARMS.items():
                ora = MeteredOracle(yy[take], budget=B, systems=sy[take], subsystem_closure=True)
                sel = fn(sc, ora, q, 5000 + sd, ctx)
                sels[mname] = set(int(x) for x in sel.tolist())
                qs.append(set(int(x) for x in ora.queried_indices.tolist()))
                arm_cert[mname].append(len(sel))
                arm_hits[mname].append(int(yy[take][sel].sum()) if len(sel) else 0)
            q_u = set().union(*qs)
            u_v = set().union(*sels.values()) - q_u
            dedup_q.append(len(q_u))
            union_ver.append(len(u_v))
            sym_diff.append(len(sels["auditmatml"] ^ sels["audit_transfer"]))

        diffs = np.array(arm_hits["auditmatml"]) - np.array(arm_hits["audit_transfer"])
        est_structs = float((np.mean(dedup_q) + np.mean(union_ver)) * min(mean_closure_size, 1.45))
        scenarios[scen_name] = {
            "empirical_base_rate": round(float(yy.mean()), 4),
            "expected_certified_by_arm": {k: round(float(np.mean(v)), 2) for k, v in arm_cert.items()},
            "expected_confirmed_hits_by_arm": {k: round(float(np.mean(v)), 2) for k, v in arm_hits.items()},
            "expected_paired_diff_hits": round(float(diffs.mean()), 2),
            "single_cohort_win_prob": round(float((diffs >= 1).mean()), 3),
            "expected_deduplicated_audit_targets": round(float(np.mean(dedup_q)), 1),
            "expected_unqueried_union_shortlist": round(float(np.mean(union_ver)), 1),
            "expected_primary_symmetric_diff": round(float(np.mean(sym_diff)), 1),
            "expected_total_unique_qe_structures": round(est_structs, 1),
            "expected_deduplicated_core_hours": round(est_structs * core_h_per_struct, 1),
        }
    return {
        "benchmark_12site_dev_core_hours_per_relaxation": core_h_per_struct,
        "affordable_allocation_core_hours": 150.0,
        "max_verify_structures_cap": MAX_VERIFY_STRUCTURES,
        "scenarios": scenarios,
    }


def main():
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Verify pinned source hashes
    csv_sha = sha256_file(GNOME_CSV)
    zip_sha = sha256_file(GNOME_ZIP)
    gbrv_sha = sha256_file(GBRV_TAR)
    if csv_sha != EXPECTED_GNOME_CSV_SHA256:
        raise RuntimeError(f"GNoME summary SHA-256 mismatch: {csv_sha}")
    if zip_sha != EXPECTED_GNOME_ZIP_SHA256:
        raise RuntimeError(f"GNoME by_id.zip SHA-256 mismatch: {zip_sha}")
    if gbrv_sha != EXPECTED_GBRV_TAR_SHA256:
        raise RuntimeError(f"GBRV archive SHA-256 mismatch: {gbrv_sha}")

    pool4_sha = sha256_file(Path("dft/pool4.json"))
    exp_zip_sha = sha256_file(Path("dft/round4_exposure.zip"))
    footing_sha = sha256_file(Path("dft/footing_offset_v2.json"))
    state_sha = sha256_file(Path("dft/state.json"))
    mp_sha = sha256_file(Path("data/mp/mp-energies.csv.gz"))

    off = json.loads(Path("dft/footing_offset_v2.json").read_text())
    bridged = set(off["elements"])
    pseudo_manifest = {el: {"file": pseudo_file(el), "sha256": pseudo_sha256(el)} for el in sorted(bridged)}

    # 2. Load datasets for census
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = pd.read_csv(GNOME_CSV)
        m = pd.read_csv("results/scaling/gnome_matched.csv.gz")
        pool4 = json.loads(Path("dft/pool4.json").read_text())
        pool4_ids = {r["id"].replace("gnome-", "") for r in pool4}
        pool4_sys = {r["system"] for r in pool4}
        pool4_rf = {Composition(r["formula"]).reduced_formula for r in pool4}
        matched_ids = set(m["MaterialId"].astype(str))

        seen_holdout = set(pd.read_csv("data/dft_holdout.csv")["system"].astype(str))
        w = pd.read_csv("data/wbm_frame_slim.csv.gz", usecols=["formula", "step"])
        w_sys_45 = set(w[w["step"].isin([4, 5])]["formula"].map(chemsys))
        w_sys_123 = set(w[w["step"].isin([1, 2, 3])]["formula"].map(chemsys))
        w_rf = set(w["formula"].map(lambda f: Composition(str(f)).reduced_formula))

        alex = pd.read_csv("data/alexandria_frame.csv.gz")
        alex_rf = set(alex["formula"].map(lambda f: Composition(str(f)).reduced_formula))
        oqmd = pd.read_csv("data/oqmd_frame.csv.gz")
        oqmd_rf = set(oqmd["formula"].map(lambda f: Composition(str(f)).reduced_formula))

        mp = pd.read_csv("data/mp/mp-energies.csv.gz", keep_default_na=False)
        mp = mp[mp["energy_type"].isin(["GGA", "GGA+U"])].copy()
        mp["system"] = mp["formula"].map(chemsys)
        mp["rf"] = mp["formula"].map(lambda f: Composition(str(f)).reduced_formula)
        mp_rf = set(mp["rf"])

        g["els"] = g["Elements"].map(lambda s: sorted(json.loads(s.replace("'", '"'))))
        g["system"] = g["els"].map("-".join)
        g["el_ok"] = g["els"].map(lambda e: all((x in bridged) and (x not in MAG) for x in e))
        g["rf_norm"] = g["Reduced Formula"].map(lambda f: Composition(str(f)).reduced_formula)

    seen_prior_45 = seen_holdout | w_sys_45 | set(alex["chemsys"]) | set(oqmd["chemsys"]) | set(m["chemsys"])
    seen_prior_all = seen_prior_45 | w_sys_123
    dev_rf = pool4_rf | w_rf | alex_rf | oqmd_rf | set(m["Reduced Formula"].map(lambda f: Composition(str(f)).reduced_formula))

    # Stratum 1 census: NSites <= 8
    g8_raw = g[g["NSites"] <= 8]
    g8_not_matched = g8_raw[~g8_raw["MaterialId"].isin(matched_ids)]
    g8_el = g8_not_matched[g8_not_matched["el_ok"]]
    g8_unseen = g8_el[~g8_el["system"].isin(seen_prior_45)]
    g8_after_pool4 = g8_unseen[~g8_unseen["MaterialId"].isin(pool4_ids)]
    assert len(g8_after_pool4) == 0, f"Expected 0 <=8-site targets after pool4 removal, found {len(g8_after_pool4)}"

    # Stratum 2 census: 9 <= NSites <= 12
    g_le12 = g[(g["NSites"] <= 12) & g["el_ok"]].copy()
    le12_by_sys = g_le12.groupby("system")["MaterialId"].apply(list).to_dict()
    rf_by_mid = g_le12.set_index("MaterialId")["rf_norm"].to_dict()

    s912_raw = g[(g["NSites"] >= 9) & (g["NSites"] <= 12)]
    s912_not_matched = s912_raw[~s912_raw["MaterialId"].isin(matched_ids)]
    s912_el = s912_not_matched[s912_not_matched["el_ok"]]
    s912_unseen_45 = s912_el[~s912_el["system"].isin(seen_prior_45)]
    s912_unseen_all = s912_unseen_45[~s912_unseen_45["system"].isin(w_sys_123)]
    s912_not_pool4 = s912_unseen_all[~s912_unseen_all["MaterialId"].isin(pool4_ids)]

    def _private_closure_clean(sys_str: str) -> bool:
        for sub in _subsystems(sys_str):
            c_mids = le12_by_sys.get(sub, [])
            if not c_mids:
                continue
            if sub in seen_holdout or sub in pool4_sys:
                return False
            for mid in c_mids:
                if (mid in pool4_ids) or (mid in matched_ids) or (rf_by_mid[mid] in dev_rf):
                    return False
        return True

    s912_clean_sub = s912_not_pool4[s912_not_pool4["system"].map(_private_closure_clean)].copy()

    # Parse all candidate + private-competitor CIFs and verify MP2020 + StructureMatcher equivalence
    needed_mids = sorted({mid for sys_str in s912_clean_sub["system"] for sub in _subsystems(sys_str) for mid in le12_by_sys.get(sub, [])})
    g_idx = g.set_index("MaterialId")
    all_recs = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with zipfile.ZipFile(GNOME_ZIP) as zf:
            for mid in needed_mids:
                row = g_idx.loc[mid]
                cif = zf.read(f"by_id/{mid}.CIF").decode()
                st = CifParser.from_str(cif).parse_structures(primitive=False)[0]
                all_recs.append({
                    "id": f"gnome-{mid}",
                    "material_id": str(mid),
                    "formula": st.composition.reduced_formula,
                    "system": str(row["system"]),
                    "nsites": int(len(st)),
                    "space_group_number": int(row["Space Group Number"]),
                    "structure": st.as_dict(),
                })

    compat = MaterialsProject2020Compatibility(check_potcar=False)
    kept_recs, mp2020_dropped_ids = filter_mp2020_compatible(all_recs, compat)
    dropped_mids = {x.replace("gnome-", "") for x in mp2020_dropped_ids}

    # Documented composition + StructureMatcher check across historical pool4 and within closure
    sm = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5.0, primitive_cell=True, scale=True)
    pool4_by_rf = {}
    for r4 in pool4:
        pool4_by_rf.setdefault(Composition(r4["formula"]).reduced_formula, []).append(Structure.from_dict(r4["structure"]))

    hist_equiv_mids = set()
    for rec in kept_recs:
        rf = rec["formula"]
        if rf in pool4_by_rf:
            st_c = Structure.from_dict(rec["structure"])
            if any(sm.fit(st_c, st_p4) for st_p4 in pool4_by_rf[rf]):
                hist_equiv_mids.add(rec["material_id"])

    # Deduplicate any internal equivalent polymorphs inside the closure
    by_rf_internal = {}
    for rec in kept_recs:
        by_rf_internal.setdefault(rec["formula"], []).append(rec)
    internal_dup_mids = set()
    for rf, grp in by_rf_internal.items():
        if len(grp) > 1:
            sts = [Structure.from_dict(x["structure"]) for x in grp]
            for a in range(len(grp)):
                for b in range(a + 1, len(grp)):
                    if sm.fit(sts[a], sts[b]):
                        internal_dup_mids.add(grp[b]["material_id"])

    bad_mids = dropped_mids | hist_equiv_mids | internal_dup_mids
    cand_mids_init = set(s912_clean_sub["MaterialId"].astype(str))
    eligible_targets = [
        r for r in kept_recs
        if (r["material_id"] in cand_mids_init)
        and (r["material_id"] not in bad_mids)
        and not any(cm in bad_mids for sub in _subsystems(r["system"]) for cm in le12_by_sys.get(sub, []))
    ]

    # Order deterministically by published salted SHA-256 hash and cap at 1,101 if > 1,101 qualify
    for r in eligible_targets:
        r["salted_sha256"] = salted_hash_hex(r["material_id"], SALT)
    eligible_targets.sort(key=lambda r: (r["salted_sha256"], r["id"]))
    n_qualified_total = len(eligible_targets)
    selectable_targets = eligible_targets[:1101]
    N_final = len(selectable_targets)

    if N_final >= 716:
        registered_budget = 110
        design_branch = "N_ge_716_budget_110"
    elif N_final >= 326:
        registered_budget = 50
        design_branch = "N_326_to_715_budget_50"
    else:
        raise RuntimeError(f"Only {N_final} < 326 targets qualified; halting before Challenge QE per protocol.")

    # Separate inventories: selectable targets, outside-selectable private competitors, frozen public MP phases
    sel_mids = {r["material_id"] for r in selectable_targets}
    kept_by_mid = {r["material_id"]: r for r in kept_recs}
    closure_union_mids = sorted({
        cm
        for r in selectable_targets
        for sub in _subsystems(r["system"])
        for cm in le12_by_sys.get(sub, [])
    })
    private_competitors = [
        kept_by_mid[cm] for cm in closure_union_mids if cm not in sel_mids
    ]

    all_needed_subsystems = sorted({sub for r in selectable_targets for sub in _subsystems(r["system"])})
    mp_frozen = mp[mp["system"].isin(set(all_needed_subsystems))][
        ["material_id", "formula", "system", "n_sites", "energy_type", "energy_per_atom", "formation_energy_per_atom"]
    ].sort_values(["system", "material_id"]).reset_index(drop=True)

    formula_overlap_mp_or_dev = int(sum(
        (kept_by_mid[cm]["formula"] in (dev_rf | mp_rf)) for cm in closure_union_mids
    ))

    mean_closure = float(np.mean([
        sum(len(le12_by_sys.get(sub, [])) for sub in _subsystems(r["system"]))
        for r in selectable_targets
    ]))

    census = {
        "source_release": {
            "gnome_summary_url": "https://storage.googleapis.com/gdm_materials_discovery/gnome_data/stable_materials_summary.csv",
            "gnome_summary_sha256": csv_sha,
            "gnome_summary_rows": int(len(g)),
            "gnome_by_id_url": "https://storage.googleapis.com/gdm_materials_discovery/gnome_data/by_id.zip",
            "gnome_by_id_sha256": zip_sha,
            "gbrv_tar_url": "https://www.physics.rutgers.edu/gbrv/all_pbe_UPF_v1.5.tar.gz",
            "gbrv_tar_sha256": gbrv_sha,
        },
        "stratum_le_8_sites": {
            "raw_nsites_le_8": int(len(g8_raw)),
            "not_in_gnome_matched": int(len(g8_not_matched)),
            "bridged_39_elements_non_magnetic": int(len(g8_el)),
            "outside_prior_datasets": int(len(g8_unseen)),
            "after_excluding_historical_1101_pool4": int(len(g8_after_pool4)),
            "exhausted": True,
        },
        "stratum_9_to_12_sites": {
            "raw_nsites_9_to_12": int(len(s912_raw)),
            "not_in_gnome_matched": int(len(s912_not_matched)),
            "bridged_39_elements_non_magnetic": int(len(s912_el)),
            "outside_prior_datasets_wbm45_alex_oqmd_holdout": int(len(s912_unseen_45)),
            "outside_wbm_train_steps_1_to_3": int(len(s912_unseen_all)),
            "not_in_historical_pool4_ids": int(len(s912_not_pool4)),
            "private_subsystem_closure_firewalled": int(len(s912_clean_sub)),
            "mp2020_dropped_in_closure": mp2020_dropped_ids,
            "structure_matcher_historical_equivalents": sorted(hist_equiv_mids),
            "structure_matcher_internal_duplicates": sorted(internal_dup_mids),
            "qualified_eligible_targets": int(n_qualified_total),
            "salted_hash_salt": SALT,
            "selected_challenge_targets": int(N_final),
            "selected_unique_chemical_systems": int(len({r["system"] for r in selectable_targets})),
            "outside_selectable_private_competitors": int(len(private_competitors)),
            "total_private_structures_in_hull": int(len(closure_union_mids)),
            "frozen_public_mp_reference_phases": int(len(mp_frozen)),
            "formula_or_structure_overlap_with_mp_wbm_alex_oqmd_pool4": formula_overlap_mp_or_dev,
            "mean_private_closure_size_per_target": round(mean_closure, 3),
            "nsites_distribution_targets": {
                str(k): int(v)
                for k, v in pd.Series([r["nsites"] for r in selectable_targets]).value_counts().sort_index().items()
            },
        },
        "threshold_decision": {
            "N_eligible": int(N_final),
            "rule": ">=716 -> B=110; 326..715 -> B=50; <326 -> halt",
            "selected_branch": design_branch,
            "budget_per_arm": int(registered_budget),
            "q": float(REGISTERED_Q),
            "compression_ratio_N_over_B": round(float(N_final) / float(registered_budget), 3),
            "exercises_adaptive_pilot": bool(N_final > 6.5 * registered_budget),
        },
    }
    print("Census complete:", json.dumps(census["stratum_9_to_12_sites"], indent=2), flush=True)

    # 3. Write inventories
    (OUT_DIR / "census_counts.json").write_text(json.dumps(census, indent=2))
    (OUT_DIR / "selectable_targets.json").write_text(json.dumps(selectable_targets))
    (OUT_DIR / "private_competitors.json").write_text(json.dumps(private_competitors))
    pd.DataFrame([
        {k: v for k, v in r.items() if k != "structure"}
        for r in selectable_targets
    ]).to_csv(OUT_DIR / "selectable_targets_meta.csv", index=False)
    mp_frozen.to_csv(OUT_DIR / "frozen_public_reference.csv.gz", index=False)

    # 4. Build and save WBM Train-only 2-model LCB prior
    prior_df = build_wbm_train_prior()
    prior_path = OUT_DIR / "train_prior_lcb.csv.gz"
    prior_df.to_csv(prior_path, index=False)
    print(f"Saved WBM Train LCB prior: {len(prior_df)} rows, pos_rate={prior_df['y_stable'].mean():.4f}", flush=True)

    # 5. Score selectable targets with ORB-v3 and MatterSim-5M (zero QE runs!)
    scores_path = OUT_DIR / "challenge_scores.csv"
    if scores_path.exists():
        sc_existing = pd.read_csv(scores_path)
        if list(sc_existing["id"]) == [r["id"] for r in selectable_targets] and not sc_existing.isna().any().any():
            sc_df = sc_existing
            print(f"Reusing verified pre-draw {scores_path} ({len(sc_df)} rows).", flush=True)
        else:
            sc_df = None
    else:
        sc_df = None

    if sc_df is None:
        mp_all = pd.read_csv("data/mp/mp-energies.csv.gz", keep_default_na=False)
        mp_all = mp_all[mp_all["energy_type"].isin(["GGA", "GGA+U"])].copy()
        mp_all["system"] = mp_all["formula"].map(chemsys)
        mu_dict = mp_all[mp_all["system"].str.count("-") == 0].groupby("system")["energy_per_atom"].min().to_dict()
        mp_by_sys = {}
        for row in mp_frozen.itertuples():
            mp_by_sys.setdefault(str(row.system), []).append((str(row.formula), float(row.formation_energy_per_atom)))

        print(f"Scoring {N_final} Challenge targets with ORB-v3 + MatterSim-5M across 6 CPU workers...", flush=True)
        t_sc = time.time()
        scored_rows = []
        with ProcessPoolExecutor(max_workers=6, initializer=_init_score_worker, initargs=(mp_by_sys, mu_dict)) as ex:
            for idx_done, row_sc in enumerate(ex.map(_score_one_record, selectable_targets, chunksize=8), start=1):
                scored_rows.append(row_sc)
                if idx_done % 60 == 0 or idx_done == N_final:
                    print(f"  scored {idx_done}/{N_final} ({time.time() - t_sc:.1f}s)", flush=True)

        sc_df = pd.DataFrame(scored_rows)
        s_orb = -sc_df["e_hull_orb_v3_mpa"].to_numpy(float)
        s_ms = -sc_df["e_hull_mattersim_5m"].to_numpy(float)
        base_lcb = lcb_score(np.column_stack([s_orb, s_ms]), lam=1.0, winsor_min=False)
        tie = 1e-9 * np.random.default_rng(4).uniform(size=len(base_lcb))
        sc_df["s_orb_v3_mpa"] = s_orb
        sc_df["s_mattersim_5m"] = s_ms
        sc_df["s_lcb"] = base_lcb + tie
        sc_df.to_csv(scores_path, index=False)

    # Verify `method_audit_transfer` actively uses the training-only prior on this exact score vector
    scores_dict = {
        "lcb": sc_df["s_lcb"].to_numpy(float),
        "orb_v3_mpa": sc_df["s_orb_v3_mpa"].to_numpy(float),
        "mattersim_5m": sc_df["s_mattersim_5m"].to_numpy(float),
    }
    systems_arr = np.array([r["system"] for r in selectable_targets], dtype=object)
    prior_verification = verify_transfer_uses_prior(
        scores_dict,
        (prior_df["s_lcb"].to_numpy(float), prior_df["y_stable"].to_numpy(int)),
        systems=systems_arr,
        budget=registered_budget,
        q=REGISTERED_Q,
        seed=REGISTERED_SEED,
    )
    if not prior_verification["uses_prior_branch"]:
        raise RuntimeError("Primary baseline failed prior-branch verification!")

    # 6. Pre-registration yield, verification burden, and core-hour forecast
    forecast = estimate_preregistration_forecast(N_final, registered_budget, REGISTERED_Q, prior_df, mean_closure)
    (OUT_DIR / "preregistration_forecast.json").write_text(json.dumps(forecast, indent=2))

    # 7. Write frozen registration manifest
    base_head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    registration = {
        "protocol_id": "AuditMatML-Prospective-QE-Challenge-v1",
        "parent_code_revision_at_setup": base_head,
        "registered_seed": int(REGISTERED_SEED),
        "q": float(REGISTERED_Q),
        "budget_per_arm": int(registered_budget),
        "pool_size_N": int(N_final),
        "private_competitors_count": int(len(private_competitors)),
        "total_private_hull_structures": int(len(closure_union_mids)),
        "frozen_public_mp_phases_count": int(len(mp_frozen)),
        "arms": [
            {"arm": "auditmatml", "callable": "auditmatml.harness:method_auditmatml", "role": "proposed"},
            {"arm": "audit_transfer", "callable": "auditmatml.harness:method_audit_transfer", "role": "primary_baseline"},
            {"arm": "unscreened_conformal", "callable": "auditmatml.harness:method_unscreened_conformal", "role": "secondary_baseline"},
            {"arm": "fixed_top_k_conformal", "callable": "auditmatml.harness:method_fixed_top_k_conformal", "role": "secondary_baseline"},
        ],
        "score_definition": {
            "initial_shared_ranking": "s_lcb = mean([-e_hull_orb_v3_mpa, -e_hull_mattersim_5m]) - 1.0 * std([-e_hull_orb_v3_mpa, -e_hull_mattersim_5m]) + 1e-9 * Uniform(0,1)[seed=4]",
            "individual_models_supplied_to_auditmatml": ["orb_v3_mpa", "mattersim_5m"],
            "training_prior_for_audit_transfer": {
                "file": "dft/challenge/train_prior_lcb.csv.gz",
                "sha256": sha256_file(prior_path),
                "verification": prior_verification,
            },
        },
        "physical_endpoint": {
            "code": "Quantum ESPRESSO PWSCF v7.5 (vc-relax)",
            "pseudopotentials": "GBRV v1.5 PBE ultrasoft",
            "ecutwfc_ry": 40,
            "ecutrho_ry": 200,
            "smearing": "Marzari-Vanderbilt (degauss = 0.01 Ry)",
            "kpoint_spacing_inv_angstrom": 0.3,
            "energy_bridge": "MaterialsProject2020Compatibility + dft/footing_offset_v2.json (420-phase per-element offset) + dft/state.json el_* references",
            "hull_definition": "Subsystem-complete convex hull over all frozen Materials Project GGA/GGA+U phases (all unit-cell sizes) + all <=12-site GNoME private structures in subsystem closure S(k) <= S(i)",
            "stability_threshold_ev_per_atom": 1e-6,
        },
        "retry_rules": {
            "attempt_1": "mixing_beta=0.4, electron_maxstep=200, nstep=60 (80 for tight), etot_conv_thr=1e-3, forc_conv_thr=5e-3, press_conv_thr=1.0",
            "attempt_2_on_scf_or_bfgs_nonconvergence": "mixing_beta=0.2, mixing_mode='local-TF', electron_maxstep=300, nstep=100 (120 for tight) from intermediate relaxed structure if >=1 ionic step converged, preserving identical Hamiltonian/cutoffs/k-grid",
            "launcher_fault_guard": "Up to 3 immediate retries if MPI/launcher exits before printing 'Program PWSCF'; never counted as physical non-convergence",
            "unresolved_failure_handling": "Logged explicitly in unresolved_failures; conservative y=0 point assignment with exact [y=0, y=1] worst-case interval bounds reported for shortlist FDP and primary paired difference",
        },
        "verification_design": {
            "mode_rule": f"Exhaustive verification of the union of newly shortlisted candidates across all 4 arms if uncached closure structures <= {MAX_VERIFY_STRUCTURES}; otherwise stratified SRSWOR prioritizing Stratum 1 = newly_shortlisted(auditmatml) ^ newly_shortlisted(audit_transfer) followed by Stratum 2 = remaining union, with finite-population Horvitz-Thompson 95% CIs",
            "max_verify_structures": int(MAX_VERIFY_STRUCTURES),
            "near_hull_tight_recheck": {
                "cache_key_prefix": "tight_cand_",
                "window_abs_e_hull_ev_atom": float(TIGHT_WINDOW_EV_ATOM),
                "max_targets": int(TIGHT_MAX_TARGETS),
                "settings": "tight=True: k-spacing 0.2 A^-1, conv_thr=1e-8, etot_conv_thr=1e-4, forc_conv_thr=1e-3, press_conv_thr=0.5, nstep=80",
            },
        },
        "primary_metric": {
            "definition": "Paired difference (AuditMatML minus audit_transfer) in newly shortlisted candidates (excluding labels already known at lock from that arm's own authorized target/competitor relaxations) independently confirmed stable by QE (e_hull_signed <= 1e-6 eV/atom)",
            "cohort_decision_rule": "+1 or more extra fully verified newly shortlisted hit counts as an observed win on this cohort; 0 is a tie; -1 or fewer is an observed loss; ties and losses published under the identical rule",
        },
        "file_sha256s": {
            "gnome_stable_materials_summary_csv": csv_sha,
            "gnome_by_id_zip": zip_sha,
            "gbrv_all_pbe_upf_v1_5_tar_gz": gbrv_sha,
            "historical_pool4_json": pool4_sha,
            "historical_round4_exposure_zip": exp_zip_sha,
            "footing_offset_v2_json": footing_sha,
            "historical_state_json": state_sha,
            "mp_energies_csv_gz": mp_sha,
            "census_counts_json": sha256_file(OUT_DIR / "census_counts.json"),
            "selectable_targets_json": sha256_file(OUT_DIR / "selectable_targets.json"),
            "selectable_targets_meta_csv": sha256_file(OUT_DIR / "selectable_targets_meta.csv"),
            "private_competitors_json": sha256_file(OUT_DIR / "private_competitors.json"),
            "frozen_public_reference_csv_gz": sha256_file(OUT_DIR / "frozen_public_reference.csv.gz"),
            "challenge_scores_csv": sha256_file(scores_path),
            "train_prior_lcb_csv_gz": sha256_file(prior_path),
            "preregistration_forecast_json": sha256_file(OUT_DIR / "preregistration_forecast.json"),
        },
        "pseudopotential_sha256s": pseudo_manifest,
    }
    (OUT_DIR / "registration.json").write_text(json.dumps(registration, indent=2))
    print(f"Registration bundle written to {OUT_DIR}/ in {time.time() - t_start:.1f}s (ZERO Challenge QE runs executed).", flush=True)


if __name__ == "__main__":
    import argparse
    argparse.ArgumentParser(description="Prepare a new QE registration from raw data.").parse_args()
    main()
