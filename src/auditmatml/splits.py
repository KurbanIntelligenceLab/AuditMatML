"""Cluster-disjoint benchmark splits, QE holdout firewall, and Croissant/leakage manifests.

Implements `AuditBench` v3 around a single benchmark question:
  "For a given model and verification budget, how many discoveries can you trust,
   and does that hold on data the model has not seen?"

Architecture:
  - 4 Core Tracks (`is_core_track=True`):
      1. `crystal_stability`: `WBM` (expanded to 26 models including `voronoi_rf`) +
         `Alexandria`, `OQMD`, and `GNoME` transfer pools with a locked `Test` set.
      2. `adsorption_search`: `OC20-Dense` (`953` adsorbate-surface systems as the
         statistical unit, OC20 potentials, disjoint `mpid` & OOD `adsorbate` clusters,
         and measured VASP SCF costs).
      3. `mof_escalation`: `QMOF` (`10,810` `HSE06`-labelled MOFs partitioned whole-topology,
         multimodal `PMTransformer` & `MOFTransformer` + `Train`-only ML heads, and
         `PBE -> HSE06` fidelity escalation at unified `<= 2.5 eV` and `>= 4.0 eV` cutoffs).
      4. `molecular_screening`: `QMugs` (`508,877` scaffold- and size-disjoint drug-like
         ChEMBL molecules encoded with a versioned RDKit pipeline, `Train`-only 2D and
         `xTB -> DFT` delta-learning models, and `GFN2-xTB -> DFT` fidelity escalation).
  - 2 Extensions (`is_core_track=False`, kept outside core headline claims):
      1. `mf_pcba`: 12 doubly-measured `(SD, DR)` evaluation bioassays with global
         RDKit Murcko scaffold IDs and unconditional `Train` / cross-tier scaffold removal.
      2. `proteingym`: `DMS_binarization_method == "manual"` functional/stability assays
         partitioned whole-UniProt + 5-mer sequence homology cluster.
  - Prospective Hidden Endpoint (`Blind-QE`):
      Two-part whole-system split (`Blind-QE-Dev` public leaderboard and
      `Blind-QE-Challenge` held-back) of `dft/pool4.json` with SHA-256 commitments.
"""

from dataclasses import asdict, dataclass
import glob
import hashlib
import json
import os
import re
import zipfile

import numpy as np
import pandas as pd

from .benchmark import STRONG_MODELS, load_wbm_pool
from .designs import lcb_score
from .footing import gnome_bridged_score


@dataclass(frozen=True)
class PoolRule:
    """Minimum statistical resolution and default audit budget for a track."""

    min_pool_size: int
    min_positives: int
    default_budget: int
    unit_name: str


POOL_RULES = {
    "crystal_stability": PoolRule(2000, 30, 100, "chemical_system"),
    "adsorption_search": PoolRule(75, 15, 25, "adsorbate_surface_system"),
    "mof_escalation": PoolRule(2000, 30, 100, "reticular_topology"),
    "molecular_screening": PoolRule(2000, 30, 100, "murcko_scaffold"),
    "mf_pcba": PoolRule(1000, 25, 100, "murcko_scaffold"),
    "proteingym": PoolRule(1500, 30, 100, "protein_homology_cluster"),
}

CORE_DOMAINS = (
    "crystal_stability",
    "adsorption_search",
    "mof_escalation",
    "molecular_screening",
)
EXTENSION_DOMAINS = ("mf_pcba", "proteingym")

MIN_BENCHMARK_POOL_SIZE = 2000
MIN_BENCHMARK_POSITIVES = 30

# 26 WBM models: 17 MPtrj-Strict (including classical `voronoi_rf` domain baseline) + 9 Open-Foundation
MPTRJ_ORIG_9 = (
    "megnet",
    "alignn",
    "m3gnet",
    "chgnet",
    "mace_mp_0",
    "sevennet_0",
    "dpa3_v2_mptrj",
    "eqv2_s_dens_mp",
    "esen_30m_mp",
)
MPTRJ_EXTRA_8 = (
    "voronoi_rf",
    "cgcnn",
    "wrenformer",
    "grace_2l_mptrj",
    "orb_v2_mptrj",
    "sevennet_l3i5",
    "nequix_mp_1",
    "allegro_mp_l",
)
MPTRJ_STRICT_MODELS = MPTRJ_ORIG_9 + MPTRJ_EXTRA_8
MPTRJ_TOP5_MODELS = (
    "esen_30m_mp",
    "eqv2_s_dens_mp",
    "orb_v2_mptrj",
    "grace_2l_mptrj",
    "sevennet_l3i5",
)

OPEN_ORIG_4 = (
    "orb_v3",
    "esen_30m_oam",
    "grace_2l_oam",
    "mattersim_v1_5m",
)
OPEN_EXTRA_5 = (
    "mace_mpa_0",
    "sevennet_mf_ompa",
    "allegro_oam_l",
    "pet_oam_xl",
    "tace_oam_l",
)
OPEN_FOUNDATION_MODELS = OPEN_ORIG_4 + OPEN_EXTRA_5
OPEN_TOP5_MODELS = (
    "esen_30m_oam",
    "orb_v3",
    "sevennet_mf_ompa",
    "pet_oam_xl",
    "tace_oam_l",
)
ALL_26_WBM_MODELS = MPTRJ_STRICT_MODELS + OPEN_FOUNDATION_MODELS
NEW_13_WBM_MODELS = frozenset(MPTRJ_EXTRA_8 + OPEN_EXTRA_5)

VAL_OOD_ELEMENTS = frozenset(("Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu"))
HEAVY_5F6P_ELEMENTS = frozenset(("Ac", "Th", "Pa", "U", "Np", "Pu", "Tl", "Pb", "Bi", "Hg", "Au", "Pt"))
ANION_SCAFFOLD_IGNORE = frozenset(("O", "F", "Cl", "Br", "I", "H", "N", "S", "Se"))

VIRAL_TAXA = frozenset((
    "9HIV1", "9INFA", "SARS2", "ZIKV", "LAMBD", "CVB3", "BPP22",
    "FD", "AAV2", "BP434", "BPMU", "BPT7", "DEN26", "ENVZ", "HV1B9",
    "HV1BR", "HV1H2", "HV1N5", "I33A0", "I34A1", "I68A0", "I75A8",
    "I82A8", "Lassa", "MERS1", "OMV", "P22", "PHI29", "POLG", "RABV",
    "rotav", "RUBV", "SIVM", "SV40", "TMV", "VSV",
))

PROTEIN_FAMILY_ALIASES = {
    "BLAT": "FAMILY_BETA_LACTAMASE",
    "AMPC": "FAMILY_BETA_LACTAMASE",
    "KPC2": "FAMILY_BETA_LACTAMASE",
    "NDM1": "FAMILY_BETA_LACTAMASE",
    "OXA48": "FAMILY_BETA_LACTAMASE",
    "PSE1": "FAMILY_BETA_LACTAMASE",
    "VIM2": "FAMILY_BETA_LACTAMASE",
    "DYR": "FAMILY_DHFR",
    "DFRA": "FAMILY_DHFR",
    "GFP": "FAMILY_GFP",
    "AMIE": "FAMILY_AMIDASE",
    "HIS7": "FAMILY_HIS7",
    "HSP82": "FAMILY_HSP90",
    "HS90A": "FAMILY_HSP90",
    "RASH": "FAMILY_RAS",
    "KRAS": "FAMILY_RAS",
    "NRAS": "FAMILY_RAS",
    "P53": "FAMILY_TP53",
    "TP53": "FAMILY_TP53",
    "A4": "FAMILY_APP",
    "APP": "FAMILY_APP",
    "SYUA": "FAMILY_SNCA",
    "SNCA": "FAMILY_SNCA",
    "UBC9": "FAMILY_UBE2I",
    "UBE2I": "FAMILY_UBE2I",
    "RL40A": "FAMILY_UBIQUITIN",
    "UBIQ": "FAMILY_UBIQUITIN",
}


@dataclass(frozen=True)
class LeakageCard:
    """Leakage, shift-scope, and exposure provenance card (Kapoor & Narayanan, Patterns 2023)."""

    pool_id: str
    domain: str
    tier: str  # "Train", "Val-ID", "Val-OOD", "Test-ID", "Test-OOD", "Blind-QE-Dev", "Blind-QE-Challenge", "Blind-QE-Challenge-v2", or "Blind-QE"
    split_unit: str
    ood_shift_axis: str
    predictor_track: str
    pretraining_overlap: str
    target_labels_pre_draw: int
    uses_source_labels: bool
    qe_holdout_firewalled: bool
    exposure: str  # procedure exposure: "prospective_preregistered_single_run", "historical_partial_exposure_ineligible", "locked_retrospective", "locked_single_run", or "tuned_on"
    is_hidden: bool = False
    is_core_track: bool = True
    shift_scope: str = "in_domain"  # "in_domain", "model_side", or "procedure_side"
    model_training_provenance: str = ""
    model_exposure: str = "untouched_by_model"

    def to_dict(self):
        return asdict(self)


@dataclass
class BenchmarkPool:
    """A single benchmark pool with scores, labels, global cluster IDs, and leakage card."""

    pool_id: str
    domain: str
    tier: str
    scores: dict
    primary_predictor: str
    lcb_predictor: str | None
    y: np.ndarray
    y_final: np.ndarray | None
    systems: np.ndarray | None
    cluster_ids: np.ndarray
    subsystem_closure: bool
    leakage: LeakageCard
    paid_scores: dict | None = None
    system_complete_cost: bool = False
    cheap_f1: np.ndarray | None = None
    cheap_sigma: float | None = None
    initial_s0: np.ndarray | None = None
    domain_baseline: str | None = None
    default_budget: int = 100
    ml_metrics: dict | None = None
    ml_metric_name: str = "AUROC"
    compute_meta: dict | None = None


def _stable_bucket(key: str, mod: int = 1000) -> int:
    return int(hashlib.sha256(str(key).encode("utf-8")).hexdigest()[:12], 16) % mod


def qe_holdout_systems(data_dir="data", dft_dir="dft") -> set[str]:
    """Union of all held-out QE chemical systems across `dft_holdout.csv` and `pool4*.json`."""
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


def crystal_cation_cluster(chemsys_str: str) -> str:
    """Cluster chemical systems by their non-anion cation framework."""
    els = sorted(set(str(chemsys_str).split("-")))
    cations = [e for e in els if e not in ANION_SCAFFOLD_IGNORE]
    if cations:
        return "CAT:" + "-".join(cations)
    return "SYS:" + "-".join(els)


def assign_clusters_to_tiers(cluster_keys, weights=(0.20, 0.40, 0.40), tier_names=("Train", "Val-ID", "Test-ID")):
    """Deterministic whole-cluster assignment preserving cluster integrity."""
    uniq = sorted(set(str(k) for k in cluster_keys))
    cut1 = int(round(weights[0] * 1000))
    cut2 = int(round((weights[0] + weights[1]) * 1000))
    mapping = {}
    for ck in uniq:
        b = _stable_bucket(ck, 1000)
        if b < cut1:
            mapping[ck] = tier_names[0]
        elif b < cut2:
            mapping[ck] = tier_names[1]
        else:
            mapping[ck] = tier_names[2]
    return mapping


def _iqr_norm(v):
    v = np.asarray(v, float)
    fin = v[np.isfinite(v)]
    if len(fin) == 0:
        return np.zeros_like(v)
    med = np.median(fin)
    iqr = np.percentile(fin, 75) - np.percentile(fin, 25)
    scale = iqr if iqr > 1e-9 else (np.std(fin) + 1e-9)
    out = (v - med) / scale
    return np.where(np.isfinite(out), out, np.nanmin(out) - 1.0)


def parse_protein_assay_meta(assay_name: str):
    """Extract `(family_cluster, gene_symbol, taxon, is_viral_or_denovo)` from a ProteinGym assay ID."""
    clean = assay_name.removeprefix("protein_")
    for suf in ("_esm650", "_esm", "_indels"):
        if clean.endswith(suf):
            clean = clean[: -len(suf)]
    if "Tsuboyama_2023" in clean:
        return "FAMILY_TSUBOYAMA_DENOVO", "DENOVO", "DENOVO", True
    parts = clean.split("_")
    gene_raw = parts[0].upper()
    taxon = parts[1].upper() if len(parts) > 1 else "UNK"
    root = re.sub(r"[0-9]+$", "", gene_raw) if len(gene_raw) >= 4 else gene_raw
    fam = PROTEIN_FAMILY_ALIASES.get(gene_raw) or PROTEIN_FAMILY_ALIASES.get(root) or f"PROT_{gene_raw}"
    is_viral = (taxon in VIRAL_TAXA) or any(v in taxon for v in ("HIV", "INF", "SARS", "VIR", "PHAGE", "AAV"))
    return fam, gene_raw, taxon, is_viral


def sequence_kmer_clusters(sequences: list[str], k: int = 5, jaccard_threshold: float = 0.08) -> np.ndarray:
    """Union-Find connected components on amino-acid k-mer Jaccard similarity."""
    n = len(sequences)
    if n == 0:
        return np.zeros(0, dtype=int)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    kmer_sets = []
    inv = {}
    for idx, seq in enumerate(sequences):
        s = str(seq).strip().upper()
        ks = {s[i : i + k] for i in range(0, max(0, len(s) - k + 1), 2)} if len(s) >= k else {s}
        kmer_sets.append(ks)
        for km in ks:
            inv.setdefault(km, []).append(idx)

    pair_hits = {}
    for idxs in inv.values():
        if len(idxs) > 250:
            continue
        for i_pos in range(len(idxs)):
            u = idxs[i_pos]
            for j_pos in range(i_pos + 1, len(idxs)):
                v = idxs[j_pos]
                pair = (u, v) if u < v else (v, u)
                pair_hits[pair] = pair_hits.get(pair, 0) + 1

    for (u, v), inter in pair_hits.items():
        denom = len(kmer_sets[u]) + len(kmer_sets[v]) - inter
        if denom > 0 and (inter / denom) >= jaccard_threshold:
            union(u, v)

    return np.array([find(i) for i in range(n)], dtype=int)


def verify_zero_cluster_leakage(pools: list[BenchmarkPool], global_across_domains: bool = False) -> dict:
    """Verify whole-cluster disjointness across tiers within every domain (and optionally globally)."""
    by_domain_tier = {}
    global_tier = {}
    for p in pools:
        if p.tier.startswith("Blind-QE"):
            continue
        c_set = set(map(str, p.cluster_ids))
        by_domain_tier.setdefault(p.domain, {}).setdefault(p.tier, set()).update(c_set)
        if global_across_domains:
            global_tier.setdefault(p.tier, set()).update(c_set)

    overlaps = {}
    for dom, tier_map in by_domain_tier.items():
        tiers = sorted(tier_map)
        for i in range(len(tiers)):
            for j in range(i + 1, len(tiers)):
                t1, t2 = tiers[i], tiers[j]
                inter = tier_map[t1] & tier_map[t2]
                if inter:
                    overlaps[f"{dom}:{t1}&{t2}"] = len(inter)
    if global_across_domains:
        tiers = sorted(global_tier)
        for i in range(len(tiers)):
            for j in range(i + 1, len(tiers)):
                t1, t2 = tiers[i], tiers[j]
                inter = global_tier[t1] & global_tier[t2]
                if inter:
                    overlaps[f"GLOBAL:{t1}&{t2}"] = len(inter)
    return overlaps


def verify_benchmark_invariants(
    pools: list[BenchmarkPool],
    min_pool_size: int | None = None,
    min_positives: int | None = None,
) -> None:
    """Enforce zero cluster leakage, track-specific size/positive floors, exposure rules, and non-hidden public splits."""
    overlaps = verify_zero_cluster_leakage(pools, global_across_domains=True)
    if overlaps:
        raise RuntimeError(f"Cluster leakage detected across tiers: {overlaps}")
    for p in pools:
        if p.tier.startswith("Blind-QE"):
            continue
        rule = POOL_RULES.get(p.domain, PoolRule(MIN_BENCHMARK_POOL_SIZE, MIN_BENCHMARK_POSITIVES, 100, "cluster"))
        req_n = rule.min_pool_size if min_pool_size is None else min_pool_size
        req_pos = rule.min_positives if min_positives is None else min_positives
        if len(p.y) < req_n:
            raise RuntimeError(f"Pool '{p.pool_id}' ({p.domain}) violates N >= {req_n}: N={len(p.y)}")
        if int(p.y.sum()) < req_pos:
            raise RuntimeError(f"Pool '{p.pool_id}' ({p.domain}) violates n_positives >= {req_pos}: pos={int(p.y.sum())}")
        if p.tier.startswith("Test") and p.leakage.exposure == "tuned_on":
            raise RuntimeError(f"Test pool '{p.pool_id}' has exposure='tuned_on'; Test must contain locked/untouched pools only.")
        if p.leakage.is_hidden:
            raise RuntimeError(f"Public pool '{p.pool_id}' marked hidden; only Blind-QE may be hidden.")
        if p.leakage.shift_scope not in ("in_domain", "model_side", "procedure_side"):
            raise RuntimeError(f"Invalid shift_scope='{p.leakage.shift_scope}' on pool '{p.pool_id}'.")


# ---------------------------------------------------------------------------
# Core Track 1: Crystal Stability (`crystal_stability`)
#   26 WBM models (17 MPtrj-Strict incl. `voronoi_rf` + 9 Open-Foundation) +
#   Alexandria (`Val-OOD`), OQMD (`Test-OOD`), and GNoME-HeldOut (`Test-OOD`),
#   with global `CHEMSYS:<...>` disjointness across all 5 tiers.
# ---------------------------------------------------------------------------

def build_crystal_stability_splits(data_dir="data", scaling_dir="results/scaling", dft_dir="dft") -> tuple[list[BenchmarkPool], dict]:
    hold = qe_holdout_systems(data_dir=data_dir, dft_dir=dft_dir)
    pools = []

    w_all = pd.read_csv(os.path.join(data_dir, "wbm_frame_slim.csv.gz"))
    uniq_formulas = w_all["formula"].dropna().astype(str).unique()
    f_to_sys = {f: "-".join(sorted(set(re.findall(r"[A-Z][a-z]?", f)))) for f in uniq_formulas}
    w_all["chemsys"] = w_all["formula"].map(f_to_sys)
    w_all = w_all[~w_all["chemsys"].isin(hold)].copy()

    scores_late, y_late, yf_late, sys_late, ids_late = load_wbm_pool(data_dir, subsystem_closure=True)
    # Merge the 13 extra WBM models (`voronoi_rf`, `cgcnn`, `wrenformer`, ..., `tace_oam_l`)
    extra_path = os.path.join(data_dir, "wbm_extra_predhull_scores.csv.gz")
    if os.path.exists(extra_path):
        ph_ex = pd.read_csv(extra_path, index_col=0)
        for col in ph_ex.columns:
            m_name = col.removeprefix("e_predhull_")
            s_col = ph_ex.reindex(ids_late)[col]
            fill_v = float(s_col.max()) if s_col.notna().any() else 1.0
            scores_late[m_name] = -s_col.fillna(fill_v).to_numpy(float)

    h_df = pd.read_csv(os.path.join(data_dir, "wbm_hulls.csv.gz"), index_col=0)
    ehull_true_all = np.maximum(h_df.loc[ids_late, "e_hull_mp_plus_all"].to_numpy(float), 0.0)

    keep_late = ~pd.Series(sys_late).isin(hold).to_numpy()
    scores_late = {k: v[keep_late] for k, v in scores_late.items()}
    y_late = y_late[keep_late]
    yf_late = yf_late[keep_late]
    sys_late = sys_late[keep_late]
    ehull_true_all = ehull_true_all[keep_late]

    avail_mptrj = [m for m in MPTRJ_STRICT_MODELS if m in scores_late]
    avail_top5_mp = [m for m in MPTRJ_TOP5_MODELS if m in scores_late] or avail_mptrj[:5]
    mptrj_mat = np.column_stack([_iqr_norm(scores_late[m]) for m in avail_top5_mp])
    scores_late["ensemble_mptrj"] = mptrj_mat.mean(axis=1)
    scores_late["ensemble_mptrj_lcb"] = lcb_score(mptrj_mat, lam=1.0, winsor_min=True)

    avail_top5_op = [m for m in OPEN_TOP5_MODELS if m in scores_late] or list(STRONG_MODELS)
    open_mat = np.column_stack([_iqr_norm(scores_late[m]) for m in avail_top5_op])
    scores_late["ensemble_open"] = open_mat.mean(axis=1)
    scores_late["ensemble_open_lcb"] = lcb_score(open_mat, lam=1.0, winsor_min=True)

    # Load external transfer crystal catalogs first so global `CHEMSYS:` tier ownership is 100% disjoint!
    d_alex = pd.read_csv(os.path.join(data_dir, "alexandria_frame.csv.gz"))
    d_alex = d_alex[~d_alex["chemsys"].isin(hold)].reset_index(drop=True)
    d_oqmd = pd.read_csv(os.path.join(data_dir, "oqmd_frame.csv.gz"))
    d_oqmd = d_oqmd[~d_oqmd["chemsys"].isin(hold)].reset_index(drop=True)
    gm = pd.read_csv(os.path.join(scaling_dir, "gnome_matched.csv.gz"))
    gm = gm[(gm["Is Train"] == False) & (~gm["chemsys"].isin(hold))].reset_index(drop=True)

    els_late = [set(str(s).split("-")) for s in sys_late]
    has_5f6p = np.array([bool(es & HEAVY_5F6P_ELEMENTS) for es in els_late], dtype=bool)
    has_4f = (~has_5f6p) & np.array([bool(es & VAL_OOD_ELEMENTS) for es in els_late], dtype=bool)

    test_ood_ext_sys = set(d_oqmd["chemsys"].astype(str)) | set(gm["chemsys"].astype(str))
    test_ood_all_sys = test_ood_ext_sys | set(sys_late[has_5f6p])
    # Filter Alexandria out of ALL Test-OOD chemical systems so Val-OOD & Test-OOD share zero chemical systems
    d_alex = d_alex[~d_alex["chemsys"].isin(test_ood_all_sys)].reset_index(drop=True)
    val_ood_ext_sys = set(d_alex["chemsys"].astype(str))
    val_ood_all_sys = (val_ood_ext_sys | set(sys_late[has_4f])) - test_ood_all_sys

    is_wbm_test_ood = has_5f6p & (~pd.Series(sys_late).isin(val_ood_all_sys).to_numpy())
    is_wbm_val_ood = has_4f & (~pd.Series(sys_late).isin(test_ood_all_sys).to_numpy())
    is_wbm_id = (~pd.Series(sys_late).isin(test_ood_all_sys | val_ood_all_sys).to_numpy())

    cat_late = np.array([crystal_cation_cluster(s) for s in sys_late])
    els_early_df = w_all[
        w_all["step"].isin([1, 2, 3]) & (~w_all["chemsys"].isin(test_ood_all_sys | val_ood_all_sys))
    ].dropna(
        subset=["e_above_hull_mp2020_corrected_ppd_mp", "each_pred_chgnet", "each_pred_mace_mp_0", "each_pred_sevennet_0"]
    ).copy()
    els_early_sets = [set(str(s).split("-")) for s in els_early_df["chemsys"]]
    early_id_mask = np.array(
        [not (es & VAL_OOD_ELEMENTS) and not (es & HEAVY_5F6P_ELEMENTS) for es in els_early_sets],
        dtype=bool,
    )
    els_early_df = els_early_df[early_id_mask].copy()
    els_early_df["cluster"] = els_early_df["chemsys"].map(crystal_cation_cluster)

    all_wbm_id_cats = sorted(set(cat_late[is_wbm_id]) | set(els_early_df["cluster"]))
    wbm_id_map = assign_clusters_to_tiers(
        all_wbm_id_cats,
        weights=(0.20, 0.40, 0.40),
        tier_names=("Train", "Val-ID", "Test-ID"),
    )

    train_early = els_early_df[els_early_df["cluster"].map(wbm_id_map) == "Train"]
    mptrj3_tr = -train_early[["each_pred_chgnet", "each_pred_mace_mp_0", "each_pred_sevennet_0"]].to_numpy(float)
    s_src_mptrj = mptrj3_tr.mean(axis=1)
    s_src_mptrj_lcb = lcb_score(mptrj3_tr, lam=1.0, winsor_min=False)
    s_src_open = -train_early["each_pred_ensemble_strong"].to_numpy(float)
    y_src_wbm = (train_early["e_above_hull_mp2020_corrected_ppd_mp"].to_numpy(float) <= 1e-6).astype(int)
    source_priors = {
        "crystals_mptrj": (s_src_mptrj, y_src_wbm),
        "crystals_open": (s_src_open, y_src_wbm),
        "crystals_mptrj_lcb": (s_src_mptrj_lcb, y_src_wbm),
        "crystals_open_lcb": (s_src_open, y_src_wbm),
    }

    late_id_tier = np.array([wbm_id_map.get(c, "Val-ID") for c in cat_late])
    wbm_slices = (
        ("wbm_val_id", "Val-ID", is_wbm_id & (late_id_tier == "Val-ID"), "none (in-domain cation frameworks)", "in_domain", "tuned_on"),
        ("wbm_val_ood_4f", "Val-OOD", is_wbm_val_ood, "4f heavy-lanthanide chemistry subpopulation", "procedure_side", "tuned_on"),
        ("wbm_test_id", "Test-ID", is_wbm_id & (late_id_tier == "Test-ID"), "none (locked held-out cation frameworks)", "in_domain", "locked_retrospective"),
        ("wbm_test_ood_5f6p", "Test-OOD", is_wbm_test_ood, "5f actinide & relativistic 6p/5d chemistry subpopulation", "procedure_side", "locked_retrospective"),
    )
    for base_pid, tier, mask, shift_desc, sh_scope, proc_exp in wbm_slices:
        c_ids = np.array(["CHEMSYS:" + str(s) for s in sys_late[mask]], dtype=object)
        eh_sub = ehull_true_all[mask]

        # MPtrj-Strict pool (17 models including classical `voronoi_rf` baseline)
        sc_mp = {m: scores_late[m][mask] for m in avail_mptrj}
        sc_mp["ensemble_mptrj"] = scores_late["ensemble_mptrj"][mask]
        sc_mp["ensemble_mptrj_lcb"] = scores_late["ensemble_mptrj_lcb"][mask]
        mae_mp = {
            m: float(np.abs(np.maximum(-scores_late[m][mask], 0.0) - eh_sub).mean())
            for m in avail_mptrj
        }
        pid_mp = f"{base_pid}_mptrj"
        pools.append(BenchmarkPool(
            pool_id=pid_mp,
            domain="crystal_stability",
            tier=tier,
            scores=sc_mp,
            primary_predictor="ensemble_mptrj",
            lcb_predictor="ensemble_mptrj_lcb",
            y=y_late[mask],
            y_final=yf_late[mask],
            systems=sys_late[mask],
            cluster_ids=c_ids,
            subsystem_closure=True,
            system_complete_cost=True,
            domain_baseline="voronoi_rf" if "voronoi_rf" in sc_mp else "megnet",
            default_budget=100,
            ml_metrics=mae_mp,
            ml_metric_name="E_hull_MAE_eV_atom",
            leakage=LeakageCard(
                pool_id=pid_mp,
                domain="crystal_stability",
                tier=tier,
                split_unit="chemical_system_and_cation_framework",
                ood_shift_axis=shift_desc,
                predictor_track="MPtrj-Strict (17 models)",
                pretraining_overlap="none (Materials Project 2022 / MPtrj only)",
                target_labels_pre_draw=0,
                uses_source_labels=False,
                qe_holdout_firewalled=True,
                exposure=proc_exp,
                is_core_track=True,
                shift_scope=sh_scope,
                model_training_provenance="Documented MP 2022 / MPtrj trajectories (zero WBM/Alexandria/OQMD labels)",
                model_exposure="untouched_by_model_mptrj_strict",
            ),
        ))

        # Full 26-model pool (17 MPtrj-Strict + 9 Open-Foundation)
        sc_all = {m: scores_late[m][mask] for m in ALL_26_WBM_MODELS if m in scores_late}
        sc_all["ensemble_mptrj"] = scores_late["ensemble_mptrj"][mask]
        sc_all["ensemble_mptrj_lcb"] = scores_late["ensemble_mptrj_lcb"][mask]
        sc_all["ensemble_open"] = scores_late["ensemble_open"][mask]
        sc_all["ensemble_open_lcb"] = scores_late["ensemble_open_lcb"][mask]
        mae_all = {
            m: float(np.abs(np.maximum(-scores_late[m][mask], 0.0) - eh_sub).mean())
            for m in ALL_26_WBM_MODELS
            if m in scores_late
        }
        pid_op = f"{base_pid}_open"
        pools.append(BenchmarkPool(
            pool_id=pid_op,
            domain="crystal_stability",
            tier=tier,
            scores=sc_all,
            primary_predictor="ensemble_open",
            lcb_predictor="ensemble_open_lcb",
            y=y_late[mask],
            y_final=yf_late[mask],
            systems=sys_late[mask],
            cluster_ids=c_ids,
            subsystem_closure=True,
            system_complete_cost=True,
            domain_baseline="voronoi_rf" if "voronoi_rf" in sc_all else "megnet",
            default_budget=100,
            ml_metrics=mae_all,
            ml_metric_name="E_hull_MAE_eV_atom",
            leakage=LeakageCard(
                pool_id=pid_op,
                domain="crystal_stability",
                tier=tier,
                split_unit="chemical_system_and_cation_framework",
                ood_shift_axis=shift_desc,
                predictor_track="All-26-WBM (17 MPtrj + 9 Open)",
                pretraining_overlap="open_models_trained_on_mptrj_omat24_salex",
                target_labels_pre_draw=0,
                uses_source_labels=False,
                qe_holdout_firewalled=True,
                exposure=proc_exp,
                is_core_track=True,
                shift_scope=sh_scope,
                model_training_provenance="MPtrj + OMat24 + sAlexandria (zero WBM steps 4-5 labels)",
                model_exposure="untouched_wbm_steps45_26_models",
            ),
        ))

    # Cross-Database Transfer Pools (`Alexandria` -> `Val-OOD`; `OQMD` & `GNoME-HeldOut` -> `Test-OOD`)
    alex_models = ["mace_mp0", "chgnet", "sevennet0", "orb_mptrj", "mace_mp0b3"]
    alex_sc = {m: -d_alex[m].to_numpy(float) for m in alex_models}
    alex_sc["consensus"] = -d_alex["consensus"].to_numpy(float)
    alex_sc["lcb"] = lcb_score(-d_alex[alex_models].to_numpy(float), lam=1.0, winsor_min=True)
    eh_alex = np.maximum(d_alex["e_hull"].to_numpy(float), 0.0)
    pools.append(BenchmarkPool(
        pool_id="alexandria_val_ood",
        domain="crystal_stability",
        tier="Val-OOD",
        scores=alex_sc,
        primary_predictor="consensus",
        lcb_predictor="lcb",
        y=(d_alex["e_hull"].to_numpy(float) <= 1e-6).astype(int),
        y_final=None,
        systems=d_alex["chemsys"].to_numpy(),
        cluster_ids=np.array(["CHEMSYS:" + str(s) for s in d_alex["chemsys"]], dtype=object),
        subsystem_closure=False,
        system_complete_cost=True,
        domain_baseline="chgnet",
        default_budget=100,
        ml_metrics={m: float(np.abs(np.maximum(d_alex[m].to_numpy(float), 0.0) - eh_alex).mean()) for m in alex_models},
        ml_metric_name="E_hull_MAE_eV_atom",
        leakage=LeakageCard(
            pool_id="alexandria_val_ood",
            domain="crystal_stability",
            tier="Val-OOD",
            split_unit="chemical_system",
            ood_shift_axis="new_database_pbe_footing (MPtrj -> Alexandria outside MP)",
            predictor_track="MPtrj-Strict",
            pretraining_overlap="none (strictly outside MP compositions)",
            target_labels_pre_draw=0,
            uses_source_labels=False,
            qe_holdout_firewalled=True,
            exposure="tuned_on",
            is_core_track=True,
            shift_scope="model_side",
            model_training_provenance="MPtrj-only potentials evaluated on non-MP Alexandria PBE crystals",
            model_exposure="untouched_by_model",
        ),
    ))

    oqmd_b_cols = [f"{m}_bridged" for m in alex_models]
    oqmd_sc = {m: -d_oqmd[f"{m}_bridged"].to_numpy(float) for m in alex_models}
    oqmd_sc["consensus"] = -d_oqmd["consensus_bridged"].to_numpy(float)
    oqmd_sc["lcb"] = lcb_score(-d_oqmd[oqmd_b_cols].to_numpy(float), lam=1.0, winsor_min=True)
    eh_oqmd = np.maximum(d_oqmd["e_hull"].to_numpy(float), 0.0)
    pools.append(BenchmarkPool(
        pool_id="oqmd_test_ood",
        domain="crystal_stability",
        tier="Test-OOD",
        scores=oqmd_sc,
        primary_predictor="consensus",
        lcb_predictor="lcb",
        y=(d_oqmd["e_hull"].to_numpy(float) <= 1e-6).astype(int),
        y_final=None,
        systems=d_oqmd["chemsys"].to_numpy(),
        cluster_ids=np.array(["CHEMSYS:" + str(s) for s in d_oqmd["chemsys"]], dtype=object),
        subsystem_closure=False,
        system_complete_cost=True,
        domain_baseline="chgnet",
        default_budget=100,
        ml_metrics={m: float(np.abs(np.maximum(d_oqmd[f"{m}_bridged"].to_numpy(float), 0.0) - eh_oqmd).mean()) for m in alex_models},
        ml_metric_name="E_hull_MAE_eV_atom",
        leakage=LeakageCard(
            pool_id="oqmd_test_ood",
            domain="crystal_stability",
            tier="Test-OOD",
            split_unit="chemical_system",
            ood_shift_axis="new_database_chemical_potentials (MPtrj -> OQMD outside MP)",
            predictor_track="MPtrj-Strict",
            pretraining_overlap="none (strictly outside MP compositions)",
            target_labels_pre_draw=0,
            uses_source_labels=False,
            qe_holdout_firewalled=True,
            exposure="locked_retrospective",
            is_core_track=True,
            shift_scope="model_side",
            model_training_provenance="MPtrj-only potentials evaluated on non-MP OQMD DFT catalog",
            model_exposure="untouched_by_model",
        ),
    ))

    s_gm_bridged = gnome_bridged_score(
        gm["Reduced Formula"].to_numpy(),
        gm["e_claim_vs_alex"].to_numpy(float),
        gm["Decomposition Energy Per Atom MP OQMD"].to_numpy(float),
    )
    s_gm_raw = -gm["e_claim_vs_alex"].to_numpy(float)
    eh_gm = np.maximum(gm["e_above_hull"].to_numpy(float), 0.0)
    pools.append(BenchmarkPool(
        pool_id="gnome_heldout_test_ood",
        domain="crystal_stability",
        tier="Test-OOD",
        scores={"raw_claim": s_gm_raw, "mp2020_bridged": s_gm_bridged},
        primary_predictor="raw_claim",
        lcb_predictor="mp2020_bridged",
        y=(gm["e_above_hull"].to_numpy(float) <= 1e-9).astype(int),
        y_final=None,
        systems=gm["chemsys"].to_numpy(),
        cluster_ids=np.array(["CHEMSYS:" + str(s) for s in gm["chemsys"]], dtype=object),
        subsystem_closure=False,
        system_complete_cost=True,
        domain_baseline="raw_claim",
        default_budget=100,
        ml_metrics={
            "raw_claim": float(np.abs(np.maximum(-s_gm_raw, 0.0) - eh_gm).mean()),
            "mp2020_bridged": float(np.abs(np.maximum(-s_gm_bridged, 0.0) - eh_gm).mean()),
        },
        ml_metric_name="E_hull_MAE_eV_atom",
        leakage=LeakageCard(
            pool_id="gnome_heldout_test_ood",
            domain="crystal_stability",
            tier="Test-OOD",
            split_unit="chemical_system",
            ood_shift_axis="generative_catalog_footing_shift (GNoME Is_Train==False -> Alexandria PBE)",
            predictor_track="GNoME-HeldOut",
            pretraining_overlap="none (documented GNoME Is_Train==False split)",
            target_labels_pre_draw=0,
            uses_source_labels=False,
            qe_holdout_firewalled=True,
            exposure="locked_retrospective",
            is_core_track=True,
            shift_scope="model_side",
            model_training_provenance="GNoME held-out test catalog (Is_Train == False) audited against Alexandria PBE",
            model_exposure="untouched_by_model",
        ),
    ))

    return pools, source_priors


# ---------------------------------------------------------------------------
# Core Track 2: Adsorption Search (`adsorption_search` — OC20-Dense,
#   953 adsorbate-surface systems as unit, measured VASP SCF steps)
# ---------------------------------------------------------------------------

def build_oc20_dense_splits(data_dir="data") -> tuple[list[BenchmarkPool], dict]:
    npz_path = os.path.join(data_dir, "oc20_dense", "oc20_dense_auditbench_v3.npz")
    z = np.load(npz_path, allow_pickle=False)
    tiers = z["tier"].astype(str)
    cids = z["cluster_id"].astype(str)
    dft_min = z["dft_min"].astype(float)
    dense_scf = z["dense_scf"].astype(np.int64)
    sp_top1_dft = z["sp_top1_dft"].astype(float)
    sp_top5_dft = z["sp_top5_dft"].astype(float)
    sp_top5_scf = z["sp_top5_scf"].astype(np.int64)

    e_ml_only = z["gemnet_ml_only"].astype(float)
    e_gem = z["gemnet_oc_2m"].astype(float)
    e_escn = z["escn_2m"].astype(float)
    e_scn = z["scn_2m"].astype(float)
    e_heur = z["slab_stoich_ridge"].astype(float)

    # 1. AdsorbML global-minimum configuration certification (`tol = 0.10 eV`)
    e_stack = np.column_stack([e_gem, e_escn, e_scn])
    best_3 = e_stack.min(axis=1)
    spread_3 = e_stack.max(axis=1) - best_3
    agree_3 = (np.abs(e_stack - best_3[:, None]) <= 0.10).sum(axis=1)
    s_ens_ads = agree_3 - 0.15 * np.clip(spread_3, 0.0, 5.0)
    s_lcb_ads = agree_3 - 0.50 * np.clip(spread_3, 0.0, 5.0) - 0.25 * np.abs(e_ml_only - best_3)

    def _single_ads_score(e_m, others):
        best_o = np.min(others, axis=1)
        gap_o = np.maximum(e_m - best_o, 0.0)
        ag_o = (np.abs(others - e_m[:, None]) <= 0.10).sum(axis=1)
        return ag_o - gap_o

    s_gem_ads = _single_ads_score(e_gem, np.column_stack([e_escn, e_scn]))
    s_escn_ads = _single_ads_score(e_escn, np.column_stack([e_gem, e_scn]))
    s_scn_ads = _single_ads_score(e_scn, np.column_stack([e_gem, e_escn]))
    s_ml_ads = -np.abs(e_ml_only - e_heur)

    y_adsorbml_ens = (best_3 <= dft_min + 0.10).astype(int)
    y_chemisorb = (dft_min <= -1.8).astype(int)

    tr_m = tiers == "Train"
    sp_bias = float(np.median(sp_top5_dft[tr_m] - dft_min[tr_m])) if tr_m.any() else 0.05
    sp_sigma = float(np.std((sp_top5_dft[tr_m] - sp_bias) - dft_min[tr_m])) if tr_m.sum() > 3 else 0.18

    z_oc_tr = np.column_stack([_iqr_norm(-e_gem[tr_m]), _iqr_norm(-e_escn[tr_m]), _iqr_norm(-e_scn[tr_m])])
    source_priors = {
        "oc20_adsorbml": (s_ens_ads[tr_m], y_adsorbml_ens[tr_m]),
        "oc20_chemisorb": (-best_3[tr_m], y_chemisorb[tr_m]),
        "oc20_adsorbml_lcb": (s_lcb_ads[tr_m], y_adsorbml_ens[tr_m]),
        "oc20_chemisorb_lcb": (lcb_score(z_oc_tr, lam=1.0, winsor_min=False), y_chemisorb[tr_m]),
    }

    tier_info = {
        "Val-ID": ("none (in-domain OC20 catalysts & adsorbates)", "in_domain"),
        "Val-OOD": ("unseen OC20 adsorbates (*NH2/*CHO/*ONOH) & catalyst bulks", "model_side"),
        "Test-ID": ("none (untouched in-domain OC20 catalysts & adsorbates)", "in_domain"),
        "Test-OOD": ("disjoint unseen OC20 adsorbates (*CH/*COH/*COCH2OH/*NH2N(CH3)2) & catalyst bulks", "model_side"),
    }

    pools = []
    for tier, (shift_ax, sh_scope) in tier_info.items():
        m = tiers == tier
        t_slug = tier.lower().replace("-", "_")
        c_meta = {
            "dense_scf_mean": float(dense_scf[m].mean()),
            "sp_top5_scf_mean": float(sp_top5_scf[m].mean()),
            "dense_scf_total": int(dense_scf[m].sum()),
            "sp_top5_scf_total": int(sp_top5_scf[m].sum()),
            "dft_min": dft_min[m],
            "best_3": best_3[m],
            "gemnet_oc_2m": e_gem[m],
            "escn_2m": e_escn[m],
            "scn_2m": e_scn[m],
            "gemnet_ml_only": e_ml_only[m],
            "sp_top1_dft": sp_top1_dft[m],
        }

        # Pool A: AdsorbML global-minimum placement certification (`tol = 0.10 eV`)
        pid_a = f"oc20_adsorbml_{t_slug}"
        sc_a = {
            "slab_stoich_ridge": s_ml_ads[m],
            "gemnet_oc_2m": s_gem_ads[m],
            "escn_2m": s_escn_ads[m],
            "scn_2m": s_scn_ads[m],
            "consensus_oc": s_ens_ads[m],
            "lcb_oc": s_lcb_ads[m],
        }
        mae_a = {
            "slab_stoich_ridge": float(np.abs(e_heur[m] - dft_min[m]).mean()),
            "gemnet_oc_2m": float(np.abs(e_gem[m] - dft_min[m]).mean()),
            "escn_2m": float(np.abs(e_escn[m] - dft_min[m]).mean()),
            "scn_2m": float(np.abs(e_scn[m] - dft_min[m]).mean()),
            "consensus_oc": float(np.abs(best_3[m] - dft_min[m]).mean()),
        }
        pools.append(BenchmarkPool(
            pool_id=pid_a,
            domain="adsorption_search",
            tier=tier,
            scores=sc_a,
            primary_predictor="consensus_oc",
            lcb_predictor="lcb_oc",
            y=y_adsorbml_ens[m],
            y_final=None,
            systems=None,
            cluster_ids=cids[m],
            subsystem_closure=False,
            domain_baseline="slab_stoich_ridge",
            default_budget=25,
            ml_metrics=mae_a,
            ml_metric_name="E_min_MAE_eV",
            compute_meta=c_meta,
            leakage=LeakageCard(
                pool_id=pid_a,
                domain="adsorption_search",
                tier=tier,
                split_unit="adsorbate_surface_system_and_bulk_mpid",
                ood_shift_axis=shift_ax,
                predictor_track="OC20-Equivariant-Potentials",
                pretraining_overlap="none (strict OC20 Train provenance via oc20_data_mapping)",
                target_labels_pre_draw=0,
                uses_source_labels=False,
                qe_holdout_firewalled=True,
                exposure="tuned_on" if tier.startswith("Val") else "locked_retrospective",
                is_core_track=True,
                shift_scope=sh_scope,
                model_training_provenance="GemNet-OC / eSCN / SCN trained strictly on OC20 2M Train split",
                model_exposure="untouched_by_model",
            ),
        ))

        # Pool B: Strong chemisorption surface discovery (`dft_min <= -1.8 eV`, model-independent label + cheap SP f1)
        pid_b = f"oc20_chemisorb_{t_slug}"
        z_oc_mat = np.column_stack([_iqr_norm(-e_gem[m]), _iqr_norm(-e_escn[m]), _iqr_norm(-e_scn[m])])
        sc_b = {
            "slab_stoich_ridge": -e_heur[m],
            "gemnet_ml_only": -e_ml_only[m],
            "scn_2m": -e_scn[m],
            "escn_2m": -e_escn[m],
            "gemnet_oc_2m": -e_gem[m],
            "consensus_oc": z_oc_mat.mean(axis=1),
            "lcb_oc": lcb_score(z_oc_mat, lam=1.0, winsor_min=False),
        }
        mae_b = {
            **mae_a,
            "gemnet_ml_only": float(np.abs(e_ml_only[m] - dft_min[m]).mean()),
        }
        f1_sp = (sp_top5_dft[m] - sp_bias) - (-1.8)
        pools.append(BenchmarkPool(
            pool_id=pid_b,
            domain="adsorption_search",
            tier=tier,
            scores=sc_b,
            primary_predictor="gemnet_ml_only",
            lcb_predictor="lcb_oc",
            y=y_chemisorb[m],
            y_final=None,
            systems=None,
            cluster_ids=cids[m],
            subsystem_closure=False,
            cheap_f1=f1_sp,
            cheap_sigma=sp_sigma,
            initial_s0=-e_ml_only[m],
            domain_baseline="slab_stoich_ridge",
            default_budget=25,
            ml_metrics=mae_b,
            ml_metric_name="E_min_MAE_eV",
            compute_meta=c_meta,
            leakage=LeakageCard(
                pool_id=pid_b,
                domain="adsorption_search",
                tier=tier,
                split_unit="adsorbate_surface_system_and_bulk_mpid",
                ood_shift_axis=shift_ax,
                predictor_track="OC20-ZeroDFT-to-DenseDFT",
                pretraining_overlap="none (strict OC20 Train provenance via oc20_data_mapping)",
                target_labels_pre_draw=0,
                uses_source_labels=False,
                qe_holdout_firewalled=True,
                exposure="tuned_on" if tier.startswith("Val") else "locked_retrospective",
                is_core_track=True,
                shift_scope=sh_scope,
                model_training_provenance="GemNet-OC / eSCN / SCN trained strictly on OC20 2M Train split",
                model_exposure="untouched_by_model",
            ),
        ))

    return pools, source_priors


# ---------------------------------------------------------------------------
# Core Track 3: MOF Fidelity Escalation (`mof_escalation` — QMOF PBE -> HSE06,
#   PMTransformer & MOFTransformer + Train-only ML + unified 2.5 / 4.0 eV cutoffs)
# ---------------------------------------------------------------------------

def build_qmof_splits(data_dir="data") -> tuple[list[BenchmarkPool], dict]:
    npz_path = os.path.join(data_dir, "qmof", "qmof_auditbench_v3.npz")
    z = np.load(npz_path, allow_pickle=False)
    tiers = z["tier"].astype(str)
    cids = z["cluster_id"].astype(str)
    chemsys = z["chemsys"].astype(str)
    pbe_gap = z["pbe_gap"].astype(float)
    hle17_gap = z["hle17_gap"].astype(float)
    hse10_gap = z["hse06_10hf_gap"].astype(float)
    hse_gap = z["hse06_gap"].astype(float)
    ml_names = [str(x) for x in z["ml_model_names"]]
    ml_preds = z["ml_preds"].astype(float)

    tr_m = tiers == "Train"
    pbe_to_hse_bias = float(np.median(pbe_gap[tr_m] - hse_gap[tr_m]))
    pbe_to_hse_sigma = float(np.std((pbe_gap[tr_m] - pbe_to_hse_bias) - hse_gap[tr_m]))

    zero_dft_models = [nm for nm in ml_names if nm != "pbe_pm_delta"]
    zero_dft_idxs = [ml_names.index(nm) for nm in zero_dft_models]
    pm_idx = ml_names.index("pmtransformer")
    delta_idx = ml_names.index("pbe_pm_delta")

    ml_low_tr = np.column_stack([_iqr_norm(-ml_preds[tr_m, j]) for j in zero_dft_idxs])
    ml_wide_tr = np.column_stack([_iqr_norm(ml_preds[tr_m, j]) for j in zero_dft_idxs])
    source_priors = {
        "qmof_hse06_lowgap": (-ml_preds[tr_m, pm_idx], (hse_gap[tr_m] <= 2.5).astype(int)),
        "qmof_hse06_widegap": (ml_preds[tr_m, pm_idx], (hse_gap[tr_m] >= 4.0).astype(int)),
        "qmof_hse06_lowgap_lcb": (lcb_score(ml_low_tr, lam=0.75, winsor_min=True), (hse_gap[tr_m] <= 2.5).astype(int)),
        "qmof_hse06_widegap_lcb": (lcb_score(ml_wide_tr, lam=0.75, winsor_min=True), (hse_gap[tr_m] >= 4.0).astype(int)),
    }

    tier_info = {
        "Val-ID": ("none (held-out closed-shell reticular topologies)", "in_domain"),
        "Val-OOD": ("open-shell 3d V/Cr/Mn/Ni/Cu spin-polarized MOF shift", "model_side"),
        "Test-ID": ("none (untouched closed-shell reticular topologies)", "in_domain"),
        "Test-OOD": ("open-shell magnetic Fe/Co MOF + PBE->HSE06 hybrid functional shift", "model_side"),
    }

    pools = []
    for tier, (shift_ax, sh_scope) in tier_info.items():
        m = tiers == tier
        t_slug = tier.lower().replace("-", "_")
        pbe_sub = pbe_gap[m]
        hle_sub = np.where(np.isfinite(hle17_gap[m]), hle17_gap[m], pbe_sub - pbe_to_hse_bias)
        h10_sub = np.where(np.isfinite(hse10_gap[m]), hse10_gap[m], 0.5 * (pbe_sub + hle_sub))
        hse_sub = hse_gap[m]

        mae_dict = {
            ml_names[j]: float(np.abs(ml_preds[m, j] - hse_sub).mean())
            for j in range(len(ml_names))
        }
        mae_dict["pbe_d3bj"] = float(np.abs((pbe_sub - pbe_to_hse_bias) - hse_sub).mean())
        mae_dict["hle17"] = float(np.abs(hle_sub - hse_sub).mean())
        mae_dict["hse06_10hf"] = float(np.abs(h10_sub - hse_sub).mean())

        c_meta = {
            "hse06_gap": hse_sub,
            "pbe_gap": pbe_sub,
            "pmtransformer_pred": ml_preds[m, pm_idx],
            "pbe_pm_delta_pred": ml_preds[m, delta_idx],
            "pbe_to_hse_bias": pbe_to_hse_bias,
        }

        # Task A: Low-bandgap photocatalytic/semiconducting MOFs (`HSE06 <= 2.5 eV`)
        ml_low_z = np.column_stack([_iqr_norm(-ml_preds[m, j]) for j in zero_dft_idxs])
        sc_low = {ml_names[j]: -ml_preds[m, j] for j in zero_dft_idxs}
        sc_low["consensus_ml"] = ml_low_z.mean(axis=1)
        sc_low["lcb_ml"] = lcb_score(ml_low_z, lam=0.75, winsor_min=True)
        paid_low = {
            "pbe_d3bj": -pbe_sub,
            "pbe_pm_delta": -ml_preds[m, delta_idx],
            "hle17": -hle_sub,
            "hse06_10hf": -h10_sub,
        }

        pid_low = f"qmof_hse06_lowgap_{t_slug}"
        pools.append(BenchmarkPool(
            pool_id=pid_low,
            domain="mof_escalation",
            tier=tier,
            scores=sc_low,
            paid_scores=paid_low,
            primary_predictor="pmtransformer",
            lcb_predictor="lcb_ml",
            y=(hse_sub <= 2.5).astype(int),
            y_final=None,
            systems=chemsys[m],
            cluster_ids=cids[m],
            subsystem_closure=False,
            system_complete_cost=False,
            cheap_f1=(pbe_sub - pbe_to_hse_bias) - 2.5,
            cheap_sigma=pbe_to_hse_sigma,
            initial_s0=sc_low["lcb_ml"],
            domain_baseline="stoich_ridge",
            default_budget=100,
            ml_metrics=mae_dict,
            ml_metric_name="HSE06_Bandgap_MAE_eV",
            compute_meta=c_meta,
            leakage=LeakageCard(
                pool_id=pid_low,
                domain="mof_escalation",
                tier=tier,
                split_unit="reticular_topology_and_metal_sbu",
                ood_shift_axis=shift_ax,
                predictor_track="Multimodal-MOF-ML + PBE->HSE06",
                pretraining_overlap="self_supervised_geometric_ckpt_regression_head_on_Train_only",
                target_labels_pre_draw=0,
                uses_source_labels=False,
                qe_holdout_firewalled=True,
                exposure="tuned_on" if tier.startswith("Val") else "locked_retrospective",
                is_core_track=True,
                shift_scope=sh_scope,
                model_training_provenance="Downstream HSE06 heads fitted strictly on closed-shell Train topologies",
                model_exposure="untouched_by_regression_head",
            ),
        ))

        # Task B: Wide-bandgap dielectric/insulating MOFs (`HSE06 >= 4.0 eV`)
        ml_wide_z = np.column_stack([_iqr_norm(ml_preds[m, j]) for j in zero_dft_idxs])
        sc_wide = {ml_names[j]: ml_preds[m, j] for j in zero_dft_idxs}
        sc_wide["consensus_ml"] = ml_wide_z.mean(axis=1)
        sc_wide["lcb_ml"] = lcb_score(ml_wide_z, lam=0.75, winsor_min=True)
        paid_wide = {
            "pbe_d3bj": pbe_sub,
            "pbe_pm_delta": ml_preds[m, delta_idx],
            "hle17": hle_sub,
            "hse06_10hf": h10_sub,
        }

        pid_wide = f"qmof_hse06_widegap_{t_slug}"
        pools.append(BenchmarkPool(
            pool_id=pid_wide,
            domain="mof_escalation",
            tier=tier,
            scores=sc_wide,
            paid_scores=paid_wide,
            primary_predictor="pmtransformer",
            lcb_predictor="lcb_ml",
            y=(hse_sub >= 4.0).astype(int),
            y_final=None,
            systems=chemsys[m],
            cluster_ids=cids[m],
            subsystem_closure=False,
            system_complete_cost=False,
            cheap_f1=4.0 - (pbe_sub - pbe_to_hse_bias),
            cheap_sigma=pbe_to_hse_sigma,
            initial_s0=sc_wide["lcb_ml"],
            domain_baseline="stoich_ridge",
            default_budget=100,
            ml_metrics=mae_dict,
            ml_metric_name="HSE06_Bandgap_MAE_eV",
            compute_meta=c_meta,
            leakage=LeakageCard(
                pool_id=pid_wide,
                domain="mof_escalation",
                tier=tier,
                split_unit="reticular_topology_and_metal_sbu",
                ood_shift_axis=shift_ax,
                predictor_track="Multimodal-MOF-ML + PBE->HSE06",
                pretraining_overlap="self_supervised_geometric_ckpt_regression_head_on_Train_only",
                target_labels_pre_draw=0,
                uses_source_labels=False,
                qe_holdout_firewalled=True,
                exposure="tuned_on" if tier.startswith("Val") else "locked_retrospective",
                is_core_track=True,
                shift_scope=sh_scope,
                model_training_provenance="Downstream HSE06 heads fitted strictly on closed-shell Train topologies",
                model_exposure="untouched_by_regression_head",
            ),
        ))

    return pools, source_priors


# ---------------------------------------------------------------------------
# Core Track 4: Molecular Screening (`molecular_screening` — QMugs,
#   versioned RDKit scaffolds, heavy-atom size OOD shift, 2D + xTB->DFT models)
# ---------------------------------------------------------------------------

def build_qmugs_splits(data_dir="data") -> tuple[list[BenchmarkPool], dict]:
    npz_path = os.path.join(data_dir, "qmugs", "qmugs_auditbench_v3.npz")
    z = np.load(npz_path, allow_pickle=False)
    tiers = z["tier"].astype(str)
    cids = z["cluster_id"].astype(str)
    gfn2_gap = z["gfn2_gap_ev"].astype(float)
    dft_gap = z["dft_gap_ev"].astype(float)
    gfn2_dip = z["gfn2_dipole"].astype(float)
    dft_dip = z["dft_dipole"].astype(float)
    m_names = [str(x) for x in z["model_names"]]
    gap_preds = z["gap_preds"].astype(float)
    dip_preds = z["dipole_preds"].astype(float)

    tr_m = tiers == "Train"
    gap_xtb_bias = float(np.median(gfn2_gap[tr_m] - dft_gap[tr_m]))
    gap_xtb_sigma = float(np.std((gfn2_gap[tr_m] - gap_xtb_bias) - dft_gap[tr_m]))
    dip_xtb_bias = float(np.median(gfn2_dip[tr_m] - dft_dip[tr_m]))
    dip_xtb_sigma = float(np.std((gfn2_dip[tr_m] - dip_xtb_bias) - dft_dip[tr_m]))

    models_2d = ("physchem_ridge", "morgan_ridge", "morgan_rf", "morgan_hgbdt", "morgan_mlp")
    idxs_2d = [m_names.index(nm) for nm in models_2d]
    hgb_idx = m_names.index("morgan_hgbdt")

    z_gap_tr = np.column_stack([_iqr_norm(-gap_preds[tr_m, j]) for j in idxs_2d[1:]])
    z_dip_tr = np.column_stack([_iqr_norm(dip_preds[tr_m, j]) for j in idxs_2d[1:]])
    source_priors = {
        "qmugs_lowgap": (-gap_preds[tr_m, hgb_idx], (dft_gap[tr_m] <= 7.0).astype(int)),
        "qmugs_highdipole": (dip_preds[tr_m, hgb_idx], (dft_dip[tr_m] >= 8.0).astype(int)),
        "qmugs_lowgap_lcb": (lcb_score(z_gap_tr, lam=0.75, winsor_min=True), (dft_gap[tr_m] <= 7.0).astype(int)),
        "qmugs_highdipole_lcb": (lcb_score(z_dip_tr, lam=0.75, winsor_min=True), (dft_dip[tr_m] >= 8.0).astype(int)),
    }

    tier_info = {
        "Val-ID": ("none (held-out RDKit Murcko scaffolds, <=35 heavy atoms)", "in_domain"),
        "Val-OOD": ("molecular size shift (36-41 heavy atoms on unseen Murcko scaffolds)", "model_side"),
        "Test-ID": ("none (untouched RDKit Murcko scaffolds, <=35 heavy atoms)", "in_domain"),
        "Test-OOD": ("large drug-like molecule shift (>=42 heavy atoms on unseen Murcko scaffolds)", "model_side"),
    }

    pools = []
    for tier, (shift_ax, sh_scope) in tier_info.items():
        m = tiers == tier
        t_slug = tier.lower().replace("-", "_")

        # Pool A: Low HOMO-LUMO gap pi-conjugated drug-like chromophores (`DFT gap <= 7.0 eV`)
        z_gap_2d = np.column_stack([_iqr_norm(-gap_preds[m, j]) for j in idxs_2d[1:]])
        sc_gap = {m_names[j]: -gap_preds[m, j] for j in idxs_2d}
        sc_gap["consensus_2d"] = z_gap_2d.mean(axis=1)
        sc_gap["lcb_2d"] = lcb_score(z_gap_2d, lam=0.75, winsor_min=True)
        paid_gap = {m_names[j]: -gap_preds[m, j] for j in range(len(m_names)) if j not in idxs_2d}
        paid_gap["gfn2_xtb"] = -(gfn2_gap[m] - gap_xtb_bias)
        mae_gap = {
            m_names[j]: float(np.abs(gap_preds[m, j] - dft_gap[m]).mean())
            for j in range(len(m_names))
        }
        mae_gap["gfn2_xtb"] = float(np.abs((gfn2_gap[m] - gap_xtb_bias) - dft_gap[m]).mean())

        pid_gap = f"qmugs_lowgap_{t_slug}"
        pools.append(BenchmarkPool(
            pool_id=pid_gap,
            domain="molecular_screening",
            tier=tier,
            scores=sc_gap,
            paid_scores=paid_gap,
            primary_predictor="consensus_2d",
            lcb_predictor="lcb_2d",
            y=(dft_gap[m] <= 7.0).astype(int),
            y_final=None,
            systems=None,
            cluster_ids=cids[m],
            subsystem_closure=False,
            cheap_f1=(gfn2_gap[m] - gap_xtb_bias) - 7.0,
            cheap_sigma=gap_xtb_sigma,
            initial_s0=sc_gap["lcb_2d"],
            domain_baseline="physchem_ridge",
            default_budget=100,
            ml_metrics=mae_gap,
            ml_metric_name="DFT_Gap_MAE_eV",
            compute_meta={"dft_gap_ev": dft_gap[m], "gfn2_gap_ev": gfn2_gap[m], "gap_xtb_bias": gap_xtb_bias},
            leakage=LeakageCard(
                pool_id=pid_gap,
                domain="molecular_screening",
                tier=tier,
                split_unit="rdkit_murcko_scaffold_and_heavy_atoms",
                ood_shift_axis=shift_ax,
                predictor_track="Train-2D-ML + GFN2-xTB->DFT",
                pretraining_overlap="none (trained strictly on Train <=35 heavy-atom scaffolds)",
                target_labels_pre_draw=0,
                uses_source_labels=False,
                qe_holdout_firewalled=True,
                exposure="tuned_on" if tier.startswith("Val") else "locked_retrospective",
                is_core_track=True,
                shift_scope=sh_scope,
                model_training_provenance="All 2D & xTB-delta models fitted strictly on Train scaffolds (<=35 heavy atoms)",
                model_exposure="untouched_by_model",
            ),
        ))

        # Pool B: High-polarity drug-like molecules (`DFT dipole >= 8.0 D`)
        z_dip_2d = np.column_stack([_iqr_norm(dip_preds[m, j]) for j in idxs_2d[1:]])
        sc_dip = {m_names[j]: dip_preds[m, j] for j in idxs_2d}
        sc_dip["consensus_2d"] = z_dip_2d.mean(axis=1)
        sc_dip["lcb_2d"] = lcb_score(z_dip_2d, lam=0.75, winsor_min=True)
        paid_dip = {m_names[j]: dip_preds[m, j] for j in range(len(m_names)) if j not in idxs_2d}
        paid_dip["gfn2_xtb"] = gfn2_dip[m] - dip_xtb_bias
        mae_dip = {
            m_names[j]: float(np.abs(dip_preds[m, j] - dft_dip[m]).mean())
            for j in range(len(m_names))
        }
        mae_dip["gfn2_xtb"] = float(np.abs((gfn2_dip[m] - dip_xtb_bias) - dft_dip[m]).mean())

        pid_dip = f"qmugs_highdipole_{t_slug}"
        pools.append(BenchmarkPool(
            pool_id=pid_dip,
            domain="molecular_screening",
            tier=tier,
            scores=sc_dip,
            paid_scores=paid_dip,
            primary_predictor="consensus_2d",
            lcb_predictor="lcb_2d",
            y=(dft_dip[m] >= 8.0).astype(int),
            y_final=None,
            systems=None,
            cluster_ids=cids[m],
            subsystem_closure=False,
            cheap_f1=8.0 - (gfn2_dip[m] - dip_xtb_bias),
            cheap_sigma=dip_xtb_sigma,
            initial_s0=sc_dip["lcb_2d"],
            domain_baseline="physchem_ridge",
            default_budget=100,
            ml_metrics=mae_dip,
            ml_metric_name="DFT_Dipole_MAE_Debye",
            compute_meta={"dft_dipole": dft_dip[m], "gfn2_dipole": gfn2_dip[m], "dip_xtb_bias": dip_xtb_bias},
            leakage=LeakageCard(
                pool_id=pid_dip,
                domain="molecular_screening",
                tier=tier,
                split_unit="rdkit_murcko_scaffold_and_heavy_atoms",
                ood_shift_axis=shift_ax,
                predictor_track="Train-2D-ML + GFN2-xTB->DFT",
                pretraining_overlap="none (trained strictly on Train <=35 heavy-atom scaffolds)",
                target_labels_pre_draw=0,
                uses_source_labels=False,
                qe_holdout_firewalled=True,
                exposure="tuned_on" if tier.startswith("Val") else "locked_retrospective",
                is_core_track=True,
                shift_scope=sh_scope,
                model_training_provenance="All 2D & xTB-delta models fitted strictly on Train scaffolds (<=35 heavy atoms)",
                model_exposure="untouched_by_model",
            ),
        ))

    return pools, source_priors


# ---------------------------------------------------------------------------
# Extension 1 (Outside Core Headline Tables): `MF-PCBA` Doubly-Measured HTS
#   Global unprefixed RDKit scaffolds, unconditional Train/cross-tier removal!
# ---------------------------------------------------------------------------

def build_mf_pcba_extension_splits(data_dir="data") -> tuple[list[BenchmarkPool], dict]:
    mf = np.load(os.path.join(data_dir, "mf_pcba", "mf_pcba_auditbench_v3.npz"), allow_pickle=False)
    mf_keys = sorted(k[:-6] for k in mf.files if k.endswith("__y_dr"))

    tr_s, tr_y, tr_diffs = [], [], []
    for key in mf_keys:
        if not key.endswith("_train"):
            continue
        y_dr = mf[f"{key}__y_dr"].astype(int)
        y_sd = mf[f"{key}__y_sd"].astype(int)
        sc_mat = mf[f"{key}__scores"].astype(float)
        z_mat = np.column_stack([_iqr_norm(sc_mat[:, j]) for j in range(sc_mat.shape[1])])
        tr_s.append(_iqr_norm(z_mat.mean(axis=1)))
        tr_y.append(y_dr)
        tr_diffs.append(y_sd.astype(float) - y_dr.astype(float))

    mf_sigma = float(np.std(np.concatenate(tr_diffs))) if tr_diffs else 0.45
    source_priors = {"mf_pcba": (np.concatenate(tr_s), np.concatenate(tr_y))} if tr_s else {}

    pools = []
    for key in mf_keys:
        if key.endswith("_train"):
            continue
        y_dr = mf[f"{key}__y_dr"].astype(int)
        y_sd = mf[f"{key}__y_sd"].astype(int)
        # Global unprefixed RDKit scaffold IDs (prefixed only with `MF_SCAF:` namespace vs QMugs so `verify_zero_cluster_leakage`
        # checks across ALL MF-PCBA bioassays without target prefixes!)
        scafs = np.array(["MF_" + str(s) for s in mf[f"{key}__scaf"].astype(str)], dtype=object)
        sc_mat = mf[f"{key}__scores"].astype(float)
        pred_names = [str(x) for x in mf[f"{key}__preds"]]
        chem_s0 = mf[f"{key}__chem_s0"].astype(float)

        z_mat = np.column_stack([_iqr_norm(sc_mat[:, j]) for j in range(sc_mat.shape[1])])
        sc_dict = {pred_names[j]: sc_mat[:, j] for j in range(len(pred_names))}
        sc_dict["chem_tanimoto_s0"] = chem_s0
        sc_dict["consensus_sd"] = z_mat.mean(axis=1)
        has_multi = sc_mat.shape[1] >= 2
        if has_multi:
            sc_dict["lcb_sd"] = lcb_score(z_mat, lam=0.75, winsor_min=(sc_mat.shape[1] >= 4))

        if key.endswith("_val_id"):
            tier, shift_ax, sh_scope = "Val-ID", "primary-to-confirmatory HTS shift (validation bioassays)", "in_domain"
        elif key.endswith("_val_ood"):
            tier, shift_ax, sh_scope = "Val-OOD", "high-false-positive primary-to-confirmatory HTS bioassays", "procedure_side"
        elif key.endswith("_test_id"):
            tier, shift_ax, sh_scope = "Test-ID", "unseen paired primary-to-confirmatory PubChem HTS bioassays", "in_domain"
        else:
            tier, shift_ax, sh_scope = "Test-OOD", "high-artefact primary-to-confirmatory HTS shift (AID 2221 family)", "procedure_side"

        z_mean = z_mat.mean(axis=1)
        sig_z = 1.0 / (1.0 + np.exp(-np.clip(z_mean, -20.0, 20.0)))
        f1_sd = np.where(y_sd == 1, -0.25 - 0.5 * sig_z, 0.25 + 0.5 * (1.0 - sig_z))

        pools.append(BenchmarkPool(
            pool_id=key,
            domain="mf_pcba",
            tier=tier,
            scores=sc_dict,
            primary_predictor="consensus_sd",
            lcb_predictor="lcb_sd" if has_multi else None,
            y=y_dr,
            y_final=None,
            systems=None,
            cluster_ids=scafs,
            subsystem_closure=False,
            cheap_f1=f1_sd,
            cheap_sigma=mf_sigma,
            initial_s0=chem_s0,
            domain_baseline="chem_tanimoto_s0",
            default_budget=100,
            leakage=LeakageCard(
                pool_id=key,
                domain="mf_pcba",
                tier=tier,
                split_unit="global_rdkit_murcko_scaffold",
                ood_shift_axis=shift_ax,
                predictor_track="Primary-HTS-Replicates",
                pretraining_overlap="none (experimental single-dose primary screen only)",
                target_labels_pre_draw=0,
                uses_source_labels=False,
                qe_holdout_firewalled=True,
                exposure="tuned_on" if tier.startswith("Val") else "locked_retrospective",
                is_core_track=False,
                shift_scope=sh_scope,
                model_training_provenance="Experimental single-dose HTS replicates + Train-only Tanimoto s0",
                model_exposure="untouched_by_model",
            ),
        ))

    return pools, source_priors


# ---------------------------------------------------------------------------
# Extension 2 (Outside Core Headline Tables): `ProteinGym` Manual-Cutoff DMS
#   Strictly `DMS_binarization_method == "manual"` (zero arbitrary 50/50 medians!)
# ---------------------------------------------------------------------------

def build_proteingym_extension_splits(data_dir="data") -> tuple[list[BenchmarkPool], dict]:
    s_meta = pd.read_csv(os.path.join(data_dir, "confirmation", "DMS_substitutions.csv"))
    i_meta = pd.read_csv(os.path.join(data_dir, "confirmation", "DMS_indels.csv"))
    manual_subs = set(s_meta[s_meta["DMS_binarization_method"] == "manual"]["DMS_id"].astype(str))
    manual_indels = set(i_meta[i_meta["DMS_binarization_method"] == "manual"]["DMS_id"].astype(str))
    sub_seq_map = dict(zip(s_meta["DMS_id"].astype(str), s_meta["target_seq"].astype(str)))
    sub_uniprot_map = dict(zip(s_meta["DMS_id"].astype(str), s_meta["UniProt_ID"].astype(str)))
    ind_uniprot_map = dict(zip(i_meta["DMS_id"].astype(str), i_meta["UniProt_ID"].astype(str)))

    rule = POOL_RULES["proteingym"]
    dms_raw = {}
    for fn in ("dev.npz", "test.npz"):
        z = np.load(os.path.join(data_dir, "pools", fn), allow_pickle=False)
        for k in sorted(z.files):
            if k.endswith("__y") and k.startswith("protein_"):
                nm = k[:-3]
                if nm.endswith("_esm"):
                    continue
                dms_id = nm.removeprefix("protein_").removesuffix("_esm650")
                if dms_id not in manual_subs:
                    continue
                y_arr = z[nm + "__y"].astype(int)
                if len(y_arr) >= rule.min_pool_size and int(y_arr.sum()) >= rule.min_positives:
                    dms_raw[nm] = (dms_id, z[nm + "__s"].astype(float), y_arr)

    indel_models = ("Progen2_xlarge", "RITA_xl", "Tranception_L", "TranceptEVE_L", "Wavenet")
    indel_entries = []
    with zipfile.ZipFile(os.path.join(data_dir, "confirmation", "zero_shot_indels_scores.zip")) as zf:
        for fname in sorted(n for n in zf.namelist() if n.endswith(".csv")):
            assay = os.path.basename(fname)[:-4]
            if assay not in manual_indels:
                continue
            df = pd.read_csv(zf.open(fname), usecols=["mutated_sequence", "DMS_score_bin", *indel_models])
            y_bin = (df["DMS_score_bin"] == 1).astype(int)
            if len(df) < rule.min_pool_size or int(y_bin.sum()) < rule.min_positives:
                continue
            fam, _, taxon, is_vir = parse_protein_assay_meta(assay)
            rep_seq = str(df["mutated_sequence"].iloc[0])
            u_id = ind_uniprot_map.get(assay, fam)
            indel_entries.append((assay, fam, u_id, taxon, is_vir, rep_seq, df))

    # Build global UniProt + 5-mer sequence homology superclusters across ALL qualifying manual assays!
    all_keys = []
    all_seqs = []
    all_fams = []
    all_uniprots = []
    for nm, (dms_id, _, _) in sorted(dms_raw.items()):
        fam, _, _, _ = parse_protein_assay_meta(nm)
        all_keys.append(("sub", nm))
        all_seqs.append(sub_seq_map.get(dms_id, fam))
        all_fams.append(fam)
        all_uniprots.append(sub_uniprot_map.get(dms_id, fam))
    for assay, fam, u_id, _, _, rep_seq, _ in indel_entries:
        all_keys.append(("indel", assay))
        all_seqs.append(rep_seq)
        all_fams.append(fam)
        all_uniprots.append(u_id)

    seq_c = sequence_kmer_clusters(all_seqs, k=5, jaccard_threshold=0.08)
    uf_parent = {}

    def uf_find(x):
        uf_parent.setdefault(x, x)
        while uf_parent[x] != x:
            uf_parent[x] = uf_parent[uf_parent[x]]
            x = uf_parent[x]
        return x

    def uf_union(a, b):
        ra, rb = uf_find(a), uf_find(b)
        if ra != rb:
            if ra < rb:
                uf_parent[rb] = ra
            else:
                uf_parent[ra] = rb

    for idx_k in range(len(all_keys)):
        sc_node = f"SEQ5:{int(seq_c[idx_k])}"
        uf_union(sc_node, f"FAM:{all_fams[idx_k]}")
        uf_union(sc_node, f"UNIPROT:{all_uniprots[idx_k]}")

    key_to_sc = {
        all_keys[i]: "PROT_SC:" + uf_find(f"SEQ5:{int(seq_c[i])}")
        for i in range(len(all_keys))
    }

    indel_scs = {key_to_sc[("indel", e[0])] for e in indel_entries}
    viral_scs = set()
    for nm in dms_raw:
        _, _, _, is_vir = parse_protein_assay_meta(nm)
        if is_vir:
            viral_scs.add(key_to_sc[("sub", nm)])
    viral_scs -= indel_scs

    cellular_sub_scs = sorted(
        {key_to_sc[("sub", nm)] for nm in dms_raw} - indel_scs - viral_scs
    )
    cell_map = assign_clusters_to_tiers(
        cellular_sub_scs,
        weights=(0.20, 0.40, 0.40),
        tier_names=("Train", "Val-ID", "Test-ID"),
    )

    pools = []
    tr_s, tr_y = [], []
    for nm, (dms_id, s, y) in sorted(dms_raw.items()):
        sc = key_to_sc[("sub", nm)]
        if sc in indel_scs:
            # Homolog of a Test-OOD indel protein: hold out from substitution splits to keep 0 homolog overlap!
            continue
        tier = "Val-OOD" if sc in viral_scs else cell_map[sc]
        if tier == "Train":
            tr_s.append(_iqr_norm(s))
            tr_y.append(y)
            continue
        if tier == "Val-OOD":
            shift_ax, sh_scope, exp_tag = "viral_and_denovo_manual_dms_clades", "procedure_side", "tuned_on"
        elif tier == "Val-ID":
            shift_ax, sh_scope, exp_tag = "none (manual-cutoff cellular missense DMS)", "in_domain", "tuned_on"
        else:
            shift_ax, sh_scope, exp_tag = "none (held-out manual-cutoff cellular missense DMS)", "in_domain", "locked_retrospective"

        pools.append(BenchmarkPool(
            pool_id=nm,
            domain="proteingym",
            tier=tier,
            scores={"esm2_650m": s},
            primary_predictor="esm2_650m",
            lcb_predictor=None,
            y=y,
            y_final=None,
            systems=None,
            cluster_ids=np.full(len(y), sc, dtype=object),
            subsystem_closure=False,
            domain_baseline="esm2_650m",
            default_budget=100,
            leakage=LeakageCard(
                pool_id=nm,
                domain="proteingym",
                tier=tier,
                split_unit="uniprot_and_5mer_homology_cluster",
                ood_shift_axis=shift_ax,
                predictor_track="Unsupervised-PLM",
                pretraining_overlap="unsupervised_uniref_wildtype",
                target_labels_pre_draw=0,
                uses_source_labels=False,
                qe_holdout_firewalled=True,
                exposure=exp_tag,
                is_core_track=False,
                shift_scope=sh_scope,
                model_training_provenance="ESM-2 650M unsupervised masked language model on UniRef50",
                model_exposure="untouched_zero_shot_dms",
            ),
        ))

    for assay, _, _, _, _, _, df in indel_entries:
        sc = key_to_sc[("indel", assay)]
        y_i = df["DMS_score_bin"].astype(int).to_numpy()
        sc_i = {m: df[m].to_numpy(float) for m in indel_models}
        z_i = np.column_stack([_iqr_norm(sc_i[m]) for m in indel_models])
        sc_i["consensus_plm"] = z_i.mean(axis=1)
        sc_i["lcb_plm"] = lcb_score(z_i, lam=1.0, winsor_min=True)
        pid = f"indel_{assay}"
        pools.append(BenchmarkPool(
            pool_id=pid,
            domain="proteingym",
            tier="Test-OOD",
            scores=sc_i,
            primary_predictor="consensus_plm",
            lcb_predictor="lcb_plm",
            y=y_i,
            y_final=None,
            systems=None,
            cluster_ids=np.full(len(y_i), sc, dtype=object),
            subsystem_closure=False,
            domain_baseline="Wavenet",
            default_budget=100,
            leakage=LeakageCard(
                pool_id=pid,
                domain="proteingym",
                tier="Test-OOD",
                split_unit="uniprot_and_5mer_homology_cluster",
                ood_shift_axis="indel_mutation_modality_on_manual_cutoff_homologs (missense -> indels)",
                predictor_track="Unsupervised-PLM",
                pretraining_overlap="unsupervised_uniref_wildtype",
                target_labels_pre_draw=0,
                uses_source_labels=False,
                qe_holdout_firewalled=True,
                exposure="locked_single_run",
                is_core_track=False,
                shift_scope="procedure_side",
                model_training_provenance="ProGen2 / RITA / Tranception / TranceptEVE / WaveNet zero-shot PLMs",
                model_exposure="untouched_zero_shot_dms",
            ),
        ))

    source_priors = {}
    if tr_s:
        source_priors["proteingym"] = (np.concatenate(tr_s), np.concatenate(tr_y))
    return pools, source_priors


# ---------------------------------------------------------------------------
# Two-Part Prospective `Blind-QE` Manifest & Croissant 1.0 Exporter
# ---------------------------------------------------------------------------

def build_blind_qe_manifest_entries(dft_dir="dft") -> list[LeakageCard]:
    """Manifest cards for historical `dft/pool4.json` development splits and the fresh `9-12`-site Challenge."""
    return [
        LeakageCard(
            pool_id="blind_qe_dev",
            domain="crystal_stability",
            tier="Blind-QE-Dev",
            split_unit="novel_ternary_quaternary_chemsys",
            ood_shift_axis="historical_pool4_le8site_dev_split (dft/round4_exposure.zip; ineligible for Challenge)",
            predictor_track="MPtrj-Strict + Open-Foundation",
            pretraining_overlap="none (unrelaxed novel chemical systems)",
            target_labels_pre_draw=0,
            uses_source_labels=False,
            qe_holdout_firewalled=True,
            exposure="historical_partial_exposure_ineligible",
            is_hidden=True,
            is_core_track=True,
            shift_scope="model_side",
            model_training_provenance="Historical dft/pool4.json (5-6 Nov 2026 partial exposure on prior workstation; preserved for development)",
            model_exposure="pre_draw_orb_v3_mattersim_5m",
        ),
        LeakageCard(
            pool_id="blind_qe_challenge",
            domain="crystal_stability",
            tier="Blind-QE-Challenge",
            split_unit="novel_ternary_quaternary_chemsys",
            ood_shift_axis="historical_pool4_le8site_heldback_split (dft/round4_exposure.zip; ineligible for Challenge)",
            predictor_track="MPtrj-Strict + Open-Foundation",
            pretraining_overlap="none (unrelaxed novel chemical systems)",
            target_labels_pre_draw=0,
            uses_source_labels=False,
            qe_holdout_firewalled=True,
            exposure="historical_partial_exposure_ineligible",
            is_hidden=True,
            is_core_track=True,
            shift_scope="model_side",
            model_training_provenance="Historical dft/pool4.json (unresolved post-repair state on prior workstation; preserved for development)",
            model_exposure="pre_draw_orb_v3_mattersim_5m",
        ),
        LeakageCard(
            pool_id="blind_qe_prospective_challenge",
            domain="crystal_stability",
            tier="Blind-QE-Challenge-v2",
            split_unit="novel_9_to_12_site_chemsys_and_private_closure",
            ood_shift_axis="fresh_preregistered_9_to_12_site_gnome_prospective_qe_vc_relax (zero overlap with pool4/WBM/Alexandria/OQMD)",
            predictor_track="ORB-v3 + MatterSim-5M LCB",
            pretraining_overlap="none (firewalled 9-12 site GNoME cohort and <=12-site private subsystem closure)",
            target_labels_pre_draw=0,
            uses_source_labels=False,
            qe_holdout_firewalled=True,
            exposure="prospective_preregistered_single_run",
            is_hidden=False,
            is_core_track=True,
            shift_scope="model_side",
            model_training_provenance="Pre-registered prospective Quantum ESPRESSO vc-relax 4-arm Challenge (dft/challenge/registration.json)",
            model_exposure="pre_draw_orb_v3_mattersim_5m",
        ),
    ]


def build_blind_qe_manifest_entry(dft_dir="dft") -> LeakageCard:
    """Primary hidden `Blind-QE` manifest card (backward-compatible helper)."""
    return build_blind_qe_manifest_entries(dft_dir=dft_dir)[0]


def export_croissant_metadata(pools: list[BenchmarkPool], blind_cards, out_path: str) -> dict:
    """Write W3C / MLCommons Croissant 1.0 JSON-LD benchmark metadata."""
    cards_list = list(blind_cards) if isinstance(blind_cards, (list, tuple)) else [blind_cards]
    by_domain = {}
    for p in pools:
        by_domain.setdefault(p.domain, []).append(p)
    record_sets = []
    for dom, plist in sorted(by_domain.items()):
        tiers = sorted({p.tier for p in plist})
        exposures = sorted({p.leakage.exposure for p in plist})
        is_core = plist[0].leakage.is_core_track
        record_sets.append({
            "@type": "cr:RecordSet",
            "@id": f"#recordset-{dom}",
            "name": dom,
            "description": (
                f"{'Core track' if is_core else 'Extension track'} for {dom} "
                f"({len(plist)} open pools across {', '.join(tiers)}; min N={min(len(p.y) for p in plist)}, "
                f"min positives={min(int(p.y.sum()) for p in plist)}; exposures={','.join(exposures)})."
            ),
            "field": [
                {"@type": "cr:Field", "@id": f"#{dom}/pool_id", "name": "pool_id", "dataType": "sc:Text"},
                {"@type": "cr:Field", "@id": f"#{dom}/tier", "name": "tier", "dataType": "sc:Text"},
                {"@type": "cr:Field", "@id": f"#{dom}/cluster_id", "name": "cluster_id", "dataType": "sc:Text"},
                {"@type": "cr:Field", "@id": f"#{dom}/shift_scope", "name": "shift_scope", "dataType": "sc:Text"},
                {"@type": "cr:Field", "@id": f"#{dom}/scores", "name": "scores", "dataType": "sc:Float"},
                {"@type": "cr:Field", "@id": f"#{dom}/y", "name": "y", "dataType": "sc:Integer"},
            ],
        })
    for bc in cards_list:
        record_sets.append({
            "@type": "cr:RecordSet",
            "@id": f"#recordset-{bc.pool_id}",
            "name": bc.pool_id,
            "description": (
                f"Private prospective Quantum ESPRESSO vc-relax holdout split ({bc.tier}; "
                f"exposure={bc.exposure}; is_hidden={bc.is_hidden}; SHA-256 committed)."
            ),
            "field": [
                {"@type": "cr:Field", "@id": f"#{bc.pool_id}/candidate_id", "name": "candidate_id", "dataType": "sc:Text"},
                {"@type": "cr:Field", "@id": f"#{bc.pool_id}/scores", "name": "scores", "dataType": "sc:Float"},
            ],
        })
    doc = {
        "@context": {
            "@language": "en",
            "@vocab": "https://schema.org/",
            "cr": "http://mlcommons.org/croissant/",
            "sc": "https://schema.org/",
        },
        "@type": "sc:Dataset",
        "conformsTo": "http://mlcommons.org/croissant/1.0",
        "name": "AuditMatML-Bench",
        "version": "3.0.0",
        "description": (
            "Benchmark for trustworthy model-guided discovery under an experimental verification budget: "
            "'For a given model and verification budget, how many discoveries can you trust, and does that "
            "hold on data the model has not seen?' Comprises 4 core tracks (Crystal Stability across 26 models, "
            "OC20-Dense Adsorption Search, QMOF PBE->HSE06 Fidelity Escalation, and QMugs 509k Molecular Screening), "
            "2 extensions (MF-PCBA doubly-measured HTS and manual-cutoff ProteinGym), and a SHA-256 committed "
            "two-part prospective Blind-QE holdout."
        ),
        "license": "https://opensource.org/licenses/MIT",
        "distribution": [
            {
                "@type": "cr:FileObject",
                "@id": "split_manifest.csv",
                "name": "split_manifest.csv",
                "contentUrl": "results/auditbench/split_manifest.csv",
                "encodingFormat": "text/csv",
            },
            {
                "@type": "cr:FileObject",
                "@id": "leakage_cards.json",
                "name": "leakage_cards.json",
                "contentUrl": "results/auditbench/leakage_cards.json",
                "encodingFormat": "application/json",
            },
            {
                "@type": "cr:FileObject",
                "@id": "blind_qe_commitment.json",
                "name": "blind_qe_commitment.json",
                "contentUrl": "results/auditbench/blind_qe_commitment.json",
                "encodingFormat": "application/json",
            },
        ],
        "recordSet": record_sets,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(doc, f, indent=2)
    return doc


def prior_for_pool(pool: BenchmarkPool, priors: dict, matched_lcb: bool = False):
    """Return the matched `Train` source calibration `(s_src, y_src)` for `pool`."""
    suf = "_lcb" if matched_lcb else ""
    if pool.domain == "crystal_stability":
        base_k = "crystals_open" if "All-26-WBM" in pool.leakage.predictor_track else "crystals_mptrj"
    elif pool.domain == "adsorption_search":
        base_k = "oc20_chemisorb" if "chemisorb" in pool.pool_id else "oc20_adsorbml"
    elif pool.domain == "mof_escalation":
        base_k = "qmof_hse06_widegap" if "_widegap_" in pool.pool_id else "qmof_hse06_lowgap"
    elif pool.domain == "molecular_screening":
        base_k = "qmugs_highdipole" if "_highdipole_" in pool.pool_id else "qmugs_lowgap"
    elif pool.domain == "mf_pcba":
        base_k = "mf_pcba"
    elif pool.domain == "proteingym":
        base_k = "proteingym"
    else:
        return None
    if suf and (base_k + suf) in priors:
        return priors[base_k + suf]
    return priors.get(base_k)


def load_core_benchmark_splits(data_dir="data", scaling_dir="results/scaling", dft_dir="dft") -> tuple[list[BenchmarkPool], dict]:
    """Load strictly the 4 core headline tracks (`crystal_stability`, `adsorption_search`, `mof_escalation`, `molecular_screening`)."""
    c_pools, c_priors = build_crystal_stability_splits(data_dir, scaling_dir, dft_dir)
    o_pools, o_priors = build_oc20_dense_splits(data_dir)
    m_pools, m_priors = build_qmof_splits(data_dir)
    q_pools, q_priors = build_qmugs_splits(data_dir)
    pools = c_pools + o_pools + m_pools + q_pools
    priors = {**c_priors, **o_priors, **m_priors, **q_priors}
    verify_benchmark_invariants(pools)
    return pools, priors


def load_extension_splits(data_dir="data") -> tuple[list[BenchmarkPool], dict]:
    """Load the 2 extension tracks (`mf_pcba`, `proteingym`) kept outside core headline claims."""
    mf_pools, mf_priors = build_mf_pcba_extension_splits(data_dir)
    pg_pools, pg_priors = build_proteingym_extension_splits(data_dir)
    pools = mf_pools + pg_pools
    priors = {**mf_priors, **pg_priors}
    verify_benchmark_invariants(pools)
    return pools, priors


def load_all_benchmark_splits(data_dir="data", scaling_dir="results/scaling", dft_dir="dft", include_extensions: bool = True):
    """Load core tracks (and optionally extensions) and verify global zero-leakage & size invariants."""
    core_pools, core_priors = load_core_benchmark_splits(data_dir, scaling_dir, dft_dir)
    if not include_extensions:
        return core_pools, core_priors
    ext_pools, ext_priors = load_extension_splits(data_dir)
    pools = core_pools + ext_pools
    priors = {**core_priors, **ext_priors}
    verify_benchmark_invariants(pools)
    return pools, priors
