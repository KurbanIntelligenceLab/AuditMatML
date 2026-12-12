"""WBM labels and per-model scores from Matbench Discovery.

Column names follow MbdKey in matbench_discovery.enums. Downloads happen only in
load_wbm_summary and load_model_predictions, which need the `data` extra.
"""

COL_EACH = "e_above_hull_mp2020_corrected_ppd_mp"
COL_E_FORM = "e_form_per_atom_mp2020_corrected"
COL_UNIQUE = "unique_prototype"


def wbm_step(material_id):
    return int(material_id.split("-")[1])


def build_frame(df, pred_col, unique_only=True):
    """Add step and predicted energy above the fixed MP hull.

    Energy above a fixed hull is linear in formation energy with unit slope, so
    the prediction is the DFT value shifted by the formation-energy error.
    """
    out = df[df[COL_UNIQUE]].copy() if unique_only else df.copy()
    out["step"] = out["material_id"].map(wbm_step)
    out["each_pred"] = out[COL_EACH] + out[pred_col] - out[COL_E_FORM]
    return out.dropna(subset=["each_pred", COL_EACH])


def campaign_arrays(frame, steps=(4, 5), threshold=0.0):
    """Scores (higher is more stable), stable labels and ids for the chosen steps."""
    part = frame[frame["step"].isin(steps)]
    y = (part[COL_EACH] <= threshold).to_numpy(dtype=int)
    return -part["each_pred"].to_numpy(dtype=float), y, part["material_id"].to_numpy()


def pred_column(columns):
    """The formation-energy prediction column of a Matbench Discovery file."""
    hits = [c for c in columns if "e_form_per_atom" in c and "uncorrected" not in c]
    if len(hits) != 1:
        raise ValueError(f"expected one prediction column, found {hits}")
    return hits[0]


def load_local(data_dir):
    """WBM summary plus every model in data_dir/preds, unique prototypes only.

    Returns a frame indexed by material_id with step, the label column and one
    each_pred_<model> column per file. Missing predictions stay NaN.
    """
    import glob
    import os

    import pandas as pd

    df = pd.read_csv(os.path.join(data_dir, "wbm", "wbm-summary.csv.gz"))
    df = df[df[COL_UNIQUE]].set_index("material_id")
    df["step"] = [wbm_step(i) for i in df.index]
    for path in sorted(glob.glob(os.path.join(data_dir, "preds", "*.csv.gz"))):
        name = os.path.basename(path).replace(".csv.gz", "")
        p = pd.read_csv(path).set_index("material_id")
        pred = p[pred_column(p.columns)].reindex(df.index)
        df[f"each_pred_{name}"] = df[COL_EACH] + pred - df[COL_E_FORM]
    return df


def model_names(frame):
    return [c.replace("each_pred_", "") for c in frame.columns if c.startswith("each_pred_")]


def load_wbm_summary():
    import pandas as pd
    from matbench_discovery.enums import DataFiles

    return pd.read_csv(DataFiles.wbm_summary.path)


def load_model_predictions(model_name):
    """Return the model's discovery predictions as a data frame indexed by material_id."""
    import pandas as pd
    from matbench_discovery.enums import Model

    path = str(Model[model_name].discovery_path)
    reader = pd.read_json if path.endswith((".json", ".json.gz")) else pd.read_csv
    return reader(path).set_index("material_id")
