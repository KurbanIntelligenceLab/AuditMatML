import numpy as np
import pandas as pd

from auditmatml.data import COL_EACH, COL_E_FORM, COL_UNIQUE, build_frame, campaign_arrays, wbm_step


def frame():
    return pd.DataFrame(
        {
            "material_id": ["wbm-1-1", "wbm-2-5", "wbm-4-9", "wbm-5-3", "wbm-5-4"],
            COL_EACH: [0.1, -0.2, 0.0, 0.3, -0.1],
            COL_E_FORM: [-1.0, -2.0, -1.5, -0.5, -0.7],
            COL_UNIQUE: [True, True, True, True, False],
            "pred": [-1.1, -1.9, -1.6, -0.4, -0.7],
        }
    )


def test_step_parses_material_id():
    assert wbm_step("wbm-3-1042") == 3


def test_predicted_hull_energy_shifts_true_by_formation_error():
    out = build_frame(frame(), "pred")
    row = out.set_index("material_id").loc["wbm-1-1"]
    assert np.isclose(row["each_pred"], 0.1 + (-1.1 + 1.0))


def test_unique_prototypes_only_by_default():
    assert "wbm-5-4" not in set(build_frame(frame(), "pred")["material_id"])
    assert "wbm-5-4" in set(build_frame(frame(), "pred", unique_only=False)["material_id"])


def test_campaign_arrays_label_and_sign():
    s, y, ids = campaign_arrays(build_frame(frame(), "pred"), steps=(4, 5))
    assert list(ids) == ["wbm-4-9", "wbm-5-3"]
    assert list(y) == [1, 0]
    assert np.allclose(s, [0.1, -0.4])  # high score means low predicted e_hull


def test_pred_column_picks_the_corrected_formation_energy():
    from auditmatml.data import pred_column

    assert pred_column(["material_id", "grace_energy", "e_form_per_atom_grace", "e_form_per_atom_grace_uncorrected"]) == "e_form_per_atom_grace"
    assert pred_column(["x", "pred_e_form_per_atom_esen"]) == "pred_e_form_per_atom_esen"
