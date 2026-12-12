import numpy as np
import pytest

pytest.importorskip("pymatgen")

from auditmatml.hull import ReferenceHull, chemsys


def test_chemsys_is_sorted_and_reduced():
    assert chemsys("Cl2 Na2") == "Cl-Na"
    assert chemsys("Fe2O3") == "Fe-O"


def test_binary_hull_distances():
    # reference: AB at -1 eV/atom; queries: AB at -1 (on hull), A3B at -0.3, AB at -0.5
    ref = ReferenceHull(["A1 B1"], [-1.0])
    e = ref.e_above_hull(["A1 B1", "A3 B1", "A1 B1"], [-1.0, -0.3, -0.5])
    assert e[0] == pytest.approx(0.0, abs=1e-9)
    # hull at A3B composition: linear between A (0) and AB (-1) is -0.5
    assert e[1] == pytest.approx(0.2, abs=1e-9)
    assert e[2] == pytest.approx(0.5, abs=1e-9)


def test_adding_a_competitor_can_only_raise_hull_distance():
    before = ReferenceHull(["A1 B1"], [-1.0]).e_above_hull(["A1 B3"], [-0.6])[0]
    after = ReferenceHull(["A1 B1", "A1 B2"], [-1.0, -0.9]).e_above_hull(["A1 B3"], [-0.6])[0]
    assert before == pytest.approx(-0.1, abs=1e-9)  # below the AB-only hull
    assert after == pytest.approx(0.075, abs=1e-9)  # above once AB2 joins


def test_ternary_query_uses_binary_references():
    ref = ReferenceHull(["A1 B1", "B1 C1"], [-1.0, -1.0])
    e = ref.e_above_hull(["A1 B2 C1"], [-0.9])
    assert np.isfinite(e[0]) and e[0] == pytest.approx(0.1, abs=1e-9)
