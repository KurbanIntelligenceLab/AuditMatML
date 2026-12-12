import pytest

pytest.importorskip("pymatgen")

from pymatgen.core import Lattice, Structure

from auditmatml.physics import flags, spacegroup_from_wyckoff, structure_features


def rocksalt(a=5.64):
    return Structure.from_spacegroup("Fm-3m", Lattice.cubic(a), ["Na", "Cl"], [[0, 0, 0], [0.5, 0, 0]])


def test_rocksalt_passes_every_check():
    f = structure_features(rocksalt())
    assert f["n_sites"] == 8 and f["n_elements"] == 2
    assert 0.9 < f["min_dist_ratio"] < 1.3
    assert f["charge_balanced"] == 1
    assert all(flags(f).values())


def test_squashed_cell_fails_distance_check():
    f = structure_features(rocksalt(a=2.0))
    assert f["min_dist_ratio"] < 0.5
    assert not flags(f)["ok_distance"]
    assert f["packing_fraction"] > 1.1


def test_unbalanced_composition_fails_charge_check():
    s = Structure.from_spacegroup("Fm-3m", Lattice.cubic(5.6), ["Na", "Cl"], [[0, 0, 0], [0.5, 0, 0]])
    s.replace_species({"Na": "Mg"})  # Mg2+ with Cl- in 1:1 ratio cannot balance
    f = structure_features(s)
    assert f["charge_balanced"] == 0
    assert not flags(f)["ok_charge"]


def test_single_atom_cell_uses_lattice_distance():
    bcc = Structure(Lattice.cubic(2.87), ["Fe"], [[0, 0, 0]])
    f = structure_features(bcc)
    assert f["min_dist_ratio"] > 0.9
    assert f["is_metal_only"] == 1


def test_spacegroup_parse():
    assert spacegroup_from_wyckoff("A3B_hP8_194_h_c:Ac-U") == 194
