"""Cheap physical checks on candidate structures, computed before any DFT.

Every feature here is a function of the initial (unrelaxed) structure alone,
so it can enter the score, the working model, or a pre-audit filter without
touching the guarantee. Nothing from the DFT relaxation is used.
"""

import math

import numpy as np

COVALENT = None


def _covalent_radii():
    global COVALENT
    if COVALENT is None:
        from pymatgen.analysis.molecule_structure_comparator import CovalentRadius

        COVALENT = CovalentRadius.radius
    return COVALENT


def structure_features(structure):
    """Geometry, packing and charge-balance features of a pymatgen Structure."""
    from pymatgen.core import Element

    radii = _covalent_radii()
    species = [str(site.specie) for site in structure]
    n = len(structure)
    out = {"n_sites": n, "n_elements": len(set(species)), "vol_per_atom": structure.volume / n}

    # closest approach between any two atoms, relative to the sum of covalent radii
    if n > 1:
        dm = structure.distance_matrix
        np.fill_diagonal(dm, np.inf)
        rsum = np.array([[radii.get(a, 1.5) + radii.get(b, 1.5) for b in species] for a in species])
        ratio = dm / rsum
        out["min_dist_ratio"] = float(ratio.min())
    else:
        # one atom per cell: the nearest image is a lattice vector away
        a = min(np.linalg.norm(v) for v in structure.lattice.matrix)
        out["min_dist_ratio"] = float(a / (2 * radii.get(species[0], 1.5)))

    # share of the cell filled by atomic spheres
    spheres = sum(4 / 3 * math.pi * (Element(sp).atomic_radius or 1.5) ** 3 for sp in species)
    out["packing_fraction"] = float(spheres / structure.volume)

    comp = structure.composition
    try:
        guesses = comp.oxi_state_guesses(max_sites=-1)
    except Exception:
        guesses = ()
    out["charge_balanced"] = int(len(guesses) > 0)
    out["is_metal_only"] = int(all(Element(sp).is_metal for sp in species))
    return out


def spacegroup_from_wyckoff(label):
    """Space-group number from a Wyckoff label such as 'A3B_hP8_194_h_c:Ac-U'."""
    return int(label.split("_")[2])


def flags(features):
    """Boolean sanity flags from the feature dict. True means the check passed."""
    return {
        "ok_distance": features["min_dist_ratio"] >= 0.7,
        "ok_packing": 0.2 <= features["packing_fraction"] <= 1.1,
        "ok_charge": bool(features["charge_balanced"]) or bool(features["is_metal_only"]),
    }
