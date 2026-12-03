import pytest
from ase.build import bulk

from ...sprkkr.calculator import SPRKKR
from ...sprkkr.sprkkr_atoms import SPRKKRAtoms
from ..potentials import Potential


def test_occupancy_is_written_to_potential(tmp_path):
    atoms = SPRKKRAtoms.promote_ase_atoms(bulk("Cu", a=3.6))
    atoms.sites[0].occupation.set({"Cu": 0.75, "Ni": 0.25})

    _, _, potential_file, _ = SPRKKR(atoms=atoms, empty_spheres=False).save_input(
        potential_file="Cu.pot", directory=tmp_path,
    )
    restored = Potential.from_file(potential_file).atoms.sites[0].occupation
    concentrations = {str(symbol): concentration for symbol, concentration in restored.items()}
    assert concentrations == pytest.approx({"Cu": 0.75, "Ni": 0.25})
