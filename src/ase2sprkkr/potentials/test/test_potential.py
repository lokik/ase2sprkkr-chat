import io
import pickle
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms
from ase.spacegroup import crystal

from ..potential_sections import PotentialSection
from ..potentials import Potential


EXAMPLES = Path(__file__).parent.parent / "examples"


class TestPotential:
    @pytest.mark.smoke
    def test_potential_round_trip(self):
        a = 5.64
        atoms = crystal(
            ["Na", "Cl"],
            [(0, 0, 0), (0.5, 0.5, 0.5)],
            spacegroup=225,
            cellpar=[a, a, a, 90, 90, 90],
        )

        potential = Potential.from_atoms(atoms)
        potential.atoms.symbols[0] = "K"
        output = io.StringIO()
        potential.save_to_file(output)
        output.seek(0)
        restored = Potential.from_file(output)

        assert restored.atoms is not None
        np.testing.assert_allclose(restored.atoms.cell, potential.atoms.cell)
        np.testing.assert_allclose(restored.atoms.positions, potential.atoms.positions)
        assert str(restored.atoms.symbols) == str(potential.atoms.symbols)

    def test_single_type_and_attached_electronic_state(self):
        potential = Potential.from_file(EXAMPLES / "Au_single_type.pot")
        expected = potential.atoms
        target = Atoms(numbers=expected.numbers, positions=expected.positions)
        assert potential.update_atoms(target) is target
        np.testing.assert_allclose(target.positions, expected.positions)

        wrong_count = Atoms("Au" * (len(expected) + 1))
        replacement = potential.update_atoms(wrong_count)
        assert replacement is not wrong_count
        assert len(replacement) == len(expected)
        np.testing.assert_allclose(replacement.positions, expected.positions)

        class RejectPositions(FixAtoms):
            def adjust_positions(self, atoms, newpositions):
                raise ValueError("positions rejected by constraint")

        target.set_constraint(RejectPositions(indices=[0]))
        with pytest.raises(ValueError, match="positions rejected by constraint"):
            potential.update_atoms(target)

        assert potential.atoms is expected
        site = potential.atoms.sites[0]
        atomic_type = site.atomic_type(0)
        row = potential.TYPES.DATA()[0]
        assert atomic_type.symbol == row["TXT"]
        assert atomic_type.atomic_number == row["ZT"]
        assert atomic_type.n_core == row["NCORT"]
        assert atomic_type.n_valence == row["NVALT"]
        assert atomic_type.n_semicore == row["NSEMCORSHLT"]
        np.testing.assert_allclose(
            site.site_type.mesh.to_tuple(), tuple(potential.MESH_INFORMATION.DATA()[0])
        )
        np.testing.assert_allclose(
            site.site_type.reference_system.to_tuple(), tuple(potential["REFERENCE SYSTEM"].DATA()[0])
        )
        atoms = potential.atoms
        assert atoms.sprkkr_is_scf_converged()
        atoms.sprkkr_scf["SCFSTATUS"] = "START"
        assert atoms.sprkkr_is_scf_converged()
        copied = atoms.copy()
        assert copied.sprkkr_scf is not atoms.sprkkr_scf
        assert copied.sprkkr_scf["EF"] == atoms.sprkkr_scf["EF"]
        copied.sprkkr_scf["EF"] = 1.23
        assert copied.sprkkr_scf["EF"] != atoms.sprkkr_scf["EF"]
        assert copied.has_potential()
        assert copied.potential is not potential
        assert copied.sprkkr_is_scf_converged()
        for status in ("ITR", "ITR-BULK", "ITR-L-BULK", "ITR-R-BULK", "ITR-I-ZONE"):
            atoms.sprkkr_scf["SCFSTATUS"] = status
            assert not atoms.sprkkr_is_scf_converged()

    def test_2d(self, tmp_path):
        potential = Potential.from_file(EXAMPLES / "GeTe.pot")
        atoms = potential.atoms
        assert str(atoms.symbols) == "GeXTeX" * 8 + "GeXTeX13"
        assert len(atoms.regions["left"]) == len(atoms.regions["right"]) == 4
        # Real 2D structure round trip; calculator preparation and TAU
        # integration are exercised in the calculator's 2D scenario.
        path = tmp_path / "roundtrip.pot"
        potential.save_to_file(path)
        restored = Potential.from_file(path).atoms
        np.testing.assert_allclose(atoms.cell, restored.cell)
        np.testing.assert_allclose(atoms.positions, restored.positions)
        assert str(atoms.symbols) == str(restored.symbols)
        for side in ("left", "right"):
            assert len(restored.regions[side]) == 4
            np.testing.assert_allclose(atoms.regions[side].cell, restored.regions[side].cell)

    def test_examples(self):
        potential_files = list(EXAMPLES.glob("*.pot"))
        assert len(potential_files) >= 2
        host = Potential.from_file(EXAMPLES / "Fe3CoFe3.host.pot")

        for path in potential_files:
            potential = (
                Potential.from_file(path, host=host)
                if Potential.is_cluster_file(path)
                else Potential.from_file(path)
            )
            assert isinstance(potential, Potential)
            assert potential.atoms.positions.shape[0] > 0

    def test_sequence(self):
        potential = Potential()
        option = potential.HEADER.FORMAT
        option_class = type(option)

        assert potential.HEADER.FORMAT.VERSION == 9
        potential.HEADER.FORMAT.VERSION = 5
        assert potential.HEADER.FORMAT.VERSION == 5
        potential.HEADER.FORMAT[0] = 8
        assert potential.HEADER.FORMAT.VERSION == 8
        assert type(potential.HEADER.FORMAT.DATE) is datetime
        assert type(potential.HEADER.FORMAT[1]) is datetime

        restored = pickle.loads(pickle.dumps(option))
        assert type(restored) is option_class
        assert restored.VERSION == 8
        assert type(restored.DATE) is datetime

    def test_reset(self):
        potential = Potential.from_file(EXAMPLES / "fp_new.pot")
        potential.atoms.sites[0].mesh.r1 = 1.0
        potential.MESH_INFORMATION.DATA()[0][0] = 2.0
        assert potential.SCF_INFO.SCFSTATUS() != "START"

        # reset() clears non-mandatory potential properties but keeps the
        # mandatory structural information.
        potential.reset()
        assert potential.atoms.sites[0].mesh.r1 == 2.0
        assert potential.MESH_INFORMATION.DATA()[0][0] == 2.0
        assert len(potential.CHARGE) == 6
        assert len(potential.POTENTIAL) == 6
        assert isinstance(potential.LATTICE, PotentialSection)
        assert potential.SCF_INFO.SCFSTATUS() == "START"

        potential.atoms.sprkkr_reset_potential()
        assert potential.MESH_INFORMATION.DATA()[0][0] == potential.atoms.sites[0].mesh.r1
        assert potential.atoms.sites[0].mesh.r1 != 1.0
        assert potential.MESH_INFORMATION.DATA()[0][0] != 2.0
        assert potential.SCF_INFO.SCFSTATUS() == "START"
        assert len(potential.POTENTIAL) == 0
        assert len(potential.CHARGE) == 0
        assert len(potential.MOMENTS) == 0
        assert not potential.atoms.sprkkr_is_scf_converged()
        assert all(
            atomic_type.potential is None
            and atomic_type.charge is None
            and atomic_type.moments is None
            for site in potential.atoms.sites
            for atomic_type in site.occupation.atomic_types()
        )


@pytest.mark.parametrize("mode,field", [
    ("BROOKS", "vector_potential"),
    ("BREIT", "breit_potential"),
    ("DMFT", None),
])
def test_periodic_orbital_blocks_round_trip_through_atomic_type(mode, field):
    potential = Potential.from_file(EXAMPLES / "Au_single_type.pot")
    potential.atoms.sprkkr_scf["ORBPOL"] = "NONE" if mode == "BREIT" else mode
    potential.atoms.sprkkr_scf["BREITINT"] = mode == "BREIT"
    typ = potential.atoms.sites[0].atomic_type(0)
    typ.lopt = 2 if mode != "BREIT" else None
    if field is not None:
        shape = (2, len(typ.mesh)) if mode == "BROOKS" else (3, 2, len(typ.mesh))
        values = np.arange(np.prod(shape), dtype=float).reshape(shape)
        setattr(typ, field, values)
    output = io.StringIO()
    potential.save_to_file(output)
    restored = Potential.from_string(output.getvalue()).atoms.sites[0].atomic_type(0)
    assert restored.lopt == typ.lopt
    if field is not None:
        np.testing.assert_array_equal(getattr(restored, field).raw_value, values)
        assert getattr(restored, field).mesh is restored.mesh
