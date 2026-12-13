"""SCF native algorithm and input-domain regressions."""
import io
import numpy as np
import pytest
from ..input_parameters import InputParameters
from ...common.warnings import DataValidityError, DataValidityErrors


def parameters():
    p = InputParameters.create("SCF")
    p.CONTROL.POTFIL.set("Fe.pot")
    return p


def test_cluster_centre_object_references_are_written_as_native_numbers():
    from ...sprkkr.sprkkr_atoms import SPRKKRAtoms

    atoms = SPRKKRAtoms(
        "FeNi", positions=[[0, 0, 0], [1, 1, 1]], cell=[3, 3, 3],
        pbc=True, symmetry=False,
    )
    atoms.sites[0].occupation = {"Fe": 0.5, "Co": 0.5}
    p = parameters()
    for option, value, expected in (("IQCNTR", atoms.sites[1], 2),
                                    ("ITCNTR", atoms.sites[1].occupation.atomic_type("Ni"), 3)):
        p.TAU[option].set(value)
        with pytest.raises(ValueError, match="requires atoms"):
            p.save_to_file(io.StringIO())
        for selected, number in ((value, expected), (1, 1)):
            p.TAU[option].set(selected)
            output = io.StringIO()
            p.save_to_file(output, atoms)
            assert p._definition.read_from_string(output.getvalue()).TAU[option]() == number
        p.TAU[option].clear()


def test_cluster_site_reference_follows_2d_potfil_order_on_each_write():
    from ase.cell import Cell
    from ase.units import Bohr
    from ...potentials.potential_base import Potential
    from ...sprkkr.atoms_region import AtomsRegion
    from ...sprkkr.sprkkr_atoms import SPRKKRAtoms

    atoms = SPRKKRAtoms(
        "Fe4", positions=[[0, 0, 1], [0, 0, 0], [0, 0, 2], [0, 0, 4]],
        cell=[2, 2, 6], pbc=(True, True, False), symmetry=False,
    )
    atoms.set_regions([
        AtomsRegion("left", slice(0, 2), Cell.new([2, 2, 2])),
        AtomsRegion("central", slice(2, 3), Cell.new([2, 2, 2]), pbc=(True, True, False)),
        AtomsRegion("right", slice(3, 4), Cell.new([2, 2, 2])),
    ])
    p = parameters()
    p.TAU.IQCNTR = atoms.sites[0]
    p.set_from_atoms(atoms)
    assert p.TAU.IQCNTR.result == 2
    potential = Potential.from_atoms(atoms)
    potential.set_from_atoms()
    positions = potential.SITES.SCALED_ATOMIC_POSITIONS()
    scale = potential.LATTICE.ALAT() * Bohr * potential.SITES.BASSCALE()
    np.testing.assert_allclose(positions * scale, atoms.positions[[1, 0, 2, 3]])
    np.testing.assert_allclose(positions[p.TAU.IQCNTR.result - 1] * scale, atoms.positions[0])

    atoms.positions[0, 2] = -1
    p.set_from_atoms(atoms)
    assert p.TAU.IQCNTR.result == 1
    potential.set_from_atoms()
    positions = potential.SITES.SCALED_ATOMIC_POSITIONS()
    np.testing.assert_allclose(positions * scale, atoms.positions)


def test_xc_metadata_follow_selected_functional():
    import pickle

    p = parameters()
    vxc = p.SCF.VXC
    assert (vxc.jacobs_ladder(), vxc.libxc_name()) == ("LDA", "LDA_C_VWN")
    vxc.set("PBE")
    q = pickle.loads(pickle.dumps(p))
    assert (q.SCF.VXC.jacobs_ladder(), q.SCF.VXC.libxc_name()) == ("GGA", "GGA_X_PBE")
    vxc.set("MBJ")
    assert (vxc.jacobs_ladder(), vxc.libxc_name()) == ("metaGGA", "MGGA_X_BJ06")


@pytest.mark.parametrize("option", ["MIX", "MIXOP", "TOL"])
def test_positive_mixing_parameters(option):
    p = parameters()
    with pytest.raises((DataValidityError, DataValidityErrors, ValueError)):
        p.SCF[option].set(0.)


@pytest.mark.parametrize("option,value", [
    ("SCF.ALG", "PULAY"), ("SCF.NITER", 0),
    ("SCF.ISTBRY", 0), ("SCF.ITDEPT", 2), ("SCF.ITDEPT", 41),
])
def test_scf_input_domain(option, value):
    p = parameters()
    p.validate("save")
    with pytest.raises((DataValidityError, DataValidityErrors, ValueError)):
        p.set({option: value})
        p.validate("save")


def test_tcheby_requires_asa():
    p = parameters()
    p.SCF.ALG = "TCHEBY"
    p.validate("save")
    p.SCF.FULLPOT = True
    with pytest.raises((DataValidityError, DataValidityErrors), match="TCHEBY"):
        p.validate("save")
