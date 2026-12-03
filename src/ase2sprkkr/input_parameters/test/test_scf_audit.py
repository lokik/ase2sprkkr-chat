"""SCF native algorithm and input-domain regressions."""
import io
import pickle
import numpy as np
import pytest
from ..input_parameters import InputParameters
from ...common.warnings import DataValidityError, DataValidityErrors, DataValidityWarning


def parameters():
    p = InputParameters.create("SCF")
    p.CONTROL.POTFIL.set("Fe.pot")
    return p


@pytest.mark.parametrize("algorithm", ["ANDERSON", "TCHEBY"])
def test_algorithms_roundtrip(algorithm):
    p = parameters()
    p.SCF.ALG.set(algorithm)
    q = p._definition.read_from_file(io.StringIO(p.to_string()))
    assert q.SCF.ALG() == algorithm
    assert pickle.loads(pickle.dumps(q)).to_string() == q.to_string()
    if algorithm == "TCHEBY":
        q.SCF.FULLPOT.set(True)
        with pytest.raises((DataValidityError, DataValidityErrors), match="TCHEBY"):
            q.validate("save")

        with pytest.warns(DataValidityWarning, match="Requires Broyden"):
            p.set({"SCF.ITDEPT": 20, "SCF.MIXOP": -1.})
        assert not p.SCF.ISTBRY.is_applicable() and not p.SCF.ITDEPT.is_applicable()
        assert any(type(i) is DataValidityWarning and i.path == ("SCF", "ITDEPT")
                   for i in p.validate("setup", report_invalid="ignore"))
        assert p.copy().SCF.ITDEPT() == 20
        native = p.to_string(validate=False)
        assert "ITDEPT=20" in native and "MIXOP=" not in native
        p.SCF.ALG.set("ANDERSON", report_invalid="ignore")
        assert p.SCF.ITDEPT.is_applicable() and p.SCF.ITDEPT() == 20
        p.MODE.OP = "BROOKS"
        with pytest.raises(DataValidityError, match="SCF.MIXOP"):
            p.validate("setup")


def test_shared_applicability_and_conflicting_integration():
    p = parameters()
    p.TAU.BZINT = "WEYL"
    assert p.TAU.NKMIN.is_applicable() and p.TAU.NKTAB.is_applicable()
    p.TAU.NKTAB = 400
    native = p.to_string()
    assert "NKTAB=400" in native and "NKMIN=" not in native and "NKMAX=" not in native
    q = p._definition.read_from_string(native)
    assert q.TAU.NKTAB() == q.TAU.NKMAX() == 400 and q.TAU.NKMIN() == 300
    assert not q.TAU.NKMIN.is_set() and not q.TAU.NKMAX.is_set()
    with pytest.warns(DataValidityWarning, match="Weyl without explicit bounds"):
        p.TAU.NKMIN = 100
    native = p.to_string(validate=False)
    assert "NKMIN=100" in native and "NKMAX=500" in native and "NKTAB=" not in native
    with pytest.warns(DataValidityWarning, match="BZINT conflicts"):
        p.TAU.CLUSTER = True
    assert p.TAU.NKMIN.is_applicable() and not p.TAU.IQCNTR.is_applicable()
    assert p.TAU.BZINT() == "WEYL"
    for why in ("setup", "save"):
        with pytest.raises(DataValidityError, match="BZINT conflicts"):
            p.validate(why)
    p.TAU.BZINT = "CLUSTER"
    p.set({"TAU.NSHLCLU": 3, "TAU.CLURAD": 2.0}, report_invalid="ignore")
    assert not p.TAU.CLURAD.is_applicable() and p.copy().TAU.CLURAD() == 2.0
    p.set({"MODE.OP": "DMFT", "MODE.UEFF": [2.]}, report_invalid="ignore")
    assert p.MODE.UEFF.is_applicable() and p.MODE.EREF.is_applicable()
    p.set({"MODE.OP": "NONE", "MODE.MODE": "SREL"}, report_invalid="ignore")
    assert not p.MODE.UEFF.is_applicable() and not p.SCF.MSPIN.is_applicable()


def test_single_point_rectangular_mesh():
    p = parameters()
    p.ENERGY.GRID.set([3])
    p.ENERGY.NE.set([1])
    with pytest.raises((DataValidityError, DataValidityErrors), match="NE>=2"):
        p.validate("save")


@pytest.mark.parametrize("option, expected", [("IQCNTR", 2), ("ITCNTR", 3)])
def test_cluster_centre_object_references_are_written_as_native_numbers(option, expected):
    from ...sprkkr.sprkkr_atoms import SPRKKRAtoms

    atoms = SPRKKRAtoms(
        "FeNi", positions=[[0, 0, 0], [1, 1, 1]], cell=[3, 3, 3],
        pbc=True, symmetry=False,
    )
    atoms.sites[0].occupation = {"Fe": 0.5, "Co": 0.5}
    value = (atoms.sites[1] if option == "IQCNTR"
             else atoms.sites[1].occupation.atomic_type("Ni"))
    p = parameters()
    p.TAU[option].set(value)
    with pytest.raises(ValueError, match="requires atoms"):
        p.save_to_file(io.StringIO())
    output = io.StringIO()
    p.save_to_file(output, atoms)
    parsed = p._definition.read_from_string(output.getvalue())
    assert parsed.TAU[option]() == expected
    # Replacing a reference with a numeric input must still work.
    p.TAU[option].set(1)
    output = io.StringIO()
    p.save_to_file(output, atoms)
    assert p._definition.read_from_string(output.getvalue()).TAU[option]() == 1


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
