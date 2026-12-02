import pytest
from ase2sprkkr.common.warnings import DataValidityError
from ase2sprkkr.input_parameters.input_parameters import InputParameters


def parameters():
    p = InputParameters.create("BONDING")
    p.CONTROL.POTFIL = "molecule.pot"
    return p


@pytest.mark.parametrize("section,name,value", [
    ("TAU", "BZINT", "POINTS"), ("TAU", "MOL", False),
    ("MODE", "MODE", "NREL"), ("MODE", "MODE", "SREL"), ("MODE", "MODE", "SP-SREL"),
    ("ENERGY", "SPLITSS", True), ("ENERGY", "GRID", [3, 5]), ("ENERGY", "NE", [300, 30]),
])
def test_restrictions(section, name, value):
    p = parameters()
    p[section][name].set(value)
    with pytest.raises(DataValidityError):
        p.validate("save")


@pytest.mark.parametrize("value", [0, 1, -1])
def test_invalid_mesh(value):
    with pytest.raises(DataValidityError):
        parameters().ENERGY.NE = value
