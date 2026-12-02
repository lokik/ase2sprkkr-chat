import pytest
from ase2sprkkr.common.warnings import DataValidityError
from ase2sprkkr.input_parameters.input_parameters import InputParameters


def parameters():
    p = InputParameters.create("VBPES")
    p.CONTROL.POTFIL = "Fe.pot"
    return p


def test_custom_geometry_round_trip():
    p = parameters()
    p.TASK.GEOMETRY = 3
    with pytest.raises(DataValidityError, match="Custom geometry"):
        p.validate("save")
    p.TASK.TETPH = 45.
    with pytest.raises(DataValidityError, match="requires PHIPH"):
        p.validate("save")
    p.TASK.set({"PHIPH": 90., "ImEFIN": .02})
    text = p.to_string(validate=True)
    assert p._definition.read_from_string(text).to_string() == text
