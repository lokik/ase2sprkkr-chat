"""DOS input regressions; no numerical solver execution."""
import pytest
from ..input_parameters import InputParameters
from ...common.warnings import DataValidityError, DataValidityErrors

ERRORS = (DataValidityError, DataValidityErrors)


def parameters():
    p = InputParameters.create("DOS")
    p.CONTROL.POTFIL.set("Fe.pot")
    return p


@pytest.mark.parametrize("grid", [2,3])
def test_single_point_unsafe(grid):
    p = parameters()
    p.ENERGY.GRID.set([grid])
    p.ENERGY.NE.set([1])
    with pytest.raises(ERRORS, match="two energy"):
        p.validate("save")
    p.ENERGY.GRID.set([0])
    p.validate("save")


def test_relative_bounds():
    p = parameters()
    p.ENERGY.EMINEV.set(-10.)
    p.ENERGY.EMAXEV.set(5.)
    text = p.to_string()
    assert "EMINEV=-10.0" in text and "EMAXEV=5.0" in text
    assert "EMIN=" not in text and "EMAX=" not in text
    p._definition.read_from_string(text).validate("save")
