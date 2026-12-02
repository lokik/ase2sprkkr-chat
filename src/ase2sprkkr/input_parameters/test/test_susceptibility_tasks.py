"""CHILANDAU grammar and source-derived constraints; no solver execution."""
import pytest
from ..input_parameters import InputParameters
from ...common.warnings import DataValidityError, DataValidityErrors


@pytest.fixture(params=["CHI", "CHILANDAU"])
def p(request):
    p = InputParameters.create(request.param)
    p.CONTROL.POTFIL.set("Fe.pot")
    return p


@pytest.mark.parametrize("p", ["CHILANDAU"], indirect=True)
def test_exclusive_selectors(p):
    p.TASK.SELECT.set(["Fe"])
    p.TASK.EXCLUDE.set(["Co"])
    with pytest.raises((DataValidityError, DataValidityErrors), match="mutually exclusive"):
        p.validate("save")
