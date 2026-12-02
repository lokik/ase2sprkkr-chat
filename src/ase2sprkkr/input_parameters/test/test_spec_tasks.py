"""Task-specific KKRSPEC default values and restrictions."""
import pytest
from ..input_parameters import InputParameters
from ...common.warnings import DataValidityError, DataValidityErrors


@pytest.fixture(params=["AIPES","BAND","CLPES","SPLEED"])
def p(request):
    p = InputParameters.create(request.param)
    p.CONTROL.POTFIL = "Fe.pot"
    return p


@pytest.mark.parametrize("p", ["CLPES"], indirect=True)
def test_single_core_state_bounds(p):
    p.ENERGY.NE.set([1])
    p.SPEC_CL.IE_ICST.set(7)
    with pytest.raises((DataValidityError, DataValidityErrors), match="state count"):
        p.validate("save")
