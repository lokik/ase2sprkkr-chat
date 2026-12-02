"""Task-specific KKRSPEC default values and restrictions."""
import numpy as np
import pytest
from ..input_parameters import InputParameters
from ...common.warnings import DataValidityError, DataValidityErrors


@pytest.fixture(params=["AIPES","BAND","CLPES","SPLEED"])
def p(request):
    p = InputParameters.create(request.param)
    p.CONTROL.POTFIL = "Fe.pot"
    return p


@pytest.mark.parametrize("p,values", [
    ("AIPES", {"ENERGY.EWORK_EV":5., "SPEC_PH.EPHOT":1253.6}),
    ("BAND", {"SPEC_EL.K1":[1.,0.], "SPEC_EL.NK1":20, "SPEC_BAND.CALC_TRANS_PROB":True}),
], indirect=["p"])
def test_explicit_options(p, values):
    p.set(values)
    text = p.to_string()
    q = p._definition.read_from_string(text)
    for option,value in values.items():
        section,name = option.split(".")
        np.testing.assert_equal(q[section][name](), value)


@pytest.mark.parametrize("p", ["CLPES"], indirect=True)
def test_single_core_state_bounds(p):
    p.ENERGY.NE.set([1])
    p.SPEC_CL.IE_ICST.set(7)
    with pytest.raises((DataValidityError, DataValidityErrors), match="state count"):
        p.validate("save")
