"""Native X-ray spectroscopy input contracts."""
import pytest
from ase2sprkkr.common.warnings import DataValidityError, DataValidityWarning
from ase2sprkkr.input_parameters.input_parameters import InputParameters


@pytest.fixture(params=["XAS", "XES", "XRS"])
def p(request):
    p = InputParameters.create(request.param)
    p.CONTROL.POTFIL = "Fe.pot"
    return p


@pytest.mark.parametrize("p", ["XAS"], indirect=True)
def test_nondipole_precedence(p):
    p.TASK.NONDIPE2 = p.TASK.NONDIPM1 = True
    with pytest.warns(DataValidityWarning, match="takes precedence"):
        p.validate("save")
