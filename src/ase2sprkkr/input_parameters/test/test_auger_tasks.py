import pytest
from ase2sprkkr.common.warnings import DataValidityError
from ase2sprkkr.input_parameters.input_parameters import InputParameters


@pytest.fixture(params=["APS", "NRAES"])
def task(request):
    return request.param


@pytest.fixture
def p(task):
    p = InputParameters.create(task)
    p.CONTROL.POTFIL = "Fe.pot"
    return p


def test_unsupported_sixth_shell(p):
    with pytest.raises(DataValidityError, match="TASK.CL"):
        p.TASK.CL = "6S"
