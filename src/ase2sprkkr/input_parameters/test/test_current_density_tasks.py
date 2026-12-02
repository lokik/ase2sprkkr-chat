import pytest
from ase2sprkkr.common.warnings import DataValidityError
from ase2sprkkr.input_parameters.input_parameters import InputParameters


def test_diagnostic_channel_capacity():
    p = InputParameters.create("JALF")
    p.CONTROL.POTFIL = "Fe.pot"
    p.SITES.NL = [2]
    with pytest.raises(DataValidityError, match="three channels"):
        p.validate("save")
    p.SITES.NL = [3]
    p.validate("save")
