"""MECHECK syntax and source-specific diagnostic restrictions."""
import numpy as np
import pytest
from ase2sprkkr.common.warnings import DataValidityError, DataValidityWarning
from ase2sprkkr.input_parameters.input_parameters import InputParameters

# Round-trip tests intentionally use the MECHECK BAND default energies.
# Dedicated diagnostic tests below still explicitly assert other warnings.
pytestmark = pytest.mark.filterwarnings(
    "ignore:^MECHECK BAND uses TASK.ERYDI:ase2sprkkr.common.warnings.DataValidityWarning"
)


def parameters():
    p = InputParameters.create("MECHECK")
    p.CONTROL.POTFIL = "Fe.pot"
    return p


def test_core_scan_and_ignored_energies():
    p = parameters()
    p.TASK.set({"INITIALSTATE": "CORE", "CL": "1P"})
    with pytest.raises(DataValidityError, match="l < n"):
        p.validate("save")
    p.TASK.CL = "1S"
    p.ENERGY.set({"NE": 20, "EMINEV": 0.0, "EMAXEV": 100.0})
    text = p.to_string(validate=True)
    parsed = p._definition.read_from_string(text)
    assert parsed.to_string() == p.to_string()
    np.testing.assert_array_equal(parsed.TASK.ERYDI(), p.TASK.ERYDI())
    np.testing.assert_array_equal(parsed.TASK.ERYDF(), p.TASK.ERYDF())
    p.TASK.ERYDF = [0.9, 0.02]
    with pytest.warns(DataValidityWarning, match="ERYDF is ignored"):
        p.validate("save")
    p.TASK.ERYDF.clear()
    p.TASK.CL = "4F"
    p.SITES.NL = 3
    with pytest.raises(DataValidityError, match="SITES.NL"):
        p.validate("save")
