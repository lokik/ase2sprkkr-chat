"""T1 discovery and input safeguards against native initialization defects."""
import pytest
from ase2sprkkr.common.warnings import DataValidityWarning
from ase2sprkkr.input_parameters.input_parameters import InputParameters


def parameters():
    p = InputParameters.create("T1")
    p.CONTROL.POTFIL = "Fe.pot"
    return p


def test_energy_grid_is_overwritten():
    p = parameters()
    p.ENERGY.set({"GRID": 1, "NE": 20})
    with pytest.warns(DataValidityWarning, match="overwritten"):
        p.validate("save")
