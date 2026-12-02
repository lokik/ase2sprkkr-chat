"""PLOTPRS round trips and initialization requirements."""
import pytest
from ase2sprkkr.common.warnings import DataValidityError, DataValidityWarning
from ase2sprkkr.input_parameters.input_parameters import InputParameters


def parameters():
    p = InputParameters.create("PLOTPRS")
    p.CONTROL.POTFIL = "Fe.pot"
    return p


def test_hyperfine_flag_is_ignored():
    p = parameters()
    p.TASK.HFF = True
    with pytest.warns(DataValidityWarning, match="hyperfine"):
        p.validate("save")


def test_energy_count_does_not_define_plot_samples():
    p = parameters()
    p.ENERGY.NE = 30
    with pytest.warns(DataValidityWarning, match="radial data"):
        p.validate("save")
