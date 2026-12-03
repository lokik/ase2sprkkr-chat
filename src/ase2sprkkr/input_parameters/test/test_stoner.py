"""Regression tests for the EF workflow and native Stoner constraints."""
import pytest
from ase2sprkkr.common.warnings import DataValidityError
from ase2sprkkr.input_parameters.input_parameters import InputParameters


def parameters():
    p = InputParameters.create("STONER")
    p.CONTROL.POTFIL = "Fe.pot"
    return p


def test_relative_zero_is_fermi_energy():
    p = parameters()
    p.ENERGY.EMINEV = 0.0
    p.ENERGY.EMAXEV = 0.0
    p.to_string(validate=True)


@pytest.mark.parametrize("task, message", [("STONER", "d channel"), ("JALF", "three channels")])
def test_channel_capacity(task, message):
    p = InputParameters.create(task)
    p.CONTROL.POTFIL = "Fe.pot"
    p.SITES.NL = [2]
    with pytest.raises(DataValidityError, match=message):
        p.validate("save")
    p.SITES.NL = [3]
    p.validate("save")
