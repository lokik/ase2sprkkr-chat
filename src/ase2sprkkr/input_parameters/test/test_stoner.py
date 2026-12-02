"""Regression tests for the EF workflow and native Stoner constraints."""
import pytest
from ase2sprkkr.common.warnings import DataValidityError
from ase2sprkkr.input_parameters.input_parameters import InputParameters


def parameters():
    p = InputParameters.create("STONER")
    p.CONTROL.POTFIL = "Fe.pot"
    return p


@pytest.mark.parametrize("name,value", [("GRID", 3), ("NE", 2), ("ImE", .01),
                                         ("SPLITSS", True), ("EMIN", -.2), ("EMAXEV", 1.)])
def test_energy_modifications_rejected(name, value):
    p = parameters()
    p.ENERGY[name].set(value)
    with pytest.raises(DataValidityError):
        p.validate("save")


def test_relative_zero_is_fermi_energy():
    p = parameters()
    p.ENERGY.EMINEV = 0.0
    p.ENERGY.EMAXEV = 0.0
    p.to_string(validate=True)


@pytest.mark.parametrize("mode", ["NREL", "SREL", "SP-SREL"])
def test_nonrelativistic_wave_function_format_rejected(mode):
    p = parameters()
    p.MODE.MODE = mode
    with pytest.raises(DataValidityError, match="WAVFUN_READ_REL"):
        p.validate("save")


def test_missing_d_channel_rejected():
    p = parameters()
    p.SITES.NL = [2]
    with pytest.raises(DataValidityError, match="d channel"):
        p.validate("save")
    p.SITES.NL = [3]
    p.validate("save")
