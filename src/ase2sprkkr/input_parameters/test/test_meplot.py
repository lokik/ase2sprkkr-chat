"""ME_PLOT input syntax, omitted defaults and photon-loop pitfalls."""


import pytest

from ase2sprkkr.common.warnings import DataValidityError, DataValidityWarning
from ase2sprkkr.input_parameters.input_parameters import InputParameters


def parameters():
    p = InputParameters.create("MEPLOT")
    p.CONTROL.POTFIL = "Fe.pot"
    return p


def test_complete_photon_scan_and_relative_initial_energy():
    p = parameters()
    p.TASK.set({"NEPHOT": 5, "EPHOTMIN": 10.0, "EPHOTMAX": 100.0})
    assert p.ENERGY.NE()[0] == 1
    p.ENERGY.NE = 300
    with pytest.raises(DataValidityError, match="overwrites"):
        p.validate("save")
    p.ENERGY.NE.clear()
    p.ENERGY.set({"EMINEV": -2.0, "EMAXEV": -2.0})
    text = p.to_string(validate=True)
    assert "\tEPHOT=" not in text
    parsed = p._definition.read_from_string(text)
    assert parsed.to_dict() == p.to_dict()
    with pytest.warns(DataValidityWarning, match="disables TASK.SEFIN"):
        p.TASK.SEFIN = 1
    with pytest.warns(DataValidityWarning, match="disables TASK.SEFIN"):
        assert p.to_string(validate=True) == text
    assert not any("_SE" in str(file) for file in p.result_files("."))

    p.TASK.NEPHOT = 1
    assert p.ENERGY.NE()[0] == 300
    assert p.TASK["EPHOTMIN"]() == 10.
    with pytest.warns(DataValidityWarning, match="is inactive"):
        fixed = p.to_string(validate=True)
    assert "NEPHOT=" not in fixed and "EPHOTMIN=" not in fixed and "EPHOTMAX=" not in fixed
    assert p.TASK.EPHOT() == 100. and "SEFIN=1" in fixed


@pytest.mark.parametrize("task", ("MEPLOT", "MECHECK"))
def test_core_uses_final_energy_grid_and_shell(task):
    p = InputParameters.create(task)
    p.CONTROL.POTFIL = "Fe.pot"
    meplot = task == "MEPLOT"
    p.TASK.INITIALSTATE = "CORE"
    p.TASK.set({"CL": "1S", "ITSEL": 2})
    p.ENERGY.set({"EMINEV": 0., "EMAXEV": 100., **({} if meplot else {"NE": 20})})
    text = p.to_string(validate=True)
    parsed = p._definition.read_from_string(text)
    assert parsed.to_string() == text
    if not meplot:
        p.TASK.CL = "4F"
        p.SITES.NL = 3
        with pytest.raises(DataValidityError, match="SITES.NL > l"):
            p.validate("save")
        p.SITES.NL = 4
        p.validate("save")


def test_photon_bounds():
    p = parameters()
    p.TASK.NEPHOT = 5
    p.TASK.EPHOTMAX = 100.
    with pytest.raises(DataValidityError, match="EPHOTMIN"):
        p.validate("save")
    p.TASK.EPHOTMAX.clear()
    p.TASK.EPHOTMIN = 100.
    with pytest.raises(DataValidityError, match="EPHOTMAX"):
        p.validate("save")
    for high in (10., 100.):
        p.TASK.EPHOTMAX = high
        with pytest.raises(DataValidityError, match="EPHOTMAX must be > TASK.EPHOTMIN"):
            p.validate("save")
    p.TASK.EPHOTMAX = 101.
    p.validate("save")


def test_global_angular_momentum_cutoff():
    p = parameters()
    p.TASK.INITIALSTATE = "CORE"
    p.TASK.CL = "2P"
    p.SITES.NL = 1
    p.validate("save")
    p.TASK.CL = "4F"
    p.SITES.NL = [2, 3]
    with pytest.raises(DataValidityError, match="global cutoff"):
        p.validate("save")
    p.SITES.NL = [1, 4]
    p.validate("save")
