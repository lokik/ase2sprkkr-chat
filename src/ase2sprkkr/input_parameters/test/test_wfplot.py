"""WFPLOT reader syntax, omitted defaults and source-level restrictions."""

from contextlib import nullcontext

import pytest

from ase2sprkkr.common.warnings import DataValidityError, DataValidityWarning
from ase2sprkkr.input_parameters.input_parameters import InputParameters


def parameters():
    result = InputParameters.create("WFPLOT")
    result.CONTROL.POTFIL = "Fe.pot"
    return result


@pytest.mark.parametrize("value", ["+3/2", "-5/2", "-61/2"])
def test_mj_uses_fortran_fraction_syntax(value):
    p = parameters()
    p.TASK.MJ = value
    # BAND limits MJ only when the angular momentum is known.
    if "61" in value:
        p.TASK.L = 1
    expected = pytest.warns(DataValidityWarning, match="reduces TASK.MJ") if "61" in value else nullcontext()
    with expected:
        parsed = p._definition.read_from_string(p.to_string(validate=False))
    assert parsed.TASK.MJ() == value


def test_core_selection_and_source_mj_clamping():
    p = parameters()
    p.TASK.set({"STATE": "CORE", "CL": "1S", "MJ": "3/2", "ITSEL": 2})
    with pytest.warns(DataValidityWarning, match="reduces TASK.MJ"):
        text = p.to_string(validate=True)
    assert "STATE=CORE" in text and "CL=1S" in text and "ITSEL=2" in text
    p.TASK.MJ = "-1/2"
    p.validate("save")
    with pytest.raises(DataValidityError):
        p.TASK.CL = "1F"


@pytest.mark.parametrize("value", ["2/2", "63/2", "1/3"])
def test_reject_invalid_mj(value):
    p = parameters()
    with pytest.raises((DataValidityError, ValueError)):
        p.TASK.MJ.set(value)


def test_wfplot_state_switch():
    p = parameters()
    p.SITES.NL = 4
    p.TASK.L = 3
    p.TASK.STATE = "CORE"
    p.TASK.CL = "1S"
    with pytest.warns(DataValidityWarning, match="TASK.L is inactive"):
        text = p.to_string(validate=True)
    assert "CL=1S" in text and "\tL=" not in text
    p.TASK.STATE = "BAND"
    assert p.TASK.L() == 3 and not p.TASK["CL"].is_allowed()
    with pytest.warns(DataValidityWarning, match="TASK.CL is inactive"):
        text = p.to_string(validate=True)
    assert "\tL=3" in text and "CL=" not in text


def test_band_angular_momentum_cutoff():
    p = parameters()
    p.SITES.NL = 4
    assert p.TASK.L() is None
    p.TASK.L = 4
    with pytest.raises(DataValidityError, match="smaller than SITES.NL"):
        p.validate("save")
    p.TASK.L = 3
    p.validate("save")
