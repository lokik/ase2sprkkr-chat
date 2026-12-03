"""Real-energy scattering diagnostics and their native restrictions."""
import pytest
from ase2sprkkr.common.warnings import DataValidityError, DataValidityWarning
from ase2sprkkr.input_parameters.input_parameters import InputParameters


@pytest.fixture(params=["FSCAT", "PSHIFT", "SOCPAR"])
def p(request):
    p = InputParameters.create(request.param)
    p.CONTROL.POTFIL = "Fe.pot"
    return p


@pytest.mark.parametrize("p,mode", [
    *((task, mode) for task in ("FSCAT", "SOCPAR") for mode in ("NREL", "SREL", "SP-SREL")),
], indirect=["p"])
def test_relativistic_modes(p, mode):
    p.MODE.MODE = mode
    message = "kappa/spin" if p.task_name == "FSCAT" else "relativistic wave-function"
    with pytest.warns(DataValidityWarning, match=message):
        p.validate("save")


def test_overwritten_energy_settings(p):
    p.ENERGY.set({"GRID": [5, 3], "NE": [20, 30], "SPLITSS": True, "ImE": 0.01})
    with pytest.warns(DataValidityWarning) as records:
        p.validate("save")
    messages = " ".join(str(w.message) for w in records)
    for expected in ("resets ENERGY.ImE", "disables ENERGY.SPLITSS", "only the first ENERGY path"):
        assert expected in messages
    if p.task_name == "PSHIFT":
        assert "unwraps phases" in messages
    if p.task_name == "SOCPAR":
        assert "projected onto the real axis" in messages


@pytest.mark.parametrize("p,message", [("PSHIFT", "without SOCTL"), ("SOCPAR", "SOCTL=1e-3")], indirect=["p"])
def test_soc_scaling_warns(p, message):
    p.MODE.SOC = 0.5
    with pytest.warns(DataValidityWarning, match=message):
        p.validate("save")


@pytest.mark.parametrize("p,nl,message", [
    ("FSCAT", 1, "CALC_CHPLM"),
    ("SOCPAR", 1, "SOCPAR"),
    ("SOCPAR", 52, "SOCPAR"),
], indirect=["p"])
def test_invalid_cutoff(p, nl, message):
    p.SITES.NL = nl
    with pytest.raises(DataValidityError, match=message):
        p.validate("save")


@pytest.mark.parametrize("p,nl,mode,message", [
    ("FSCAT", [2,3], None, "global maximum"),
    ("PSHIFT", [2,3], "SP-SREL", "uninitialized"),
    ("PSHIFT", 6, None, "invalid legends"),
], indirect=["p"])
def test_cutoff_warning(p, nl, mode, message):
    if mode is not None:
        p.MODE.MODE = mode
    p.SITES.NL = nl
    with pytest.warns(DataValidityWarning, match=message):
        p.validate("save")


@pytest.mark.parametrize("p", ["SOCPAR"], indirect=True)
@pytest.mark.parametrize("nl", [2,3,4])
def test_valid_socpar_cutoff(p, nl):
    p.SITES.NL = nl
    p.validate("save")


