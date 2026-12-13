"""Native photoemission and SPLEED input-domain contracts."""
import pytest

from ..input_parameters import InputParameters
from ...common.warnings import DataValidityError, DataValidityErrors


def _parameters(task):
    p = InputParameters.create(task)
    p.CONTROL.POTFIL = "Fe.pot"
    return p


@pytest.mark.parametrize("task,option,value", [
    ("ARPES", "SPEC_EL.NT", 0),
    ("ARPES", "SPEC_STR.N_LAYER", 0),
    ("ARPES", "SPEC_STR.N_LAYDBL", [1]),
    ("ARPES", "TASK.INPVER", 2),
    ("AIPES", "SPEC_EL.NT", 2),
    ("AIPES", "SPEC_EL.NP", 2),
    ("AIPES", "SPEC_EL.THETA", [0.,45.]),
    ("BAND", "SPEC_BAND.EIG_IME", 0.),
    ("BAND", "SPEC_BAND.NEIGMAX", 0),
    ("BAND", "ENERGY.IMV_INI_EV", -1.),
    ("CLPES", "SPEC_CL.CL", "1P"),
    ("CLPES", "SPEC_CL.IT", 0),
    ("CLPES", "SPEC_PH.NPOL", 0),
    ("CLPES", "SPEC_PH.NPOL", 3),
    ("SPLEED", "ENERGY.EMINEV", -1.),
    ("SPLEED", "ENERGY.EMAXEV", 5.),
    ("SPLEED", "ENERGY.NE", [1]),
    ("SPLEED", "SPEC_EL.POL0", [0,0,0]),
])
def test_spec_input_domain(task, option, value):
    p = _parameters(task)
    p.validate("save")
    with pytest.raises((DataValidityError, DataValidityErrors, ValueError)):
        p.set({option: value})
        p.validate("save")


def test_clpes_state_count():
    p = _parameters("CLPES")
    p.ENERGY.NE.set([1])
    p.validate("save")
    with pytest.raises((DataValidityError, DataValidityErrors, ValueError), match="state count"):
        p.set({"SPEC_CL.IE_ICST": 7})
        p.validate("save")


def test_spleed_energy_and_polarization():
    p = _parameters("SPLEED")
    energy, electron = p.ENERGY, p.SPEC_EL
    assert "EMIN" not in energy and "EMAX" not in energy
    assert electron.POL_E() == "PZ"
    electron.POL_E = "PY"
    p.validate("save")
    electron.POL_E.clear()
    for name in ("POL0", "POL0L"):
        electron[name].set([0.5, 0., 0.5])
        assert electron.POL_E() is None
        text = p.to_string(validate=True)
        assert "POL_E=" not in text
        parsed = p._definition.read_from_string(text)
        assert parsed.SPEC_EL[name]().tolist() == [0.5, 0., 0.5]
        if name == "POL0":
            electron.POL_E = "PX"
            with pytest.raises(DataValidityError, match="exactly one"):
                p.validate("save")
            electron.POL_E.clear()
        electron[name].clear()
    p.TASK.INPVER = 0
    assert not energy["EMINEV"].is_allowed() and not energy["EMAXEV"].is_allowed()
    assert not any(electron[name].is_allowed() for name in ("POL_E", "POL0", "POL0L"))
    p.validate("save")


def test_spec_polarization_amplitudes():
    electron = _parameters("ARPES").SPEC_EL
    electron.Q2 = 0.5 + 0j
    assert electron.POL_E() is None
    assert "POL_E=" not in electron.to_string()
    electron.POL_E = "PX"
    assert electron.POL_E() == "PX"


def test_fixed_electron_angles():
    p = _parameters("AIPES")
    p.SPEC_EL.set(THETA=[30., 30.], PHI=[75., 75.])
    assert p.SPEC_EL.NT() == p.SPEC_EL.NP() == 1
    p.validate("save")


def test_spec_energy_mesh():
    p = _parameters("ARPES")
    e = p.ENERGY
    assert e.GRID().tolist() == ["1"]
    with pytest.raises((DataValidityError, ValueError)):
        e.GRID.set(3)
    p.CONTROL.FSOHFF = True
    with pytest.raises(DataValidityError, match="requires a single energy contour"):
        e.validate("setup")
    p.CONTROL.FSOHFF = False
    with pytest.raises(DataValidityError):
        e.EWORK_EV = -1.
    with pytest.raises(DataValidityError):
        p.SPEC_PH.EPHOT = 0.
    p.TASK.INPVER = 0
    assert all(not e[name].is_allowed() for name in ("EWORK_EV", "IMV_INI_EV", "IMV_FIN_EV"))
    assert not p.SPEC_PH["EPHOT"].is_allowed()
    assert all(not p.SPEC_EL[name].is_allowed() for name in ("THETA", "PHI", "NT", "NP"))
    e.validate("setup")


def test_band_allows_zero_photon_energy():
    p = _parameters("BAND")
    p.SPEC_PH.EPHOT = 0.
    assert p.SPEC_PH.EPHOT() == 0.
