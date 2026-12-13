"""Native photoemission and SPLEED input-domain contracts."""
import pytest

from ._pytest_helpers import native_parameters, assert_invalid_configuration
from ...common.warnings import DataValidityError


_INVALID_DOMAINS = {
    "ARPES": [("SPEC_EL.NT", 0), ("SPEC_STR.N_LAYER", 0), ("SPEC_STR.N_LAYDBL", [1]),
              ("TASK.INPVER", 2)],
    "AIPES": [("SPEC_EL.NT", 2), ("SPEC_EL.NP", 2), ("SPEC_EL.THETA", [0., 45.])],
    "BAND": [("SPEC_BAND.EIG_IME", 0.), ("SPEC_BAND.NEIGMAX", 0),
             ("ENERGY.IMV_INI_EV", -1.)],
    "CLPES": [("SPEC_CL.CL", "1P"), ("SPEC_CL.IT", 0),
              ("SPEC_PH.NPOL", 0), ("SPEC_PH.NPOL", 3)],
    "SPLEED": [("ENERGY.EMINEV", -1.), ("ENERGY.NE", [1]), ("SPEC_EL.POL0", [0, 0, 0])],
}


@pytest.mark.parametrize("task", _INVALID_DOMAINS)
def test_spec_input_domain(task):
    p = native_parameters(task)
    for path, value in _INVALID_DOMAINS[task]:
        section, name = path.split(".")
        try:
            p[section][name].set(value)
        except (DataValidityError, ValueError):
            pass
        else:
            pytest.fail(f"{task}: {path} accepted invalid value {value!r}")


def test_clpes_state_count():
    p = native_parameters("CLPES")
    p.ENERGY.NE.set([1])
    assert_invalid_configuration(p, {"SPEC_CL.IE_ICST": 7}, match="state count")


def test_clpes_legacy_npol():
    p = native_parameters("CLPES")
    p.TASK.INPVER = 0
    assert not p["SPEC_PH"].is_allowed()
    assert "SPEC_PH" not in p.to_string()
    p.validate("save")
    p.TASK.INPVER = 1
    assert p.SPEC_PH.is_allowed()
    p.SPEC_PH.NPOL = "2"
    p.validate("save")


def test_spleed_energy_and_polarization():
    p = native_parameters("SPLEED")
    energy, electron = p.ENERGY, p.SPEC_EL
    assert "EMIN" not in energy and "EMAX" not in energy
    energy.EMAXEV = 5.
    with pytest.raises(DataValidityError, match="EMINEV must not exceed EMAXEV") as exc:
        p.validate("save")
    assert exc.value.paths == (("ENERGY", "EMINEV"), ("ENERGY", "EMAXEV"))
    energy.EMAXEV.clear()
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
    electron = native_parameters("ARPES").SPEC_EL
    electron.Q2 = 0.5 + 0j
    assert electron.POL_E() is None
    assert "POL_E=" not in electron.to_string()
    electron.POL_E = "PX"
    assert electron.POL_E() == "PX"


def test_fixed_electron_angles():
    p = native_parameters("AIPES")
    p.SPEC_EL.set(THETA=[30., 30.], PHI=[75., 75.])
    assert p.SPEC_EL.NT() == p.SPEC_EL.NP() == 1
    p.validate("save")


def test_spec_energy_mesh():
    p = native_parameters("ARPES")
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
    p.SPEC_EL.set(K1=[1., 0.], NK1=10)
    assert p.SPEC_EL["NK1"].is_allowed()
    assert not p.SPEC_EL["THETA"].is_allowed()
    p.TASK.INPVER = 0
    assert not p.SPEC_EL["NK1"].is_allowed()
    assert all(not e[name].is_allowed() for name in ("EWORK_EV", "IMV_INI_EV", "IMV_FIN_EV"))
    assert not p["SPEC_PH"].is_allowed()
    assert all(not p.SPEC_EL[name].is_allowed() for name in ("THETA", "PHI", "NT", "NP"))
    e.validate("setup")
    p.TASK.INPVER = 1
    assert p.SPEC_EL["NK1"].is_allowed()
    p.SPEC_EL.K1.clear()
    assert p.SPEC_EL["THETA"].is_allowed()
    assert not p.SPEC_EL["NK1"].is_allowed()


def test_band_allows_zero_photon_energy():
    p = native_parameters("BAND")
    p.SPEC_PH.EPHOT = 0.
    p.SPEC_BAND.CALC_TRANS_PROB = True
    parsed = p._definition.read_from_string(p.to_string(validate=True))
    assert parsed.SPEC_PH.EPHOT() == 0.
    assert parsed.SPEC_BAND.CALC_TRANS_PROB()
