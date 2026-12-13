"""Native constraints shared across task definitions."""

import pytest
from ._pytest_helpers import native_parameters, assert_invalid_configuration
from ...common.warnings import DataValidityError, DataValidityWarning


def _parameters(task):
    p = native_parameters(task, {"BONDING": "molecule.pot", "PHAGEN": "Cu.pot",
                                 "TORQUE": "rotated.pot"}.get(task, "Fe.pot"))
    if task in ("COMPTON", "POSANI"):
        p.TASK.PNMAX.set(3.0)
    elif task in ("POSANIPREP", "POSANITAU"):
        p.ENERGY.EMIN.set(-0.1)
        if task == "POSANITAU":
            p.ENERGY.EMAX.set(0.1)
    return p


# Directly rejected values are independent edits of the same task configuration.
# Keep the native restriction on each task, not a fresh configuration per option.
_REJECTED_VALUES = {
    "AES": [("MODE.MODE", "SREL"), ("ENERGY.NE", 2), ("TASK.CL", "6S"),
            ("TASK.NEME", 2), ("TASK.CL", "4F")],
    "APS": [("ENERGY.NE", 1), ("TASK.CL", "6S")],
    "BONDING": [("MODE.MODE", "SREL"), ("TAU.BZINT", "POINTS"),
                ("TAU.MOL", False), ("ENERGY.NE", 1)],
    "BSDOSIJ": [("MODE.MODE", "SREL"), ("TAU.BZINT", "WEYL"),
                ("ENERGY.GRID", 5), ("CONTROL.NONMAG", True)],
    "BSFKK": [("TASK.NK1", 1)],
    "CHI": [("MODE.MODE", "SREL"), ("TAU.BZINT", "WEYL")],
    "CHILANDAU": [("MODE.MODE", "SREL"), ("TAU.BZINT", "WEYL"), ("TASK.CLURAD", -1.)],
    "CHIXAS": [("MODE.MODE", "SREL"), ("TAU.BZINT", "WEYL")],
    "CLXPS": [("MODE.MODE", "SREL"), ("TASK.ME", "GRV")],
    "COMPTON": [("MODE.MODE", "SREL"), ("TAU.BZINT", "WEYL"),
                ("ENERGY.SPLITSS", False), ("ENERGY.GRID", [3, 5]),
                ("TASK.PNMAX", -1.), ("TASK.PPMAX", -1.),
                ("TASK.NPMAX", 1), ("TASK.NPMAX", 10001), ("TASK.MEMODE", 3),
                ("TASK.NPN", 0), ("TASK.USE_PEQUIV", 3)],
    "DOS": [("ENERGY.NE", [0]), ("ENERGY.ImE", -.01)],
    "EKREL": [("ENERGY.NE", 2), ("TASK.NE", 1), ("TASK.NK", 1), ("TASK.NKDIR", 10)],
    "FMAG": [("MODE.MODE", "SREL"), ("MODE.MODE", "SP-SREL"), ("ENERGY.GRID", 3)],
    "FSCAT": [("ENERGY.ImE", .01), ("SITES.NL", [3, -1]), ("SITES.NL", 1)],
    "GILBERT": [("MODE.MODE", "SREL"), ("TAU.BZINT", "WEYL"),
                ("ENERGY.GRID", 3), ("ENERGY.NE", 2), ("CONTROL.NONMAG", True)],
    "JALF": [("MODE.MODE", "SREL"), ("ENERGY.GRID", 3)],
    "JORB": [("MODE.MODE", "SREL"), ("ENERGY.GRID", 3)],
    "JXC": [("TAU.BZINT", "WEYL"), ("ENERGY.GRID", 3), ("CONTROL.NONMAG", True)],
    "MECHECK": [("MODE.MODE", "SREL"), ("TASK.ERYDI", [0.5])],
    "MEPLOT": [("TASK.ITSEL", 0), ("TASK.NEPHOT", 0), ("TASK.SEFIN", 4)],
    "NUCSSCPL": [("MODE.MODE", "SREL"), ("TAU.BZINT", "WEYL"),
                 ("CONTROL.NONMAG", False), ("CONTROL.FINNUC", True)],
    "OPTABS": [("MODE.MODE", "SREL"), ("MODE.MODE", "SP-SREL"),
                ("TAU.BZINT", "WEYL"), ("ENERGY.NE", 2)],
    "PHAGEN": [("MODE.OP", "DMFT"), ("SCF.VXC", "PBE"), ("SCF.FULLPOT", True)],
    "PLOT2DPR": [("TASK.NA", 0), ("TASK.AVEC", [1., 2.])],
    "PLOT2DRHO": [("SCF.FULLPOT", False)],
    "PLOTSFN": [("SCF.FULLPOT", False)],
    "POSANI": [("MODE.MODE", "SREL"), ("TAU.BZINT", "WEYL"), ("ENERGY.GRID", 3),
               ("ENERGY.SPLITSS", True), ("TASK.SPLITSS", True), ("CONTROL.RDTAU", False)],
    "POSANIPREP": [("MODE.MODE", "SREL"), ("TAU.BZINT", "WEYL"), ("ENERGY.GRID", 5),
                   ("ENERGY.NE", 2), ("SCF.FULLPOT", True)],
    "POSANITAU": [("MODE.MODE", "SREL"), ("TAU.BZINT", "WEYL"), ("ENERGY.GRID", 0),
                  ("SCF.FULLPOT", True)],
    "PSHIFT": [("ENERGY.ImE", .01)],
    "SCF": [("SITES.NL", [])],
    "SIGMA": [("MODE.MODE", "SP-SREL"), ("TAU.BZINT", "WEYL")],
    "SOCPAR": [("ENERGY.ImE", .01), ("SITES.NL", 1), ("SITES.NL", 52), ("SITES.NL", [2, 3])],
    "STONER": [("MODE.MODE", "SREL"), ("ENERGY.EMAX", .2), ("ENERGY.EMAXEV", 1.),
               ("ENERGY.ImE", .01), ("ENERGY.GRID", 3), ("ENERGY.NE", 2),
               ("SITES.NL", [2, 3]), ("SITES.NL", [])],
    "T1": [("MODE.MODE", "SREL"), ("ENERGY.GRID", 1), ("ENERGY.NE", 20),
           ("CONTROL.RUNELOOP", False), ("CONTROL.PRINT", 0),
           ("SITES.NL", []), ("SITES.NL", 0), ("SITES.NL", [3, 6])],
    "TORQUE": [("MODE.MODE", "SREL"), ("CONTROL.NONMAG", True),
               ("TASK.THETAQ", []), ("TASK.PHIQ", [])],
    "VBPES": [("MODE.MODE", "SREL"), ("TASK.ME", "GRV"), ("TASK.QVECPH", [0., 0., 0.])],
    "WFPLOT": [("MODE.OP", "DMFT"), ("TASK.L", -1)],
    "XAS": [("MODE.MODE", "SREL"), ("TASK.IT", 0), ("TASK.CL", "6S"), ("TASK.DIPOL", 2)],
    "XES": [("MODE.MODE", "SREL"), ("ENERGY.NE", 1), ("TASK.TAUCORE", [-.1])],
    "XRS": [("MODE.MODE", "SREL"), ("TASK.NE3", 0), ("TASK.TSELECT", 3)],
}


@pytest.mark.parametrize("task", _REJECTED_VALUES)
def test_native_rejects_values(task):
    p = _parameters(task)
    for path, value in _REJECTED_VALUES[task]:
        section, option = path.split(".")
        try:
            p[section][option].set(value)
        except (DataValidityError, ValueError) as error:
            if task == "APS" and path == "TASK.CL":
                assert path in str(error)
        else:
            pytest.fail(f"{task}: {path} accepted invalid value {value!r}")


# Check representative shared constraints and task-specific native requirements.
@pytest.mark.parametrize("task,option,value,message", [
    *(("OPTABS", *case) for case in [
        ("TASK.TEMPEL", 1., "greater than 1"),
        ("TASK.OMEGA2", 0., "OMEGA2"),
        ("TASK.OMEGA1", 1., "OMEGA1"),
        ("TASK.NOMEGA", 3, "overflow"),
        ("TASK.NEB", 2, None),
        ("SCF.FULLPOT", True, "FULLPOT"),
        ("ENERGY.GRID", [3], None),
        ("ENERGY.ImE", 0., "ImE"),
    ]),
    *(("SIGMA", *case) for case in [
        ("TASK.SIGSPROJ", [2, 1], "first"),
        ("TASK.SIGSPROJ", [1, 1], "duplicates"),
        ("TASK.SIGSPROJ", [1, 17], None),
        ("ENERGY.GRID", [5], "GRID"),
        ("ENERGY.SPLITSS", True, "SPLITSS"),
        ("ENERGY.ImE", 0., "ImE"),
        ("SCF.FULLPOT", True, "FULLPOT"),
    ]),

    *((task, *case) for task in ("CHI", "CHILANDAU") for case in [
        ("SCF.FULLPOT", True, "FULLPOT"),
        ("ENERGY.GRID", [3], None),
        ("ENERGY.SPLITSS", True, "SPLITSS"),
    ]),
    ("CHI", "MODE.NCHIITER", 2, None),
    ("CHILANDAU", "TASK.CLURAD", float("nan"), "CLURAD"),
    ("TDOBS", "ENERGY.NE", [1], None),
])
def test_native_configuration_rejects_value(task, option, value, message):
    p = native_parameters(task)
    assert_invalid_configuration(p, {option: value}, match=message)


@pytest.mark.parametrize("task,values,message", [
    ("XRS", {"TASK.EMAX3": 4.}, "EMAX3 must be above ENERGY.EMAX"),
    ("EKREL", {"TASK.EMAX": 0.0}, "EMIN < TASK.EMAX"),
    ("EKREL", {"TASK.NKDIR": 1}, "required"),
    ("CLXPS", {"TASK.ANGRES": True}, "complete geometry"),
    ("VBPES", {"TASK.GEOMETRY": 3}, "Custom geometry"),
    ("PLOT2DPR", {"TASK.BVEC": [0., .001, 0.]}, "rounds to zero"),
    ("COMPTON", {"TASK.SHFT": True}, "odd"),
    ("JALF", {"SITES.NL": [2]}, "three channels"),
    ("JXC", {"TASK.JXC": False}, "At least one of TASK.JXC or TASK.DMI"),
    ("CLXPS", {"TASK.ANGQ1": [0.,0.]}, "requires ANGQ1"),
    pytest.param("JXC", {"MODE.MODE": "SREL"}, "magnetic|magnetic calculation",
                 marks=pytest.mark.filterwarnings("ignore::ase2sprkkr.common.warnings.DataValidityWarning")),
    *(pytest.param("DMI", {"MODE.MODE": mode}, "magnetic FREL",
                    marks=pytest.mark.filterwarnings("ignore::ase2sprkkr.common.warnings.DataValidityWarning"))
      for mode in ("SREL", "SP-SREL")),
    ("EKREL", {"TASK.NKDIR": 1, "TASK.KA1": [0.,0.,0.], "TASK.KE1": [0.,0.,0.]}, "nonzero segment"),
    ("EKREL", {"TASK.F-SURF": True, "TASK.ESLICE": 2.}, "ESLICE"),
    ("CLXPS", {"TASK.CL": "4F", "ENERGY.NE": 6}, "4.l.2"),
    ("VBPES", {"TASK.GEOMETRY": 3, "TASK.TETPH": 45.}, "requires PHIPH"),
    ("POSANI", {"TASK.MD2D": True, "TASK.SQQ_RESOLVED": True}, "not implemented"),
    ("COMPTON", {"TASK.PPVEC1": [1., 0., 0.]}, "supply both PPVEC1 and PPVEC2"),
    ("COMPTON", {"TASK.PNVEC": [0., 0., 1.], "TASK.PPVEC1": [1., 0., 1.]}, "perpendicular"),
    ("COMPTON", {"TASK.PNVEC": [0., 0., 1.], "TASK.PPVEC2": [0., 1., 0.]}, "PPVEC2 is ignored"),
    ("CLXPS", {"TASK.ANGQ2": [0.,0.], "TASK.ANGE2": [90.,0.], "TASK.ANGK2": [45.,0.]}, "consecutive"),
    *(("PLOT2DPR", {"TASK.AVEC": a, "TASK.BVEC": b}, "nonzero, nonparallel")
      for a,b in [([0.,0.,0.],[0.,1.,0.]), ([1.,0.,0.],[2.,0.,0.])]),
])
@pytest.mark.filterwarnings("ignore:^MECHECK BAND uses TASK.ERYDI:ase2sprkkr.common.warnings.DataValidityWarning")
def test_native_completion_error(task, values, message):
    p = _parameters(task)
    p.validate("save")
    p.set(values)
    with pytest.raises(DataValidityError, match=message):
        p.validate("save")


@pytest.mark.parametrize("task,values,message", [
    ("XAS", {"TASK.ME": "NAB"}, "forces DIPOL"),
    ("MEPLOT", {"MODE.MODE": "NREL"}, "relativistic kappa"),
    ("PLOT2DPR", {"TASK.BVEC": [1.,2.,0.]}, "orthogonalizes"),
    ("DOS", {"ENERGY.ImE": 0.}, "real axis"),
    ("WFPLOT", {"MODE.MODE": "NREL"}, "forces fully relativistic"),
    ("WFPLOT", {"ENERGY.NE": 3}, "only the first energy point"),
    ("PSHIFT", {"MODE.SOC": .5}, "without SOCTL"),
    ("SOCPAR", {"MODE.SOC": .5}, "SOCTL=1e-3"),
    ("PSHIFT", {"SITES.NL": 6}, "invalid legends"),
    *(pytest.param("MECHECK", {"TASK." + key: value}, message,
                   marks=pytest.mark.filterwarnings("ignore:^MECHECK BAND uses TASK.ERYDI:ase2sprkkr.common.warnings.DataValidityWarning"))
      for key,value,message in [("ERYDI",[0.,0.],"magnitude"),
                               ("NMEFORM",2,"overwrites")]),
    pytest.param("MECHECK", {"ENERGY.NE": 10}, "ENERGY does not select",
                 marks=pytest.mark.filterwarnings("ignore:^MECHECK BAND uses TASK.ERYDI:ase2sprkkr.common.warnings.DataValidityWarning")),
    ("XAS", {"TASK.NONDIPE2": True, "TASK.NONDIPM1": True}, "takes precedence"),
    ("VBPES", {"TASK.USETFIN": True, "TASK.USETAUNN": True}, "disables USETAUNN"),
    ("PSHIFT", {"SITES.NL": [2,3], "MODE.MODE": "SP-SREL"}, "uninitialized"),
])
def test_native_save_warning(task, values, message):
    p = _parameters(task)
    p.set(values)
    with pytest.warns(DataValidityWarning, match=message):
        p.validate("save")


@pytest.mark.parametrize("task, values", [
    ("PHAGEN", {"MODE.MODE": "SREL"}),
    ("TORQUE", {"MODE.MODE": "SP-SREL"}),
    ("SIGMA", {"CONTROL.NONMAG": True, "TASK.SIGSPROJ": [9]}),
    *((task, {"CONTROL.NONMAG": True}) for task in ("CHI", "CHILANDAU")),
    ("VBPES", {"TASK.GEOMETRY": 4, "TASK.QVECPH": [1.,0.,1.]}),
    ("JALF", {"SITES.NL": [3]}),
    *(("SOCPAR", {"SITES.NL": nl}) for nl in (2,51)),
])
def test_native_accepted_options(task, values):
    p = _parameters(task)
    p.set(values)
    p.validate("save")


@pytest.mark.parametrize("task,option,value,message", [
    ("SIGMA", "MODE.MODE", "NREL", "workflow is unverified"),
    ("BONDING", "MODE.MODE", "SP-SREL", "two-spin-block"),
    ("APS", "MODE.MODE", "FREL", "forces IREL"),
    ("NRAES", "MODE.MODE", "SP-SREL", "forces IREL"),
    ("APS", "TASK.GAMMA", 0., "disables"),
    ("FSCAT", "MODE.MODE", "NREL", "kappa/spin"),
    ("FSCAT", "SITES.NL", [2,3], "global maximum"),
    ("SOCPAR", "MODE.MODE", "NREL", "relativistic wave-function"),
    ("PLOTPRS", "TASK.HFF", True, "hyperfine"),
    ("PLOTPRS", "ENERGY.NE", 30, "radial data"),
    ("CLXPS", "TASK.ImE", 0., "replaces near-zero"),
])
def test_local_task_warnings(task, option, value, message):
    p = _parameters(task)
    with pytest.warns(DataValidityWarning, match=message):
        p.set({option: value})
    with pytest.warns(DataValidityWarning, match=message):
        p.validate("save")


def test_sigma_grid_is_computed_and_checked_on_read():
    p = _parameters("SIGMA")
    assert p.ENERGY.GRID()[0] == "0"
    p.ENERGY.NE.set(30)
    p.TASK.SIGSPROJ = [1, 2, 3]
    assert p.ENERGY.GRID()[0] == "5"
    text = p.to_string(validate=True)
    parsed = p._definition.read_from_string(text)
    assert parsed.TASK.SIGSPROJ().tolist() == [1, 2, 3]
    assert "GRID={5}" in text
    with pytest.raises(DataValidityError, match="GRID"):
        p._definition.read_from_string(text.replace("GRID={5}", "GRID={0}"), report_invalid="raise")


def test_stoner_single_energy():
    p = _parameters("STONER")
    energy = p.ENERGY
    assert all(energy[n]() is None for n in ("EMIN", "EMAX", "EMINEV", "EMAXEV"))
    assert p.SITES.NL() is None
    p.SITES.NL = 3
    energy.EMINEV = 0.
    parsed = p._definition.read_from_string(p.to_string(validate=True))
    assert parsed.ENERGY.EMINEV() == parsed.ENERGY["EMAXEV"]() == 0.
    energy.EMINEV.clear()
    for name, value in (("EMIN", .5), ("EMINEV", 2.)):
        upper = name.replace("MIN", "MAX")
        with pytest.warns(DataValidityWarning, match="nonstandard"):
            energy[name].set(value)
        assert energy[upper]() == value
        with pytest.warns(DataValidityWarning, match="nonstandard"):
            text = p.to_string(validate=True)
        assert f"{upper}={value}" in text
        with pytest.warns(DataValidityWarning, match="nonstandard"):
            parsed = p._definition.read_from_string(text)
        assert parsed.ENERGY[upper]() == value
        energy[name].clear()
        assert energy[upper]() is None
