"""Native mode constraints and bounded integer options across task definitions."""

import warnings

import pytest
from ..input_parameters import InputParameters
from ...common.warnings import DataValidityError, DataValidityErrors, DataValidityWarning


def _parameters(task):
    p = InputParameters.create(task)
    p.CONTROL.POTFIL = {"BONDING": "molecule.pot", "PHAGEN": "Cu.pot",
                        "TORQUE": "rotated.pot"}.get(task, "Fe.pot")
    if task in ("COMPTON", "POSANI"):
        p.TASK.PNMAX.set(3.0)
    elif task in ("POSANIPREP", "POSANITAU"):
        p.ENERGY.EMIN.set(-0.1)
        if task == "POSANITAU":
            p.ENERGY.EMAX.set(0.1)
    return p


@pytest.mark.parametrize("task,section,option,value", [
    ("BONDING","ENERGY","NE",1),
    ("STONER", "SITES", "NL", [2, 3]),
    ("STONER", "ENERGY", "EMAX", .2),
    ("STONER", "ENERGY", "EMAXEV", 1.),
    *((task, "SITES", "NL", nl) for task, nl in (("FSCAT", 1), ("SOCPAR", 1), ("SOCPAR", 52), ("SOCPAR", [2, 3]))),
    ("BONDING", "TAU", "BZINT", "POINTS"),
    ("BONDING", "TAU", "MOL", False),
    *((task, "CONTROL", "NONMAG", True) for task in ("BSDOSIJ", "GILBERT", "JXC", "DMI", "TORQUE")),
    ("NUCSSCPL", "CONTROL", "NONMAG", False),
    ("NUCSSCPL", "CONTROL", "FINNUC", True),
    *(("PHAGEN", "SCF", "VXC", xc) for xc in ("PBE", "PW92")),
    *((task, "SCF", "FULLPOT", True) for task in ("PHAGEN", "POSANIPREP", "POSANITAU")),
    *((task, "SCF", "FULLPOT", False) for task in ("PLOTSFN", "PLOT2DRHO")),
    ("AES","TASK","CL","6S"),
    ("AES","TASK","NEME",2),
    ("AES","TASK","CL","4F"),
    ("AES","ENERGY","NE",2),
    ("APS", "ENERGY", "NE", 1),
    *(("EKREL","TASK",key,value) for key,value in (("NE",1),("NK",1),("NKDIR",10))),
    ("PLOT2DPR", "TASK", "NA", 0),
    ("MEPLOT", "TASK", "ITSEL", 0), ("WFPLOT", "TASK", "L", -1),
    ("MEPLOT","TASK","NEPHOT",0), ("MEPLOT","TASK","SEFIN",4),
    *(("TORQUE","TASK",key,[]) for key in ("THETAQ","PHIQ")),
    ("XAS", "TASK", "IT", 0), ("XAS", "TASK", "CL", "6S"),
    ("XAS", "TASK", "DIPOL", 2),
    ("XRS","TASK","NE3",0), ("XRS","TASK","TSELECT",3),
    ("XAS", "TASK", "CL", "1P"),
    ("XES", "TASK", "TAUCORE", [-.1]),
    ("XES","ENERGY","NE",1),
    *((task,"TASK","ME","GRV") for task in ("CLXPS","VBPES")),
    ("PLOT2DPR", "TASK", "AVEC", [1., 2.]),
    ("MECHECK", "TASK", "ERYDI", [0.5]),
    *(("WFPLOT","TASK","MJ",value) for value in ("2/2","63/2","1/3")),
    ("APS", "TASK", "CL", "6S"),
    ("DOS","ENERGY","NE",[0]),
    ("PHAGEN", "MODE", "OP", "DMFT"),
    *((task, "ENERGY", "NE", [30, 30]) for task in ("BONDING", "POSANITAU", "JXC")),
    ("JXC", "ENERGY", "GRID", [5, 5]),
    ("FMAG", "ENERGY", "GRID", 3),
    ("EKREL", "ENERGY", "NE", 2),
    *((task, "MODE", "MODE", mode) for task in ("FMAG", "T1", "TORQUE") for mode in ("NREL", "SREL")),
    *((task, "ENERGY", "ImE", .01) for task in ("FSCAT", "PSHIFT", "SOCPAR", "STONER")),
    ("T1", "CONTROL", "RUNELOOP", False),
    ("T1", "CONTROL", "PRINT", 0),
    ("T1", "SITES", "NL", 6),
    ("T1", "SITES", "NL", [3, 6]),
    *((task, section, "SPLITSS", task == "POSANI")
      for task in ("COMPTON", "POSANI") for section in ("ENERGY", "TASK")),
    ("POSANI", "CONTROL", "RDTAU", False),
    *((task, "ENERGY", "GRID", 3) for task in ("JORB", "JALF")),
    ("WFPLOT", "MODE", "OP", "DMFT"),
    *((task,"ENERGY","ImE",-.01) for task in ("DOS","TDOBS")),
    *(("SCF","SCF",option,0.) for option in ("MIX","MIXOP","TOL")),
    ("CHILANDAU","TASK","CLURAD",-1.),
    ("COMPTON", "TASK", "PNMAX", -1.),
    ("COMPTON", "TASK", "PPMAX", -1.),
    ("DOS","ENERGY","EMAX",float("inf")),
    ("VBPES", "TASK", "QVECPH", [0., 0., 0.]),
    *(("GILBERT","TASK",key,0) for key in ("NTMP","NVIBRA","NFTET","NFPHI")),
    *(("COMPTON","TASK",key,value)
      for key,value in [("NPMAX",1),("NPMAX",10001),("MEMODE",3),("NPN",0),("USE_PEQUIV",3)]),
    *((task, "ENERGY", "GRID", grid) for task, grid in (
        ("JXC", 3), ("BSDOSIJ", 5), ("POSANIPREP", 5), ("POSANITAU", 0),
        ("COMPTON", [3,5]), ("POSANI", 3), ("GILBERT", 3), ("STONER", 3))),
    *((task, "ENERGY", "NE", 2) for task in ("POSANIPREP", "GILBERT", "OPTABS", "STONER")),
    *((task, "MODE", "MODE", "SREL")
      for task in ("AES", "CLXPS", "VBPES", "MECHECK", "STONER", "JALF", "JORB", "BONDING",
                   "XAS", "XES", "XRS", "CHI", "CHILANDAU", "CHIXAS", "SIGMA", "OPTABS", "GILBERT", "COMPTON", "POSANI", "POSANIPREP", "POSANITAU", "BSDOSIJ", "NUCSSCPL")),
    *((task, "TAU", "BZINT", "WEYL")
      for task in ("CHI", "CHILANDAU", "CHIXAS", "SIGMA", "OPTABS", "GILBERT", "COMPTON", "POSANI", "POSANIPREP", "POSANITAU", "BSDOSIJ", "NUCSSCPL", "JXC")),
])
def test_invalid_native_option(task, section, option, value):
    p = _parameters(task)
    if task == "GILBERT" and option in ("NFTET", "NFPHI"):
        p.TASK.SETFLUCT.set("MLIN")
    with pytest.raises((DataValidityError, DataValidityErrors, ValueError),
                       match="TASK.CL" if task in ("APS", "NRAES") and option == "CL" else None):
        p[section][option].set(value)


# Check representative shared constraints and task-specific native requirements.
@pytest.mark.parametrize("task,option,value,message", [
    *(("OPTABS", *case) for case in [
        ("TASK.TEMPEL", 0., "greater than 1"),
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
    *(("ARPES", *case, None) for case in [
        ("SPEC_EL.NT", 0), ("SPEC_EL.NK1", 0),
        ("SPEC_STR.N_LAYER", 0), ("SPEC_STR.N_LAYDBL", [1]),
        ("TASK.INPVER", 2),
    ]),
    *(("BSFKK", *case, None) for case in [
        ("TASK.NK1", 1), ("TASK.NK2", 1),
    ]),
    *(("SCF", *case, None) for case in [
        ("SCF.ALG", "PULAY"), ("SCF.NITER", 0),
        ("SCF.ISTBRY", 0), ("SCF.ITDEPT", 2), ("SCF.ITDEPT", 41),
    ]),
    *(("CHIXAS", *case) for case in [
        ("TASK.ITXRAY", 2, "type count"),
        ("TASK.CHIVV", [1., 2.], "same contiguous"),
        ("TASK.NEF", [[1.], [2.]], "same contiguous"),
        ("TASK.NEF", [[-1.]], "greater"),
        ("TASK.CHISPN", [float("nan")], "NaN is not allowed"),
        ("ENERGY.NE", [1], None),
        ("ENERGY.GRID", [5], None),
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
    *((task, option, value, None)
    for tasks, option, value in [
        (("AIPES",), "SPEC_EL.NT", 2),
        (("AIPES",), "SPEC_EL.NP", 2),
        (("AIPES",), "SPEC_EL.THETA", [0.,45.]),
        (("BAND",), "SPEC_BAND.EIG_IME", 0.),
        (("BAND",), "SPEC_BAND.NEIGMAX", 0),
        (("BAND",), "ENERGY.IMV_INI_EV", -1.),
        (("CLPES",), "SPEC_CL.CL", "1P"),
        (("CLPES",), "SPEC_CL.IT", 0),
        (("CLPES",), "SPEC_PH.NPOL", 0),
        (("CLPES",), "SPEC_PH.NPOL", 3),
        (("SPLEED",), "ENERGY.EMINEV", -1.),
        (("SPLEED",), "ENERGY.EMAXEV", 5.),
        (("SPLEED",), "ENERGY.NE", [1]),
        (("SPLEED",), "SPEC_EL.POL0", [0,0,0]),
    ] for task in tasks
    ),
    ("CLPES", "SPEC_CL.IE_ICST", 7, "state count"),
    ("TDOBS", "ENERGY.NE", [1], None),
])
def test_native_input_domain(task, option, value, message):
    p = InputParameters.create(task)
    p.CONTROL.POTFIL = "Fe.pot"
    if task == "BSFKK":
        p.TASK.NK1.set(10)
        p.TASK.NK2.set(10)
        p.TASK.K1.set([1., 0., 0.])
        p.TASK.K2.set([0., 1., 0.])
    elif task == "CLPES" and option == "SPEC_CL.IE_ICST":
        p.ENERGY.NE.set([1])
    elif task == "CHIXAS":
        p.TASK.NEF.set([[1., 2., 3.]])
        p.TASK.CHISPN.set([1.])
        p.TASK.CHIVV.set([0.2])
    with pytest.raises((DataValidityError, DataValidityErrors, ValueError), match=message):
        p.set({option: value})
        p.validate("save")


@pytest.mark.parametrize("task,section,option,value,message", [

    *((task, "ENERGY", "SPLITSS", True, None)
      for task in ("BONDING", "BSDOSIJ", "STONER", "JALF", "JORB",
                   "FMAG", "TORQUE", "XAS", "XES", "XRS")),
    ("XRS","TASK","EMAX3",4.,None),

    ("EKREL", "TASK", "EMAX", 0.0, "EMIN < TASK.EMAX"),
    ("EKREL", "TASK", "NKDIR", 1, "required"),
    ("CLXPS", "TASK", "ANGRES", True, "complete geometry"),
    ("VBPES", "TASK", "GEOMETRY", 3, "Custom geometry"),
    ("PLOT2DPR", "TASK", "BVEC", [0., .001, 0.], "rounds to zero"),
    ("COMPTON", "TASK", "SHFT", True, "odd"),
    ("JALF", "SITES", "NL", [2], "three channels"),
    ("JXC","TASK","JXC",False,"At least one of TASK.JXC or TASK.DMI"),
    ("CLXPS","TASK","ANGQ1",[0.,0.],"requires ANGQ1"),
    *(pytest.param("JXC",section,key,value,"magnetic|magnetic calculation",
                    marks=pytest.mark.filterwarnings("ignore::ase2sprkkr.common.warnings.DataValidityWarning"))
      for section,key,value in (("MODE","MODE","NREL"),("MODE","MODE","SREL"))),
    *(pytest.param("DMI","MODE","MODE",mode,"magnetic FREL",
                    marks=pytest.mark.filterwarnings("ignore::ase2sprkkr.common.warnings.DataValidityWarning"))
      for mode in ("NREL","SREL","SP-SREL")),
])
@pytest.mark.filterwarnings("ignore:^MECHECK BAND uses TASK.ERYDI:ase2sprkkr.common.warnings.DataValidityWarning")
def test_native_save_diagnostic(task, section, option, value, message):
    p = _parameters(task)
    p[section][option].set(value)
    errors = (DataValidityError, DataValidityErrors) if task in ("ARPES","COMPTON","POSANI","EKREL") else DataValidityError
    with pytest.raises(errors, match=message):
        p.validate("save")


@pytest.mark.parametrize("task,section,option,value,message", [
    ("XAS", "TASK", "ME", "NAB", "forces DIPOL"),
    ("MEPLOT","MODE","MODE","NREL","relativistic kappa"),
    ("PLOT2DPR","TASK","BVEC",[1.,2.,0.],"orthogonalizes"),
    ("DOS","ENERGY","ImE",0.,"real axis"),
    ("WFPLOT","MODE","MODE","NREL","forces fully relativistic"),
    ("WFPLOT","ENERGY","NE",3,"only the first energy point"),
    ("FSCAT", "MODE", "MODE", "SP-SREL", "kappa/spin"),
    ("SOCPAR", "MODE", "MODE", "SP-SREL", "relativistic wave-function"),
    ("PSHIFT", "MODE", "SOC", .5, "without SOCTL"),
    ("SOCPAR", "MODE", "SOC", .5, "SOCTL=1e-3"),
    ("PSHIFT", "SITES", "NL", 6, "invalid legends"),
    *(pytest.param("MECHECK","TASK",key,value,message,
                   marks=pytest.mark.filterwarnings("ignore:^MECHECK BAND uses TASK.ERYDI:ase2sprkkr.common.warnings.DataValidityWarning"))
      for key,value,message in [("ERYDI",[0.,0.],"magnitude"),
                               ("NMEFORM",2,"overwrites")]),
    pytest.param("MECHECK","ENERGY","NE",10,"ENERGY does not select",
                 marks=pytest.mark.filterwarnings("ignore:^MECHECK BAND uses TASK.ERYDI:ase2sprkkr.common.warnings.DataValidityWarning")),
    ("XAS", None, None, {"TASK.NONDIPE2": True, "TASK.NONDIPM1": True}, "takes precedence"),
    ("VBPES", None, None, {"TASK.USETFIN": True, "TASK.USETAUNN": True}, "disables USETAUNN"),
    ("PSHIFT", None, None, {"SITES.NL": [2,3], "MODE.MODE": "SP-SREL"}, "uninitialized"),
])
def test_native_save_warning(task, section, option, value, message):
    p = _parameters(task)
    if section is None:
        p.set(value)
    else:
        p[section][option].set(value)
    with pytest.warns(DataValidityWarning, match=message):
        p.validate("save")


@pytest.mark.parametrize("task, values", [
    *(("PHAGEN", {"MODE.MODE": mode}) for mode in ("NREL", "SREL")),
    *(("TORQUE", {"MODE.MODE": mode}) for mode in ("FREL", "SP-SREL")),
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


@pytest.mark.parametrize("task,values,message", [
    ("EKREL", {"TASK.NKDIR": 1, "TASK.KA1": [0.,0.,0.], "TASK.KE1": [0.,0.,0.]}, "nonzero segment"),
    ("EKREL", {"TASK.F-SURF": True, "TASK.ESLICE": 2.}, "ESLICE"),
    ("CLXPS", {"TASK.CL": "4F", "ENERGY.NE": 6}, "4.l.2"),
    ("VBPES", {"TASK.GEOMETRY": 3, "TASK.TETPH": 45.}, "requires PHIPH"),
    ("POSANI", {"TASK.MD2D": True, "TASK.SQQ_RESOLVED": True}, "not implemented"),
    *(("COMPTON", {"TASK." + key: value for key,value in values.items()}, None)
      for values in [
        dict(PPVEC1=[1.,0.,0.]),
        dict(PNVEC=[0.,0.,1.], PPVEC1=[1.,0.,1.]), dict(PNVEC=[0.,0.,1.], PPVEC2=[0.,1.,0.]),
      ]),
    ("CLXPS", {"TASK.ANGQ2": [0.,0.], "TASK.ANGE2": [90.,0.], "TASK.ANGK2": [45.,0.]}, "consecutive"),
    *(("PLOT2DPR", {"TASK.AVEC": a, "TASK.BVEC": b}, "nonzero, nonparallel")
      for a,b in [([0.,0.,0.],[0.,1.,0.]), ([1.,0.,0.],[2.,0.,0.])]),
])
def test_native_option_combination_rejected(task, values, message):
    p = _parameters(task)
    p.set(values)
    errors = (DataValidityError, DataValidityErrors) if task in ("SCF","COMPTON","POSANI") else DataValidityError
    with pytest.raises(errors, match=message):
        p.validate("save")

@pytest.mark.parametrize("name,value", [("GRID", 1), ("NE", 20)])
def test_t1_energy_mesh_is_fixed(name, value):
    p = _parameters("T1")
    with pytest.raises((DataValidityError, ValueError)):
        p.ENERGY[name].set(value)


def test_spleed_energy_and_polarization():
    p = _parameters("SPLEED")
    energy, electron = p.ENERGY, p.SPEC_EL
    assert "EMIN" not in energy and "EMAX" not in energy
    energy.add("EMIN", 1.)
    with warnings.catch_warnings(record=True) as diagnostics:
        warnings.simplefilter("always", DataValidityWarning)
        p.validate("save")
    assert not any("relative energy bounds are present" in str(w.message) for w in diagnostics)
    energy["EMIN"].remove()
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


@pytest.mark.parametrize("task,option,value,message", [
    *((task, "MODE.MODE", mode, "forces IREL")
      for task in ("APS", "NRAES") for mode in ("FREL", "SP-SREL")),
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
    assert p.ENERGY.GRID()[0] == "5"
    text = p.to_string()
    assert "GRID={5}" in text
    with pytest.raises((DataValidityError, DataValidityErrors), match="GRID"):
        p._definition.read_from_string(text.replace("GRID={5}", "GRID={0}"), report_invalid="raise")


@pytest.mark.parametrize("name,value", [("EMIN", .5), ("EMINEV", 2.)])
def test_stoner_single_energy(name, value):
    p = _parameters("STONER")
    energy = p.ENERGY
    upper = name.replace("MIN", "MAX")
    assert all(energy[n]() is None for n in ("EMIN", "EMAX", "EMINEV", "EMAXEV"))
    assert p.SITES.NL() is None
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
