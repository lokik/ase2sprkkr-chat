"""Native mode constraints and bounded integer options across task definitions."""

import pytest
from ..input_parameters import InputParameters
from ...common.warnings import DataValidityError


@pytest.mark.parametrize("task,option,value,message", [
    (task, "OP", method, "does not support MODE.OP" if task == "WFPLOT" else "does not support")
    for task in ("AES", "CLXPS", "PLOT2DPR", "PLOTPRS", "T1", "MECHECK", "WFPLOT",
                 "APS", "NRAES", "FSCAT", "PSHIFT", "SOCPAR")
    for method in ("DMFT", "LDA+U")
] + [
    (task, "MODE", mode, message)
    for tasks, modes, message in [
        (("AES","CLXPS","VBPES","MECHECK"), ("NREL","SREL","SP-SREL"), "IREL=3"),
        (("STONER",), ("NREL","SREL","SP-SREL"), "WAVFUN_READ_REL"),
        (("T1",), ("NREL","SREL"), "not available"),
        (("JALF","JORB"), ("NREL","SREL","SP-SREL"), "use FREL"),
    ] for task in tasks for mode in modes
])
@pytest.mark.filterwarnings("ignore:^MECHECK BAND uses TASK.ERYDI:ase2sprkkr.common.warnings.DataValidityWarning")
def test_native_mode_restriction(task, option, value, message):
    p = InputParameters.create(task)
    p.CONTROL.POTFIL = "Fe.pot"
    p.MODE[option].set(value)
    with pytest.raises(DataValidityError, match=message):
        p.validate("save")


@pytest.mark.parametrize("task,section,option,value", [
    (task, "ENERGY", "NE", value)
    for task in ("BONDING","BSDOSIJ","PHAGEN","PLOTPRS","TORQUE","FSCAT","PSHIFT","SOCPAR")
    for value in (0,-1)
] + [
    ("BONDING","ENERGY","NE",1),
    *((task,"ENERGY","NE",0) for task in ("JALF","JORB","FMAG")),
    *(("AES","TASK","NEME",value) for value in (0,1,2)),
    *(("EKREL","TASK",key,value) for key,value in (("NE",1),("NK",1),("NKDIR",10))),
    *(("PLOT2DPR","TASK",key,0) for key in ("NA","NB")),
    *((task,"TASK",key,value) for task in ("MEPLOT","WFPLOT") for key,value in (("ITSEL",0),("L",-1))),
    ("MEPLOT","TASK","NEPHOT",0), ("MEPLOT","TASK","SEFIN",4),
])
def test_invalid_native_count(task, section, option, value):
    p = InputParameters.create(task)
    p.CONTROL.POTFIL = "Fe.pot"
    with pytest.raises(DataValidityError):
        p[section][option].set(value)
