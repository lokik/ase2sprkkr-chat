"""Explicit native inputs: one serialization contract for task-specific values."""

import numpy as np
import pytest

from ..input_parameters import InputParameters
from ...common.warnings import DataValidityError, DataValidityErrors


@pytest.mark.parametrize("task, values", [
    ("AES", {"IT": 2, "CL": "3D", "NEME": 12, "PRINTME": True, "PRINTAME": True}),
    ("APS", {"IT": 2, "CL": "3D", "CALCLS": True, "OUTGNU": True, "GAMMA": .2}),
    ("NRAES", {"IT": 2, "CL": "3D", "CALCLS": True, "OUTGNU": True}),
    ("OPTABS", {"NEB": 150, "NOMEGA": 150, "FRAMEGAM": 45., "CONTROL.NONMAG": True}),
    ("SIGMA", {"ENERGY.GRID": [5], "ENERGY.NE": [30], "SIGSPROJ": [1, 2, 3],
               "FRAMEGAM": 45., "SP_NO_ALPHA": True}),
    ("AIPES", {"ENERGY.EWORK_EV": 5., "SPEC_PH.EPHOT": 1253.6}),
    ("BAND", {"SPEC_EL.K1": [1., 0.], "SPEC_EL.NK1": 20, "SPEC_BAND.CALC_TRANS_PROB": True}),
    ("T1", {"ENERGY.ImE": .01}),
    ("PLOT2DPR", {"AVEC": [3., 0., 0.], "BVEC": [0., 1., 0.],
                  "DVEC": [-1., 0., 0.], "NA": 60, "NB": 20}),
    *(("PLOTPRS", {"MODE.MODE": mode, "CONTROL.SFNFIL": "custom.sfn"})
      for mode in ("NREL", "SREL", "SP-SREL", "FREL")),
    *(("DOS", {"MODE.MODE": mode, "ENERGY.EMINEV": -10., "ENERGY.EMAXEV": 5.})
      for mode in ("NREL", "SREL", "SP-SREL")),
    ("TDOBS", {"TAU.TAUDIR": "old.tau.dir", "TAU.TAUPATH": "cache"}),
    ("CHILANDAU", {"NSHLCLU": 0, "SELECT": ["Fe", "Co"], "PRINT": 2}),
    ("CHI", {"MODE.PRINT": 2, "CHIPRINT": 3, "NOSYMCHI": True, "MODE.OP": "BROOKS"}),
])
def test_explicit_native_roundtrip(task, values):
    p = InputParameters.create(task)
    p.CONTROL.POTFIL = "Fe.pot"
    values = {key if "." in key else "TASK." + key: value for key, value in values.items()}
    p.set(values)
    strict = task in ("AES", "APS", "NRAES", "T1", "PLOT2DPR", "PLOTPRS", "TDOBS")
    text = p.to_string(validate=True) if strict else p.to_string()
    parsed = p._definition.read_from_string(text)
    if task in ("AES", "APS", "NRAES", "PLOT2DPR"):
        assert parsed.to_string() == text
    else:
        checked = {
            "OPTABS": ("TASK.NEB", "TASK.FRAMEGAM"),
            "SIGMA": ("ENERGY.NE", "TASK.SIGSPROJ", "TASK.FRAMEGAM", "TASK.SP_NO_ALPHA"),
        }.get(task, values)
        for key in checked:
            section, name = key.split(".")
            np.testing.assert_equal(parsed[section][name](), values[key])
    if task == "DOS":
        assert "EMINEV=-10.0" in text and "EMAXEV=5.0" in text
        assert "EMIN=" not in text and "EMAX=" not in text
        parsed.validate("save")
    if task == "PLOT2DPR":
        assert "NB=20" in text
    if task == "PLOTPRS":
        assert "SFNFIL=custom.sfn" in text
    if task == "CHILANDAU":
        parsed.TASK.EXCLUDE = ["Co"]
        with pytest.raises((DataValidityError, DataValidityErrors), match="mutually exclusive"):
            parsed.validate("save")
    if task == "TDOBS":
        assert parsed.TASK.TASK() == parsed.CONTROL.ADSI() == "TDOBS"
        assert not parsed.task_definition.mpi and parsed.task_definition.executable == "kkrgen"


@pytest.mark.parametrize("task, values", [
    ("TORQUE", {"THETAQ": [90., 45.], "PHIQ": [0., 90.]}),
    ("XAS", {"IT": 2, "CL": "3D", "POLOBS": "C", "OUTPUT": "SIGMA",
             "FRAMEGAM": 20., "ENERGY.EMAX": 2.}),
    ("XES", {"IT": 2, "CL": "3D", "POLOBS": "C", "TAUCORE": [.4, .6],
             "FRAMETET": 30., "WRREGIRR": True}),
    ("XRS", {"NE3": 60, "EMAX3": 10., "TSELECT": 1, "TAUCORE": [.3, .5], "POLOBS": "C"}),
])
def test_explicit_native_file_roundtrip(tmp_path, task, values):
    p = InputParameters.create(task)
    p.CONTROL.POTFIL = "rotated.pot" if task == "TORQUE" else "Fe.pot"
    values = {key if "." in key else "TASK." + key: value for key, value in values.items()}
    p.set(values)
    path = tmp_path / "options.in"
    p.save_to_file(path, atoms=False)
    parsed = InputParameters.from_file(path)
    assert parsed.task_name == task
    for key, value in values.items():
        section, name = key.split(".")
        np.testing.assert_equal(parsed[section][name](), value)
