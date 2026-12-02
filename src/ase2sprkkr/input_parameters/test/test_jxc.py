import pickle
import pytest
from ase2sprkkr.common.warnings import DataValidityError, DataValidityErrors
from ase2sprkkr.input_parameters.input_parameters import InputParameters


def parameters():
    p = InputParameters.create("JXC")
    p.CONTROL.POTFIL = "Fe.pot"
    return p


@pytest.mark.parametrize("task", ["JXC", "DMI"])
def test_defaults_round_trip(tmp_path, task):
    p = InputParameters.create(task)
    p.CONTROL.POTFIL = "Fe.pot"
    assert p.task_definition.mpi and p.task_definition.executable == "kkrgen"
    assert p.name == "jxc"
    assert p.TASK.TASK() == task
    assert p.TASK.JXC() == (task == "JXC") and p.TASK.DMI() == (task == "DMI")
    assert p.TAU.BZINT() == "POINTS" and p.ENERGY.NE().tolist() == [30]
    text = p.to_string(validate=True)
    assert f"\n\t{task}\n" in text
    assert ("\n\tDMI\n" if task == "JXC" else "\n\tJXC\n") not in text
    assert "NE={30}" in text and "ImE=0.01" in text and "EMAX=" not in text
    assert "CLURAD=2.2" in text and "QREPONLY" not in text
    path = tmp_path / "input.in"
    p.save_to_file(path, atoms=False)
    q = InputParameters.from_file(path)
    assert q.task_name == q.TASK.TASK() == task
    assert q.ENERGY.GRID().tolist() == ["5"]
    for restored in (q, p.copy(copy_values=True), pickle.loads(pickle.dumps(p))):
        assert restored.TASK.JXC() == (task == "JXC")
        assert restored.TASK.DMI() == (task == "DMI")
        assert restored.ENERGY.NE().tolist() == [30] and restored.ENERGY.ImE() == 0.01
        assert restored.to_string() == text


def test_at_least_one_calculation_is_required():
    p = parameters()
    p.TASK.JXC = False
    with pytest.raises(DataValidityError, match="At least one of TASK.JXC or TASK.DMI"):
        p.validate("save")


def test_sp_srel_supported_for_jxc_only():
    p = parameters()
    p.MODE.MODE = "SP-SREL"
    p.validate("save")

    p.TASK.DMI = True
    with pytest.raises(DataValidityError, match="DMI requires magnetic FREL"):
        p.validate("save")


@pytest.mark.parametrize("task,shells", [("JXC", 2), ("DMI", 0)])
def test_cluster_options(tmp_path, task, shells):
    p = InputParameters.create(task)
    p.CONTROL.POTFIL = "Fe.pot"
    p.TASK.EXCLUDE = ["Cu"]
    p.validate("save")
    p.TASK.EXCLUDE.clear()
    p.TASK.set({"NSHLCLU": shells, "SELECT": ["Fe", "Co"], "QREPONLY": True})
    path = tmp_path / "selected.in"
    p.save_to_file(path, atoms=False)
    q = InputParameters.from_file(path)
    assert q.TASK.SELECT().tolist() == ["Fe", "Co"] and q.TASK.QREPONLY()
    assert q.TASK.NSHLCLU() == shells
    assert f"NSHLCLU={shells}" in q.to_string() and "QREPONLY" in q.to_string()
    p.TASK.EXCLUDE = ["Ni"]
    with pytest.raises(DataValidityError, match="mutually exclusive"):
        p.validate("save")


@pytest.mark.parametrize("name,value", [("GRID", 3), ("GRID", [5, 3]), ("NE", [32, 10]), ("SPLITSS", True)])
def test_unsupported_contour(name, value):
    p = parameters()
    p.ENERGY[name].set(value)
    with pytest.raises(DataValidityError, match="one GRID=5"):
        p.validate("save")


@pytest.mark.parametrize("value", ["WEYL", "CLUSTER"])
def test_unsupported_integration(value):
    p = parameters()
    p.TAU.BZINT = value
    with pytest.raises(DataValidityError, match="BZINT=POINTS"):
        p.validate("save")


@pytest.mark.parametrize("value", [0, -1])
def test_invalid_mesh(value):
    with pytest.raises(DataValidityError):
        parameters().ENERGY.NE = value


@pytest.mark.filterwarnings("ignore::ase2sprkkr.common.warnings.DataValidityWarning")
@pytest.mark.parametrize("section,name,value", [("MODE", "MODE", "NREL"), ("MODE", "MODE", "SREL"), ("CONTROL", "NONMAG", True)])
def test_nonmagnetic_modes_rejected(section, name, value):
    p = parameters()
    p[section][name].set(value)
    with pytest.raises(DataValidityError, match="magnetic|magnetic calculation"):
        p.validate("save")


@pytest.mark.filterwarnings("ignore::ase2sprkkr.common.warnings.DataValidityWarning")
@pytest.mark.parametrize("mode", ["NREL", "SREL", "SP-SREL"])
def test_dmi_requires_frel(mode):
    p = InputParameters.create("DMI")
    p.CONTROL.POTFIL = "Fe.pot"
    p.MODE.MODE = mode
    with pytest.raises(DataValidityError, match="magnetic FREL"):
        p.validate("save")
