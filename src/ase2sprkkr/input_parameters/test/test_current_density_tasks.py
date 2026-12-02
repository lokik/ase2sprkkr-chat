import pickle
import pytest
from ase2sprkkr.common.warnings import DataValidityError, DataValidityWarning
from ase2sprkkr.input_parameters.input_parameters import InputParameters


@pytest.fixture(params=["JALF", "JORB", "FMAG"])
def task(request):
    return request.param


@pytest.fixture
def p(task):
    p = InputParameters.create(task)
    p.CONTROL.POTFIL = "Fe.pot"
    return p


def test_defaults_round_trip(p, tmp_path, task):
    assert p.task_definition.mpi == (task == "FMAG")
    assert p.task_definition.executable == "kkrgen"
    assert p.ENERGY.GRID().tolist() == ["5"] and p.ENERGY.NE().tolist() == [30]
    text = p.to_string(validate=True)
    assert "EMAX=" not in text
    assert task in p.TASK.to_string()
    path = tmp_path / "input.in"
    p.save_to_file(path, atoms=False)
    assert InputParameters.from_file(path).to_string() == text
    assert pickle.loads(pickle.dumps(p)).to_string() == text


@pytest.mark.parametrize("name,value", [("SPLITSS", True), ("GRID", [5, 3]), ("NE", [30, 10])])
def test_split_contour_rejected(p, name, value):
    p.ENERGY[name].set(value)
    with pytest.raises(DataValidityError):
        p.validate("save")


def test_other_contour_warns(p):
    p.ENERGY.GRID = 3
    with pytest.warns(DataValidityWarning, match="GRID=5"):
        p.validate("save")


@pytest.mark.parametrize("task,mode", [
    (task, mode) for task in ("JALF", "JORB") for mode in ("NREL", "SREL", "SP-SREL")
])
def test_relativistic_requirement(task, mode):
    p = InputParameters.create(task)
    p.CONTROL.POTFIL = "Fe.pot"
    p.MODE.MODE = mode
    with pytest.raises(DataValidityError, match="use FREL"):
        p.validate("save")


@pytest.mark.parametrize("mode", ["NREL", "SREL"])
def test_nonmagnetic_normalization_warning(mode):
    p = InputParameters.create("FMAG")
    p.CONTROL.POTFIL = "Fe.pot"
    p.MODE.MODE = mode
    with pytest.warns(DataValidityWarning, match="divide by zero"):
        p.validate("save")


def test_empty_mesh_rejected(p):
    with pytest.raises(DataValidityError):
        p.ENERGY.NE = 0


def test_diagnostic_channel_capacity():
    p = InputParameters.create("JALF")
    p.CONTROL.POTFIL = "Fe.pot"
    p.SITES.NL = [2]
    with pytest.raises(DataValidityError, match="three channels"):
        p.validate("save")
    p.SITES.NL = [3]
    p.validate("save")
