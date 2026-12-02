import pickle
import pytest
from ase2sprkkr.common.warnings import DataValidityError, DataValidityWarning
from ase2sprkkr.input_parameters.input_parameters import InputParameters


@pytest.fixture(params=["APS", "NRAES"])
def task(request):
    return request.param


@pytest.fixture
def p(task):
    p = InputParameters.create(task)
    p.CONTROL.POTFIL = "Fe.pot"
    return p


def test_defaults_round_trip(p, task, tmp_path):
    assert p.MODE.MODE() == "SREL" and not p.task_definition.mpi
    assert p.TASK.CL() == "2P"
    if task == "APS":
        assert p.TASK.GAMMA() is None
        assert "GAMMA=" not in p.TASK.to_string()
    text = p.to_string(validate=True)
    for name in ("IT", "CL"):
        assert f"{name}=" not in p.TASK.to_string()
    path = tmp_path / "input.in"
    p.save_to_file(path, atoms=False)
    assert InputParameters.from_file(path).to_string() == text
    assert pickle.loads(pickle.dumps(p)).to_string() == text


def test_explicit_options_round_trip(p, task):
    values = {"IT": 2, "CL": "3D", "CALCLS": True, "OUTGNU": True}
    if task == "APS":
        values["GAMMA"] = .2
    p.TASK.set(values)
    text = p.to_string(validate=True)
    assert p._definition.read_from_string(text).to_string() == text


def test_invalid_shell(p):
    p.TASK.CL = "1P"
    with pytest.raises(DataValidityError, match="l < n"):
        p.validate("save")


def test_unsupported_sixth_shell(p):
    with pytest.raises(DataValidityError, match="TASK.CL"):
        p.TASK.CL = "6S"


@pytest.mark.parametrize("op", ["DMFT", "LDA+U"])
def test_correlations_rejected(p, op):
    p.MODE.OP = op
    with pytest.raises(DataValidityError, match="does not support"):
        p.validate("save")


def test_mode_override_warning(p):
    p.MODE.MODE = "SP-SREL"
    with pytest.warns(DataValidityWarning, match="forces IREL"):
        p.validate("save")


def test_disabled_broadening_warning():
    p = InputParameters.create("APS")
    p.CONTROL.POTFIL = "Fe.pot"
    p.TASK.GAMMA = 0.0
    with pytest.warns(DataValidityWarning, match="disables"):
        p.validate("save")


def test_capacity_rejected(p):
    p.ENERGY.NE = 1
    with pytest.raises(DataValidityError, match="two DOS energies"):
        p.validate("save")
