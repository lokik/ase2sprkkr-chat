"""CHILANDAU grammar and source-derived constraints; no solver execution."""
import io
import pickle
import pytest
from ..input_parameters import InputParameters
from ...common.warnings import DataValidityError, DataValidityErrors


@pytest.fixture(params=["CHI", "CHILANDAU"])
def p(request):
    p = InputParameters.create(request.param)
    p.CONTROL.POTFIL.set("Fe.pot")
    return p


def test_defaults_roundtrip_pickle(p):
    text = p.to_string()
    q = p._definition.read_from_file(io.StringIO(text))
    assert q.TASK.TASK() == p.task_name
    assert q.ENERGY.GRID().tolist() == ["5"]
    assert q.ENERGY.NE().tolist() == [30]
    assert "EMAX=" not in text and "FULLPOT" not in text
    if p.task_name == "CHI":
        assert q.MODE.NCHIITER() == 1 and "NCHIITER=1" in text
        assert "NOSYMCHI" not in text
    else:
        assert "CLURAD=2.2" in text and "QREPONLY" not in text
    restored = pickle.loads(pickle.dumps(q))
    assert restored.to_string() == q.to_string()
    assert "_grammar_cache" not in restored._definition.__dict__
    # Parsing remains available and re-creates the compiled grammar lazily.
    assert restored._definition.grammar() is restored._definition.grammar()
    assert restored._definition.read_from_string(text).to_string() == q.to_string()
    assert p.task_definition.executable == "kkrchi"
    assert p.task_definition.mpi is False


@pytest.mark.parametrize("p", ["CHILANDAU"], indirect=True)
def test_shell_selection_roundtrip(p):
    p.TASK.NSHLCLU.set(0)
    p.TASK.SELECT.set(["Fe", "Co"])
    p.TASK.PRINT.set(2)
    q = p._definition.read_from_file(io.StringIO(p.to_string()))
    assert q.TASK.NSHLCLU() == 0
    assert q.TASK.SELECT().tolist() == ["Fe", "Co"]
    assert q.TASK.PRINT() == 2


def test_nonmag_allowed(p):
    p.CONTROL.NONMAG.set(True)
    p.validate("save")


@pytest.mark.parametrize("option,value,match", [
    ("MODE.MODE", "SREL", "FREL"),
    ("SCF.FULLPOT", True, "FULLPOT"),
    ("TAU.BZINT", "TETRA", "POINTS"),
    ("ENERGY.GRID", [3], "GRID=5"),
    ("ENERGY.SPLITSS", True, "GRID=5"),
    ("ENERGY.NE", [0], None),
])
def test_invalid(p, option, value, match):
    with pytest.raises((DataValidityError, DataValidityErrors, ValueError), match=match):
        p.set({option: value})
        p.validate("save")


@pytest.mark.parametrize("p", ["CHILANDAU"], indirect=True)
def test_exclusive_selectors(p):
    p.TASK.SELECT.set(["Fe"])
    p.TASK.EXCLUDE.set(["Co"])
    with pytest.raises((DataValidityError, DataValidityErrors), match="mutually exclusive"):
        p.validate("save")


@pytest.mark.parametrize("p,option,value,match", [
    ("CHI", "MODE.OP", "DMFT", "OP=NONE"),
    ("CHI", "MODE.NCHIITER", 2, None),
    ("CHILANDAU", "TASK.CLURAD", -1., "CLURAD"),
    ("CHILANDAU", "TASK.CLURAD", float("nan"), "CLURAD"),
], indirect=["p"])
def test_task_specific_invalid(p, option, value, match):
    with pytest.raises((DataValidityError, DataValidityErrors, ValueError), match=match):
        p.set({option: value})
        p.validate("save")


@pytest.mark.parametrize("p", ["CHI"], indirect=True)
def test_mode_controls_roundtrip(p):
    p.MODE.PRINT.set(2)
    p.TASK.CHIPRINT.set(3)
    p.TASK.NOSYMCHI.set(True)
    p.MODE.OP.set("BROOKS")
    q = p._definition.read_from_file(io.StringIO(p.to_string()))
    assert q.MODE.PRINT() == 2
    assert q.TASK.CHIPRINT() == 3
    assert q.TASK.NOSYMCHI() is True
    assert q.MODE.OP() == "BROOKS"
