"""ARPES native reader domains, retaining valid single-point scans."""
import io
import pickle
import pytest
from ..input_parameters import InputParameters
from ...common.warnings import DataValidityError, DataValidityErrors


def parameters():
    p = InputParameters.create("ARPES")
    p.CONTROL.POTFIL.set("Fe.pot")
    return p


def test_defaults_roundtrip_pickle():
    p = parameters()
    q = p._definition.read_from_file(io.StringIO(p.to_string()))
    assert q.ENERGY.EWORK_EV() == 4.2
    assert q.SPEC_STR.N_LAYDBL().tolist() == [10, 10]
    assert q.SPEC_EL.NT() == 1 and q.SPEC_EL.NP() == 1
    assert pickle.loads(pickle.dumps(q)).to_string() == q.to_string()
    assert p.task_definition.executable == "kkrspec"


def test_single_k_point_roundtrip():
    p = parameters()
    p.SPEC_EL.K1.set([1., 0.])
    with pytest.raises((DataValidityError, DataValidityErrors), match="requires NK1"):
        p.validate("save")
    p.SPEC_EL.K1.set([0., 0.])
    p.SPEC_EL.NK1.set(1)
    q = p._definition.read_from_file(io.StringIO(p.to_string()))
    assert q.SPEC_EL.NK1() == 1


@pytest.mark.parametrize("task", ["ARPES", "AIPES", "BAND", "SPLEED", "CLPES"])
def test_crystal_vector_flag_matches_native_presence_semantics(task):
    p = InputParameters.for_task(task)
    p.CONTROL.POTFIL = "Fe.pot"
    assert p.TASK.CRYS_VECS() is False
    assert "CRYS_VEC" not in p.TASK
    assert "CRYS_VECS" not in p.to_string(validate=True)

    p.TASK.CRYS_VECS = True
    text = p.to_string(validate=True)
    assert "CRYS_VECS" in text
    q = InputParameters.for_task(task)
    q.read_from_file(io.StringIO(text))
    assert q.TASK.CRYS_VECS() is True
    assert q.task_name == task


def test_ignored_extra_k_directions():
    p = parameters()
    p.SPEC_EL.K3.set([1., 0.])
    with pytest.raises((DataValidityError, DataValidityErrors), match="does not read"):
        p.validate("save")
