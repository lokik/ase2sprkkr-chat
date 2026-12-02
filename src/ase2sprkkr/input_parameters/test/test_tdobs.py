import io
from ..input_parameters import InputParameters


def test_tdobs_roundtrip():
    p = InputParameters.create("TDOBS")
    p.CONTROL.POTFIL.set("Fe.pot")
    p.TAU.TAUDIR.set("old.tau.dir")
    p.TAU.TAUPATH.set("cache")
    q = p._definition.read_from_file(io.StringIO(p.to_string(validate=True)))
    assert q.TAU.TAUDIR() == "old.tau.dir"
    assert q.TAU.TAUPATH() == "cache"
    assert q.TASK.TASK() == "TDOBS"
    assert q.CONTROL.ADSI() == "TDOBS"
    assert not q.task_definition.mpi
    assert q.task_definition.executable == "kkrgen"
