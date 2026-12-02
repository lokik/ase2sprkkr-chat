"""SIGMA grammar and source-derived constraints; no solver execution."""
import io
from ..input_parameters import InputParameters


def parameters():
    p = InputParameters.create("SIGMA")
    p.CONTROL.POTFIL.set("Fe.pot")
    return p


def test_sea_projectors_frame_roundtrip():
    p = parameters()
    p.ENERGY.GRID.set([5])
    p.ENERGY.NE.set([30])
    p.TASK.SIGSPROJ.set([1, 2, 3])
    p.TASK.FRAMEGAM.set(45.)
    p.TASK.SP_NO_ALPHA.set(True)
    q = p._definition.read_from_file(io.StringIO(p.to_string()))
    assert q.ENERGY.NE().tolist() == [30]
    assert q.TASK.SIGSPROJ().tolist() == [1, 2, 3]
    assert q.TASK.SP_NO_ALPHA() is True and q.TASK.FRAMEGAM() == 45.


def test_nabla_and_nonmag():
    p = parameters()
    p.CONTROL.NONMAG.set(True)
    p.TASK.SIGSPROJ.set([9])
    p.validate("save")
