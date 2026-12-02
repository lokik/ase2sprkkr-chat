"""OPTABS source-derived constraints; no numerical solver run."""
import io
from ..input_parameters import InputParameters


def parameters():
    p = InputParameters.create("OPTABS")
    p.CONTROL.POTFIL.set("Fe.pot")
    return p


def test_frequency_resolution_roundtrip():
    p = parameters()
    p.TASK.NEB.set(150)
    p.TASK.NOMEGA.set(150)
    p.TASK.FRAMEGAM.set(45.)
    p.CONTROL.NONMAG.set(True)
    q = p._definition.read_from_file(io.StringIO(p.to_string()))
    assert q.TASK.NEB() == 150 and q.TASK.FRAMEGAM() == 45.
