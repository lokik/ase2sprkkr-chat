"""SIGMA grammar and source-derived constraints; no solver execution."""
from ..input_parameters import InputParameters


def parameters():
    p = InputParameters.create("SIGMA")
    p.CONTROL.POTFIL.set("Fe.pot")
    return p


def test_nabla_and_nonmag():
    p = parameters()
    p.CONTROL.NONMAG.set(True)
    p.TASK.SIGSPROJ.set([9])
    p.validate("save")
