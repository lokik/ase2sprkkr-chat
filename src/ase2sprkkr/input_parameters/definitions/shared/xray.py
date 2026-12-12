"""Shared input options and validation for native XRAYSPEC tasks."""

from ....common.grammar_types import Integer, Keyword, Real, SetOf
from ....sprkkr.sprkkr_grammar_types import CoreShell
from ...input_parameters_definitions import InputValueDefinition as V
from ..sections import TASK
from .geometry import frame_angles
from ....common.warnings import DataValidityError, DataValidityWarning, only_complete


def XRAY_TASK(task, add=(), *, core_always_added=False, frame_default=None, frame_expert=False):
    """Common XRAYSPEC options with task-specific additions and defaults."""
    return TASK(task, add=[
        V("IT", Integer(min=1), 1, is_always_added=core_always_added, info="Atom type index, not site index."),
        V("CL", CoreShell(max_n=5), "2P", is_always_added=core_always_added, info="Initial core shell."),
        V("ME", Keyword("ADA", "NAB", "GRV"), "ADA", is_always_added=False),
        V("POLOBS", Keyword("S", "C"), "S", is_always_added=False,
          info="Spherical (+,-,z) or Cartesian (x,y,z) polarization."),
        V("DIPOL", Integer(min=0, max=1), 0, is_always_added=False,
          info="0 includes non-dipole terms; NAB forces 1."),
        *frame_angles(frame_default, expert=frame_expert),
        *add,
        V("GFCONVRH", False), V("WRREGIRR", False),
        V("NONDIPE2", False), V("NONDIPM1", False),
    ])


def TAUCORE(*, info):
    return V("TAUCORE", SetOf(Real(min=0), min_length=1, max_length=2),
             is_optional=True,
             info="Nonnegative core widths in eV; zero uses the native width table, last entry repeats. " + info)


@only_complete
def validate_xray(parameters):
    TASK = parameters.TASK
    ENERGY = parameters.ENERGY
    if "EMAX3" in TASK:
        upper = ENERGY.EMAX()
        if upper is not None and TASK.EMAX3() <= upper:
            yield DataValidityError("EMAX3 must be above ENERGY.EMAX.")
    if TASK.NONDIPE2() and TASK.NONDIPM1():
        yield DataValidityWarning("NONDIPE2 takes precedence over NONDIPM1.")
    if TASK.ME() == "NAB" and TASK.DIPOL() == 0:
        yield DataValidityWarning("ME=NAB forces DIPOL=1 in XRAYSPEC.")
