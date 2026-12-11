"""X-ray emission input, based on the common SPR-KKR 9.7 XRAYSPEC reader."""
from ...common.grammar_types import Integer, Keyword, SetOf
from ..input_parameters_definitions import InputParametersDefinition, InputValueDefinition as V
from ..task_definition import TaskDefinition
from ._file_manifests import TAU_DIR, XRAY_RATE
from ._sections import CONTROL, ENERGY, MODE, SITES, TASK, TAU
from ._xray import validate_xray


task = TaskDefinition(
    "XES", supports=(), experimental=True, executable="kkrgen", mpi=False,
    cache_files=(TAU_DIR,),
    result_files=(XRAY_RATE,),
)


def definition():
    energy = ENERGY(single_contour=True, ne_min=2, emax=None, emax_info="XES forces the upper bound to EF", grid=3, ne=300, ime=0.01)
    task_section = TASK("XES", add=[
        V("IT", Integer(min=1), 1, is_always_added=False, info="Atom type, not site index."),
        V("CL", Keyword(*(f"{n}{s}" for n in range(1, 6) for s in "SPDF")), "2P", is_always_added=False),
        V("ME", Keyword("ADA", "NAB", "GRV"), "ADA", is_always_added=False),
        V("OUTPUT", Keyword("BARN", "MBARN", "SIGMA"), "BARN", is_always_added=False),
        V("POLOBS", Keyword("S", "C"), "S", is_always_added=False, info="Spherical (+,-,z) or Cartesian (x,y,z) polarization."),
        V("DIPOL", Integer(min=0, max=1), 0, is_always_added=False, info="0 includes non-dipole terms; NAB forces 1."),
        V("TAUCORE", SetOf(float, min_length=1, max_length=2), is_optional=True, info="Core widths in eV; last entry repeats. Read by XRAYSPEC, but no use in the RXES rate is established."),
        V("GFCONVRH", False), V("WRREGIRR", False),
        V("NONDIPE2", False), V("NONDIPM1", False),
        V("FRAMETET", float, is_optional=True, info="Frame Euler angle in degrees."),
        V("FRAMEPHI", float, is_optional=True, info="Frame Euler angle in degrees."),
        V("FRAMEGAM", float, is_optional=True, info="Frame Euler angle in degrees."),
    ])
    return InputParametersDefinition(
        "xes",
        [CONTROL("XES", single_contour=True), TAU(directory=True), MODE(), energy, task_section, SITES()],
        validators=validate_xray,
        info="X-ray emission through the common XRAYSPEC workflow.",
        description="Requires an occupied-state TAU directory with NE matching ENERGY.NE, or a workflow producing it. "
                    "Native XES forces EMAX=EF. RXES shares the calculation with RXAS; numerical emission "
                    "interpretation is unverified. MESPLIT is forced true and is not exposed as a tunable flag."
    )
