"""X-ray resonant scattering input, based on the common SPR-KKR 9.7 XRAYSPEC reader."""
from ...common.grammar_types import Integer, Keyword, SetOf
from ..input_parameters_definitions import InputParametersDefinition, InputValueDefinition as V
from ..task_definition import TaskDefinition
from ._file_manifests import TAU_DIR, XRAY_RATE
from ._sections import CONTROL, ENERGY, MODE, SITES, TASK, TAU
from ._xray import validate_xray


task = TaskDefinition(
    "XRS", supports=(), experimental=True, executable="kkrgen", mpi=False,
    cache_files=(TAU_DIR,),
    result_files=(XRAY_RATE,),
)


def definition():
    energy = ENERGY(single_contour=True, ne_min=2, emin=False, emax=4.0, emax_info="Explicit upper scan bound in Ry", grid=6, ne=180, ime=0.01)
    task_section = TASK("XRS", add=[
        V("IT", Integer(min=1), 1, is_always_added=False, info="Atom type, not site index."),
        V("CL", Keyword(*(f"{n}{s}" for n in range(1, 6) for s in "SPDF")), "2P", is_always_added=False),
        V("ME", Keyword("ADA", "NAB", "GRV"), "ADA", is_always_added=False),
        V("NE3", Integer(min=1), 40, is_always_added=False, info="Points on the third energy integration, GRID=7."),
        V("EMAX3", float, 8.0, is_always_added=False, info="Third integration upper bound in Ry."),
        V("TSELECT", Integer(min=0, max=2), 0, is_always_added=False, info="0 both terms; 1 resonant; 2 non-resonant."),
        V("POLOBS", Keyword("S", "C"), "S", is_always_added=False, info="Spherical (+,-,z) or Cartesian (x,y,z) polarization."),
        V("DIPOL", Integer(min=0, max=1), 0, is_always_added=False, info="0 includes non-dipole terms; NAB forces 1."),
        V("TAUCORE", SetOf(float, min_length=1, max_length=2), is_optional=True, info="Core widths in eV; last entry repeats. Read by XRAYSPEC, but no use in the RXRS rate is established."),
        V("GFCONVRH", False), V("WRREGIRR", False),
        V("NONDIPE2", False), V("NONDIPM1", False),
        V("FRAMETET", float, is_optional=True, info="Frame Euler angle in degrees."),
        V("FRAMEPHI", float, is_optional=True, info="Frame Euler angle in degrees."),
        V("FRAMEGAM", float, is_optional=True, info="Frame Euler angle in degrees."),
    ])
    return InputParametersDefinition(
        "xrs",
        [CONTROL("XRS", single_contour=True), TAU(directory=True), MODE(), energy, task_section, SITES()],
        validators=validate_xray,
        info="X-ray resonant scattering through the common XRAYSPEC workflow.",
        description="Three-integration resonant scattering tensor; requires NE matching the first TAU contour. "
                    "Native SIG is only partly initialized, so numerical results require Fortran repair. "
                    "OUTPUT is forced to SIGMA and MESPLIT to true. Dynamic workflow is not read for XRS."
    )
