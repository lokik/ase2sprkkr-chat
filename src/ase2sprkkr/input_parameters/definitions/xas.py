"""X-ray absorption input, audited against SPR-KKR 9.7 XRAYSPEC."""
from ...common.grammar_types import Integer, Keyword
from ..input_parameters_definitions import InputParametersDefinition, InputValueDefinition as V
from ..task_definition import TaskDefinition
from ._file_manifests import TAU_DIR, XRAY_RATE
from ._sections import CONTROL, TASK, TAU, ENERGY, SITES, MODE
from ._xray import validate_xray


task = TaskDefinition(
    "XAS", supports={"3d", "2d"}, executable="kkrgen", mpi=False, output_reader="XAS",
    cache_files=(TAU_DIR,),
    result_files=(XRAY_RATE,),
)


def definition():
    energy = ENERGY(single_contour=True, ne_min=2, emax=4.0, emax_info="Upper bound in Ry; native XAS default",
                    grid=6, ne=180, ime=0.01)
    return InputParametersDefinition(
        "xas",
        [CONTROL("XAS", single_contour=True), TAU(directory=True), MODE(), energy,
        TASK("XAS", add=[
            V("IT", Integer(min=1), 1, info="Atom type index, not site index."),
            V("CL", Keyword(*(f"{n}{s}" for n in range(1, 6) for s in "SPDF")), "2P", info="Initial core shell."),
            V("OUTPUT", Keyword("MBARN", "BARN", "SIGMA"), is_optional=True, info="Default cross section in Mb; SIGMA uses 10^15/s."),
            V("ME", Keyword("ADA", "NAB", "GRV"), "ADA", is_always_added=False),
            V("POLOBS", Keyword("S", "C"), "S", is_always_added=False),
            V("DIPOL", Integer(min=0, max=1), 0, is_always_added=False),
            V("GFCONVRH", False), V("WRREGIRR", False),
            V("NONDIPE2", False), V("NONDIPM1", False),
            V("FRAMETET", float, 0.0, is_expert=True, is_optional=True, info="Frame Euler polar angle in degrees."),
            V("FRAMEPHI", float, 0.0, is_expert=True, is_optional=True, info="Frame Euler azimuth in degrees."),
            V("FRAMEGAM", float, 0.0, is_expert=True, is_optional=True, info="Third frame Euler angle in degrees."),
        ]), SITES()],
        validators=validate_xray,
        info="Calculates X-ray absorption spectra",
        description="Requires NE to match the first TAU contour and a valid core shell in the potential. "
                    "Frame angles rotate the polarization frame. Native MPI exits before XRAYSPEC. "
                    "MECHECK is a separate task, not an XAS option; MESPLIT is forced true. "
                    "The DYNAMICAL alternative workflow is not covered by this definition."
    )
