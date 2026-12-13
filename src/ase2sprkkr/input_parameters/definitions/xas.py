"""X-ray absorption input, audited against SPR-KKR 9.7 XRAYSPEC."""
from ...common.grammar_types import Keyword
from ..input_parameters_definitions import InputParametersDefinition, InputValueDefinition as V
from ..task_definition import TaskDefinition
from .shared.file_manifests import TAU_DIR, XRAY_RATE
from .sections import CONTROL, TAU, ENERGY, SITES, MODE
from .shared.xray import XRAY_TASK


task = TaskDefinition(
    "XAS", supports={"3d", "2d"}, executable="kkrgen", mpi=False, output_reader="XAS",
    cache_files=(TAU_DIR,),
    result_files=(XRAY_RATE,),
)


def definition():
    energy = ENERGY(single_contour=True, emax=4.0, grid=6, ne=180, ne_min=2, ime=0.01)
    energy["EMAX"].set_info("Upper bound in Ry; native XAS default")
    return InputParametersDefinition(
        "xas",
        [
            CONTROL("XAS"),
            TAU(directory=True),
            MODE(allowed_modes=("FREL",)),
            energy,
            XRAY_TASK("XAS", core_always_added=True, frame_default=0.0, frame_expert=True, add=[
                V("OUTPUT", Keyword("MBARN", "BARN", "SIGMA"), is_optional=True, info="Default cross section in Mb; SIGMA uses 10^15/s."),
            ]),
            SITES(),
        ],
        info="Calculates X-ray absorption spectra",
        description="Requires NE to match the first TAU contour and a valid core shell in the potential. "
                    "Frame angles rotate the polarization frame. Native MPI exits before XRAYSPEC. "
                    "MECHECK is a separate task, not an XAS option; MESPLIT is forced true. "
                    "The DYNAMICAL alternative workflow is not covered by this definition."
    )
