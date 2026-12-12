"""X-ray emission input, based on the common SPR-KKR 9.7 XRAYSPEC reader."""
from ...common.grammar_types import Keyword
from ..input_parameters_definitions import InputParametersDefinition, InputValueDefinition as V
from ..task_definition import TaskDefinition
from .shared.file_manifests import TAU_DIR, XRAY_RATE
from .sections import CONTROL, ENERGY, MODE, SITES, TAU
from .shared.xray import XRAY_TASK, TAUCORE, validate_xray


task = TaskDefinition(
    "XES", supports=(), experimental=True, executable="kkrgen", mpi=False,
    cache_files=(TAU_DIR,),
    result_files=(XRAY_RATE,),
)


def definition():
    energy = ENERGY(single_contour=True, ne_min=2, emax=None, emax_info="XES forces the upper bound to EF", grid=3, ne=300, ime=0.01)
    task_section = XRAY_TASK("XES", add=[
        V("OUTPUT", Keyword("BARN", "MBARN", "SIGMA"), "BARN", is_always_added=False),
        TAUCORE(info="Read by XRAYSPEC, but no use in the RXES rate is established."),
    ])
    return InputParametersDefinition(
        "xes",
        [
            CONTROL("XES"),
            MODE(allowed_modes=("FREL",)),
            TAU(directory=True),
            energy,
            SITES(),
            task_section,
        ],
        validators=validate_xray,
        info="X-ray emission through the common XRAYSPEC workflow.",
        description="Requires an occupied-state TAU directory with NE matching ENERGY.NE, or a workflow producing it. "
                    "Native XES forces EMAX=EF. RXES shares the calculation with RXAS; numerical emission "
                    "interpretation is unverified. MESPLIT is forced true and is not exposed as a tunable flag."
    )
