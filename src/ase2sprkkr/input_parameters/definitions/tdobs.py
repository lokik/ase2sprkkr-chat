"""TDOBS native generic DOS/observable path"""

from ..input_parameters_definitions import InputParametersDefinition
from ..task_definition import TaskDefinition
from .dos import dos_energy
from .shared.file_manifests import TAU_DIR
from .sections import CONTROL, TAU, TASK, SITES, MODE, CPA, STRCONST


task = TaskDefinition(
    "TDOBS",
    supports=(),
    experimental=True,
    executable="kkrgen",
    mpi=False,
    cache_files=(TAU_DIR,),
    output_files=("{DATASET_ADSI}.dos",),
)


def definition():
    return InputParametersDefinition(
        "tdobs",
        [
            CONTROL("TDOBS"),
            MODE(),
            TAU(directory=True),
            dos_energy(),
            SITES(),
            STRCONST(),
            CPA(),
            TASK("TDOBS"),
        ],
        info="TDOBS: native generic energy-loop DOS and observable calculation with attempted reuse of stored tau. "
             "SPR-KKR 9.7 has no separate TDOBS postprocessing branch. A missing tau file triggers its normal "
             "recomputation fallback. Serial only: native GEN MPI guard does not permit TDOBS."
    )

