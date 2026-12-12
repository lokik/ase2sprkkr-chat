"""TDOBS native generic DOS/observable path"""

from ..input_parameters_definitions import InputParametersDefinition
from ..task_definition import TaskDefinition
from .sections.energy import validate_dos_energy
from .shared.file_manifests import TAU_DIR
from .sections import CONTROL, TAU, ENERGY, TASK, SITES, MODE, CPA, STRCONST


task = TaskDefinition("TDOBS", supports=(), experimental=True, executable="kkrgen", mpi=False, cache_files=(TAU_DIR,), output_files=("{DATASET_ADSI}.dos",))


def definition():
    energy = ENERGY(emax=1.0, grid=3, ne=300, ime=0.01, ime_min=0)
    return InputParametersDefinition(
        "tdobs",
        [
            CONTROL("TDOBS"),
            MODE(),
            TAU(directory=True),
            energy,
            SITES(),
            STRCONST(),
            CPA(),
            TASK("TDOBS"),
        ],
        validators=validate_dos_energy,
        info="TDOBS: native generic energy-loop DOS and observable calculation with attempted reuse of stored tau. "
             "SPR-KKR 9.7 has no separate TDOBS postprocessing branch. A missing tau file triggers its normal "
             "recomputation fallback. Serial only: native GEN MPI guard does not permit TDOBS."
    )

