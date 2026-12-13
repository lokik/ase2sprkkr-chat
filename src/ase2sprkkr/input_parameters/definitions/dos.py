"""DOS input-parameter definition."""

from ..input_parameters_definitions import InputParametersDefinition
from ..task_definition import TaskDefinition
from ..task_file import TaskFile
from .sections.energy import warn_dos_ime
from .shared.file_manifests import TAU_CACHE, TAU_OUTPUT
from .sections import CONTROL, TAU, RDTAU, WRTAU, ENERGY, TASK, SITES, MODE, CPA, STRCONST


task = TaskDefinition(
    "DOS",
    executable="kkrgen",
    supports={"3d", "2d", "embedded"},
    mpi=True,
    output_reader="DOS",
    cache_files=(TAU_CACHE,),
    output_files=(TAU_OUTPUT,),
    result_files=(TaskFile("{DATASET_ADSI}.dos", type="DOS", result_name="DOS"),),
)

def definition():
    energy = ENERGY(emax=1.0, grid=3, ne=300, ime=0.01)
    energy["ImE"].type.min = 0
    energy["ImE"].warning_condition = warn_dos_ime
    return InputParametersDefinition(
        "dos",
        [
            CONTROL("DOS", add=[RDTAU(), WRTAU()]),
            MODE(),
            TAU(directory=True),
            energy,
            SITES(),
            STRCONST(),
            CPA(),
            TASK("DOS"),
        ],
        info="DOS - The density of states computation",
    )
