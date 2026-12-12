"""DOS input-parameter definition."""

from ..input_parameters_definitions import InputParametersDefinition
from ..task_definition import TaskDefinition
from ..task_file import TaskFile
from .sections.energy import validate_dos_energy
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
    return InputParametersDefinition(
        "dos",
        [
            CONTROL("DOS", add=[RDTAU(), WRTAU()]),
            MODE(),
            TAU(directory=True),
            ENERGY(emax=1.0, grid=3, ne=300, ime=0.01, ime_min=0),
            SITES(),
            STRCONST(),
            CPA(),
            TASK("DOS"),
        ],
        info="DOS - The density of states computation",
        validators=validate_dos_energy,
    )
