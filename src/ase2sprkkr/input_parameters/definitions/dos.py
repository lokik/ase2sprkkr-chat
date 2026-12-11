"""DOS input-parameter definition."""

from ..input_parameters_definitions import InputParametersDefinition
from ..task_definition import TaskDefinition, TaskFile
from ._energy import validate_dos_energy as _validate_dos
from ._file_manifests import REQUESTED_TAU_CACHE, REQUESTED_TAU_OUTPUT
from ._sections import CONTROL, TAU, RDTAU, WRTAU, ENERGY, TASK, SITES, MODE, CPA, STRCONST


task = TaskDefinition(
    "DOS",
    executable="kkrgen",
    supports={"3d", "2d", "embedded"},
    mpi=True,
    output_reader="DOS",
    cache_files=(REQUESTED_TAU_CACHE,),
    output_files=(REQUESTED_TAU_OUTPUT,),
    result_files=(TaskFile("{DATASET_ADSI}.dos", type="DOS", result_name="DOS"),),
)

def definition():
    schema = InputParametersDefinition(
        task.name.lower(),
        [
            CONTROL("DOS", add=[RDTAU(), WRTAU()]),
            TAU(directory=True),
            ENERGY(emax=1.0, grid=3, ne=300, ime=0.01),
            MODE(),
            CPA(),
            STRCONST(),
            TASK("DOS"),
            SITES(),
        ],
        info="DOS - The density of states computation",
        validators=_validate_dos,
    )
    return schema
