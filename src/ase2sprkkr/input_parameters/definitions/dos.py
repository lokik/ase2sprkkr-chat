"""DOS input-parameter definition."""

from ...common.grammar_types import Integer, SetOf
from ._energy import validate_dos_energy as _validate_dos
from ._file_manifests import REQUESTED_TAU_CACHE, REQUESTED_TAU_OUTPUT
from ._sections import CONTROL, TAU, RDTAU, WRTAU, ENERGY, TASK, SITES, MODE, CPA, STRCONST
from ..input_parameters_definitions import InputParametersDefinition
from ..task_definition import TaskDefinition, TaskFile


from ..input_parameters_definitions import InputParametersDefinition as _BaseInputParametersDefinition

class DOSInputParametersDefinition(_BaseInputParametersDefinition):
    _task_definition = TaskDefinition(
        "DOS",
        name="DOS",
        executable="kkrgen",
        supports={"3d", "2d", "embedded"},
        mpi=True,
        output_reader="DOS",
        cache_files=(REQUESTED_TAU_CACHE,),
        output_files=(REQUESTED_TAU_OUTPUT,),
        result_files=(TaskFile("{DATASET_ADSI}.dos", type="DOS", result_name="DOS"),),
    )

    @classmethod
    def create_definition(cls):
        energy = ENERGY(
            emax=(1.0, "value of the highest energy", None),
            defaults={"GRID": 3, "NE": 300, "ImE": 0.01},
        )
        energy.copy_member("NE", type=SetOf(Integer(min=1), min_length=1, max_length=2))
        schema = cls(
            "dos",
            [
                CONTROL("DOS").copy(add=[RDTAU, WRTAU]),
                TAU(directory=True),
                energy,
                MODE,
                CPA,
                STRCONST,
                TASK("DOS"),
                SITES,
            ],
            info="DOS - The density of states computation",
            validators=_validate_dos,
        )
        return schema

definition = DOSInputParametersDefinition
