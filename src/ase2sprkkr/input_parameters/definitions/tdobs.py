"""TDOBS native generic DOS/observable path"""

from ...common.grammar_types import Integer, SetOf
from ._energy import validate_dos_energy as _validate_tdobs
from ._file_manifests import TAU_DIR
from ._sections import CONTROL, TAU, ENERGY, TASK, SITES, MODE, CPA, STRCONST
from ..input_parameters_definitions import InputParametersDefinition
from ..task_definition import TaskDefinition


class TDOBSInputParametersDefinition(InputParametersDefinition):
    _task_definition = TaskDefinition("TDOBS", supports=(), experimental=True, executable="kkrgen", mpi=False, cache_files=(TAU_DIR,), output_files=("{DATASET_ADSI}.dos",))

    @classmethod
    def create_definition(cls):
        energy = ENERGY(emax=(1.0, "value of the highest energy", None), defaults={"GRID": 3, "NE": 300, "ImE": 0.01})
        energy.copy_member("NE", type=SetOf(Integer(min=1), min_length=1, max_length=2))
        schema = cls(
            "tdobs",
            [
                CONTROL("TDOBS"),
                TAU(directory=True),
                energy,
                MODE,
                CPA,
                STRCONST,
                TASK("TDOBS"),
                SITES,
            ],
            validators=_validate_tdobs,
            info="TDOBS: native generic energy-loop DOS and observable calculation with attempted reuse of stored tau. "
                 "SPR-KKR 9.7 has no separate TDOBS postprocessing branch. A missing tau file triggers its normal "
                 "recomputation fallback. Serial only: native GEN MPI guard does not permit TDOBS."
        )
        return schema

definition = TDOBSInputParametersDefinition

""" DOS - density of states input parameters definition"""
