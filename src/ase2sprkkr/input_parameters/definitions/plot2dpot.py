from ..task_definition import TaskDefinition
from .shared.plot2d_selectors import plot2d_parameters, _PLY_OUTPUTS


task = TaskDefinition(
    "PLOT2DPOT", supports={"3d", "2d"}, experimental=True, executable="kkrgen",
    mpi=False, result_files=_PLY_OUTPUTS,
)


def definition():
    return plot2d_parameters("PLOT2DPOT")
