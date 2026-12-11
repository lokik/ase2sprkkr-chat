from ._plot2d_selectors import plot2d_parameters
from ._plot2d_selectors import _PLY_OUTPUTS
from ..task_definition import TaskDefinition


task = TaskDefinition(
    "PLOT2DPOT", supports={"3d", "2d"}, experimental=True, executable="kkrgen",
    mpi=False, result_files=_PLY_OUTPUTS,
)


def definition():
    return plot2d_parameters(task.name)
