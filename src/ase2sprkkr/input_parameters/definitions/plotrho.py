"""Native PLOTRHO selector."""
from ._plot_selectors import plot_parameters
from ._plot_selectors import _OUTPUTS
from ..task_definition import TaskDefinition


task = TaskDefinition(
    "PLOTRHO", supports=(), experimental=True, executable="kkrgen",
    mpi=False, result_files=_OUTPUTS["PLOTRHO"],
)


def definition():
    return plot_parameters(task.name, 'Plot the stored charge and spin densities; FULLPOT includes nonspherical density components.')
