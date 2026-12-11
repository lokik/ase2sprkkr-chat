"""Native PLOTRHO selector."""
from ..task_definition import TaskDefinition
from .shared.plot_selectors import plot_parameters, _OUTPUTS


task = TaskDefinition(
    "PLOTRHO", supports=(), experimental=True, executable="kkrgen",
    mpi=False, result_files=_OUTPUTS["PLOTRHO"],
)


def definition():
    return plot_parameters("PLOTRHO", 'Plot the stored charge and spin densities; FULLPOT includes nonspherical density components.')
