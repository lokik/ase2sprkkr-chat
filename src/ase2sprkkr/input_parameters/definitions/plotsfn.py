"""Native PLOTSFN selector."""
from ._plot_selectors import plot_parameters
from ._plot_selectors import _OUTPUTS
from ..task_definition import TaskDefinition


task = TaskDefinition(
    "PLOTSFN", supports={"3d", "2d"}, experimental=True, executable="kkrgen",
    mpi=False, result_files=_OUTPUTS["PLOTSFN"],
)


def definition():
    return plot_parameters(task.name, 'Plot the radial spherical-harmonic expansion coefficients of shape functions from an existing FULLPOT potential, for each mesh. ASA has no such output.')
