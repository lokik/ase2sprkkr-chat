"""Native PLOTSFN selector."""
from ..task_definition import TaskDefinition
from .shared.plot_selectors import plot_parameters, _OUTPUTS


task = TaskDefinition(
    "PLOTSFN", supports={"3d", "2d"}, experimental=True, executable="kkrgen",
    mpi=False, result_files=_OUTPUTS["PLOTSFN"],
)


def definition():
    return plot_parameters("PLOTSFN", 'Plot the radial spherical-harmonic expansion coefficients of shape functions from an existing FULLPOT potential, for each mesh. ASA has no such output.')
