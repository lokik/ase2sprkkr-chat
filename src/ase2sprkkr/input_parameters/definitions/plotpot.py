"""Native PLOTPOT selector."""
from ._plot_selectors import plot_parameters
from ._plot_selectors import _OUTPUTS
from ..task_definition import TaskDefinition


task = TaskDefinition(
    "PLOTPOT", supports={"3d", "2d"}, experimental=True, executable="kkrgen",
    mpi=False, result_files=_OUTPUTS["PLOTPOT"],
)


def definition():
    return plot_parameters(task.name, 'Plot the stored radial potential and exchange field; FULLPOT includes nonspherical potential components.')
