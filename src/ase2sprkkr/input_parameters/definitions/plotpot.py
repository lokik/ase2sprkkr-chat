"""Native PLOTPOT selector."""
from ..task_definition import TaskDefinition
from .shared.plot_selectors import plot_parameters, _OUTPUTS


task = TaskDefinition(
    "PLOTPOT", supports={"3d", "2d"}, experimental=True, executable="kkrgen",
    mpi=False, result_files=_OUTPUTS["PLOTPOT"],
)


def definition():
    return plot_parameters("PLOTPOT", 'Plot the stored radial potential and exchange field; FULLPOT includes nonspherical potential components.')
