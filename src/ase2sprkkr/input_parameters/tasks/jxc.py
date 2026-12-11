"""Canonical JXC task using the common JXC/DMI input schema."""

from ..task_definition import TaskDefinition, TaskFile
from ..definitions.jxc import coupling_files


def task_definition():
    return TaskDefinition(
        "JXC", name="JXC", executable="kkrgen", mpi=True,
        supports={"3d", "2d", "embedded"},
        output_reader="JXC", result_files=(TaskFile(coupling_files),),
    )
