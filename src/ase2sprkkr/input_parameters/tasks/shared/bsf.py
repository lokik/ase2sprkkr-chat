"""Shared task metadata for both BSF modes."""

from ...task_definition import TaskDefinition, TaskFile
from ...definitions.shared.file_manifests import TAU_DIR


def bsf_task(name):
    return TaskDefinition(
        "BSF",
        supports={"3d", "2d"},
        name=name,
        executable="kkrgen",
        mpi=True,
        output_reader="BSF",
        cache_files=(TAU_DIR,),
        result_files=(TaskFile("{DATASET_ADSI}.bsf", result_name="Bloch-SF"),
                      TaskFile("{DATASET_ADSI}_spol.bsf", optional=True)),
    )
