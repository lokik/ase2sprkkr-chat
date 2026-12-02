"""Run-specific parameters are independent of execution-client configuration."""

from dataclasses import replace

from kkrunner.files import FileManifest
from kkrunner.runs.conflicts import submission_conflicts
from kkrunner.runs.records import RunRecord

from ase2sprkkr.sprkkr.profile import SPRKKRProfile


def test_unused_local_fields_do_not_change_client_identity(tmp_path):
    plain = SPRKKRProfile()
    unused = SPRKKRProfile(
        host="unused", ssh_options=("-p", "2222"), ssh_zstd=True,
        psij_backend="unused", psij_url="unused",
    )
    assert plain.target == unused.target
    assert plain.backend_config == unused.backend_config
    files = FileManifest.from_declarations(directory=tmp_path, output_file="shared.out")
    first = RunRecord.new(directory=tmp_path, files=files,
                               target=plain.target, backend=plain.backend_config)
    second = RunRecord.new(directory=tmp_path, files=files,
                                target=unused.target, backend=unused.backend_config)
    assert submission_conflicts(first, second)


def test_mpi_counts_do_not_change_client_configuration():
    first = SPRKKRProfile(mpi=8)
    second = SPRKKRProfile(mpi=64)
    assert first.target == second.target
    assert first.backend_config == second.backend_config


def test_ssh_staging_not_part_of_client_identity():
    first = SPRKKRProfile(
        executor="ssh", host="cluster", local_root="/home/a",
        remote_root="/scratch/a", input_sync="missing",
    )
    second = replace(
        first, local_root="/home/b", remote_root="/scratch/b", input_sync="always",
    )
    assert first.target == second.target
    assert first.backend_config == second.backend_config
    assert first.launch_parameters != second.launch_parameters

