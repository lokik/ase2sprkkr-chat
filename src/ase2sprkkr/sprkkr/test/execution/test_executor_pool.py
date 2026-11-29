"""Run-specific parameters are independent of execution-client configuration."""

from dataclasses import replace

from kkrunner.files import FileEntry, FileManifest
from kkrunner.runs.conflicts import submission_conflicts
from kkrunner.runs.manager import RunManager
from kkrunner.runs.records import RunStore

from ase2sprkkr.sprkkr.profile import SPRKKRProfile, client_from_profile


def test_unused_local_fields_do_not_change_client_identity(tmp_path):
    plain = SPRKKRProfile()
    unused = SPRKKRProfile(
        host="unused", ssh_options=("-p", "2222"), ssh_zstd=True,
        psij_backend="unused", psij_url="unused",
    )
    assert plain.target == unused.target
    assert plain.backend_config == unused.backend_config
    manager = RunManager(RunStore(tmp_path / "runs"))
    files = FileManifest(stdout=FileEntry(local_path=str(tmp_path / "shared.out")))
    first = manager.new_record(directory=tmp_path, files=files,
                               target=plain.target, backend=plain.backend_config)
    second = manager.new_record(directory=tmp_path, files=files,
                                target=unused.target, backend=unused.backend_config)
    assert submission_conflicts(first, second)


def test_mpi_counts_do_not_change_client_configuration():
    first = client_from_profile(SPRKKRProfile(mpi=8))
    second = client_from_profile(SPRKKRProfile(mpi=64))
    assert first is not second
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
    assert client_from_profile(first).backend_config == client_from_profile(second).backend_config

