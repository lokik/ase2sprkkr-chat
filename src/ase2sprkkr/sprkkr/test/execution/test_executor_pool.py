"""Client pooling keys on transport and backend, not run-specific staging."""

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
    assert plain.transport == unused.transport
    assert plain.backend_config == unused.backend_config
    assert client_from_profile(plain) is client_from_profile(unused)
    manager = RunManager(RunStore(tmp_path / "runs"))
    files = FileManifest(stdout=FileEntry(local_path=str(tmp_path / "shared.out")))
    first = manager.new_record(directory=tmp_path, files=files,
                               transport=plain.transport, backend=plain.backend_config)
    second = manager.new_record(directory=tmp_path, files=files,
                                transport=unused.transport, backend=unused.backend_config)
    assert submission_conflicts(first, second)
