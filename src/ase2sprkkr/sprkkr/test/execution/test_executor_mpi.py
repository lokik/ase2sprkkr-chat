"""MPI is a per-run declaration and is not resolved by a client at creation."""

from kkrunner import FileSpec
from kkrunner.execution import MpiSpec

from ase2sprkkr.sprkkr.profile import SPRKKRProfile


def test_auto_mpi_preserves_optional_fallback(tmp_path):
    path = tmp_path / "test.inp"
    path.write_text("data")
    spec = SPRKKRProfile(mpi="auto").create_execution(
        "kkrscf", path, tmp_path / "test.out", tmp_path, mpi_supported=True
    )
    assert spec.mpi == MpiSpec.from_value("auto")
    assert spec.mpi_argv == ("kkrscfMPI", path.name)
    assert spec.argv == ("kkrscf",)
    assert spec.mpi_uses_stdin is False


def test_explicit_mpi_process_count_and_serial_selection(tmp_path):
    path = tmp_path / "test.inp"
    path.write_text("data")
    mpi = SPRKKRProfile(mpi=8).create_execution(
        "kkrscf", path, tmp_path / "test.out", tmp_path, mpi_supported=True
    )
    assert mpi.mpi.process_count == 8
    assert mpi.mpi.required
    for profile, supported in ((SPRKKRProfile(mpi=8), False), (SPRKKRProfile(mpi=False), True)):
        serial = profile.create_execution(
            "kkrscf", path, tmp_path / "test.out", tmp_path, mpi_supported=supported,
        )
        assert serial.mpi == MpiSpec()
        assert serial.mpi_argv is None


def test_mpi_preserves_input_subdirectory_for_planned_paths(tmp_path):
    path = tmp_path / "subdir" / "test.inp"
    profile = SPRKKRProfile(mpi=2)
    for declaration in (path, str(path), FileSpec(path)):
        spec = profile.create_execution("kkrscf", declaration, None, tmp_path, mpi_supported=True)
        assert spec.mpi_argv == ("kkrscfMPI", "subdir/test.inp")


def test_mpi_command_uses_same_input_path_on_local_and_ssh_targets(tmp_path):
    path = FileSpec(tmp_path / "work" / "inputs" / "Fe.inp")
    local = SPRKKRProfile(mpi=2)
    remote = SPRKKRProfile(
        mpi=2, executor="ssh", host="cluster",
        local_root=str(tmp_path), remote_root="/scratch/calculations",
    )
    for profile in (local, remote):
        spec = profile.create_execution(
            "kkrscf", path, None, tmp_path / "work", mpi_supported=True,
        )
        assert spec.mpi_argv == ("kkrscfMPI", "inputs/Fe.inp")
        assert spec.files.input_path == str(path)
        assert not spec.mpi_uses_stdin
