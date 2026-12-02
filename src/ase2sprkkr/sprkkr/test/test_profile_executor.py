"""Named profiles compose KKRunner transport, backend, and per-run staging."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from ase2sprkkr.configuration import definition
from ase2sprkkr.profiles import ProfilesConfigurationContainer
from ase2sprkkr.sprkkr.profile import (
    SPRKKRProfile, resolve_sprkkr_profile,
)
from kkrunner import FileSpec
from kkrunner.execution import MpiSpec
from kkrunner.targets import LocalTarget, SshTarget


def fresh_config(monkeypatch):
    monkeypatch.setattr(
        ProfilesConfigurationContainer, "_ase_config", staticmethod(lambda: None),
    )
    return definition.create_object()


def test_named_ssh_profile_resolves_client_and_staging(monkeypatch):
    configuration = fresh_config(monkeypatch)
    configuration.profiles.set({
        "cluster": {
            "executor": "ssh", "host": "user@cluster",
            "backend": "psij", "psij_backend": "slurm",
            "local_root": "/home/user/work",
            "remote_root": "/scratch/user/work",
            "ssh_options": ["-p", "2222"], "ssh_zstd": True,
            "remote_python": ["python3"],
            "input_sync": "missing", "output_sync": "always", "mpi": 16,
        },
    })
    profile = resolve_sprkkr_profile("cluster", configuration=configuration)
    assert profile.executor == "ssh"
    assert profile.host == "user@cluster"
    assert profile.backend == "psij"
    assert profile.local_root == "/home/user/work"
    assert profile.remote_root == "/scratch/user/work"
    assert profile.ssh_options == ("-p", "2222")
    assert profile.ssh_zstd is True
    assert profile.remote_python == ("python3",)
    assert profile.input_sync == "missing"
    assert profile.output_sync == "always"
    assert profile.mpi == 16

    assert profile.target == SshTarget(
        "user@cluster", options=("-p", "2222"), compression="zstd",
        python_command=("python3",),
    )
    assert profile.backend_config.name == "psij"
    assert dict(profile.backend_config.options) == {"executor_name": "slurm", "url": None}
    spec = profile.create_execution(
        "kkrscf", SimpleNamespace(name="/home/user/work/test.inp"),
        "/home/user/work/out", "/home/user/work", mpi_supported=True,
    )
    assert spec.mapping.local_root == profile.local_root
    assert spec.mapping.remote_root == profile.remote_root
    assert spec.files.input_sync == "missing"
    assert spec.files.output_sync == "always"
    other = replace(profile, local_root="/another/local", remote_root="/another/remote",
                    input_sync="always", mpi=64)
    assert other.target == profile.target
    assert other.backend_config == profile.backend_config


def test_ssh_profile_requires_host():
    with pytest.raises(ValueError, match="requires 'host'"):
        SPRKKRProfile(executor="ssh").target
    with pytest.raises(ValueError, match="remote_command"):
        SPRKKRProfile(executor="ssh", host="cluster", remote_command=("custom-agent",)).target


@pytest.mark.parametrize(("executor", "url"), [("local", None), ("psij", None), ("psij", "local://scheduler")])
def test_local_target_uses_selected_backend(executor, url):
    profile = SPRKKRProfile(executor=executor, psij_backend="slurm", psij_url=url)
    assert isinstance(profile.target, LocalTarget)
    assert profile.backend_config.name == ("direct" if executor == "local" else "psij")
    if executor == "psij":
        assert dict(profile.backend_config.options) == {"executor_name": "slurm", "url": url}


def test_unknown_runtime_executor_is_rejected():
    with pytest.raises(ValueError, match="Unknown execution location"):
        SPRKKRProfile(executor="custom").target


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
