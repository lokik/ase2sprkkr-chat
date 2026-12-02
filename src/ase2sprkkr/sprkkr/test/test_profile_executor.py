"""Named profiles compose KKRunner transport, backend, and per-run staging."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from ase2sprkkr.configuration import definition
from ase2sprkkr.profiles import ProfilesConfigurationContainer
from ase2sprkkr.sprkkr.profile import (
    SPRKKRProfile, resolve_sprkkr_profile,
)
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

    assert isinstance(profile.target, SshTarget)
    assert profile.backend_config.name == "psij"


def test_local_profile_uses_direct_client():
    profile = SPRKKRProfile()
    assert isinstance(profile.target, LocalTarget)
    assert profile.backend_config.name == "direct"
    assert SPRKKRProfile(executor="psij").backend_config.name == "psij"
    assert dict(SPRKKRProfile(executor="psij").backend_config.options) == {
        "executor_name": "slurm", "url": None,
    }


def test_ssh_profile_does_not_embed_staging_into_transport():
    profile = SPRKKRProfile(
        executor="ssh", host="user@cluster",
        local_root="/home/user/work", remote_root="/scratch/user/work",
        ssh_options=("-p", "2222"), ssh_zstd=True,
        input_sync="missing", output_sync="always",
    )
    assert profile.target == SshTarget(
        "user@cluster", options=("-p", "2222"), compression="zstd"
    )
    input_file = SimpleNamespace(name="/home/user/work/test.inp")
    spec = profile.create_execution(
        "kkrscf", input_file, "/home/user/work/out",
        "/home/user/work", mpi_supported=True,
    )
    assert spec.mapping.local_root == "/home/user/work"
    assert spec.mapping.remote_root == "/scratch/user/work"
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


def test_psij_profile_creates_configured_backend():
    profile = SPRKKRProfile(
        executor="psij", psij_backend="slurm", psij_url="local://scheduler",
    )
    assert isinstance(profile.target, LocalTarget)
    assert profile.backend_config.name == "psij"
    assert dict(profile.backend_config.options) == {
        "executor_name": "slurm", "url": "local://scheduler",
    }


def test_unknown_runtime_executor_is_rejected():
    with pytest.raises(ValueError, match="Unknown execution location"):
        SPRKKRProfile(executor="custom").target


