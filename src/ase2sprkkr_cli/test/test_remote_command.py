"""ASE2SPRKKR owns its CLI grammar and resolves persistent run metadata itself."""

import argparse
import io
import json
from types import SimpleNamespace

import pytest

from ase2sprkkr_cli.commands import remote


def _parse(*args):
    parser = argparse.ArgumentParser()
    remote.parser(parser)
    return parser.parse_args(args)


def test_command_grammar_is_separate_from_kkrunner():
    args = _parse("status", "run-123")
    assert args.run_id == "run-123"
    assert args.remote_id is None
    direct = _parse("status", "--remote-id", "opaque")
    assert direct.run_id is None
    assert direct.remote_id == "opaque"
    assert _parse("follow", "run-123", "--info", "--from-start").info
    assert _parse("follow", "run-123", "--regex", "WARN", "--regex", "ERR").regex == ["WARN", "ERR"]
    assert _parse("cancel", "--remote-id", "opaque").remote_id == "opaque"
    snapshot = _parse("snapshot", "run-123", "subdir/result.dat", "--destination", "copy.dat")
    assert snapshot.run_id == "run-123"
    assert snapshot.file == "subdir/result.dat"
    assert snapshot.destination.name == "copy.dat"
    for action in ("submit", "recover", "ack", "ack-submit", "resolve-mpi"):
        with pytest.raises(SystemExit):
            _parse(action)


@pytest.mark.parametrize("action", ["status", "follow", "cancel"])
@pytest.mark.parametrize("identity", [(), ("run-123", "--remote-id", "opaque")])
def test_parser_requires_exactly_one_identity(action, identity):
    with pytest.raises(SystemExit) as error:
        _parse(action, *identity)
    assert error.value.code == 2


@pytest.mark.parametrize("paths", [
    ("--stdout-path", "stdout.out"),
    ("--stderr-path", "stderr.out"),
    ("--stdout-path", "stdout.out", "--stderr-path", "stderr.out"),
])
@pytest.mark.parametrize("paths_first", [False, True])
def test_stream_paths_require_direct_identity_in_either_argument_order(paths, paths_first):
    arguments = (*paths, "run-123") if paths_first else ("run-123", *paths)
    with pytest.raises(SystemExit) as error:
        _parse("follow", *arguments)
    assert error.value.code == 2


@pytest.mark.parametrize("paths_first", [False, True])
def test_direct_follow_accepts_both_stream_paths(monkeypatch, paths_first):
    from kkrunner.remote.handles import encode_handle
    from kkrunner.targets import LocalTarget

    calls = []
    async def follow(self, operation, identifier, callback, **kwargs):
        assert operation.method == "follow"
        calls.append(kwargs)
        return {"state": "finished"}
    monkeypatch.setattr(LocalTarget, "follow", follow)
    paths = ("--stdout-path", "stdout.out", "--stderr-path", "stderr.out")
    identity = ("--remote-id", encode_handle({"kind": "psij", "executor_name": "slurm", "native_id": "42"}))
    arguments = (*paths, *identity) if paths_first else (*identity, *paths)
    remote.run(_parse("follow", *arguments), None)
    assert calls[0]["stdout_path"] == "stdout.out"
    assert calls[0]["stderr_path"] == "stderr.out"


def test_invalid_stream_source_is_a_cli_usage_error(capsys):
    from ase2sprkkr_cli.main import run

    with pytest.raises(SystemExit) as error:
        run(["remote", "follow", "run-123", "--stdout-path", "stdout.out"])
    assert error.value.code == -2
    assert "require --remote-id instead of run_id" in capsys.readouterr().out


def _record(*, state="running", filename=None, task="SCF"):
    from kkrunner import RunState
    from kkrunner.files import FileManifest
    from kkrunner.targets import LocalTarget

    return SimpleNamespace(
        id="run-123",
        state=RunState(state),
        return_code=None, message=None, failure_phase=None,
        file_state=SimpleNamespace(value="done" if state == "finished" else "waiting"),
        file_failure_phase=None, file_message=None,
        metadata={"ase2sprkkr": {"task": task}},
        files=FileManifest.from_declarations(output_file=filename),
        execution=SimpleNamespace(backend_id="opaque", target=LocalTarget()),
    )


def test_status_uses_persistent_run_and_adds_scf_progress(monkeypatch, capsys):
    record = _record(filename="scf.out")
    from kkrunner.runs import observation

    def status_record(value):
        assert value is record
        return {**observation.record_facts(value), "state": "running"}

    monkeypatch.setattr(observation, "status_record", status_record)
    manager = SimpleNamespace()
    monkeypatch.setattr(remote, "_manager_and_record", lambda run: (manager, record))
    monkeypatch.setattr(remote, "_snapshot_progress", lambda r: {
        "iteration": 8, "error": 1e-4, "b_error": 0,
        "energy": {"EF": 0.6},
        "moment": {"spin": 1.2, "orbital": 0.3},
        "converged": False,
    })
    remote.run(_parse("status", "run-123"), None)
    facts = json.loads(capsys.readouterr().out)
    assert facts["run_id"] == "run-123"
    assert facts["state"] == "running"
    assert facts["file_state"] == "waiting"
    assert facts["scf"]["iteration"] == 8


def test_status_only_does_not_snapshot(monkeypatch, capsys):
    record = _record(state="finished")
    monkeypatch.setattr(remote, "_manager_and_record", lambda run: (None, record))
    monkeypatch.setattr(remote, "_snapshot_progress", lambda *args: pytest.fail("unexpected snapshot"))
    remote.run(_parse("status", "run-123", "--status-only"), None)
    assert "scf" not in json.loads(capsys.readouterr().out)


def test_direct_status_avoids_persistence(monkeypatch, capsys):
    from kkrunner.remote.handles import encode_handle
    from kkrunner.targets import LocalTarget
    from kkrunner.backends import PsijBackend
    monkeypatch.setattr(remote, "_manager_and_record", lambda _: pytest.fail("unexpected store"))
    def call(self, operation, identifiers):
        assert operation.backend is PsijBackend and operation.method == "status"
        assert len(identifiers) == 1
        return [{"state": "running"}]
    monkeypatch.setattr(LocalTarget, "call", call)
    remote.run(_parse("status", "--remote-id", encode_handle({"kind": "psij", "executor_name": "slurm", "native_id": "42"})), None)
    assert json.loads(capsys.readouterr().out)["state"] == "running"


def test_follow_uses_manager_observation_and_filters(monkeypatch, capsys):
    seen = []

    def following(record, emit, *, from_start):
        seen.append((record.id, from_start))
        emit(b"ignore\nWA", "out")
        emit(b"RN here\n", "out")
        emit(b"ERR here\n", "err")
        return {"state": "finished"}

    from kkrunner.runs import observation
    monkeypatch.setattr(observation, "follow_record", following)
    monkeypatch.setattr(remote, "_manager_and_record", lambda run: (None, _record()))
    remote.run(_parse("follow", "run-123", "--regex", "WARN", "--from-start"), None)
    captured = capsys.readouterr()
    assert seen == [("run-123", True)]
    assert captured.out == "WARN here\n"
    assert captured.err == ""


def test_follow_info_is_additive_with_regex(monkeypatch, capsys):
    def following(_, emit, *, from_start):
        emit(
            b"  8 ERR 0.123E-04 0.456E-06 EF 0.6 0.01 D 12 M 1.2 0.3\n"
            b" ETOT -42.5 SCF - cycle not converged - continue\n"
            b"ERROR: supplemental\n", "out",
        )
        return {"state": "finished"}

    from kkrunner.runs import observation
    monkeypatch.setattr(observation, "follow_record", following)
    monkeypatch.setattr(remote, "_manager_and_record", lambda run: (None, _record()))
    remote.run(_parse("follow", "run-123", "--info", "--regex", "ERROR"), None)
    output = capsys.readouterr().out
    assert "Iteration     8 RMS(V)" in output
    assert "ERROR: supplemental" in output
    assert "ETOT" not in output


def test_follow_raw_has_framing(monkeypatch):
    import asyncio
    from kkrunner.remote.stream import read_stream_frames
    capture = io.BytesIO()
    proxy = SimpleNamespace(buffer=capture, write=lambda *args: None, flush=lambda: None)
    monkeypatch.setattr(remote.sys, "stdout", proxy)

    def following(_, emit, *, from_start):
        emit(b"raw", "out")
        emit(b"error", "err")
        return {"state": "finished"}

    from kkrunner.runs import observation
    monkeypatch.setattr(observation, "follow_record", following)
    monkeypatch.setattr(remote, "_manager_and_record", lambda run: (None, _record()))
    remote.run(_parse("follow", "run-123", "--raw"), None)
    async def frames():
        reader = asyncio.StreamReader()
        reader.feed_data(capture.getvalue())
        reader.feed_eof()
        return [frame async for frame in read_stream_frames(reader)]

    assert asyncio.run(frames()) == [
        ("out", b"raw"), ("err", b"error"), ("terminal", {"state": "finished"}),
    ]


def test_cancel_persisted_and_direct(monkeypatch, capsys):
    from kkrunner.remote.handles import encode_handle
    from kkrunner.targets import LocalTarget
    monkeypatch.setattr(remote, "_manager_and_record", lambda run: (
        SimpleNamespace(cancel=lambda rid: _record()), _record(),
    ))
    def call(self, operation, identifier):
        assert operation.method == "cancel"
        return {"state": "cancelled"}
    monkeypatch.setattr(LocalTarget, "call", call)
    remote.run(_parse("cancel", "run-123"), None)
    assert json.loads(capsys.readouterr().out)["state"] == "running"
    remote.run(_parse("cancel", "--remote-id", encode_handle({"kind": "psij", "executor_name": "slurm", "native_id": "42"})), None)
    assert json.loads(capsys.readouterr().out)["state"] == "cancelled"


def test_parser_loads_without_calculation_or_execution_library():
    import subprocess
    import sys

    code = """\
import sys
import argparse
from ase2sprkkr_cli.commands import remote
p = argparse.ArgumentParser()
remote.parser(p)
p.parse_args(["status", "opaque"])
assert "ase2sprkkr" not in sys.modules
assert "kkrunner.backends" not in sys.modules
assert "kkrunner.runs.manager" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)

def test_snapshot_requires_persisted_run_and_destination():
    with pytest.raises(SystemExit):
        _parse("snapshot", "run-123", "result.dat")
    with pytest.raises(SystemExit):
        _parse("snapshot", "--remote-id", "opaque", "result.dat", "--destination", "copy.dat")


def test_snapshot_uses_manager_and_prints_destination(monkeypatch, tmp_path, capsys):
    record = _record(filename=str(tmp_path / "local" / "result.dat"))
    destination = tmp_path / "partial-copy.dat"
    calls = []

    def snapshot_file(run, file, *, destination):
        calls.append((run.id, file, destination))
        destination.write_bytes(b"partially written")
        return destination

    from kkrunner.client import file_access as client
    monkeypatch.setattr(client, "snapshot_file", snapshot_file)
    monkeypatch.setattr(remote, "_manager_and_record", lambda run_id: (None, record))
    remote.run(_parse(
        "snapshot", "run-123", "result.dat", "--destination", str(destination),
    ), None)

    assert calls == [("run-123", "result.dat", destination)]
    assert destination.read_bytes() == b"partially written"
    assert capsys.readouterr().out.strip() == str(destination)


def test_running_scf_status_reads_an_observational_snapshot(tmp_path, monkeypatch):
    output = tmp_path / "local" / "scf.out"
    record = _record(filename=str(output))
    seen = []

    def snapshot_file(run, file, *, destination):
        assert run is record
        assert file == str(output)
        assert not output.exists()
        seen.append(destination)
        destination.write_text(
            "  8 ERR 0.123E-04 0.456E-06 EF 0.6 0.01 D 12 M 1.2 0.3\n"
            " ETOT -42.5 SCF - cycle not converged - continue\n"
            "  9 ERR 0.100E-04\n"
        )
        return destination

    from kkrunner.client import file_access as client
    monkeypatch.setattr(client, "snapshot_file", snapshot_file)
    progress = remote._snapshot_progress(record)
    assert progress["iteration"] == 8
    assert len(seen) == 1
    assert not seen[0].exists()  # the observational copy is temporary
    assert not output.exists()  # no ordinary result synchronization


def test_missing_live_output_has_no_scf_progress(tmp_path, monkeypatch):
    record = _record(filename=str(tmp_path / "scf.out"))

    def missing(*args, **kwargs):
        raise FileNotFoundError("not yet produced")

    from kkrunner.client import file_access as client
    monkeypatch.setattr(client, "snapshot_file", missing)
    assert remote._snapshot_progress(record) is None


def test_terminal_status_never_uses_unverified_output(tmp_path, monkeypatch):
    from kkrunner.client import file_access as client
    from kkrunner.files import FileEntry, FileVersion

    output = tmp_path / "scf.out"
    output.write_text("original")
    record = _record(state="finished", filename=str(output))
    from kkrunner.files import FileManifest, OutputFiles
    record.files = FileManifest(outputs=OutputFiles(declarations=None,
        members=(FileEntry(str(output), version=FileVersion.capture(output, require_digest=True)),),
        stdout_index=0, captured_at="2026-11-30T00:00:00+00:00"))
    output.write_text("replacement output")
    monkeypatch.setattr(client, "snapshot_file",
                        lambda *args, **kwargs: pytest.fail("terminal output cannot be snapshotted"))
    assert remote._snapshot_progress(record) is None


def test_persisted_follow_uses_recorded_target_and_stream_paths(monkeypatch, capsys):
    from kkrunner.backends import PsijBackend
    from kkrunner.targets import LocalTarget
    calls = []
    async def follow(self, operation, identifier, callback, **options):
        assert operation.backend is PsijBackend and operation.method == "follow"
        calls.append((identifier, options))
        callback(b"result\n", "out")
        return {"state": "finished"}
    monkeypatch.setattr(LocalTarget, "follow", follow)
    record = _record()
    record.is_active = True
    from kkrunner.backends import BackendConfig
    from kkrunner.files import FileManifest
    from kkrunner.runs.model import ExecutionMetadata, WorkingDirectory
    record.execution = ExecutionMetadata(LocalTarget(), WorkingDirectory("."),
                                         backend_id="native-id", backend=BackendConfig("psij"))
    record.files = FileManifest.from_declarations(output_file="case.out")
    monkeypatch.setattr(remote, "_manager_and_record", lambda _: (None, record))
    remote.run(_parse("follow", record.id, "--from-start"), None)
    from pathlib import Path
    assert calls == [("native-id", {"stdout_path": str(Path("case.out").absolute()), "stderr_path": None,
                                    "stdout_offset": 0, "stderr_offset": None, "subscription": None})]
    assert capsys.readouterr().out == "result\n"


def test_direct_process_handle_uses_direct_backend(monkeypatch, capsys):
    from kkrunner.backends import DirectBackend
    from kkrunner.targets import LocalTarget

    handle = "direct:42:123:00000000-0000-0000-0000-000000000000"
    def call(self, operation, identifiers):
        assert operation.backend is DirectBackend and operation.method == "status"
        assert identifiers == [handle]
        return [{"state": "running"}]
    monkeypatch.setattr(LocalTarget, "call", call)
    remote.run(_parse("status", "--remote-id", handle), None)
    assert json.loads(capsys.readouterr().out)["state"] == "running"
