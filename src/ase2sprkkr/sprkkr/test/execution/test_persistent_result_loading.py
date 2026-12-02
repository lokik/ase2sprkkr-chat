"""Result restoration stays in ASE2SPRKKR; the generic manager never parses."""

from dataclasses import replace
from types import SimpleNamespace

from ._saved_records import save_snapshot

import pytest
from kkrunner import RunFileState, ExecutionOutcome, RunState, RunStore
from kkrunner.files import FileEntry, FileManifest, OutputFiles
from kkrunner.files.availability import capture_result_files
from kkrunner.runs.manager import RunManager

from ase2sprkkr.outputs import project_results
from ase2sprkkr.outputs.task_result import TaskResult


def stored_run(tmp_path, file_state=RunFileState.POSTPROCESSED):
    manager = RunManager(RunStore(tmp_path / "runs"))
    output = tmp_path / "saved.out"
    output.write_text("saved output")
    record = manager.store.save(manager.new_record(
        directory=tmp_path,
        metadata={"ase2sprkkr": {"task": "DOS"}},
        processing_required=True,
        files=FileManifest(outputs=OutputFiles(stdout=FileEntry(local_path=str(output)))),
    ))
    if file_state == RunFileState.POSTPROCESSED:
        record = save_snapshot(
            record, state=RunState.FINISHED, file_state=RunFileState.READY,
            return_code=0, files=capture_result_files(record.files),
        )
        manager.retry_postprocessing(record, lambda outcome: outcome)
        record = manager.store.get(record.id)
    elif file_state == RunFileState.WAITING:
        record = save_snapshot(record, state=RunState.FINISHED, file_state=file_state)
    else:
        record = save_snapshot(
            record, state=RunState.FINISHED, file_state=file_state,
            return_code=0, files=capture_result_files(record.files),
        )
    return manager, record, output


def test_completed_processing_and_inspection_use_same_reader(monkeypatch, tmp_path):
    manager, record, output = stored_run(tmp_path, file_state=RunFileState.READY)
    calls = []

    class Reader:
        input_parameters = None

        def read_from_file(self, filename, error=None, **kwargs):
            calls.append(str(filename))
            return TaskResult(None, None, output.parent, output_file=filename, task_name='DOS')

    def reader_factory(current, input_file, **kwargs):
        assert current.id == record.id
        return Reader()

    monkeypatch.setattr(project_results, "_reader_for_record", reader_factory)
    first = project_results.retry_project_postprocessing(manager, record.id)
    second = project_results.load_project_result(manager, record.id)
    assert calls == [str(output), str(output)]
    assert first.run_record == second.run_record == manager.store.get(record.id)
    assert first.run_record.file_state == RunFileState.POSTPROCESSED
    assert first.file_manifest is second.file_manifest is None


def test_history_rejects_modified_output(tmp_path):
    manager, record, output = stored_run(tmp_path)
    output.write_text("overwritten")
    with pytest.raises(project_results.ProjectResultUnavailableError, match="overwritten"):
        project_results.load_project_result(manager, record.id)


def test_from_run_uses_application_adapter(monkeypatch):
    expected, manager = object(), object()
    calls = []

    def load(owner, run, *, allow_unparsed=False, restore_missing=True):
        calls.append((owner, run, allow_unparsed))
        return expected

    monkeypatch.setattr(project_results, "load_project_result", load)
    assert TaskResult.from_run("run-id", manager) is expected
    assert TaskResult.from_run("run-id", manager, allow_unparsed=True) is expected
    assert calls == [(manager, "run-id", False), (manager, "run-id", True)]


def test_attach_builds_processor_in_application_layer(monkeypatch, tmp_path):
    manager, record, output = stored_run(tmp_path, file_state=RunFileState.WAITING)
    expected = TaskResult(None, None, tmp_path, output_file=str(output), task_name="DOS")
    readers = []

    def reader_factory(run, input_file, **kwargs):
        readers.append(input_file)
        return SimpleNamespace(read_from_file=lambda *args, **kwargs: expected)

    monkeypatch.setattr(project_results, "_reader_for_record", reader_factory)
    captured = {}

    def attach(run, **kwargs):
        captured.update(kwargs)
        return "attached"

    monkeypatch.setattr(manager, "attach", attach)
    assert project_results.attach_project_run(manager, record.id) == "attached"
    assert readers == []
    files = capture_result_files(record.files)
    assert captured["process_result"](ExecutionOutcome(files=files, return_code=None,
                                                       state=RunState.FINISHED)) is expected
    assert readers == [None]
    completed = replace(record, state=RunState.FAILED, return_code=7,
                        file_state=RunFileState.POSTPROCESSED, files=files)
    monkeypatch.setattr(manager.store, "get", lambda *_: pytest.fail("Completion must not re-read history"))
    captured["callback"](completed, expected)
    assert expected.run_record is completed and expected.return_code is None
    assert expected.native_result_version is None
    completed = replace(completed, state=RunState.CANCELLED, return_code=None)
    expected._bind_run_record(completed)
    from ase2sprkkr.outputs.task_result import run_result_version
    assert expected.native_result_version == run_result_version(replace(completed, state=RunState.FINISHED))
    from ase2sprkkr import ResultLoader
    assert ResultLoader().sources_are_current(expected)
    output.write_text("changed")
    assert not ResultLoader().sources_are_current(expected)


def test_prepared_files_use_local_processor_without_backend(monkeypatch, tmp_path):
    manager, record, output = stored_run(tmp_path, file_state=RunFileState.READY)
    monkeypatch.setattr(
        project_results, "_result_processor_for_record",
        lambda run: lambda outcome: (outcome.state, output.read_text()),
    )

    def unexpected_backend(*args, **kwargs):
        pytest.fail("No execution client is needed for prepared files")

    monkeypatch.setattr(manager, "client_for", unexpected_backend)
    with pytest.raises(project_results.ProjectResultUnavailableError, match="local processing"):
        project_results.attach_project_run(manager, record.id)
    assert project_results.retry_project_postprocessing(manager, record.id) == (
        RunState.FINISHED, "saved output",
    )
    assert manager.store.get(record.id).file_state == RunFileState.POSTPROCESSED


def test_history_record_uses_its_own_store(tmp_path, monkeypatch):
    owner, record, output = stored_run(tmp_path)
    other = RunManager(RunStore(tmp_path / "other-runs"))
    # Deliberately reuse the ID in another store; the bound reference must
    # select the original history, not whatever happens to share its ID.
    other.store.save(other.new_record(directory=tmp_path, run_id=record.id))

    class Reader:
        input_parameters = None

        def read_from_file(self, filename, **kwargs):
            assert filename == str(output)
            return TaskResult(None, None, output.parent, output_file=filename, task_name="DOS")

    monkeypatch.setattr(project_results, "_reader_for_record", lambda current, input_file, **kwargs: Reader())
    result = project_results.load_project_result(other, record)
    assert result.run_record == owner.store.get(record.id)


def test_history_rejects_replaced_record_identity(tmp_path):
    from dataclasses import replace

    manager, record, _ = stored_run(tmp_path)
    stale = replace(record, created_at="2000-01-01T00:00:00+00:00")
    with pytest.raises(ValueError, match="different persistent identity"):
        project_results.load_project_result(manager, stale)
