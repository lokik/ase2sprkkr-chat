"""Result restoration stays in ASE2SPRKKR; the generic manager never parses."""

from types import SimpleNamespace

from ._saved_records import save_snapshot

import pytest
from kkrunner import RunFileState, ExecutionOutcome, RunState, RunStore
from kkrunner.files import FileManifest
from kkrunner.files.availability import capture_local_manifest
from kkrunner.runs.manager import RunManager
from kkrunner.runs.records import RunRecord

from ase2sprkkr.outputs import project_results
from ase2sprkkr.outputs.task_result import TaskResult


def stored_run(tmp_path, file_state=RunFileState.POSTPROCESSED):
    manager = RunManager(RunStore(tmp_path / "runs"))
    output = tmp_path / "saved.out"
    output.write_text("saved output")
    record = manager.store.save(RunRecord.new(
        directory=tmp_path,
        metadata={"ase2sprkkr": {"task": "DOS"}},
        processing_required=True,
        files=FileManifest.from_declarations(directory=tmp_path, output_file=output),
    ))
    if file_state == RunFileState.POSTPROCESSED:
        record = save_snapshot(
            record, state=RunState.FINISHED, file_state=RunFileState.READY,
            return_code=0, files=capture_local_manifest(record.files),
        )
        manager.retry_postprocessing(record, lambda outcome: outcome)
        record = manager.store.get(record.id)
    elif file_state == RunFileState.WAITING:
        record = save_snapshot(record, state=RunState.FINISHED, file_state=file_state)
    else:
        record = save_snapshot(
            record, state=RunState.FINISHED, file_state=file_state,
            return_code=0, files=capture_local_manifest(record.files),
        )
    return manager, record, output


@pytest.mark.parametrize("other_store", [False, True])
def test_completed_processing_and_inspection_use_same_reader(monkeypatch, tmp_path, other_store):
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
    inspection_manager, identity = manager, record.id
    if other_store:
        inspection_manager = RunManager(RunStore(tmp_path / "other-runs"))
        inspection_manager.store.save(RunRecord.new(directory=tmp_path, run_id=record.id))
        identity = manager.store.get(record.id)
    second = project_results.load_project_result(inspection_manager, identity)
    assert calls == [str(output), str(output)]
    assert first.run_record == second.run_record == manager.store.get(record.id)
    assert first.run_record.file_state == RunFileState.POSTPROCESSED
    assert first.file_manifest is second.file_manifest is None
    output.write_text("overwritten")
    with pytest.raises(project_results.ProjectResultUnavailableError, match="overwritten"):
        project_results.load_project_result(manager, record.id)


def test_from_run_uses_application_adapter(monkeypatch):
    expected, manager = object(), object()
    calls = []

    def load(owner, run, *, allow_unparsed=False, restore_missing=True):
        calls.append((owner, run, allow_unparsed, restore_missing))
        return expected

    monkeypatch.setattr(project_results, "load_project_result", load)
    assert TaskResult.from_run("run-id", manager) is expected
    assert TaskResult.from_run("run-id", manager, allow_unparsed=True, restore_missing=False) is expected
    assert calls == [(manager, "run-id", False, True), (manager, "run-id", True, False)]


def test_attach_builds_processor_in_application_layer(monkeypatch, tmp_path):
    manager, record, output = stored_run(tmp_path, file_state=RunFileState.WAITING)
    expected = TaskResult(None, None, tmp_path, output_file=output, task_name="DOS")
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
    files = capture_local_manifest(record.files)
    assert captured["process_result"](ExecutionOutcome(files=files, return_code=0,
                                                       state=RunState.FINISHED)) is expected
    assert readers == [None]
    from dataclasses import replace
    committed = replace(record, files=files, file_state=RunFileState.POSTPROCESSED, return_code=None)
    monkeypatch.setattr(manager.store, "get", lambda *_: pytest.fail("Completion must not re-read history"))
    captured["callback"](committed, expected)
    assert expected.run_record is committed and expected.captured_sources_are_current()
    output.write_text("replacement")
    assert not expected.captured_sources_are_current()


def test_prepared_files_use_local_processor_without_backend(monkeypatch, tmp_path):
    manager, record, output = stored_run(tmp_path, file_state=RunFileState.READY)
    monkeypatch.setattr(
        project_results, "_result_processor_for_record",
        lambda run: lambda outcome: (outcome.state, output.read_text()),
    )

    def unexpected_backend(*args, **kwargs):
        pytest.fail("No execution client is needed for prepared files")

    monkeypatch.setattr(manager, "attach", unexpected_backend)
    with pytest.raises(project_results.ProjectResultUnavailableError, match="local processing"):
        project_results.attach_project_run(manager, record.id)
    assert project_results.retry_project_postprocessing(manager, record.id) == (
        RunState.FINISHED, "saved output",
    )
    assert manager.store.get(record.id).file_state == RunFileState.POSTPROCESSED


def test_history_rejects_replaced_record_identity(tmp_path):
    from dataclasses import replace

    manager, record, _ = stored_run(tmp_path)
    stale = replace(record, created_at=record.created_at[:10] + "T00:00:00+00:00")
    with pytest.raises(ValueError, match="different persistent identity"):
        project_results.load_project_result(manager, stale)
