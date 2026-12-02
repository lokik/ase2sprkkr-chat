from types import SimpleNamespace

from ._saved_records import save_snapshot

import pytest
from kkrunner import RunFileState, RunState, RunStore
from kkrunner.runs import FailurePhase
from kkrunner.files.availability import capture_local_manifest
from kkrunner.runs.manager import RunManager
from kkrunner.runs.records import RunRecord

import ase2sprkkr.outputs.project_results as project_output
from ase2sprkkr.outputs.project_results import UnrecoverableProjectResultError, attach_project_run


def test_unrecoverable_processor_reconstruction_fails_postprocessing(tmp_path):
    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)
    record = manager.store.save(RunRecord.new(
        directory=tmp_path, metadata={"ase2sprkkr": {"task": str("NO_SUCH_TASK").upper()}}, processing_required=True
    ))
    record = save_snapshot(
        record, state=RunState.FINISHED, file_state=RunFileState.POSTPROCESSING,
        return_code=0, files=capture_local_manifest(record.files),
    )
    with pytest.raises(UnrecoverableProjectResultError):
        project_output.retry_project_postprocessing(manager, record)
    failed = store.get(record.id)
    # Invalid immutable task metadata can still be rejected before the claim.
    assert failed.file_state == RunFileState.POSTPROCESSING
    assert failed.failure_phase is None
    assert failed.finished_at is None


def test_owned_reader_constructor_error_is_processing_failure(tmp_path, monkeypatch):
    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)
    record = manager.store.save(RunRecord.new(
        directory=tmp_path, metadata={"ase2sprkkr": {"task": str("DOS").upper()}}, processing_required=True
    ))
    record = save_snapshot(
        record, state=RunState.FINISHED, file_state=RunFileState.POSTPROCESSING,
        return_code=0, files=capture_local_manifest(record.files),
    )
    error = RuntimeError("reader constructor failed")

    class BrokenReader:
        def __init__(self, *_args, **_kwargs):
            assert store.get(record.id).file_state == RunFileState.POSTPROCESSING
            raise error

    monkeypatch.setattr(project_output.reader_registry, "class_for_task", lambda _task_definition: BrokenReader)
    with pytest.raises(RuntimeError, match="reader constructor failed") as exc_info:
        project_output.retry_project_postprocessing(manager, record)
    assert exc_info.value is error
    current = store.get(record.id)
    assert current.file_state == RunFileState.FAILED
    assert current.file_failure_phase == FailurePhase.POSTPROCESSING
    assert current.file_message == str(error)
    assert current.message is None
    assert current.finished_at is not None


@pytest.mark.parametrize("stale", [False, True])
def test_historical_reader_uses_verified_input_inside_processing(tmp_path, monkeypatch, stale):
    from kkrunner.files import FileEntry, FileManifest, FileVersion, OutputFiles

    manager = RunManager(RunStore(tmp_path / "runs"))
    source = tmp_path / "run.inp"
    output = tmp_path / "run.out"
    source.write_text("original input")
    output.write_text("native output")
    files = FileManifest(
        input_path=source,
        input_members=(FileEntry(source, availability_state="available",
                                 version=FileVersion.capture(source, require_digest=True)),),
        input_declarations=None,
        outputs=OutputFiles(declarations=(FileEntry(output),), stdout_index=0),
    )
    record = manager.store.save(RunRecord.new(
        directory=tmp_path, files=files, processing_required=True,
        metadata={"ase2sprkkr": {"task": "DOS"}},
    ))
    ready = save_snapshot(record, state=RunState.FINISHED, file_state=RunFileState.READY,
                          return_code=0, files=capture_local_manifest(files))
    calls = []

    class Reader:
        def read_from_file(self, filename, error=None, **options):
            assert options["file_manifest"] == ready.files
            assert options["input_file"] == (None if stale else str(source))
            return output.read_text()

    def reader_factory(record, input_file, **kwargs):
        assert manager.store.get(record.id).file_state == RunFileState.POSTPROCESSING
        calls.append(input_file)
        return Reader()

    monkeypatch.setattr(project_output, "_reader_for_record", reader_factory)
    processor = project_output._result_processor_for_record(ready)
    assert calls == []
    if stale:
        source.write_text("replacement")
    assert manager.retry_postprocessing(ready, processor) == "native output"
    assert calls == [None if stale else str(source)]


def test_transient_attach_failure_keeps_publication_wait_active(tmp_path, monkeypatch):
    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)
    record = manager.store.save(RunRecord.new(
        directory=tmp_path, metadata={"ase2sprkkr": {"task": str("DOS").upper()}}, processing_required=True
    ))
    record = save_snapshot(record, state=RunState.FINISHED, file_state=RunFileState.WAITING, execution=record.execution.submitted("job-1"))
    monkeypatch.setattr(
        project_output, "_result_processor_for_record", lambda _record: lambda outcome: outcome
    )

    def fail_attach(*_args, **_kwargs):
        raise OSError("temporary ssh failure")

    monkeypatch.setattr(manager, "attach", fail_attach)
    with pytest.raises(OSError, match="temporary ssh failure"):
        attach_project_run(manager, record)
    current = store.get(record.id)
    assert current.file_state == RunFileState.WAITING
    assert current.finished_at is None


def test_failed_download_collects_and_processes_without_reattaching(tmp_path, monkeypatch):
    manager = RunManager(RunStore(tmp_path / "runs"))
    from kkrunner.files import FileEntry, FileManifest, OutputFiles

    from ase2sprkkr.outputs.project_results import attach_project_run

    output = tmp_path / "run.out"
    output.write_bytes(b"partial output")
    record = manager.store.save(RunRecord.new(
        directory=tmp_path,
        files=FileManifest(outputs=OutputFiles(
            declarations=None, members=(FileEntry(
                local_path=str(output), availability_state="failed", availability_message="connection dropped"
            ),), stdout_index=0,
        )),
        metadata={"ase2sprkkr": {"task": str("DOS").upper()}},
        processing_required=True,
    ))
    record = save_snapshot(
        record, state=RunState.FINISHED, file_state=RunFileState.COLLECTING, execution=record.execution.submitted("existing-backend-id")
    )
    save_snapshot(
        record,
        state=RunState.FINISHED, file_state=RunFileState.FAILED,
        return_code=0,
        file_failure_phase=FailurePhase.DOWNLOAD,
        file_message="connection dropped",
    )
    import ase2sprkkr.outputs.project_results as project_results

    monkeypatch.setattr(project_results, "_result_processor_for_record", lambda *_: lambda result: result)
    def unexpected_attach(*args, **kwargs):
        pytest.fail("Published files must not create a Job")

    monkeypatch.setattr(manager, "attach", unexpected_attach)
    with pytest.raises(project_results.ProjectResultUnavailableError, match="finish_project_files"):
        attach_project_run(manager, record.id)
    result = project_results.finish_project_files(manager, record.id)
    saved = manager.store.get(record.id)
    assert saved.file_state == RunFileState.POSTPROCESSED
    assert saved.execution.backend_id == "existing-backend-id"
    assert saved.finished_at is not None
    assert result.return_code == 0
    assert output.read_bytes() == b"partial output"


def test_failed_download_invalid_task_metadata_does_not_reopen_run(tmp_path, monkeypatch):
    from kkrunner.files import FileEntry, FileManifest, OutputFiles

    manager = RunManager(RunStore(tmp_path / "runs"))
    record = manager.store.save(RunRecord.new(
        directory=tmp_path,
        files=FileManifest(outputs=OutputFiles(
            declarations=None, members=(FileEntry(
                local_path=str(tmp_path / "out"),
                availability_state="failed",
                availability_message="original download failure",
            ),), stdout_index=0,
        )),
        metadata={"ase2sprkkr": {"task": str("DOS").upper()}},
        processing_required=True,
    ))
    record = save_snapshot(
        record, state=RunState.FINISHED, file_state=RunFileState.COLLECTING, execution=record.execution.submitted("existing-backend")
    )
    failed = save_snapshot(
        record, state=RunState.FINISHED, file_state=RunFileState.FAILED, return_code=0, file_failure_phase=FailurePhase.DOWNLOAD
    )

    def broken_reader(*args):
        raise RuntimeError("Reader constructor is broken")

    monkeypatch.setattr(project_output, "_result_processor_for_record", broken_reader)
    with pytest.raises(RuntimeError, match="Reader constructor is broken"):
        project_output.finish_project_files(manager, failed.id)
    current = manager.store.get(failed.id)
    assert current.file_state == RunFileState.FAILED
    assert current.file_failure_phase == FailurePhase.DOWNLOAD
    assert current.files == failed.files


def test_postprocessing_retry_uses_saved_files_without_backend(tmp_path):
    from kkrunner.files import FileEntry, FileManifest, OutputFiles

    manager = RunManager(RunStore(tmp_path / "runs"))
    output = tmp_path / "run.out"
    output.write_text("original result")
    record = manager.store.save(RunRecord.new(
        directory=tmp_path,
        files=FileManifest.from_declarations(directory=tmp_path, output_file=output),
        metadata={"ase2sprkkr": {"task": str("DOS").upper()}},
        processing_required=True,
    ))
    record = save_snapshot(
        record, state=RunState.FINISHED, file_state=RunFileState.POSTPROCESSING,
        return_code=0, files=capture_local_manifest(record.files),
        execution=record.execution.submitted("existing-backend"),
    )
    failed = save_snapshot(
        record,
        state=RunState.FINISHED, file_state=RunFileState.FAILED,
        return_code=0,
        file_failure_phase=FailurePhase.POSTPROCESSING,
        file_message="transient parse error",
    )
    assert failed.files.outputs.captured_at is not None
    calls = []

    def parser(outcome):
        calls.append(outcome)
        return SimpleNamespace(value=output.read_text(), run_record=None)

    result = manager.retry_postprocessing(failed.id, parser)
    assert result.value == "original result"
    assert len(calls) == 1
    latest = manager.store.get(failed.id)
    assert latest.state == RunState.FINISHED
    assert latest.execution.backend_id == "existing-backend"
    assert latest.files == failed.files
    with pytest.raises(ValueError, match="Only ready, failed or interrupted postprocessing"):
        manager.retry_postprocessing(failed.id, parser)


def test_postprocessing_retry_failure_is_retryable_and_does_not_resubmit(tmp_path):
    from kkrunner.files import FileEntry, FileManifest, OutputFiles

    manager = RunManager(RunStore(tmp_path / "runs"))
    output = tmp_path / "run.out"
    output.write_text("original")
    record = manager.store.save(RunRecord.new(
        directory=tmp_path,
        files=FileManifest.from_declarations(directory=tmp_path, output_file=output),
        metadata={"ase2sprkkr": {"task": str("DOS").upper()}},
        processing_required=True,
    ))
    record = save_snapshot(
        record, state=RunState.FINISHED, file_state=RunFileState.POSTPROCESSING,
        return_code=0, files=capture_local_manifest(record.files),
        execution=record.execution.submitted("existing-backend"),
    )
    failed = save_snapshot(
        record,
        state=RunState.FINISHED, file_state=RunFileState.FAILED,
        return_code=0,
        file_failure_phase=FailurePhase.POSTPROCESSING,
    )

    def broken(_outcome):
        raise ValueError("parse failed again")

    with pytest.raises(ValueError, match="parse failed again"):
        manager.retry_postprocessing(failed.id, broken)
    current = manager.store.get(failed.id)
    assert current.file_state == RunFileState.FAILED
    assert current.file_failure_phase == FailurePhase.POSTPROCESSING
    assert current.execution.backend_id == failed.execution.backend_id
    manager.retry_postprocessing(failed.id, lambda outcome: outcome)
    assert manager.store.get(failed.id).state == RunState.FINISHED


def test_postprocessing_retry_refuses_modified_or_uncaptured_files(tmp_path):
    from kkrunner.files import FileEntry, FileManifest, OutputFiles

    manager = RunManager(RunStore(tmp_path / "runs"))
    output = tmp_path / "run.out"
    output.write_text("original")
    record = manager.store.save(RunRecord.new(
        directory=tmp_path,
        files=FileManifest.from_declarations(directory=tmp_path, output_file=output),
        metadata={"ase2sprkkr": {"task": str("DOS").upper()}},
        processing_required=True,
    ))
    record = save_snapshot(
        record, state=RunState.FINISHED, file_state=RunFileState.POSTPROCESSING,
        return_code=0, files=capture_local_manifest(record.files),
        execution=record.execution.submitted("existing-backend"),
    )
    failed = save_snapshot(
        record,
        state=RunState.FINISHED, file_state=RunFileState.FAILED,
        return_code=0,
        file_failure_phase=FailurePhase.POSTPROCESSING,
    )
    output.write_text("overwritten")
    with pytest.raises(ValueError, match="unchanged captured files"):
        manager.retry_postprocessing(failed.id, lambda outcome: outcome)
    assert manager.store.get(failed.id).file_state == RunFileState.FAILED


def test_postprocessing_retry_invalid_task_metadata_does_not_reopen(tmp_path, monkeypatch):
    from kkrunner.files import FileEntry, FileManifest, OutputFiles

    from ase2sprkkr.outputs import retry_project_postprocessing

    manager = RunManager(RunStore(tmp_path / "runs"))
    output = tmp_path / "run.out"
    output.write_text("original")
    record = manager.store.save(RunRecord.new(
        directory=tmp_path,
        files=FileManifest.from_declarations(directory=tmp_path, output_file=output),
        metadata={"ase2sprkkr": {"task": str("DOS").upper()}},
        processing_required=True,
    ))
    record = save_snapshot(
        record, state=RunState.FINISHED, file_state=RunFileState.POSTPROCESSING,
        return_code=0, files=capture_local_manifest(record.files),
        execution=record.execution.submitted("existing-backend"),
    )
    failed = save_snapshot(
        record,
        state=RunState.FINISHED, file_state=RunFileState.FAILED,
        return_code=0,
        file_failure_phase=FailurePhase.POSTPROCESSING,
    )
    monkeypatch.setattr(
        project_output,
        "_result_processor_for_record",
        lambda *_args: (_ for _ in ()).throw(RuntimeError("broken reader")),
    )
    with pytest.raises(RuntimeError, match="broken reader"):
        retry_project_postprocessing(manager, failed.id)
    assert manager.store.get(failed.id).file_state == RunFileState.FAILED


@pytest.mark.parametrize("change_during_read", [False, True])
def test_project_retry_attaches_run_provenance(tmp_path, monkeypatch, change_during_read):
    from kkrunner.files import FileEntry, FileManifest, OutputFiles

    from ase2sprkkr.outputs import retry_project_postprocessing

    manager = RunManager(RunStore(tmp_path / "runs"))
    output = tmp_path / "run.out"
    output.write_text("saved data")
    record = manager.store.save(RunRecord.new(
        directory=tmp_path,
        files=FileManifest.from_declarations(directory=tmp_path, output_file=output),
        metadata={"ase2sprkkr": {"task": str("DOS").upper()}},
        processing_required=True,
    ))
    record = save_snapshot(
        record, state=RunState.FINISHED, file_state=RunFileState.POSTPROCESSING,
        return_code=0, files=capture_local_manifest(record.files),
        execution=record.execution.submitted("job-existing"),
    )
    failed = save_snapshot(
        record,
        state=RunState.FINISHED, file_state=RunFileState.FAILED,
        return_code=0,
        file_failure_phase=FailurePhase.POSTPROCESSING,
    )
    from ase2sprkkr.outputs.task_result import TaskResult

    monkeypatch.setattr(
        project_output,
        "_reader_for_record",
        lambda _record, _input_file, **kwargs: SimpleNamespace(
            read_from_file=lambda filename, **options: TaskResult(
                None, None, str(tmp_path), output_file=filename, task_name="DOS"),
        ),
    )
    if change_during_read:
        factory = project_output._reader_for_record

        def changed_reader(*args, **kwargs):
            reader = factory(*args, **kwargs)
            read = reader.read_from_file

            def replace_output(*args, **kwargs):
                result = read(*args, **kwargs)
                output.write_text("replacement output")
                return result

            reader.read_from_file = replace_output
            return reader

        monkeypatch.setattr(project_output, "_reader_for_record", changed_reader)
        with pytest.raises(RuntimeError, match="files changed during postprocessing"):
            retry_project_postprocessing(manager, failed.id)
        current = manager.store.get(failed.id)
        assert current.file_state == RunFileState.FAILED
        assert current.file_failure_phase == FailurePhase.POSTPROCESSING
        return

    result = retry_project_postprocessing(manager, failed.id)
    assert isinstance(result, TaskResult)
    assert result.run_record.id == failed.id
    assert result.run_record.state == RunState.FINISHED
    assert result.file_manifest is None
    assert result.files["output"].is_current()
    assert result._source_snapshot is None


@pytest.mark.parametrize("parsed", [42, ("immutable", "tuple")])
def test_project_retry_accepts_immutable_results(tmp_path, monkeypatch, parsed):
    from kkrunner.files import FileEntry, FileManifest, OutputFiles

    from ase2sprkkr.outputs import retry_project_postprocessing

    manager = RunManager(RunStore(tmp_path / "runs"))
    output = tmp_path / "run.out"
    output.write_text("saved data")
    record = manager.store.save(RunRecord.new(
        directory=tmp_path,
        files=FileManifest.from_declarations(directory=tmp_path, output_file=output),
        metadata={"ase2sprkkr": {"task": str("DOS").upper()}},
        processing_required=True,
    ))
    record = save_snapshot(
        record, state=RunState.FINISHED, file_state=RunFileState.POSTPROCESSING,
        return_code=0, files=capture_local_manifest(record.files),
        execution=record.execution.submitted("existing-backend"),
    )
    failed = save_snapshot(
        record,
        state=RunState.FINISHED, file_state=RunFileState.FAILED,
        return_code=0,
        file_failure_phase=FailurePhase.POSTPROCESSING,
    )
    monkeypatch.setattr(project_output, "_result_processor_for_record", lambda *_: lambda outcome: parsed)
    assert retry_project_postprocessing(manager, failed.id) == parsed
    assert manager.store.get(failed.id).state == RunState.FINISHED
