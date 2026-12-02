from types import SimpleNamespace

from ._saved_records import save_snapshot

import pytest
from kkrunner import RunFileState, RunState, RunStore
from kkrunner.runs import FailurePhase
from kkrunner.files.availability import capture_result_files
from kkrunner.runs.manager import RunManager

import ase2sprkkr.outputs.project_results as project_output
from ase2sprkkr.outputs.project_results import UnrecoverableProjectResultError, attach_project_run


def test_unrecoverable_processor_reconstruction_fails_postprocessing(tmp_path):
    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)
    record = manager.store.save(manager.new_record(
        directory=tmp_path, metadata={"ase2sprkkr": {"task": str("NO_SUCH_TASK").upper()}}, processing_required=True
    ))
    record = save_snapshot(
        record, state=RunState.FINISHED, file_state=RunFileState.POSTPROCESSING,
        return_code=0, files=capture_result_files(record.files),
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
    record = manager.store.save(manager.new_record(
        directory=tmp_path, metadata={"ase2sprkkr": {"task": str("DOS").upper()}}, processing_required=True
    ))
    record = save_snapshot(
        record, state=RunState.FINISHED, file_state=RunFileState.POSTPROCESSING,
        return_code=0, files=capture_result_files(record.files),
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
    from ase2sprkkr import TaskResult

    manager = RunManager(RunStore(tmp_path / "runs"))
    source = tmp_path / "run.inp"
    output = tmp_path / "run.out"
    source.write_text("original input")
    output.write_text("native output")
    files = FileManifest(
        input_path=source,
        inputs=(FileEntry(source, version=FileVersion.capture(source, require_digest=True)),),
        inputs_materialized=True,
        outputs=OutputFiles(stdout=FileEntry(output)),
    )
    record = manager.store.save(manager.new_record(
        directory=tmp_path, files=files, processing_required=True,
        metadata={"ase2sprkkr": {"task": "DOS"}},
    ))
    ready = save_snapshot(record, state=RunState.FINISHED, file_state=RunFileState.READY,
                          return_code=0, files=capture_result_files(files))
    calls = []

    class Reader:
        def read_from_file(self, filename, error=None, **options):
            assert options["file_manifest"] == ready.files
            assert options["input_file"] == (None if stale else str(source))
            return TaskResult(None, None, tmp_path, output_file=filename, task_name="DOS")

    def reader_factory(record, input_file, **kwargs):
        assert manager.store.get(record.id).file_state == RunFileState.POSTPROCESSING
        calls.append(input_file)
        return Reader()

    monkeypatch.setattr(project_output, "_reader_for_record", reader_factory)
    processor = project_output._result_processor_for_record(ready)
    assert calls == []
    if stale:
        source.write_text("replacement")
    completed, result = manager.retry_postprocessing(ready, processor)
    assert result.path_to("output") == str(output)
    assert completed.file_state == RunFileState.POSTPROCESSED
    assert calls == [None if stale else str(source)]


def test_transient_attach_failure_keeps_publication_wait_active(tmp_path, monkeypatch):
    store = RunStore(tmp_path / "runs")
    manager = RunManager(store)
    record = manager.store.save(manager.new_record(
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
    record = manager.store.save(manager.new_record(
        directory=tmp_path,
        files=FileManifest(outputs=OutputFiles(
            stdout=FileEntry(
                local_path=str(output), availability_state="failed", availability_message="connection dropped"
            ), materialized=True,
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
    record = manager.store.save(manager.new_record(
        directory=tmp_path,
        files=FileManifest(outputs=OutputFiles(
            stdout=FileEntry(
                local_path=str(tmp_path / "out"),
                availability_state="failed",
                availability_message="original download failure",
            ), materialized=True,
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


def test_postprocessing_retry_invalid_task_metadata_does_not_reopen(tmp_path, monkeypatch):
    from kkrunner.files import FileEntry, FileManifest, OutputFiles

    from ase2sprkkr.outputs import retry_project_postprocessing

    manager = RunManager(RunStore(tmp_path / "runs"))
    output = tmp_path / "run.out"
    output.write_text("original")
    record = manager.store.save(manager.new_record(
        directory=tmp_path,
        files=FileManifest(outputs=OutputFiles(stdout=FileEntry(local_path=str(output)))),
        metadata={"ase2sprkkr": {"task": str("DOS").upper()}},
        processing_required=True,
    ))
    record = save_snapshot(
        record, state=RunState.FINISHED, file_state=RunFileState.POSTPROCESSING,
        return_code=0, files=capture_result_files(record.files),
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
    record = manager.store.save(manager.new_record(
        directory=tmp_path,
        files=FileManifest(outputs=OutputFiles(stdout=FileEntry(local_path=str(output)))),
        metadata={"ase2sprkkr": {"task": str("DOS").upper()}},
        processing_required=True,
    ))
    record = save_snapshot(
        record, state=RunState.FINISHED, file_state=RunFileState.POSTPROCESSING,
        return_code=0, files=capture_result_files(record.files),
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

    retry = manager.retry_postprocessing
    committed = []

    def complete(*args):
        record, result = retry(*args)
        committed.append(record)
        monkeypatch.setattr(manager.store, "get", lambda *_: pytest.fail("Completion must not re-read history"))
        return record, result

    monkeypatch.setattr(manager, "retry_postprocessing", complete)
    result = retry_project_postprocessing(manager, failed.id)
    assert isinstance(result, TaskResult)
    assert result.run_record is committed[0]
    assert result.file_manifest is None
    assert result.files["output"].is_current()
    from ase2sprkkr import ResultLoader
    assert ResultLoader().sources_are_current(result)


@pytest.mark.parametrize("parsed", [42, ("immutable", "tuple")])
def test_project_retry_accepts_immutable_results(tmp_path, monkeypatch, parsed):
    from kkrunner.files import FileEntry, FileManifest, OutputFiles

    from ase2sprkkr.outputs import retry_project_postprocessing

    manager = RunManager(RunStore(tmp_path / "runs"))
    output = tmp_path / "run.out"
    output.write_text("saved data")
    record = manager.store.save(manager.new_record(
        directory=tmp_path,
        files=FileManifest(outputs=OutputFiles(stdout=FileEntry(local_path=str(output)))),
        metadata={"ase2sprkkr": {"task": str("DOS").upper()}},
        processing_required=True,
    ))
    record = save_snapshot(
        record, state=RunState.FINISHED, file_state=RunFileState.POSTPROCESSING,
        return_code=0, files=capture_result_files(record.files),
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
