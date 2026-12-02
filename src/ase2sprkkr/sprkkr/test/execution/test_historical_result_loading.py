from pathlib import Path
from io import BytesIO
from dataclasses import replace

import pytest
from kkrunner import RunFileState, RunState, RunStore
from kkrunner.files import FileManifest, FileMapping, FileState
from kkrunner.runs.manager import RunManager
from kkrunner.runs.records import RunRecord
from kkrunner.files.availability import capture_local_manifest
from ._saved_records import save_snapshot
from kkrunner.targets import SshTarget
from kkrunner.files.transfer import send_archive

from ase2sprkkr.outputs import project_results
from ase2sprkkr.outputs.task_result import TaskResult
from ase2sprkkr.outputs.project_results import ProjectResultUnavailableError, load_project_result


class _HistoryAccess:
    """Loopback only the SSH byte stream; run real transfer and publication."""

    def __init__(self, remote):
        self.remote = remote
        self.fetch_calls = []
        self.restored_output = "original output"

    def call_stream(self, operation, directory, compression, *,
                          files, allow_member_errors, stream_to):
        assert Path(directory) == self.remote
        self.fetch_calls.append(tuple(files.items()))
        (self.remote / "run.out").write_text(self.restored_output)
        with BytesIO() as stream:
            send_archive(directory, compression, files=files,
                         allow_member_errors=allow_member_errors, stream=stream)
            stream.seek(0)
            return stream_to(stream=stream)


def _spec(tmp_path):
    input_file = tmp_path / 'run.inp'
    output_file = tmp_path / 'run.out'
    input_file.write_text('input')
    return FileManifest.from_declarations(directory=tmp_path, input_file=input_file, output_file=output_file)


def _terminal_run(tmp_path, monkeypatch, *, state=RunState.FINISHED, return_code=0, task='DOS'):
    store = RunStore(tmp_path / 'runs')
    manager = RunManager(store)
    remote = tmp_path / "remote"
    remote.mkdir()
    executor = _HistoryAccess(remote)
    monkeypatch.setattr(SshTarget, "call_stream",
                        lambda self, *args, **kwargs: executor.call_stream(*args, **kwargs))
    spec = _spec(tmp_path)
    output_file = tmp_path / 'run.out'
    output_file.write_text('original output')
    captured = capture_local_manifest(spec)
    files = replace(
        captured, mapping=FileMapping(str(tmp_path), str(remote)),
        input_members=tuple(replace(entry, remote_path=str(remote / Path(entry.local_path).name))
                            for entry in captured.inputs),
        outputs=replace(captured.outputs, members=tuple(
            replace(entry, remote_path=str(remote / Path(entry.local_path).name))
            for entry in captured.outputs.members)),
    )
    record = RunRecord.new(
        directory=tmp_path, target=SshTarget("cluster", compression=None), remote_directory=str(remote),
        files=files, metadata={'ase2sprkkr': {'task': str(task).upper()}}, processing_required=True,
    )
    record = manager.store.save(record)
    record = save_snapshot(
        record, state=state, file_state=RunFileState.POSTPROCESSED,
        execution=record.execution.submitted('job-1'), return_code=return_code,
        files=files,
    )
    return (manager, executor, record)


def _patch_reader(monkeypatch, parsed):

    class Reader:
        input_parameters = object()

        def read_from_file(self, output, **kwargs):
            parsed.append((output, kwargs))
            result = TaskResult(None, None, Path(output).parent, output_file=output, task_name='DOS')
            result.return_code = kwargs['return_code']
            return result
    monkeypatch.setattr(project_results, '_reader_for_record', lambda record, input_file, **kwargs: Reader())


@pytest.mark.parametrize("entrypoint", ("loader", "from_run"))
def test_history_listing_is_lazy_but_loading_restores_missing_output(tmp_path, monkeypatch, entrypoint):
    manager, executor, record = _terminal_run(tmp_path, monkeypatch)
    output_path = tmp_path / 'run.out'
    output_path.unlink()
    records = manager.store.runs()
    assert records[0].id == record.id
    assert executor.fetch_calls == []
    assert not output_path.exists()
    parsed = []
    _patch_reader(monkeypatch, parsed)
    with pytest.raises(ProjectResultUnavailableError, match='unavailable'):
        load_project_result(manager, record.id)
    assert executor.fetch_calls == []
    assert not output_path.exists()
    if entrypoint == "from_run":
        with pytest.raises(ProjectResultUnavailableError, match="unavailable"):
            TaskResult.from_run(record.id, manager, restore_missing=False)
        assert not executor.fetch_calls
        result = TaskResult.from_run(record.id, manager)
    else:
        result = load_project_result(manager, record.id, restore_missing=True)
    assert executor.fetch_calls == [(("run.out", "run.out"),)]
    assert output_path.read_text() == 'original output'
    assert parsed[0][0] == str(output_path)
    assert result.return_code == 0
    assert result.run_record.state == RunState.FINISHED
    assert result.run_record.files.outputs.state == FileState.CURRENT
    assert result.run_record.files.outputs.stdout.availability_state == "available"


@pytest.mark.parametrize(
    'entrypoint',
    [
        pytest.param('load', id='load-project-result'),
        pytest.param('retrieve', id='retrieve-files'),
    ],
)
def test_restored_changed_content_is_rejected_as_overwritten(tmp_path, monkeypatch, entrypoint):
    manager, executor, record = _terminal_run(tmp_path, monkeypatch)
    path = tmp_path / 'run.out'
    path.unlink()
    executor.restored_output = 'changed output with different contents'
    if entrypoint == 'load':

        class Reader:
            input_parameters = object()

            def read_from_file(self, *args, **kwargs):
                raise AssertionError('overwritten historical output must not be parsed')
        monkeypatch.setattr(project_results, '_reader_for_record', lambda record, input_file, **kwargs: Reader())
        with pytest.raises(ProjectResultUnavailableError, match='overwritten') as error:
            load_project_result(manager, record.id, restore_missing=True)
        restored = error.value.record
    else:
        # The run manager reports per-file failures rather than aborting
        # retrieval, so other historical files can still be recovered.
        restored = manager.retrieve_result_files(record.id)

    stored = manager.store.get(record.id)
    assert stored.state == RunState.FINISHED
    assert not path.exists()
    assert not [path for path in tmp_path.iterdir() if path.is_file() and path.name != "run.inp"]
    for result in (restored, stored):
        assert result.files.outputs.state == FileState.MISSING
        assert result.files.outputs.stdout.availability_state == "failed"
        assert 'overwritten' in result.files.outputs.stdout.availability_message


def test_retrieval_programming_error_is_not_persisted_as_file_failure(tmp_path, monkeypatch):
    manager, executor, record = _terminal_run(tmp_path, monkeypatch)
    (tmp_path / 'run.out').unlink()

    def broken_fetch(*args, **kwargs):
        raise KeyError('programming error')
    executor.call_stream = broken_fetch
    with pytest.raises(KeyError, match='programming error'):
        manager.retrieve_result_files(record.id)
    stored = manager.store.get(record.id)
    assert stored.files.outputs.stdout.availability_state == "available"


def test_finished_history_without_available_output_is_not_synthesized(tmp_path):
    store = RunStore(tmp_path / 'runs')
    manager = RunManager(store)
    spec = _spec(tmp_path)
    record = RunRecord.new(directory=tmp_path, files=spec, metadata={'ase2sprkkr': {'task': str('DOS').upper()}}, processing_required=True)
    record = manager.store.save(record)
    record = save_snapshot(record, state=RunState.FINISHED,
                           file_state=RunFileState.DONE, return_code=0)
    with pytest.raises(ProjectResultUnavailableError, match='unavailable'):
        load_project_result(manager, record.id)


def test_failed_history_without_return_code_is_not_parsed_as_success(tmp_path, monkeypatch):
    manager, _, record = _terminal_run(tmp_path, monkeypatch, state=RunState.FAILED, return_code=None)
    parsed = []
    _patch_reader(monkeypatch, parsed)
    result = load_project_result(manager, record.id)
    assert parsed[0][1]['return_code'] is None
    assert result.return_code is None
    assert result.run_record.state == RunState.FAILED


