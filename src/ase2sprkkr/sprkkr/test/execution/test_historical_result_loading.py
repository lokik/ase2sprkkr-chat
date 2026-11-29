from pathlib import Path
from dataclasses import replace

import pytest
from kkrunner import ExecutionSpec, RunFileState, RunState, RunStore
from kkrunner.files import FileAvailabilityState, FileEntry, FileManifest, FileState, FileVersion
from kkrunner.runs.manager import RunManager
from kkrunner.files.availability import capture_result_files
from ._saved_records import save_snapshot
from kkrunner.targets import SshTarget
from kkrunner.runs import files as run_files

from ase2sprkkr.outputs import project_results
from ase2sprkkr.outputs.task_result import TaskResult
from ase2sprkkr.outputs.project_results import ProjectResultUnavailableError, load_project_result


class _HistoryAccess:
    def __init__(self):
        self.fetch_calls = []
        self.output_file = None
        self.restored_output = 'original output'

    async def resolve_result_groups_async(self, record, files):
        files = tuple(files)
        self.fetch_calls.append((record.id, files))
        return {
            path: (FileEntry(local_path=path, remote_path="/remote/run.out"),)
            if path == self.output_file else ()
            for path in files
        }

    async def get_file(self, remote, local, *, verify=None, overwrite=False):
        assert remote == "/remote/run.out"
        assert not overwrite
        target = Path(local)
        temporary = target.with_name(".restored-output")
        try:
            temporary.write_text(self.restored_output)
            if verify is not None:
                verify(temporary)
            temporary.replace(target)
            return True
        finally:
            temporary.unlink(missing_ok=True)


def _spec(tmp_path):
    input_file = tmp_path / 'run.inp'
    output_file = tmp_path / 'run.out'
    input_file.write_text('input')
    return ExecutionSpec(argv=("true",), directory=str(tmp_path), input_file=str(input_file), output_file=str(output_file), input_files=(str(input_file),), output_files=(str(output_file),))


def _terminal_run(tmp_path, monkeypatch, *, state=RunState.FINISHED, return_code=0, task='DOS'):
    store = RunStore(tmp_path / 'runs')
    manager = RunManager(store)
    executor = _HistoryAccess()
    # Keep KKRunner's real digest verification; only simulate remote I/O.
    monkeypatch.setattr(run_files.FileAccess, "resolve_result_groups_async",
                        lambda self, record, files: executor.resolve_result_groups_async(record, files))
    monkeypatch.setattr(SshTarget, "get_file",
                        lambda self, *args, **kwargs: executor.get_file(*args, **kwargs))
    spec = _spec(tmp_path)
    output_file = tmp_path / 'run.out'
    output_file.write_text('original output')
    executor.output_file = str(output_file)
    files = FileManifest.from_spec(spec)
    files = replace(files, input_versions=(FileVersion.capture(spec.input_file, require_digest=True),))
    record = manager.new_record(
        directory=tmp_path, target=SshTarget("cluster"), remote_directory="/remote",
        files=files, metadata={'ase2sprkkr': {'task': str(task).upper()}}, processing_required=True,
    )
    record = manager.store.save(record)
    record = save_snapshot(
        record, state=state, file_state=RunFileState.POSTPROCESSED,
        execution=record.execution.submitted('job-1'), return_code=return_code,
        files=capture_result_files(record.files),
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
    monkeypatch.setattr(project_results, '_reader_for_record', lambda record: Reader())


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
    assert executor.fetch_calls == [(record.id, (str(output_path),))]
    assert output_path.read_text() == 'original output'
    assert parsed[0][0] == str(output_path)
    assert result.return_code == 0
    assert result.run_record.state == RunState.FINISHED
    assert result.run_record.files.state == FileState.CURRENT
    assert result.run_record.files.stdout.availability_state == FileAvailabilityState.AVAILABLE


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
        monkeypatch.setattr(project_results, '_reader_for_record', lambda record: Reader())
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
    assert not (tmp_path / '.restored-output').exists()
    for result in (restored, stored):
        assert result.files.state == FileState.MISSING
        assert result.files.stdout.availability_state == FileAvailabilityState.FAILED
        assert 'overwritten' in result.files.stdout.availability_message


def test_retrieval_programming_error_is_not_persisted_as_file_failure(tmp_path, monkeypatch):
    manager, executor, record = _terminal_run(tmp_path, monkeypatch)
    (tmp_path / 'run.out').unlink()

    async def broken_fetch(remote, local, *, verify=None, overwrite=False):
        raise KeyError('programming error')
    executor.get_file = broken_fetch
    with pytest.raises(KeyError, match='programming error'):
        manager.retrieve_result_files(record.id)
    stored = manager.store.get(record.id)
    assert stored.files.stdout.availability_state == FileAvailabilityState.AVAILABLE


def test_finished_history_without_available_output_is_not_synthesized(tmp_path):
    store = RunStore(tmp_path / 'runs')
    manager = RunManager(store)
    spec = _spec(tmp_path)
    record = manager.new_record(directory=tmp_path, files=FileManifest.from_spec(spec), metadata={'ase2sprkkr': {'task': str('DOS').upper()}}, processing_required=True)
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


