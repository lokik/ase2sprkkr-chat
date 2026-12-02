from dataclasses import replace
from functools import cache
from types import SimpleNamespace
import pytest
from ase2sprkkr.common.module_registry import RegistryEntryNotFound
from kkrunner.files import FileManifest, FileEntry, FileVersion, OutputFiles
from kkrunner.files.versions import current_input_file
from kkrunner.runs.base import ExecutionOutcome
from kkrunner.runs import RunRecord
from kkrunner import RunFileState, RunState
from ase2sprkkr.input_parameters.input_parameters import InputParameters
from ase2sprkkr.outputs.project_results import ProjectResultUnavailableError, attach_project_run, _reader_for_record
from ase2sprkkr.outputs.readers.bsf import BsfOutputReader
from ase2sprkkr.outputs.readers.dos import DosOutputReader

class _Store:

    def __init__(self, record):
        self.record = record

    def get(self, run_id):
        assert run_id == self.record.id
        return self.record

class _Manager:

    def __init__(self, record):
        self.store = _Store(record)

    def attach(self, record, *, process_result, client=None, callback=None, output_listener=None):
        return SimpleNamespace(record=record, process_result=process_result, executor=client)

def _record(tmp_path, task, *, input_definition=None, input_file=None):
    files = FileManifest() if input_file is None else FileManifest(
        input_path=str(input_file),
        inputs=(FileEntry(local_path=str(input_file),
                          version=FileVersion.capture(input_file, require_digest=True)),),
        inputs_materialized=True,
    )
    metadata = {'ase2sprkkr': {'task': str(task).upper()}}
    if input_definition is not None:
        metadata['ase2sprkkr']['input_definition'] = str(input_definition).upper()
    record = RunRecord.new(directory=tmp_path, files=files, metadata=metadata,
                           processing_required=True)
    return replace(record, state=RunState.RUNNING, file_state=RunFileState.WAITING,
                   execution=record.execution.submitted('1'))

@cache
def _input_text(task):
    parameters = InputParameters.create(task)
    parameters.CONTROL.POTFIL = 'Fe.pot'
    if task == 'BSFEK':
        parameters.TASK.KPATH = 3
    return parameters.to_string(validate=True)

def _input_file(tmp_path, task):
    path = tmp_path / 'run.inp'
    path.write_text(_input_text(task))
    return path

@pytest.mark.parametrize(('task', 'schema', 'reader_type', 'with_input'), (('BSFEK', 'BSF', BsfOutputReader, False), ('DOS', 'DOS', DosOutputReader, False), ('BSFEK', 'BSF', BsfOutputReader, True), ('DOS', 'DOS', DosOutputReader, True)), ids=('bsf-no-input', 'dos-no-input', 'bsf-input', 'dos-input'))
def test_project_attach_uses_persisted_task_and_schema(tmp_path, task, schema, reader_type, with_input):
    input_file = _input_file(tmp_path, task) if with_input else None
    record = _record(tmp_path, task, input_definition=schema.lower(), input_file=input_file)
    reader = _reader_for_record(record, current_input_file(record.files))
    assert isinstance(reader, reader_type)
    assert reader.task_name == task
    parameters = reader.input_parameters
    if not with_input:
        assert parameters is None
        return
    assert parameters._definition is InputParameters.input_parameters_registry[schema]
    assert parameters.definition_name == schema
    assert parameters.requested_task_name == task
    assert parameters.task_name == task

def test_project_attach_does_not_parse_stale_input(tmp_path):
    input_file = tmp_path / 'run.inp'
    input_file.write_text('not valid SPR-KKR input')
    record = _record(tmp_path, 'DOS', input_definition='dos', input_file=input_file)
    input_file.write_text('replacement input')
    reader = _reader_for_record(record, current_input_file(record.files))
    assert isinstance(reader, DosOutputReader)
    assert reader.input_parameters is None

def test_project_attach_rejects_unknown_task(tmp_path):
    record = _record(tmp_path, 'UNKNOWN_TASK', input_definition='dos')
    with pytest.raises(ProjectResultUnavailableError, match="unknown persisted task 'UNKNOWN_TASK'"):
        attach_project_run(_Manager(record), record.id)

def test_project_attach_rejects_unknown_input_definition(tmp_path):
    input_file = _input_file(tmp_path, 'DOS')
    record = _record(tmp_path, 'DOS', input_definition='UNKNOWN_SCHEMA', input_file=input_file)
    attached = attach_project_run(_Manager(record), record.id)
    with pytest.raises(ProjectResultUnavailableError, match="unknown persisted input definition 'UNKNOWN_SCHEMA'"):
        attached.process_result(ExecutionOutcome(files=record.files, input_file=str(input_file),
                                                  state=RunState.FINISHED))

def test_project_attach_rejects_input_with_different_task(tmp_path):
    input_file = _input_file(tmp_path, 'DOS')
    record = _record(tmp_path, 'SCF', input_definition='dos', input_file=input_file)
    attached = attach_project_run(_Manager(record), record.id)
    with pytest.raises(ProjectResultUnavailableError, match='persisted task does not match historical input'):
        attached.process_result(ExecutionOutcome(files=record.files, input_file=str(input_file),
                                                  state=RunState.FINISHED))

def test_project_attach_does_not_hide_task_registry_programming_errors(monkeypatch, tmp_path):

    class BrokenRegistry:

        def __getitem__(self, name):
            raise KeyError(f'broken task definition for {name}')
    monkeypatch.setattr(InputParameters, 'task_registry', BrokenRegistry())
    record = _record(tmp_path, 'DOS', input_definition='dos')
    with pytest.raises(KeyError, match='broken task definition'):
        attach_project_run(_Manager(record), record.id)

def test_project_attach_only_translates_missing_task_entries(monkeypatch, tmp_path):

    class MissingRegistry:

        def __getitem__(self, name):
            raise RegistryEntryNotFound(name)
    monkeypatch.setattr(InputParameters, 'task_registry', MissingRegistry())
    record = _record(tmp_path, 'DOS', input_definition='dos')
    with pytest.raises(ProjectResultUnavailableError):
        attach_project_run(_Manager(record), record.id)

def test_project_attach_passes_executor_to_manager(tmp_path):
    record = _record(tmp_path, 'BSFEK', input_definition='bsf')
    executor = object()
    attached = attach_project_run(_Manager(record), record.id, executor=executor)
    assert attached.executor is executor
    assert callable(attached.process_result)


def test_load_historical_scf_with_missing_auxiliary_output(tmp_path, monkeypatch):
    """Only the authoritative output is required to reconstruct an SCF result."""
    from ase2sprkkr.outputs import project_results
    from kkrunner.files import FileVersion
    from kkrunner.files.manifest import FileEntry

    output = tmp_path / "scf.out"
    output.write_text("SCF output")
    missing_dos = tmp_path / "scf_SCFSTART.dos"
    files = FileManifest(outputs=OutputFiles(
        (FileEntry(str(missing_dos), optional=True, availability_state="failed",
                   availability_message="Historical file was not retrieved"),),
        stdout=FileEntry(str(output), availability_state="available",
                         version=FileVersion.capture(output, require_digest=True)),
        captured_at="2026-11-13T00:00:00+00:00", materialized=True,
    ))
    record = _record(tmp_path, "SCF")
    record = __import__("dataclasses").replace(record, state=RunState.FINISHED, file_state=RunFileState.DONE, files=files, return_code=0)
    # The mocked parser must still return a valid TaskResult: the loader
    # annotates its file provenance after historical reconstruction.
    from ase2sprkkr.outputs.task_result import TaskResult
    result = TaskResult(None, None, tmp_path, output_file=str(output), task_name="SCF")
    calls = []

    class Manager(_Manager):
        def retrieve_result_files(self, rec):
            calls.append("retrieve")
            return rec

    class Reader:
        input_parameters = None

        def read_from_file(self, output_file, **kwargs):
            calls.append(("parse", output_file))
            return result

    manager = Manager(record)
    monkeypatch.setattr(project_results, "_reader_for_record", lambda _record, input_file, **kwargs: Reader())
    loaded = project_results.load_project_result(manager, record.id)
    assert loaded is result
    assert loaded.run_record is record
    assert calls == [("parse", str(output))]
    calls.clear()
    assert project_results.load_project_result(manager, record.id, restore_missing=True) is result
    assert calls == ["retrieve", ("parse", str(output))]

    def rewrite(*args, **kwargs):
        output.write_text("replacement output")
        return result

    monkeypatch.setattr(Reader, "read_from_file", rewrite)
    with pytest.raises(project_results.ProjectResultUnavailableError, match="changed during parsing"):
        project_results.load_project_result(manager, record.id)


@pytest.mark.parametrize("auxiliary_state", ("current", "overwritten", "missing", "unrecorded"))
def test_historical_auxiliary_actions_require_original_file(tmp_path, auxiliary_state):
    """Use the real OUT reader and Grace parser across the persistence boundary."""
    from dataclasses import replace
    from pathlib import Path

    from kkrunner import RunManager, RunStore
    from kkrunner.files import FileVersion

    from ase2sprkkr.outputs.project_results import load_project_result

    output = tmp_path / "scf.out"
    text = (Path(__file__).parents[1] / "examples" / "Al_SCF.out").read_text()
    output.write_text(text.replace("Al.pot_new\n", "Al.pot_new\n          curve : (9) curve.agr\n", 1))
    auxiliary = tmp_path / "curve.agr"
    auxiliary.write_text("@type xy\n0 1\n&\n")
    output_version = FileVersion.capture(output, require_digest=True)
    auxiliary_version = FileVersion.capture(auxiliary, require_digest=True)
    files = FileManifest(outputs=OutputFiles(
        (FileEntry(str(auxiliary), optional=True,
                   version=None if auxiliary_state == "unrecorded" else auxiliary_version),),
        stdout=FileEntry(str(output), version=output_version),
        captured_at="2026-11-16T00:00:00+00:00", materialized=True,
    ))
    manager = RunManager(RunStore(tmp_path / "runs"))
    record = replace(manager.new_record(directory=tmp_path, files=files,
                     metadata={"ase2sprkkr": {"task": "SCF"}}), state=RunState.FINISHED, file_state=RunFileState.DONE)
    manager.store.save(record)
    if auxiliary_state == "overwritten":
        auxiliary.write_text("@type xy\n0 999\n&\n")
    elif auxiliary_state == "missing":
        auxiliary.unlink()

    result = load_project_result(manager, record.id)
    assert result.run_record.return_code is None  # Unknown OS status still permits OUT parsing.
    assert result.return_code is None
    assert result.captured_sources_are_current()
    option = result.files["curve"]
    if auxiliary_state == "unrecorded":
        assert option.recorded_version is None
    else:
        assert option.recorded_version == auxiliary_version
    if auxiliary_state == "current":
        assert "plot" in option.actions()
        assert option.parsed_file() is not None
    else:
        # Directory navigation is safe, but scientific/file operations must
        # remain unavailable for missing, replaced or unrecorded artifacts.
        assert option.actions() == (("open_directory",) if auxiliary_state == "missing"
                                    else ("open_unverified", "open_directory", "plot_unverified"))
        with pytest.raises(OSError, match="Result file"):
            option.parsed_file()
        with pytest.raises(OSError, match="Result file"):
            option.open()
        destination = tmp_path / "copied.agr"
        with pytest.raises(OSError, match="Result file"):
            option.copy_to(destination)
        assert not destination.exists()


def test_standalone_output_does_not_invent_an_exit_status():
    from pathlib import Path
    from ase2sprkkr.outputs.task_result import TaskResult

    output = Path(__file__).parents[1] / "examples" / "Al_SCF.out"
    result = TaskResult.from_file(output)
    assert result.return_code is None


@pytest.mark.parametrize("state", [RunState.FINISHED, RunState.CANCELLED, RunState.FAILED])
def test_attach_ended_calculation_awaiting_output_publication(tmp_path, state):
    from dataclasses import replace
    record = replace(_record(tmp_path, "DOS", input_definition="dos"),
                     state=state, file_state=RunFileState.WAITING)
    attached = attach_project_run(_Manager(record), record.id)
    assert attached.record.state is state
    assert callable(attached.process_result)


def test_project_reader_does_not_parse_unrecorded_input(tmp_path):
    input_file = _input_file(tmp_path, "DOS")
    record = _record(tmp_path, "DOS", input_definition="dos", input_file=input_file)
    record = replace(record, files=replace(record.files, inputs=()))
    assert _reader_for_record(record, current_input_file(record.files)).input_parameters is None


@pytest.mark.parametrize("changed", [None, "input", "output"])
def test_historical_result_checks_both_files_again_after_parsing(tmp_path, monkeypatch, changed):
    from ase2sprkkr.outputs import project_results
    from ase2sprkkr.outputs.task_result import TaskResult

    input_file = tmp_path / "run.inp"
    input_file.write_text("original input")
    output_file = tmp_path / "run.out"
    output_file.write_text("original output")
    record = _record(tmp_path, "DOS", input_file=input_file)
    record = replace(
        record, state=RunState.FINISHED, file_state=RunFileState.DONE,
        files=replace(
            record.files, outputs=OutputFiles(
                stdout=FileEntry(str(output_file), version=FileVersion.capture(output_file, require_digest=True)),
                captured_at="2026-11-16T00:00:00+00:00", materialized=True,
            ),
        ),
    )
    manager = _Manager(record)
    reads = []
    original_get = manager.store.get

    def get(run_id):
        reads.append(run_id)
        return original_get(run_id)

    monkeypatch.setattr(manager.store, "get", get)

    class Reader:
        input_parameters = object()

        def read_from_file(self, filename, **kwargs):
            assert kwargs["input_file"] == str(input_file)
            if changed is not None:
                (input_file if changed == "input" else output_file).write_text("replacement bytes")
            return TaskResult(None, None, tmp_path, output_file=filename, task_name="DOS")

    monkeypatch.setattr(project_results, "_reader_for_record", lambda current, input_file, **kwargs: Reader())
    if changed is None:
        assert project_results.load_project_result(manager, record.id).run_record is record
        # Both checks use the originally selected immutable snapshot.
        assert reads == [record.id]
    else:
        with pytest.raises(ProjectResultUnavailableError, match=f"historical {changed} .*changed during parsing"):
            project_results.load_project_result(manager, record.id)


@pytest.mark.parametrize("file_state", [RunFileState.DISCOVERING, RunFileState.COLLECTING])
def test_attach_rejects_files_only_finalization(tmp_path, file_state):
    record = replace(_record(tmp_path, "DOS", input_definition="dos"),
                     state=RunState.FINISHED, file_state=file_state)
    with pytest.raises(ProjectResultUnavailableError, match="use finish_project_files"):
        attach_project_run(_Manager(record), record.id)


def test_historical_auxiliary_change_does_not_invalidate_parsed_output(tmp_path, monkeypatch):
    from ase2sprkkr.outputs import ResultLoader, project_results
    from ase2sprkkr.outputs.task_result import TaskResult

    output, auxiliary = tmp_path / "run.out", tmp_path / "run.dos"
    output.write_text("original OUT")
    auxiliary.write_text("original DOS")
    record = replace(
        _record(tmp_path, "DOS"),
        state=RunState.FINISHED, file_state=RunFileState.DONE,
        files=FileManifest(outputs=OutputFiles(
            entries=(FileEntry(auxiliary, version=FileVersion.capture(auxiliary)),),
            stdout=FileEntry(output, version=FileVersion.capture(output)),
            materialized=True, captured_at="2026-11-16T00:00:00+00:00",
        )),
    )

    class Reader:
        def read_from_file(self, filename, **kwargs):
            auxiliary.write_text("new DOS")
            return TaskResult(None, None, tmp_path, output_file=filename, task_name="DOS")

    monkeypatch.setattr(project_results, "_reader_for_record", lambda *args, **kwargs: Reader())
    result = project_results.load_project_result(_Manager(record), record.id)
    assert ResultLoader().sources_are_current(result)
