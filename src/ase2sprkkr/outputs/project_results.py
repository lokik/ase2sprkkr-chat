"""Rehydrate SPR-KKR results from project run records."""

from __future__ import annotations

import logging

import pyparsing as pp

from ..common.process_output_reader import ProcessExitError
from ..common.warnings import DataValidityError
from ..common.module_registry import RegistryEntryNotFound
from kkrunner.files import FileState
from kkrunner.files.versions import current_input_file
from kkrunner.runs import FailurePhase
from kkrunner.runs.stores import resolve_record
from kkrunner import RunFileState, RunState
from kkrunner.execution import NO_EXECUTION_FAILURES
from ..input_parameters.input_parameters import InputParameters
from ..input_parameters.task_definition import TaskMismatchError
from .reader_registry import reader_registry
from .output_only_result import OutputOnlyResult


logger = logging.getLogger(__name__)
# Only recognized native output errors are recoverable; arbitrary ValueError,
# TypeError, KeyError and AttributeError still indicate a possible defect.
_UNPARSABLE_OUTPUT_ERRORS = (
    EOFError, UnicodeError, pp.ParseBaseException, DataValidityError,
    ProcessExitError,
)


class ProjectResultUnavailableError(RuntimeError):
    """A stored run cannot be reconstructed as its historical TaskResult."""

    def __init__(self, record, message):
        self.record = record
        super().__init__(f"Run {record.id}: {message}")


class UnrecoverableProjectResultError(ProjectResultUnavailableError):
    """The persisted metadata is insufficient to reconstruct this result."""


def application_metadata(record):
    """Validate and read the immutable SPR-KKR namespace of a generic record."""
    metadata = record.metadata.get("ase2sprkkr")
    if not isinstance(metadata, dict) or not isinstance(metadata.get("task"), str):
        raise UnrecoverableProjectResultError(record, "missing SPR-KKR task metadata")
    return metadata


def _task_definition_for_record(record):
    try:
        return InputParameters.task_registry[application_metadata(record)["task"]]
    except RegistryEntryNotFound:
        raise UnrecoverableProjectResultError(
            record, f"unknown persisted task {application_metadata(record)['task']!r}"
        ) from None


def _output_file_is_current(record):
    if record.state == RunState.NEW or record.failure_phase in NO_EXECUTION_FAILURES:
        return False
    entry = record.files.outputs.stdout
    return entry is not None and entry.version is not None and entry.version.is_current()


def _input_parameters_for_record(record, task_definition, input_file):
    if input_file is None:
        return None
    if application_metadata(record).get("input_definition") is None:
        return None

    input_registry = InputParameters.input_parameters_registry
    try:
        definition = input_registry[application_metadata(record).get("input_definition")]
    except RegistryEntryNotFound:
        raise UnrecoverableProjectResultError(
            record,
            f"unknown persisted input definition {application_metadata(record).get('input_definition')!r}",
        ) from None

    try:
        return input_registry.read_for_task(
            task_definition,
            input_file,
            input_definition=definition,
        )
    except TaskMismatchError as exc:
        raise UnrecoverableProjectResultError(
            record,
            "persisted task does not match historical input "
            f"({application_metadata(record)['task']!r} != {exc.task_name!r})",
        ) from exc


def _reader_for_record(record, input_file, *, task_definition=None):
    """Create a reader using only the already verified original input."""
    if task_definition is None:
        task_definition = _task_definition_for_record(record)
    parameters = _input_parameters_for_record(record, task_definition, input_file)
    reader_class = reader_registry.class_for_task(task_definition)
    return reader_class(
        parameters,
        None,
        record.execution.directory.local,
        task_name=application_metadata(record)["task"],
    )


def _read_record_result(record, input_file, output_file, error_file, return_code, files,
                        *, task_definition=None, allow_unparsed=False):
    """Read one selected file snapshot, independently of its publication state."""
    reader = (_reader_for_record(record, input_file) if task_definition is None
              else _reader_for_record(record, input_file, task_definition=task_definition))
    try:
        return reader.read_from_file(
            output_file,
            error=error_file,
            return_code=return_code,
            input_file=input_file,
            directory=record.execution.directory.local,
            file_manifest=files,
        )
    except _UNPARSABLE_OUTPUT_ERRORS as exc:
        if not allow_unparsed:
            raise
        logger.warning(
            "Cannot parse historical run %s; attempting OUT-only result",
            record.id, exc_info=True,
        )
        return OutputOnlyResult(record, exc)


def _result_processor_for_record(record):
    """Build the generic execution→TaskResult boundary in the outputs layer."""
    task_definition = _task_definition_for_record(record)

    def process_result(outcome):
        return _read_record_result(
            record, outcome.input_file, outcome.output_file, outcome.error_file,
            outcome.return_code, outcome.files, task_definition=task_definition,
        )

    return process_result


def attach_project_run(
    manager,
    run,
    *,
    executor=None,
    callback=None,
    output_listener=None,
):
    """Reconnect an active execution whose output is not yet confirmed published."""
    record = resolve_record(run, manager.store)
    if record.file_state.is_finalizing or (
        record.file_state == RunFileState.FAILED
        and record.file_failure_phase == FailurePhase.DOWNLOAD
    ):
        raise ProjectResultUnavailableError(
            record, "use finish_project_files() to complete file collection"
        )
    if not record.is_active:
        raise ProjectResultUnavailableError(
            record, f"run files are already finalized ({record.file_state.value})"
        )

    if record.file_state in (RunFileState.READY, RunFileState.POSTPROCESSING):
        raise ProjectResultUnavailableError(
            record, "files are ready for local processing; use retry_project_postprocessing()"
        )

    # Only immutable task metadata is resolved before acquiring ownership.
    process_result = _result_processor_for_record(record)

    def completed(result):
        from .task_result import TaskResult
        if isinstance(result, TaskResult):
            result.run_record = resolve_record(record, manager.store)
            result.file_manifest = None
        if callback is not None:
            callback(result)

    return manager.attach(
        record,
        process_result=process_result,
        client=executor,
        callback=completed,
        output_listener=output_listener,
    )


def finish_project_files(manager, run):
    """Collect published files and interpret them without reattaching a job."""
    record = resolve_record(run, manager.store)
    if record.file_state == RunFileState.POSTPROCESSED:
        return load_project_result(manager, record, allow_unparsed=True)
    # Validate the task metadata, but do not read input files before collection.
    processor = _result_processor_for_record(record)
    record = manager.collect_files(record)
    if record.file_state == RunFileState.POSTPROCESSED:
        return load_project_result(manager, record, allow_unparsed=True)
    if record.file_state != RunFileState.READY:
        raise ProjectResultUnavailableError(
            record, record.file_message or f"file collection ended in {record.file_state.value}"
        )
    return _process_project_record(manager, record, processor)


def retry_project_postprocessing(manager, run):
    """Process prepared or preserved result files locally, without executing the task."""
    record = resolve_record(run, manager.store)
    # Reader construction and file reads happen inside the owned processor.
    return _process_project_record(manager, record, _result_processor_for_record(record))


def _process_project_record(manager, record, processor):
    from .task_result import TaskResult
    from .result_loader import ResultLoader

    def process(outcome):
        result = processor(outcome)
        if isinstance(result, TaskResult):
            # Association may read native input and inspect captured sources.
            # Finish it within the same claim and identity verification.
            result.file_manifest = outcome.files
            ResultLoader().associate_result(result)
        return result

    result = manager.retry_postprocessing(record, process)
    if isinstance(result, TaskResult):
        result.run_record = resolve_record(record, manager.store)
        result.file_manifest = None
    return result


def load_project_result(manager, run, *, allow_unparsed=False, restore_missing=False):
    """Reconstruct a historical TaskResult from a terminal project run.

    With allow_unparsed=True, a verified OUT remains inspectable when a
    recognized native-output error prevents parsing. Unverified or replaced
    historical files and unrelated programming errors never fall back.
    Loading is local-only unless the caller explicitly requests restoration
    of missing captured files.
    """
    record = resolve_record(run, manager.store)
    if record.is_active:
        raise ProjectResultUnavailableError(
            record, f"run files are still active ({record.file_state.value})"
        )

    if restore_missing:
        # Restore every available file independently. Missing auxiliary files do
        # not invalidate a historical result whose primary output is intact.
        record = manager.retrieve_result_files(record)
    result_files = record.files
    if result_files.outputs.captured_at is None:
        raise ProjectResultUnavailableError(
            record, "historical output is unavailable: no authoritative file snapshot"
        )
    stdout = result_files.outputs.stdout
    if stdout is None or stdout.local_path is None:
        raise ProjectResultUnavailableError(
            record, "no persisted output result file"
        )

    output_file = stdout.local_path
    output_available = _output_file_is_current(record)
    if not output_available:
        # Distinguish a changed historical file from a missing file: both must
        # prevent parsing, but the user needs the actual reason for recovery.
        output_error = (
            stdout.availability_message
            if stdout is not None else None
        )
        version = stdout.version
        if version is not None and version.state() == FileState.OVERWRITTEN:
            output_error = f"historical output was overwritten: {output_file}"
        raise ProjectResultUnavailableError(
            record, output_error or "output result file is unavailable"
        )

    input_file = current_input_file(result_files)
    # A historical inspection requires only the verified primary OUT. It
    # does not consume stderr or require every auxiliary file to be present.
    result = _read_record_result(
        record, input_file, output_file, None, record.return_code, result_files,
        allow_unparsed=allow_unparsed,
    )
    result.run_record = record
    from .result_loader import ResultLoader
    result = ResultLoader().associate_result(result)
    latest = resolve_record(record, manager.store)
    if not _output_file_is_current(latest):
        raise ProjectResultUnavailableError(record, "historical output disappeared or changed during parsing")
    if input_file is not None and current_input_file(latest.files) != input_file:
        raise ProjectResultUnavailableError(record, "historical input changed during parsing")
    return result
