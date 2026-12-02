"""Prepared SPR-KKR resources remain application-owned until preprocessing."""

import sys
from contextlib import ExitStack
from types import SimpleNamespace

import pytest

from kkrunner import ExecutionOutcome, MemoryRunStore, RunManager, RunState
from kkrunner.backends.contracts import SubmissionNotStarted
from kkrunner.client import ExecutionClient
from kkrunner.runs import Run

from ase2sprkkr import InputParameters
from ase2sprkkr.input_parameters.task_definition import TaskDefinition
from ase2sprkkr.outputs.task_result import TaskResult
from ase2sprkkr.sprkkr import calculation as calculation_module
from ase2sprkkr.sprkkr.calculation import PreparedCalculation
from ase2sprkkr.sprkkr.profile import SPRKKRProfile


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    parameters = InputParameters.create("DOS")
    for name in ("input_files", "output_files", "cache_files"):
        monkeypatch.setattr(InputParameters, name, lambda self, directory: ())
    def read_result(output, error, **options):
        result = TaskResult(parameters, None, tmp_path, output_file=output,
                            input_file=options.get("input_file"))
        result.return_code = options.get("return_code")
        result.file_manifest = options["file_manifest"]
        assert result.file_manifest.outputs.captured_at is not None
        return result

    monkeypatch.setattr(
        TaskDefinition, "output_reader",
        lambda self, **kwargs: SimpleNamespace(read_from_file=read_result),
    )
    monkeypatch.setattr(calculation_module, "resolve_task_executable", lambda *_: sys.executable)
    input_path = tmp_path / "run.inp"
    input_path.write_text("print('ok')\n")
    with ExitStack() as stack:
        input_file = stack.enter_context(input_path.open("rb"))
        output_file = stack.enter_context((tmp_path / "run.out").open("w+b"))
        calculation = PreparedCalculation(
            parameters, input_file, None, output_file, str(tmp_path),
            0, stack.pop_all(), None,
        )
        try:
            yield calculation
        finally:
            calculation.close()


def _create_run(prepared, *, executor=None, callback=None, execution_manager=None):
    return prepared.create_run(
        result_context=None,
        profile=SPRKKRProfile(mpi=False),
        executor=executor or ExecutionClient(),
        callback=callback,
        execution_manager=execution_manager,
    )


def test_prepared_files_remain_owned_by_caller_when_runner_creation_fails(prepared, monkeypatch):
    executor = ExecutionClient()

    def fail_factory(*args, **kwargs):
        raise RuntimeError("factory failed")

    monkeypatch.setattr(executor, "create_run", fail_factory)
    try:
        with pytest.raises(RuntimeError, match="factory failed"):
            _create_run(prepared, executor=executor)
        assert not prepared.closed
        assert not prepared.input_file.closed
        assert not prepared.output_file.closed
    finally:
        prepared.close()


def test_files_are_closed_when_submission_fails_before_start(prepared, monkeypatch):
    runner = _create_run(prepared)
    assert isinstance(runner, Run)
    assert not prepared.closed

    async def fail_submission(*args, **kwargs):
        raise SubmissionNotStarted("staging failed")

    monkeypatch.setattr(runner._binding, "submit", fail_submission)
    with pytest.raises(SubmissionNotStarted, match="staging failed"):
        runner.run()
    assert runner.state is RunState.FAILED
    assert prepared.closed
    assert prepared.input_file.closed
    assert prepared.output_file.closed


def test_completion_releases_files_in_the_caller(prepared):
    completed = []
    runner = _create_run(prepared, callback=completed.append)
    result = runner.run()
    assert completed == [result]
    assert runner.state is RunState.FINISHED
    assert prepared.closed
    assert prepared.input_file.closed
    assert prepared.output_file.closed


def test_unstarted_runner_never_acquires_prepared_files(prepared):
    runner = _create_run(prepared)
    try:
        runner.close()
        runner.close()
        assert not prepared.closed
        assert not prepared.input_file.closed
        assert not prepared.output_file.closed
    finally:
        prepared.close()


def test_prepared_input_handle_is_flushed_under_reservation(tmp_path, prepared):
    prepared.input_file.close()
    prepared.input_file = prepared._file_resources.enter_context((tmp_path / "run.inp").open("w+"))
    prepared.input_file.write("print('buffered')\n")
    manager = RunManager(MemoryRunStore())
    runner = _create_run(prepared, execution_manager=manager)
    assert (tmp_path / "run.inp").read_text() == ""
    runner.run()
    assert (tmp_path / "run.out").read_text().strip() == "buffered"
    assert manager.store.get(runner.id).state is RunState.FINISHED


@pytest.mark.parametrize("role", ["input_file", "output_file"])
def test_rejected_prepared_run_does_not_flush_owned_by_caller(tmp_path, prepared, role):
    from kkrunner import ExecutionSpec
    from kkrunner.runs import DuplicateSubmissionError

    getattr(prepared, role).close()
    path = tmp_path / ("run.inp" if role == "input_file" else "run.out")
    path.write_text("original")
    stream = prepared._file_resources.enter_context(path.open("r+"))
    setattr(prepared, role, stream)
    stream.write("buffered")
    manager = RunManager(MemoryRunStore())
    try:
        with manager.preprocessing_reservation(
            ExecutionSpec(argv=(), directory=tmp_path, input_file=path)
        ):
            runner = prepared.create_run(
                profile=SPRKKRProfile(mpi=False), executor=ExecutionClient(), execution_manager=manager,
            )
            with pytest.raises(DuplicateSubmissionError):
                runner.run()
            runner.close()
            assert not stream.closed
            assert not prepared.closed
            assert path.read_text() == "original"
    finally:
        prepared.close()


def test_session_result_retains_its_authoritative_run_record(prepared, monkeypatch):
    manager = RunManager(MemoryRunStore())
    runner = prepared.create_run(
        profile=SPRKKRProfile(mpi=False), executor=ExecutionClient(), execution_manager=manager,
    )
    finalized = runner.callback
    delivered = []

    def complete(record, result):
        delivered.append(record)
        with monkeypatch.context() as patch:
            patch.setattr(Run, "record", property(lambda _: pytest.fail("Completion must use its delivered record")))
            finalized(record, result)

    runner.callback = complete
    result = runner.run()
    record = manager.store.get(runner.id)
    assert result.run_record is delivered[0]
    assert result.run_record == record
    assert result.run_record.store is manager.store
    assert record.state is RunState.FINISHED


def test_default_prepared_run_does_not_create_history(prepared):
    runner = _create_run(prepared)
    assert runner.manager is None
    assert runner.record.store is None
    result = runner.run()
    assert result.file_manifest is runner.record.files
    assert runner.record.store is None


@pytest.mark.parametrize("tracked", [False, True])
def test_raw_cancelled_outcome_reaches_application_callback_without_provenance(prepared, tracked):
    completed = []
    manager = RunManager(MemoryRunStore()) if tracked else None
    runner = _create_run(prepared, callback=completed.append, execution_manager=manager)
    outcome = ExecutionOutcome(state=RunState.CANCELLED)
    try:
        # Model the raw terminal result delivered by the execution subsystem.
        runner.callback(runner.record, outcome)
        assert completed == [outcome]
        assert not hasattr(outcome, "run_record")
        assert not hasattr(outcome, "file_manifest")
    finally:
        runner.close()
