"""Project-scoped SPR-KKR runs using the KKRunner ExecutionClient/Run lifecycle."""

from contextlib import ExitStack
from dataclasses import replace
import pytest
from types import SimpleNamespace
import sys

from kkrunner import RunManager, RunState
from kkrunner.execution import MpiSpec
from kkrunner.projects import ProjectRepository

from ase2sprkkr.input_parameters.input_parameters import InputParameters
from ase2sprkkr.input_parameters.task_definition import TaskDefinition
from ase2sprkkr.sprkkr import calculation as calculation_module
from ase2sprkkr.sprkkr.calculation import PreparedCalculation
from ase2sprkkr.sprkkr.calculator import SPRKKR
from ase2sprkkr.sprkkr.profile import SPRKKRProfile


def _parameters(monkeypatch, task="DOS"):
    parameters = InputParameters.create(task)
    parameters.CONTROL.DATASET = "sample"
    parameters.CONTROL.POTFIL = "sample.pot"
    monkeypatch.setattr(
        TaskDefinition, "output_reader",
        lambda self, *args, **kwargs: SimpleNamespace(
            read_from_file=lambda *args, **kwargs: SimpleNamespace(return_code=0)
        ),
    )
    monkeypatch.setattr(InputParameters, "input_files", lambda self, directory: ())
    monkeypatch.setattr(InputParameters, "output_files", lambda self, directory: ())
    monkeypatch.setattr(InputParameters, "cache_files", lambda self, directory: ())
    return parameters


def _manager(tmp_path):
    projects = ProjectRepository(tmp_path / "projects")
    project = projects.create("Calculation project")
    return RunManager(project_repository=projects), project


def _use_python_as_test_executable(monkeypatch):
    """Test the real client lifecycle without requiring an SPR-KKR binary."""
    original = SPRKKRProfile.create_execution

    def create_execution(self, *args, **kwargs):
        spec = original(self, *args, **kwargs)
        return replace(
            spec, argv=(sys.executable, "-c", "print('test calculation')"),
            mpi=MpiSpec(), mpi_argv=None, mpi_uses_stdin=True, stdin=None,
        )

    monkeypatch.setattr(SPRKKRProfile, "create_execution", create_execution)


def _runner(parameters, tmp_path, manager, project, *, metadata=None, profile=None):
    input_file = (tmp_path / "test.inp").open("w+")
    input_file.write("input")
    input_file.flush()
    output_file = (tmp_path / "test.out").open("wb")
    resources = ExitStack()
    resources.callback(input_file.close)
    resources.callback(output_file.close)
    prepared = PreparedCalculation(
        parameters, input_file, None, output_file, str(tmp_path),
        0, resources, None,
    )
    return prepared.create_run(
        result_context=SimpleNamespace(directory=str(tmp_path)),
        profile=SPRKKRProfile(mpi=False) if profile is None else profile,
        project=project, execution_manager=manager,
        metadata=metadata,
    )


def _project_record(parameters, tmp_path, monkeypatch):
    _use_python_as_test_executable(monkeypatch)
    manager, project = _manager(tmp_path)
    runner = _runner(parameters, tmp_path, manager, project)
    assert runner.id
    runner.run()
    return manager.store.get(runner.id)


def test_project_persists_task_and_dataset(tmp_path, monkeypatch):
    parameters = _parameters(monkeypatch)
    record = _project_record(parameters, tmp_path, monkeypatch)
    assert record.metadata["ase2sprkkr"]["task"] == parameters.task_name
    assert record.metadata["ase2sprkkr"]["input_definition"] == parameters.definition_name.upper()
    assert record.metadata["ase2sprkkr"]["dataset"] == "sample"
    assert record.metadata["ase2sprkkr"]["profile"] is None
    assert record.state == RunState.FINISHED
    assert record.project_id is not None


def test_project_preserves_native_task_identity(tmp_path, monkeypatch):
    parameters = _parameters(monkeypatch, "ARPES")
    parameters.change_task("SPLEED")
    record = _project_record(parameters, tmp_path, monkeypatch)
    assert record.metadata["ase2sprkkr"]["task"] == "SPLEED"


def test_distinct_task_identity_with_shared_schema(tmp_path, monkeypatch):
    parameters = _parameters(monkeypatch, "BSFEK")
    record = _project_record(parameters, tmp_path, monkeypatch)
    assert parameters.TASK.TASK() == "BSF"
    assert record.metadata["ase2sprkkr"]["task"] == "BSFEK"
    assert record.metadata["ase2sprkkr"]["input_definition"] == "BSF"


def test_explicit_manager_and_project_are_persistence_authority(tmp_path, monkeypatch):
    parameters = _parameters(monkeypatch)
    _use_python_as_test_executable(monkeypatch)
    manager, project = _manager(tmp_path)
    runner = _runner(parameters, tmp_path, manager, project)
    runner.run()
    assert manager.store.get(runner.id).project_id == project.id


def test_calculator_forwards_persistence_settings(tmp_path, monkeypatch):
    manager, project = _manager(tmp_path)
    client = object()
    calculator = SPRKKR(directory=tmp_path, executor=client, project=project, execution_manager=manager)
    captured = {}

    class Prepared:
        def create_run(self, **kwargs):
            captured.update(kwargs)
            return object()

    monkeypatch.setattr(calculator, "prepare", lambda **kwargs: Prepared())
    calculator.create_run()
    assert captured["project"] is project
    assert captured["execution_manager"] is manager
    assert captured["executor"] is client


def test_explicit_run_profile_selects_client_over_calculator_client(tmp_path, monkeypatch):
    calculator_client = object()
    selected_client = object()
    profile = SPRKKRProfile(executor="ssh", host="cluster")
    calculator = SPRKKR(directory=tmp_path, executor=calculator_client)
    captured = {}

    class Prepared:
        def create_run(self, **kwargs):
            captured.update(kwargs)
            return object()

    monkeypatch.setattr(calculator, "prepare", lambda **kwargs: Prepared())
    calculator.create_run(profile=profile)
    assert captured["profile"] is profile
    assert captured["executor"] is None

    monkeypatch.setattr(calculation_module, "executor_from_profile", lambda selected: selected_client)
    assert calculation_module.executor_from_profile(profile) is selected_client


def test_project_persists_selected_profile_provenance(tmp_path, monkeypatch):
    parameters = _parameters(monkeypatch)
    _use_python_as_test_executable(monkeypatch)
    manager, project = _manager(tmp_path)
    runner = _runner(
        parameters, tmp_path, manager, project,
        profile=SPRKKRProfile(name="cluster", mpi=False),
    )
    runner.run()

    record = manager.store.get(runner.id)
    assert record.metadata["ase2sprkkr"]["profile"] == "cluster"
    assert record.metadata["ase2sprkkr"]["task"] == "DOS"


def test_project_persists_application_run_metadata(tmp_path, monkeypatch):
    parameters = _parameters(monkeypatch)
    _use_python_as_test_executable(monkeypatch)
    manager, project = _manager(tmp_path)
    data = {"guy4ase": {"profile_name": "cluster"}}
    runner = _runner(parameters, tmp_path, manager, project, metadata=data)
    runner.run()

    record = manager.store.get(runner.id)
    assert record.metadata["guy4ase"] == {"profile_name": "cluster"}
    assert record.metadata["ase2sprkkr"]["task"] == "DOS"
    assert data == {"guy4ase": {"profile_name": "cluster"}}


def test_project_rejects_overriding_core_run_metadata(tmp_path, monkeypatch):
    parameters = _parameters(monkeypatch)
    _use_python_as_test_executable(monkeypatch)
    manager, project = _manager(tmp_path)
    with pytest.raises(ValueError, match="reserved"):
        _runner(parameters, tmp_path, manager, project, metadata={"ase2sprkkr": {}})
