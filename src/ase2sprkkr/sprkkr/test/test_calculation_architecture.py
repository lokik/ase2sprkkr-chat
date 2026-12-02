import inspect
import os
from pathlib import Path

from ase.build import bulk
import pytest

from kkrunner.client import ExecutionClient
from ...input_parameters.input_parameters import InputParameters
from ...input_parameters.task_definition import TaskDefinition
from ...potentials.potentials import Potential
from .. import _preparation as preparation
from .. import calculation
from ..calculator import SPRKKR
from ..profile import SPRKKRProfile


@pytest.fixture(scope="module")
def fe_bulk():
    # Construct the same lattice once; each calculator receives its own copy.
    return bulk("Fe")


def test_input_parameters_do_not_own_execution():
    for name in (
        "run_process",
        "calculate",
        "executable",
        "mpi_supported",
        "is_mpi",
        "resolve_executable_suffix",
    ):
        assert not hasattr(InputParameters, name)

    task = InputParameters.create("SCF").task_definition_required()
    assert task.executable
    assert task.mpi


def test_preparation_is_independent_of_execution_profile():
    parameters = inspect.signature(calculation.PreparedCalculation.prepare).parameters
    assert "profile" not in parameters
    assert "executor" not in parameters
    assert "persistent" not in parameters
    assert callable(calculation.PreparedCalculation.create_run)


def test_calculator_exposes_preparation_as_public_boundary():
    assert callable(SPRKKR.prepare)
    assert not hasattr(SPRKKR, "_prepare_calculation")
    assert "return_run" not in inspect.signature(SPRKKR.calculate).parameters


def test_unstarted_run_borrows_temporary_calculation_directory(fe_bulk):
    calculator = SPRKKR(
        atoms=fe_bulk.copy(),
        profile=SPRKKRProfile(mpi=False),
        empty_spheres=False,
    )

    plan = calculator.plan(directory=False, empty_spheres=False)
    runner = plan.create_run(profile=calculator.profile, executor=ExecutionClient())
    directory = runner.spec.directory

    assert os.path.isdir(directory)
    runner.close()
    assert os.path.isdir(directory)

    plan.close()
    assert not os.path.exists(directory)


def test_temporary_paths_are_planned_without_opening_files(tmp_path, fe_bulk):
    calculator = SPRKKR(
        atoms=fe_bulk.copy(),
        directory=tmp_path,
        profile=SPRKKRProfile(mpi=False),
        empty_spheres=False,
    )

    plan = calculator.plan(input_file=False, potential_file=False, output_file=False)
    runner = plan.create_run(profile=calculator.profile, executor=ExecutionClient())
    input_name, potential_name = plan.input_file, plan.potential_file

    assert not Path(input_name).exists()
    assert not Path(potential_name).exists()
    runner.close()
    plan.close()
    assert not Path(input_name).exists()
    assert not Path(potential_name).exists()


def test_preparation_snapshots_input_parameters(tmp_path, fe_bulk):
    calculator = SPRKKR(
        atoms=fe_bulk.copy(),
        directory=tmp_path,
        profile=SPRKKRProfile(mpi=False),
        empty_spheres=False,
    )
    defaults = calculator.input_parameters
    original_potfil = defaults.CONTROL.POTFIL.result

    prepared = calculator.prepare(
        output_file=False,
        allow_temporary_files=True,
    )

    try:
        assert prepared.input_parameters is not defaults
        assert prepared.input_parameters.CONTROL.POTFIL.result
        assert defaults.CONTROL.POTFIL.result == original_potfil

        prepared_ne = prepared.input_parameters.ENERGY.NE()
        defaults.ENERGY.NE = prepared_ne + 1
        assert prepared.input_parameters.ENERGY.NE() == prepared_ne
    finally:
        prepared.close()


def test_task_survives_preparation_snapshot(tmp_path, fe_bulk):
    parameters = InputParameters.create("ARPES")
    parameters.change_task("SPLEED")
    calculator = SPRKKR(
        atoms=fe_bulk.copy(),
        directory=tmp_path,
        profile=SPRKKRProfile(mpi=False),
        empty_spheres=False,
    )

    prepared = calculator.prepare(
        input_parameters=parameters,
        output_file=False,
        allow_temporary_files=True,
    )

    try:
        assert prepared.input_parameters.requested_task_name == "SPLEED"
        assert prepared.input_parameters.task_name == "SPLEED"
        assert prepared.input_parameters.task_definition.name == "SPLEED"
        assert not hasattr(prepared.input_parameters, "execution_task_name")
    finally:
        prepared.close()


def test_preparation_requires_task_definition(monkeypatch, tmp_path, fe_bulk):
    calculator = SPRKKR(
        atoms=fe_bulk.copy(),
        directory=tmp_path,
        profile=SPRKKRProfile(mpi=False),
        empty_spheres=False,
    )

    def detached(self):
        raise RuntimeError("detached parameters cannot be prepared")

    monkeypatch.setattr(InputParameters, "task_definition_required", detached)

    with pytest.raises(RuntimeError, match="detached parameters cannot be prepared"):
        calculator.prepare(output_file=False, allow_temporary_files=True)


def test_prepared_calculation_constructs_its_runner(tmp_path, fe_bulk):
    calculator = SPRKKR(
        atoms=fe_bulk.copy(),
        directory=tmp_path,
        profile=SPRKKRProfile(mpi=False),
        empty_spheres=False,
    )
    prepared = calculator.prepare(output_file=False)

    task = prepared.input_parameters.task_definition_required()
    runner = prepared.create_run(
        result_context=calculator,
        profile=calculator.profile,
        executor=ExecutionClient(),
    )

    assert runner.spec.directory == str(tmp_path)
    assert os.fspath(runner.spec.input_file) == prepared.input_file.name
    assert runner.spec.argv == (task.executable,)

    runner.close()
    assert not prepared.closed
    prepared.close()
    assert prepared.closed


def test_failed_potential_serialization_preserves_primary_error_and_cleans_files(
    monkeypatch, tmp_path, fe_bulk
):
    calculator = SPRKKR(
        atoms=fe_bulk.copy(),
        directory=tmp_path,
        profile=SPRKKRProfile(mpi=False),
        empty_spheres=False,
    )
    opened = []
    real_open_file = preparation.open_file

    def tracked_open_file(*args, **kwargs):
        file = real_open_file(*args, **kwargs)
        opened.append(file)
        return file

    def fail_save(self, file, atoms=None, **kwargs):
        raise RuntimeError("potential serialization failed")

    monkeypatch.setattr(preparation, "open_file", tracked_open_file)
    monkeypatch.setattr(Potential, "save_to_file", fail_save)

    with pytest.raises(RuntimeError, match="potential serialization failed"):
        calculator.save_input()

    assert len(opened) == 2
    assert all(file.closed for file in opened)


def test_failed_preparation_cleans_temporary_artifacts_even_if_close_fails(
    monkeypatch, fe_bulk
):
    calculator = SPRKKR(atoms=fe_bulk.copy(), empty_spheres=False, mpi=False)
    opened = []
    real_open_file = preparation.open_file
    real_close = preparation.TemporaryNamedFile.close

    def tracked_open_file(*args, **kwargs):
        file = real_open_file(*args, **kwargs)
        opened.append(file)
        return file

    def fail_save(self, file, atoms=None, **kwargs):
        raise RuntimeError("potential serialization failed")

    def fail_close(self):
        real_close(self)
        raise RuntimeError("cleanup failed")

    monkeypatch.setattr(preparation, "open_file", tracked_open_file)
    monkeypatch.setattr(preparation.TemporaryNamedFile, "close", fail_close)
    monkeypatch.setattr(Potential, "save_to_file", fail_save)

    with pytest.raises(RuntimeError, match="potential serialization failed"):
        calculator.prepare(directory=False, input_file=False, potential_file=False)

    assert len(opened) == 2
    assert all(file.closed for file in opened)
    assert all(not Path(file.name).exists() for file in opened)
    assert not Path(opened[0].name).parent.exists()


def test_reader_file_not_found_is_not_relabelled_as_missing_executable(
    monkeypatch, tmp_path, fe_bulk
):
    calculator = SPRKKR(
        atoms=fe_bulk.copy(),
        directory=tmp_path,
        profile=SPRKKRProfile(mpi=False),
        empty_spheres=False,
    )
    prepared = calculator.prepare(
        allow_temporary_files=True,
        output_file=False,
        empty_spheres=False,
    )

    def missing_reader(self, *args, **kwargs):
        raise FileNotFoundError("reader dependency missing")

    monkeypatch.setattr(TaskDefinition, "output_reader", missing_reader)

    with pytest.raises(FileNotFoundError, match="reader dependency missing"):
        prepared.create_run(
            result_context=calculator,
            profile=calculator.profile,
            executor=ExecutionClient(),
        )

    assert not prepared.closed
    prepared.close()
    assert prepared.input_file.closed


def test_tracked_run_rejects_directory_deleted_on_client_exit(tmp_path, fe_bulk):
    from kkrunner.projects import ProjectRepository
    from kkrunner import RunManager
    projects = ProjectRepository(tmp_path / 'projects')
    project = projects.create('Persistent')
    manager = RunManager(project_repository=projects)
    calculator = SPRKKR(atoms=fe_bulk.copy(), mpi=False, empty_spheres=False)
    prepared = calculator.prepare(directory=False)
    directory = Path(prepared.directory)
    with pytest.raises(ValueError, match='persistent calculation directory'):
        prepared.create_run(profile=SPRKKRProfile(mpi=False), executor=ExecutionClient(), project=project, execution_manager=manager)
    assert not prepared.closed
    prepared.close()
    assert not directory.exists()


def test_tracked_run_rejects_temporary_stderr(tmp_path, fe_bulk):
    from kkrunner.projects import ProjectRepository
    from kkrunner import RunManager
    projects = ProjectRepository(tmp_path / 'projects')
    project = projects.create('Persistent')
    manager = RunManager(project_repository=projects)
    calculator = SPRKKR(atoms=fe_bulk.copy(), mpi=False, empty_spheres=False)
    prepared = calculator.prepare(directory=tmp_path)
    with pytest.raises(ValueError, match='persistent stderr'):
        prepared.create_run(profile=SPRKKRProfile(mpi=False), executor=ExecutionClient(),
                            project=project, execution_manager=manager, error_file=False)
    assert not prepared.closed
    prepared.close()


def test_untracked_clear_cache_keeps_temporary_directory(fe_bulk):
    calculator = SPRKKR(
        atoms=fe_bulk.copy(), profile=SPRKKRProfile(mpi=False), empty_spheres=False,
    )
    plan = calculator.plan(directory=False, clear_cache=True)
    runner = plan.create_run(profile=calculator.profile, executor=ExecutionClient())
    directory = Path(runner.spec.directory)
    try:
        assert directory.is_dir()
        runner.close()
        assert directory.is_dir()
    finally:
        plan.close()
    assert not directory.exists()


def test_temporary_preparation_handles_are_closed_before_result_owns_paths(fe_bulk):
    from ...outputs.task_result import TaskResult

    calculator = SPRKKR(atoms=fe_bulk.copy(), mpi=False, empty_spheres=False)
    prepared = calculator.prepare(directory=False, input_file=False, potential_file=False)
    directory = Path(prepared.directory)
    input_path = Path(prepared.input_file.name)
    workspace = prepared.release_execution_files()
    assert prepared.closed
    assert prepared.input_file.closed
    assert input_path.is_file()
    result = TaskResult(prepared.input_parameters, calculator, directory)
    result._own_workspace(workspace)
    assert input_path.is_file()
    result.close()
    result.close()
    assert not directory.exists()


def test_unclaimed_workspace_preserves_paths_for_uncertain_execution(fe_bulk):
    calculator = SPRKKR(atoms=fe_bulk.copy(), mpi=False, empty_spheres=False)
    prepared = calculator.prepare(directory=False, input_file=False)
    directory = Path(prepared.directory)
    input_path = Path(prepared.input_file.name)
    workspace = prepared.release_execution_files()
    try:
        # ExitStack does not implicitly clean up on loss of the client.
        assert prepared.closed and input_path.is_file()
        assert directory.is_dir()
    finally:
        workspace.close()


def test_persistent_preparation_needs_no_temporary_workspace(tmp_path, fe_bulk):
    calculator = SPRKKR(atoms=fe_bulk.copy(), directory=tmp_path, mpi=False, empty_spheres=False)
    prepared = calculator.prepare()
    input_path = Path(prepared.input_file.name)
    assert prepared.release_execution_files() is None
    assert prepared.closed and prepared.input_file.closed
    assert input_path.is_file()


def test_parsed_result_keeps_temporary_workspace_after_run_close(monkeypatch, fe_bulk):
    import sys
    from types import SimpleNamespace
    from kkrunner import ExecutionSpec, RunFileState
    from ...outputs.task_result import TaskResult

    def execution(self, executable, input_file, output_file, directory, **kwargs):
        return ExecutionSpec(
            (sys.executable, "-c", "print('result')"),
            directory=directory, input_file=input_file, output_file=output_file,
            error_file=kwargs["error_file"], input_files=kwargs["input_files"],
        )

    def reader(self, *, input_parameters, calculator, directory, **kwargs):
        return SimpleNamespace(read_from_file=lambda output, error, **kw: TaskResult(
            input_parameters, calculator, directory, output_file=output,
            input_file=kw["input_file"],
        ))

    monkeypatch.setattr(SPRKKRProfile, "create_execution", execution)
    monkeypatch.setattr(TaskDefinition, "output_reader", reader)
    calculator = SPRKKR(atoms=fe_bulk.copy(), mpi=False, empty_spheres=False)
    runner = calculator.create_run(directory=False, executor=ExecutionClient())
    directory = Path(runner.spec.directory)
    try:
        result = runner.run()
        assert runner.record.file_state is RunFileState.POSTPROCESSED
        runner.close()
        assert Path(result.path_to("output")).read_text().strip() == "result"
        result.close()
        assert not directory.exists()
    finally:
        if directory.exists():
            import shutil
            shutil.rmtree(directory)
