"""Project-only persistence and per-run execution selection contracts."""
from kkrunner import RunManager, RunStore
from kkrunner.projects import ProjectRepository

from ase2sprkkr.sprkkr.calculator import SPRKKR
from ase2sprkkr.sprkkr.profile import SPRKKRProfile


def _manager(tmp_path):
    return RunManager(project_repository=ProjectRepository(tmp_path / 'projects', run_store=RunStore(tmp_path / 'runs')))


def test_calculator_forwards_default_project_and_executor(tmp_path, monkeypatch):
    manager = _manager(tmp_path)
    project = manager.project_repository.create('Calculation project')
    executor = object()
    calculator = SPRKKR(directory=tmp_path, executor=executor, project=project, execution_manager=manager)
    captured = {}

    class Prepared:

        def create_run(self, **kwargs):
            captured.update(kwargs)
            return object()
    monkeypatch.setattr(calculator, 'prepare', lambda **kwargs: Prepared())
    calculator.create_run()
    assert captured['project'] is project
    assert captured['execution_manager'] is manager
    assert captured['executor'] is executor


def test_run_level_profile_overrides_calculator_executor(tmp_path, monkeypatch):
    executor = object()
    calculator = SPRKKR(directory=tmp_path, executor=executor)
    captured = {}

    class Prepared:

        def create_run(self, **kwargs):
            captured.update(kwargs)
            return object()
    monkeypatch.setattr(calculator, 'prepare', lambda **kwargs: Prepared())
    profile = SPRKKRProfile(executor='ssh', host='cluster')
    calculator.create_run(profile=profile)
    assert captured['executor'] is None
    assert captured['profile'] is profile
