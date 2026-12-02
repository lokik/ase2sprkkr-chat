"""Project-only persistence and per-run execution selection contracts."""
from kkrunner import RunManager, RunStore
from kkrunner.projects import ProjectRepository

from ase2sprkkr.sprkkr.calculator import SPRKKR
from ase2sprkkr.sprkkr.profile import SPRKKRProfile


def _manager(tmp_path):
    return RunManager(project_repository=ProjectRepository(tmp_path / 'projects', run_store=RunStore(tmp_path / 'runs')))


def test_calculator_forwards_default_project_and_target(tmp_path, monkeypatch):
    manager = _manager(tmp_path)
    project = manager.project_repository.create('Calculation project')
    target = object()
    calculator = SPRKKR(directory=tmp_path, target=target, project=project, execution_manager=manager)
    captured = {}

    class Prepared:

        def create_run(self, **kwargs):
            captured.update(kwargs)
            return object()
    monkeypatch.setattr(calculator, 'plan', lambda **kwargs: Prepared())
    calculator.create_run()
    assert captured['project'] is project
    assert captured['execution_manager'] is manager
    assert captured['target'] is target


def test_run_level_profile_overrides_calculator_target(tmp_path, monkeypatch):
    target = object()
    calculator = SPRKKR(directory=tmp_path, target=target)
    captured = {}

    class Prepared:

        def create_run(self, **kwargs):
            captured.update(kwargs)
            return object()
    monkeypatch.setattr(calculator, 'plan', lambda **kwargs: Prepared())
    profile = SPRKKRProfile(executor='ssh', host='cluster')
    calculator.create_run(profile=profile)
    assert captured['target'] is None
    assert captured['profile'] is profile
