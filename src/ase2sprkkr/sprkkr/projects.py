"""SPR-KKR project storage policy, independent of KKRunner's defaults."""

from pathlib import Path

from platformdirs import user_state_dir

from kkrunner.projects import Project, ProjectRepository, ProjectRunManager
from kkrunner import RunManager, RunStore


def default_project_repository():
    """Keep existing user project definitions in the ASE2SPRKKR namespace."""
    return ProjectRepository(
        Path(user_state_dir("ase2sprkkr")) / "projects",
        run_store=RunStore(Path(user_state_dir("kkrunner")) / "projects_runs"),
    )


def project_execution_manager(project_repository=None, *, project=None):
    """Retain project definitions while keeping current run records separate.

    Old development RunRecord formats in the ASE2SPRKKR state directory are
    intentionally neither loaded nor migrated. Explicit repositories retain
    their own colocated run store, including isolated application/test stores.
    """
    projects = project_repository if project_repository is not None else default_project_repository()
    return ProjectRunManager(project_repository=projects, project=project)


def resolve_project_manager(project):
    """Interpret the calculator's project option using application storage policy."""
    if project is None or project is False:
        return None
    if isinstance(project, (Project, str)):
        return project_execution_manager(project=project)
    if isinstance(project, RunManager):
        if project.store is None:
            raise ValueError("An explicit RunManager requires a store")
        if isinstance(project, ProjectRunManager) and project.project_id is None:
            raise ValueError("ProjectRunManager must be bound to a project")
        return project
    raise TypeError("project must be a Project, project ID, or explicit RunManager")
