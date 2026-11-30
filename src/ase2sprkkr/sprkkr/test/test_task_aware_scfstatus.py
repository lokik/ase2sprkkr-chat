from pathlib import Path
from types import SimpleNamespace

import pytest

from ...potentials.potentials import Potential
from ..calculator import SPRKKR


EXAMPLES = Path(__file__).parents[2] / "potentials" / "examples"


def _save_status(tmp_path, *, input_parameters, status, task=None):
    potential = Potential.from_file(EXAMPLES / "FePt.new.pot")
    potential.SCF_INFO.SCFSTATUS = status
    calculator = SPRKKR()

    parameters, _, potential_file, _ = calculator.save_input(
        potential=potential,
        input_parameters=input_parameters,
        task=task,
        directory=tmp_path,
        input_file="task.inp",
        potential_file="task.pot",
        output_file=False,
        empty_spheres=False,
    )

    saved = Potential.from_file(potential_file)
    return (
        parameters.task_name.upper(),
        potential.SCF_INFO.SCFSTATUS(),
        saved.SCF_INFO.SCFSTATUS(),
    )


@pytest.mark.parametrize(
    ("input_parameters", "task", "status", "expected_task", "expected_status"),
    [
        ("SCF", None, "START", "SCF", "START"),
        ("DOS", None, "START", "DOS", "CONVERGED"),
        ("SCF", "DOS", "START", "DOS", "CONVERGED"),
        ("DOS", None, "ITR-BULK", "DOS", "ITR-BULK"),
    ],
)
def test_scf_status_serialization_follows_effective_task(
    tmp_path,
    input_parameters,
    task,
    status,
    expected_task,
    expected_status,
):
    actual_task, in_memory_status, saved_status = _save_status(
        tmp_path,
        input_parameters=input_parameters,
        task=task,
        status=status,
    )

    assert actual_task == expected_task
    assert in_memory_status == status
    assert saved_status == expected_status


def test_calculate_serializes_status_before_native_execution(tmp_path, monkeypatch):
    from dataclasses import replace
    import sys

    from kkrunner.client.file_session import FileSession
    from ...input_parameters.task_definition import TaskDefinition
    from ..profile import SPRKKRProfile

    potential = Potential.from_file(EXAMPLES / "FePt.new.pot")
    potential.SCF_INFO.SCFSTATUS = "START"
    result = SimpleNamespace(task_name="DOS")
    checked = []
    create_execution = SPRKKRProfile.create_execution
    prepare_submission = FileSession.prepare_submission_async

    def execution(profile, *args, **kwargs):
        spec = create_execution(profile, *args, **kwargs)
        assert not (tmp_path / "task.pot").exists()
        # A real local execution without requiring the SPR-KKR binary.
        return replace(spec, argv=(sys.executable, "-c", "print('executed')"))

    async def preflight(session, *args, **kwargs):
        assert Potential.from_file(tmp_path / "task.pot").SCF_INFO.SCFSTATUS() == "CONVERGED"
        checked.append(True)
        return await prepare_submission(session, *args, **kwargs)

    monkeypatch.setattr(SPRKKRProfile, "create_execution", execution)
    monkeypatch.setattr(FileSession, "prepare_submission_async", preflight)
    monkeypatch.setattr(TaskDefinition, "output_reader", lambda self, **kwargs:
                        SimpleNamespace(read_from_file=lambda *args, **kwargs: result))

    calculator = SPRKKR(directory=tmp_path, mpi=False, empty_spheres=False)
    returned = calculator.calculate(
        potential=potential,
        input_parameters="SCF",
        task="DOS",
        input_file="task.inp",
        potential_file="task.pot",
        output_file="task.out",
    )

    assert returned is result
    assert checked == [True]
    assert (tmp_path / "task.out").read_text().strip() == "executed"
    assert potential.SCF_INFO.SCFSTATUS() == "START"
    assert Potential.from_file(tmp_path / "task.pot").SCF_INFO.SCFSTATUS() == "CONVERGED"
