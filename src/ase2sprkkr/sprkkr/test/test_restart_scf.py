from pathlib import Path

import pytest

from ase2sprkkr.potentials.potentials import Potential
from ase2sprkkr.sprkkr.calculator import SPRKKR


def _converged_potential():
    path = Path(__file__).parents[2] / "potentials" / "examples" / "FePt.new.pot"
    return Potential.from_file(path)


def test_restart_scf_accepts_only_scf_and_preserves_canonical_potential(tmp_path):
    potential = _converged_potential()
    assert potential.SCF_INFO.SCFSTATUS() == "CONVERGED"

    # An invalid restart must not alter the potential before a valid one.
    with pytest.raises(ValueError, match="only valid for an SCF"):
        SPRKKR().save_input(
            potential=potential,
            input_parameters="DOS",
            directory=tmp_path,
            restart_scf=True,
            empty_spheres=False,
        )
    assert potential.SCF_INFO.SCFSTATUS() == "CONVERGED"

    _, _, potential_file, _ = SPRKKR().save_input(
        potential=potential,
        input_parameters="SCF",
        directory=tmp_path,
        restart_scf=True,
        empty_spheres=False,
    )

    assert potential.SCF_INFO.SCFSTATUS() == "CONVERGED"
    saved = Potential.from_file(potential_file)
    assert saved.SCF_INFO.SCFSTATUS() == "START"
    assert len(saved.POTENTIAL) == len(potential.POTENTIAL)
    assert len(saved.CHARGE) == len(potential.CHARGE)
    assert len(saved.MOMENTS) == len(potential.MOMENTS)


@pytest.mark.parametrize("task,override,status,expected", [
    ("SCF", None, "START", "START"),
    ("DOS", None, "START", "CONVERGED"),
    ("SCF", "DOS", "START", "CONVERGED"),
    ("DOS", None, "ITR-BULK", "ITR-BULK"),
])
def test_scf_status_serialization_follows_effective_task(tmp_path, task, override, status, expected):
    potential = _converged_potential()
    potential.SCF_INFO.SCFSTATUS = status
    parameters, _, filename, _ = SPRKKR().save_input(
        potential=potential, input_parameters=task, task=override,
        directory=tmp_path, input_file="task.inp", potential_file="task.pot",
        output_file=False, empty_spheres=False,
    )
    assert parameters.task_name.upper() == (override or task)
    assert potential.SCF_INFO.SCFSTATUS() == status
    assert Potential.from_file(filename).SCF_INFO.SCFSTATUS() == expected
