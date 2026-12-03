from pathlib import Path

import pytest

from ase2sprkkr.potentials.potentials import Potential
from ase2sprkkr.sprkkr.calculator import SPRKKR


def _converged_potential():
    path = Path(__file__).parents[2] / "potentials" / "examples" / "FePt.new.pot"
    return Potential.from_file(path)


@pytest.mark.parametrize("task,override,status,expected,restart", [
    ("SCF", None, "CONVERGED", "START", True),
    ("SCF", None, "START", "START", False),
    ("DOS", None, "START", "CONVERGED", False),
    ("SCF", "DOS", "START", "CONVERGED", False),
    ("DOS", None, "ITR-BULK", "ITR-BULK", False),
])
def test_scf_status_serialization_follows_effective_task(tmp_path, task, override, status, expected, restart):
    potential = _converged_potential()
    potential.atoms.sprkkr_scf["SCFSTATUS"] = status
    calculator = SPRKKR(potential=potential, directory=tmp_path, empty_spheres=False)
    if restart:
        with pytest.raises(ValueError, match="only valid for an SCF"):
            calculator.save_input(input_parameters="DOS", restart_scf=True)
        assert potential.atoms.sprkkr_scf["SCFSTATUS"] == status
    parameters, _, filename, _ = calculator.save_input(
        input_parameters=task, task=override, restart_scf=restart,
        input_file="task.inp", potential_file="task.pot", output_file=False,
    )
    assert parameters.task_name.upper() == (override or task)
    assert potential.atoms.sprkkr_scf["SCFSTATUS"] == status
    saved = Potential.from_file(filename)
    assert saved.SCF_INFO.SCFSTATUS() == expected
    if restart:
        for name in ("POTENTIAL", "CHARGE", "MOMENTS"):
            assert len(saved[name]) == len(potential[name])
