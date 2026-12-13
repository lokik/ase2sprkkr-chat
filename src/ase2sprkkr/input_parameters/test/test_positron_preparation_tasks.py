"""Native input discovery for positron preparation and lifetime."""
import pickle

import pytest

from ..input_parameters import InputParameters


@pytest.mark.parametrize("task,grid,ne,posvc", [
    ("POSANIPREP", 0, 1, "DR"),
    ("POSANITAU", 5, 30, "IPM"),
])
def test_defaults_and_discovery(task, grid, ne, posvc, tmp_path):
    p = InputParameters.create(task)
    p.CONTROL.POTFIL = "Fe.pot"
    p.ENERGY.EMIN = -.1
    if task == "POSANITAU":
        p.ENERGY.EMAX = .2
    assert p.TASK.POSVC() == "BM"
    text = p.to_string(validate=True)
    assert f"GRID={{{grid}}}" in text and f"NE={{{ne}}}" in text
    assert "POSVC=BM" in text and "EMIN=-0.1" in text
    assert ("EMAX=0.2" in text) == (task == "POSANITAU")
    assert "SPLITSS" not in text

    p.TASK.POSVC = posvc
    p.CONTROL.NONMAG = True
    text = p.to_string(validate=True)
    filename = tmp_path / "prep.in"
    filename.write_text(text)
    q = InputParameters.from_file(filename)
    assert q.task_name == task
    assert not q.task_definition.mpi
    assert q.TASK.POSVC() == posvc and q.CONTROL.NONMAG()
    assert pickle.loads(pickle.dumps(q)).to_string() == text
