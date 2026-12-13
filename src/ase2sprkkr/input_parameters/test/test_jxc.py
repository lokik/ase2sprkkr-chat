from types import SimpleNamespace

import pytest
from ase2sprkkr.common.warnings import DataValidityError
from ase2sprkkr.input_parameters.input_parameters import InputParameters
from ._pytest_helpers import native_parameters


@pytest.mark.parametrize("task,shells", [("JXC", 2), ("DMI", 0), ("BSDOSIJ", 2)])
def test_cluster_options(tmp_path, task, shells):
    p = native_parameters(task)
    if task != "BSDOSIJ":
        p.TASK.EXCLUDE = ["Cu"]
        p.validate("save")
        p.TASK.EXCLUDE.clear()
    p.TASK.set({"NSHLCLU": shells, "SELECT": ["Fe", "Co"], "QREPONLY": True})
    path = tmp_path / "selected.in"
    p.save_to_file(path, atoms=False)
    q = InputParameters.from_file(path)
    assert q.TASK.SELECT().tolist() == ["Fe", "Co"] and q.TASK.QREPONLY()
    assert q.TASK.NSHLCLU() == shells
    if task != "BSDOSIJ":
        assert f"NSHLCLU={shells}" in q.to_string() and "QREPONLY" in q.to_string()
    if task == "JXC":
        p.TASK.EXCLUDE = ["Ni"]
        with pytest.raises(DataValidityError, match="mutually exclusive") as exc:
            p.validate("save")
        assert exc.value.paths == (("TASK", "SELECT"), ("TASK", "EXCLUDE"))


def test_copied_definition_initializes_from_result():
    definition = InputParameters.definition("JXC").copy()
    parameters = definition.create_object()
    result = SimpleNamespace(last_iteration=SimpleNamespace(energy=SimpleNamespace(EMIN=lambda: -0.35)))
    definition.initialize_from_result(parameters, result)
    assert parameters.ENERGY.EMIN() == -0.35
