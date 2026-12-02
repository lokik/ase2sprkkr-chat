from io import StringIO
from pathlib import Path

import pyparsing as pp
import pytest

from ...common.warnings import DataValidityError
from ..input_parameters import InputParameters
from ..input_parameters_definitions import InputParametersDefinition
from ..task_definition import TaskMismatchError, TaskRegistry


EXAMPLES = Path(__file__).parent.parent / "examples"


def test_task_name_is_schema_derived_without_task_registry_lookup(monkeypatch):
    scf = InputParameters.create("SCF")
    bsf = InputParameters.create("BSFEK")

    def must_not_resolve(_self, _name):
        raise AssertionError("task_name must not resolve TaskDefinition")

    monkeypatch.setattr(TaskRegistry, "__getitem__", must_not_resolve)

    assert scf._definition.task_definition_name(scf) == "SCF"
    assert scf.task_name == "SCF"
    assert bsf.task_name == "BSFEK"


def test_read_for_task_uses_definition_reader_without_expected_task_context(monkeypatch):
    registry = InputParameters.input_parameters_registry
    task = InputParameters.task_registry["BSFEK"]
    definition = registry["BSF"]
    parameters = InputParameters.create("BSFEK")
    parameters.ENERGY.NE = [200]
    parameters._requested_task_name = None
    calls = []

    def read_from_file(file, *, allow_dangerous=False, **kwargs):
        calls.append((file, allow_dangerous, kwargs))
        return parameters

    monkeypatch.setattr(definition, "read_from_file", read_from_file)

    out = registry.read_for_task(
        task,
        "historical.inp",
        input_definition=definition,
        allow_dangerous=True,
    )

    assert out is parameters
    assert calls == [
        (
            "historical.inp",
            True,
            {"allow_incomplete": False},
        )
    ]
    assert out.requested_task_name == "BSFEK"


def test_read_for_task_accepts_explicit_unregistered_schema(monkeypatch):
    registry = InputParameters.input_parameters_registry
    task = InputParameters.task_registry["SCF"]
    definition = InputParametersDefinition("experimental", [])
    parameters = InputParameters.create("SCF")

    monkeypatch.setattr(
        definition,
        "read_from_file",
        lambda _file, **_kwargs: parameters,
    )

    assert (
        registry.read_for_task(
            task,
            "experimental.inp",
            input_definition=definition,
        )
        is parameters
    )


@pytest.mark.parametrize("requested, filename, actual", [
    ("SPLEED", "arpes.in", "ARPES"),
    ("BSFKK", "bsf.inp", "BSFEK"),
    ("SCF", "scf.in", "SCF"),
    ("ARPES", "arpes.in", "ARPES"),
    ("BSFEK", "bsf.inp", "BSFEK"),
])
@pytest.mark.filterwarnings("ignore:^Set finite positive incident EMINEV:ase2sprkkr.common.warnings.DataValidityError")
@pytest.mark.filterwarnings("ignore:^This SPLEED definition uses fixed finite incidence angles:ase2sprkkr.common.warnings.DataValidityError")
@pytest.mark.filterwarnings("ignore:^Fixed-angle SPLEED requires NT=NP=1:ase2sprkkr.common.warnings.DataValidityError")
@pytest.mark.filterwarnings("ignore:^This dedicated definition requires TASK SPLEED:ase2sprkkr.common.warnings.DataValidityError")
def test_read_for_task_checks_native_identity(requested, filename, actual):
    registry = InputParameters.input_parameters_registry
    task = InputParameters.task_registry[requested]
    if requested != actual:
        with pytest.raises(TaskMismatchError, match=rf"read for task '{requested}'.*task '{actual}'"):
            registry.read_for_task(task, EXAMPLES / filename)
    else:
        parameters = registry.read_for_task(task, EXAMPLES / filename)
        assert parameters.task_name == parameters.task_definition.name == parameters.requested_task_name == requested


def test_expected_task_does_not_supply_missing_bsf_mode():
    text = (EXAMPLES / "bsf.inp").read_text().replace("\tNE={200}\n", "", 1)
    registry = InputParameters.input_parameters_registry
    task = InputParameters.task_registry["BSFEK"]

    with pytest.raises((pp.ParseBaseException, DataValidityError, TaskMismatchError)):
        registry.read_for_task(task, StringIO(text))
