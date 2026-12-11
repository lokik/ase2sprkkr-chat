"""Public definition API contracts."""

from ...common.configuration_expressions import Value, Equal, Greater, First, If
from ...common.grammar_types import SetOf
from ..input_parameters_definitions import (
    InputParametersDefinition, InputValueDefinition as V, InputSectionDefinition as Section,
)


def test_definition_callbacks_and_member_names():
    parameters = InputParametersDefinition("example", [
        Section("TASK", [V("NK", SetOf(int), [8])]),
        Section("ITEM", [
            V("root", int, lambda option: option._root.TASK.NK()[0]),
            V("parent", int, lambda option: option._parent.root()),
            V("ACTIVE", 1, condition=Greater(First("TASK.NK"), 1)),
            V("MODE", str, If(Equal(First("TASK.NK"), 8), "plane", "line")),
            V("POINTS", SetOf(int), Value("TASK.NK")),
        ]),
    ]).create_object()
    row = parameters.ITEM
    assert row.root() == row.parent() == 8
    assert row.ACTIVE.is_allowed() and row.MODE() == "plane"
    assert list(row.POINTS()) == [8]

    parameters.TASK.NK.set([1])
    assert row.root() == row.parent() == 1
    assert not row["ACTIVE"].is_allowed() and row.MODE() == "line"
    assert list(row.POINTS()) == [1]

    row.root = 5
    assert row.root() == row.parent() == 5
    assert row._root is parameters and row._parent is parameters
