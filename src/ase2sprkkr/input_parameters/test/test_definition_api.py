"""Public definition API contracts."""

import numpy as np
import pytest

from ...common.configuration_expressions import Value, Equal, Greater, First, If
from ...common.dangerous_values import DangerousValue
from ...common.grammar_types import Integer, Keyword, SetOf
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


def test_first_falls_back_for_missing_empty_and_dangerous_values():
    p = InputParametersDefinition("example", [
        Section("TASK", [V("NK", SetOf(int), is_optional=True)])
    ]).create_object()
    first = First("TASK.NK", fallback=9)
    explicit = First(Value("TASK.NK"), fallback=9)
    for value in (None, [], DangerousValue(4, validate=False),
                  DangerousValue([4, 5], validate=False)):
        p.TASK.NK.set(value)
        assert first(p) == explicit(p) == 9
    assert Value("TASK.NK")(p) is None
    assert Value("TASK.NK", allow_dangerous=True)(p) == [4, 5]
    assert First(Value("TASK.NK", allow_dangerous=True))(p) == 4


def test_get_default_for_missing_member():
    p = InputParametersDefinition("example", [
        Section("TASK", [V("INPVER", 0), V("OPTIONAL", int, is_optional=True)])
    ]).create_object()
    assert p.get("TASK.INPVER", default=None) == 0
    assert p.get("TASK.OPTIONAL", default=1) is None
    for path in ("TASK.MISSING", "MISSING.INPVER"):
        assert p.get(path, default=None) is None
        assert p.get(path, default=1) == 1
        with pytest.raises(KeyError):
            p.get(path)


def test_definition_default_assignment_converts_without_changing_presence():
    keyword = V("MODE", Keyword("A", "B"), is_required=True)
    array = V("POINTS", SetOf(int), [1])
    presence = keyword.is_required, keyword.is_optional
    keyword.default_value = "b"
    array.default_value = [2, 3]
    assert keyword.default_value == "B"
    assert isinstance(array.default_value, np.ndarray)
    assert array.default_value.tolist() == [2, 3]
    assert (keyword.is_required, keyword.is_optional) == presence
    keyword.default_value = lambda option: "a"
    assert callable(keyword.default_value)
    assert keyword.get_value() == "A"
    keyword.default_value = None
    assert keyword.default_value is None
    assert (keyword.is_required, keyword.is_optional) == presence


def test_assigned_default_is_converted_only_once():
    definition = V("N", Integer(after_convert=lambda _, value: value + 1), 0)
    definition.default_value = 10
    assert definition.get_value() == 11
    assert definition.copy().get_value() == 11


def test_definition_info_can_be_modified_and_copied():
    definition = V("N", 1, info="Original")
    definition.set_info("Updated")
    assert definition.info(generic=False) == "Updated"
    assert definition.copy().info(generic=False) == "Updated"
    definition.set_info(None)
    assert definition.info(generic=False) == ""


def test_visible_result_default_is_converted_only_once():
    definition = V("N", Integer(after_convert=lambda _, value: value + 1), 0,
                   result_is_visible=True)
    definition.default_value = 10
    option = definition.create_object()
    assert option.default_value == 11
    assert definition.copy().create_object().default_value == 11
    option.result = 20
    assert option.default_value == 21
    option.clear_result()
    assert option.default_value == 11
    definition.default_value = lambda option: 30
    assert option.default_value == 31
