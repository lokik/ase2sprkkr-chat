"""Public definition API contracts."""

import numpy as np
import pytest

from ...common.configuration_expressions import Value, Equal, Greater, GreaterEqual, First, If, In, Contains, IsSet
from ...common.dangerous_values import DangerousValue
from ...common.grammar_types import Integer, Keyword, SetOf
from ...common.warnings import DataValidityError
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
    assert Value("TASK.NK", default=False)(p) is None
    assert not Equal("TASK.NK", 4)(p)
    assert not Greater("TASK.NK", 2)(p)
    assert not GreaterEqual(2, "TASK.NK")(p)
    for path in ("CONTROL.RDTAU", "TASK.MISSING"):
        assert Value(path, default=False)(p) is False
        assert Value(path)(p) is None
        assert First(path, fallback=9)(p) == 9
        assert not Equal(path, 2)(p)
        assert Equal(path, None)(p)
        assert not Greater(path, 2)(p)
        assert not GreaterEqual(2, path)(p)
        with pytest.raises(KeyError):
            Value(path, default=...)(p)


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


def test_in_predicate():
    p = InputParametersDefinition("example", [
        Section("CONTROL", [V("TEST", int, is_optional=True)])
    ]).create_object()
    predicate = In("CONTROL.TEST", (2, 3))
    assert not In("CONTROL.MISSING", (None, 2))(p)
    assert not In("MISSING.TEST", (2, 3))(p)
    assert not In("CONTROL.TEST", (None, 2))(p)
    for value, expected in ((None, False), (1, False), (2, True), (3, True),
                            (DangerousValue(2, validate=False), False)):
        p.CONTROL.TEST.set(value)
        assert predicate(p) is expected
    assert In(Value("CONTROL.TEST", allow_dangerous=True), {2, 3})(p)
    assert In(lambda _: 3, lambda _: (2, 3))(p)


def test_contains_predicate():
    p = InputParametersDefinition("example", [
        Section("TASK", [V("GRID", SetOf(Keyword("3", "5")), is_optional=True)])
    ]).create_object()
    predicate = Contains("TASK.GRID", "3")
    for value, expected in ((None, False), ([], False), (["5"], False),
                            (["5", "3"], True)):
        p.TASK.GRID.set(value)
        assert predicate(p) is expected
    assert not Contains("TASK.MISSING", "3")(p)


def test_is_set_predicate():
    p = InputParametersDefinition("example", [
        Section("TASK", [V("N", int, 0), V("OPTIONAL", int, is_optional=True)])
    ]).create_object()
    for explicit in (False, True):
        for path in ("TASK.OPTIONAL", "TASK.MISSING", "MISSING.N"):
            assert not IsSet(path, explicit=explicit)(p)
        predicate = IsSet("TASK.N", explicit=explicit)
        assert predicate(p) is not explicit
        p.TASK.N.set(0)
        assert predicate(p)
        p.TASK.N.set(DangerousValue(2, validate=False))
        assert not predicate(p)
        assert IsSet("TASK.N", explicit=explicit, allow_dangerous=True)(p)
        p.TASK.N.clear()
        assert predicate(p) is not explicit


def test_expression_descriptions():
    predicate = IsSet("ENERGY.EMIN", explicit=True)
    assert predicate.__doc__ == "ENERGY.EMIN is explicitly set"
    assert Value("ENERGY.EMIN").__doc__ == "ENERGY.EMIN"
    assert If(predicate, None, -0.2).__doc__ == "-0.2 (unless ENERGY.EMIN is explicitly set)"
    assert If(predicate, None, None).__doc__ is None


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


def test_fixed_value_assignment_during_definition_construction():
    definition = V("N", SetOf(int), [2], is_required=True)
    definition.fixed_value = 1
    editable = definition.copy()
    editable.fixed_value = None
    computed = definition.copy()
    computed.fixed_value = Value("TASK.M")

    option = definition.create_object()
    assert option().tolist() == [1]
    with pytest.raises((DataValidityError, ValueError)):
        option.set([2])

    option = editable.create_object()
    option.set([2])
    assert option().tolist() == [2]

    p = InputParametersDefinition("example", [
        Section("TASK", [V("M", int, 5), computed]),
    ]).create_object()
    p.TASK.M.set(7)
    assert p.TASK.N().tolist() == [7]
