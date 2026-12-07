import numpy as np
import pytest

from ...common import grammar_types as gt
from ...common.backward_compatibility import ExceptionGroup
from ...common.configuration_transaction import (
    ConfigurationTransaction,
    PostChangeHookError,
)
from ...common.options import CustomOption
from ...common.generated_configuration_definitions import Length
from ...common.warnings import DataValidityError
from .. import input_parameters_definitions as cd

V = cd.InputValueDefinition


def test_transaction_converts_each_value_once():
    def increment(grammar_type, value):
        return value + grammar_type.step

    item_type = gt.Integer(after_convert=increment)
    item_type.step = 1
    defaults = []

    def default(_):
        defaults.append(None)
        return [0, [len(defaults), 2]]
    definition = cd.InputParametersDefinition.definition_from_dict({"CONTROL": [
        V("COUNT", Length("VALUE", "OTHER", default_values=([0, 0], 0)), is_optional=True, is_required=False),
        V("VALUE", gt.SetOf(item_type, length=2), is_repeated="NUMBERED"),
        V("OTHER", gt.SetOf(item_type)),
        V("SCALAR", item_type),
        V("PAIR", gt.Sequence(item_type, item_type, names=("first", "second"))),
        V("NESTED", gt.Sequence(item_type, gt.SetOf(item_type)), default_value=default, is_optional=True),
        V("SPARSE", item_type, is_repeated="DICT"),
    ]})
    text = "CONTROL COUNT=2 VALUE1={1,2} VALUE2={3,4} OTHER={5,6} SCALAR=1 PAIR=2 3 SPARSE2=7"
    parameters = definition.create_object()
    parameters.set(definition.parse(text), validation_reason="parse")
    section = parameters.CONTROL
    assert section.SCALAR() == 2
    np.testing.assert_equal(section.VALUE(), [[2, 3], [4, 5]])
    defaults.clear()
    section.NESTED[0] = 4
    np.testing.assert_equal(section.NESTED()[1], [2, 3])
    copied = parameters.copy(copy_values=True).CONTROL
    np.testing.assert_equal(copied.VALUE(), section.VALUE())
    copied.NESTED()[1][0] = 9
    np.testing.assert_equal(section.NESTED()[1], [2, 3])
    section.COUNT = 3
    np.testing.assert_equal(section.VALUE(), [[2, 3], [4, 5], [1, 1]])
    np.testing.assert_equal(section.OTHER(), [6, 7, 1])
    section.VALUE[0] = np.array([5, 6])
    np.testing.assert_equal(section.VALUE()[0], [6, 7])
    section.PAIR.first = 8
    assert section.PAIR() == (9, 4)
    with ConfigurationTransaction.use(section.PAIR, retain_invalid="all", report_invalid="ignore") as transaction:
        assert not section.PAIR.stage(transaction, "invalid", key=1)
    assert section.PAIR() == (9, 4)
    section.PAIR[1:] = [4]
    assert section.PAIR() == (9, 5)
    with pytest.raises(DataValidityError):
        section.PAIR[:] = [1]
    assert section.PAIR() == (9, 5)
    section.PAIR.set_dangerous("invalid")
    assert section.PAIR.as_dict(copy=True, only_changed="explicit") == "invalid"
    section.set(SCALAR=1, SPARSE={2: 8})
    assert section.SCALAR() == 2
    section.SPARSE[1] = 7
    assert section.SPARSE(all_values=True) == {1: 8, 2: 9}
    copied_type = item_type.copy()
    copied_type.step = 2
    assert copied_type.convert(1) == 3 and item_type.convert(1) == 2
    for argument in ("default_value", "fixed_value"):
        member = V("DEFAULT", item_type, **{argument: 1})
        assert member.copy().default_value == member.default_value == 2
        assert member.copy(**{argument: 5}).default_value == 6


def test_array_indexed_validation_uses_resulting_rows():
    row = gt.Array(int, length=2, condition=lambda v: int(sum(v)) <= 10)
    option = cd.InputParametersDefinition.definition_from_dict(
        {"CONTROL": [V("VALUES", gt.Array(row))]}
    ).create_object().CONTROL.VALUES
    option.set([[5, 5], [5, 5]])
    original = option()
    with pytest.raises(DataValidityError):
        option[:, 0] = [8, 2]
    np.testing.assert_equal(option(), [[5, 5], [5, 5]])
    option[:, 0] = [4, 2]
    assert option() is original
    np.testing.assert_equal(option(), [[4, 5], [2, 5]])


@pytest.mark.parametrize("structured", [False, True])
def test_table_and_numpy_array_indexed_assignment(structured):
    table = gt.Table({"X": gt.Integer(after_convert=lambda _, value: value + 1),
                      "Y": gt.Unsigned()}, named_result=structured)
    section = cd.InputParametersDefinition.definition_from_dict({"CONTROL": [
        V("TABLE", table, is_optional=True),
        V("RAW", gt.NumpyArray(int, shape=(2, 2)), is_optional=True),
    ]}).create_object().CONTROL
    with pytest.raises(DataValidityError, match="unset value"):
        section.TABLE[0] = (1, 2)
    section.set(TABLE=[(1, 2), (3, 4)], RAW=[[1, 2], [3, 4]])
    option = section.TABLE
    original = option()
    option[0] = (5, 6)
    assert option[0, "X"] == option[0, 0] == 6
    option[:, "X" if structured else 0] = [7, 9]
    expected = table.assemble([(8, 6), (10, 4)])
    np.testing.assert_equal(option(), expected)
    assert option() is original
    for key, invalid in ((slice(None), [(1, 2), (3, -1)]), (slice(None), [(1, 2)]),
                         ((0, 0), 2**100)):
        with pytest.raises(DataValidityError):
            option[key] = invalid
        np.testing.assert_equal(option(), expected)
    with pytest.warns(DataValidityError), ConfigurationTransaction.use(
            option, retain_invalid="typed", report_invalid="warn") as transaction:
        assert option.stage(transaction, -1, key=(0, 1))
    assert option[0, 1] == -1
    option[0, 1] = 6
    raw = section.RAW
    with pytest.raises(DataValidityError, match="cannot be stored"):
        raw[0, 0] = 1.5
    original_raw = raw()
    raw[:, 1] = [8, 9]
    assert raw() is original_raw
    np.testing.assert_equal(raw(), [[1, 8], [3, 9]])
    with pytest.raises(DataValidityError), ConfigurationTransaction(section):
        option[0] = (1, 2)
        raw[0] = [1, 2, 3]
    np.testing.assert_equal(option(), expected)
    np.testing.assert_equal(raw(), [[1, 8], [3, 9]])


def test_post_change_hook_errors_are_aggregated_after_commit():
    definition = cd.InputParametersDefinition.definition_from_dict(
        {"CONTROL": [V("FIRST", 1), V("SECOND", 1)]}
    )
    parameters = definition.create_object()
    observed = []

    def reject_first(option):
        observed.append((option.name, ConfigurationTransaction.current(option)))
        parameters.CONTROL.SECOND.set(3)

    def reject_second(option):
        observed.append((option.name, ConfigurationTransaction.current(option)))
        raise ValueError("second hook failed")

    parameters.CONTROL.FIRST.add_hook(reject_first)
    parameters.CONTROL.SECOND.add_hook(reject_second)

    with pytest.raises(PostChangeHookError, match="already committed") as caught:
        parameters.CONTROL.set(FIRST=2, SECOND=2)

    assert observed == [("FIRST", None), ("SECOND", None)]
    assert [type(error) for error in caught.value.exceptions] == [
        RuntimeError,
        ValueError,
    ]
    assert "post-change hooks" in str(caught.value.exceptions[0])
    assert isinstance(caught.value, ExceptionGroup)
    assert parameters.CONTROL.FIRST() == 2
    assert parameters.CONTROL.SECOND() == 2
    assert ConfigurationTransaction.current(parameters.CONTROL.FIRST) is None
    parameters.CONTROL.FIRST.add_hook(None)
    parameters.CONTROL.FIRST.set(3)
    assert parameters.CONTROL.FIRST() == 3


def test_failed_indexed_array_hook_does_not_roll_back_value():
    definition = cd.InputParametersDefinition.definition_from_dict({"CONTROL": [V("VALUES", gt.Array(int), [1, 2])]})
    first, second = (definition.create_object().CONTROL.VALUES for _ in range(2))

    def reject(_option):
        raise RuntimeError("hook rejected indexed assignment")

    first.add_hook(reject)
    with pytest.raises(PostChangeHookError, match="already committed"):
        first[0] = 9
    assert first.is_set() and np.array_equal(first(), [9, 2])
    for value in (second(), definition["CONTROL"]["VALUES"].default_value):
        np.testing.assert_array_equal(value, [1, 2])
    second.result = np.array([3, 4])
    second[0] = 8
    assert second.is_set()
    for value in (second(), second.result):
        np.testing.assert_array_equal(value, [8, 4])


def test_transaction_mutation_requires_context():
    parameters = cd.InputParametersDefinition.definition_from_dict({"CONTROL": [V("VALUE", 1)]}).create_object()
    option = parameters.CONTROL.VALUE
    transaction = ConfigurationTransaction(parameters)
    with pytest.raises(DataValidityError), transaction:
        option.stage(transaction, "not an integer")
    assert option() == 1
    for value in (1, 2):
        with pytest.raises(RuntimeError, match="context manager"):
            option.stage(transaction, 3)
        assert option() == value
        with transaction:
            option.stage(transaction, 2)
    with pytest.raises(RuntimeError, match="rollback"):
        with transaction:
            option.stage(transaction, 3)
            assert option() == 3
            raise RuntimeError("rollback")
    assert option() == 2
    with transaction:
        option.stage(transaction, 3)
    assert option() == 3


def test_savepoint_rollback_and_coalesced_hooks():
    def reject_two(option, _why):
        if option() == 2:
            return DataValidityError("two rejected")

    parameters = cd.InputParametersDefinition.definition_from_dict(
        {"CONTROL": [V("FIRST", 1), V("SECOND", 1, validators=reject_two)]}
    ).create_object()
    first, second = parameters.CONTROL.FIRST, parameters.CONTROL.SECOND
    with pytest.raises(DataValidityError, match="two rejected"):
        with ConfigurationTransaction(parameters):
            first.set(2)
            second.set(2)
    assert (first(), second()) == (1, 1)
    with ConfigurationTransaction(parameters):
        first.set(2)
        second.set(2)
        assert second() == 2
        second.set(3)
    assert (first(), second()) == (2, 3)
    first.set(1)
    second.set(1)

    calls = []
    for option in (first, second):
        option.add_hook(lambda option: calls.append((option.name, option(), ConfigurationTransaction.current(option))))

    with ConfigurationTransaction.use(parameters) as transaction:
        assert ConfigurationTransaction.current(parameters) is transaction
        with ConfigurationTransaction.use(parameters.CONTROL) as nested:
            assert nested is transaction
            first.set(2)
        assert ConfigurationTransaction.current(parameters.CONTROL) is transaction
        first.stage(transaction, 3)
        with pytest.raises(RuntimeError, match="abort savepoint"):
            with transaction.savepoint():
                first.stage(transaction, 4)
                second.stage(transaction, 5)
                raise RuntimeError("abort savepoint")
        assert (first(), second()) == (3, 1)
        assert first.is_being_edited() and not second.is_being_edited()
        with transaction.savepoint() as savepoint:
            second.stage(transaction, 6)
            assert second.is_being_edited()
            savepoint.rollback()
        assert not second.is_being_edited()
    assert not first.is_being_edited() and not second.is_being_edited()
    assert (first(), second()) == (3, 1)
    assert calls == [("FIRST", 3, None)]
    assert ConfigurationTransaction.current(parameters) is None


def test_custom_member_validation_and_removal():
    section = cd.InputSectionDefinition("CONTROL", [V("KNOWN", 1)])
    section.custom_class = CustomOption.factory(V, int)
    definition = cd.InputParametersDefinition([section])
    parameters = definition.create_object()

    original = parameters.CONTROL
    with pytest.raises(TypeError, match="already in"):
        parameters.set({"CONTROL": 2}, unknown="add")
    assert parameters.CONTROL is original

    # An unknown dotted member must not be installed inside a section.
    with pytest.raises(KeyError, match="dotted path"):
        parameters.CONTROL.set({"EXTRA.CHILD": 1}, unknown="add")
    assert "EXTRA" not in parameters.CONTROL

    # Neither a missing path nor a path beyond an option can be created.
    for path, message in (("EXTRA.VALUE", "dotted path"),
                          ("CONTROL.KNOWN.CHILD", "CONTROL.KNOWN.CHILD")):
        with pytest.raises(KeyError, match=path):
            parameters.get_member(path)
        assert list(parameters.get_members(path)) == []
        with pytest.raises(KeyError, match=message):
            parameters.set(path, 2, unknown="add")
    assert "EXTRA" not in parameters and parameters.CONTROL.KNOWN() == 1

    with pytest.raises(DataValidityError):
        parameters.CONTROL.set({"KNOWN": 2, "EXTRA": "not-an-integer"}, unknown="add")
    assert parameters.CONTROL.KNOWN() == 1 and "EXTRA" not in parameters.CONTROL
    parameters.CONTROL.set(EXTRA="not-an-integer", unknown="add",
                           retain_invalid="none", report_invalid="ignore")
    assert "EXTRA" not in parameters.CONTROL

    def reject_extra(root, _why):
        if "EXTRA" in root or "EXTRA" in root["CONTROL"]:
            return DataValidityError("custom member rejected")

    definition.validators = (reject_extra,)
    with pytest.raises(DataValidityError, match="custom member rejected"):
        parameters.CONTROL.add("EXTRA", 2)
    assert "EXTRA" not in parameters.CONTROL
    with pytest.raises(DataValidityError, match="custom member rejected"):
        parameters.add("EXTRA")
    assert "EXTRA" not in parameters

    definition.validators = ()
    parameters.CONTROL.add("EXTRA", 2)
    parameters.add("CUSTOM", {"X": 3})
    assert parameters.CONTROL.EXTRA() == 2
    assert parameters.CUSTOM.X() == 3

    with pytest.raises(KeyError):
        parameters.CONTROL.remove_member("KNOWN")
    with pytest.raises(KeyError):
        parameters.remove_member("CONTROL")
    assert parameters.CONTROL.KNOWN() == 1

    parameters.CONTROL.EXTRA.remove()
    parameters.CUSTOM.remove()
    assert "EXTRA" not in parameters.CONTROL
    assert "CUSTOM" not in parameters
    with pytest.raises(AttributeError):
        _ = parameters.CONTROL.EXTRA
    with pytest.raises(AttributeError):
        _ = parameters.CUSTOM

    parameters.CONTROL.add("EXTRA", 4)
    parameters.set({"CUSTOM": {"X": 5}}, unknown="add")
    assert parameters.CONTROL.EXTRA() == 4
    assert parameters.CUSTOM.X() == 5
