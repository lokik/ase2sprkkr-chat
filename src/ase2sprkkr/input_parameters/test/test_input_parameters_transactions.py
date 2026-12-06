import numpy as np
import pytest

from ...common import grammar_types as gt
from ...common.backward_compatibility import ExceptionGroup
from ...common.configuration_transaction import (
    ConfigurationTransaction,
    PostChangeHookError,
)
from ...common.options import CustomOption, _DiscardInvalidValue
from ...common.generated_configuration_definitions import GeneratedValueDefinition, Length
from ...common.warnings import DataValidityError
from .. import input_parameters_definitions as cd

V = cd.InputValueDefinition


def test_transaction_converts_each_value_once():
    def increment(grammar_type, value):
        return value + grammar_type.step

    item_type = gt.Integer(after_convert=increment)
    item_type.step = 1
    definition = cd.InputParametersDefinition.definition_from_dict({"CONTROL": [
        V("COUNT", Length("VALUE", "OTHER", resizable=True), is_optional=True, is_required=False),
        V("VALUE", gt.SetOf(item_type, length=2), is_repeated="NUMBERED", item_default=[0, 0]),
        V("OTHER", gt.SetOf(item_type), item_default=0),
        V("SCALAR", item_type),
        V("PAIR", gt.Sequence(item_type, item_type, names=("first", "second"))),
        V("SPARSE", item_type, is_repeated="DICT"),
    ]})
    text = "CONTROL COUNT=2 VALUE1={1,2} VALUE2={3,4} OTHER={5,6} SCALAR=1 PAIR=2 3 SPARSE2=7"
    parameters = definition.create_object()
    parameters.set(definition.parse(text), validation_reason="parse")
    section = parameters.CONTROL
    assert section.SCALAR() == 2
    assert definition.read_from_string(text).CONTROL.SCALAR() == 2
    np.testing.assert_equal(section.VALUE(), [[2, 3], [4, 5]])
    np.testing.assert_equal(parameters.copy(copy_values=True).CONTROL.VALUE(), section.VALUE())
    section.COUNT = 3
    np.testing.assert_equal(section.VALUE(), [[2, 3], [4, 5], [1, 1]])
    np.testing.assert_equal(section.OTHER(), [6, 7, 1])
    section.VALUE[0] = np.array([5, 6])
    np.testing.assert_equal(section.VALUE()[0], [6, 7])
    section.PAIR.first = 8
    assert section.PAIR() == (9, 4)
    with ConfigurationTransaction(section.PAIR) as transaction:
        section.PAIR.stage(transaction, 10, key="second")
    assert section.PAIR() == (9, 11)
    with pytest.raises(DataValidityError):
        section.PAIR[1] = "invalid"
    assert section.PAIR() == (9, 11)
    with ConfigurationTransaction.use(section.PAIR, retain_invalid="all", report_invalid="ignore") as transaction:
        assert not section.PAIR.stage(transaction, "invalid", key=1)
    assert section.PAIR() == (9, 11)
    section.PAIR[1:] = [4]
    assert section.PAIR() == (9, 5)
    with pytest.raises(DataValidityError):
        section.PAIR[:] = [1]
    assert section.PAIR() == (9, 5)
    section.SCALAR.set(7)
    assert section.SCALAR() == 8
    section.set(SCALAR=1, SPARSE={2: 8})
    assert section.SCALAR() == 2
    section.SPARSE[1] = 7
    assert section.SPARSE(all_values=True) == {1: 8, 2: 9}
    copied_type = item_type.copy()
    copied_type.step = 2
    assert copied_type.convert(1) == 3 and item_type.convert(1) == 2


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
    definition = cd.InputParametersDefinition.definition_from_dict(
        {"CONTROL": [V("VALUES", gt.Array(int), [1, 2])]}
    )
    parameters = definition.create_object()
    second = definition.create_object()

    def reject(_option):
        raise RuntimeError("hook rejected indexed assignment")

    parameters.CONTROL.VALUES.add_hook(reject)

    with pytest.raises(PostChangeHookError, match="already committed"):
        parameters.CONTROL.VALUES[0] = 9

    assert np.array_equal(parameters.CONTROL.VALUES(), [9, 2])
    assert parameters.CONTROL.VALUES.is_set()
    assert np.array_equal(second.CONTROL.VALUES(), [1, 2])
    assert np.array_equal(definition["CONTROL"]["VALUES"].default_value, [1, 2])
    option = second.CONTROL.VALUES
    option.result = np.array([3, 4])
    option[0] = 8
    assert option.is_set()
    np.testing.assert_array_equal(option(), [8, 4])
    np.testing.assert_array_equal(option.result, [8, 4])


def test_transaction_mutation_requires_context():
    definition = cd.InputParametersDefinition.definition_from_dict(
        {"CONTROL": [V("VALUE", 1)]}
    )
    parameters = definition.create_object()
    transaction = ConfigurationTransaction(parameters)
    with pytest.raises(DataValidityError):
        with transaction:
            parameters.CONTROL.VALUE.stage(transaction, "not an integer")
    assert parameters.CONTROL.VALUE() == 1

    with pytest.raises(RuntimeError, match="context manager"):
        parameters.CONTROL.VALUE.stage(transaction, 2)
    assert parameters.CONTROL.VALUE() == 1

    option = parameters.CONTROL.VALUE
    with transaction:
        option.stage(transaction, 2)
    with pytest.raises(RuntimeError, match="context manager"):
        option.stage(transaction, 3)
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
        with transaction.savepoint() as savepoint:
            second.stage(transaction, 6)
            savepoint.rollback()
    assert (first(), second()) == (3, 1)
    assert calls == [("FIRST", 3, None)]
    assert ConfigurationTransaction.current(parameters) is None


def test_rejected_generated_assignment_rolls_back_its_savepoint():
    def setter(section, value, key=None):
        transaction = ConfigurationTransaction.current(section)
        with transaction.savepoint():
            section.FIRST.stage(transaction, value)
            if not section.SECOND.stage(transaction, "invalid"):
                raise _DiscardInvalidValue

    parameters = cd.InputParametersDefinition.definition_from_dict({"CONTROL": [
        V("FIRST", 1), V("SECOND", 1),
        GeneratedValueDefinition("GENERATED", lambda section: section.FIRST(), setter),
    ]}).create_object()
    section = parameters.CONTROL
    with pytest.warns(DataValidityError) as issues:
        with ConfigurationTransaction.use(parameters, report_invalid="warn") as transaction:
            section.FIRST.stage(transaction, 2)
            assert not section.GENERATED.stage(transaction, 3)
            assert not section.GENERATED.stage(transaction, 4, key=0)
            assert (section.FIRST(), section.SECOND()) == (2, 1)
    assert len(issues) == 2
    assert (section.FIRST(), section.SECOND()) == (2, 1)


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

    # The same rule holds for unknown root paths.
    with pytest.raises(KeyError, match="EXTRA.VALUE"):
        parameters.get_member("EXTRA.VALUE")
    assert list(parameters.get_members("EXTRA.VALUE")) == []
    with pytest.raises(KeyError, match="dotted path"):
        parameters.set("EXTRA.VALUE", 2, unknown="add")
    assert "EXTRA" not in parameters

    # A path beyond an existing option must not resolve or create a child.
    with pytest.raises(KeyError, match="CONTROL.KNOWN.CHILD"):
        parameters.get_member("CONTROL.KNOWN.CHILD")
    assert list(parameters.get_members("CONTROL.KNOWN.CHILD")) == []
    with pytest.raises(KeyError, match="CONTROL.KNOWN.CHILD"):
        parameters.set("CONTROL.KNOWN.CHILD", 2, unknown="add")
    assert parameters.CONTROL.KNOWN() == 1

    with pytest.raises(DataValidityError):
        parameters.CONTROL.set({"KNOWN": 2, "EXTRA": "not-an-integer"}, unknown="add")
    assert parameters.CONTROL.KNOWN() == 1
    assert "EXTRA" not in parameters.CONTROL
    parameters.CONTROL.set({"EXTRA": "not-an-integer"}, unknown="add",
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
