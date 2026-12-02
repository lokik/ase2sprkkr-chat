import numpy as np
import pytest

from ...common import grammar_types as gt
from ...common.backward_compatibility import ExceptionGroup
from ...common.configuration_transaction import (
    ConfigurationTransaction,
    PostChangeHookError,
)
from ...common.options import CustomOption
from ...common.warnings import DataValidityError, DataValidityErrors
from .. import input_parameters_definitions as cd
from ._test_callbacks import validator_error_if_three as _validator_error_if_three

V = cd.InputValueDefinition


@pytest.mark.parametrize("operation", ("single", "batch", "numbered"))
def test_transaction_converts_each_value_once(operation):
    value = V("VALUE", int, is_repeated=V.Repeated.DICT) if operation == "numbered" else V("VALUE", 1)
    definition = cd.InputParametersDefinition.definition_from_dict(
        {"CONTROL": [V("OTHER", 1), value]}
    )
    section = definition.create_object().CONTROL
    option = section.VALUE
    original = option._definition.convert_value
    converted = []

    def convert(option, value, item=False):
        converted.append(value)
        return original(option, value, item)

    option._definition.convert_value = convert
    if operation == "numbered":
        option[1] = 7
        assert option[1] == 7
    else:
        if operation == "batch":
            section.set(OTHER=7, VALUE=7)
            assert section.OTHER() == 7
        else:
            option.set(7)
        assert option() == 7
    assert converted == [7]


def test_post_change_hook_errors_are_aggregated_after_commit():
    definition = cd.InputParametersDefinition.definition_from_dict(
        {"CONTROL": [V("FIRST", 1), V("SECOND", 1)]}
    )
    parameters = definition.create_object()
    observed = []

    def reject_first(option):
        observed.append((option.name, ConfigurationTransaction.current(option)))
        raise RuntimeError("first hook failed")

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
    assert isinstance(caught.value, ExceptionGroup)
    assert parameters.CONTROL.FIRST() == 2
    assert parameters.CONTROL.SECOND() == 2


def test_validation_and_post_change_hook_errors_are_reported_together():
    definition = cd.InputParametersDefinition.definition_from_dict(
        {"CONTROL": [V("VALUE", 1, validators=_validator_error_if_three)]}
    )
    parameters = definition.create_object()

    def reject(_option):
        raise RuntimeError("hook failed")

    parameters.CONTROL.VALUE.add_hook(reject)

    with pytest.raises(DataValidityErrors) as caught:
        parameters.CONTROL.VALUE.set(
            3,
            retain_invalid="typed",
            report_invalid="raise",
        )

    validation_error, hook_error = caught.value.exceptions
    assert isinstance(validation_error, DataValidityError)
    assert isinstance(hook_error, PostChangeHookError)
    assert isinstance(hook_error.exceptions[0], RuntimeError)
    assert isinstance(caught.value.subgroup(DataValidityError), DataValidityErrors)
    assert not isinstance(caught.value.subgroup(PostChangeHookError), DataValidityErrors)
    assert parameters.CONTROL.VALUE() == 3


@pytest.mark.parametrize("source", ("default", "result", "hook-failure"))
def test_indexed_array_assignment_materializes_values(source):
    definition = cd.InputParametersDefinition.definition_from_dict(
        {"CONTROL": [V("VALUES", gt.Array(int), [1, 2])]}
    )
    option = definition.create_object().CONTROL.VALUES
    other = definition.create_object().CONTROL.VALUES
    if source == "result":
        option.result = np.array([3, 4])
    if source == "hook-failure":
        def reject(_option):
            raise RuntimeError("hook rejected indexed assignment")

        option.add_hook(reject)
        with pytest.raises(PostChangeHookError, match="already committed"):
            option[0] = 9
    else:
        option[0] = 9
    expected = [9, 4 if source == "result" else 2]
    assert np.array_equal(option(), expected)
    assert option.is_set()
    if source == "result":
        assert np.array_equal(option.result, expected)
    assert np.array_equal(other(), [1, 2])
    assert np.array_equal(definition["CONTROL"]["VALUES"].default_value, [1, 2])


def test_transaction_context_manager_commits_or_rolls_back():
    definition = cd.InputParametersDefinition.definition_from_dict(
        {"CONTROL": [V("VALUE", 1)]}
    )
    parameters = definition.create_object()
    option = parameters.CONTROL.VALUE

    with ConfigurationTransaction(parameters) as transaction:
        option.stage(transaction, 2)
        assert option() == 2
    assert option() == 2

    with pytest.raises(RuntimeError):
        with ConfigurationTransaction(parameters) as transaction:
            option.stage(transaction, 3)
            assert option() == 3
            raise RuntimeError("abort")
    assert option() == 2


def test_direct_stage_uses_transaction_validation_policy():
    definition = cd.InputParametersDefinition.definition_from_dict(
        {"CONTROL": [V("VALUE", int, 1)]}
    )
    parameters = definition.create_object()
    option = parameters.CONTROL.VALUE

    with pytest.raises(DataValidityError):
        with ConfigurationTransaction(parameters) as transaction:
            option.stage(transaction, "not an integer")

    assert option() == 1


def test_transaction_mutation_requires_context():
    definition = cd.InputParametersDefinition.definition_from_dict(
        {"CONTROL": [V("VALUE", 1)]}
    )
    parameters = definition.create_object()
    transaction = ConfigurationTransaction(parameters)

    with pytest.raises(RuntimeError, match="context manager"):
        parameters.CONTROL.VALUE.stage(transaction, 2)
    assert parameters.CONTROL.VALUE() == 1

    with transaction:
        parameters.CONTROL.VALUE.stage(transaction, 2)
    assert parameters.CONTROL.VALUE() == 2

    with pytest.raises(RuntimeError, match="context manager"):
        parameters.CONTROL.VALUE.stage(transaction, 3)
    assert parameters.CONTROL.VALUE() == 2

    with transaction:
        parameters.CONTROL.VALUE.stage(transaction, 3)
    assert parameters.CONTROL.VALUE() == 3

    with transaction:
        parameters.CONTROL.VALUE.stage(transaction, 4)
        transaction.abort()
    assert parameters.CONTROL.VALUE() == 3


def test_transaction_use_joins_active_transaction():
    definition = cd.InputParametersDefinition.definition_from_dict(
        {"CONTROL": [V("VALUE", 1)]}
    )
    parameters = definition.create_object()

    with ConfigurationTransaction.use(parameters) as transaction:
        assert ConfigurationTransaction.current(parameters) is transaction
        with ConfigurationTransaction.use(parameters.CONTROL) as nested:
            assert nested is transaction
            parameters.CONTROL.VALUE.set(2)

    assert parameters.CONTROL.VALUE() == 2
    assert ConfigurationTransaction.current(parameters) is None


@pytest.mark.parametrize("caught", (False, True))
def test_nested_set_rollback_scope(caught):
    def reject_two(option, values, _why):
        if option() == 2:
            return DataValidityError("two rejected")

    parameters = cd.InputParametersDefinition.definition_from_dict(
        {"CONTROL": [V("FIRST", 1), V("SECOND", 1, validators=reject_two)]}
    ).create_object()

    def change():
        parameters.CONTROL.SECOND.set(2)

    if caught:
        with ConfigurationTransaction(parameters):
            parameters.CONTROL.FIRST.set(2)
            with pytest.raises(DataValidityError, match="two rejected"):
                change()
    else:
        with pytest.raises(DataValidityError, match="two rejected"):
            with ConfigurationTransaction(parameters):
                parameters.CONTROL.FIRST.set(2)
                change()

    assert parameters.CONTROL.FIRST() == (2 if caught else 1)
    assert parameters.CONTROL.SECOND() == 1


@pytest.mark.parametrize("same_option", (False, True))
def test_transaction_savepoint_rolls_back_only_its_changes(same_option):
    parameters = cd.InputParametersDefinition.definition_from_dict(
        {"CONTROL": [V("FIRST", 1), V("SECOND", 1)]}
    ).create_object()
    first, second = parameters.CONTROL.FIRST, parameters.CONTROL.SECOND
    option = first if same_option else second
    calls = []
    first.add_hook(lambda value: calls.append(value()))
    second.add_hook(lambda value: calls.append(value()))
    with ConfigurationTransaction(parameters) as transaction:
        first.stage(transaction, 2)
        with pytest.raises(RuntimeError, match="abort savepoint"):
            with transaction.savepoint():
                option.stage(transaction, 3)
                raise RuntimeError("abort savepoint")
        assert (first(), second()) == (2, 1)
    assert (first(), second()) == (2, 1)
    assert calls == [2]


def test_option_hook_is_coalesced_and_runs_outside_transaction():
    definition = cd.InputParametersDefinition.definition_from_dict(
        {"CONTROL": [V("VALUE", 1)]}
    )
    parameters = definition.create_object()
    calls = []
    parameters.CONTROL.VALUE.add_hook(
        lambda option: calls.append(
            (option(), ConfigurationTransaction.current(option))
        )
    )

    with ConfigurationTransaction(parameters) as transaction:
        parameters.CONTROL.VALUE.stage(transaction, 2)
        parameters.CONTROL.VALUE.stage(transaction, 3)

    assert calls == [(3, None)]


def test_unknown_member_is_converted_before_transaction_commit():
    section = cd.InputSectionDefinition("CONTROL", [V("KNOWN", 1)])
    section.custom_class = CustomOption.factory(V, int)
    parameters = cd.InputParametersDefinition([section]).create_object()

    with pytest.raises(DataValidityError):
        parameters.CONTROL.set(
            {"KNOWN": 2, "EXTRA": "not-an-integer"},
            unknown="add",
        )

    assert parameters.CONTROL.KNOWN() == 1
    assert "EXTRA" not in parameters.CONTROL


def test_only_custom_sections_and_values_can_be_removed():
    parameters = cd.InputParametersDefinition.definition_from_dict(
        {"CONTROL": [V("KNOWN", 1)]}
    ).create_object()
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
    parameters.add("CUSTOM", {"X": 5})
    assert parameters.CONTROL.EXTRA() == 4
    assert parameters.CUSTOM.X() == 5


def test_add_with_invalid_value_rolls_back_custom_member():
    section = cd.InputSectionDefinition("CONTROL", [V("KNOWN", 1)])
    section.custom_class = CustomOption.factory(V, int)
    definition = cd.InputParametersDefinition([section])

    def reject_extra(_root, values, _why):
        if "EXTRA" in values["CONTROL"]:
            return DataValidityError("custom member rejected")

    definition.validators = (reject_extra,)
    parameters = definition.create_object()

    with pytest.raises(DataValidityError, match="custom member rejected"):
        parameters.CONTROL.add("EXTRA", 2)

    assert "EXTRA" not in parameters.CONTROL


def test_discard_and_ignore_unconvertible_staged_values():
    definition = cd.InputParametersDefinition.definition_from_dict(
        {"CONTROL": [V("VALUE", 1)]}
    )
    parameters = definition.create_object()

    parameters.set(
        VALUE="not-an-integer",
        retain_invalid="none",
        report_invalid="ignore",
    )

    assert parameters.CONTROL.VALUE() == 1


def test_discarded_invalid_value_does_not_add_custom_member():
    section = cd.InputSectionDefinition("CONTROL", [V("KNOWN", 1)])
    section.custom_class = CustomOption.factory(V, int)
    parameters = cd.InputParametersDefinition([section]).create_object()

    parameters.CONTROL.set(
        {"EXTRA": "not-an-integer"},
        unknown="add",
        retain_invalid="none",
        report_invalid="ignore",
    )

    assert "EXTRA" not in parameters.CONTROL
