from contextlib import nullcontext

import numpy as np
import pytest

from ...common import grammar_types as gt
from ...common.configuration_transaction import ConfigurationTransaction
from ...common.dangerous_values import DangerousValue
from ...common.generated_configuration_definitions import (
    GeneratedValueDefinition,
    NumpyViewDefinition,
)
from ...common.warnings import DataValidityError, DataValidityErrors
from .. import input_parameters_definitions as cd
from ._test_callbacks import (
    get_cross_section_generated,
    reject_cross_section_two,
    reject_negative_raw_data,
    repeated_validator_reject_two,
    required_in_mode_one,
    set_cross_section_generated,
)

V = cd.InputValueDefinition


@pytest.mark.parametrize("value,retain,report,expected,dangerous,message", [
    (-1, "none", "warn", 1, False, "positive"),
    (-1, "typed", "warn", -1, False, "positive"),
    (-1, "typed", "raise", -1, False, "positive"),
    ("not-an-integer", "none", "warn", 1, False, "unsigned integer"),
    ("not-an-integer", "typed", "warn", 1, False, "unsigned integer"),
    ("not-an-integer", "all", "warn", "not-an-integer", True, "unsigned integer"),
    ("not-an-integer", "none", "ignore", 1, False, "unsigned integer"),
])
def test_invalid_value_policy(value, retain, report, expected, dangerous, message):
    parameters = cd.InputParametersDefinition.definition_from_dict({"CONTROL": [
        V("VALUE", gt.Unsigned(), 1), V("VALID", 1),
    ]}).create_object()
    diagnostic = pytest.raises if report == "raise" else pytest.warns
    with (nullcontext() if report == "ignore" else diagnostic(DataValidityError, match=message)):
        parameters.set(VALUE=value, VALID=2, retain_invalid=retain, report_invalid=report)
    assert parameters.CONTROL.VALUE() == expected
    assert parameters.CONTROL.VALUE.is_dangerous() == dangerous
    assert parameters.CONTROL.VALUE(allow_dangerous=False) == (None if dangerous else expected)
    if report != "raise":
        assert parameters.CONTROL.VALID() == 2
    if dangerous:
        assert "VALUE=not-an-integer" in parameters.to_string(validate=False)
        copied = parameters.copy(copy_values=True)
        assert copied.CONTROL.VALUE() == expected and copied.CONTROL.VALUE.is_dangerous()


def test_getter_can_exclude_dangerous_effective_values():
    option = V("VALUE", int, 5).create_object()
    assert option(allow_dangerous=False) == 5
    option.set(DangerousValue("invalid"))
    assert isinstance(option.get(unpack=False), DangerousValue)
    assert option.get(unpack=False, allow_dangerous=False) is None
    option.result = 7
    assert option(allow_dangerous=False) == 7
    option.set(2)
    option.result = DangerousValue("invalid result")
    assert option(allow_dangerous=False) is None
    option.clear_result()
    assert option(allow_dangerous=False) == 2


@pytest.mark.parametrize("value,expected", [([-1], [-1]), (["not-an-integer"], [1])])
def test_array_invalid_value_policy(value, expected):
    option = cd.InputParametersDefinition.definition_from_dict({
        "CONTROL": [V("VALUES", gt.Array(gt.Unsigned()), [1])],
    }).create_object().CONTROL.VALUES
    with pytest.warns(DataValidityError, match="positive" if value == [-1] else None):
        option.set(value, retain_invalid="typed", report_invalid="warn")
    np.testing.assert_equal(option(), expected)


def test_strict_batch_and_repeated_dictionary_collect_all_errors_atomically():
    section = cd.InputParametersDefinition.definition_from_dict({"CONTROL": [
        V("FIRST", gt.Unsigned(), 1), V("SECOND", 2),
        V("VALUES", gt.Unsigned(), is_optional=True, is_repeated=V.Repeated.DICT),
    ]}).create_object().CONTROL
    with pytest.raises(DataValidityErrors) as caught:
        section.set(FIRST=-1, SECOND="invalid", VALUES={1: -1, 2: -2})
    assert len(caught.value.exceptions) == 4
    assert (section.FIRST(), section.SECOND(), section.VALUES(all_values=True)) == (1, 2, None)


def test_repeated_values_use_invalid_value_policy():
    rows = cd.InputParametersDefinition([
        cd.InputSectionDefinition("ROWS", [V("VALUE", gt.Unsigned(), 1)], is_repeated=True)
    ]).create_object().ROWS
    for value, retain, message in ((-1, "typed", "positive"), ("not-an-integer", "all", "unsigned integer")):
        with pytest.warns(DataValidityError, match=message):
            rows.set([{"VALUE": value}], retain_invalid=retain, report_invalid="warn")
        assert rows[0].VALUE() == value
        assert rows[0].VALUE.is_dangerous() == (retain == "all")


def test_clear_is_validated_and_rolled_back():
    def reject_missing(option, _why):
        if option() is None:
            return DataValidityError("missing value rejected")

    section = cd.InputParametersDefinition.definition_from_dict({"CONTROL": [
        V("FIRST", int, is_optional=True, is_required=False, validators=reject_missing), V("SECOND", 1),
    ]}).create_object().CONTROL
    section.FIRST = 1
    for clear in (section.FIRST.clear, section.clear):
        with pytest.raises(DataValidityError, match="missing value rejected"):
            clear()
        assert (section.FIRST(), section.SECOND()) == (1, 1)

    # A required value is checked on save, not on unrelated assignments.
    disabled = cd.InputSectionDefinition("DISABLED", [V("REQUIRED", int, None)])
    disabled.condition = lambda _item: False
    required = cd.InputParametersDefinition([
        cd.InputSectionDefinition("CONTROL", [V("REQUIRED", int, None, is_required=True), V("OTHER", 1)]),
        disabled,
    ]).create_object()
    required.CONTROL.OTHER = 2
    assert required.CONTROL.OTHER() == 2
    option = required.CONTROL.REQUIRED
    for clear in (required.CONTROL.clear, option.clear, lambda: option.set(None)):
        option.set(1)
        required.validate("save")
        clear()
        assert option() is None
        required.validate("set")
        for reason in ("setup", "save"):
            with pytest.raises(DataValidityError, match="REQUIRED"):
                required.validate(reason)


def test_container_clear_skips_generated_setters():
    generated_clears = []

    def get_generated(section, key=None):
        return section["SOURCE"]()

    def set_generated(section, value, key=None):
        generated_clears.append(value)
        transaction = ConfigurationTransaction.current(section)
        section["SOURCE"].stage(transaction, value)

    section = cd.InputParametersDefinition.definition_from_dict({"CONTROL": [
        V("SOURCE", int, is_optional=True), GeneratedValueDefinition("GENERATED", get_generated, set_generated),
    ]}).create_object().CONTROL
    assert section.GENERATED() is None
    section.GENERATED.set(1)
    assert section.SOURCE() == section.GENERATED() == 1
    assert generated_clears == [1]
    section.clear()
    assert section.SOURCE() is None and generated_clears == [1]
    section.SOURCE = 2
    section.GENERATED.clear()
    assert section.SOURCE() is None and generated_clears == [1, None]


@pytest.mark.parametrize("dictionary", [False, True])
def test_repeated_set_replaces_or_merges_values(dictionary):
    value = V("VALUE", 0)

    parsed_rows = []

    def validate_parsed(option, parsed):
        assert parsed["VALUE"] == option()
        parsed_rows.append(option())

    parameters = cd.InputParametersDefinition([
        cd.InputSectionDefinition("ROWS", [value, V("OTHER", 0)],
                                  is_repeated=V.Repeated.DICT_SECTION if dictionary else True)
    ]).create_object()
    rows = parameters.ROWS
    initial = [{"VALUE": 1, "OTHER": 10}, {"VALUE": 2}]
    update = [{"VALUE": 3}]

    def values(items):
        return dict(enumerate(items, 1)) if dictionary else items

    def snapshot():
        return [(rows[i].VALUE(), rows[i].OTHER()) for i in rows]

    if not dictionary:
        assert rows.as_dict(False) is None
        rows._definition.validators = (repeated_validator_reject_two,)
        rows.set([{"VALUE": 1}])
        for setter in (rows.set, lambda entries: parameters.set(ROWS=entries)):
            with pytest.raises(DataValidityError, match="repeated VALUE must not be two"):
                setter([{"VALUE": 2}])
            assert snapshot() == [(1, 0)]
        rows._definition.validators = ()
    rows.set(values(initial))
    rows.set(values(update))
    assert snapshot() == [(3, 0)]
    if dictionary:
        assert list(rows) == [1]
    rows.set(values(initial))
    if dictionary:
        rows.set(values(update), merge=True)
    else:
        from ...common.parsing_results import dict_from_parsed

        value.validate_parsed = validate_parsed
        rows.set([dict_from_parsed([("VALUE", 3)])], merge=True)
        assert parsed_rows == [3]
    assert snapshot() == ([(3, 10), (2, 0)] if dictionary else [(1, 10), (2, 0), (3, 0)])
    if not dictionary:
        def reject_empty(root, _why):
            if len(root["ROWS"]) == 0:
                return DataValidityError("empty rows rejected")

        parameters._definition.validators = (reject_empty,)
        with pytest.raises(DataValidityError, match="empty rows rejected"):
            rows.clear()
        assert snapshot() == [(1, 10), (2, 0), (3, 0)]
    else:
        assert list(rows) == [1, 2]
        rows._definition.validators = (repeated_validator_reject_two,)
        with pytest.raises(DataValidityError, match="repeated VALUE must not be two"):
            rows.set({1: {"VALUE": 2}}, merge=True)
        assert list(rows) == [1, 2]
        assert snapshot() == [(3, 10), (2, 0)]


@pytest.mark.parametrize("repeated", [False, True])
def test_generated_setter_uses_mutable_cross_section_proposal(repeated):
    name = "ROWS" if repeated else "SECTION_A"
    definition = cd.InputParametersDefinition([
        cd.InputSectionDefinition(name, [
            GeneratedValueDefinition("GENERATED", get_cross_section_generated, set_cross_section_generated),
        ], is_repeated=repeated),
        cd.InputSectionDefinition("SECTION_B", [V("VALUE", 0)]),
    ], validators=reject_cross_section_two)
    parameters = definition.create_object()
    if repeated:
        parameters.ROWS.set([{"GENERATED": 1}])
        assert len(parameters.ROWS) == 1
    else:
        parameters.SECTION_A.GENERATED = 1
        assert parameters.SECTION_A.GENERATED() == 1
    assert parameters.SECTION_B.VALUE() == 1

    with pytest.raises(DataValidityError, match="cross-section generated value must not be two"):
        if repeated:
            parameters.ROWS.set([{"GENERATED": 2}, {"GENERATED": 2}])
        else:
            parameters.SECTION_A.GENERATED = 2
    assert parameters.SECTION_B.VALUE() == 1
    if repeated:
        assert len(parameters.ROWS) == 1


def test_generated_numpy_view_mutates_without_rollback():
    definition = cd.InputParametersDefinition([
        cd.InputSectionDefinition("DATA", [
            V("RAW", gt.Array(float), is_optional=True), NumpyViewDefinition("VIEW", "RAW"),
        ]),
    ], validators=reject_negative_raw_data)
    parameters = definition.create_object()
    parameters.DATA.RAW = [1.0, 2.0, 3.0]

    with pytest.raises(ValueError):
        parameters.DATA.VIEW[:] = [4.0, 5.0]
    assert np.array_equal(parameters.DATA.RAW(), [1.0, 2.0, 3.0])

    with pytest.raises(DataValidityError, match="raw data must not be negative"):
        parameters.DATA.VIEW[1] = -2.0
    assert np.array_equal(parameters.DATA.RAW(), [1.0, -2.0, 3.0])


def test_missing_sections_are_validation_results():
    definition = cd.InputParametersDefinition(
        [cd.InputSectionDefinition("REQUIRED", [V("VALUE", int, None)], is_optional=False)]
    )
    found = definition.create_object().check_for_errors(print=False)
    assert any(
        isinstance(issue.message, DataValidityError)
        and "Non-optional section REQUIRED" in str(issue.message)
        for issue in found
    )
