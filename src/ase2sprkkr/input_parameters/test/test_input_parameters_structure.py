import io
import re
import warnings
import pickle
from types import MappingProxyType

import numpy as np
import pyparsing as pp
import pytest

from ...common import grammar_types as gt
from ...common.configuration_definitions import NotAllowed, VirtualDefinition, gather, if_defined, switch
from ...common.configuration_transaction import ConfigurationTransaction, PostChangeHookError
from ...common.generated_configuration_definitions import GeneratedValueDefinition, Length
from ...common.options import DangerousValue
from ...common.value_definitions import ValueDefinition
from ...common.warnings import DataValidityError
from .. import input_parameters_definitions as cd
from ._pytest_helpers import as_array, assert_equal, assert_not_valid, assert_parse

V = cd.InputValueDefinition


def compact(value):
    return re.sub(r"\s+", " ", value).strip()


def _copy_validator(_item, _why):
    return None


def _generated_one(section):
    return 1


def length_is_optional(option):
    """Require an input count whenever any of its source fields has a value."""
    return all(source() is None for source in option._definition.sources(option._container))


def test_gather():
    definition = cd.InputParametersDefinition.definition_from_dict(
        {
            "ENERGY": [
                V("GRID", gt.SetOf(int, length=1), fixed_value=3),
                *gather(V("A", 1), V("B", 2)),
                V("C", 3),
            ]
        }
    )
    parameters = definition.read_from_string("ENERGY GRID={3} A B=1 2 C=3")
    assert_equal(parameters.to_dict(), {"ENERGY": {"GRID": as_array(3), "A": 1, "B": 2, "C": 3}})
    assert re.sub(r"[\s\t\n]+", " ", parameters.to_string()) == (
        "ENERGY GRID={3} A B=1 2 C=3 "
    )


def test_numpy_array():
    data = """ENERGY A=3 B=2
    1 1
    2 2
    3 3
    4 5 6
    5 9 8
    E=77"""
    expected = {"ENERGY": {
        "A": 3, "B": 2, "C": np.array([[1., 1], [2, 2], [3, 3]]),
        "D": np.array([[4., 5, 6], [5, 9, 8]]), "E": 77,
    }}
    for lines_c, lines_d, force_order in ((3, 2, False), (3, 2, True), ("A", lambda B: int(B), False)):
        definition = cd.InputParametersDefinition.definition_from_dict({"ENERGY": [
            V("A", 1), V("B", 2),
            V("C", gt.NumpyArray(lines=lines_c), name_in_grammar=False),
            V("D", gt.NumpyArray(lines=lines_d), name_in_grammar=False), V("E", 3),
        ]})
        definition["ENERGY"].force_order = force_order
        assert_parse(data, expected, definition.grammar())

    def check(array_type, value, expected_text):
        assert array_type.string(value) == expected_text
        with generate_grammar_context():
            assert_equal(np.asarray(value), array_type.parse(expected_text))

    for indentation, expected in ((0, " 1  2  3\n 4  5  6"), (2, "   1  2  3\n   4  5  6")):
        check(gt.NumpyArray(indented=indentation, item_format="%2.0f"), [[1, 2, 3], [4, 5, 6]], expected)
    check(gt.NumpyArray(shape=(5,), items_per_line=3, item_format="%2d", written_delimiter="", dtype=int),
          [1, 2, 3, 4, 5], " 1 2 3\n 4 5")
    values = [[1, 2, 3, 4, 5, 6], [4, 5, 6, 7, 8, 9]]
    for kwargs in ({}, {"no_newline_at_end": False}):
        check(gt.NumpyArray(indented=(8, 2), item_format="%2.0f", **kwargs), values,
              " 1  2  3\n    4  5\n    6\n 4  5  6\n    7  8\n    9" + ("\n" if kwargs else ""))
    check(gt.NumpyArray(line_length=8, item_format="%2.0f", shape=(2, -1)), values,
          " 1  2  3\n 4  5  6\n 4  5  6\n 7  8  9")


def generate_grammar_context():
    from ...common.grammar import generate_grammar

    return generate_grammar()


@pytest.mark.parametrize("remove_replaced", [False, True])
def test_copy_skips_discarded_members(monkeypatch, remove_replaced):
    section = cd.InputSectionDefinition(
        "CONTROL", [V("KEPT", 1, experimental=True), V("REPLACED", 2),
                    V("LAST", 3), V("REMOVED", 4)], experimental=True,
    )

    def discarded_copy(**kwargs):
        raise AssertionError("Discarded definitions must not be copied")

    for name in ("REPLACED", "REMOVED"):
        monkeypatch.setattr(section[name], "copy", discarded_copy)
    replacement = V("REPLACED", 5)
    removed = ["REMOVED", "REPLACED"] if remove_replaced else ["REMOVED"]
    copied = section.copy(add=[replacement, V("NEW", 6)], remove=removed)

    expected = ["KEPT", "LAST", "REPLACED", "NEW"] if remove_replaced else ["KEPT", "REPLACED", "LAST", "NEW"]
    assert list(copied.names()) == expected
    assert copied["KEPT"] is not section["KEPT"]
    assert copied.experimental is section.experimental is True
    assert copied["KEPT"].experimental is section["KEPT"].experimental is True
    assert copied["LAST"].experimental is False
    assert "experimental" in section.data_description()
    assert "experimental" in section["KEPT"].data_description()
    assert copied["REPLACED"] is replacement
    copied["KEPT"].default_value = 7
    assert section["KEPT"].default_value == 1
    assert list(section.names()) == ["KEPT", "REPLACED", "LAST", "REMOVED"]
    with pytest.raises(KeyError):
        section.copy(remove=["MISSING"])


@pytest.mark.parametrize("task", ["aipes", "band", "clpes", "spleed"])
def test_customized_spectroscopy_definitions_are_independent(task):
    from importlib import import_module

    factory = import_module(f"ase2sprkkr.input_parameters.definitions.{task}").definition.create_definition
    first = factory()
    second = factory()
    for section in first.members():
        assert section is not second[section.name]
        assert section.container is first
        for value in section.members():
            assert value is not second[section.name][value.name]
            assert value.container is section
    first["ENERGY"]["NE"].default_value = [10]
    assert not np.array_equal(first["ENERGY"]["NE"].default_value, second["ENERGY"]["NE"].default_value)


def test_length(monkeypatch):
    definition = cd.InputParametersDefinition.definition_from_dict(
        {
            "ENERGY": [
                V("A", 1),
                V(
                    "NK", Length("K1", "K2", type=gt.Integer(max=3)),
                    is_optional=length_is_optional, is_required=False,
                ).copy(validators=(_copy_validator,)),
                V("K1", gt.Array(int), is_optional=True),
                V("K2", gt.Array(int), is_optional=True),
                V("NOT_STORED", int, is_stored=False, is_optional=False, is_required=False),
                GeneratedValueDefinition("GENERATED", _generated_one),
            ]
        }
    )
    section_definition = definition["ENERGY"]
    assert not VirtualDefinition("VIRTUAL").is_stored
    assert definition.is_stored and section_definition.is_stored
    assert section_definition["K1"].is_stored and section_definition["NK"].is_stored
    assert not section_definition["NOT_STORED"].is_stored
    assert not section_definition["GENERATED"].is_stored
    for restored in (definition.copy(), pickle.loads(pickle.dumps(definition)), definition):
        parameters = restored.create_object()
        section = parameters.ENERGY
        section.set(K1=[1, 2, 3], K2=[2, 2, 3])
        assert section.NK() == 3
        assert compact(parameters.to_string()) == "ENERGY A=1 NK=3 K1=1 2 3 K2=2 2 3"
        with pytest.raises(DataValidityError):
            section.NK = 7
        with pytest.raises(DataValidityError) as error:
            section.set(K1=[1]*4, K2=[2]*4)
        assert error.value.path == ("ENERGY", "NK") and section.NK() == 3
    with ConfigurationTransaction(section) as transaction:
        with transaction.savepoint() as savepoint:
            section.K1.stage(transaction, [1, 2])
            section.K2.stage(transaction, [2, 2])
            assert section.NK() == 2
            savepoint.rollback()
        assert section.NK() == 3
    with warnings.catch_warnings():
        warnings.simplefilter("error", DataValidityError)
        parsed = definition.read_from_string(parameters.to_string())
    assert parsed.ENERGY.NK() == 3
    with pytest.raises(pp.ParseBaseException):
        definition.read_from_string("ENERGY A=1 NK=4 K1=1 1 1 1 K2=2 2 2 2")

    for sources in ("K1=1 2 3", "K2=2 2 3", "K1=1 2 3 K2=2 2 3"):
        with pytest.raises(pp.ParseBaseException, match="Missing non-optional input item ENERGY.NK"):
            definition.read_from_string(f"ENERGY A=1 {sources}")

    with warnings.catch_warnings():
        warnings.simplefilter("error", DataValidityError)
        absent = definition.read_from_string("ENERGY A=1")
        assert "NK=" not in absent.to_string()
    assert absent.ENERGY.NK() is None
    assert ConfigurationTransaction.parsed_values(absent.ENERGY) is None

    with pytest.raises(DataValidityError):
        parsed.ENERGY.K2 = [2, 2]
    assert np.array_equal(parsed.ENERGY.K2(), [2, 2, 3])

    with pytest.warns(DataValidityError):
        invalid = definition.read_from_string("ENERGY A=1 NK=3 K1=1 2 3 K2=2 2")
    with pytest.raises(DataValidityError):
        invalid.to_string(validate="save")

    definition = cd.InputParametersDefinition.definition_from_dict({
        "ENERGY": [
            V("A", 1),
            V("NK", Length("K1", "K2", "K3", resizable=True, type=gt.Integer(min=0, max=5))),
            V("K1", gt.Array(int), is_optional=True, item_default=1),
            V("K2", gt.NumpyArray(int), name_in_grammar=True, is_optional=True, item_default=2),
            V("K3", gt.Array(int, length=3), is_repeated="REPEATED", is_optional=True,
              item_default=[1, 2, 3]),
        ],
    })
    restored = pickle.loads(pickle.dumps(definition.copy()))
    section = restored.create_object().ENERGY
    section.K3[2] = [4, 5, 6]
    section.K1._definition.item_default = None
    with pytest.raises(DataValidityError, match="Invalid resize length"):
        section.K3[5] = [1, 2, 3]
    section.K1._definition.item_default = 1
    section.K2._definition.item_default = None
    with pytest.warns(DataValidityError, match="item_default"):
        section.NK.set(4, retain_invalid="all", report_invalid="warn")
    with pytest.raises(DataValidityError, match="item_default"):
        section.K3[3] = [4, 5, 6]
    section.K2._definition.item_default = 2
    with monkeypatch.context() as patch:
        patch.setattr(section.K1._definition.type, "type",
                      gt.Integer(after_convert=lambda _type, value: value + 0.5))
        with pytest.raises(DataValidityError, match="cannot be stored"):
            section.NK = 4
    section.K2.set_dangerous("not a dense array")
    with pytest.raises(DataValidityError, match="not a dense array"):
        section.K3[3] = [4, 5, 6]
    section.K2 = [2] * 3
    assert section.NK() == 3
    np.testing.assert_array_equal(section.K1(), [1] * 3)
    np.testing.assert_array_equal(section.K2(), [2] * 3)
    np.testing.assert_array_equal(section.K3(), [[1, 2, 3], [1, 2, 3], [4, 5, 6]])
    section.NK = 2
    section.K3[1] = [3, 3, 3]
    validated = []
    section.NK._definition.value_mapping = lambda option, value: validated.append(value) or value
    section.NK = 5
    assert validated == [5]
    section.NK._definition.value_mapping = None
    np.testing.assert_array_equal(section.K1(), [1] * 5)
    np.testing.assert_array_equal(section.K2(), [2] * 5)
    np.testing.assert_array_equal(section.K3(), [[1, 2, 3], [3, 3, 3]] + [[1, 2, 3]] * 3)
    section.NK = 2
    np.testing.assert_array_equal(section.K1(), [1, 1])
    with pytest.raises(DataValidityError):
        section.NK = -1
    assert section.NK() == 2
    for clear in (0, None):
        section.NK = clear
        assert all(section[name]() is None for name in ("NK", "K1", "K2", "K3"))
        section.NK = 2

    # Both reset spellings restore defaults, not necessarily zero elements.
    for name, value in (("K1", [1]), ("K2", [2]), ("K3", [1, 2, 3])):
        section[name]._definition.default_value = section[name]._definition.type.convert(value)
    section.NK = 0
    assert section.NK() == 1
    section.NK = 2

    old_values = {name: section[name]().copy() for name in ("K1", "K2", "K3")}
    with pytest.raises(DataValidityError):
        section.set(K1=[1, 1, 1], K2=[2, 2])
    for name, old in old_values.items():
        np.testing.assert_array_equal(section[name](), old)

    def reject_growth(root, _why):
        if len(root["ENERGY"]["K1"]()) > 2:
            return DataValidityError("generated setter produced too many values")

    restored.validators = (reject_growth,)
    with pytest.raises(DataValidityError, match="generated setter produced too many values"):
        section.NK = 3
    for name, old in old_values.items():
        np.testing.assert_array_equal(section[name](), old)


def test_standard_container_access_during_transactions():
    nested = cd.InputParametersDefinition([
        cd.InputSectionDefinition("OUTER", [cd.InputSectionDefinition("CONTROL", [V("VALUE", 1)])])
    ]).create_object()
    with ConfigurationTransaction(nested):
        assert nested["OUTER"]["CONTROL"]["VALUE"]() == 1

    section = nested["OUTER"]["CONTROL"]
    section_definition = section._definition
    assert not section_definition.is_option
    assert section_definition["VALUE"].is_option

    assert "VALUE" in section
    assert section["VALUE"]() == 1
    assert "EXTRA" not in section
    section["VALUE"].set_dangerous("not-an-integer")
    assert section["VALUE"].is_dangerous()

    dangerous = DangerousValue("unchecked")
    assert ConfigurationTransaction.current(section) is None
    with ConfigurationTransaction(section) as transaction:
        assert ConfigurationTransaction.current(section["VALUE"]) is transaction
        with transaction.savepoint() as savepoint:
            section.stage_value(transaction, "EXTRA", dangerous, unknown="add")
            assert "VALUE" in section
            assert "EXTRA" in section
            assert "MISSING" not in section
            assert section["EXTRA"].is_dangerous()
            savepoint.rollback()
    assert "EXTRA" not in section
    assert ConfigurationTransaction.current(section) is None



def test_option_result_state_survives_rollback_and_pickle():
    definition = cd.InputParametersDefinition.definition_from_dict(
        {"CONTROL": [V("VALUE", 1, result_is_visible=True)]}
    )
    section = definition.create_object().CONTROL
    option = section.VALUE
    assert option.result == 1
    assert option.default_value == 1

    option.result = None
    assert option.result is None
    assert option.default_value is None
    with ConfigurationTransaction(section) as transaction:
        with transaction.savepoint() as savepoint:
            option.stage(transaction, 2)
            assert option.result == 2
            savepoint.rollback()
    assert option.result is None

    option.clear_result()
    assert option.result == 1
    with ConfigurationTransaction(section) as transaction:
        with transaction.savepoint() as savepoint:
            option.stage(transaction, 3)
            assert option.result == 3
            savepoint.rollback()
    assert option.result == 1
    assert pickle.loads(pickle.dumps(option)).result == 1
    option.result = 4
    option.set(5)
    assert option.result == 5
    assert option.default_value == 1


def test_parse_validation_uses_parsed_input(tmp_path):
    seen = []

    def parsed_keywords(section, why):
        if why == "parse":
            seen.append(ConfigurationTransaction.parsed_values(section))
            if section.MODE() == 7:
                raise RuntimeError("parsed value rejected")

    definition = cd.InputParametersDefinition(
        [cd.InputSectionDefinition("CONTROL", [V("MODE", 1)], validators=parsed_keywords)]
    )
    parameters = definition.create_object()
    section = parameters.CONTROL
    section.set(validation_reason="parse", MODE=2)
    assert section.MODE() == 2 and seen == [None]

    values = definition.parse("CONTROL MODE=5")
    with ConfigurationTransaction.use(parameters, why="parse") as transaction:
        parameters.set(values)
        section.set(MODE=6)
        with transaction.savepoint() as savepoint:
            section.clear()
            assert ConfigurationTransaction.parsed_values(section) is None
            savepoint.rollback()
        assert ConfigurationTransaction.parsed_values(section) is values["CONTROL"]
    assert section.MODE() == 6 and seen[-1] is values["CONTROL"]
    assert ConfigurationTransaction.parsed_values(section) is None

    with pytest.raises(RuntimeError, match="parsed value rejected"):
        parameters.read_from_file(io.StringIO("CONTROL\n\tMODE=7\n"))
    assert section.MODE() == 6
    assert ConfigurationTransaction.current(parameters) is None

    source = tmp_path / "source.inp"
    source.write_text("CONTROL MODE=8")
    with pytest.raises(RuntimeError, match="rollback"):
        with ConfigurationTransaction(parameters, why="parse"):
            parameters.read_from_file(source)
            assert parameters.original_filename == str(source)
            raise RuntimeError("rollback")
    assert section.MODE() == 6 and parameters.original_filename is None


def test_section_assignment_accepts_read_only_mappings_and_preserves_input():
    definition = cd.InputParametersDefinition([
        cd.InputSectionDefinition("CONTROL", [V("MODE", 1)]),
        cd.InputSectionDefinition("REPEATED", [V("MODE", 1)], is_repeated=True),
    ])
    parameters = definition.create_object()
    values = {"MODE": 2}
    readonly = MappingProxyType(values)
    parameters.set({"CONTROL": readonly})
    assert parameters.CONTROL.MODE() == 2

    parameters.CONTROL.set(readonly, MODE=3)
    assert parameters.CONTROL.MODE() == 3
    assert values == {"MODE": 2}

    parameters.REPEATED.set(MappingProxyType({0: readonly}))
    assert parameters.REPEATED[0].MODE() == 2
    parameters.REPEATED.set([{"MODE": 4}])
    assert parameters.REPEATED[0].MODE() == 4

    with pytest.raises(ValueError, match="Only a mapping"):
        parameters.CONTROL.set([("MODE", 5)])
    assert parameters.CONTROL.MODE() == 3


def test_dangerous_values_without_native_mixed_grammar():
    definition = ValueDefinition("VALUE", int)
    option = definition.create_object()
    option.set(DangerousValue("not an integer"))
    assert option() == "not an integer"
    output = io.StringIO()
    definition.write_value(output, option, option(unpack=False))
    assert output.getvalue() == '"not an integer"'

    option.set("invalid integer", retain_invalid="all", report_invalid="ignore")
    assert option.is_dangerous()
    assert option() == "invalid integer"
    output = io.StringIO()
    definition.write_value(output, option, option(unpack=False))
    assert output.getvalue() == '"invalid integer"'


@pytest.mark.parametrize("text", [
    "TASK BSF KA=invalid HFF EXTRA=invalid TITLE=A=B UNKNOWN",
    "TASK HFF KA = invalid EXTRA=invalid TITLE=A=B UNKNOWN BSF",
])
def test_dangerous_parsing_preserves_item_identity(text):
    definition = cd.InputParametersDefinition.definition_from_dict({"TASK": [
        V("TASK", gt.Keyword("BSF"), name_in_grammar=False),
        V("HFF", False),
        V("KA", gt.SetOf(float, length=3)),
        V("TITLE", gt.QString.I),
    ]})
    values = definition.parse(text, allow_dangerous=True)["TASK"]
    invalid = values.pop("KA")
    assert isinstance(invalid, DangerousValue) and invalid.value == "invalid"
    assert values == {
        "TASK": "BSF", "HFF": True, "EXTRA": "invalid",
        "TITLE": "A=B", "UNKNOWN": True,
    }


@pytest.mark.parametrize("force_order", [False, True])
def test_cached_grammar_invalidation_and_pickle(force_order):
    definition = cd.InputParametersDefinition.definition_from_dict(
        {"CONTROL": [V("REQUIRED", int, is_optional=True), V("MODE", 1)]}
    )
    section = definition["CONTROL"]
    section.force_order = force_order
    original = definition.grammar()
    hits = []

    def record(grammar):
        grammar.add_parse_action(lambda *_args: hits.append(True))

    option = section["MODE"]
    option.add_grammar_hook(record)
    with_hook = definition.grammar()
    assert with_hook is not original
    definition.parse("CONTROL MODE=2")
    assert hits
    observed = len(hits)
    option.remove_grammar_hook(record)
    without_hook = definition.grammar()
    assert without_hook is not with_hook
    assert definition.parse("CONTROL MODE=3").to_dict() == {"CONTROL": {"MODE": 3}}
    assert len(hits) == observed

    section_grammar = section.grammar()
    section_grammar.parse_string("CONTROL MODE=2", parse_all=True)
    assert "_grammar_cache" in definition.__dict__ and "_grammar_cache" in section.__dict__
    restored = pickle.loads(pickle.dumps(definition))
    assert "_grammar_cache" not in restored.__dict__
    assert "_grammar_cache" not in restored["CONTROL"].__dict__
    new_root, new_section = restored.grammar(), restored["CONTROL"].grammar()
    assert new_root is restored.grammar() and new_root is not without_hook
    assert new_section is restored["CONTROL"].grammar() and new_section is not section_grammar
    assert restored.parse("CONTROL MODE=2").to_dict() == {"CONTROL": {"MODE": 2}}

    leaf = section["REQUIRED"]
    leaf_grammar = leaf.grammar()
    leaf.is_optional = False
    assert definition.grammar() is without_hook
    definition.clear_grammar_cache()
    assert definition.grammar() is not without_hook
    assert section.grammar() is not section_grammar
    assert leaf.grammar() is not leaf_grammar
    with pytest.raises(pp.ParseBaseException):
        definition.parse("CONTROL MODE=2")

    incomplete_grammar = definition.grammar(allow_incomplete=True)
    strict_grammar = definition.grammar()
    dangerous = definition.grammar(allow_dangerous=True)
    assert len({id(strict_grammar), id(incomplete_grammar), id(dangerous)}) == 3
    assert definition.grammar() is strict_grammar
    assert definition.grammar(allow_incomplete=True) is incomplete_grammar
    assert definition.grammar(allow_dangerous=True) is dangerous
    assert definition.copy().grammar() is not strict_grammar

    for _ in range(2):
        assert definition.read_from_string("CONTROL REQUIRED=2 MODE=3").to_dict() == {"CONTROL": {"REQUIRED": 2, "MODE": 3}}
        with pytest.raises(pp.ParseBaseException):
            strict_grammar.parse_string("CONTROL MODE=2", parse_all=True)
        with pytest.warns(DataValidityError, match="CONTROL.REQUIRED") as issues:
            parsed = definition.parse_return(
                incomplete_grammar.parse_string("CONTROL MODE=2", parse_all=True)
            )
        assert len(issues) == 1
        assert parsed.to_dict() == {"CONTROL": {"MODE": 2}}


def test_incomplete_parse_policy_survives_delayed_and_nested_validation():
    definition = cd.InputParametersDefinition.definition_from_dict(
        {"CONTROL": [V("REQUIRED", int, is_optional=lambda _option: False), V("MODE", 1)]}
    )
    values = definition.parse("CONTROL MODE=2", allow_incomplete=True)
    parameters = definition.create_object()

    # The parse call has finished; its policy must travel with the values.
    with pytest.warns(DataValidityError, match="CONTROL.REQUIRED") as issues:
        parameters.set(values, validation_reason="parse")
    assert len(issues) == 1
    assert parameters.CONTROL.MODE() == 2
    assert ConfigurationTransaction.current(parameters) is None
    assert ConfigurationTransaction.parsed_values(parameters.CONTROL) is None

    # Merging keyword assignments must preserve the section's parse metadata.
    with pytest.warns(DataValidityError, match="CONTROL.REQUIRED") as issues:
        parameters.CONTROL.set(values["CONTROL"], MODE=3, validation_reason="parse")
    assert len(issues) == 1
    assert parameters.CONTROL.MODE() == 3
    assert ConfigurationTransaction.parsed_values(parameters.CONTROL) is None

    strict = definition.create_object()
    validated = []

    def validate_nested(_section, why):
        if why == "parse":
            with pytest.raises(pp.ParseBaseException, match="CONTROL.REQUIRED"):
                strict.read_from_file(io.StringIO("CONTROL MODE=9"))
            validated.append(True)

    outer_definition = cd.InputParametersDefinition(
        [cd.InputSectionDefinition(
            "CONTROL", [V("REQUIRED", int, is_optional=False, is_required=False), V("MODE", 1)],
            validators=validate_nested,
        )]
    )
    with pytest.warns(DataValidityError, match="CONTROL.REQUIRED") as issues:
        outer = outer_definition.read_from_string("CONTROL MODE=2", allow_incomplete=True)
    assert len(issues) == 1
    assert validated == [True]
    assert strict.CONTROL.MODE() == 1
    assert ConfigurationTransaction.current(strict) is None
    assert ConfigurationTransaction.current(outer) is None


@pytest.mark.parametrize("cross_section", [False, True])
def test_conditional_length(cross_section):
    def mode_is_one(option):
        section = option._container
        source = section._get_root_container()["SECTION_B"] if cross_section else section
        return source["MODE"]() == 1

    members = [
        V("OTHER", 1),
        V("VALUES", gt.Array(int), is_optional=True),
        V("NVALUES", Length("VALUES"), condition=mode_is_one,
          is_optional=length_is_optional, is_required=False),
    ]
    name = "SECTION_A" if cross_section else "CONTROL"
    sections = {name: members}
    if cross_section:
        sections["SECTION_B"] = [V("MODE", 1)]
    else:
        members.append(V("MODE", 1))
    definition = cd.InputParametersDefinition.definition_from_dict(sections)

    def read(values, mode, **kwargs):
        selector = f"\nSECTION_B MODE={mode}" if cross_section else f" MODE={mode}"
        return definition.read_from_string(f"{name} OTHER=1 {values}{selector}", **kwargs)[name]

    active = read("VALUES=1 2 3 NVALUES=3", 1)
    assert active.NVALUES() == 3 and ConfigurationTransaction.parsed_values(active) is None
    assert "NVALUES=3" in active.to_string()
    with pytest.warns(DataValidityError):
        read("VALUES=1 2 3 NVALUES=2", 1)
    for count in (2, 3):
        with pytest.raises(pp.ParseBaseException):
            read(f"VALUES=1 2 3 NVALUES={count}", 2)
    with pytest.raises(pp.ParseBaseException, match="Missing non-optional input item"):
        read("VALUES=1 2 3", 1)
    with pytest.warns(DataValidityError, match=f"Missing non-optional input item {name}.NVALUES") as issues:
        incomplete = read("VALUES=1 2 3", 1, allow_incomplete=True)
    assert len(issues) == 1
    assert incomplete.NVALUES() == 3 and ConfigurationTransaction.parsed_values(incomplete) is None
    with pytest.raises(pp.ParseBaseException, match="Missing non-optional input item"):
        read("VALUES=1 2 3", 1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DataValidityError)
        for mode in (1, 2):
            absent = read("", mode)
            assert "NVALUES=" not in absent.to_string()
            assert absent["NVALUES"]() is None and ConfigurationTransaction.parsed_values(absent) is None
        inactive = read("VALUES=1 2 3", 2)
    assert inactive["NVALUES"]() == 3 and "NVALUES" not in inactive.to_string()


def test_local_condition_result():
    reason = NotAllowed("inactive here")
    seen = []

    def condition(item):
        seen.append(item)
        return reason

    definition = cd.InputParametersDefinition.definition_from_dict({
        "ENERGY": [V("A", 1, condition=condition), V("B", 2)],
    })
    section = definition.create_object()["ENERGY"]
    option = section["A"]
    assert section["B"].is_allowed() is True
    assert option.is_allowed() is reason
    with pytest.raises(AttributeError, match="inactive here"):
        section.A
    assert seen == [option, option]


@pytest.mark.parametrize("repeated", [False, True])
def test_explicit_state_preserves_inactive_options(repeated):
    def active(option):
        return option._container["MODE"]() == 1

    definition = cd.InputParametersDefinition([
        cd.InputSectionDefinition(
            "CONTROL", [
                V("MODE", 1),
                V("VALUE", 5, condition=active),
                V("SAME", 3, condition=active),
                V("UNSET", 9, condition=active),
            ], is_repeated=repeated,
        ),
    ])
    parameters = definition.create_object()
    values = {"VALUE": 7, "SAME": 3}
    parameters.set({"CONTROL": [values] if repeated else values})
    section = parameters["CONTROL"][0] if repeated else parameters["CONTROL"]
    section.MODE = 2

    explicit = {"MODE": 2, **values}
    effective = {"MODE": 2}
    assert parameters.as_dict(only_changed="explicit") == {
        "CONTROL": [explicit] if repeated else explicit
    }
    assert parameters.as_dict(only_changed=False) == {
        "CONTROL": [effective] if repeated else effective
    }
    native = parameters.to_string(validate=False)
    assert all(f"{name}=" not in native for name in ("VALUE", "SAME", "UNSET"))

    copied = parameters.copy(copy_values=True)
    assert copied.as_dict(only_changed="explicit") == parameters.as_dict(only_changed="explicit")
    assert copied.to_string(validate=False) == native
    copied_section = copied["CONTROL"][0] if repeated else copied["CONTROL"]
    if not repeated:
        assert section.copy().as_dict(only_changed="explicit") == explicit

    copied_section.MODE = 1
    assert copied_section.VALUE() == 7
    assert copied_section.SAME.is_set()
    assert not copied_section.UNSET.is_set()
    assert section.MODE() == 2


def test_repeated_section_condition_context():
    seen = []

    def condition(item):
        seen.append((item, item._container))
        return True

    section = cd.InputSectionDefinition("ROWS", [V("VALUE", 1)], is_repeated=True)
    section.condition = condition
    definition = cd.InputParametersDefinition([section])
    parameters = definition.create_object()
    rows = parameters["ROWS"]
    rows.set([{"VALUE": 2}, {"VALUE": 3}])
    seen.clear()
    assert parameters.ROWS is rows
    assert seen == [(rows, parameters)]
    seen.clear()
    parameters.to_string(validate=False)
    assert seen == [(rows[0], rows), (rows[1], rows)]


def _switch_schema(members, *, ordered=True, name="ENERGY", **kwargs):
    section = cd.InputSectionDefinition(name, members, force_order=ordered, **kwargs)
    section.custom_class = None
    schema = cd.InputParametersDefinition([section])
    schema.custom_class = None
    return schema


def _assert_speculative_parses(schema, *sources):
    with schema.grammar().acquire() as grammar:
        alternatives = (grammar ^ pp.Literal("!"), (grammar + pp.Literal("!")) | grammar)
        for source in sources:
            expected = alternatives[0].parse_string(source, parse_all=True).as_list()
            for candidate in (alternatives[1], grammar):
                assert_equal(candidate.parse_string(source, parse_all=True).as_list(), expected)


def test_switch():
    definition = _switch_schema([
        V("A", 1),
        *switch("A", {
            1: [V("B", 2, is_optional=True), V("D", 3, is_optional=True),
                V("C", 1, is_optional=True)],
            2: ["C", V("E", 1, is_optional=True), "B"],
            3: V("F", 4, is_optional=True),
        }),
    ])
    grammar = definition.grammar()

    cases = (
        ("A=2 C=4 E=2 B=6", {"A": 2, "C": 4, "E": 2, "B": 6}),
        ("A=1 B=5 D=3 C=5", {"A": 1, "B": 5, "D": 3, "C": 5}),
        ("A=2 B=7", {"A": 2, "B": 7}),
        ("A=3 F=4", {"A": 3, "F": 4}),
        ("A=3", {"A": 3}),
        ("A=2", {"A": 2}),
    )
    for index in (2, 4, 5):
        source, expected = cases[index]
        assert_parse("ENERGY " + source, {"ENERGY": expected}, grammar)

    for source in (
        "A=1 D=2 B=3", "A=1 B=5 D=3 C=5 B=6", "A=1 B=5 D=3 C=5 E=6",
        "A=2 B=5 C=4 E=3", "A=2 D=2", "A=4 F=3",
    ):
        assert_not_valid("ENERGY " + source, grammar)

    # Reuse the compiled grammar across successful and failing branch changes.
    assert_parse("ENERGY A=1\n\tD=4", {"ENERGY": {"A": 1, "D": 4}}, grammar)
    assert_not_valid("ENERGY A=1 E=4", grammar)
    assert_parse("ENERGY A=2\n\tE=5", {"ENERGY": {"A": 2, "E": 5}}, grammar)

    definition["ENERGY"]["F"].is_optional = False
    definition["ENERGY"]["F"].clear_grammar_cache()
    assert_not_valid("ENERGY A=3", definition.grammar())

    for name in ("B", "C", "D", "E"):
        definition["ENERGY"][name].is_optional = False
    definition.clear_grammar_cache()
    grammar = definition.grammar()
    for source in ("A=2 B=2", "A=1 B=2", "A=1 B=2 D=3"):
        assert_not_valid("ENERGY " + source, grammar)

    for source, expected in (cases[0], cases[1], cases[3]):
        section = definition.read_from_string("ENERGY " + source)["ENERGY"]
        assert section.to_dict() == expected
        assert section.to_dict(only_changed="explicit") == expected
        assert sum(item.name == "B" for item in section.values()) == 1
        assert section["B"].is_allowed() is (expected["A"] in (1, 2))
        assert section.to_string() == "ENERGY\n" + "".join(
            f"\t{name}={value}\n" for name, value in expected.items())

    section = definition.read_from_string("ENERGY " + cases[1][0])["ENERGY"]
    shared = section["B"]
    section.A = 2
    assert section["B"] is shared
    assert section.to_dict() == {"A": 2, "B": 5, "C": 5, "E": 1}
    with pytest.raises(DataValidityError, match="Unknown variant"):
        section["A"].set(4, retain_invalid="typed")
    section["A"].set(4, retain_invalid="typed", report_invalid="ignore")
    assert section["A"]() == 4 and not shared.is_allowed()


def test_composite_switch_native_names_and_runtime_copy():
    definition = _switch_schema([V("MODE", str), *switch("MODE", {
        "ALIAS_MODE": "TEXT",
        "TEXT": ["A_text"],
        "DECLARED": V(("A_text", "ALIAS"), str, written_name="A"),
        "INT": V("A_int", int, written_name="A"),
        "EMPTY": [],
    })])
    configuration = definition.read_from_string("ENERGY MODE=ALIAS_MODE A=hello")
    section = configuration["ENERGY"]
    text = section["A_text"]
    assert text() == "hello"
    assert not section["A_int"].is_allowed()
    with pytest.raises(KeyError):
        section.get_member("A", unknown=None)
    section.MODE = "INT"
    section.A_int = 42
    expected = {"MODE": "INT", "A_text": "hello", "A_int": 42}
    assert section.to_dict(only_changed="explicit") == expected
    assert "A=42" in section.to_string()
    copied = configuration.copy()["ENERGY"]
    assert copied.to_dict(only_changed="explicit") == expected
    copied.MODE = "TEXT"
    assert copied["A_text"]() == "hello"
    section.MODE = "DECLARED"
    assert section["A_text"] is text and text() == "hello"
    section.MODE = "EMPTY"
    assert not text.is_allowed()
    assert "A=" not in section.to_string()
    assert_not_valid("ENERGY MODE=UNKNOWN", definition.grammar())

    schema = definition.copy()
    schema.custom_class = schema["ENERGY"].custom_class = None
    assert tuple(schema["ENERGY"]["A_text"].all_names) == ("A_text", "ALIAS", "A")
    restored = schema.read_from_string("ENERGY MODE=INT A=7").ENERGY
    assert restored.A_int() == 7
    assert restored.get_member("ALIAS") is restored["A_text"]
    for mode in ("ALIAS_MODE", "TEXT", "DECLARED"):
        assert definition.read_from_string(f"ENERGY MODE={mode} A=hello").ENERGY.A_text() == "hello"


@pytest.mark.parametrize("ordered", (False, True))
@pytest.mark.parametrize("kind", ("option", "section", "plain-section"))
def test_conditional_presence_and_structure(ordered, kind):
    def condition(item):
        if item._container["MODE"]() == 1:
            return True
        return NotAllowed("inactive") if kind == "option" else False

    if kind == "option":
        member, raw, expected = V("B", int, is_optional=False, condition=condition), "B=7", 7
    else:
        member = cd.InputSectionDefinition("INNER", [V("X", int)], is_optional=False, condition=condition)
        member.custom_class = None
        raw, expected = "INNER X=7", {"X": 7}
    name = member.name
    structural = kind != "plain-section"
    members = switch("MODE", {1: member, 2: [], 3: [name]}) if structural else (member,)
    schema = _switch_schema([V("MODE", int), *members], ordered=ordered)
    source = f"ENERGY {raw} MODE=1" if not ordered and kind == "option" else f"ENERGY MODE=1 {raw}"
    section = schema.read_from_string(source)["ENERGY"]
    assert section.to_dict() == {"MODE": 1, name: expected}
    item = section[name]
    assert item.is_allowed()
    for mode in (2, 3):
        inactive = schema.read_from_string(f"ENERGY MODE={mode}")["ENERGY"][name]
        assert not inactive.is_allowed()
        assert inactive.is_structurally_allowed() == (not structural or mode == 3)
    with pytest.raises(pp.ParseBaseException):
        schema.read_from_string("ENERGY MODE=1")
    if structural:
        for incomplete in (False, True):
            with pytest.raises(pp.ParseBaseException):
                schema.read_from_string(f"ENERGY MODE=2 {raw}", allow_incomplete=incomplete)
        section.MODE = 2
        assert item.is_allowed() is False
    if kind == "option":
        section.MODE = 3
        assert isinstance(item.is_allowed(), NotAllowed) and item() == 7
        assert "B=" not in section.to_string()
        supplied = schema.read_from_string("ENERGY MODE=3 B=7")["ENERGY"]
        assert supplied.to_dict(only_changed="explicit") == {"MODE": 3, "B": 7}
        assert supplied.to_dict() == {"MODE": 3}
    section.MODE = 1
    assert section[name] is item and section.to_dict() == {"MODE": 1, name: expected}
    copied = schema.copy()
    copied.custom_class = copied["ENERGY"].custom_class = None
    if kind != "option":
        copied["ENERGY"][name].custom_class = None
    assert copied.read_from_string(source)["ENERGY"][name].is_allowed()
    with pytest.raises(pp.ParseBaseException):
        copied.read_from_string("ENERGY MODE=1")


@pytest.mark.parametrize("branches", (
    {1: ["unknown"]},
    {1: [V("A", int), "A"]},
    {1: V("A", int), 2: V("A", int)},
    {"one": "two", "two": "one"},
))
def test_invalid_switch_declarations(branches):
    with pytest.raises(ValueError):
        switch("MODE", branches)


def test_switch_absent_selector():
    definition = _switch_schema([V("MODE", int), *if_defined(
        "MODE", V("A", int, is_optional=False), V("B", int, is_optional=False)
    )])
    section = definition.read_from_string("ENERGY B=7")["ENERGY"]
    assert section["B"]() == 7 and section["B"].is_allowed()
    section = definition.read_from_string("ENERGY MODE=0 A=9")["ENERGY"]
    assert section["A"]() == 9 and not section["B"].is_allowed()
    # Parsing the first layout again must not inherit the previous selector.
    assert definition.read_from_string("ENERGY B=8")["ENERGY"]["B"]() == 8


@pytest.mark.parametrize("absent_branch", (False, True))
def test_switch_transformed_optional_selector(absent_branch):
    def transform(value):
        if value is None:
            return 2 if absent_branch else None
        return int(value[0])

    definition = _switch_schema([
        V("MODE", gt.Array(int, length=2), is_optional=True),
        *switch("MODE", {1: V("B", int, is_optional=False), 2: []}, transform),
        V("TAIL", int),
    ])
    section = definition.create_object()["ENERGY"]
    assert not section["B"].is_allowed()
    grammar = definition.grammar(allow_incomplete=not absent_branch)
    assert_parse("ENERGY MODE=1 9 B=7 TAIL=4",
                 {"ENERGY": {"MODE": as_array([1, 9]), "B": 7, "TAIL": 4}}, grammar)
    assert_parse("ENERGY TAIL=4", {"ENERGY": {"TAIL": 4}}, grammar)
    section.set({"MODE": [1, 9], "B": 7, "TAIL": 4})
    assert section["B"].is_allowed()
    definition["ENERGY"]["MODE"].default_value = as_array([2, 9])
    definition.clear_grammar_cache()
    assert_parse("ENERGY TAIL=4", {"ENERGY": {"TAIL": 4}}, definition.grammar())
    section["MODE"].clear()
    assert not section["B"].is_allowed()


def test_switch_selector_transform_errors_are_not_hidden():
    def transform(value):
        if value is None:
            raise AttributeError("no supplied value")
        if value == 0:
            raise ValueError("broken transform")
        return value

    control, _ = switch("MODE", {1: V("A", int)}, transform)
    with pytest.raises(AttributeError, match="no supplied value"):
        control.select_branch(None)
    assert control.select_branch(1) == ("A",)
    assert control.select_branch(2) is None
    with pytest.raises(ValueError, match="broken transform"):
        control.select_branch(0)


@pytest.mark.parametrize("repeated,default,transform,cases", [
    ("REPEATED", None, lambda value: None if value is None else int(value.sum()),
     (("MODE=1 MODE=2 A=7", "A"), ("MODE=2 MODE=3 B=7", "B"))),
    ("DEFAULTDICT", 2, lambda value: None if value is None else sum(value.values()),
     (("A=7", "A"), ("MODE=2 MODE2=3 B=7", "B"))),
])
def test_switch_repeated_selector(repeated, default, transform, cases):
    schema = _switch_schema([
        V("MODE", int, is_repeated=repeated, default_value=default,
          is_optional=default is not None),
        *switch("MODE", {2 if default is not None else 3: V("A", int), 5: V("B", int)}, transform),
    ])
    for source, active in cases:
        section = schema.read_from_string("ENERGY " + source)["ENERGY"]
        assert section[active].is_allowed() and section[active]() == 7
        assert not section["B" if active == "A" else "A"].is_allowed()


@pytest.mark.parametrize("kind,raw,first,selected,dangerous", [
    (int, "TEXT", 1, "TEXT", True),
    (gt.Keyword("ONE", "TWO", aliases={"ALIAS": "TWO"}), "ALIAS", "ONE", "TWO", False),
])
def test_switch_converted_selector(kind, raw, first, selected, dangerous):
    schema = _switch_schema([
        V("MODE", kind),
        *switch("MODE", {first: V("A", int), selected: V("B", int)}),
    ])
    section = schema.read_from_string(f"ENERGY MODE={raw} B=7", allow_dangerous=dangerous)["ENERGY"]
    assert section["MODE"].is_dangerous() == dangerous and section["MODE"]() == selected
    assert section["B"].is_allowed() and section["B"]() == 7


@pytest.mark.parametrize("kind", ("option", "section", "repeated"))
def test_switch_inactive_state_and_expert_export(kind):
    if kind == "option":
        member, row, native = V("ROW", int), 7, "ROW=7"
    else:
        member = cd.InputSectionDefinition("ROW", [V("VALUE", int)], is_repeated=kind == "repeated")
        row, native = {"VALUE": 7}, "VALUE=7"
        if kind == "repeated":
            row = [row]
    schema = _switch_schema([V("MODE", 2), *switch("MODE", {1: member, 2: []})],
                            name="CONTROL", ordered=False, is_expert=True)
    root = schema.create_object()
    section = root["CONTROL"]
    section.set({"MODE": 1, "ROW": row})
    value = section["ROW"]
    assert section.to_dict() == {"MODE": 1, "ROW": row}
    assert value.has_any_value(include_inactive=False) and value.is_changed(include_inactive=False)
    section.MODE = 2
    assert value.has_any_value() and value.is_changed()
    assert not value.has_any_value(include_inactive=False) and not value.is_changed(include_inactive=False)
    assert section.is_changed() and not section.is_changed(include_inactive=False)
    assert section.to_dict() == {"MODE": 2}
    explicit = {"MODE": 2, "ROW": row}
    assert section.to_dict(only_changed="explicit") == explicit
    assert section.copy().to_dict(only_changed="explicit") == explicit
    duplicate = schema.create_object()
    duplicate.set({"CONTROL": explicit})
    assert duplicate.copy().to_dict(only_changed="explicit") == {"CONTROL": explicit}
    assert duplicate.to_dict(only_changed=False) == {"CONTROL": {"MODE": 2}}
    assert "CONTROL" not in root.to_string(validate=False)
    section.MODE = 1
    assert section.to_dict() == {"MODE": 1, "ROW": row}
    assert native in root.to_string(validate=False)


def test_switch_gathered_selector():
    definition = _switch_schema([
        *gather(V("HEAD", int), V("MODE", int)),
        *switch("MODE", {1: V("B", int, is_optional=False), 2: []}),
        V("TAIL", int),
    ])
    for schema in (definition, definition.copy()):
        schema.custom_class = schema["ENERGY"].custom_class = None
        for source, expected in (
            ("HEAD MODE=9 1 B=7 TAIL=4", {"HEAD": 9, "MODE": 1, "B": 7, "TAIL": 4}),
            ("HEAD MODE=9 2 TAIL=4", {"HEAD": 9, "MODE": 2, "TAIL": 4}),
        ):
            section = schema.read_from_string("ENERGY " + source)["ENERGY"]
            assert section.to_dict() == expected
            assert schema.read_from_string(section.to_string())["ENERGY"].to_dict() == expected


@pytest.mark.parametrize("reverse", (False, True))
def test_switch_owned_selector_is_rejected(reverse):
    switches = [switch("MODE", {1: V("SUBMODE", int), 2: []}),
                switch("SUBMODE", {1: V("X", int), 2: []})]
    if reverse:
        switches.reverse()
    with pytest.raises(ValueError, match="Invalid selector SUBMODE"):
        cd.InputParametersDefinition.definition_from_dict({
            "ENERGY": [V("MODE", int), *(member for group in switches for member in group)],
        })


@pytest.mark.parametrize("finalized", (False, True))
def test_switch_layout_changes_require_schema_copy(finalized):
    section = cd.InputSectionDefinition("ENERGY", [
        V("MODE", 1), *switch("MODE", {1: V("B", int), 2: []}), V("UNRELATED", int),
    ])
    if finalized:
        cd.InputParametersDefinition("TEST", [section]).create_object()
    # Independent definitions may still be edited using the ordinary API.
    section.copy_member("UNRELATED")
    section.remove("UNRELATED")
    section["OTHER"] = V("OTHER", int)
    with pytest.raises(ValueError, match="internal identities"):
        section["OTHER"] = V("B", int)
    with pytest.raises(ValueError, match="Copy the schema"):
        section.remove("B")
    with pytest.raises(ValueError, match="Copy the schema"):
        section.copy_member("B")
    with pytest.raises(ValueError, match="Copy the schema"):
        section["MODE"] = V("MODE", 2)
    copied_section = section.copy()
    assert copied_section["B"].structural_owner is copied_section["_SWITCH_MODE"]
    assert copied_section["B"].structural_owner is not section["B"].structural_owner
    with pytest.raises(ValueError, match="without its structural owner"):
        copied_section.copy(remove=["_SWITCH_MODE"])
    duplicate = cd.InputParametersDefinition("TEST", [copied_section])
    assert duplicate.create_object()["ENERGY"]["B"].is_allowed()
    plain = cd.InputSectionDefinition("PLAIN", [V("MODE", 1)])
    with pytest.raises(ValueError, match="Copy the schema"):
        plain["B"] = section["B"]


@pytest.mark.parametrize("packrat", (False, True))
@pytest.mark.parametrize("repeated", (False, True))
def test_switch_grammar_backtracking_and_multiple_controls(packrat, repeated, without_pyparsing_memoization):
    if packrat:
        pp.ParserElement.enable_packrat()
    schema = _switch_schema([
        V("MODE", 1), *switch("MODE", {1: V("A", int), 2: V("B", int), 3: []}),
        V("NEXT", 1), *switch("NEXT", {1: V("C", int, is_optional=False), 2: V("D", int, is_optional=False)}),
    ], is_repeated=repeated, repeated_delimiter=";" if repeated else None)
    if not repeated:
        schema["ENERGY"].delimiter = pp.Suppress(",")
    cases = [("ENERGY MODE=2 B=8 NEXT=2 D=9", {"MODE": 2, "B": 8, "NEXT": 2, "D": 9}),
             ("ENERGY A=4 C=7", {"MODE": 1, "A": 4, "NEXT": 1, "C": 7})]
    if repeated:
        cases = [(cases[0][0] + "; A=4 C=7", [value for _, value in cases])]
    else:
        cases.append(("ENERGY MODE=3 C=7", {"MODE": 3, "NEXT": 1, "C": 7}))
        cases = [(source.replace(" ", ","), expected) for source, expected in cases]
        for source in ("ENERGY,A=4 C=7", "ENERGY,MODE=3 C=7", "ENERGY,,A=4,C=7"):
            assert_not_valid(source, schema.grammar())
    _assert_speculative_parses(schema, *(source for source, _ in cases))
    for source, expected in cases:
        assert schema.read_from_string(source)["ENERGY"].to_dict() == expected


@pytest.mark.parametrize("cache", (False, 128, None), ids=("no-cache", "bounded", "unbounded"))
@pytest.mark.parametrize("count_in_branch", (False, True))
def test_switch_with_dependent_count_across_speculative_occurrences(cache, count_in_branch, without_pyparsing_memoization):
    if cache is not False:
        pp.ParserElement.enable_packrat(cache_size_limit=cache)
    count = V("N", int, is_optional=False)
    data = V("DATA", int, is_repeated=True, repeated_count="N", is_optional=False)
    prefix = [] if count_in_branch else [count]
    active = [count, data] if count_in_branch else [data]
    schema = _switch_schema([*prefix, V("MODE", 1), *switch("MODE", {1: active, 2: []})],
                            is_repeated=True, repeated_delimiter=";")
    source = "ENERGY N=2 DATA=7 DATA=8; N=1 DATA=9; "
    source += "MODE=2" if count_in_branch else "N=3 MODE=2"
    _assert_speculative_parses(schema, source)
    rows = schema.read_from_string(source)["ENERGY"]
    assert len(rows) == 3
    assert_equal(rows[0]["DATA"](all_values=True), [7, 8])
    assert_equal(rows[1]["DATA"](all_values=True), [9])
    assert not rows[2]["DATA"].is_allowed()

