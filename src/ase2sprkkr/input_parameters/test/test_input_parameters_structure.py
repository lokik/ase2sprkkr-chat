import io
import re
import warnings
import pickle
from types import MappingProxyType

import numpy as np
import pyparsing as pp
import pytest

from ...common import grammar_types as gt
from ...common.configuration_definitions import NotAllowed, VirtualDefinition, gather, switch
from ...common.configuration_transaction import ConfigurationTransaction, PostChangeHookError
from ...common.generated_configuration_definitions import GeneratedValueDefinition, Length
from ...common.native_preset_io import preset_read_context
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


@pytest.mark.parametrize("explicit_native_alias", (False, True))
def test_written_name_is_only_a_native_name(explicit_native_alias):
    names = ("INTERNAL", "ALIAS", "NATIVE") if explicit_native_alias else ("INTERNAL", "ALIAS")
    schema = cd.InputParametersDefinition.definition_from_dict({"ENERGY": [V(names, int, written_name="NATIVE")]})
    for name in ("INTERNAL", "ALIAS", "NATIVE"):
        section = schema.read_from_string(f"ENERGY {name}=7").ENERGY
        assert section["INTERNAL"]() == 7 and "NATIVE=7" in section.to_string()
    assert section.get_member("ALIAS") is section.ALIAS is section["INTERNAL"]
    for reserved in ("ALIAS", "native"):
        with pytest.raises(TypeError):
            section.add(reserved, 8)
    if explicit_native_alias:
        assert section.get_member("NATIVE") is section.NATIVE is section["INTERNAL"]
    else:
        with pytest.raises(KeyError):
            section.get_member("NATIVE", unknown=None)
        with pytest.raises(AttributeError):
            section.NATIVE


def test_gather():
    definition = cd.InputParametersDefinition.definition_from_dict({"ENERGY": [
        V("GRID", gt.SetOf(int, length=1), fixed_value=3), *gather(V("A", 1), V("B", 2)), V("C", 3),
    ]})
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


def test_length():
    definition = cd.InputParametersDefinition.definition_from_dict({"ENERGY": [
        V("A", 1),
        V("NK", Length("K1", "K2", type=gt.Integer(max=3))).copy(validators=(_copy_validator,)),
        V("K1", gt.Array(int), is_optional=True), V("K2", gt.Array(int), is_optional=True),
        V("NOT_STORED", int, is_stored=False, is_optional=False, is_required=False),
        GeneratedValueDefinition("GENERATED", _generated_one),
    ]})
    section_definition = definition["ENERGY"]
    assert not VirtualDefinition("VIRTUAL").is_stored
    assert definition.is_stored and section_definition.is_stored
    assert section_definition["K1"].is_stored and section_definition["NK"].is_stored
    assert not section_definition["NOT_STORED"].is_stored
    assert not section_definition["GENERATED"].is_stored
    restored = pickle.loads(pickle.dumps(definition.copy()))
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
    for name, length in (("K1", 3), ("K2", None)):
        section[name].set_dangerous("invalid")
        assert section.NK() == length
    section.set(K1=[1, 2, 3], K2=[2, 2, 3])
    with warnings.catch_warnings():
        warnings.simplefilter("error", DataValidityError)
        parsed = definition.read_from_string(parameters.to_string())
    assert parsed.ENERGY.NK() == 3
    with pytest.raises(pp.ParseBaseException):
        definition.read_from_string("ENERGY A=1 NK=4 K1=1 1 1 1 K2=2 2 2 2")

    for sources in ("K1=1 2 3", "K2=2 2 3"):
        with pytest.raises(pp.ParseBaseException, match="Missing non-optional input item ENERGY.NK"):
            definition.read_from_string(f"ENERGY A=1 {sources}")

    with warnings.catch_warnings():
        warnings.simplefilter("error", DataValidityError)
        absent = definition.read_from_string("ENERGY A=1")
        assert absent.ENERGY.NK() is None and "NK=" not in absent.to_string()

    with pytest.raises(DataValidityError):
        parsed.ENERGY.K2 = [2, 2]
    assert np.array_equal(parsed.ENERGY.K2(), [2, 2, 3])

    with pytest.warns(DataValidityError):
        invalid = definition.read_from_string("ENERGY A=1 NK=3 K1=1 2 3 K2=2 2")
    with pytest.raises(DataValidityError):
        invalid.to_string(validate="save")

    definition = cd.InputParametersDefinition.definition_from_dict({"ENERGY": [
        V("A", 1), V("NK", Length("K1", "K2", "K3", resizable=True, type=gt.Integer(min=0, max=5))),
        V("K1", gt.Array(int), is_optional=True, item_default=1),
        V("K2", gt.NumpyArray(int), name_in_grammar=True, is_optional=True, item_default=2),
        V("K3", gt.Array(int, length=3), is_repeated="REPEATED", is_optional=True, item_default=[1, 2, 3]),
    ]})
    restored = pickle.loads(pickle.dumps(definition.copy()))
    section = restored.create_object().ENERGY
    section.K3[2] = [4, 5, 6]
    with ConfigurationTransaction(section) as transaction:
        with transaction.savepoint() as savepoint:
            section.K1.stage(transaction, [1] * 5)
            section.K3.stage(transaction, [4, 5, 6], key=3)
            assert len(section.K1()) == 5
            savepoint.rollback()
    section.K2._definition.item_default = None
    with pytest.raises(DataValidityError, match="Invalid resize length"):
        section.K3[5] = [1, 2, 3]
    with pytest.warns(DataValidityError, match="item_default"):
        section.NK.set(4, retain_invalid="all", report_invalid="warn")
    with pytest.raises(DataValidityError, match="item_default"):
        section.K3[3] = [4, 5, 6]
    section.K2._definition.item_default = 2
    for name, expected in (("K1", [1] * 3), ("K2", [2] * 3),
                           ("K3", [[1, 2, 3], [1, 2, 3], [4, 5, 6]])):
        np.testing.assert_array_equal(section[name](), expected)
    section.NK = 2
    section.K3[1] = [3, 3, 3]
    section.NK = 5
    np.testing.assert_array_equal(section.K3(), [[1, 2, 3], [3, 3, 3]] + [[1, 2, 3]] * 3)
    section.NK = 2
    for invalid in (-1, DangerousValue(3)):
        with pytest.raises(DataValidityError):
            section.NK = invalid
    assert section.NK() == 2
    section.NK = 0
    assert all(section[name]() is None for name in ("NK", "K1", "K2", "K3"))
    section.NK = 2

    # Reset restores defaults, not necessarily zero elements.
    for name, value in (("K1", [1]), ("K2", [2]), ("K3", [1, 2, 3])):
        section[name]._definition.default_value = section[name]._definition.type.convert(value)
    section.NK = None
    assert section.NK() == 1
    section.NK = 2

    old_values = {name: section[name]().copy() for name in ("K1", "K2", "K3")}
    def reject_growth(root, _why):
        if len(root["ENERGY"]["K1"]()) > 2:
            return DataValidityError("generated setter produced too many values")

    for action, validators in ((lambda: section.set(K1=[1, 1, 1], K2=[2, 2]), ()),
                               (lambda: section.NK.set(3), (reject_growth,))):
        restored.validators = validators
        with pytest.raises(DataValidityError):
            action()
        for name, old in old_values.items():
            np.testing.assert_array_equal(section[name](), old)

    restored.validators = ()
    # A previous source can resize, but the next has a dangerous whole value.
    section.K2.set(DangerousValue(17, validate=False))
    with pytest.warns(DataValidityError, match="whole option"), ConfigurationTransaction.use(
            section, report_invalid="warn") as transaction:
        assert not section.NK.stage(transaction, 3)
    assert section.NK() == 2 and section.K2() == 17
    for name in ("K1", "K3"):
        np.testing.assert_equal(section[name](), old_values[name])


def test_sparse_length_presence():
    section = cd.InputParametersDefinition.definition_from_dict({"ENERGY": [
        V("N", Length("A")), V("A", int, is_repeated="DICT", is_optional=True),
    ]}).create_object().ENERGY
    section.A[2] = 7
    assert section.N() == 1 and "N=1" in section.to_string()


def test_standard_container_access_during_transactions():
    nested = cd.InputParametersDefinition([
        cd.InputSectionDefinition("OUTER", [cd.InputSectionDefinition("CONTROL", [V("VALUE", 1)])])
    ]).create_object()
    section = nested["OUTER"]["CONTROL"]
    assert not section._definition.is_option and section._definition["VALUE"].is_option
    section["VALUE"].set_dangerous("not-an-integer")
    with ConfigurationTransaction(nested) as transaction:
        assert nested["OUTER"]["CONTROL"]["VALUE"]() == "not-an-integer"
        assert ConfigurationTransaction.current(section["VALUE"]) is transaction
        with transaction.savepoint() as savepoint:
            section.stage_value(transaction, "EXTRA", DangerousValue("unchecked"), unknown="add")
            assert "VALUE" in section and "EXTRA" in section and "MISSING" not in section
            assert section["EXTRA"].is_dangerous()
            savepoint.rollback()
    assert "EXTRA" not in section and ConfigurationTransaction.current(section) is None


def test_option_result_state_survives_rollback_and_pickle():
    definition = cd.InputParametersDefinition.definition_from_dict(
        {"CONTROL": [V("VALUE", 1, result_is_visible=True)]}
    )
    section = definition.create_object().CONTROL
    option = section.VALUE
    assert option.result == 1
    assert option.default_value == 1

    option.result = None
    assert option.default_value is None
    for expected in (None, 1):
        assert option.result == expected
        with ConfigurationTransaction(section) as transaction:
            with transaction.savepoint() as savepoint:
                option.stage(transaction, 2)
                assert option.result == 2
                savepoint.rollback()
        assert option.result == expected
        option.clear_result()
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
    assert section.MODE() == 6 and ConfigurationTransaction.current(parameters) is None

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
    for value, expected in ((DangerousValue("not an integer"), "not an integer"),
                            ("invalid integer", "invalid integer")):
        option.set(value, retain_invalid="all", report_invalid="ignore")
        assert option.is_dangerous() and option() == expected
        output = io.StringIO()
        definition.write_value(output, option, option(unpack=False))
        assert output.getvalue() == f'"{expected}"'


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

    # Merging keyword assignments must preserve the section's parse metadata.
    with pytest.warns(DataValidityError, match="CONTROL.REQUIRED") as issues:
        parameters.CONTROL.set(values["CONTROL"], MODE=3, validation_reason="parse")
    assert len(issues) == 1
    assert parameters.CONTROL.MODE() == 3
    assert ConfigurationTransaction.parsed_values(parameters.CONTROL) is None

    with preset_read_context():
        fragment = definition.parse("CONTROL MODE=4", allow_incomplete=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DataValidityError)
        parameters.set(fragment)
    assert parameters.CONTROL.MODE() == 4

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
        V("NVALUES", Length("VALUES"), condition=mode_is_one),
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

    with preset_read_context():
        assert read("VALUES=1 2 3", 1, allow_incomplete=True, report_invalid="raise").NVALUES() == 3
        with pytest.raises(DataValidityError, match="Lengths of VALUES should be 2"):
            read("VALUES=1 2 3 NVALUES=2", 1, allow_incomplete=True, report_invalid="raise")
        with pytest.raises(pp.ParseBaseException, match="not allowed"):
            read("VALUES=1 2 3 NVALUES=3", 2, allow_incomplete=True, report_invalid="raise")


@pytest.mark.parametrize("required,callbacks", [(True, False), (False, False), ("save", True)])
def test_local_condition_result(required, callbacks):
    reason = NotAllowed("inactive here")
    seen = []
    active = False

    def condition(item):
        seen.append(item)
        return active or reason

    def flag(value):
        if callbacks:
            return lambda item: value if active else pytest.fail("inactive presence callback")
        return value

    definition = cd.InputParametersDefinition.definition_from_dict({
        "ENERGY": [V("A", 1, condition=condition, is_required=flag(required),
                     is_optional=flag(False)), V("B", 2)],
    })
    section = definition.create_object()["ENERGY"]
    option = section["A"]
    assert section["B"].is_allowed() is True
    assert option.is_allowed() is reason
    with pytest.raises(AttributeError, match="inactive here"):
        section.A
    assert seen == [option, option]
    for active in (False, True, False):
        assert option.is_required() == (required if active else False)
        assert option._definition.is_optional_for(option) is not active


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


def test_switch():
    definition = cd.InputParametersDefinition.definition_from_dict({
        "ENERGY": [
            V("A", 1),
            *switch("A", {
                1: [V("B", 2, is_optional=True), V("D", 3, is_optional=True),
                    V("C", 1, is_optional=True)],
                2: [V("C", 3, is_optional=True), V("E", 1, is_optional=True),
                    V("B", 2, is_optional=True)],
                3: V("F", 4, is_optional=True),
            }),
        ],
    })
    definition.custom_class = None
    definition["ENERGY"].custom_class = None
    definition["ENERGY"].force_order = True
    grammar = definition.grammar()

    cases = (
        ("A=2 C=4 E=2 B=6", {"A": 2, "C": 4, "E": 2, "B": 6}),
        ("A=1 B=5 D=3 C=5", {"A": 1, "B": 5, "D": 3, "C": 5}),
        ("A=2 B=7", {"A": 2, "B": 7}),
        ("A=1 B=7", {"A": 1, "B": 7}),
        ("A=1 B=7 D=6", {"A": 1, "B": 7, "D": 6}),
        ("A=3 F=4", {"A": 3, "F": 4}),
        ("A=3", {"A": 3}),
        ("A=2", {"A": 2}),
    )
    for source, expected in cases:
        assert_parse("ENERGY " + source, {"ENERGY": expected}, grammar)

    for source in (
        "A=1 D=2 B=3", "A=1 B=5 D=3 C=5 B=6", "A=1 B=5 D=3 C=5 E=6",
        "A=2 B=5 C=4 E=3", "A=2 D=2", "A=1 F=1", "A=3 B=2 F=1",
        "A=3 C=1", "A=4 F=3",
    ):
        assert_not_valid("ENERGY " + source, grammar)

    # Reuse the compiled grammar across successful and failing branch changes.
    for _ in range(2):
        assert_parse("ENERGY A=1\n\tD=4", {"ENERGY": {"A": 1, "D": 4}}, grammar)
        assert_not_valid("ENERGY A=1 E=4", grammar)
        assert_parse("ENERGY A=2\n\tE=5", {"ENERGY": {"A": 2, "E": 5}}, grammar)
        assert_parse("ENERGY A=3\n\tF=4", {"ENERGY": {"A": 3, "F": 4}}, grammar)

    definition["ENERGY"]["F"].is_optional = False
    definition["ENERGY"]["F"].clear_grammar_cache()
    assert_not_valid("ENERGY A=3", definition.grammar())

    for name in ("B", "C", "D", "E"):
        definition["ENERGY"][name].is_optional = False
    definition.clear_grammar_cache()
    grammar = definition.grammar()
    for source in ("A=2 B=2", "A=1 B=2", "A=1 B=2 D=3"):
        assert_not_valid("ENERGY " + source, grammar)

    for source, expected in (cases[0], cases[1], cases[5]):
        section = definition.read_from_string("ENERGY " + source)["ENERGY"]
        assert section.to_dict() == expected
        assert section.to_dict(only_changed="explicit") == expected
        stub = next(item for item in section.values()
                    if item._definition.real_name == "B" and item is not section["B"])
        assert section["B"].is_allowed() is (expected["A"] == 1)
        assert stub.is_allowed() is (expected["A"] == 2)
        assert section.to_string() == "ENERGY\n" + "".join(
            f"\t{name}={value}\n" for name, value in expected.items())

    section = definition.read_from_string("ENERGY " + cases[1][0])["ENERGY"]
    section.A = 3
    section.F = 4
    explicit = {**cases[1][1], "A": 3, "F": 4}
    assert section.to_dict() == {"A": 3, "F": 4}
    assert section.to_dict(only_changed="explicit") == explicit
    copied = section.copy()
    assert copied.to_dict(only_changed="explicit") == explicit
    copied.A = 2
    assert copied.to_dict() == {"A": 2, "B": 5, "C": 5, "E": 1}


@pytest.mark.parametrize("second_incomplete", (False, True))
def test_parallel_switch_parses_have_independent_compiled_grammars(second_incomplete, without_pyparsing_memoization):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, local

    definition = cd.InputParametersDefinition.definition_from_dict({
        "ENERGY": [V("A", 1), *switch("A", {
            1: V("B", int), 2: V("C", int),
        })],
    })
    definition.custom_class = None
    definition["ENERGY"].custom_class = None
    definition["ENERGY"].force_order = True
    definition.create_object()  # install the switch hook first

    barrier = Barrier(2)
    seen = local()

    def overlap(grammar):
        def wait_once(tokens):
            if not getattr(seen, "waited", False):
                seen.waited = True
                barrier.wait(timeout=5)
            return tokens
        grammar.add_parse_action(wait_once)

    definition["ENERGY"]["A"].add_grammar_hook(overlap)
    with ThreadPoolExecutor(max_workers=2) as workers:
        first = workers.submit(definition.parse, "ENERGY A=1 B=10")
        second = workers.submit(
            definition.parse, "ENERGY A=2 C=20", allow_incomplete=second_incomplete
        )
        assert first.result(timeout=15).to_dict() == {"ENERGY": {"A": 1, "B": 10}}
        assert second.result(timeout=15).to_dict() == {"ENERGY": {"A": 2, "C": 20}}
