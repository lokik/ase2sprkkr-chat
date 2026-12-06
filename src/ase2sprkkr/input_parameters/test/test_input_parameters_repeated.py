import io
import re
from functools import partial

import numpy as np
import pyparsing as pp
import pytest

from ...common import grammar_types as gt
from ...common.grammar import generate_grammar
from ...common.warnings import DataValidityError
from ...common.dangerous_values import DangerousValue
from ...common.configuration_transaction import ConfigurationTransaction
from .. import input_parameters_definitions as cd
from ._pytest_helpers import as_array, assert_equal, assert_not_valid, assert_parse

V = cd.InputValueDefinition


def compact(value):
    return re.sub(r"\s+", " ", value).strip()


def test_set_values():
    definition = cd.InputParametersDefinition.definition_from_dict(
        {
            "ENERGY": [
                V("GRID", gt.SetOf(int, length=1), fixed_value=3),
                V("NE", gt.SetOf(int, min_length=1)),
                V("Ime", float, 0.0),
                V("ENERGY", float, 0.0),
            ],
            "SITES": [V("NL", 1)],
        }
    )
    parameters = definition.create_object()

    parameters.set({"ENERGY.Ime": 5.0, "NE": 10, "ENERGY": 7.0})
    assert parameters.find("energy") is parameters.ENERGY.ENERGY
    assert parameters.find("energy.ime") is parameters.ENERGY.Ime
    assert parameters.get_member("ENERGY") is parameters.ENERGY
    assert parameters.get_member("energy.ime") is parameters.ENERGY.Ime
    assert parameters.get_member(
        "ENERGY",
        accept=lambda member: member._definition.accept_value(6.0),
    ) is parameters.ENERGY.ENERGY
    with pytest.raises(KeyError, match="MISSING"):
        parameters.find("MISSING")
    assert (
        next(
            parameters.get_members(
                "ENERGY",
                accept=lambda member: member._definition.accept_value(6.0),
            )
        )
        is parameters.ENERGY.ENERGY
    )

    assert parameters.ENERGY.Ime() == 5.0
    assert_equal(parameters.ENERGY.NE(), 10)
    assert parameters.ENERGY.ENERGY() == 7.0

    parameters.set({"ENERGY.ENERGY": 4.0})
    assert parameters.ENERGY.ENERGY() == 4.0
    parameters.set("ENERGY.ENERGY", 5.0)
    assert parameters.ENERGY.ENERGY() == 5.0
    parameters.set("ENERGY", 6.0)
    assert parameters.ENERGY.ENERGY() == 6.0

    parameters.set("ENERGY.ENERGYY", 7.0, unknown="ignore")
    assert "ENERGYY" not in parameters.ENERGY
    with pytest.raises(KeyError):
        parameters.set("ENERGY.ENERGYY", 7.0, unknown="fail")
    with pytest.raises(KeyError, match="dotted path"):
        parameters.set("ENERGY.ENERGYY", 7.0, unknown="add")

    parameters.ENERGY.set("ENERGYY", 7.0, unknown="add")
    assert parameters.ENERGY.ENERGYY() == 7.0


@pytest.mark.parametrize(("vector", "numbered", "ordered", "values"), [
    (False, False, False, [2]),
    (False, False, False, [2, 5, 8]),
    (False, False, True, [2, 5, 8]),
    (False, True, True, [2, 5, 8]),
    (True, False, False, [[2, 3], [5, 9], [8, 16]]),
    (True, True, False, [[2, 3], [5, 9], [8, 16]]),
])
def test_repeated_value_roundtrip(vector, numbered, ordered, values):
    member = V("B", gt.Array(int, length=2) if vector else 2,
               is_repeated=V.Repeated.NUMBERED if numbered else True)
    definition = cd.InputParametersDefinition.definition_from_dict(
        {"ENERGY": [V("A", 1), member, V("C", 3)]}
    )
    definition["ENERGY"].force_order = ordered
    entries = [" ".join(map(str, v)) if vector else str(v) for v in values]
    text = "ENERGY A=3\n    " + "\n    ".join(
        f"B{i + 1 if numbered else ''}={v}" for i, v in enumerate(entries)
    ) + "\n    C=77"
    parameters = definition.read_from_string(text)
    assert parameters.ENERGY.B().dtype == np.dtype(int)
    assert_equal(parameters.to_dict(), {"ENERGY": {"A": 3, "B": np.asarray(values), "C": 77}})
    assert compact(parameters.ENERGY.to_string()) == compact(text)
    if numbered and vector:
        assert_not_valid(re.sub(r"B\d=", "B=", text), definition.grammar())
    if numbered and not vector:
        assert_parse("ENERGY A=3 B1=2 B3=5 B2=8 C=77",
                     {"ENERGY": {"A": 3, "B": [2, 8, 5], "C": 77}}, definition.grammar())


@pytest.mark.parametrize("mode, storage", [(True, np.ndarray), ("LIST", list)])
def test_repeated_collection_contract(mode, storage):
    definition = cd.InputParametersDefinition.definition_from_dict(
        {"ENERGY": [V("VALUE", int, default_value=7, is_repeated=mode)]})
    option = definition.create_object().ENERGY.VALUE
    assert isinstance(option(), storage) and option()[0] == 7
    option[0] = 9
    assert_equal(option(), [9])
    option.set([1, 2])
    original = option()
    option[0] = 5
    assert isinstance(original, storage) and option() is original
    if mode is True:
        for invalid in (None, 2**100):
            with pytest.raises(DataValidityError):
                option.set([invalid])
        assert_equal(option(), [5, 2])
        vector_type = gt.Array(int, length=2, after_convert=lambda _, value: value.astype(np.uint64))
        definition = cd.InputParametersDefinition.definition_from_dict(
            {"ENERGY": [V("VECTOR", vector_type, default_value=[-1, 2], is_repeated=True)]})
        with pytest.raises(ValueError, match="cannot be stored"):
            definition.create_object().ENERGY.VECTOR()

        vector_type = gt.Array(int, length=2, after_convert=lambda _, value:
                               np.array([int(v) if v >= 0 else 2**100 for v in value], dtype=object))
        definition = cd.InputParametersDefinition.definition_from_dict(
            {"ENERGY": [V("VECTOR", gt.Array(vector_type))]})
        option = definition.create_object().ENERGY.VECTOR
        option.set([[1, 2]])
        with pytest.raises(DataValidityError, match="cannot be stored"):
            option[0] = [-1, 2]
        assert_equal(option(), [[1, 2]])

        with ConfigurationTransaction.use(option, retain_invalid="all", report_invalid="ignore") as transaction:
            assert not option.stage(transaction, "invalid", key=0)
            assert not option.stage(transaction, DangerousValue("invalid"), key=0)
        assert_equal(option(), [[1, 2]])
        option.set(DangerousValue("invalid"))
        with pytest.raises(DataValidityError, match="whole option"):
            option[0] = [1, 2]
        assert option.is_dangerous() and option() == "invalid"


def test_repeated_index_growth():
    fills = iter((5, 6))
    converted = []

    def increment(_type, value):
        converted.append(value)
        return value + 1

    section = cd.InputParametersDefinition.definition_from_dict({"ENERGY": [
        V("A", gt.Integer(after_convert=increment),
          is_repeated="LIST", default_value=1, item_default=lambda option: next(fills)),
        V("B", int, is_repeated="NUMBERED"),
    ]}).create_object().ENERGY
    converted.clear()
    section.A[3] = 8
    section.A[4] = 10
    assert section.A() == [2, 6, 7, 9, 11]
    assert converted == [8, 5, 6, 10]

    section.B[0] = 1
    with pytest.raises(DataValidityError, match="item_default"):
        section.B[2] = 4
    np.testing.assert_array_equal(section.B(), [1])
    section.B[1] = DangerousValue("invalid")
    assert section.B()[1] == "invalid"
    section.B[-1] = 2
    np.testing.assert_array_equal(section.B(), [1, 2])


def test_numbered_if():
    def make_definition(value_type):
        return cd.InputParametersDefinition.definition_from_dict({"ENERGY": [
            V("MODE", 0),
            V("KA", value_type, is_repeated=V.Repeated.NUMBERED_IF(
                lambda option: option._container["MODE"]() == 1)),
        ]})

    definition = make_definition(int)

    for text, expected, written in (
        ("ENERGY MODE=0 KA1=4", [4], "ENERGY MODE=0 KA=4"),
        ("ENERGY KA=4 MODE=1", [4], "ENERGY MODE=1 KA1=4"),
        ("ENERGY MODE=1 KA1=4 KA2=5", [4, 5], "ENERGY MODE=1 KA1=4 KA2=5"),
    ):
        parameters = definition.read_from_string(text)
        assert np.array_equal(parameters.ENERGY.KA(), expected)
        assert compact(parameters.to_string()) == written

    with pytest.warns(DataValidityError, match="can contain only one value"):
        unnumbered = definition.read_from_string("ENERGY KA1=4 KA2=5 MODE=0")
    assert np.array_equal(unnumbered.ENERGY.KA(), [4, 5])
    with pytest.raises(DataValidityError, match="can contain only one value"):
        unnumbered.to_string(validate=False)

    with pytest.raises(DataValidityError, match="can contain only one value"):
        parameters.ENERGY.MODE = 0
    assert parameters.ENERGY.MODE() == 1
    assert compact(parameters.to_string()) == "ENERGY MODE=1 KA1=4 KA2=5"

    parameters = definition.create_object()
    with pytest.raises(DataValidityError, match="can contain only one value"):
        parameters.ENERGY.KA = [7, 8]
    assert parameters.ENERGY.KA() is None

    with pytest.raises(pp.ParseBaseException):
        definition.read_from_string("ENERGY MODE=0 KA=4 KA1=5")

    copied = definition.copy()
    parameters = copied.read_from_string("ENERGY MODE=1 KA=3")
    assert compact(parameters.to_string()) == "ENERGY MODE=1 KA1=3"

    vector_definition = make_definition(gt.SetOf(int, length=3))
    vector = vector_definition.read_from_string("ENERGY MODE=0 KA={1,2,3}")
    assert vector.ENERGY.KA().shape == (1, 3)
    assert compact(vector.to_string()) == "ENERGY MODE=0 KA={1,2,3}"
    vector.ENERGY.MODE = 1
    assert compact(vector.to_string()) == "ENERGY MODE=1 KA1={1,2,3}"
    vector.ENERGY.KA.set(DangerousValue([[1, 2, 3], "bad"], validate=False))
    text = vector.to_string()
    assert compact(text) == "ENERGY MODE=1 KA1={1,2,3} KA2=bad"
    parsed = vector_definition.read_from_string(text, allow_dangerous=True)
    assert parsed.ENERGY.KA.is_dangerous()
    copied = parsed.copy(copy_values=True)
    assert copied.ENERGY.KA.is_dangerous() and copied.to_string() == text
    parsed.ENERGY.KA.set(parsed.ENERGY.KA(unpack=False))
    parsed.ENERGY.KA[1] = [4, 5, 6]
    assert not parsed.ENERGY.KA.is_dangerous()
    assert_equal(parsed.ENERGY.KA(), [[1, 2, 3], [4, 5, 6]])
    with pytest.warns(DataValidityError, match="at least 3"):
        parsed.ENERGY.KA.set([[1, 2, 3], [7]], retain_invalid="typed", report_invalid="warn")
    assert parsed.ENERGY.KA.is_dangerous()
    assert_equal(parsed.ENERGY.KA()[1], [7])
    vector.ENERGY.KA.set(DangerousValue([[1, 2, 3]], gt.SetOf(int, length=3, format="{:03d}"), False))
    assert compact(vector.to_string()) == "ENERGY MODE=1 KA1={001,002,003}"


def test_sparse_numbered():
    definition = cd.InputParametersDefinition.definition_from_dict(
        {
            "ENERGY": [
                V("GRID", gt.SetOf(int, length=1), fixed_value=3),
                V("NE", gt.SetOf(int, min_length=1)),
                V("Ime", float, 0.0),
            ],
            "SITES": [V("NL", 1)],
        }
    )
    with generate_grammar():
        grammar = definition._grammar_of_values()

    check_parse = partial(assert_parse, grammar=lambda: grammar)
    check_invalid = partial(assert_not_valid, grammar=lambda: grammar)

    check_invalid("ENERGY NE=1 Ime=0.5 Ime=2.0")
    check_parse("ENERGY NE=1 Ime=0.5", {"ENERGY": {"NE": as_array(1), "Ime": 0.5}})

    definition.sections["ENERGY"]["Ime"].is_repeated = V.Repeated.DICT
    with generate_grammar():
        grammar = definition._grammar_of_values()
    check_invalid("ENERGY NE=1 Ime=0.5")
    check_invalid("ENERGY NE=1 Ime=0.5 Ime1=0.4 Ime5=0.8")
    check_parse(
        "ENERGY NE=1 Ime1=0.4 Ime5=0.8",
        {"ENERGY": {"NE": as_array(1), "Ime": {1: 0.4, 5: 0.8}}},
    )

    definition.sections["ENERGY"]["Ime"].is_repeated = V.Repeated.DEFAULTDICT
    with generate_grammar():
        grammar = definition._grammar_of_values()
    check_parse(
        "ENERGY NE=1 Ime1=0.4 Ime5=0.8",
        {"ENERGY": {"NE": as_array(1), "Ime": {1: 0.4, 5: 0.8}}},
    )
    check_invalid("ENERGY NE=1 Ime=0.5 Ime=2.0")
    parameters = definition.read_from_file(
        io.StringIO("ENERGY NE=1 Ime=0.5 Ime1=0.4 Ime5=0.8")
    )
    assert_equal(parameters.ENERGY.NE(), as_array(1))
    assert parameters.ENERGY.Ime() == 0.5
    assert parameters.ENERGY.Ime[5] == 0.8
    assert_equal(parameters.ENERGY.Ime[:], [0.4, 0.5, 0.5, 0.5, 0.8])
    assert parameters.ENERGY.Ime.as_dict() == {"def": 0.5, 1: 0.4, 5: 0.8}
    assert parameters.ENERGY.Ime(all_values=True) == {"def": 0.5, 1: 0.4, 5: 0.8}

    parameters.ENERGY.Ime[1] = 0.7
    parameters.ENERGY.Ime[9] = 0.9
    assert compact(parameters.ENERGY.to_string()) == (
        "ENERGY GRID={3} NE={1} Ime=0.5 Ime1=0.7 Ime5=0.8 Ime9=0.9"
    )

    parameters.ENERGY.Ime[[1, 4, 9]] = 0.3
    assert_equal(parameters.ENERGY.Ime[1, 5, 9], [0.3, 0.8, 0.3])
    assert_equal(parameters.ENERGY.Ime[[1, 5, 9]], [0.3, 0.8, 0.3])
    parameters.ENERGY.Ime[5:9] = 0.2
    assert_equal(parameters.ENERGY.Ime[5:10], [0.2, 0.2, 0.2, 0.2, 0.3])

    for index in (5.0, "5"):
        with pytest.raises(KeyError):
            _ = parameters.ENERGY.Ime[index]
        with pytest.raises(KeyError):
            parameters.ENERGY.Ime[index] = 1

    assert_equal(parameters.ENERGY.Ime[[1, 5, 9]], [0.3, 0.2, 0.3])
    parameters.ENERGY.Ime = {3: 5.0, "def": 3.0}
    assert_equal(parameters.ENERGY.Ime[:], [3.0, 3.0, 5.0])
    parameters.ENERGY.Ime[2:5] = [2.0, 3.0, 8.0]
    assert_equal(parameters.ENERGY.Ime[:], [3.0, 2.0, 3.0, 8.0])
    parameters.ENERGY.Ime[1:3] = 7.0
    assert_equal(parameters.ENERGY.Ime[:], [7.0, 7.0, 3.0, 8.0])

    parameters.ENERGY.Ime = {"def": 0.5, 1: 0.4, 5: 0.8}
    with pytest.raises(DataValidityError):
        parameters.ENERGY.Ime = "ss"
    parameters.ENERGY.Ime.set_dangerous("uu")
    assert parameters.ENERGY.Ime.is_dangerous()
    assert parameters.ENERGY.Ime() == "uu"
    out = parameters.ENERGY.to_string()
    assert compact(out) == "ENERGY GRID={3} NE={1} Ime=uu Ime1=0.4 Ime5=0.8"
    with pytest.raises(pp.ParseBaseException):
        definition.read_from_file(io.StringIO(out))
    parameters = definition.read_from_file(io.StringIO(out), allow_dangerous=True)
    assert parameters.ENERGY.Ime(all_values=True) == {"def": "uu", 1: 0.4, 5: 0.8}

    parameters.ENERGY.Ime = 1.0
    with pytest.raises(DataValidityError):
        parameters.ENERGY.Ime[5] = "ss"
    parameters.ENERGY.Ime.set_dangerous("yy", index=5)
    out = parameters.ENERGY.to_string()
    assert compact(out) == "ENERGY GRID={3} NE={1} Ime=1.0 Ime1=0.4 Ime5=yy"
    with pytest.raises(pp.ParseBaseException):
        definition.read_from_file(io.StringIO(out))
    parameters = definition.read_from_file(io.StringIO(out), allow_dangerous=True)
    assert parameters.ENERGY.Ime(all_values=True) == {"def": 1.0, 1: 0.4, 5: "yy"}
