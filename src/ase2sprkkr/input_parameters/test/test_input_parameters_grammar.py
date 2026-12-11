import io
from functools import partial

import numpy as np
import pyparsing as pp
import pytest

from ...common import grammar_types as gt
from ...common.configuration_containers import CustomSection, Section
from ...common.options import CustomOption, Option
from ...common.warnings import DataValidityError
from .. import input_parameters
from .. import input_parameters_definitions as cd
from ._pytest_helpers import as_array, assert_equal, assert_not_valid, assert_parse

V = cd.InputValueDefinition


@pytest.mark.slow
def test_input_parameters_definition():
    definition = cd.InputParametersDefinition.definition_from_dict(
        {
            "ENERGY": [
                V("GRID", gt.SetOf(int, length=1), fixed_value=3),
                V("NE", gt.SetOf(int, min_length=1)),
                V("Ime", float, 0.0),
            ],
            "SITES": [V("NL", int)],
        }
    )
    grammar = definition.grammar()
    check_parse = partial(assert_parse, grammar=grammar)
    check_invalid = partial(assert_not_valid, grammar=grammar)

    # Real sections exercise ordinary values, fixed values, reversed order,
    # optional blank lines, custom numeric/flag members, and multiline sections.
    # Indentation changes a native section header into custom values.
    for separator in ("\n\n", "\n    # comment\n", " # comment\n"):
        energy = {"GRID": as_array(3), "NE": as_array(300)}
        check_parse(
            "ENERGY GRID={3} NE={300}" + separator + "    SITES NL=2",
            {"ENERGY": {**energy, "SITES": True, "NL": 2}},
        )
        check_parse(
            "ENERGY GRID={3} NE={300}" + separator + "SITES NL=2",
            {"ENERGY": energy, "SITES": {"NL": 2}},
        )
    for invalid in (
        "ENERGY GRID={1}", " ENERGY GRID={3}", "ENERGY Ime=0.5\n\nNE={5}",
        "ENERGY GRID={3} NE={300}\nSITES NL=2\nSITES NL=3",
    ):
        check_invalid(invalid)

    parameters = definition.read_from_file(io.StringIO(
        "ENERGY Ime=0.5\n    NE={300,200}\n\n    GRID={3} NXXX NZZZ=4\n"
        "    # comment\nSITES NL=2\n\nXSITES NR=3 FLAG\n    FLOAT=3.5"
    ))
    assert parameters.ENERGY.Ime() == 0.5
    assert_equal(parameters.ENERGY.GRID(), as_array(3))
    assert parameters.ENERGY.NXXX() is True and parameters.ENERGY.NZZZ() == 4
    assert parameters.XSITES.NR() == 3 and parameters.XSITES.FLAG() is True
    assert parameters.XSITES.FLOAT() == 3.5
    assert isinstance(parameters, input_parameters.InputParameters)
    assert isinstance(parameters["ENERGY"], Section)
    assert isinstance(parameters["ENERGY"]["NE"], Option)
    assert isinstance(parameters["ENERGY"]["NXXX"], CustomOption)

    parameters.ENERGY.NXXX.set(5)
    assert parameters.ENERGY.NXXX() == 5
    parameters.ENERGY.NXXX.remove()
    assert not hasattr(parameters.ENERGY, "NXXX")

    assert_equal(parameters["ENERGY"].NE(), np.array((300, 200)))
    copied = parameters.copy(copy_values=True)
    assert type(copied.XSITES) is type(parameters.XSITES)
    assert type(copied.XSITES.NR) is type(parameters.XSITES.NR)
    copied.ENERGY.NE[0] = 100
    assert_equal(parameters["ENERGY"].NE(), np.array((300, 200)))
    shared = copied.copy()
    shared.ENERGY.NE[0] = 150
    assert_equal(copied["ENERGY"].NE(), np.array((150, 200)))
    assert shared.ENERGY.NE() is copied.ENERGY.NE()

    assert parameters["SITES"].NL() == 2
    assert parameters.find("NL").get_path() == "SITES.NL"
    parameters.find("NL").set(3)
    assert parameters["SITES"].NL() == 3
    assert isinstance(parameters["XSITES"], CustomSection)

    output = io.StringIO()
    parameters.save_to_file(output)
    output.seek(0)
    reread = definition.read_from_file(output)
    assert str(parameters.as_dict()) == str(reread.as_dict())

    with pytest.raises(DataValidityError):
        parameters.ENERGY.NE = "sss"
    parameters.ENERGY.NE.set_dangerous("sss")
    text = parameters.to_string()
    with pytest.raises(pp.ParseBaseException):
        definition.read_from_string(text)
    reread = definition.read_from_string(text, allow_dangerous=True)
    assert reread.ENERGY.NE() == "sss" and reread.ENERGY.NE.is_dangerous()


def test_value_presence_in_unordered_input_sections():
    definition = cd.InputParametersDefinition("required_unordered", [
        cd.InputSectionDefinition("MAIN", [
            V("VALUE", 7, is_optional=False),
            V("NEEDED", int),
            V("MESSAGE", int, is_required="Missing value"),
            V("DEFAULT", 0, is_required=True),
            V("OTHER", int, is_optional=True),
            V("NOT_REQUIRED", int, is_required=False),
            V("LATER", int, is_required="save"),
            V("DYNAMIC", int, is_required=lambda item: item._container["VALUE"]() == 0),
        ], is_optional=False),
        cd.InputSectionDefinition("EXTRA", [V("FLAG", 1)]),
    ])

    entries = ("VALUE=7", "NEEDED=1", "MESSAGE=2")
    parsed = definition.read_from_string("MAIN " + " ".join(entries))
    assert parsed.MAIN.DEFAULT() == 0

    for entry in entries:
        with pytest.raises(pp.ParseBaseException, match=r"MAIN\." + entry.split("=")[0]):
            definition.read_from_string("MAIN " + " ".join(e for e in entries if e != entry))
    with pytest.raises(pp.ParseBaseException, match=r"MAIN"):
        definition.read_from_string("EXTRA FLAG=1")

    for changes in ({"defaults": {"NEEDED": 5}},
                    {"modify": {"NEEDED": {"default_value": 5}}}):
        copied = definition.copy(modify={"MAIN": changes})
        assert copied["MAIN"]["NEEDED"].default_value == 5
        with pytest.raises(pp.ParseBaseException, match=r"MAIN\.NEEDED"):
            copied.read_from_string("MAIN VALUE=7 MESSAGE=2")

    copied = definition.copy(
        modify={"MAIN": {
            "defaults": {"NEEDED": lambda option: option._container.VALUE() + 1},
            "modify": {"NEEDED": {"is_optional": None}},
        }},
    )
    assert copied.read_from_string("MAIN VALUE=7 MESSAGE=2").MAIN.NEEDED() == 8
    assert definition["MAIN"]["NEEDED"].default_value is None
    with pytest.raises(KeyError, match="UNKNOWN"):
        definition.copy(modify={"UNKNOWN": {}})
