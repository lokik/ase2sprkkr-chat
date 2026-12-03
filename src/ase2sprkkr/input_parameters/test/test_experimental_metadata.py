"""Experimental task and schema metadata regression tests."""

from ase2sprkkr.input_parameters.input_parameters_definitions import (
    InputSectionDefinition,
    InputValueDefinition,
)


def test_experimental_values_sections_copy_and_help():
    value = InputValueDefinition("TEST", 1, experimental=True)
    section = InputSectionDefinition("SECTION", [value], experimental=True)
    assert value.experimental is True
    assert section.experimental is True
    assert value.copy().experimental is True
    assert section.copy().experimental is True
    assert section.copy()["TEST"].experimental is True
    assert "experimental" in value.data_description()
    assert "experimental" in section.data_description()
    assert InputValueDefinition("STABLE", 1).experimental is False
