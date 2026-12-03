"""Experimental task and schema metadata regression tests."""

import pytest

from ase2sprkkr.input_parameters.input_parameters import InputParameters
from ase2sprkkr.input_parameters.input_parameters_definitions import (
    InputSectionDefinition,
    InputValueDefinition,
)
from ase2sprkkr.input_parameters.task_definition import TaskDefinition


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


def test_task_experimental_metadata():
    assert TaskDefinition("SCF").experimental is False
    assert TaskDefinition("SCF", experimental=True).experimental is True
    with pytest.raises(TypeError, match="experimental must be a bool"):
        TaskDefinition("SCF", experimental=1)


def test_experimental_schema_metadata_propagates():
    registry = InputParameters.input_parameters_registry
    tasks = InputParameters.task_registry
    assert registry["AES"].experimental
    assert registry["SCF"].experimental is False
    assert registry["PLOTSFN"].experimental
    assert tasks["AES"] is registry["AES"]._task_definition
