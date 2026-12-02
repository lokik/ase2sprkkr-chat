import pytest

from ase2sprkkr.input_parameters.input_parameters import InputParameters


def test_unknown_task_or_definition_still_fails():
    with pytest.raises(ValueError):
        InputParameters.create("DOES_NOT_EXIST")
