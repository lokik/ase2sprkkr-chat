"""Invariants for the task-independent progress payload."""
import pytest
from ase2sprkkr.outputs.progress import ProgressInfo


def test_unknown_total_is_valid_but_has_no_percentage():
    assert ProgressInfo(12, None).total is None


@pytest.mark.parametrize("current,total", [(-1, None), (1, 0), (3, 2)])
def test_progress_rejects_invalid_counts(current, total):
    with pytest.raises(ValueError):
        ProgressInfo(current, total)


@pytest.mark.parametrize("reader", ["dos", "xas"])
@pytest.mark.parametrize("ne,expected", [([300], 300), (300, 300), ([100, 200], None), ([], None), (None, None)])
def test_progress_total_requires_one_unambiguous_energy_segment(reader, ne, expected):
    from types import SimpleNamespace
    from ase2sprkkr.outputs.readers.dos import dos_total_points_from_parameters
    from ase2sprkkr.outputs.readers.xas import xas_total_points_from_parameters

    parameters = None if ne is None else SimpleNamespace(ENERGY=SimpleNamespace(NE=lambda: ne))
    infer = dos_total_points_from_parameters if reader == "dos" else xas_total_points_from_parameters
    assert infer(parameters) == expected
