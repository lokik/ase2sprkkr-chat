"""Tests for Brillouin-zone construction used by the interactive k-path tool."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from ase import Atoms
from ase.cell import Cell

from ..k_path import brillouin_zone, k_path_gui
from .. import k_path
from ...input_parameters.input_parameters import InputParameters
from ...common.warnings import DataValidityError


@pytest.mark.parametrize(
    "cell, expected_faces, expected_vertices",
    [
        (Cell(np.eye(3)), 6, 8),
        (Cell.fromcellpar([1, 1, 1, 60, 60, 60]), 14, 24),
        (Cell.fromcellpar([1, 1.3, 1.7, 70, 80, 75]), 14, 24),
    ],
)
def test_brillouin_zone_topology(cell, expected_faces, expected_vertices):
    reciprocal, faces = brillouin_zone(cell)
    vertices = np.unique(np.round(np.concatenate(faces), decimals=12), axis=0)

    assert np.allclose(reciprocal, cell.reciprocal())
    assert len(faces) == expected_faces
    assert len(vertices) == expected_vertices
    assert all(face.shape[1] == 3 and len(face) >= 3 for face in faces)


@pytest.mark.parametrize(
    "cell",
    [Cell(np.eye(3) * 2.8), Cell.fromcellpar([2.8, 3.1, 3.7, 70, 80, 75])],
)
def test_k_path_gui_normalizes_cell_without_modifying_atoms(cell, monkeypatch):
    atoms = Atoms("Fe", cell=cell, pbc=True)
    original = atoms.cell.array.copy()
    figures = set(plt.get_fignums())
    drawn = []

    def show(*, block):
        plt.gcf().canvas.draw()
        drawn.append(True)
        assert block is False
        plt.close(plt.gcf())

    monkeypatch.setattr(plt, "show", show)
    try:
        assert k_path_gui(atoms) is None
        assert drawn == [True]
        np.testing.assert_array_equal(atoms.cell.array, original)
    finally:
        for number in set(plt.get_fignums()) - figures:
            plt.close(number)


def test_bsf_shell_path_edit_is_atomic(monkeypatch):
    task = InputParameters.create("BSFEK").TASK
    task.KPATH = 1
    path = {"NKDIR": 1, "NK": 1, "KA": [[0., 0., 0.]], "KE": [[1., 0., 0.]]}
    monkeypatch.setattr(k_path, "k_path_gui", lambda *args, **kwargs: path)
    with pytest.raises(DataValidityError):
        task.k_path_gui(None)
    assert task.KPATH() == "1"
    path["NK"] = 42
    task.k_path_gui(None)
    assert task.KPATH() is None and task.NK() == 42
    np.testing.assert_array_equal(task.KE(), path["KE"])
