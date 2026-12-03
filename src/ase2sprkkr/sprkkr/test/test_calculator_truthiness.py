import numpy as np
from ase import Atoms
from ase.build import bulk
import pytest

from ...potentials.definitions.sections.sites import SitesSection
from ...potentials.potentials import Potential
from .. import _preparation as preparation
from ..atoms_region import AtomsRegion
from ..calculator import SPRKKR
from ..configuration import ConfigurationSectionTrait
from ..io_data import ReadIoData, WriteIoData
from ..sprkkr_atoms import SPRKKRAtoms


class _PotentialLike:
    def __init__(self, atoms):
        self.atoms = atoms


class _ConfigurationTraitRecorder(ConfigurationSectionTrait):
    def _set_from_atoms(self, atoms, io_data):
        self.seen = atoms, io_data


class _Option:
    def __init__(self, value):
        self.value = value

    def __call__(self):
        return self.value


class _SitesStub:
    _container = object()

    def __init__(self):
        self.options = {
            "SCALED_ATOMIC_POSITIONS": _Option(np.empty((0, 3))),
            "BASSCALE": _Option(np.ones(3)),
        }

    def __getitem__(self, name):
        return self.options[name]


class _ReadData(dict):
    def __init__(self):
        super().__init__({"lattice.alat": 1.0})
        self.updated = []

    def update_atoms(self, atoms):
        self.updated.append(atoms)


def test_empty_atoms_are_explicit_through_calculation_preparation(monkeypatch, tmp_path):
    atoms = Atoms()
    default_atoms = bulk("Fe")
    with pytest.raises(ValueError, match="both atoms and potential"):
        SPRKKR(atoms=atoms, potential=_PotentialLike(default_atoms))

    calculator = SPRKKR(atoms=default_atoms)
    calculator.potential = _PotentialLike(atoms)
    assert calculator.atoms is atoms
    seen = []
    generated = _PotentialLike(atoms)
    monkeypatch.setattr(Potential, "from_atoms", staticmethod(lambda value: seen.append(value) or generated))
    calculator.potential = None
    assert calculator.potential is generated
    resolved = preparation.resolve_potential_and_atoms(
        potential=None, atoms=atoms, potential_file=None,
        default_potential=None, default_atoms=default_atoms,
        restart_scf=False, directory=tmp_path,
    )
    assert resolved.potential is generated and resolved.atoms is atoms
    assert resolved.geometry is resolved.filename is None
    assert seen == [atoms, atoms]
    generated.atoms = default_atoms
    assert resolved.atoms is default_atoms
    generated.atoms = atoms

    calls = []
    monkeypatch.setattr(preparation, "add_empty_spheres", lambda value, **kw: calls.append((value, kw)))
    preparation.resolve_empty_spheres(input_parameters=None, atoms=resolved.atoms,
                                      empty_spheres=True)
    assert calls == [(atoms, {})]
    monkeypatch.setattr(preparation, "filename_from_symbols", lambda symbols: "empty")
    assert preparation.symbols_for_filenames(
        atoms, input_parameters=None, input_file=None, potential_file=None,
        default_input_file=None, default_potential_file=None,
    ) == "empty"


def test_configuration_trait_preserves_empty_atoms_and_explicit_io_data():
    atoms = Atoms()
    io_data = WriteIoData(atoms)
    recorder = _ConfigurationTraitRecorder()

    returned = recorder.set_from_atoms(atoms, io_data)

    promoted_atoms, seen_io_data = recorder.seen
    assert promoted_atoms is atoms
    assert isinstance(promoted_atoms, SPRKKRAtoms)
    assert returned is io_data
    assert seen_io_data is io_data


def test_read_io_data_applies_handler_to_empty_atoms():
    atoms = Atoms()
    seen = []
    io_data = ReadIoData()

    def handler(value):
        seen.append(value)

    io_data.apply_on_atoms(handler, atoms)

    assert seen == [atoms]
    assert io_data._postponed == [handler]


def test_atoms_region_treats_empty_atoms_as_supplied(monkeypatch):
    atoms = Atoms()
    seen = []

    def set_atoms(region, value, add=True):
        seen.append((region, value, add))

    monkeypatch.setattr(AtomsRegion, "set_atoms", set_atoms)

    region = AtomsRegion("empty", slice(None), np.eye(3), atoms=atoms)

    assert seen == [(region, atoms, True)]


def test_sites_section_updates_explicit_empty_atoms():
    atoms = Atoms()
    read_data = _ReadData()

    result = SitesSection._update_atoms(_SitesStub(), atoms, read_data)

    assert result is None
    assert read_data.updated == []
    assert len(atoms) == 0
