from types import SimpleNamespace

import numpy as np
from ase import Atoms

from .. import uppasd as uppasd_bindings
from ..uppasd import (
    DMFILE_FORMAT,
    JFILE_FORMAT,
    MOMFILE_FORMAT,
    POSFILE_FORMAT,
    write_mom_file,
    write_pos_file,
)
from ...result_files.definitions.jxc import Coordinates, JXCResultFile, Selector


class FakeMoments:
    def __init__(self, spin_moment):
        self.spin_moment = spin_moment


class FakeAtomicType:
    def __init__(self, symbol="Fe", spin_moment=None):
        self.symbol = symbol
        self.moments = FakeMoments(spin_moment) if spin_moment is not None else None


class FakeSite:
    def __init__(self, site_type, occupation=None):
        self.site_type = site_type
        self.occupation = occupation or {site_type: 1.0}


class FakeJxcOutput:
    write_uppasd_file = JXCResultFile.write_uppasd_file
    it_labels = {1: "Fe", 2: "Ni"}

    def __init__(self, rows=None, selected_iqs=None, selector=None, jij=True):
        self.jij = jij
        self.rows = rows
        self.selected_iqs = selected_iqs
        self.selector = selector
        self.filtered_calls = []
        self.iq_selector_calls = []
        self.create_selector_calls = []

    def is_Jij(self):
        return self.jij

    def filtered_data(self, **kwargs):
        self.filtered_calls.append(kwargs)
        return self.rows

    def iq_selector(self, **kwargs):
        self.iq_selector_calls.append(kwargs)
        return self.selected_iqs

    def create_selector(self, **kwargs):
        self.create_selector_calls.append(kwargs)
        return self.selector


J_DATA_DTYPE = np.dtype(
    [
        ("IT", int),
        ("IQ", int),
        ("JT", int),
        ("JQ", int),
        ("N1", int),
        ("N2", int),
        ("N3", int),
        ("DRX", float),
        ("DRY", float),
        ("DRZ", float),
        ("DR", float),
        ("JXX", float),
        ("JYY", float),
        ("JXY", float),
        ("JYX", float),
    ]
)

DM_DATA_DTYPE = np.dtype(
    [
        ("IT", int),
        ("IQ", int),
        ("JT", int),
        ("JQ", int),
        ("N1", int),
        ("N2", int),
        ("N3", int),
        ("DRX", float),
        ("DRY", float),
        ("DRZ", float),
        ("DR", float),
        ("DX", float),
        ("DY", float),
        ("DZ", float),
    ]
)


def make_atoms():
    atoms = Atoms(
        symbols=["Fe", "Ni", "Fe"],
        positions=[(0.0, 0.1, 0.2), (1.0, 1.1, 1.2), (2.0, 2.1, 2.2)],
        cell=np.eye(3),
        pbc=True,
    )
    shared_type = FakeAtomicType("Fe", 2.5)
    second_type = FakeAtomicType("Ni", 1.5)
    atoms.sites = [FakeSite(shared_type), FakeSite(second_type), FakeSite(shared_type)]
    return atoms


def test_uppasd_exports_through_cli_and_result_file(monkeypatch, tmp_path):
    from ase2sprkkr_cli.commands import uppasd
    from ...potentials.potentials import Potential
    from ...result_files import ResultFile

    atoms = make_atoms()
    selector = Selector(iq=[1, 3], it={1, 2})
    jxc = FakeJxcOutput(
        rows=np.array([(1, 1, 1, 2, 3, 4, 5, .1, .2, .3, .75, 6.25, 0., 0., 0.)], dtype=J_DATA_DTYPE),
        selector=selector,
    )
    dmi = FakeJxcOutput(
        rows=np.array([(1, 2, 1, 3, 7, 8, 9, .25, .5, .75, 1.5, 2.5, 3.5, 4.5)], dtype=DM_DATA_DTYPE),
        jij=False,
    )
    monkeypatch.setattr(uppasd_bindings.SPRKKRAtoms, "promote_ase_atoms", staticmethod(lambda atoms: atoms))
    monkeypatch.setattr(Potential, "from_file", staticmethod(lambda _: SimpleNamespace(atoms=atoms)))
    monkeypatch.setattr(ResultFile, "from_file", staticmethod(
        lambda filename, **kwargs: {"jij.dat": jxc, "dij.dat": dmi}[filename]))
    args = SimpleNamespace(
        outfile=None, inpsd=None, pot_file="calc.pot", jxc_file="jij.dat",
        dmi_file="dij.dat", output_dir=str(tmp_path), no_write=True,
        plot=False, no_plot=False, separate_plots=False, axis="all",
        exchange_radius=4., coordinates="lattice", exclude=None, include=None,
        include_vacuum=False, font_size=14, quiet=True,
    )
    uppasd.run(args, {"debug": True})
    assert not list(tmp_path.iterdir())
    assert not jxc.filtered_calls and not dmi.filtered_calls

    args.no_write = False
    args.exchange_radius = 7.5
    args.coordinates = "cartesian"
    args.exclude = ["Ni"]
    args.include = ["Fe"]
    args.include_vacuum = True
    uppasd.run(args, {"debug": True})
    assert jxc.create_selector_calls == [
        dict(iq=None, it=None, exclude_it=None, exclude_vc=True),
        dict(iq=["Fe"], it=["Fe"], exclude_it=["Ni"], exclude_vc=False),
    ]
    expected = dict(selector=selector, iq=None, it=None, exclude_it=None,
                    exclude_vc=True, exchange_radius=7.5)
    assert jxc.filtered_calls == dmi.filtered_calls == [expected]
    assert (tmp_path / "jfile.dat").read_text() == JFILE_FORMAT.format(1, 2, .1, .2, .3, 6.25, .75)
    assert (tmp_path / "dmfile.dat").read_text() == DMFILE_FORMAT.format(2, 3, .25, .5, .75, 2.5, 3.5, 4.5, 1.5)
    assert {p.name for p in tmp_path.iterdir()} == {"jfile.dat", "dmfile.dat", "posfile.dat", "momfile.dat"}
    assert (tmp_path / "posfile.dat").read_text()
    assert (tmp_path / "momfile.dat").read_text()

    # The direct result-file API additionally exercises its default lattice
    # coordinates, separate directory argument, and unbounded radius.
    for output, name, content in (
        (jxc, "jfile.dat", JFILE_FORMAT.format(1, 2, 3, 4, 5, 6.25, .75)),
        (dmi, "dmfile.dat", DMFILE_FORMAT.format(2, 3, 7, 8, 9, 2.5, 3.5, 4.5, 1.5)),
    ):
        output.write_uppasd_file(name, directory=tmp_path, selector=selector)
        assert output.filtered_calls[-1] == dict(expected, exchange_radius=None)
        assert (tmp_path / name).read_text() == content


def test_write_pos_file_uses_selected_iqs(monkeypatch, tmp_path):
    atoms = make_atoms()
    selector = Selector(iq=[1, 3], it={1})
    output = FakeJxcOutput(selected_iqs=[1, 3])
    monkeypatch.setattr(uppasd_bindings.SPRKKRAtoms, "promote_ase_atoms", staticmethod(lambda atoms: atoms))
    path = tmp_path / "posfile.dat"

    written = write_pos_file(atoms, path, selector=selector, jxc_ouput_file=output)

    assert written is True
    assert output.iq_selector_calls == [
        {"selector": selector, "iq": None, "it": None, "exclude_it": None, "exclude_vc": True}
    ]
    assert path.read_text() == (
        POSFILE_FORMAT.format(1, 1, 0.0, 0.1, 0.2) + POSFILE_FORMAT.format(3, 1, 2.0, 2.1, 2.2)
    )


def test_write_mom_file_uses_selector_and_atomic_type_order(monkeypatch, tmp_path):
    atoms = make_atoms()
    selector = Selector(iq=..., it=...)
    output = FakeJxcOutput(selector=selector)
    monkeypatch.setattr(uppasd_bindings.SPRKKRAtoms, "promote_ase_atoms", staticmethod(lambda atoms: atoms))
    path = tmp_path / "momfile.dat"

    written = write_mom_file(atoms, path, selector=selector, jxc_ouput_file=output)

    assert written is True
    assert output.create_selector_calls == [
        {"selector": selector, "iq": None, "it": None, "exclude_it": None, "exclude_vc": True}
    ]
    assert path.read_text() == (
        MOMFILE_FORMAT.format(1, 1, 2.5, 0.0, 0.0, 1.0)
        + MOMFILE_FORMAT.format(3, 1, 2.5, 0.0, 0.0, 1.0)
        + MOMFILE_FORMAT.format(2, 1, 1.5, 0.0, 0.0, 1.0)
    )


def test_jxc_output_file_selector_excludes_vacuum_sites(monkeypatch):
    atoms = Atoms(
        symbols=["Fe", "X", "Ni", "Fe"],
        positions=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0), (3.0, 0.0, 0.0)],
        cell=np.eye(3),
        pbc=True,
    )
    fe = FakeAtomicType("Fe", 2.0)
    vc = FakeAtomicType("Vc")
    ni = FakeAtomicType("Ni", 1.0)
    atoms.sites = [FakeSite(fe), FakeSite(vc), FakeSite(ni), FakeSite(FakeAtomicType("Fe"))]
    monkeypatch.setattr(uppasd_bindings.SPRKKRAtoms, "promote_ase_atoms", staticmethod(lambda atoms: atoms))

    jxc_output = JXCResultFile.from_atoms(atoms)
    assert jxc_output.it_labels == {1: "Fe_1", 2: "Vc", 3: "Ni", 4: "Fe_2"}
    selector = jxc_output.create_selector(it=[1, 2, 3, 4], exclude_it=set(), exclude_vc=True)
    assert selector.it == {1, 3, 4}
    assert jxc_output.iq_selector(selector=selector) == {1, 3, 4}
