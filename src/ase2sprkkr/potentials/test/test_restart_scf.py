import io
import os

import pytest

from ...common.temporary import temporary_option_value
from ..potentials import Potential


def _converged_potential():
    path = os.path.join(os.path.dirname(__file__), "..", "examples", "FePt.new.pot")
    return Potential.from_file(path)


def test_restart_and_normal_save_preserve_status_and_electronic_data():
    potential = _converged_potential()
    names = ("POTENTIAL", "CHARGE", "MOMENTS")
    counts = [len(getattr(potential, name)) for name in names]
    for status, restart in (
        ("CONVERGED", True), ("START", False), ("ITR-L-BULK", True),
        *((status, False) for status in ("ITR", "ITR-BULK", "ITR-L-BULK", "ITR-R-BULK", "ITR-I-ZONE")),
    ):
        potential.SCF_INFO.SCFSTATUS = status
        output = io.StringIO()
        potential.save_to_file(output, restart_scf=restart)
        output.seek(0)
        saved = Potential.from_file(output)
        assert [len(getattr(saved, name)) for name in names] == counts
        assert [len(getattr(potential, name)) for name in names] == counts
        assert saved.SCF_INFO.SCFSTATUS() == ("START" if restart else status)
        assert potential.SCF_INFO.SCFSTATUS() == status


def test_set_from_atoms_does_not_infer_scf_status():
    attached = _converged_potential()
    atoms = attached.atoms
    attached.SCF_INFO.SCFSTATUS = "ITR"

    standalone = Potential(atoms=atoms, set_from_atoms=False)
    assert standalone.SCF_INFO.SCFSTATUS() == "START"

    standalone.set_from_atoms(atoms)

    assert attached.SCF_INFO.SCFSTATUS() == "ITR"
    assert standalone.SCF_INFO.SCFSTATUS() == "START"
    assert atoms.potential is attached


def test_temporary_override_and_restart_restore_existing_result():
    potential = _converged_potential()
    status = potential.SCF_INFO.SCFSTATUS
    status.result = "ITR"

    with temporary_option_value(status, "START"):
        assert status() == "START"
        assert status.result == "START"

    assert status() == "ITR"
    assert status.result == "ITR"

    output = io.StringIO()
    potential.save_to_file(output, restart_scf=True)

    assert status() == "ITR"
    assert status.result == "ITR"
    output.seek(0)
    assert Potential.from_file(output).SCF_INFO.SCFSTATUS() == "START"

    status.clear_result()
    assert status() == "CONVERGED"



def test_fullpot_radial_blocks_survive_potential_save_and_copy():
    import numpy as np

    original = _converged_potential()
    payload_pot = "NFP\n 1   2   3\n 4.50000E-01  1.00000E-03"
    payload_charge = "NFP\n 5   6   7\n 1.25000E-01  2.00000E-03"

    # FULLPOT mesh metadata and radial coefficients are independent.
    # Exercise both parts rather than merely retaining the raw file blocks.
    unique_meshes = {
        id(site.site_type.mesh): site.site_type.mesh
        for site in original.atoms.sites
    }
    for mesh in unique_meshes.values():
        mesh.set_fullpot((2, 3, 1, [4]))
    for atom_type in {
        atom_type
        for site in original.atoms.sites
        for atom_type in site.occupation.atomic_types()
    }:
        atom_type.potential.fullpot_data = payload_pot
        atom_type.charge.fullpot_data = payload_charge

    original.SCF_INFO.FULLPOT = True
    out = io.StringIO()
    original.save_to_file(out, validate=False)
    saved = Potential.from_string(out.getvalue())
    assert saved.SCF_INFO.FULLPOT()
    assert len(saved.POTENTIAL) == len(original.POTENTIAL)
    assert len(saved.CHARGE) == len(original.CHARGE)
    assert saved.MESH_INFORMATION.FULLPOT() is not None

    radial = saved.atoms.sites[0].site_type.occupation.atomic_type(0)
    assert radial.potential.fullpot_data.strip() == payload_pot
    assert radial.charge.fullpot_data.strip() == payload_charge
    assert radial.mesh.fullpot is not None

    copied = saved.atoms.copy()
    copied_radial = copied.sites[0].site_type.occupation.atomic_type(0)
    assert copied_radial.potential.fullpot_data.strip() == payload_pot
    assert copied_radial.charge.fullpot_data.strip() == payload_charge


def test_fullpot_save_rejects_incomplete_nonspherical_data():
    potential = _converged_potential()
    potential.SCF_INFO.FULLPOT = True
    with pytest.raises(ValueError, match="FULLPOT"):
        potential.save_to_file(io.StringIO())
