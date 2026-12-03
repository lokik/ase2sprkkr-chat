import io
import os

import numpy as np

from ...common.temporary import temporary_option_value
from ..potentials import Potential


def _converged_potential():
    path = os.path.join(os.path.dirname(__file__), "..", "examples", "FePt.new.pot")
    return Potential.from_file(path)


def test_restart_and_normal_save_preserve_status_and_electronic_data():
    potential = _converged_potential()
    assert potential.SCF_INFO.SCFSTATUS() == "CONVERGED"

    for site in (potential.atoms.sites[0], potential.atoms.sites[-1]):
        assert site.potential is not None and site.charge is not None
    site = potential.atoms.sites[1]
    original_bt = site.potential.bt.copy()
    typ = site.atomic_type(0)
    assert len(typ.core_states) in (5, 12)
    l, energies = typ.core_states[0]
    assert len(energies) == 1
    typ.core_states = ((l, (energies[0] + 1,)), *typ.core_states[1:])
    copied = potential.atoms.copy()
    assert copied.sites[1].atomic_type(0).core_states == typ.core_states
    copied.sites[1].atomic_type(0).reset()
    assert copied.sites[1].atomic_type(0).core_states is None
    assert typ.core_states is not None
    site.potential.bt = -original_bt
    counts = {
        name: len(getattr(potential, name))
        for name in ("POTENTIAL", "CHARGE", "MOMENTS")
    }

    def serialize(*, restart_scf):
        output = io.StringIO()
        potential.save_to_file(output, restart_scf=restart_scf)
        output.seek(0)
        saved = Potential.from_file(output)
        for name, expected in counts.items():
            assert len(getattr(potential, name)) == expected
            assert len(getattr(saved, name)) == expected
        np.testing.assert_allclose(saved.atoms.sites[1].potential.bt, -original_bt)
        for before, after in zip(potential.atoms.sites, saved.atoms.sites):
            original_states = before.atomic_type(0).core_states
            saved_states = after.atomic_type(0).core_states
            assert tuple(l for l, _ in saved_states) == tuple(l for l, _ in original_states)
            np.testing.assert_allclose([e for _, e in saved_states],
                                       [e for _, e in original_states], rtol=1e-14)
        assert not np.allclose(saved.atoms.sites[1].potential.bt, original_bt)
        return saved.SCF_INFO.SCFSTATUS()

    # restart_scf affects only the written file, not the converged input.
    assert serialize(restart_scf=True) == "START"
    assert potential.SCF_INFO.SCFSTATUS() == "CONVERGED"

    # A normal write respects an explicit START state.
    potential.atoms.sprkkr_scf["SCFSTATUS"] = "START"
    assert serialize(restart_scf=False) == "START"
    assert potential.SCF_INFO.SCFSTATUS() == "START"

    # The same contract holds for a non-converged 2D intermediate state.
    potential.atoms.sprkkr_scf["SCFSTATUS"] = "ITR-L-BULK"
    assert serialize(restart_scf=True) == "START"
    assert potential.SCF_INFO.SCFSTATUS() == "ITR-L-BULK"
    assert serialize(restart_scf=False) == "ITR-L-BULK"
    assert potential.SCF_INFO.SCFSTATUS() == "ITR-L-BULK"


def test_temporary_override_and_restart_restore_existing_result():
    potential = _converged_potential()
    status = potential.SCF_INFO.SCFSTATUS
    status.result = "ITR"

    with temporary_option_value(status, "START"):
        assert status() == "START"
        assert status.result == "START"

    assert status() == "ITR"
    assert status.result == "ITR"

    status.clear_result()
    assert status() == "CONVERGED"

    potential.atoms.sprkkr_scf["SCFSTATUS"] = "ITR"
    output = io.StringIO()
    potential.save_to_file(output, restart_scf=True)
    assert potential.atoms.sprkkr_scf["SCFSTATUS"] == "ITR"
    assert status() == "ITR"
    output.seek(0)
    assert Potential.from_file(output).atoms.sprkkr_scf["SCFSTATUS"] == "START"



def test_fullpot_radial_blocks_survive_potential_save_and_copy():
    import numpy as np

    import pytest
    original = _converged_potential()
    original.atoms.sprkkr_scf["FULLPOT"] = True
    with pytest.raises(ValueError, match="FULLPOT"):
        original.save_to_file(io.StringIO())
    # FULLPOT mesh metadata and radial coefficients are independent.
    # Exercise both parts rather than merely retaining the raw file blocks.
    unique_meshes = {
        id(site.site_type.mesh): site.site_type.mesh
        for site in original.atoms.sites
    }
    for mesh in unique_meshes.values():
        mesh.set_fullpot((2, len(mesh), 1, [len(mesh)]))
    for atom_type in {
        atom_type
        for site in original.atoms.sites
        for atom_type in site.occupation.atomic_types()
    }:
        atom_type.nlmfpt = 4
        atom_type.potential.fullpot = {3: np.full((2, len(atom_type.mesh) - 1), 0.45)}
        atom_type.charge.fullpot = {1: np.full((2, len(atom_type.mesh)), 0.125),
                                   3: np.full((2, len(atom_type.mesh)), 0.002)}

    original.atoms.sprkkr_scf["FULLPOT"] = True
    out = io.StringIO()
    original.save_to_file(out, validate=False)
    saved = Potential.from_string(out.getvalue())
    assert saved.SCF_INFO.FULLPOT()
    assert len(saved.POTENTIAL) == len(original.POTENTIAL)
    assert len(saved.CHARGE) == len(original.CHARGE)
    assert saved.MESH_INFORMATION.FULLPOT() is not None

    radial = saved.atoms.sites[0].site_type.occupation.atomic_type(0)
    assert radial.nlmfpt == 4
    np.testing.assert_array_equal(radial.potential.fullpot[3], np.full((2, len(radial.mesh) - 1), 0.45))
    np.testing.assert_array_equal(radial.charge.fullpot[1], np.full((2, len(radial.mesh)), 0.125))
    assert radial.mesh.fullpot is not None

    # NFP includes the spherical LM=1 even when POTENTIAL has no
    # non-spherical records; CHARGE still contains its LM=1 block.
    for site in saved.atoms.sites:
        for typ in site.occupation.atomic_types():
            typ.potential.fullpot = {}
            typ.charge.fullpot = {1: typ.charge.fullpot[1]}
    empty = io.StringIO()
    saved.save_to_file(empty, validate=False)
    again = Potential.from_string(empty.getvalue())
    assert again.POTENTIAL[0].FULLPOT.NFP() == 1
    assert len(again.POTENTIAL[0].FULLPOT.COEFFICIENTS) == 0
    assert again.atoms.sites[0].atomic_type(0).potential.fullpot == {}

    copied = saved.atoms.copy()
    copied_radial = copied.sites[0].site_type.occupation.atomic_type(0)
    for source, target in ((radial.potential, copied_radial.potential), (radial.charge, copied_radial.charge)):
        for lm, data in source.fullpot.items():
            np.testing.assert_array_equal(target.fullpot[lm], data)
            assert not np.shares_memory(target.fullpot[lm], data)
