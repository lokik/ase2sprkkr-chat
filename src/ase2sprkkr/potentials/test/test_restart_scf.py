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
    # Native KKRSCF output: bcc Fe, FULLPOT, NL=3, five SCF iterations.
    path = os.path.join(os.path.dirname(__file__), "..", "examples", "Fe.fullpot.pot")
    original = Potential.from_file(path)
    typ = original.atoms.sites[0].atomic_type(0)
    assert original.SCF_INFO.FULLPOT()
    assert original.SCF_INFO.SCFSTATUS() == "ITR-BULK"
    assert original.atoms.sprkkr_has_converged_data()
    assert not original.is_scf_converged()
    assert typ.nlmfpt == 25
    assert typ.mesh.jrws == 0
    assert (typ.mesh.fullpot.jrns, len(typ.mesh), typ.mesh.sphere_size) == (561, 730, 715)
    assert len(typ.mesh.sphere_coors) == 715
    import pytest
    with pytest.raises(ValueError, match="outer panel"):
        _ = typ.mesh.coors
    np.testing.assert_allclose(typ.potential.raw_value[0, 0], -5.19998162787317e7)
    np.testing.assert_allclose(typ.potential.fullpot[7][0, 0], -2.86644536388379e-5, rtol=1e-14)
    assert typ.potential.raw_value.shape == typ.charge.raw_value.shape == (2, 730)
    assert original.atoms.sites[0].magnetisation.shape == (2,)
    assert typ.magnetisation.shape == (3,)
    assert typ.potential.fullpot.keys() == {7, 21, 25}
    assert typ.charge.fullpot.keys() == {1, 7, 21, 25}
    assert typ.potential.fullpot[7].shape == (2, 170)
    assert typ.charge.fullpot[1].shape == (2, 730)

    # Check that serialization uses the atoms, not the original file blocks.
    typ.potential.fullpot[7][0, 0] += 0.125
    out = io.StringIO()
    original.save_to_file(out)
    saved = Potential.from_string(out.getvalue())
    assert saved.SCF_INFO.FULLPOT()
    restored = saved.atoms.sites[0].atomic_type(0)
    assert restored.mesh.signature == typ.mesh.signature
    assert tuple(restored.mesh.fullpot.jrcut) == (715, 724, 727, 730)
    assert saved.MESH_INFORMATION.FULLPOT()[0]["NPAN"] == 4
    assert restored.nlmfpt == typ.nlmfpt
    copied = saved.atoms.copy().sites[0].atomic_type(0)
    for name in ("potential", "charge"):
        source, target, clone = (getattr(t, name) for t in (typ, restored, copied))
        np.testing.assert_allclose(target.raw_value, source.raw_value, rtol=1e-14)
        assert target.fullpot.keys() == source.fullpot.keys() == clone.fullpot.keys()
        for lm, data in source.fullpot.items():
            np.testing.assert_allclose(target.fullpot[lm], data, rtol=1e-14)
            np.testing.assert_array_equal(clone.fullpot[lm], target.fullpot[lm])
            assert not np.shares_memory(clone.fullpot[lm], target.fullpot[lm])

    # NFP includes LM=1 even when POTENTIAL has no nonspherical coefficients.
    restored.potential.fullpot = {}
    restored.charge.fullpot = {1: restored.charge.fullpot[1]}
    out = io.StringIO()
    saved.save_to_file(out)
    again = Potential.from_string(out.getvalue())
    assert again.POTENTIAL[0].FULLPOT.NFP() == 1
    assert again.atoms.sites[0].atomic_type(0).potential.fullpot == {}
