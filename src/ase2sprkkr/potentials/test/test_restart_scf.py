import io
import os

import numpy as np
import pytest

from ...sprkkr.calculator import SPRKKR

from ...common.temporary import temporary_option_value
from ..potentials import Potential


def _converged_potential():
    path = os.path.join(os.path.dirname(__file__), "..", "examples", "FePt.new.pot")
    return Potential.from_file(path)


def check_native_numeric_blocks(potential):
    seen = set()
    for name in ("POTENTIAL", "CHARGE", "MOMENTS"):
        for section in getattr(potential, name).values():
            data = section.DATA._definition.type
            assert data.trivial_parsing is True and data.dtypes == [float]
            array = section.DATA()
            assert isinstance(array, np.ndarray) and np.issubdtype(array.dtype, np.floating)
            assert array.ndim == 2 and array.shape[0] == 2 if name != "MOMENTS" else array.shape == (5,)
            seen.add(name)
    assert {"POTENTIAL", "CHARGE"} <= seen


@pytest.mark.smoke
def test_restart_and_normal_save_preserve_status_and_electronic_data(tmp_path):
    path = os.path.join(os.path.dirname(__file__), "..", "examples", "FePt.new.pot")
    potential = Potential.from_file(path, atoms=False)
    check_native_numeric_blocks(potential)
    assert potential.SCF_INFO.SCFSTATUS() == "CONVERGED"

    for site in (potential.atoms.sites[0], potential.atoms.sites[-1]):
        assert site.potential is not None and site.charge is not None
    site = potential.atoms.sites[1]
    original_bt = site.potential.bt.copy()
    site.potential.bt = -original_bt
    counts = {
        name: len(getattr(potential, name))
        for name in ("POTENTIAL", "CHARGE", "MOMENTS")
    }

    def serialize(*, restart_scf, task=None, override=None):
        before = potential.SCF_INFO.SCFSTATUS()
        if task is None:
            output = io.StringIO()
            potential.save_to_file(output, restart_scf=restart_scf)
            output.seek(0)
        else:
            kwargs = dict(potential=potential, directory=tmp_path, restart_scf=restart_scf,
                          input_file="task.inp", potential_file="task.pot",
                          output_file=False, empty_spheres=False)
            calculator = SPRKKR()
            if restart_scf:
                with pytest.raises(ValueError, match="only valid for an SCF"):
                    calculator.save_input(input_parameters="DOS", **kwargs)
                assert potential.SCF_INFO.SCFSTATUS() == before
            parameters, _, output, _ = calculator.save_input(input_parameters=task, task=override, **kwargs)
            assert parameters.task_name.upper() == (override or task)
        assert potential.SCF_INFO.SCFSTATUS() == before
        saved = Potential.from_file(output)
        for name, expected in counts.items():
            assert len(getattr(potential, name)) == expected
            assert len(getattr(saved, name)) == expected
        np.testing.assert_allclose(saved.atoms.sites[1].potential.bt, -original_bt)
        assert not np.allclose(saved.atoms.sites[1].potential.bt, original_bt)
        return saved.SCF_INFO.SCFSTATUS()

    # restart_scf affects only the written file, not the converged input.
    assert serialize(restart_scf=True, task="SCF") == "START"

    # A temporary serialization override must also restore an existing result.
    status = potential.SCF_INFO.SCFSTATUS
    status.result = "ITR"
    with temporary_option_value(status, "START"):
        assert status() == status.result == "START"
    assert status() == status.result == "ITR"
    assert serialize(restart_scf=True) == "START"
    assert status() == status.result == "ITR"
    status.clear_result()
    assert status() == "CONVERGED"

    # A normal write respects an explicit START state.
    potential.SCF_INFO.SCFSTATUS = "START"
    assert serialize(restart_scf=False, task="SCF") == "START"
    assert serialize(restart_scf=False, task="DOS") == "CONVERGED"
    assert serialize(restart_scf=False, task="SCF", override="DOS") == "CONVERGED"
    potential.SCF_INFO.SCFSTATUS = "ITR-BULK"
    assert serialize(restart_scf=False, task="DOS") == "ITR-BULK"

    # The same contract holds for a non-converged 2D intermediate state.
    potential.SCF_INFO.SCFSTATUS = "ITR-L-BULK"
    assert serialize(restart_scf=True) == "START"
    assert serialize(restart_scf=False) == "ITR-L-BULK"


def test_fullpot_radial_blocks_survive_potential_save_and_copy():
    original = _converged_potential()
    original.SCF_INFO.FULLPOT = True
    with pytest.raises(ValueError, match="FULLPOT"):
        original.save_to_file(io.StringIO())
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
