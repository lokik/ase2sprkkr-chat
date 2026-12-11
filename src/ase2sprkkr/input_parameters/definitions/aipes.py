"""Native AIPES local/incoherent angle-integrated PES workflow."""
import numpy as np
from ...common.warnings import DataValidityError, only_complete
from ._spec import spec_sections, spec_energy, spec_task
from ..input_parameters_definitions import InputParametersDefinition


task = spec_task("AIPES")


def definition():
    sections = spec_sections(task.name, energy=spec_energy(emaxev=0.0))
    return InputParametersDefinition(
        task.name.lower(), sections,
        validators=_validate_aipes,
        info="Native angle-integrated valence photoemission with surface contribution",
        description="AIPES is a native local/incoherent photoemission approximation plus surface contribution, "
                    "not numerical integration of an ARPES angular mesh. Fixed electron geometry is audited here; "
                    "converge layers, angular-momentum cutoff and optical potentials.",
    )


@only_complete
def _validate_aipes(p):
    if p.TASK.INPVER() == 0:
        return None
    for name in ("THETA", "PHI"):
        values = p.SPEC_EL[name]()
        if not np.all(np.isfinite(values)) or values[0] != values[-1]:
            yield DataValidityError("This AIPES definition uses fixed finite electron geometry, not an angular quadrature.")
    if p.SPEC_EL.NT() != 1 or p.SPEC_EL.NP() != 1:
        yield DataValidityError("This AIPES definition requires NT=NP=1; these counts do not define an angular integral.")
    if any(p.SPEC_EL[name]() is not None for name in ("KA", "K1", "K2", "K3", "K4", "NK1", "NK2", "NK3", "NK4")):
        yield DataValidityError("Momentum scans are outside this AIPES definition.")
    for name in ("EWORK_EV", "IMV_INI_EV", "IMV_FIN_EV"):
        value = p.ENERGY[name]()
        if not np.isfinite(value) or value < 0:
            yield DataValidityError(f"{name} must be finite and nonnegative.")
    if not np.isfinite(p.SPEC_PH.EPHOT()) or p.SPEC_PH.EPHOT() <= 0:
        yield DataValidityError("EPHOT must be finite and positive in eV.")
    if p.ENERGY.SPLITSS() or len(p.ENERGY.NE()) != 1:
        yield DataValidityError("Use a single AIPES energy mesh without SPLITSS.")
