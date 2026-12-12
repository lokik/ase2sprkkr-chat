"""Native AIPES local/incoherent angle-integrated PES workflow."""
from ...common.warnings import DataValidityError, only_complete
from .shared.spec import spec_sections, SPEC_ENERGY, SPEC_EL, spec_task_definition
from ..input_parameters_definitions import InputParametersDefinition


task = spec_task_definition("AIPES")


@only_complete
def _validate_aipes(parameters):
    if parameters.TASK.INPVER() == 0:
        return None
    for name in ("THETA", "PHI"):
        values = parameters.SPEC_EL[name]()
        if values[0] != values[-1]:
            yield DataValidityError("This AIPES definition uses fixed electron geometry, not an angular quadrature.")
    if parameters.SPEC_EL.NT() != 1 or parameters.SPEC_EL.NP() != 1:
        yield DataValidityError("This AIPES definition requires NT=NP=1; these counts do not define an angular integral.")


def definition():
    sections = spec_sections("AIPES", energy=SPEC_ENERGY(emaxev=0.0), electron=SPEC_EL(momentum=False))
    return InputParametersDefinition(
        "aipes", sections,
        validators=_validate_aipes,
        info="Native angle-integrated valence photoemission with surface contribution",
        description="AIPES is a native local/incoherent photoemission approximation plus surface contribution, "
                    "not numerical integration of an ARPES angular mesh. Fixed electron geometry is audited here; "
                    "converge layers, angular-momentum cutoff and optical potentials.",
    )
