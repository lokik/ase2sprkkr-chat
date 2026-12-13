"""Native AIPES local/incoherent angle-integrated PES workflow."""
from .shared.spec import spec_sections, SPEC_ENERGY, SPEC_EL, spec_task_definition
from ..input_parameters_definitions import InputParametersDefinition


task = spec_task_definition("AIPES")


def definition():
    sections = spec_sections(
        "AIPES",
        energy=SPEC_ENERGY(emaxev=0.0),
        electron=SPEC_EL(angular_scan=False, momentum=False),
    )
    return InputParametersDefinition(
        "aipes", sections,
        info="Native angle-integrated valence photoemission with surface contribution",
        description="AIPES is a native local/incoherent photoemission approximation plus surface contribution, "
                    "not numerical integration of an ARPES angular mesh. Fixed electron geometry is audited here; "
                    "converge layers, angular-momentum cutoff and optical potentials.",
    )
