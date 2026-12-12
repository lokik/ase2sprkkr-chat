"""Core-level photoemission through native KKRSPEC (serial scope)."""
from ...common.grammar_types import Integer
from ...sprkkr.sprkkr_grammar_types import CoreShell
from ...common.warnings import DataValidityError, only_complete
from ..input_parameters_definitions import InputParametersDefinition
from ..input_parameters_definitions import InputValueDefinition as V, InputSectionDefinition as Section
from .shared.spec import SPEC_ENERGY, SPEC_PH, SPEC_EL, spec_sections, spec_task_definition


task = spec_task_definition(
    "CLPES", output_reader="ARPES",
    extra_output_files=("{DATASET_ADSI}_corewf",),
)


@only_complete
def _validate_clpes(parameters):
    if parameters.TASK.INPVER() == 0:
        return None
    if parameters.SPEC_PH.NPOL() is not None and parameters.SPEC_PH.NPOL() not in ("1", "2"):
        yield DataValidityError("CLPES does not implement NPOL=0 or 3.")
    if parameters.ENERGY.NE()[0] == 1 and parameters.SPEC_CL.IE_ICST() > 4 * "SPDF".index(parameters.SPEC_CL.CL()[1]) + 2:
        yield DataValidityError("IE_ICST exceeds the selected core shell state count.")
    if parameters.SPEC_EL.NT() != 1 or parameters.SPEC_EL.NP() != 1:
        yield DataValidityError("This CLPES definition audits fixed electron angles only.")
    for name in ("THETA", "PHI"):
        v = parameters.SPEC_EL[name]()
        if v[0] != v[-1]:
            yield DataValidityError("Use fixed electron angles for CLPES.")


def definition():
    info = "Initialization bound; CLPES replaces the spectral window using core energies +/-3 eV."
    sections = spec_sections(
        "CLPES",
        energy=SPEC_ENERGY(emin_info=info, emax_info=info, eminev_info=info, emaxev_info=info),
        photon=SPEC_PH(ephot=1000.0),
        electron=SPEC_EL(momentum=False),
    )
    sections["SPEC_CL"] = Section("SPEC_CL", [
        V("IT", Integer(min=1), 1, info="Potential type; native selector also includes sites of the same atomic number."),
        V("CL", CoreShell(max_n=7), "2P", is_always_added=True),
        V("IE_ICST", Integer(min=1), 1, info="Core state index, used only for NE=1."),
    ])
    return InputParametersDefinition(
        "clpes", sections,
        validators=_validate_clpes,
        info="Core-level photoemission and photoelectron diffraction",
        description="Ordered potential only: native CLPES stops for CPA. Energy window is generated from core levels +/-3 eV; NE=1 selects IE_ICST. Photon energy must exceed the emission threshold.",
    )
