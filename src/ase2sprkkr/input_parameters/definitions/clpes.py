"""Core-level photoemission through native KKRSPEC (serial scope)."""
import numpy as np
from ...common.grammar_types import Integer, Keyword
from ...common.warnings import DataValidityError, only_complete
from ..input_parameters_definitions import InputParametersDefinition
from ..input_parameters_definitions import InputValueDefinition as V, InputSectionDefinition as Section
from ._spec import spec_sections, spec_task


task = spec_task(
    "CLPES", output_reader="ARPES",
    extra_output_files=("{DATASET_ADSI}_corewf",),
)


def definition():
    sections = spec_sections(task.name)
    energy = sections["ENERGY"]
    photon = sections["SPEC_PH"]
    photon.copy_member("EPHOT", default_value=1000.0)
    for name in ("EMIN", "EMAX", "EMINEV", "EMAXEV"):
        energy.copy_member(name, info="Initialization bound; CLPES replaces the spectral window using core energies +/-3 eV.")
    sections["SPEC_CL"] = Section("SPEC_CL", [
        V("IT", Integer(min=1), 1, info="Potential type; native selector also includes sites of the same atomic number."),
        V("CL", Keyword(*[f"{n}{l}" for n in range(1, 8) for i, l in enumerate("SPDF") if i < n]), "2P", is_always_added=True),
        V("IE_ICST", Integer(min=1), 1, info="Core state index, used only for NE=1."),
    ])
    return InputParametersDefinition(
        task.name.lower(), sections,
        validators=_validate_clpes,
        info="Core-level photoemission and photoelectron diffraction",
        description="Ordered potential only: native CLPES stops for CPA. Energy window is generated from core levels +/-3 eV; NE=1 selects IE_ICST. Photon energy must exceed the emission threshold.",
    )


@only_complete
def _validate_clpes(p):
    if p.TASK.INPVER() == 0:
        return None
    if p.SPEC_PH.NPOL() is not None and p.SPEC_PH.NPOL() not in ("1", "2"):
        yield DataValidityError("CLPES does not implement NPOL=0 or 3.")
    if p.ENERGY.SPLITSS() or len(p.ENERGY.NE()) != 1:
        yield DataValidityError("CLPES requires a single energy mesh without SPLITSS.")
    if p.ENERGY.NE()[0] == 1 and p.SPEC_CL.IE_ICST() > 4 * "SPDF".index(p.SPEC_CL.CL()[1]) + 2:
        yield DataValidityError("IE_ICST exceeds the selected core shell state count.")
    if p.SPEC_EL.NT() != 1 or p.SPEC_EL.NP() != 1:
        yield DataValidityError("This CLPES definition audits fixed electron angles only.")
    for name in ("THETA", "PHI"):
        v = p.SPEC_EL[name]()
        if not np.all(np.isfinite(v)) or v[0] != v[-1]:
            yield DataValidityError("Use fixed finite electron angles for CLPES.")
    if any(p.SPEC_EL[n]() is not None for n in ("KA", "K1", "K2", "K3", "K4", "NK1", "NK2", "NK3", "NK4")):
        yield DataValidityError("Momentum scans are outside this CLPES definition.")
    for name in ("EWORK_EV", "IMV_INI_EV", "IMV_FIN_EV"):
        if not np.isfinite(p.ENERGY[name]()) or p.ENERGY[name]() < 0:
            yield DataValidityError(f"{name} must be finite and nonnegative.")
    if not np.isfinite(p.SPEC_PH.EPHOT()) or p.SPEC_PH.EPHOT() <= 0:
        yield DataValidityError("EPHOT must be finite and positive; also choose it above the core emission threshold.")
