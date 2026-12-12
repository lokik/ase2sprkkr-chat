"""Dedicated SPLEED input, with incident energies in eV."""
from ...common.warnings import DataValidityError, only_complete
from .shared.spec import spec_sections, SPEC_ENERGY, SPEC_EL, SPEC_STR, spec_task_definition
from ..input_parameters_definitions import InputParametersDefinition


task = spec_task_definition("SPLEED", output_reader="SPLEED")


@only_complete
def _validate_spleed(parameters):
    if parameters.TASK.INPVER() == 0:
        return None
    if parameters.ENERGY.EMIN.is_set() or parameters.ENERGY.EMAX.is_set():
        yield DataValidityError("Use EMINEV/EMAXEV for incident energies; the SPLEED reader rereads these as eV, not relative to EF.")
    lo, hi = parameters.ENERGY.EMINEV(), parameters.ENERGY.EMAXEV()
    if lo is None or hi is None or lo <= 0 or hi < lo:
        yield DataValidityError("Set positive incident EMINEV<=EMAXEV in eV.")
    for name in ("THETA", "PHI"):
        bounds = parameters.SPEC_EL[name]()
        if bounds[0] != bounds[-1]:
            yield DataValidityError("This SPLEED definition uses fixed incidence angles.")
    if parameters.SPEC_EL.NT() != 1 or parameters.SPEC_EL.NP() != 1:
        yield DataValidityError("Fixed-angle SPLEED requires NT=NP=1.")
    if parameters.SPEC_EL.POL0.is_set() or parameters.SPEC_EL.POL0L.is_set():
        yield DataValidityError("This SPLEED definition uses POL_E; POL0/POL0L alternatives are not audited.")


def definition():
    energy = SPEC_ENERGY(
        paired_relative_bounds=False,
        eminev=11.0, emaxev=60.0, ne=200, ne_min=2,
        imv_ini_ev=0.2, imv_fin_ev=0.2,
        emin_info="Incident energy lower bound",
        emax_info="Incident energy upper bound",
        eminev_info="Incident energy lower bound in eV; NOT relative to EF in SPLEED.",
        emaxev_info="Incident energy upper bound in eV; NOT relative to EF in SPLEED.",
    )
    sections = spec_sections(
        "SPLEED",
        energy=energy,
        photon=False,
        electron=SPEC_EL(theta=45., phi=270., spol=1, momentum=False),
        structure=SPEC_STR(n_layer=1, nlat_g_vec=30),
    )
    return InputParametersDefinition(
        "spleed", sections,
        validators=_validate_spleed,
        info="Spin-polarized low-energy electron diffraction",
        description="Dedicated fixed-angle SPLEED. Incident energies are read as eV. Native SPOL default 1 is retained. "
                    "Modern input requires NE>=2 here; momentum and alternative polarization workflows are not audited.",
    )
