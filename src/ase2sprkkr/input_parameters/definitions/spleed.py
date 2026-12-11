"""Dedicated SPLEED input, with incident energies in eV."""
import numpy as np
from ...common.warnings import DataValidityError, only_complete
from ._spec import spec_sections, spec_energy, spec_task
from ..input_parameters_definitions import InputParametersDefinition


task = spec_task("SPLEED", output_reader="SPLEED")


def definition():
    energy = spec_energy(
        eminev=11.0, emaxev=60.0, ne=200, ne_min=2,
        imv_ini_ev=0.2, imv_fin_ev=0.2,
        emin_info="Incident energy lower bound",
        emax_info="Incident energy upper bound",
        eminev_info="Incident energy lower bound in eV; NOT relative to EF in SPLEED.",
        emaxev_info="Incident energy upper bound in eV; NOT relative to EF in SPLEED.",
    )
    sections = spec_sections(task.name, energy=energy, photon=False, theta=45., phi=270., spol=1)
    sections["SPEC_STR"].copy_member("N_LAYER", default_value=1)
    sections["SPEC_STR"].copy_member("NLAT_G_VEC", default_value=30)
    return InputParametersDefinition(
        task.name.lower(), sections,
        validators=_validate_spleed,
        info="Spin-polarized low-energy electron diffraction",
        description="Dedicated fixed-angle SPLEED. Incident energies are read as eV. Native SPOL default 1 is retained. "
                    "Modern input requires NE>=2 here; momentum and alternative polarization workflows are not audited.",
    )


@only_complete
def _validate_spleed(p):
    if p.TASK.INPVER() == 0:
        return None
    if p.ENERGY.EMIN.is_set() or p.ENERGY.EMAX.is_set():
        yield DataValidityError("Use EMINEV/EMAXEV for incident energies; the SPLEED reader rereads these as eV, not relative to EF.")
    lo, hi = p.ENERGY.EMINEV(), p.ENERGY.EMAXEV()
    if lo is None or hi is None or not np.isfinite(lo) or not np.isfinite(hi) or lo <= 0 or hi < lo:
        yield DataValidityError("Set finite positive incident EMINEV<=EMAXEV in eV.")
    if len(p.ENERGY.NE()) != 1 or p.ENERGY.NE()[0] < 2 or p.ENERGY.SPLITSS():
        yield DataValidityError("Use a single SPLEED mesh with NE>=2 without SPLITSS; native one-point energy handling is inconsistent.")
    if any(p.SPEC_EL[name]() is not None for name in ("KA", "K1", "K2", "K3", "K4", "NK1", "NK2", "NK3", "NK4")):
        yield DataValidityError("This SPLEED definition audits angular incidence only, not momentum scans.")
    for name in ("THETA", "PHI"):
        bounds = p.SPEC_EL[name]()
        if not np.all(np.isfinite(bounds)) or bounds[0] != bounds[-1]:
            yield DataValidityError("This SPLEED definition uses fixed finite incidence angles.")
    if p.SPEC_EL.NT() != 1 or p.SPEC_EL.NP() != 1:
        yield DataValidityError("Fixed-angle SPLEED requires NT=NP=1.")
    for name in ("EWORK_EV", "IMV_INI_EV", "IMV_FIN_EV"):
        value = p.ENERGY[name]()
        if not np.isfinite(value) or value < 0:
            yield DataValidityError(f"{name} must be finite and nonnegative.")
    if p.SPEC_EL.POL0.is_set() or p.SPEC_EL.POL0L.is_set():
        yield DataValidityError("This SPLEED definition uses POL_E; POL0/POL0L alternatives are not audited.")
