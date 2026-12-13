"""Dedicated SPLEED input, with incident energies in eV."""
import numpy as np

from ...common.configuration_expressions import ErrorIf, Greater, If, IsSet, Or
from ...common.grammar_types import Real, SetOf
from ...common.warnings import DataValidityError, only_complete
from .shared.spec import MODERN_INPUT, spec_sections, SPEC_ENERGY, SPEC_EL, SPEC_STR, spec_task_definition
from ..input_parameters_definitions import InputParametersDefinition, InputValueDefinition as V


task = spec_task_definition("SPLEED", output_reader="SPLEED")


def _nonzero_polarization(value):
    return bool(np.abs(value).sum() > 1e-16) or "The polarization vector must be nonzero."


@only_complete
def _validate_polarization(SPEC_EL):
    if MODERN_INPUT(SPEC_EL) and sum(
        SPEC_EL[name]() is not None for name in ("POL_E", "POL0", "POL0L")
    ) != 1:
        return DataValidityError("Specify exactly one of POL_E, POL0 and POL0L.",
                                 paths=[("SPEC_EL", name) for name in ("POL_E", "POL0", "POL0L")])


def definition():
    energy = SPEC_ENERGY(
        emin=False, emax=False, eminev=None, emaxev=None,
        ne=200, ne_min=2,
        imv_ini_ev=0.2, imv_fin_ev=0.2,
    )
    energy["EMINEV"] = V("EMINEV", Real(gt=0), 11.0, is_required=True,
                         condition=MODERN_INPUT, info="Incident energy lower bound in eV.")
    energy["EMAXEV"] = V("EMAXEV", Real(gt=0), 60.0, is_required=True,
                         condition=MODERN_INPUT,
                         validators=ErrorIf(Greater("ENERGY.EMINEV", "ENERGY.EMAXEV"),
                                            "EMINEV must not exceed EMAXEV.",
                                            paths=(("ENERGY", "EMINEV"), ("ENERGY", "EMAXEV"))),
                         info="Incident energy upper bound in eV.")

    electron = SPEC_EL(theta=45., phi=270., spol=1, angular_scan=False, momentum=False)
    electron["POL_E"].default_value = If(
        Or(IsSet("SPEC_EL.POL0", explicit=True), IsSet("SPEC_EL.POL0L", explicit=True)),
        None, "PZ",
    )
    electron["POL0"] = V("POL0", SetOf(Real(), length=3, condition=_nonzero_polarization),
                         is_required=False, condition=MODERN_INPUT,
                         info="Initial spin polarization in crystal coordinates.")
    electron["POL0L"] = V("POL0L", SetOf(Real(), length=3, condition=_nonzero_polarization),
                          is_required=False, condition=MODERN_INPUT,
                          info="Initial spin polarization in laboratory coordinates.")
    electron.validators += (_validate_polarization,)

    return InputParametersDefinition(
        "spleed", spec_sections("SPLEED", energy=energy, photon=False, electron=electron,
                                structure=SPEC_STR(n_layer=1, nlat_g_vec=30)),
        info="Spin-polarized low-energy electron diffraction",
        description="Dedicated fixed-angle SPLEED. Incident energies are read as eV. Native SPOL default 1 is retained. "
                    "Modern input requires NE>=2; choose POL_E, POL0 or POL0L.",
    )
