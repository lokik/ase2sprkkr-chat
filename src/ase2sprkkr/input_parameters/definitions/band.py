"""KKRSPEC band calculation, distinct from BSF and EKREL."""
import numpy as np
from ...common.grammar_types import Integer
from ...common.warnings import DataValidityError, only_complete
from ..input_parameters_definitions import InputParametersDefinition
from ..input_parameters_definitions import InputValueDefinition as V, InputSectionDefinition as Section
from .shared.spec import spec_sections, SPEC_ENERGY, spec_task


task = spec_task("BAND")


def definition():
    sections = spec_sections("BAND", energy=SPEC_ENERGY(imv_ini_ev=0.0, imv_fin_ev=0.0))
    electron = sections["SPEC_EL"]
    electron["K1"].default_value = [0., 0.]
    electron["K1"].is_always_added = True
    electron["NK1"].default_value = 1
    electron["NK1"].is_always_added = True
    sections["SPEC_BAND"] = Section("SPEC_BAND", [
        V("NEIGMAX", Integer(min=1), 100000, info="Capacity for accepted band roots; native stops when exhausted."),
        V("EIG_IME", 0.01, info="Positive cutoff on abs(Im(kz)); explicitly supplied to prevent damping-dependent native fallback."),
        V("CALC_TRANS_PROB", False, info="Also calculate TRLEED transmission probabilities; advanced numerical workflow."),
    ])
    return InputParametersDefinition(
        "band", sections,
        validators=_validate_band,
        info="KKRSPEC Bloch band calculation",
        description="KKRSPEC BAND uses transfer-matrix Bloch eigenvalues and a kz imaginary-part filter. "
                    "It is not BSF or EKREL. Default momentum mesh is one k_parallel point; spectral range is relative to EF. "
                    "Transmission, many-body, full-potential and parallel branches are not numerically certified.",
    )


@only_complete
def _validate_band(p):
    if p.TASK.INPVER() == 0:
        return None
    if not np.isfinite(p.SPEC_BAND.EIG_IME()) or p.SPEC_BAND.EIG_IME() <= 0:
        yield DataValidityError("EIG_IME must be finite and positive; native uses a strict inequality.")
    if p.ENERGY.SPLITSS() or len(p.ENERGY.NE()) != 1:
        yield DataValidityError("Use one BAND energy mesh without SPLITSS.")
    for name in ("EWORK_EV", "IMV_INI_EV", "IMV_FIN_EV"):
        if not np.isfinite(p.ENERGY[name]()) or p.ENERGY[name]() < 0:
            yield DataValidityError(f"{name} must be finite and nonnegative.")
    if any(p.SPEC_EL[name]() is not None for name in ("K3", "K4", "NK3", "NK4")):
        yield DataValidityError("Native SPEC_INPUT does not read K3/K4/NK3/NK4.")
    if p.SPEC_EL.K1() is None:
        yield DataValidityError("This BAND definition requires an explicit K1 momentum mesh.")
    for vector, count in (("K1", "NK1"), ("K2", "NK2")):
        values = p.SPEC_EL[vector]()
        if values is not None and (not np.all(np.isfinite(values)) or p.SPEC_EL[count]() is None):
            yield DataValidityError(f"{vector} must be finite and requires {count}.")
