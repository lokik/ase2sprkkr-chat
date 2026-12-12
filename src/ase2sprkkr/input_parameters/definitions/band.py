"""KKRSPEC band calculation, distinct from BSF and EKREL."""
from ...common.grammar_types import Integer
from ...common.warnings import DataValidityError, only_complete
from ..input_parameters_definitions import InputParametersDefinition
from ..input_parameters_definitions import InputValueDefinition as V, InputSectionDefinition as Section
from .shared.spec import spec_sections, SPEC_ENERGY, SPEC_PH, SPEC_EL, spec_task_definition, validate_spec_momentum_mesh


task = spec_task_definition("BAND")


@only_complete
def _validate_band(p):
    if p.TASK.INPVER() == 0:
        return None
    if p.SPEC_BAND.EIG_IME() <= 0:
        yield DataValidityError("EIG_IME must be positive; native uses a strict inequality.")
    if p.SPEC_EL.K1() is None:
        yield DataValidityError("This BAND definition requires an explicit K1 momentum mesh.")
    yield from validate_spec_momentum_mesh(p.SPEC_EL)


def definition():
    sections = spec_sections(
        "BAND",
        energy=SPEC_ENERGY(imv_ini_ev=0.0, imv_fin_ev=0.0),
        photon=SPEC_PH(validate_energy=False),
        electron=SPEC_EL(k1=[0., 0.], nk1=1),
    )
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
