"""KKRSPEC band calculation, distinct from BSF and EKREL."""
from ...common.grammar_types import Integer, Real
from ...common.warnings import only_complete
from ..input_parameters_definitions import InputParametersDefinition
from ..input_parameters_definitions import InputValueDefinition as V, InputSectionDefinition as Section
from .shared.spec import spec_sections, SPEC_ENERGY, SPEC_PH, SPEC_EL, spec_task_definition, validate_spec_momentum_mesh


task = spec_task_definition("BAND")


@only_complete
def _validate_band(parameters):
    if parameters.TASK.INPVER() == 0:
        return None
    yield from validate_spec_momentum_mesh(parameters.SPEC_EL)


def _positive(value):
    return value > 0 or "Value must be positive."


def definition():
    sections = spec_sections(
        "BAND",
        energy=SPEC_ENERGY(imv_ini_ev=0.0, imv_fin_ev=0.0),
        photon=SPEC_PH(validate_energy=False),
        electron=SPEC_EL(k1=[0., 0.], nk1=1, k1_required=True),
    )
    sections["SPEC_BAND"] = Section("SPEC_BAND", [
        V("NEIGMAX", Integer(min=1), 100000, info="Capacity for accepted band roots; native stops when exhausted."),
        V("EIG_IME", Real(condition=_positive), 0.01, info="Positive cutoff on abs(Im(kz)); explicitly supplied to prevent damping-dependent native fallback."),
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
