"""KKRSPEC band calculation, distinct from BSF and EKREL."""
from ...common.grammar_types import Integer, Real
from ..input_parameters_definitions import InputParametersDefinition
from ..input_parameters_definitions import InputValueDefinition as V, InputSectionDefinition as Section
from .shared.spec import spec_sections, SPEC_ENERGY, SPEC_PH, spec_task_definition


task = spec_task_definition("BAND")


def definition():
    sections = spec_sections(
        "BAND",
        energy=SPEC_ENERGY(imv_ini_ev=0.0, imv_fin_ev=0.0),
        photon=SPEC_PH(allow_nonpositive_energy=True),
    )
    sections["SPEC_BAND"] = Section("SPEC_BAND", [
        V("NEIGMAX", Integer(min=1), 100000, info="Capacity for accepted band roots; native stops when exhausted."),
        V("EIG_IME", Real(gt=0), 0.01, info="Positive cutoff on abs(Im(kz)); explicitly supplied to prevent damping-dependent native fallback."),
        V("CALC_TRANS_PROB", False, info="Also calculate TRLEED transmission probabilities; advanced numerical workflow."),
    ])
    return InputParametersDefinition(
        "band", sections,
        info="KKRSPEC Bloch band calculation",
        description="KKRSPEC BAND uses transfer-matrix Bloch eigenvalues and a kz imaginary-part filter. "
                    "It is not BSF or EKREL. The default electron geometry is normal incidence (k_parallel=0); spectral range is relative to EF. "
                    "Transmission, many-body, full-potential and parallel calculations have not been numerically verified.",
    )
