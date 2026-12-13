"""JXC task definition."""

from ...common.configuration_expressions import Value
from ...common.generated_configuration_definitions import GeneratedValueDefinition
from ...common.grammar_types import flag
from ...common.warnings import DataValidityError, only_complete
from ..input_parameters_definitions import (
    InputParametersDefinition, InputValueDefinition as V, InputSectionDefinition as Section,
)
from ..expressions import RequestedTask
from .sections import CONTROL, TAU, ENERGY, SITES, STRCONST, MODE
from .shared.geometry import cluster_options


task_selectors = ("JXC", "DMI")


def _initialize_from_result(parameters, result):
    parameters.ENERGY.EMIN.set_default(result.last_iteration.energy.EMIN())


def _jxc_default(option):
    """Use the requested task for new inputs; infer native DMI-only on read."""
    requested = option._root.requested_task_name
    if requested is not None:
        return requested == "JXC"
    return not option._parent.DMI()


def _selected_task_name(section):
    return "JXC" if section.JXC() or not section.DMI() else "DMI"


def _jxc_mode_warning_condition(option, why):
    return (
        "JXC task does not support SREL (scalar relativity without spin) or "
        "NREL (no relativity at all) MODE. Please change MODE.MODE, or "
        "the computation will fail."
        if option() in ("SREL", "NREL")
        else None
    )


@only_complete
def _validate_jxc(parameters):

    jxc = parameters.TASK.JXC()
    dmi = parameters.TASK.DMI()
    mode = parameters.MODE.MODE()

    if not jxc and not dmi:
        yield DataValidityError("At least one of TASK.JXC or TASK.DMI must be enabled.")
    embedded = parameters.CONTROL.CLUTYPE() == "embedded"
    if dmi and mode != "FREL":
        yield DataValidityError("DMI requires magnetic FREL.")
    elif embedded and mode != "FREL":
        # The explicit embedded tensor route (CLUXCPLTENSOR) is FREL-only.
        # In SP-SREL, GEN chooses XCPLJIJ vs CLUXCPLJIJ using IBZINT,
        # which is also needed for host TAUIJ setup. Do not claim that
        # this variant works until its full native workflow is validated.
        yield DataValidityError(
            "Embedded JXC/DMI currently requires FREL."
        )
    elif jxc and mode in ("NREL", "SREL"):
        yield DataValidityError("JXC requires magnetic FREL or SP-SREL.")


def definition():
    return InputParametersDefinition(
        "jxc",
        [
            CONTROL("JXC", fixed_nonmag=False),
            MODE(warning_condition=_jxc_mode_warning_condition),
            TAU(bzint="POINTS", allowed_bzint=("POINTS",)),
            ENERGY(allowed_grids=(5,), single_contour=True, ne=30, ime=0.01),
            SITES(),
            STRCONST(),
            Section(
                "TASK",
                [
                    V("JXC", flag, default_value=_jxc_default, is_required=False,
                      info="Calculate exchange couplings and exchange tensor."),
                    V("DMI", flag, default_value=RequestedTask("DMI"), is_required=False,
                      info="Calculate Dzyaloshinskii-Moriya interaction vectors."),
                    GeneratedValueDefinition("TASK", _selected_task_name),
                    V("HFF", False, info="Enable the hyperfine-field calculation."),
                    *cluster_options(),
                ],
            ),
        ],
        task_name=Value("TASK.TASK"),
        initialize_from_result=_initialize_from_result,
        info="JXC / DMI",
        validators=_validate_jxc,
        description="Magnetic E-INTEGRAL JXC/DMI: periodic FREL tensor and DMIVECTOR "
                    "or SP-SREL scalar Jij; embedded CLUGEN supports the FREL "
                    "CLUXCPLTENSOR branch with separate output filenames.",
    )
