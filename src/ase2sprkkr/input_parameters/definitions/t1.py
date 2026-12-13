"""Nuclear spin relaxation, with initialization safeguards for SPR-KKR 9.7."""
from ...common.configuration_expressions import Equal, WarnIf
from ...common.grammar_types import Integer, SetOf, flag
from ..input_parameters_definitions import InputParametersDefinition, InputValueDefinition as V
from ..task_definition import TaskDefinition
from .sections import CONTROL, ENERGY, MODE, SITES, STRCONST, TASK, TAU


task = TaskDefinition(
    "T1",
    supports=(),
    experimental=True,
    executable="kkrgen",
    mpi=False,
)


def definition():
    control = CONTROL("T1", add=[V("RUNELOOP", flag, fixed_value=True, is_required=True,
                                    info="Override T1's native disabled energy loop to initialize TAUT.")])
    control["PRINT"].type.min = 1
    control["PRINT"].default_value = 1
    control["PRINT"].set_info("T1 needs >=1 to initialize matrix-print dimensions in SPR-KKR 9.7; RELT1 later resets it to 0.")
    energy = ENERGY(single_contour=True, allow_single_point=True, emin=False)
    energy["GRID"].fixed_value = 3
    energy["NE"].fixed_value = 1
    return InputParametersDefinition(
        "t1",
        [
            control,
            MODE(allowed_modes=("FREL", "SP-SREL"), warning_condition=WarnIf(Equal("MODE.MODE", "SP-SREL"),
                "T1 SP-SREL enters RELT1; its relativistic channel assumptions are unverified."), allowed_op=("NONE", "BROOKS", "SIGMA")),
            TAU(),
            energy,
            SITES(nl_type=SetOf(Integer(max=5))),  # RELT1 has only 10 kappa labels.
            STRCONST(),
            TASK("T1"),
        ],
        info="Nuclear spin relaxation at EF (ASA, serial; SPR-KKR numerical caveats).",
        description="No task-specific parameters are read. The energy is fixed at EF+i*ImE. "
                    "Nuclear data come from internal tables; no temperature or isotope option is read. "
                    "NREL/SREL, FULLPOT, DMFT and LDA+U are unavailable. PRINT=1 and RUNELOOP "
                    "are explicitly written to avoid native initialization defects. RELT1 additionally "
                    "uses signed kappa values as loop bounds, so numerical relaxation rates remain unverified."
    )
