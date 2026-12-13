"""Experimental molecular bonding analysis (SPR-KKR 9.7)."""
from ...common.configuration_expressions import Equal, WarnIf
from ..input_parameters_definitions import InputParametersDefinition
from ..task_definition import TaskDefinition
from .sections import CONTROL, ENERGY, MODE, SITES, STRCONST, TASK, TAU


task = TaskDefinition(
    "BONDING",
    supports=(),
    experimental=True,
    executable="kkrgen",
    mpi=False,
    output_files=("fort.22",),
)


def definition():
    tau = TAU(allowed_bzint="CLUSTER", fixed_mol=True, nshlclu=0)
    energy = ENERGY(single_contour=True, emax=1.0, grid=3, ne=300, ne_min=2, ime=0.01)
    energy["EMAX"].set_info("Explicit upper scan bound in Ry")
    return InputParametersDefinition(
        "bonding",
        [
            CONTROL("BONDING"),
            # CLUBONDING has a two-spin-block path for IREL<=2, but requires scratch TAU data.
            MODE(allowed_modes=("FREL", "SP-SREL"), warning_condition=WarnIf(
                Equal("MODE.MODE", "SP-SREL"),
                "BONDING SP-SREL has an unaudited two-spin-block scratch TAU workflow.")),
            tau,
            energy,
            SITES(),
            STRCONST(),
            TASK("BONDING"),
        ],
        info="Experimental bonding analysis of molecular site 1.",
        description="Native 9.7 TAU_DRIVE supplies KTAUIJ=0, while CLUBONDING reads scratch units "
                    "that require KTAUIJ>=2. The native workflow needs repair before numerical use. "
                    "CLUBONDING also returns silently for KMROT!=0 and writes to unit 22."
    )
