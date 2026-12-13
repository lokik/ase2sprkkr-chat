"""SOCPAR: single-site SOC and exchange parameters (SPR-KKR 9.7)."""
from ...common.configuration_expressions import IsSet, First, Equal, Not, WarnIf
from ...common.grammar_types import Integer
from ..input_parameters_definitions import InputParametersDefinition, InputSectionDefinition as Section, InputValueDefinition as V
from ..task_definition import TaskDefinition
from ..task_file import TaskFile
from .sections import CONTROL, ENERGY, MODE, STRCONST, TASK, TAU


task = TaskDefinition(
    "SOCPAR",
    supports={"3d", "2d"},
    experimental=True,
    executable="kkrgen",
    mpi=False,
    result_files=(
        TaskFile("{DATASET_ADSI}_soc_*.agr", kind="pattern"),
        TaskFile("{DATASET_ADSI}_exc_*.agr", kind="pattern"),
    ),
)



def definition():
    energy = ENERGY(single_contour=True, allow_single_point=True, emax=None, grid=1, ne=300)
    energy["SPLITSS"].fixed_value = False
    energy["ImE"].fixed_value = 0.0
    energy["GRID"].warning_condition = WarnIf(Not(Equal(First("ENERGY.GRID"), "1")),
        "SOCPAR uses the real part of ETAB; GRID=1 supplies a direct real-energy scan. "
        "Complex contours are projected onto the real axis.")
    mode = MODE(allowed_op=("NONE", "BROOKS", "SIGMA"), warning_condition=WarnIf(Not(Equal("MODE.MODE", "FREL")),
        "SOCPAR uses relativistic wave-function channels and forces BS-SOC; "
        "non-fully-relativistic MODE settings are unverified."))
    mode["SOC"].warning_condition = WarnIf(IsSet("MODE.SOC", explicit=True),
        "SOCPAR overwrites MODE.SOC scaling with SOCTL=1e-3.")
    return InputParametersDefinition(
        "socpar",
        [
            CONTROL("SOCPAR"),
            mode,
            TAU(),
            energy,
            Section("SITES", [V("NL", Integer(min=2, max=51), 3,
                info="Common angular momentum cutoff (the first discarded l-space)",
                description="SOCPAR evaluates all types up to the global NL, but SSITE computes "
                            "wave functions only up to each type's local NLT. A single NL for all "
                            "sites avoids accessing missing wave functions. NL>=2 includes p states; "
                            "NL<=51 fits the 50 orbital legends.")]),
            STRCONST(),
            TASK("SOCPAR"),
        ],
        info="Calculate single-site spin-orbit and exchange parameters (ASA, serial).",
        description="All atomic types and l=1..NL-1 are evaluated; no task-specific options are read. "
                    "SPR-KKR forces BS-SOC, suppresses the magnetic field and sets SOC scaling to 1e-3. "
                    "FULLPOT, DMFT and LDA+U are unsupported. The exchange-output eV label "
                    "does not match its unconverted Ry values in the 9.7 source."
    )
