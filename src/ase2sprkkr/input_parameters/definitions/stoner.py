"""Stoner parameter input audited against SPR-KKR 9.7."""
from ...common.configuration_expressions import And, Equal, IsSet, Not, Value, WarnIf
from ...common.grammar_types import Integer, SetOf
from ..input_parameters_definitions import InputParametersDefinition, InputValueDefinition as V
from ..task_definition import TaskDefinition
from ..task_file import TaskFile
from .shared.file_manifests import TAU_DIR
from .sections import CONTROL, ENERGY, MODE, SITES, STRCONST, TASK, TAU


task = TaskDefinition(
    "STONER", experimental=True, executable="kkrgen", mpi=False,
    supports={"3d", "2d"}, cache_files=(TAU_DIR,), result_files=(
        TaskFile("{DATASET_ADSI}_*_g-spin.dat", kind="pattern"),
        TaskFile("{DATASET_ADSI}_*_g-orb.dat", kind="pattern"),
        TaskFile("{DATASET_ADSI}_*_VWN_A-xc.dat", kind="pattern"),
    ))


def definition():
    energy = ENERGY(
        emin=None, emax=False, single_contour=True,
        add=[
            V("EMAX", float, fixed_value=Value("ENERGY.EMIN"), is_optional=True,
              info="Same energy as EMIN"),
            V("EMAXEV", float, fixed_value=Value("ENERGY.EMINEV"), is_optional=True,
              info="Same energy as EMINEV"),
        ],
    )
    energy["GRID"].fixed_value = 0
    energy["NE"].fixed_value = 1
    energy["ImE"].fixed_value = 0.0
    energy["EMIN"].set_info("Absolute evaluation energy in Ry; omit to use the Fermi energy")
    energy["EMINEV"].set_info("Evaluation energy relative to the Fermi level in eV")
    warning = ("The standard Stoner parameter is evaluated at the Fermi energy; "
               "results at other energies are nonstandard.")
    energy["EMIN"].warning_condition = WarnIf(IsSet("ENERGY.EMIN"), warning)
    energy["EMINEV"].warning_condition = WarnIf(
        And(IsSet("ENERGY.EMINEV"), Not(Equal("ENERGY.EMINEV", 0))), warning)
    schema = InputParametersDefinition(
        "stoner",
        [
            CONTROL("STONER"),
            MODE(allowed_modes=("FREL",)),
            TAU(directory=True),
            energy,
            SITES(nl_type=SetOf(Integer(min=3))),
            STRCONST(),
            TASK("STONER"),
        ],
        info="Stoner parameter from the DOS and radial wave functions (at EF by default).",
        description="No task-specific input options. Uses the VWN susceptibility kernel. "
                    "Native STONER enables reading a TAU directory and falls back to the normal KKRGEN calculation when no reusable TAU cache is available. "
                    "The final STONER branch is skipped by SPR-KKR in MPI mode. "
                    "Embedded clusters are unsupported: native SUSC_GAMMA loops over "
                    "host atom types, substitutes artificial host DOS and can read "
                    "unwritten host wave-function records (SPR-KKR 9.7 audit). "
                    "Only the fully relativistic, single-energy workflow is exposed; "
                    "numerical results and FULLPOT have not been verified."
    )
    # Native SUSC_GAMMA is not cluster-safe (host-type loops and missing WF).
    return schema
