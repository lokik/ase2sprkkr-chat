"""Stoner parameter input audited against SPR-KKR 9.7."""
import numpy as np
from ...common.warnings import DataValidityError, only_complete
from ..input_parameters_definitions import InputParametersDefinition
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


@only_complete
def _validate_stoner(parameters):
    energy = parameters.ENERGY
    if energy.ImE() != 0:
        yield DataValidityError("STONER requires a real energy at EF.")
    for name in ("EMIN", "EMAX"):
        if energy[name]() is not None or energy[name + "EV"]() not in (None, 0):
            yield DataValidityError("STONER energy bounds must delegate to EF or use a zero relative offset.")
    if parameters.SITES.NL() is not None and np.any(np.asarray(parameters.SITES.NL()) < 3):
        yield DataValidityError("STONER accesses the d channel unconditionally; every NL must be at least 3.")


def definition():
    energy = ENERGY(allowed_grids=(0,), ne_max=1, single_contour=True, emin=None, emin_info="Omitted bound delegates to EF",
                    emax=None, emax_info="Omitted bound delegates to EF",
                    grid=0, ne=1)
    schema = InputParametersDefinition(
        "stoner",
        [
            CONTROL("STONER"),
            MODE(allowed_modes=("FREL",)),
            TAU(directory=True),
            energy,
            SITES(),
            STRCONST(),
            TASK("STONER"),
        ],
        validators=_validate_stoner,
        info="Stoner parameter from the DOS and radial wave functions at EF.",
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
