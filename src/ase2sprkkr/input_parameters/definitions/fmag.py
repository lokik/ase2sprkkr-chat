"""Magnetic form factor from integrated densities, SPR-KKR 9.7."""
from ..input_parameters_definitions import InputParametersDefinition
from ..task_definition import TaskDefinition
from ..task_file import TaskFile
from .sections import CONTROL, ENERGY, MODE, SITES, STRCONST, TASK, TAU


task = TaskDefinition("FMAG", supports={"3d", "2d"}, experimental=True, executable="kkrgen", mpi=True, result_files=(TaskFile("{DATASET_ADSI}_fmag_*.agr", kind="pattern"), TaskFile("{DATASET_ADSI}_dens_*.agr", kind="pattern")))


def definition():
    return InputParametersDefinition(
        "fmag",
        [
            CONTROL("FMAG"),
            MODE(allowed_modes=("FREL", "SP-SREL")),
            TAU(),
            ENERGY(emax=None, allowed_grids=5, ne=30, single_contour=True),
            SITES(),
            STRCONST(),
            TASK("FMAG"),
        ],
        info="Magnetic form factor from charge, spin and orbital densities (ASA).",
        description="No task-specific form-factor options are read. FMAG becomes E-INTEGRAL internally. "
                    "The momentum mesh is fixed to 100 points. FULLPOT stops in GEN. "
                    "Normalization of a zero magnetic moment is unguarded in SPR-KKR. Numerical output is unverified."
    )
