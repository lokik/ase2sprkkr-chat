"""Magnetic form factor from integrated densities, SPR-KKR 9.7."""
from ...common.warnings import DataValidityWarning, only_complete
from ..input_parameters_definitions import InputParametersDefinition
from ..task_definition import TaskDefinition
from ..task_file import TaskFile
from .sections import CONTROL, ENERGY, MODE, SITES, STRCONST, TASK, TAU


task = TaskDefinition("FMAG", supports={"3d", "2d"}, experimental=True, executable="kkrgen", mpi=True, result_files=(TaskFile("{DATASET_ADSI}_fmag_*.agr", kind="pattern"), TaskFile("{DATASET_ADSI}_dens_*.agr", kind="pattern")))


@only_complete
def _validate_fmag(parameters):
    if parameters.ENERGY.GRID()[0] != "5":
        yield DataValidityWarning("FMAG expects an occupied-state integration contour; native FMAG check requests GRID=5.")
    if parameters.MODE.MODE() in ("NREL", "SREL"):
        yield DataValidityWarning("Non-spin-polarized FMAG can divide by zero while normalizing spin/orbital form factors.")


def definition():
    return InputParametersDefinition(
        "fmag",
        [
            CONTROL("FMAG"),
            MODE(),
            TAU(),
            ENERGY(emax=None, ne=30, single_contour=True),
            SITES(),
            STRCONST(),
            TASK("FMAG"),
        ],
        validators=_validate_fmag,
        info="Magnetic form factor from charge, spin and orbital densities (ASA).",
        description="No task-specific form-factor options are read. FMAG becomes E-INTEGRAL internally. "
                    "The momentum mesh is fixed to 100 points. FULLPOT stops in GEN. "
                    "Normalization of a zero magnetic moment is unguarded in SPR-KKR. Numerical output is unverified."
    )
