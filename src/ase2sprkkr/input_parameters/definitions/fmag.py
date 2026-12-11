"""Magnetic form factor from integrated densities, SPR-KKR 9.7."""
from ...common.warnings import DataValidityError, DataValidityWarning, only_complete
from ..input_parameters_definitions import InputParametersDefinition as InputParameters
from ..task_definition import TaskDefinition
from ._sections import CONTROL, ENERGY, MODE, SITES, STRCONST, TASK, TAU


@only_complete
def _validate_fmag(parameters):
    if parameters.ENERGY.GRID()[0] != "5":
        yield DataValidityWarning("FMAG expects an occupied-state integration contour; native FMAG check requests GRID=5.")
    if parameters.ENERGY.SPLITSS() or len(parameters.ENERGY.GRID()) > 1 or len(parameters.ENERGY.NE()) > 1:
        yield DataValidityError("FMAG forces NEPATH=1 and DENSITY uses the first energy path; no split contour is supported.")
    if parameters.MODE.MODE() in ("NREL", "SREL"):
        yield DataValidityWarning("Non-spin-polarized FMAG can divide by zero while normalizing spin/orbital form factors.")


task = TaskDefinition("FMAG", supports={"3d", "2d"}, experimental=True, executable="kkrgen", mpi=True, result_files=("{DATASET_ADSI}_fmag_*.agr", "{DATASET_ADSI}_dens_*.agr"))


def definition():
    schema = InputParameters(
        task.name.lower(),
        [CONTROL("FMAG"), TAU(), MODE(), STRCONST(), ENERGY(emax=None, ne=30), TASK("FMAG"), SITES()],
        validators=_validate_fmag,
        info="Magnetic form factor from charge, spin and orbital densities (ASA).",
        description="No task-specific form-factor options are read. FMAG becomes E-INTEGRAL internally. "
                    "The momentum mesh is fixed to 100 points. FULLPOT stops in GEN. "
                    "Normalization of a zero magnetic moment is unguarded in SPR-KKR. Numerical output is unverified."
    )
    return schema
