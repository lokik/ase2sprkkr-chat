"""Paramagnetic current density from integrated Green functions, SPR-KKR 9.7."""
from ...common.warnings import DataValidityError, DataValidityWarning, only_complete
from ..input_parameters_definitions import InputParametersDefinition
from ..task_definition import TaskDefinition
from ._sections import CONTROL, ENERGY, MODE, SITES, STRCONST, TASK, TAU


@only_complete
def _validate_jorb(parameters):
    if parameters.ENERGY.GRID()[0] not in ("5", "11"):
        yield DataValidityWarning("JORB expects an occupied-state integration contour; the E-INTEGRAL default is GRID=5.")
    if parameters.MODE.MODE() is not None:
        yield DataValidityError("JORB uses relativistic wave functions and angular couplings; use FREL.")


task = TaskDefinition("JORB", supports={"3d", "2d"}, experimental=True, executable="kkrgen", mpi=False, result_files=("{DATASET}_JORB.dat", "{DATASET}_JORB_UP.dat", "{DATASET}_JORB_DN.dat"))


def definition():
    return InputParametersDefinition(
        "jorb",
        [CONTROL("JORB", single_contour=True), TAU(), MODE(), STRCONST(), ENERGY(emax=None, ne=30, allow_grid11=True, single_contour=True), TASK("JORB"), SITES()],
        validators=_validate_jorb,
        info="Valence paramagnetic current density in the full-potential formalism.",
        description="No task-specific options are read. JORB becomes E-INTEGRAL internally. "
                    "The final ORBCURDNS call is skipped by the native MPI postprocessing guard. "
                    "Only the fully relativistic serial workflow is exposed. Numerical output is unverified."
    )
