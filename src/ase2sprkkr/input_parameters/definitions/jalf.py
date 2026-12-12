"""Dirac-alpha current density from integrated Green functions, SPR-KKR 9.7."""
from ...common.warnings import DataValidityError, DataValidityWarning, only_complete
from ..input_parameters_definitions import InputParametersDefinition
from ..task_definition import TaskDefinition
from ..task_file import TaskFile
from .sections import CONTROL, ENERGY, MODE, SITES, STRCONST, TASK, TAU


task = TaskDefinition("JALF", supports={"3d", "2d"}, experimental=True, executable="kkrgen", mpi=False, output_files=(TaskFile("{DATASET}_JALF.dat", scientific=True), "curdns1", "curdns2", "curdns3"))


@only_complete
def _validate_jalf(parameters):
    if parameters.ENERGY.GRID()[0] not in ("5", "11"):
        yield DataValidityWarning("JALF expects an occupied-state integration contour; the E-INTEGRAL default is GRID=5.")
    nl = parameters.SITES.NL()
    if nl is not None and max(nl) < 3:
        yield DataValidityError("JALF diagnostics access three channels of JDNST; NL must provide NLMAX>=3.")


def definition():
    return InputParametersDefinition(
        "jalf",
        [
            CONTROL("JALF"),
            MODE(allowed_modes=("FREL",)),
            TAU(),
            ENERGY(emax=None, ne=30, allowed_grids=range(12), single_contour=True),
            SITES(),
            STRCONST(),
            TASK("JALF"),
        ],
        validators=_validate_jalf,
        info="Valence current density from Dirac alpha matrices, with magnetic moment.",
        description="No task-specific options are read. JALF becomes E-INTEGRAL internally. "
                    "The final CURDNS call is skipped by the native MPI postprocessing guard. "
                    "Only the fully relativistic serial workflow is exposed. Numerical output is unverified."
    )
