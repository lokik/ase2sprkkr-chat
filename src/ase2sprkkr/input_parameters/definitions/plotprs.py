"""Radial potential, density and shape-function plots (SPR-KKR 9.7)."""
from ...common.warnings import DataValidityError, DataValidityWarning, only_complete
from ..input_parameters_definitions import InputParametersDefinition
from ..task_definition import TaskDefinition
from ..task_file import TaskFile
from ._sections import CONTROL, ENERGY, MODE, SITES, STRCONST, TASK, TAU


@only_complete
def _validate_plotprs(parameters):
    if parameters.MODE.OP() in ("DMFT", "LDA+U"):
        yield DataValidityError("PLOTPRS does not support DMFT or LDA+U (GEN).")
    if parameters.TASK.HFF():
        yield DataValidityWarning("PLOTPRS plots stored radial data and does not run the hyperfine-field calculation loop.")
    if parameters.ENERGY.NE()[0] > 1:
        yield DataValidityWarning(
            "PLOTPRS reads existing radial data; ENERGY.NE does not define a plot spectrum.")


task = TaskDefinition("PLOTPRS", supports={"3d", "2d"}, experimental=True, executable="kkrgen", mpi=False, result_files=(
        TaskFile("{DATASET}_V_*.agr", kind="pattern"),
        TaskFile("{DATASET}_VNS_*.agr", kind="pattern"),
        TaskFile("{DATASET}_RHO_*.agr", kind="pattern"),
        TaskFile("{DATASET}_RNS_*.agr", kind="pattern"),
        TaskFile("{DATASET}_SFN_M*.agr", kind="pattern"),
    ))


def definition():
    # INIT_MOD_ENERGY requires NEMAX>0 even though no energy loop is run.
    energy = ENERGY(contour_initialization="skip", allow_single_point=True, emax=None, emax_info="Unused upper energy; omitted retains the native Fermi-energy default",
                    grid=1, ne=1)
    return InputParametersDefinition(
        "plotprs",
        [CONTROL("PLOTPRS"), TAU(), MODE(), STRCONST(), energy, TASK("PLOTPRS"), SITES()],
        validators=_validate_plotprs,
        info="Plot existing radial potentials, densities and full-potential shape functions (serial).",
        description="PLOTPRS enables all three plot groups. ASA writes spherical potentials and "
                    "densities; FULLPOT adds nonspherical components and shape functions per radial mesh. "
                    "The potential must already contain the radial data. This task does not create "
                    "a self-consistent density or new shape functions. No task-specific options are read. "
                    "DMFT and LDA+U are unsupported. Selective PLOTPOT/PLOTRHO/PLOTSFN task aliases "
                    "are not registered by this definition; standalone PLOTRHO has a native allocation bug."
    )
