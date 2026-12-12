"""Periodic ASA FREL DC conductivity, surface or sea plus surface."""
from ...common.grammar_types import Integer, SetOf
from ...common.warnings import DataValidityError, only_complete
from ..input_parameters_definitions import InputParametersDefinition, InputValueDefinition as V
from ..task_definition import TaskDefinition
from ..task_file import TaskFile
from .sections import CONTROL, TAU, MODE, CPA, STRCONST, ENERGY, TASK, SITES, SCF_FULLPOT
from .shared.geometry import frame_angles


task = TaskDefinition("SIGMA", supports={"3d", "2d"}, experimental=True, executable="kkrchi", mpi=False, result_files=(TaskFile("sigma?????.dat", kind="pattern"),))


@only_complete
def _validate_sigma(parameters):
    expected_grid = "0" if parameters.ENERGY.NE()[0] == 1 else "5"
    if parameters.ENERGY.GRID()[0] != expected_grid:
        yield DataValidityError("Use GRID=0, NE=1 for Fermi surface only, or one GRID=5 contour with NE>1 for sea plus surface; no SPLITSS.")
    if parameters.ENERGY.ImE() <= 0:
        yield DataValidityError("SIGMA requires positive ImE in this workflow.")
    projectors = parameters.TASK.SIGSPROJ()
    if projectors is not None:
        values = projectors.tolist()
        if values[0] not in (1, 9):
            yield DataValidityError("The first SIGSPROJ must be 1 or 9, as required by native SIG.")
        if len(values) != len(set(values)):
            yield DataValidityError("SIGSPROJ must not contain duplicates.")


def definition():
    return InputParametersDefinition(
        "sigma",
        [
            CONTROL("SIGMA"),
            MODE(allowed_modes=("FREL",), allowed_op=("NONE", "BROOKS")),
            TAU(allowed_bzint=("POINTS",)),
            ENERGY(allowed_grids=(0, 5), single_contour=True, grid=0, ne=1, ime=0.01),
            SITES(),
            STRCONST(),
            CPA(),
            SCF_FULLPOT(allowed=False),
            TASK("SIGMA", add=[
                V("SIGSPROJ", SetOf(Integer(min=1, max=16), min_length=1, max_length=16), is_optional=True,
                  info="Response operator indices; first must be 1 or 9. Omitted native FREL selection is 1..16."),
                V("SP_NO_ALPHA", False, info="Disable alpha part of the spin-polarization operator."),
                V("SP_NO_NABLA", False, info="Disable nabla part of the spin-polarization operator."),
                V("NOSYMSIG", False, info="Disable response and global native symmetry."),
                *frame_angles(),
            ]),
        ],
        validators=_validate_sigma,
        info="DC conductivity and selected response tensors",
        description="Standard periodic ASA FREL Kubo-Streda SIGMA. Default NE=1 omits the Fermi-sea integral; "
                    "use GRID=5 and NE>1 to include it. Native surface point is EF+i*ImE. "
                    "Layer, NLCPA, PROJECT, thermal and many-body workflows are not audited here; MPI not certified."
    )
