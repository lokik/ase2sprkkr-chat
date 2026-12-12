"""Standard split-contour FREL Compton momentum densities."""
from ...common.warnings import DataValidityError, only_complete
from ..input_parameters_definitions import InputParametersDefinition, InputValueDefinition as V
from ..task_definition import TaskDefinition
from .shared.file_manifests import TAU_DIR, momentum_density_files
from .shared.momentum import momentum_options, validate_momentum
from .sections import TASK, CONTROL, TAU, ENERGY, SITES, STRCONST, MODE, CPA


task = TaskDefinition(
    "COMPTON", supports={"3d", "2d"}, experimental=True, executable="kkrgen", mpi=True,
    input_files=(TAU_DIR,),
    output_files=momentum_density_files("mcp", md2d_suffix="_mcp2d.dat", emd2d_suffix="_emd2d.dat"),
)


@only_complete
def _validate_compton(p):
    if not p.ENERGY.SPLITSS() or not p.TASK.SPLITSS():
        yield DataValidityError("This COMPTON workflow requires two GRID=5 contours and SPLITSS in ENERGY and TASK.")
    yield from validate_momentum(p.TASK)


def definition():
    energy = ENERGY(allowed_grids=(5,), grid=[5, 5], ne=[30, 50], ime=0.01, splitss=True)
    tau = TAU(directory=True, bzint="POINTS", allowed_bzint=("POINTS",))
    members = [
        V("SPLITSS", True, is_always_added=True, info="Required here as well as in ENERGY: COMPTON rereads this flag."),
        *momentum_options(),
    ]
    return InputParametersDefinition(
        "compton",
        [
            CONTROL("COMPTON"),
            MODE(allowed_modes=("FREL",)),
            tau,
            energy,
            SITES(),
            STRCONST(),
            CPA(),
            TASK("COMPTON", add=members),
        ],
        validators=_validate_compton,
        info="Compton momentum density and profiles",
        description="Periodic FREL split-contour workflow using an existing compatible TAU directory. "
                           "ONLY_CORE and USE_ZJOVZZ workflows are not audited. NONMAG is allowed. "
                           "Native code forces the ZJ wavefunction convention even for FULLPOT."
    )
