"""Standard split-contour FREL Compton momentum densities."""
from ...common.grammar_types import Integer, SetOf
from ...common.warnings import DataValidityError, only_complete
from ..input_parameters_definitions import InputParametersDefinition, InputValueDefinition as V
from ..task_definition import TaskDefinition
from .shared.file_manifests import TAU_DIR, momentum_density_files
from .shared.momentum import validate_momentum
from .sections import TASK, CONTROL, TAU, ENERGY, SITES, STRCONST, MODE, CPA


task = TaskDefinition(
    "COMPTON", supports={"3d", "2d"}, experimental=True, executable="kkrgen", mpi=True,
    input_files=(TAU_DIR,),
    output_files=momentum_density_files("mcp", md2d_suffix="_mcp2d.dat", emd2d_suffix="_emd2d.dat"),
)


def definition():
    energy = ENERGY(contour_initialization="optional", grid=[5, 5], ne=[30, 50], ime=0.01)
    energy["SPLITSS"].default_value = True
    energy["SPLITSS"].is_always_added = True
    tau = TAU(directory=True, bzint="POINTS")
    members = [
        V("SPLITSS", True, is_always_added=True, info="Required here as well as in ENERGY: COMPTON rereads this flag."),
        V("MEMODE", Integer(min=1, max=2), 1, info="1 interpolates radial matrix elements; 2 evaluates each momentum."),
        V("NPMAX", Integer(min=2, max=10000), 250, info="Radial interpolation point count for MEMODE=1."),
        V("PNMAX", 0.0, info="Longitudinal momentum maximum in atomic units; zero gives one point."),
        V("PPMAX", 10.0, info="Transverse momentum maximum in atomic units."),
        V("NPN", Integer(min=1), 50), V("NPP", Integer(min=1), 50),
        V("USE_PEQUIV", Integer(min=0, max=2), 0, info="Momentum symmetry reuse mode."),
    ]
    members += [V(name, SetOf(float, min_length=3, max_length=3), is_optional=True)
                for name in ("PNVEC", "PPVEC1", "PPVEC2")]
    members += [V(name, False) for name in ("MD2D", "EMD2D", "SHFT", "SHFT_PP", "SHFT_PN", "INSIDE_SPHERE", "SQQ_RESOLVED")]
    return InputParametersDefinition(
        "compton",
        [CONTROL("COMPTON"), tau, MODE(), STRCONST(), CPA(),
                           energy, TASK("COMPTON", add=members), SITES()],
        validators=_validate_compton,
        info="Compton momentum density and profiles",
        description="Periodic FREL split-contour workflow using an existing compatible TAU directory. "
                           "ONLY_CORE and USE_ZJOVZZ workflows are not audited. NONMAG is allowed. "
                           "Native code forces the ZJ wavefunction convention even for FULLPOT."
    )


@only_complete
def _validate_compton(p):
    if p.MODE.MODE() in ("NREL", "SREL", "SP-SREL"):
        yield DataValidityError("COMPTON requires FREL.")
    if p.ENERGY.GRID().tolist() not in (["5"], ["5", "5"]) or not p.ENERGY.SPLITSS() or not p.TASK.SPLITSS():
        yield DataValidityError("This COMPTON workflow requires two GRID=5 contours and SPLITSS in ENERGY and TASK.")
    if p.TAU.BZINT() != "POINTS":
        yield DataValidityError("This periodic COMPTON workflow requires BZINT=POINTS.")
    yield from validate_momentum(p.TASK)
