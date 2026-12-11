"""Single-contour positron annihilation momentum densities."""
from ...common.grammar_types import Integer, SetOf
from ...common.warnings import DataValidityError, only_complete
from ..input_parameters_definitions import InputParametersDefinition, InputValueDefinition as V
from ..task_definition import TaskDefinition
from .shared.file_manifests import TAU_DIR, momentum_density_files
from .shared.momentum import validate_momentum
from .sections import TASK, CONTROL, TAU, ENERGY, SITES, STRCONST, MODE, CPA


task = TaskDefinition(
    "POSANI", supports={"3d"}, experimental=True, executable="kkrgen", mpi=True,
    input_files=("{DATASET_ADSI}_pos_dat.pan", TAU_DIR),
    output_files=momentum_density_files("mpa", md2d_suffix="_pan2d.dat"),
)


def definition():
    energy = ENERGY(grid=5, ne=30, ime=0.01)
    tau = TAU(directory=True, bzint="POINTS")
    members = [
        V("SPLITSS", False, info="Excluded from this single-contour workflow."),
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
    control = CONTROL("POSANI", add=[V("RDTAU", True, is_always_added=True, info="Use existing electron TAU data.")])
    return InputParametersDefinition(
        "posani",
        [control, tau, MODE(), STRCONST(), CPA(),
                           energy, TASK("POSANI", add=members), SITES()],
        validators=_validate_posani,
        info="Positron annihilation momentum density and profiles",
        description="Periodic FREL workflow using electron potential, electron TAU data and DATASET_pos_dat.pan from POSANIPREP. Native TAUQQ reader/writer assumes NQ=NT; other systems are unsafe. "
                           "ONLY_CORE and USE_ZJOVZZ workflows are not audited. NONMAG is allowed. "
                           "Native code forces the ZJ wavefunction convention even for FULLPOT."
    )


@only_complete
def _validate_posani(p):
    if p.MODE.MODE() in ("NREL", "SREL", "SP-SREL"):
        yield DataValidityError("POSANI requires FREL.")
    if p.ENERGY.GRID().tolist() != ["5"] or len(p.ENERGY.NE()) != 1 or p.ENERGY.SPLITSS() or p.TASK.SPLITSS():
        yield DataValidityError("This POSANI workflow requires one GRID=5 contour without SPLITSS.")
    if p.TAU.BZINT() != "POINTS":
        yield DataValidityError("This periodic POSANI workflow requires BZINT=POINTS.")
    if not p.CONTROL.RDTAU():
        yield DataValidityError("POSANI requires RDTAU for the existing electron TAU directory.")
    yield from validate_momentum(p.TASK, sqq_2d=False)
