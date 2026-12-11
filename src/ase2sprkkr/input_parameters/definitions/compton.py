"""Standard split-contour FREL Compton momentum densities."""
import numpy as np
from ...common.grammar_types import Integer, SetOf
from ...common.warnings import DataValidityError, DataValidityWarning, only_complete
from ..input_parameters_definitions import InputParametersDefinition, InputValueDefinition as V
from ..task_definition import TaskDefinition
from ._file_manifests import TAU_DIR, momentum_density_files
from ._sections import TASK, CONTROL, TAU, ENERGY, SITES, STRCONST, MODE, CPA


task = TaskDefinition(
    "COMPTON", supports={"3d", "2d"}, experimental=True, executable="kkrgen", mpi=True,
    input_files=(TAU_DIR,),
    output_files=momentum_density_files("mcp", md2d_suffix="_mcp2d.dat", emd2d_suffix="_emd2d.dat"),
)


def definition():
    energy = ENERGY(grid=[5, 5], ne=[30, 50], ime=0.01)
    energy.copy_member("SPLITSS", default_value=True, is_always_added=True)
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
    schema = InputParametersDefinition(
        task.name.lower(),
        [CONTROL("COMPTON"), tau, MODE(), STRCONST(), CPA(),
                           energy, TASK("COMPTON", add=members), SITES()],
        validators=_validate_compton,
        info="Compton momentum density and profiles",
        description="Periodic FREL split-contour workflow using an existing compatible TAU directory. "
                           "ONLY_CORE and USE_ZJOVZZ workflows are not audited. NONMAG is allowed. "
                           "Native code forces the ZJ wavefunction convention even for FULLPOT."
    )
    return schema


@only_complete
def _validate_compton(p):
    if p.MODE.MODE() in ("NREL", "SREL", "SP-SREL"):
        yield DataValidityError("COMPTON requires FREL.")
    if p.ENERGY.GRID().tolist() != ["5", "5"] or len(p.ENERGY.NE()) != 2 or not p.ENERGY.SPLITSS() or not p.TASK.SPLITSS():
        yield DataValidityError("This COMPTON workflow requires two GRID=5 contours and SPLITSS in ENERGY and TASK.")
    if p.TAU.BZINT() != "POINTS":
        yield DataValidityError("This periodic COMPTON workflow requires BZINT=POINTS.")
    for name in ("PNMAX", "PPMAX"):
        value = p.TASK[name]()
        if not np.isfinite(value) or value < 0:
            yield DataValidityError(f"{name} must be finite and nonnegative.")
    vectors = {name: p.TASK[name]() for name in ("PNVEC", "PPVEC1", "PPVEC2")}
    for name, value in vectors.items():
        if value is not None and (not np.all(np.isfinite(value)) or np.linalg.norm(value) == 0):
            yield DataValidityError(f"{name} must be a finite nonzero vector.")
    normal, first, second = vectors.values()
    if normal is not None:
        if second is not None:
            yield DataValidityError("PPVEC2 is ignored when PNVEC is present; omit PPVEC2.")
        pair = (normal, first)
    else:
        if (first is None) != (second is None):
            yield DataValidityError("Without PNVEC, supply both PPVEC1 and PPVEC2 or neither.")
        pair = (first, second)
    if all(value is not None for value in pair):
        a, b = pair
        norms = np.linalg.norm(a) * np.linalg.norm(b)
        if norms and abs(np.dot(a, b)) > 1e-10 * norms:
            yield DataValidityError("Momentum basis vectors must be perpendicular; native code does not orthogonalize them.")
    shifts = [p.TASK[name]() for name in ("SHFT", "SHFT_PP", "SHFT_PN")]
    if sum(shifts) > 1:
        yield DataValidityError("Select at most one momentum shift flag.")
    if (shifts[0] or shifts[1]) and p.TASK.NPP() % 2 == 0:
        yield DataValidityError("Shifted transverse grids require odd NPP to retain both endpoints.")
    if (shifts[0] or shifts[2]) and p.TASK.NPN() % 2 == 0:
        yield DataValidityError("Shifted longitudinal grids require odd NPN to retain both endpoints.")
    if p.TASK.EMD2D() and p.TASK.PNMAX() != 0:
        yield DataValidityError("Native EMD2D applies the longitudinal scaling twice; only PNMAX=0 is audited safely.")
    if p.TASK.MD2D() and p.TASK.EMD2D():
        yield DataValidityError("Choose MD2D or EMD2D.")
    if p.TASK.PNMAX() == 0 and not p.TASK.EMD2D():
        yield DataValidityWarning("PNMAX=0 collapses the longitudinal grid to one point; set PNMAX for a profile.")
