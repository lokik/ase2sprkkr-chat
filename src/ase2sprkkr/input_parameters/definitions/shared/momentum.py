"""Input options and validation shared by the electron and positron momentum-density tasks."""

import numpy as np
from ....common.grammar_types import Integer, Real, SetOf
from ...input_parameters_definitions import InputValueDefinition as V
from ....common.warnings import DataValidityError, DataValidityWarning


def momentum_options():
    """Common longitudinal and transverse momentum meshes and output modes."""
    return [
        V("PNVEC", SetOf(float, length=3), is_optional=True, info="Longitudinal momentum direction."),
        V("PNMAX", Real(min=0), 0.0, info="Longitudinal momentum maximum in atomic units; zero gives one point."),
        V("NPN", Integer(min=1), 50, info="Number of longitudinal momentum points."),
        V("PPVEC1", SetOf(float, length=3), is_optional=True, info="First transverse momentum direction."),
        V("PPVEC2", SetOf(float, length=3), is_optional=True, info="Second transverse momentum direction."),
        V("PPMAX", Real(min=0), 10.0, info="Transverse momentum maximum in atomic units."),
        V("NPP", Integer(min=1), 50, info="Number of transverse momentum points."),
        V("MEMODE", Integer(min=1, max=2), 1, info="1 interpolates radial matrix elements; 2 evaluates each momentum."),
        V("NPMAX", Integer(min=2, max=10000), 250, info="Radial interpolation point count for MEMODE=1."),
        V("USE_PEQUIV", Integer(min=0, max=2), 0, info="Momentum symmetry reuse mode."),
        V("MD2D", False),
        V("EMD2D", False),
        V("SHFT", False),
        V("SHFT_PP", False),
        V("SHFT_PN", False),
        V("INSIDE_SPHERE", False),
        V("SQQ_RESOLVED", False),
    ]


def validate_momentum(task, why, *, sqq_2d=True):
    """Validate momentum geometry and native output-mode combinations."""
    if why == "set":
        return
    vectors = {name: task[name]() for name in ("PNVEC", "PPVEC1", "PPVEC2")}
    for name, value in vectors.items():
        if value is not None and np.linalg.norm(value) == 0:
            yield DataValidityError(f"{name} must be a nonzero vector.")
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
    shifts = [task[name]() for name in ("SHFT", "SHFT_PP", "SHFT_PN")]
    if sum(shifts) > 1:
        yield DataValidityError("Select at most one momentum shift flag.")
    if (shifts[0] or shifts[1]) and task.NPP() % 2 == 0:
        yield DataValidityError("Shifted transverse grids require odd NPP to retain both endpoints.")
    if (shifts[0] or shifts[2]) and task.NPN() % 2 == 0:
        yield DataValidityError("Shifted longitudinal grids require odd NPN to retain both endpoints.")
    if task.EMD2D() and task.PNMAX() != 0:
        yield DataValidityError("Native EMD2D applies the longitudinal scaling twice; only PNMAX=0 is audited safely.")
    if task.MD2D() and task.EMD2D():
        yield DataValidityError("Choose MD2D or EMD2D.")
    if not sqq_2d and task.SQQ_RESOLVED() and (task.MD2D() or task.EMD2D()):
        yield DataValidityError("SQQ_RESOLVED is not implemented for 2D output.")
    if task.PNMAX() == 0 and not task.EMD2D():
        yield DataValidityWarning("PNMAX=0 collapses the longitudinal grid to one point; set PNMAX for a profile.")
