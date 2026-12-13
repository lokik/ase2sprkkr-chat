"""Input options and validation shared by the electron and positron momentum-density tasks."""

import numpy as np
from ....common.grammar_types import Integer, Real
from ...input_parameters_definitions import InputValueDefinition as V
from ....common.warnings import DataValidityError, DataValidityWarning

from .geometry import direction_vector


def momentum_options():
    """Common longitudinal and transverse momentum meshes and output modes."""
    return [
        V("PNVEC", direction_vector(), is_optional=True, info="Longitudinal momentum direction."),
        V("PNMAX", Real(min=0), 0.0, info="Longitudinal momentum maximum in atomic units; zero gives one point."),
        V("NPN", Integer(min=1), 50, info="Number of longitudinal momentum points."),
        V("PPVEC1", direction_vector(), is_optional=True, info="First transverse momentum direction."),
        V("PPVEC2", direction_vector(), is_optional=True, info="Second transverse momentum direction."),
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


def validate_momentum(TASK, why, *, sqq_2d=True):
    """Validate momentum geometry and native output-mode combinations."""
    if why == "set":
        return
    normal, first, second = TASK.PNVEC(), TASK.PPVEC1(), TASK.PPVEC2()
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
    shift, pp, pn = TASK.SHFT(), TASK.SHFT_PP(), TASK.SHFT_PN()
    if sum((shift, pp, pn)) > 1:
        yield DataValidityError("Select at most one momentum shift flag.")
    if (shift or pp) and TASK.NPP() % 2 == 0:
        yield DataValidityError("Shifted transverse grids require odd NPP to retain both endpoints.")
    if (shift or pn) and TASK.NPN() % 2 == 0:
        yield DataValidityError("Shifted longitudinal grids require odd NPN to retain both endpoints.")
    if TASK.EMD2D() and TASK.PNMAX() != 0:
        yield DataValidityError("Native EMD2D applies the longitudinal scaling twice; only PNMAX=0 is audited safely.")
    if TASK.MD2D() and TASK.EMD2D():
        yield DataValidityError("Choose MD2D or EMD2D.")
    if not sqq_2d and TASK.SQQ_RESOLVED() and (TASK.MD2D() or TASK.EMD2D()):
        yield DataValidityError("SQQ_RESOLVED is not implemented for 2D output.")
    if TASK.PNMAX() == 0 and not TASK.EMD2D():
        yield DataValidityWarning("PNMAX=0 collapses the longitudinal grid to one point; set PNMAX for a profile.")
