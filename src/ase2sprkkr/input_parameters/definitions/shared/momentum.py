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


def _validate_geometry(task):
    names = ("PNVEC", "PPVEC1", "PPVEC2")
    if any(task[name].is_dangerous() for name in names):
        return
    normal, first, second = (task[name](allow_dangerous=False) for name in names)
    if normal is not None:
        if second is not None:
            yield DataValidityError("PPVEC2 is ignored when PNVEC is present; omit PPVEC2.",
                                    paths=(("TASK", "PNVEC"), ("TASK", "PPVEC2")))
        pair, pair_names = (normal, first), ("PNVEC", "PPVEC1")
    else:
        if (first is None) != (second is None):
            yield DataValidityError("Without PNVEC, supply both PPVEC1 and PPVEC2 or neither.",
                                    paths=(("TASK", "PPVEC1"), ("TASK", "PPVEC2")))
        pair, pair_names = (first, second), ("PPVEC1", "PPVEC2")
    if all(value is not None for value in pair):
        a, b = pair
        norms = np.linalg.norm(a) * np.linalg.norm(b)
        if norms and abs(np.dot(a, b)) > 1e-10 * norms:
            yield DataValidityError("Momentum basis vectors must be perpendicular; native code does not orthogonalize them.",
                                    paths=[("TASK", name) for name in pair_names])


def validate_momentum(TASK, why, *, sqq_2d=True):
    """Validate momentum geometry and native output-mode combinations."""
    if why == "set":
        return
    yield from _validate_geometry(TASK)

    shift_names = ("SHFT", "SHFT_PP", "SHFT_PN")
    shift, pp, pn = (TASK[name](allow_dangerous=False) for name in shift_names)
    if sum(bool(value) for value in (shift, pp, pn)) > 1:
        yield DataValidityError("Select at most one momentum shift flag.",
                                paths=[("TASK", name) for name, value in zip(shift_names, (shift, pp, pn)) if value])
    for flag, active, count, label in (("SHFT_PP", pp, "NPP", "transverse"),
                                      ("SHFT_PN", pn, "NPN", "longitudinal")):
        points = TASK[count](allow_dangerous=False)
        if (shift or active) and points is not None and points % 2 == 0:
            yield DataValidityError(f"Shifted {label} grids require odd {count} to retain both endpoints.",
                                    paths=(("TASK", count), ("TASK", "SHFT" if shift else flag)))
    md2d, emd2d, pnmax = (TASK[name](allow_dangerous=False) for name in ("MD2D", "EMD2D", "PNMAX"))
    if emd2d and pnmax is not None and pnmax != 0:
        yield DataValidityError("Native EMD2D applies the longitudinal scaling twice; only PNMAX=0 is audited safely.",
                                paths=(("TASK", "EMD2D"), ("TASK", "PNMAX")))
    if md2d and emd2d:
        yield DataValidityError("Choose MD2D or EMD2D.", paths=(("TASK", "MD2D"), ("TASK", "EMD2D")))
    if not sqq_2d and TASK.SQQ_RESOLVED(allow_dangerous=False) and (md2d or emd2d):
        yield DataValidityError("SQQ_RESOLVED is not implemented for 2D output.",
                                paths=(("TASK", "SQQ_RESOLVED"), ("TASK", "MD2D" if md2d else "EMD2D")))
    if pnmax == 0 and emd2d is False:
        yield DataValidityWarning("PNMAX=0 collapses the longitudinal grid to one point; set PNMAX for a profile.",
                                  path=("TASK", "PNMAX"))
