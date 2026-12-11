"""Validation shared by the electron and positron momentum-density tasks."""

import numpy as np
from ....common.warnings import DataValidityError, DataValidityWarning


def validate_momentum(task, *, sqq_2d=True):
    """Validate momentum geometry and native output-mode combinations."""
    for name in ("PNMAX", "PPMAX"):
        value = task[name]()
        if not np.isfinite(value) or value < 0:
            yield DataValidityError(f"{name} must be finite and nonnegative.")
    vectors = {name: task[name]() for name in ("PNVEC", "PPVEC1", "PPVEC2")}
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
