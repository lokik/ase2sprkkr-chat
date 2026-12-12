"""Shared input validation for native XRAYSPEC tasks."""

import numpy as np
from ....common.warnings import DataValidityError, DataValidityWarning, only_complete


@only_complete
def validate_xray(parameters):
    task = parameters.TASK
    name = parameters.definition_name
    energy = parameters.ENERGY
    if parameters.MODE.MODE() is not None:
        yield DataValidityError(f"{name} requires fully relativistic IREL=3.")
    shell = task.CL()
    if "SPDF".index(shell[1]) >= int(shell[0]):
        yield DataValidityError("CL requires l < n.")
    if "EMAX3" in task:
        upper = energy.EMAX()
        if upper is not None and task.EMAX3() <= upper:
            yield DataValidityError("EMAX3 must be above ENERGY.EMAX.")
    if "TAUCORE" in task and task.TAUCORE() is not None and np.any(task.TAUCORE() < 0):
        yield DataValidityError("TAUCORE must be nonnegative; zero delegates to the native width table.")
    if task.NONDIPE2() and task.NONDIPM1():
        yield DataValidityWarning("NONDIPE2 takes precedence over NONDIPM1.")
    if task.ME() == "NAB" and task.DIPOL() == 0:
        yield DataValidityWarning("ME=NAB forces DIPOL=1 in XRAYSPEC.")
