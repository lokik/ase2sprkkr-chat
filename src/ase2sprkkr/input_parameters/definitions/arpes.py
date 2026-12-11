"""ARPES task input parameters definition"""

import numpy as np
from ...common.warnings import DataValidityError, only_complete
from ._spec import spec_sections, spec_task
from ..input_parameters_definitions import InputParametersDefinition


task = spec_task("ARPES", experimental=False, output_reader="ARPES")


def definition():
    return InputParametersDefinition(task.name.lower(), spec_sections(task.name),
                                        validators=_validate_angular_scan,
                                        info="Angle resolved photoemission spectroscopy")


@only_complete
def _validate_angular_scan(parameters):
    if parameters.TASK.INPVER() == 0:
        return
    electron = parameters.SPEC_EL
    if electron.K1() is None:
        for angle, count in (('THETA', 'NT'), ('PHI', 'NP')):
            bounds = electron[angle]()
            span = 0. if bounds is None else abs(bounds[-1] - bounds[0])
            points = electron[count]()
            points = 1 if points is None else points
            if (span > 1e-5) != (points > 1):
                if angle == 'PHI' and span <= 1e-5 and 'BETA1' in electron and electron.BETA1() is not None:
                    continue
                yield DataValidityError(
                    f'SPEC_EL.{angle} and SPEC_EL.{count} must specify a consistent angular scan: '
                    'a nonzero range requires more than one point, and vice versa.', path=('SPEC_EL', angle))
    for section, names in ((parameters.ENERGY, ("EWORK_EV", "IMV_INI_EV", "IMV_FIN_EV")), (parameters.SPEC_PH, ("EPHOT",))):
        for name in names:
            value = section[name]()
            if not np.isfinite(value) or value < 0 or (name == "EPHOT" and value == 0):
                yield DataValidityError(f"{section.name}.{name} must be finite and nonnegative (EPHOT strictly positive).")
    if any(electron[name]() is not None for name in ("K3", "K4", "NK3", "NK4")):
        yield DataValidityError("SPR-KKR 9.7 SPEC_INPUT does not read K3/K4/NK3/NK4; use K1/K2.")
    if electron.K1() is not None:
        for vector, count in (("K1", "NK1"), ("K2", "NK2")):
            if electron[vector]() is not None and electron[count]() is None:
                yield DataValidityError(f"SPEC_EL.{vector} requires {count}.")
    for name in ("THETA", "PHI", "KA", "K1", "K2"):
        value = electron[name]()
        if value is not None and not np.all(np.isfinite(value)):
            yield DataValidityError(f"SPEC_EL.{name} must be finite.")
