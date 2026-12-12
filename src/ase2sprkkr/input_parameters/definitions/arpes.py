"""ARPES task input parameters definition"""

from ...common.warnings import DataValidityError, only_complete
from .shared.spec import spec_sections, spec_task_definition, validate_spec_momentum_mesh
from ..input_parameters_definitions import InputParametersDefinition


task = spec_task_definition("ARPES", experimental=False, output_reader="ARPES")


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
    if electron.K1() is not None:
        yield from validate_spec_momentum_mesh(electron)


def definition():
    return InputParametersDefinition(
        "arpes", spec_sections("ARPES"),
        validators=_validate_angular_scan,
        info="Angle resolved photoemission spectroscopy",
    )
