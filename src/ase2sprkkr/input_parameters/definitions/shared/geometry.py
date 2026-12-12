"""Common real-space cluster selection and response-frame geometry."""

from ....common.grammar_types import Integer, SetOf
from ....common.warnings import DataValidityError, only_complete
from ...input_parameters_definitions import InputValueDefinition as V


def cluster_options(*, radius_type=float, representative=True):
    """Select a neighbourhood by radius or shell count, and by element."""
    options = [
        V("CLURAD", radius_type, 2.2, info="Cluster radius in units of ALAT; an explicit convergence choice."),
        V("NSHLCLU", Integer(min=0), is_optional=True, info="Number of shells; overrides CLURAD."),
        V("SELECT", SetOf(str, min_length=1, max_length=100), is_optional=True, info="Included element symbols."),
        V("EXCLUDE", SetOf(str, min_length=1, max_length=100), is_optional=True, info="Excluded element symbols."),
    ]
    if representative:
        options.append(V("QREPONLY", False, info="Representative central sites only; check multiplicities before enabling."))
    return options


@only_complete
def validate_cluster_selection(parameters):
    if parameters.TASK.SELECT() is not None and parameters.TASK.EXCLUDE() is not None:
        yield DataValidityError("SELECT and EXCLUDE are mutually exclusive.")


def frame_angles(default=None, *, expert=False):
    """Euler angles of the response or polarization frame, in degrees."""
    return [
        V("FRAMETET", float, default, is_expert=expert, is_optional=True, info="Frame Euler polar angle in degrees."),
        V("FRAMEPHI", float, default, is_expert=expert, is_optional=True, info="Frame Euler azimuth in degrees."),
        V("FRAMEGAM", float, default, is_expert=expert, is_optional=True, info="Third frame Euler angle in degrees."),
    ]
