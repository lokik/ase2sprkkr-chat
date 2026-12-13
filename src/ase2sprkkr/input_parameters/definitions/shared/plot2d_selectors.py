"""Native PLOT2DPR input selectors and their geometry."""
import numpy as np
from ....common.grammar_types import Integer, SetOf
from ....common.warnings import DataValidityError, only_complete
from ...input_parameters_definitions import InputParametersDefinition, InputValueDefinition as V
from ...task_file import TaskFile
from ..sections import CONTROL, TASK, TAU, ENERGY, SITES, SCF_FULLPOT
from ..sections.energy import RUNELOOP


_PLY_OUTPUTS = (
    TaskFile("PLY-V-ASA-*.ply", kind="pattern"),
    "POT-ASA-LINES.ply",
    TaskFile("PLY-V-FP-*.ply", kind="pattern"),
    TaskFile("PLY-V-MT-*.ply", kind="pattern"),
    TaskFile("PLY-FP-RWS-*.ply", kind="pattern"),
    TaskFile("PLY-FP-RATM-*.ply", kind="pattern"),
    "PLY-V-IS.ply",
    TaskFile("PLY-FP-CELL-*.ply", kind="pattern"),
    "PLY-FP-RMT.ply",
    "PLY-FP-CELL-BOUND-V.ply",
    "PLY-FP-CELL-BOUND-0.ply",
    "PLY-FP-RATM.ply",
    "PLY-FP-RWS.ply",
)


def plot_window_options(*, nb, write_defaults):
    """Cartesian plane window; nb=None delegates to the native aspect ratio."""
    return [
        V("AVEC", SetOf(float, length=3), [2., 0., 0.], is_always_added=write_defaults,
          info="First plot-window edge in Cartesian coordinates, units ALAT."),
        V("BVEC", SetOf(float, length=3), [0., 2., 0.], is_always_added=write_defaults,
          info="Second edge in units ALAT; orthogonalized against AVEC with its length preserved."),
        V("DVEC", SetOf(float, length=3), [0., 0., 0.], is_always_added=write_defaults,
          info="Plot-window displacement from the common origin in units ALAT."),
        V("NA", Integer(min=1), 50, is_always_added=write_defaults,
          info="Intervals along AVEC; the regular grid has NA+1 points."),
        V("NB", Integer(min=1), nb, is_optional=True,
          info="Intervals along BVEC; omitted means NINT(NA*|BVEC|/|AVEC|)."),
    ]


@only_complete
def _validate_plot2d(parameters):
    a, b = parameters.TASK.AVEC(allow_dangerous=False), parameters.TASK.BVEC(allow_dangerous=False)
    if a is None or b is None:
        return
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0 or np.linalg.norm(np.cross(a, b)) <= 1e-12 * na * nb:
        yield DataValidityError("Plot window needs nonzero, nonparallel AVEC/BVEC.",
                                paths=(("TASK", "AVEC"), ("TASK", "BVEC")))


def plot2d_parameters(task):
    t = TASK(task, add=plot_window_options(nb=50, write_defaults=True))
    scf = SCF_FULLPOT(fixed=True if task == "PLOT2DRHO" else None)
    energy = ENERGY(emin=False, grid=0, ne=1, split_grid_condition=RUNELOOP)
    return InputParametersDefinition(task.lower(), [
        CONTROL(task),
        TAU(),
        energy,
        SITES(),
        scf,
        t,
    ],
        validators=_validate_plot2d,
        info=f"{task}: native plane-window graphics from an existing potential. ASA supports potential only. "
             "FULLPOT invokes the native test PLY writer, produces both potential/density data regardless of the "
             "selector, then terminates before the ordinary plane-grid writer. This is not a complete selective plotting implementation.",
        description="Requires consistent stored data. FULLPOT=true does not convert an ASA potential. "
                    "The native test writer has fixed sampling details and output filenames; no numerical run certified here.")
