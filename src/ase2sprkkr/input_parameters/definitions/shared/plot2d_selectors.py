"""Native PLOT2DPR input selectors and their geometry."""
import numpy as np
from ....common.grammar_types import Integer, SetOf
from ....common.warnings import DataValidityError
from ...input_parameters_definitions import InputParametersDefinition, InputValueDefinition as V, InputSectionDefinition as Section
from ...task_file import TaskFile
from ..sections import CONTROL, TASK, TAU, ENERGY, SITES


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


def _validate_plot2d(p, why):
    if why == "set":
        return None
    errors = []
    a, b, d = p.TASK.AVEC(), p.TASK.BVEC(), p.TASK.DVEC()
    if not all(np.all(np.isfinite(v)) for v in (a, b, d)) or np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0 or np.linalg.norm(np.cross(a, b)) <= 1e-12 * np.linalg.norm(a) * np.linalg.norm(b):
        errors.append(DataValidityError("Plot window needs finite, nonzero, nonparallel AVEC/BVEC and finite DVEC."))
    if p.TASK.TASK() == "PLOT2DRHO" and not p.SCF.FULLPOT():
        errors.append(DataValidityError("PLOT2DRHO needs FULLPOT; native ASA routine plots only potential."))
    return errors or None


def plot2d_parameters(task):
    t = TASK(task, add=[
        V("AVEC", SetOf(float, length=3), [2., 0., 0.], info="Cartesian plot window vector in units of ALAT."),
        V("BVEC", SetOf(float, length=3), [0., 2., 0.], info="Cartesian window vector in units of ALAT; native orthogonalizes it against AVEC, preserving length."),
        V("DVEC", SetOf(float, length=3), [0., 0., 0.], info="Cartesian plot window displacement in units of ALAT."),
        V("NA", Integer(min=1), 50, info="Subdivisions along AVEC."),
        V("NB", Integer(min=1), 50, info="Subdivisions along BVEC; explicitly written rather than native aspect-ratio fallback."),
    ])
    scf = Section("SCF", [V("FULLPOT", task == "PLOT2DRHO", is_always_added=task == "PLOT2DRHO")],
        is_optional=task != "PLOT2DRHO", is_expert=task != "PLOT2DRHO")
    return InputParametersDefinition(task.lower(), [CONTROL(task), TAU(),
        ENERGY(initializes_contour="runeloop", emin=False, grid=0, ne=1), t, SITES(), scf],
        validators=_validate_plot2d,
        info=f"{task}: native plane-window graphics from an existing potential. ASA supports potential only. "
             "FULLPOT invokes the native test PLY writer, produces both potential/density data regardless of the "
             "selector, then terminates before the ordinary plane-grid writer. This is not a complete selective plotting implementation.",
        description="Requires consistent stored data. FULLPOT=true does not convert an ASA potential. "
                    "The native test writer has fixed sampling details and output filenames; no numerical run certified here.")
