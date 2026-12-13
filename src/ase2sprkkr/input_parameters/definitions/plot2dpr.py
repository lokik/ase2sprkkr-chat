"""2D plot windows for ASA and experimental FULLPOT PLY output."""
import numpy as np
from ...common.configuration_expressions import WarnIf
from ...common.grammar_types import DefKeyword
from ...common.warnings import DataValidityError, DataValidityWarning, only_complete
from ..input_parameters_definitions import InputParametersDefinition
from ..task_definition import TaskDefinition
from .shared.plot2d_selectors import _PLY_OUTPUTS, plot_window_options
from .sections import CONTROL, ENERGY, MODE, SITES, STRCONST, TASK, TAU
from .sections.energy import ENERGY_NE_GT_ONE, RUNELOOP


task = TaskDefinition(
    "PLOT2DPR",
    supports={"3d", "2d"},
    experimental=True,
    executable="kkrgen",
    mpi=False,
    result_files=_PLY_OUTPUTS,
)


@only_complete
def _validate_plot2dpr(parameters):
    TASK = parameters.TASK
    a, b = TASK.AVEC(allow_dangerous=False), TASK.BVEC(allow_dangerous=False)
    if a is not None and b is not None:
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        paths = (("TASK", "AVEC"), ("TASK", "BVEC"))
        if na == 0 or nb == 0 or np.linalg.norm(np.cross(a, b)) <= 1e-12 * na * nb:
            yield DataValidityError("PLOT2DPR requires nonzero, nonparallel AVEC and BVEC.", paths=paths)
        else:
            if abs(np.dot(a, b)) > 1e-12:
                yield DataValidityWarning(
                    "SPR-KKR orthogonalizes BVEC against AVEC while preserving the length of BVEC.", paths=paths)
            count = TASK.NA(allow_dangerous=False)
            if TASK.NB() is None and count is not None and int(np.floor(count * nb / na + 0.5)) < 1:
                yield DataValidityError("The native automatic NB rounds to zero; set NB>=1.",
                                        paths=(*paths, ("TASK", "NA"), ("TASK", "NB")))
    if TASK.TASK() == "PLOT2DRHO":
        yield DataValidityWarning(
            "ASA PLOT2DRHO still writes potential, not density; FULLPOT uses the experimental PLY routine.")


def definition():
    energy = ENERGY(allow_single_point=True, emax=None, grid=1, ne=1, split_grid_condition=RUNELOOP)
    energy["EMAX"].set_info("Upper energy for optional energy loops; omitted means the Fermi energy")
    energy["NE"].warning_condition = WarnIf(ENERGY_NE_GT_ONE,
        "PLOT2DPR plots stored radial data; ENERGY.NE is not the spatial resolution.")
    task_section = TASK(
        DefKeyword("PLOT2DPR", "PLOT2DPOT", "PLOT2DRHO"),
        add=plot_window_options(nb=None, write_defaults=False),
    )
    return InputParametersDefinition(
        "plot2dpr",
        [
            CONTROL("PLOT2DPR"),
            MODE(allowed_op=("NONE", "BROOKS", "SIGMA")),
            TAU(),
            energy,
            SITES(),
            STRCONST(),
            task_section,
        ],
        validators=_validate_plot2dpr,
        info="2D windows for stored potential/density data (serial).",
        description="Choose PLOT2DPOT for potential or PLOT2DRHO for density plots. The ASA routine writes "
                    "only potential PLY files and ignores the density selection. FULLPOT uses "
                    "an experimental PLY output; the older grid output is not produced. "
                    "Window vectors are Cartesian in units ALAT, not fractional lattice coordinates. "
                    "DMFT and LDA+U are unsupported; numerical output is unverified."
    )
