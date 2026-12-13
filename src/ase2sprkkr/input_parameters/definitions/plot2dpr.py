"""2D plot windows for ASA and experimental FULLPOT PLY output."""
import numpy as np
from ...common.configuration_expressions import First, Greater, WarnIf
from ...common.grammar_types import DefKeyword
from ...common.warnings import DataValidityError, DataValidityWarning, only_complete
from ..input_parameters_definitions import InputParametersDefinition
from ..task_definition import TaskDefinition
from .shared.plot2d_selectors import _PLY_OUTPUTS, plot_window_options
from .sections import CONTROL, ENERGY, MODE, SITES, STRCONST, TASK, TAU
from .sections.energy import RUNELOOP, split_grid_validator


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
    a, b = TASK.AVEC(), TASK.BVEC()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0 or np.linalg.norm(np.cross(a, b)) <= 1e-12 * na * nb:
        yield DataValidityError("PLOT2DPR requires nonzero, nonparallel AVEC and BVEC.")
    else:
        if abs(np.dot(a, b)) > 1e-12:
            yield DataValidityWarning(
                "SPR-KKR orthogonalizes BVEC against AVEC while preserving the length of BVEC.")
        if TASK.NB() is None and int(np.floor(TASK.NA() * nb / na + 0.5)) < 1:
            yield DataValidityError("The native automatic NB rounds to zero; set NB>=1.")
    if TASK.TASK() == "PLOT2DRHO":
        yield DataValidityWarning(
            "ASA PLOT2DRHO still writes potential, not density; FULLPOT uses the experimental PLY routine.")


def definition():
    energy = ENERGY(allow_single_point=True, emax=None, grid=1, ne=1)
    energy["GRID"].validators = (split_grid_validator(RUNELOOP),)
    energy["EMAX"].set_info("Upper energy for optional energy loops; omitted means the Fermi energy")
    energy["NE"].warning_condition = WarnIf(Greater(First("ENERGY.NE", 0), 1),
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
        description="Select PLOT2DPOT or PLOT2DRHO through TASK.TASK. The ASA routine writes "
                    "only potential PLY files and ignores the density selection. FULLPOT first calls "
                    "an experimental PLY routine which terminates the program before the older grid writer. "
                    "Window vectors are Cartesian in units ALAT, not fractional lattice coordinates. "
                    "DMFT and LDA+U are unsupported; numerical output is unverified."
    )
