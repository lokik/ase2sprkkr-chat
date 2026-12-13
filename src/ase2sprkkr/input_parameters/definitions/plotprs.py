"""Radial potential, density and shape-function plots (SPR-KKR 9.7)."""
from ...common.configuration_expressions import First, Greater, Value, WarnIf
from ..input_parameters_definitions import InputParametersDefinition
from ..task_definition import TaskDefinition
from ..task_file import TaskFile
from .sections import CONTROL, ENERGY, MODE, SITES, STRCONST, TASK, TAU
from .sections.energy import RUNELOOP, split_grid_validator


task = TaskDefinition(
    "PLOTPRS",
    supports={"3d", "2d"},
    experimental=True,
    executable="kkrgen",
    mpi=False,
    result_files=(
        TaskFile("{DATASET}_V_*.agr", kind="pattern"),
        TaskFile("{DATASET}_VNS_*.agr", kind="pattern"),
        TaskFile("{DATASET}_RHO_*.agr", kind="pattern"),
        TaskFile("{DATASET}_RNS_*.agr", kind="pattern"),
        TaskFile("{DATASET}_SFN_M*.agr", kind="pattern"),
    ),
)


def definition():
    # INIT_MOD_ENERGY requires NEMAX>0 even though no energy loop is run.
    energy = ENERGY(allow_single_point=True, emax=None, grid=1, ne=1)
    energy["GRID"].validators = (split_grid_validator(RUNELOOP),)
    energy["EMAX"].set_info("Upper energy for optional energy loops; omitted means the Fermi energy")
    energy["NE"].warning_condition = WarnIf(Greater(First("ENERGY.NE", 0), 1),
        "PLOTPRS reads existing radial data; ENERGY.NE does not define a plot spectrum.")
    task_section = TASK("PLOTPRS")
    task_section["HFF"].warning_condition = WarnIf(Value("TASK.HFF"),
        "PLOTPRS plots stored radial data and does not run the hyperfine-field calculation loop.")
    return InputParametersDefinition(
        "plotprs",
        [
            CONTROL("PLOTPRS"),
            MODE(allowed_op=("NONE", "BROOKS", "SIGMA")),
            TAU(),
            energy,
            SITES(),
            STRCONST(),
            task_section,
        ],
        info="Plot existing radial potentials, densities and full-potential shape functions (serial).",
        description="PLOTPRS enables all three plot groups. ASA writes spherical potentials and "
                    "densities; FULLPOT adds nonspherical components and shape functions per radial mesh. "
                    "The potential must already contain the radial data. This task does not create "
                    "a self-consistent density or new shape functions. No task-specific options are read. "
                    "DMFT and LDA+U are unsupported. Selective PLOTPOT/PLOTRHO/PLOTSFN task aliases "
                    "are not registered by this definition; standalone PLOTRHO has a native allocation bug."
    )
