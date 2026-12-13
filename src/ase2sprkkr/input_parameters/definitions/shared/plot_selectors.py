"""Shared native PLOTPRS selectors (not a separate task)."""
from ...input_parameters_definitions import InputParametersDefinition
from ...task_file import TaskFile
from ..sections import CONTROL, TASK, TAU, ENERGY, SITES, SCF_FULLPOT
from ..sections.energy import RUNELOOP, split_grid_validator


_OUTPUTS = {
    "PLOTPOT": (TaskFile("{DATASET}_V_*.agr", kind="pattern"), TaskFile("{DATASET}_VNS_*.agr", kind="pattern")),
    "PLOTRHO": (TaskFile("{DATASET}_RHO_*.agr", kind="pattern"), TaskFile("{DATASET}_RNS_*.agr", kind="pattern")),
    "PLOTSFN": (TaskFile("{DATASET}_SFN_M*.agr", kind="pattern"),),
}


def plot_parameters(task, info):
    scf = SCF_FULLPOT(task == "PLOTSFN", allowed=True if task == "PLOTSFN" else None,
        info="PLOTSFN needs an existing FULLPOT potential with shape-function data; this flag does not generate it.")
    energy = ENERGY(emin=False, grid=0, ne=1)
    energy["GRID"].validators = (split_grid_validator(RUNELOOP),)
    return InputParametersDefinition(task.lower(), [
        CONTROL(task),
        TAU(),
        energy,
        SITES(),
        scf,
        TASK(task),
    ],
        info=info,
        description="Selective native PLOTPRS output from the existing potential, without an SCF or DOS calculation. "
                    "Native initialization maps this selector to internal TASK=PLOTPRS while retaining its output flag.")
