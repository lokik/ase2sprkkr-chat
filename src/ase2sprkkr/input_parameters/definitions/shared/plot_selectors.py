"""Shared native PLOTPRS selectors (not a separate task)."""
from ....common.warnings import DataValidityError
from ...input_parameters_definitions import InputParametersDefinition, InputValueDefinition as V, InputSectionDefinition as Section
from ...task_file import TaskFile
from ..sections import CONTROL, TASK, TAU, ENERGY, SITES


_OUTPUTS = {
    "PLOTPOT": (TaskFile("{DATASET}_V_*.agr", kind="pattern"), TaskFile("{DATASET}_VNS_*.agr", kind="pattern")),
    "PLOTRHO": (TaskFile("{DATASET}_RHO_*.agr", kind="pattern"), TaskFile("{DATASET}_RNS_*.agr", kind="pattern")),
    "PLOTSFN": (TaskFile("{DATASET}_SFN_M*.agr", kind="pattern"),),
}


def _validate_plot(p, why):
    if why != "set" and p.TASK.TASK() == "PLOTSFN" and not p.SCF.FULLPOT():
        return [DataValidityError("PLOTSFN requires FULLPOT data; native ASA writes no shape functions.")]


def plot_parameters(task, info):
    scf = Section("SCF", [V("FULLPOT", task == "PLOTSFN", is_always_added=task == "PLOTSFN",
        info="PLOTSFN needs an existing FULLPOT potential with shape-function data; this flag does not generate it.")],
        is_optional=task != "PLOTSFN", is_expert=task != "PLOTSFN")
    return InputParametersDefinition(task.lower(), [CONTROL(task), TAU(),
        ENERGY(initializes_contour="runeloop", emin=False, grid=0, ne=1), TASK(task), SITES(), scf],
        validators=_validate_plot, info=info,
        description="Selective native PLOTPRS output from the existing potential, without an SCF or DOS calculation. "
                    "Native initialization maps this selector to internal TASK=PLOTPRS while retaining its output flag.")
