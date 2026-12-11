"""Experimental nuclear spin-spin coupling tensor, SPR-KKR 9.7."""
from ...common.grammar_types import Integer, SetOf
from ...common.warnings import DataValidityError, only_complete
from ..input_parameters_definitions import InputParametersDefinition, InputValueDefinition as V
from ..task_definition import TaskDefinition
from ..task_file import TaskFile
from ._sections import CONTROL, ENERGY, MODE, SITES, STRCONST, TASK, TAU


@only_complete
def _validate(parameters):
    if not parameters.CONTROL.NONMAG() or parameters.MODE.MODE() is not None:
        yield DataValidityError("NUCSSCPL requires NONMAG and fully relativistic IREL=3.")
    if parameters.CONTROL.FINNUC():
        yield DataValidityError("NUCSSCPL does not support FINNUC.")
    if parameters.ENERGY.GRID().tolist() != ["5"] or len(parameters.ENERGY.NE()) != 1 or parameters.ENERGY.SPLITSS():
        yield DataValidityError("NUCSSCPL requires one GRID=5 energy path.")
    if parameters.TAU.BZINT() != "POINTS":
        yield DataValidityError("NUCSSCPL off-diagonal TAU requires BZINT=POINTS.")
    if parameters.TASK.SELECT() is not None and parameters.TASK.EXCLUDE() is not None:
        yield DataValidityError("SELECT and EXCLUDE are mutually exclusive.")


task = TaskDefinition("NUCSSCPL", supports=(), experimental=True, executable="kkrgen", mpi=False, output_files=(
        "{DATASET_ADSI}_A_ij.dat",
        "RK.dat",
        "tab_aij.dat",
        TaskFile("{DATASET_ADSI}_Aij_*.agr", kind="pattern"),
        TaskFile("{DATASET_ADSI}_Rij_*.agr", kind="pattern"),
    ))


def definition():
    control = CONTROL("NUCSSCPL", add=[V("FINNUC", False, info="Finite nucleus; forbidden by this task.")])
    control["NONMAG"].default_value = True
    control["NONMAG"].is_always_added = True
    tau = TAU(bzint="POINTS")
    energy = ENERGY(emax=None, emax_info="GRID=5 uses the Fermi energy", ne=30, ime=0.01)
    task_section = TASK("NUCSSCPL", add=[
        V("CLURAD", 2.2, info="Cluster radius in ALAT units; explicit convenience default."),
        V("NSHLCLU", Integer(min=0), is_optional=True, info="Shell count; overrides CLURAD."),
        V("SELECT", SetOf(str, min_length=1, max_length=100), is_optional=True, info="Included element symbols."),
        V("EXCLUDE", SetOf(str, min_length=1, max_length=100), is_optional=True, info="Excluded element symbols."),
    ])
    return InputParametersDefinition(
        "nucsscpl",
        [control, tau, MODE(), STRCONST(), energy, task_section, SITES()],
        validators=_validate,
        info="Experimental nuclear spin-spin coupling tensor (ASA).",
        description="Native 9.7 deallocates unallocated arrays on intermediate energies and clears "
                    "previous types' matrix elements. Fortran repair is needed before numerical use. "
                    "FULLPOT and KMROT!=0 are rejected by native code. Isotopes come from TABMUQIN; "
                    "the task does not read isotope or nuclear-moment input parameters."
    )
