"""Experimental site-resolved back-scattering DOS, SPR-KKR 9.7."""
from ...common.grammar_types import Integer, SetOf
from ...common.warnings import DataValidityError, only_complete
from ..input_parameters_definitions import InputParametersDefinition, InputValueDefinition as V
from ..task_definition import TaskDefinition
from ..task_file import TaskFile
from ._sections import CONTROL, ENERGY, MODE, SITES, STRCONST, TASK, TAU


@only_complete
def _validate(parameters):
    if parameters.ENERGY.GRID().tolist() != ["3"] or len(parameters.ENERGY.NE()) != 1 or parameters.ENERGY.SPLITSS():
        yield DataValidityError("BSDOSIJ requires a single GRID=3 energy path.")
    if parameters.MODE.MODE() is not None or parameters.CONTROL.NONMAG():
        yield DataValidityError("BSDOSIJ requires magnetic FREL wave functions.")
    if parameters.TAU.BZINT() != "POINTS":
        yield DataValidityError("BSDOSIJ requires BZINT=POINTS.")
    if parameters.TASK.SELECT() is not None and parameters.TASK.EXCLUDE() is not None:
        yield DataValidityError("SELECT and EXCLUDE are mutually exclusive.")


task = TaskDefinition("BSDOSIJ", supports=(), experimental=True, executable="kkrgen", mpi=True, output_files=(
        "{DATASET_ADSI}_XCPLTEN_Jij.dat",
        TaskFile("{DATASET_ADSI}_XCPLTEN_Jij_*.agr", kind="pattern"),
        TaskFile("{DATASET_ADSI}_XCPLTEN_Dij_[xyz]_*.agr", kind="pattern"),
    ))


def definition():
    task_section = TASK("BSDOSIJ", add=[
        V("CLURAD", 2.2, info="Cluster radius in ALAT units; explicit convenience default."),
        V("NSHLCLU", Integer(min=0), is_optional=True, info="Shell count; overrides CLURAD."),
        V("SELECT", SetOf(str, min_length=1, max_length=100), is_optional=True, info="Included element symbols."),
        V("EXCLUDE", SetOf(str, min_length=1, max_length=100), is_optional=True, info="Excluded element symbols."),
        V("QREPONLY", False, info="Treat only representative central sites."),
    ])
    return InputParametersDefinition(
        "bsdosij",
        [CONTROL("BSDOSIJ"), TAU(bzint="POINTS"), MODE(), STRCONST(), ENERGY(emax=None, grid=3, ne=300, ime=0.01), task_section, SITES()],
        validators=_validate,
        info="Experimental site-resolved back-scattering DOS.",
        description="Native 9.7 component and output indexing appear faulty; numerical results are unverified. "
                    "Potential-dependent native checks also require KMROT=0, NKM=NKMMAX and representative type sites."
    )
