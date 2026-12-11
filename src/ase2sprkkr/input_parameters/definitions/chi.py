"""Serial ASA magnetic susceptibility; native iterations are disabled."""
from ...common.grammar_types import Integer
from ...common.warnings import DataValidityError, only_complete
from ..input_parameters_definitions import InputParametersDefinition, InputValueDefinition as V, InputSectionDefinition as Section
from ..task_definition import TaskDefinition, TaskFile
from ._sections import CONTROL, TAU, MODE, CPA, STRCONST, ENERGY, TASK, SITES


@only_complete
def _validate_chi(p):
    if p.MODE.MODE() in ("NREL", "SREL", "SP-SREL"):
        yield DataValidityError("This CHI definition covers FREL only.")
    if p.SCF.FULLPOT():
        yield DataValidityError("Public SPR-KKR does not support CHI with FULLPOT.")
    if p.TAU.BZINT() != "POINTS":
        yield DataValidityError("This periodic CHI definition requires BZINT=POINTS.")
    if p.ENERGY.GRID().tolist() != ["5"] or len(p.ENERGY.NE()) != 1 or p.ENERGY.SPLITSS():
        yield DataValidityError("This CHI definition uses one GRID=5 contour without SPLITSS.")
    if p.MODE.OP() not in (None, "NONE", "BROOKS"):
        yield DataValidityError("This CHI definition covers OP=NONE or BROOKS only.")


task = TaskDefinition("CHI", supports={"3d", "2d"}, experimental=True, executable="kkrchi", mpi=False, result_files=(
        TaskFile("{DATASET_ADSI}*_dens.agr", kind="pattern"),
        TaskFile("{DATASET_ADSI}*_chifmag.agr", kind="pattern"),
        TaskFile("{DATASET_ADSI}_*_GAMMA-OP.dat", kind="pattern"),
        TaskFile("{DATASET_ADSI}_*_CHI-r.dat", kind="pattern"),
        TaskFile("{DATASET_ADSI}_*_*_I-spin.dat", kind="pattern"),
    ), cache_files=("{DATASET_ADSI}.tau", "TKTK_tables"))


def definition():
    mode = MODE(add=[V("PRINT", Integer(min=0), is_optional=True,
                         info="SUSC print control; overrides the incoming CHIPRINT when supplied."),
        V("NCHIITER", Integer(min=1, max=1), 1, is_always_added=True,
               info="One pass only: SPR-KKR 9.7 resets NCHIITER to 1 before the convergence loop.")], is_expert=False, is_optional=False)
    schema = InputParametersDefinition(
        task.name.lower(),
        [CONTROL("CHI"), TAU(), mode, CPA(), STRCONST(), ENERGY(ne=30, ime=0.01),
            Section("SCF", [V("FULLPOT", False)], is_optional=True, is_expert=True),
            TASK("CHI", add=[
                V("CHIPRINT", Integer(min=0), is_optional=True, info="Response preparation print control."),
                V("NOSYMCHI", False, info="Disable response symmetry; also disables global symmetry in native INITVAR."),
            ]), SITES()],
        validators=_validate_chi,
        info="Magnetic susceptibility in the serial ASA workflow",
        description="Periodic ASA FREL CHI, one pass only. Native MPI terminates as under construction; "
                    "native magnetization iteration is forcibly disabled. FULLPOT is unavailable in the public version. "
                    "Converge energy and k meshes; this definition does not expose restart, AF signs or manual NEF arrays."
    )
    return schema
