"""PHAGEN input-parameter definition."""


from ...common.configuration_expressions import Value
from ...common.warnings import DataValidityError, only_complete
from ..input_parameters_definitions import InputParametersDefinition
from ..task_definition import TaskDefinition, TaskFile
from ._sections import CONTROL, TASK, TAU, ENERGY, SCF, MODE


task = TaskDefinition(
    "PHAGEN",
    supports={"3d", "2d"},
    executable="kkrscf",
    mpi=False,
    result_files=tuple(TaskFile("{CONTROL.POTFIL}" + suffix,
                                condition=Value("CONTROL.POTFIL"))
                       for suffix in ("_ex_sprkkr", ".only_coulomb_new")),
)


def definition():
    schema = InputParametersDefinition(
        task.name.lower(),
        [CONTROL("PHAGEN"), TASK("PHAGEN"), TAU(), ENERGY(), SCF(phagen=True), MODE()],
        info="Export radial potential, charge density and Coulomb potential for PHAGEN/MsSpec.",
        description="Requires an existing non-spin-polarized ASA VWN potential with NT=1, no CPA/NLCPA "
                    "and no thermal fluctuations. Native export runs one Hartree SCF step with NITER=1 "
                    "and MIX=1 regardless of the input values, writing POTFIL_ex_sprkkr and "
                    "POTFIL.only_coulomb_new. "
                    "PHAGEN_CALCTYPE is hardcoded EXP; no phase-shift solver is invoked.",
        validators=_validate_phagen,
    )
    return schema


@only_complete
def _validate_phagen(parameters):
    if parameters.SCF.FULLPOT():
        return DataValidityError("PHAGEN supports ASA only.")
    if parameters.SCF.VXC() != "VWN":
        return DataValidityError("PHAGEN requires a VWN starting potential.")
    if parameters.MODE.OP() in ("DMFT", "LDA+U"):
        return DataValidityError("PHAGEN does not support DMFT or LDA+U.")
    if parameters.ENERGY.SPLITSS() or len(parameters.ENERGY.GRID()) != 1 or len(parameters.ENERGY.NE()) != 1:
        return DataValidityError("PHAGEN Hartree SCF step requires a single energy path.")
    return None
