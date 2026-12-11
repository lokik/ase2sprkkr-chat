"""PHAGEN input-parameter definition."""

from ...common.warnings import DataValidityError
from ..input_parameters_definitions import InputParametersDefinition
from ..task_definition import TaskDefinition
from ._file_manifests import resolve_file
from ._sections import CONTROL, TASK, TAU, ENERGY, SCF, MODE


task = TaskDefinition(
    "PHAGEN",
    supports={"3d", "2d"},
    executable="kkrscf",
    mpi=False,
)


class PhagenInputParametersDefinition(InputParametersDefinition):
    def result_files(self, parameters, directory):
        files = list(super().result_files(parameters, directory))
        potfil = parameters.CONTROL.POTFIL()
        if potfil:
            files.extend(
                (
                    resolve_file(directory, f"{potfil}_ex_sprkkr"),
                    resolve_file(directory, f"{potfil}.only_coulomb_new"),
                )
            )
        return tuple(files)


def definition():
    schema = PhagenInputParametersDefinition(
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


def _validate_phagen(parameters, why):
    if why == "set":
        return None
    if parameters.SCF.FULLPOT():
        return DataValidityError("PHAGEN supports ASA only.")
    if parameters.SCF.VXC() != "VWN":
        return DataValidityError("PHAGEN requires a VWN starting potential.")
    if parameters.MODE.OP() in ("DMFT", "LDA+U"):
        return DataValidityError("PHAGEN does not support DMFT or LDA+U.")
    if parameters.ENERGY.SPLITSS() or len(parameters.ENERGY.GRID()) != 1 or len(parameters.ENERGY.NE()) != 1:
        return DataValidityError("PHAGEN Hartree SCF step requires a single energy path.")
    return None
