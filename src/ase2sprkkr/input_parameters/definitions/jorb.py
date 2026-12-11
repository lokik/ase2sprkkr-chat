"""Paramagnetic current density from integrated Green functions, SPR-KKR 9.7."""
from ...common.warnings import DataValidityError, DataValidityWarning
from ..input_parameters_definitions import InputParametersDefinition as InputParameters
from ..task_definition import TaskDefinition
from ._sections import CONTROL, ENERGY, MODE, SITES, STRCONST, TASK, TAU


def _validate_jorb(parameters, why):
    if why == "set":
        return None
    issues = []
    if parameters.ENERGY.GRID()[0] != "5":
        issues.append(DataValidityWarning("JORB expects an occupied-state integration contour; the E-INTEGRAL default is GRID=5."))
    if parameters.ENERGY.SPLITSS() or len(parameters.ENERGY.GRID()) > 1 or len(parameters.ENERGY.NE()) > 1:
        issues.append(DataValidityError("JORB forces NEPATH=1 and ORBCURDNS uses the first energy path; no split contour is supported."))
    if parameters.MODE.MODE() is not None:
        issues.append(DataValidityError("JORB uses relativistic wave functions and angular couplings; use FREL."))
    return issues or None


from ..input_parameters_definitions import InputParametersDefinition as _BaseInputParametersDefinition

class JORBInputParametersDefinition(_BaseInputParametersDefinition):
    _task_definition = TaskDefinition("JORB", supports={"3d", "2d"}, experimental=True, executable="kkrgen", mpi=False, result_files=("{DATASET}_JORB.dat", "{DATASET}_JORB_UP.dat", "{DATASET}_JORB_DN.dat"))

    @classmethod
    def create_definition(cls):
        schema = cls(
            "jorb",
            [CONTROL("JORB"), TAU(), MODE, STRCONST, ENERGY(emax=None, ne=30), TASK("JORB"), SITES],
            validators=_validate_jorb,
            info="Valence paramagnetic current density in the full-potential formalism.",
            description="No task-specific options are read. JORB becomes E-INTEGRAL internally. "
                        "The final ORBCURDNS call is skipped by the native MPI postprocessing guard. "
                        "Only the fully relativistic serial workflow is exposed. Numerical output is unverified."
        )
        return schema

definition = JORBInputParametersDefinition
