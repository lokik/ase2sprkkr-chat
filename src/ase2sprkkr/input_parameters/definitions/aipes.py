"""Native AIPES local/incoherent angle-integrated PES workflow."""
import numpy as np
from ...common.grammar_types import Integer
from ...common.warnings import DataValidityError
from ..task_definition import TaskDefinition
from ..tasks._spec_files import SPEC_FILES

from ._sections import CONTROL
from ._energy import energy_relative_default


def _validate_aipes(p, why):
    if why == "set" or p.TASK.INPVER() == 0:
        return None
    errors = []
    def error(message):
        errors.append(DataValidityError(message))
    if p.TASK.TASK() != "AIPES":
        error("This dedicated definition requires TASK AIPES.")
    for name in ("THETA", "PHI"):
        values = p.SPEC_EL[name]()
        if not np.all(np.isfinite(values)) or values[0] != values[-1]:
            error("This AIPES definition uses fixed finite electron geometry, not an angular quadrature.")
    if p.SPEC_EL.NT() != 1 or p.SPEC_EL.NP() != 1:
        error("This AIPES definition requires NT=NP=1; these counts do not define an angular integral.")
    if any(p.SPEC_EL[name]() is not None for name in ("KA", "K1", "K2", "K3", "K4", "NK1", "NK2", "NK3", "NK4")):
        error("Momentum scans are outside this AIPES definition.")
    for name in ("EWORK_EV", "IMV_INI_EV", "IMV_FIN_EV"):
        value = p.ENERGY[name]()
        if not np.isfinite(value) or value < 0:
            error(f"{name} must be finite and nonnegative.")
    if not np.isfinite(p.SPEC_PH.EPHOT()) or p.SPEC_PH.EPHOT() <= 0:
        error("EPHOT must be finite and positive in eV.")
    if p.ENERGY.SPLITSS() or len(p.ENERGY.NE()) != 1:
        error("Use a single AIPES energy mesh without SPLITSS.")
    return errors or None


task = TaskDefinition("AIPES", supports={"3d", "2d"}, experimental=True, executable="kkrspec", mpi=False, output_reader="SPEC",
    **SPEC_FILES,
)


def definition():
    from ..input_parameters import InputParameters
    schema = InputParameters.input_parameters_registry["ARPES"].copy(
        new_schema=True,
        name=task.name.lower(),
        validators=_validate_aipes,
        info="Native angle-integrated valence photoemission with surface contribution",
        description="AIPES is a native local/incoherent photoemission approximation plus surface contribution, "
                    "not numerical integration of an ARPES angular mesh. Fixed electron geometry is audited here; "
                    "converge layers, angular-momentum cutoff and optical potentials.",
        add=[CONTROL("AIPES")],
        modify={
            "TASK": {"defaults": {"TASK": "AIPES"}},
            "ENERGY": {"defaults": {"EMAXEV": energy_relative_default('EMAX', 0.0)},
                       "modify": {"EWORK_EV": {"info": "Work function in eV."}}},
            "SPEC_EL": {"modify": {"NT": {"type": Integer(min=1)}, "NP": {"type": Integer(min=1)}}},
        },
    )
    schema.task_selectors = (task.name,)
    return schema

