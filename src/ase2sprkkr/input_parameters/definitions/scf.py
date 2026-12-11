"""SCF input-parameter definition."""

import numpy as np
from ...common.configuration_expressions import And, Value
from ...common.warnings import DataValidityError, only_complete
from ..input_parameters_definitions import InputParametersDefinition
from ..task_definition import TaskDefinition, TaskFile
from ._file_manifests import TAU_OUTPUT
from ._sections import CONTROL, TAU, WRTAU, ENERGY, SCF, SITES, STRCONST, CPA, MODE, TASK


def _new_potential(parameters):
    embedded = parameters.CONTROL.CLUTYPE() == "embedded"
    potfil = parameters.CONTROL.POTFIL_CLU() if embedded else parameters.CONTROL.POTFIL()
    if embedded and not potfil:
        raise ValueError("Embedded SCF requires CONTROL.POTFIL_CLU")
    if potfil:
        return f"{potfil}_new"


task = TaskDefinition(
    "SCF",
    executable="kkrscf",
    supports={"3d", "2d", "embedded"},
    mpi=True,
    output_reader="SCF",
    cache_files=(TaskFile("{CONTROL.SFNFIL}",
                          condition=And(Value("SCF.FULLPOT"), Value("CONTROL.SFNFIL"))),),
    output_files=(TAU_OUTPUT, TaskFile(_new_potential),
                  TaskFile("*_SCFSTART.dos", optional=True, kind="pattern")),
)


def definition():
    schema = InputParametersDefinition(
        task.name.lower(),
        [CONTROL("SCF", add=[WRTAU()]), TASK("SCF"), TAU(directory=True), ENERGY(), SCF(), SITES(), STRCONST(), CPA(), MODE()],
        info="Calculate a self-consistent potential",
        validators=_validate_scf,
    )
    return schema

@only_complete
def _validate_scf(p):
    for name in ("MIX", "MIXOP", "TOL", "EFGUESS"):
        value = p.SCF[name]()
        if value is not None and (not np.isfinite(value) or (name != "EFGUESS" and value <= 0)):
            yield DataValidityError(f"SCF.{name} must be finite" + (" and positive." if name != "EFGUESS" else "."))
    if p.SCF.FULLPOT() and p.SCF.ALG() == "TCHEBY":
        yield DataValidityError("Native TCHEBY is not available with FULLPOT.")
    grid, ne = p.ENERGY.GRID().tolist(), p.ENERGY.NE().tolist()
    if grid[0] in ("2", "3") and ne[0] < 2:
        yield DataValidityError("GRID=2/3 requires NE>=2 to avoid native one-point integration defects.")

