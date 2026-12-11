"""SCF input-parameter definition."""

import numpy as np
from ...common.warnings import DataValidityError
from ..input_parameters_definitions import InputParametersDefinition
from ..task_definition import TaskDefinition, TaskFile
from ._file_manifests import REQUESTED_TAU_OUTPUT, resolve_file
from ._sections import CONTROL, TAU, WRTAU, ENERGY, SCF, SITES, STRCONST, CPA, MODE, TASK


def _sfn_cache(parameters):
    if parameters.SCF.FULLPOT():
        return parameters.CONTROL.SFNFIL() or None


task = TaskDefinition(
    "SCF",
    executable="kkrscf",
    supports={"3d", "2d", "embedded"},
    mpi=True,
    output_reader="SCF",
    cache_files=(TaskFile(_sfn_cache),),
    output_files=(REQUESTED_TAU_OUTPUT,),
)


class SCFInputParametersDefinition(InputParametersDefinition):
    """SCF schema with files depending on the concrete parameters."""

    def output_files(self, parameters, directory):
        files = list(super().output_files(parameters, directory))
        embedded = parameters.CONTROL.CLUTYPE() == "embedded"
        potfil = (
            parameters.CONTROL.POTFIL_CLU() if embedded
            else parameters.CONTROL.POTFIL()
        )
        if embedded and not potfil:
            raise ValueError("Embedded SCF requires CONTROL.POTFIL_CLU")
        if potfil:
            files.append(resolve_file(directory, f"{potfil}_new"))
        files.append(TaskFile(resolve_file(directory, "*_SCFSTART.dos"), optional=True, kind="pattern"))
        return tuple(files)


def definition():
    schema = SCFInputParametersDefinition(
        task.name.lower(),
        [CONTROL("SCF", add=[WRTAU()]), TASK("SCF"), TAU(directory=True), ENERGY(), SCF(), SITES(), STRCONST(), CPA(), MODE()],
        info="Calculate a self-consistent potential",
        validators=_validate_scf,
    )
    return schema

def _validate_scf(p, why):
    if why == "set":
        return None
    errors = []
    for name in ("MIX", "MIXOP", "TOL", "EFGUESS"):
        value = p.SCF[name]()
        if value is not None and (not np.isfinite(value) or (name != "EFGUESS" and value <= 0)):
            errors.append(DataValidityError(f"SCF.{name} must be finite" + (" and positive." if name != "EFGUESS" else ".")))
    if p.SCF.FULLPOT() and p.SCF.ALG() == "TCHEBY":
        errors.append(DataValidityError("Native TCHEBY is not available with FULLPOT."))
    grid, ne = p.ENERGY.GRID().tolist(), p.ENERGY.NE().tolist()
    if grid[0] in ("2", "3") and ne[0] < 2:
        errors.append(DataValidityError("GRID=2/3 requires NE>=2 to avoid native one-point integration defects."))
    return errors or None

