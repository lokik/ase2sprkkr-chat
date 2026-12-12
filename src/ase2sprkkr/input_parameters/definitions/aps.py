"""APS postprocessing of existing DOS (SPR-KKR 9.7 NRAPS)."""
import numpy as np
from ...common.grammar_types import Integer, Keyword
from ...common.warnings import DataValidityError, DataValidityWarning, only_complete
from ..input_parameters_definitions import InputParametersDefinition, InputValueDefinition as V
from ..task_definition import TaskDefinition
from ..task_file import TaskFile
from .shared.file_manifests import nr_spectroscopy_files
from .sections import CONTROL, ENERGY, MODE, SITES, STRCONST, TASK, TAU


def _broadens_dos(parameters):
    gamma = parameters.TASK.GAMMA()
    return gamma is not None and gamma > 0


@only_complete
def _validate_aps(parameters):
    shell = parameters.TASK.CL()
    if "SPDF".index(shell[1]) >= int(shell[0]):
        yield DataValidityError("TASK.CL requires l < n.")
    if parameters.MODE.OP() in ("DMFT", "LDA+U"):
        yield DataValidityError("APS does not support DMFT or LDA+U (GEN).")
    if parameters.MODE.MODE() in (None, "SP-SREL"):
        yield DataValidityWarning("APS forces IREL=min(1,IREL); use explicit SREL or NREL for clarity.")
    gamma = parameters.TASK.GAMMA()
    if gamma is not None:
        if not np.isfinite(gamma):
            yield DataValidityError("TASK.GAMMA must be finite.")
        elif gamma <= 0:
            yield DataValidityWarning("GAMMA<=0 disables DOS broadening.")
    if max(parameters.ENERGY.NE()) < 2:
        yield DataValidityError("APS needs capacity for at least two DOS energies.")


task = TaskDefinition(
    "APS", supports={"3d", "2d"}, experimental=True, executable="kkrgen", mpi=False,
    input_files=("{DATASET_ADSI}.dos",),
    result_files=(*nr_spectroscopy_files("aps"), TaskFile("{DATASET_ADSI}.dos.brd", condition=_broadens_dos)),
)


def definition():
    mode = MODE("SREL")
    return InputParametersDefinition(
        "aps",
        [CONTROL("APS"), TAU(), mode, STRCONST(),
        ENERGY(initializes_contour="runeloop_or_rdtau", emin=False, grid=1, ne=300),
        TASK("APS", add=[
            V("IT", Integer(min=1), 1, is_always_added=False),
            V("CL", Keyword(*(f"{n}{s}" for n in range(1, 6) for s in "SPDF")), "2P", is_always_added=False),
            V("CALCLS", False, info="Calculate (l,s)-resolved spectra."),
            V("OUTGNU", False, info="Write additional gnuplot data."),
            V("GAMMA", float, is_optional=True, info="Native parameter printed in eV; positive values enable DOS broadening."),
        ]), SITES()],
        validators=_validate_aps,
        info="Appearance-potential spectroscopy from existing DATASET.dos (ASA).",
        description="Requires old-format spin-polarized DOS on a uniform increasing mesh starting at EF. "
                    "ENERGY.NE supplies allocation capacity; actual energies come from DOS. "
                    "FULLPOT, DMFT and LDA+U are unsupported. Numerical output is unverified."
    )
