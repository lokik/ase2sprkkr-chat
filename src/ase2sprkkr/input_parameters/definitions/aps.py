"""APS postprocessing of existing DOS (SPR-KKR 9.7 NRAPS)."""
from ...common.configuration_expressions import And, Greater, IsSet, Value
from ...common.grammar_types import Integer
from ...sprkkr.sprkkr_grammar_types import CoreShell
from ...common.warnings import DataValidityWarning, only_complete
from ..input_parameters_definitions import InputParametersDefinition, InputValueDefinition as V
from ..task_definition import TaskDefinition
from ..task_file import TaskFile
from .shared.file_manifests import nr_spectroscopy_files
from .sections import CONTROL, ENERGY, MODE, SITES, STRCONST, TASK, TAU


task = TaskDefinition(
    "APS", supports={"3d", "2d"}, experimental=True, executable="kkrgen", mpi=False,
    input_files=("{DATASET_ADSI}.dos",),
    result_files=(
        *nr_spectroscopy_files("aps"),
        TaskFile("{DATASET_ADSI}.dos.brd",
                 condition=And(IsSet("TASK.GAMMA", allow_dangerous=True),
                               Greater(Value("TASK.GAMMA", allow_dangerous=True), 0))),
    ),
)


@only_complete
def _validate_aps(parameters):
    if parameters.MODE.MODE() in (None, "SP-SREL"):
        yield DataValidityWarning("APS forces IREL=min(1,IREL); use explicit SREL or NREL for clarity.")
    gamma = parameters.TASK.GAMMA()
    if gamma is not None and gamma <= 0:
        yield DataValidityWarning("GAMMA<=0 disables DOS broadening.")


def definition():
    return InputParametersDefinition(
        "aps",
        [
            CONTROL("APS"),
            MODE("SREL", allowed_op=("NONE", "BROOKS", "SIGMA")),
            TAU(),
            ENERGY(emin=False, grid=1, ne=300, ne_min=2, single_contour=True),
            SITES(),
            STRCONST(),
            TASK("APS", add=[
                V("IT", Integer(min=1), 1, is_always_added=False),
                V("CL", CoreShell(max_n=5), "2P", is_always_added=False),
                V("CALCLS", False, info="Calculate (l,s)-resolved spectra."),
                V("OUTGNU", False, info="Write additional gnuplot data."),
                V("GAMMA", float, is_optional=True, info="Native parameter printed in eV; positive values enable DOS broadening."),
            ]),
        ],
        validators=_validate_aps,
        info="Appearance-potential spectroscopy from existing DATASET.dos (ASA).",
        description="Requires old-format spin-polarized DOS on a uniform increasing mesh starting at EF. "
                    "ENERGY.NE must provide enough allocation capacity for the DOS mesh. "
                    "FULLPOT, DMFT and LDA+U are unsupported. Numerical output is unverified."
    )
