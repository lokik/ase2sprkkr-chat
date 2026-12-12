"""NRAES postprocessing of existing DOS (SPR-KKR 9.7 NRAES)."""
from ...common.grammar_types import Integer
from ...sprkkr.sprkkr_grammar_types import CoreShell
from ...common.warnings import DataValidityError, DataValidityWarning, only_complete
from ..input_parameters_definitions import InputParametersDefinition, InputValueDefinition as V
from ..task_definition import TaskDefinition
from .shared.file_manifests import nr_spectroscopy_files
from .sections import CONTROL, ENERGY, MODE, SITES, STRCONST, TASK, TAU
from .sections.energy import RUNELOOP_OR_RDTAU


task = TaskDefinition(
    "NRAES", supports=(), experimental=True, executable="kkrgen", mpi=False,
    input_files=("{DATASET_ADSI}.dos",),
    result_files=nr_spectroscopy_files("aes"),
)


@only_complete
def _validate_nraes(parameters):
    if parameters.MODE.MODE() in (None, "SP-SREL"):
        yield DataValidityWarning("NRAES forces IREL=min(1,IREL); use explicit SREL or NREL for clarity.")
    if max(parameters.ENERGY.NE()) < 2:
        yield DataValidityError("NRAES needs capacity for at least two DOS energies.")


def definition():
    return InputParametersDefinition(
        "nraes",
        [
            CONTROL("NRAES"),
            MODE("SREL", allowed_op=("NONE", "BROOKS", "SIGMA")),
            TAU(),
            ENERGY(initializes_contour=RUNELOOP_OR_RDTAU, emin=False, grid=1, ne=300),
            SITES(),
            STRCONST(),
            TASK("NRAES", add=[
                V("IT", Integer(min=1), 1, is_always_added=False),
                V("CL", CoreShell(max_n=5), "2P", is_always_added=False),
                V("CALCLS", False, info="Calculate (l,s)-resolved spectra."),
                V("OUTGNU", False, info="Write additional gnuplot data."),
            ]),
        ],
        validators=_validate_nraes,
        info="Nonrelativistic Auger electron spectroscopy from existing DATASET.dos (ASA).",
        description="Requires old-format spin-polarized DOS on a uniform increasing mesh covering occupied states up to EF. "
                    "ENERGY.NE supplies allocation capacity; actual energies come from DOS. "
                    "FULLPOT, DMFT and LDA+U are unsupported. Numerical output is unverified."
    )
