"""FSCAT input for the fixed backscattering geometries in SPR-KKR 9.7."""
from ...common.warnings import DataValidityError, DataValidityWarning, only_complete
from ..input_parameters_definitions import InputParametersDefinition
from ..task_definition import TaskDefinition
from ..task_file import TaskFile
from ._sections import CONTROL, ENERGY, MODE, SITES, STRCONST, TASK, TAU


@only_complete
def _validate_fscat(parameters):
    if parameters.MODE.OP() in ("DMFT", "LDA+U"):
        yield DataValidityError("FSCAT does not support DMFT or LDA+U (GEN).")
    if parameters.MODE.MODE() is not None:
        yield DataValidityWarning(
            "FSCAT constructs relativistic kappa/spin channels; other MODE settings are unverified.")
    energy = parameters.ENERGY
    if energy.ImE() != 0:
        yield DataValidityWarning("FSCAT resets ENERGY.ImE to zero.")
    if energy.SPLITSS():
        yield DataValidityWarning("FSCAT disables ENERGY.SPLITSS.")
    if len(energy.NE()) > 1 or len(energy.GRID()) > 1:
        yield DataValidityWarning("FSCAT uses only the first ENERGY path.")
    nl = parameters.SITES.NL()
    if nl is not None:
        if max(nl) < 2:
            yield DataValidityError(
                "FSCAT needs NL>=2: CALC_CHPLM writes l=1 entries even for an l_max=0 allocation.")
        if len(set(nl)) > 1:
            yield DataValidityWarning("FSCAT overwrites local cutoffs with the global maximum NL.")


task = TaskDefinition("FSCAT", supports=(), experimental=True, executable="kkrgen", mpi=False, output_files=(TaskFile("{DATASET_ADSI}_GEO?_*.agr", kind="pattern"),))


def definition():
    return InputParametersDefinition(
        "fscat",
        [CONTROL("FSCAT"), TAU(), MODE(), STRCONST(), ENERGY(allow_single_point=True, emax=None, grid=1, ne=300), TASK("FSCAT"), SITES()],
        validators=_validate_fscat,
        info="Scattering amplitude matrices for three fixed backscattering geometries (ASA, serial).",
        description="All atomic types are evaluated. Initial directions are [001], [100], "
                    "and [111]; final directions are their opposites. No task-specific options are read. "
                    "The output energy axis is relative to EF in eV. FULLPOT, DMFT and LDA+U "
                    "are unsupported. SPR-KKR 9.7 has an erroneous spherical-harmonic index "
                    "and computes phase before guarding zero amplitude; numerical results are unverified."
    )
