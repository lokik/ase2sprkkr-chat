"""SOCPAR: single-site SOC and exchange parameters (SPR-KKR 9.7)."""
from ...common.warnings import DataValidityError, DataValidityWarning, only_complete
from ..input_parameters_definitions import InputParametersDefinition
from ..task_definition import TaskDefinition
from ..task_file import TaskFile
from .sections import CONTROL, ENERGY, MODE, SITES, STRCONST, TASK, TAU


task = TaskDefinition("SOCPAR", supports={"3d", "2d"}, experimental=True, executable="kkrgen", mpi=False, result_files=(TaskFile("{DATASET_ADSI}_soc_*.agr", kind="pattern"), TaskFile("{DATASET_ADSI}_exc_*.agr", kind="pattern")))


@only_complete
def _validate_socpar(parameters):
    if parameters.MODE.MODE() is not None:
        yield DataValidityWarning(
            "SOCPAR uses relativistic wave-function channels and forces BS-SOC; "
            "non-fully-relativistic MODE settings are unverified.")
    if parameters.MODE.SOC.is_set():
        yield DataValidityWarning("SOCPAR overwrites MODE.SOC scaling with SOCTL=1e-3.")
    if parameters.ENERGY.ImE() != 0:
        yield DataValidityWarning("SOCPAR resets ENERGY.ImE to zero and uses real energies.")
    if parameters.ENERGY.GRID()[0] != "1":
        yield DataValidityWarning(
            "SOCPAR uses the real part of ETAB; GRID=1 supplies a direct real-energy scan. "
            "Complex contours are projected onto the real axis.")
    nl = parameters.SITES.NL()
    if nl is not None:
        if max(nl) < 2:
            yield DataValidityError("SOCPAR needs SITES.NL>=2 to produce at least a p curve.")
        if max(nl) > 51:
            yield DataValidityError("SOCPAR has room for at most 50 orbital legends (NL<=51).")


def definition():
    energy = ENERGY(single_contour=True, fixed_splitss=False, allow_single_point=True, emax=None, grid=1, ne=300)
    return InputParametersDefinition(
        "socpar",
        [
            CONTROL("SOCPAR"),
            MODE(allowed_op=("NONE", "BROOKS", "SIGMA")),
            TAU(),
            energy,
            SITES(),
            STRCONST(),
            TASK("SOCPAR"),
        ],
        validators=_validate_socpar,
        info="Calculate single-site spin-orbit and exchange parameters (ASA, serial).",
        description="All atomic types and l=1..NL-1 are evaluated; no task-specific options are read. "
                    "SPR-KKR forces BS-SOC, suppresses the magnetic field and sets SOC scaling to 1e-3. "
                    "FULLPOT, DMFT and LDA+U are unsupported. The exchange-output eV label "
                    "does not match its unconverted Ry values in the 9.7 source."
    )
