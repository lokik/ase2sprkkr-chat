"""Phase-shift diagnostics, based on PSHIFT in SPR-KKR 9.7."""
from ...common.configuration_expressions import Equal, Not, Value
from ...common.warnings import DataValidityError, DataValidityWarning, only_complete
from ..input_parameters_definitions import InputParametersDefinition
from ..task_definition import TaskDefinition
from ..task_file import TaskFile
from .sections import CONTROL, ENERGY, MODE, SITES, STRCONST, TASK, TAU


fully_relativistic = Equal(Value("MODE.MODE", allow_dangerous=True), None)


task = TaskDefinition("PSHIFT", supports={"3d", "2d"}, experimental=True, executable="kkrgen", mpi=False,
    result_files=(TaskFile("{DATASET_ADSI}_pshift_*.agr", kind="pattern"),
                  TaskFile("{DATASET_ADSI}_logdrv_*.agr", kind="pattern", condition=fully_relativistic),
                  TaskFile("{DATASET_ADSI}_t-matrix_*.agr", kind="pattern", condition=Not(fully_relativistic))))


def definition():
    energy = ENERGY(emax=1.0, emax_info="Upper absolute energy in Ry; 1 Ry includes the resonance search window",
                    grid=1, ne=300)
    return InputParametersDefinition(
        "pshift",
        [CONTROL("PSHIFT"), TAU(), MODE(), STRCONST(), energy, TASK("PSHIFT"), SITES()],
        validators=_validate_pshift,
        info="Calculate single-site phase shifts and resonance diagnostics (ASA, serial).",
        description="All atomic types are evaluated; no task-specific options are read. "
                    "Supports fully relativistic and NREL/SREL/SP-SREL branches. "
                    "Energies on the output axis are absolute eV, not relative to the Fermi energy. "
                    "FULLPOT, DMFT and LDA+U are unsupported. "
                    "Relativistic output includes logarithmic derivatives; nonrelativistic output includes t matrices."
    )


@only_complete
def _validate_pshift(parameters):
    if parameters.MODE.OP() in ("DMFT", "LDA+U"):
        yield DataValidityError("PSHIFT does not support DMFT or LDA+U (GEN).")
    energy = parameters.ENERGY
    if energy.ImE() != 0:
        yield DataValidityWarning("PSHIFT resets ENERGY.ImE to zero and uses real energies.")
    if energy.SPLITSS():
        yield DataValidityWarning("PSHIFT disables ENERGY.SPLITSS.")
    if len(energy.NE()) > 1 or len(energy.GRID()) > 1:
        yield DataValidityWarning("PSHIFT uses only the first ENERGY path.")
    if energy.GRID()[0] != "1":
        yield DataValidityWarning(
            "PSHIFT unwraps phases along the ordered real parts of ETAB. "
            "GRID=1 gives a direct ascending real-energy scan; other grids may repeat or reverse energies.")
    if parameters.MODE.MODE() is None and parameters.MODE.SOC.is_set():
        yield DataValidityWarning(
            "Relativistic PSHIFT calls DIRBS directly without SOCTL; MODE.SOC does not scale its SOC.")
    nl = parameters.SITES.NL()
    if nl is not None:
        if len(set(nl)) > 1 and parameters.MODE.MODE() is not None:
            yield DataValidityWarning(
                "Nonrelativistic PSHIFT fills only each type's local NL but writes global NL curves; "
                "nonuniform SITES.NL may expose uninitialized output entries.")
        if max(nl) > 5 and parameters.MODE.MODE() is None:
            yield DataValidityWarning(
                "PSHIFT formats 2*j with I1; NL>5 produces invalid legends for j>=11/2.")
