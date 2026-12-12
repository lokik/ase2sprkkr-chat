"""Matrix-element diagnostics implemented by ME_TEST_11 in SPR-KKR 9.7."""

from ...common.configuration_expressions import And, Equal, First, Greater, Value
from ...common.grammar_types import Integer, Keyword, SetOf
from ...sprkkr.sprkkr_grammar_types import CoreShell
from ...common.warnings import DataValidityError, DataValidityWarning, only_complete
from ..input_parameters_definitions import InputParametersDefinition, InputValueDefinition as V
from ..task_definition import TaskDefinition
from ..task_file import TaskFile
from .sections import CONTROL, ENERGY, MODE, SITES, STRCONST, TASK, TAU
from .sections.energy import RUNELOOP


core_energy_scan = And(Equal("TASK.INITIALSTATE", "CORE"), Greater(First("ENERGY.NE", fallback=1), 1))


task = TaskDefinition("MECHECK", supports={"3d", "2d"}, experimental=True, executable="kkrgen", mpi=False,
    # K_CALC_ME=2 disables DATASET_check_*.dat in public 9.7.
    result_files=tuple(TaskFile(f"MPZAZB_{polarization}_*-*-*.dat", kind="pattern",
                                condition=core_energy_scan)
                       for polarization in ("-", "z", "+")))


@only_complete
def _validate_mecheck(parameters):
    TASK = parameters.TASK
    if TASK.NMEFORM.is_set():
        yield DataValidityWarning(
            "SPR-KKR 9.7 overwrites TASK.NMEFORM with 2: only NAB and ADA are compared.")
    if TASK.INITIALSTATE() == "CORE":
        shell = TASK.CL()
        angular_momentum = "SPDF".index(shell[1])
        if angular_momentum >= int(shell[0]):
            yield DataValidityError("TASK.CL must describe a shell with l < n.")
        nl = parameters.SITES.NL()
        if nl is not None and len(set(nl)) == 1 and angular_momentum >= int(nl[0]):
            yield DataValidityError("The selected core orbital requires SITES.NL > l.")
        for name in ("ERYDI", "ERYDF"):
            if TASK[name].is_set():
                yield DataValidityWarning(
                    f"TASK.{name} is ignored for INITIALSTATE=CORE; use CL and ENERGY.")
    else:
        if TASK.CL.is_set():
            yield DataValidityWarning("TASK.CL is ignored for INITIALSTATE=BAND.")
        for name in ("ERYDI", "ERYDF"):
            if abs(complex(*TASK[name]())) < 1e-6:
                yield DataValidityWarning(
                    f"SPR-KKR replaces TASK.{name} with its BAND default when its magnitude is <1e-6.")
        if any(parameters.ENERGY[name].is_set() for name in
               ("GRID", "NE", "ImE", "EMIN", "EMAX", "EMINEV", "EMAXEV")):
            yield DataValidityWarning(
                "MECHECK BAND uses TASK.ERYDI and TASK.ERYDF; ENERGY does not select these energies.")


def definition():
    energy = ENERGY(initializes_contour=RUNELOOP, allow_single_point=True, emax=None, emax_info="Upper CORE final-state energy in Ry; omitted means the Fermi energy",
                    grid=3, ne=1, ime=0.01)
    return InputParametersDefinition(
        "mecheck",
        [
            CONTROL("MECHECK"),
            MODE(allowed_modes=("FREL",), allowed_op=("NONE", "BROOKS", "SIGMA")),
            TAU(),
            energy,
            SITES(),
            STRCONST(),
            TASK("MECHECK", add=[
                V("ITSEL", Integer(min=1), 1, is_always_added=False,
                  info="One-based atomic-type index; native default 1."),
                V("PRINT", int, Value("CONTROL.PRINT"), is_required=False, is_always_added=False,
                  info="Override CONTROL.PRINT in ME_TEST_11 (key PRINT, not IPRINT)."),
                V("INITIALSTATE", Keyword("BAND", "CORE"), "BAND", is_always_added=False),
                V("CL", CoreShell(max_n=6, physical=False),
                  "2P", is_always_added=False, info="Initial CORE shell; native default 2P."),
                V("ERYDI", SetOf(float, length=2), [0.5, 0.01], is_always_added=False,
                  info="Initial BAND energy {real, imaginary} in Ry. Omitted or near-zero means {0.5,0.01}."),
                V("ERYDF", SetOf(float, length=2), [0.8, 0.01], is_always_added=False,
                  info="Final BAND energy {real, imaginary} in Ry. Omitted or near-zero means {0.8,0.01}."),
                V("NONMAG", False, info="Suppress the magnetic field of the selected atomic type."),
                V("NMEFORM", Integer(min=1, max=3), 3, is_always_added=False,
                  info="Native reader default 3, but SPR-KKR 9.7 unconditionally overwrites this with 2."),
            ]),
        ],
        validators=_validate_mecheck,
        info="Compare NAB and ADA matrix elements (fully relativistic, serial).",
        description="BAND uses two complex TASK energies; CORE uses CL and the ENERGY mesh. "
                    "Full-potential branches exist but are numerically unverified. "
                    "The compiled K_CALC_ME=2 disables the J-to-Z consistency test."
    )
