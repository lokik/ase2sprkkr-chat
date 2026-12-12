"""Dipole matrix-element plots, based on ME_PLOT in SPR-KKR 9.7.

BAND scans initial electron energies at fixed photon energy, or photon energies
at one initial electron energy. CORE scans final electron energies. The source
fixes m_j=1/2 and polarization q=0; neither is an input parameter.
"""

from ...common.configuration_expressions import Value
from ...common.grammar_types import Integer, Keyword
from ...sprkkr.sprkkr_grammar_types import CoreShell
from ...common.warnings import DataValidityError, DataValidityWarning, only_complete
from ..input_parameters_definitions import InputParametersDefinition, InputValueDefinition as V
from ..task_definition import TaskDefinition
from ..task_file import TaskFile
from .shared.file_manifests import orbital_label
from .shared.filenames import dataset_adsi
from .sections import CONTROL, ENERGY, MODE, SITES, STRCONST, TASK, TAU


def _matrix_element_files(parameters):
    dataset = dataset_adsi(parameters)
    task = parameters.TASK

    if task.INITIALSTATE() == "CORE":
        state_label = task.CL()
    else:
        angular_momentum = task.L()
        state_label = "VB" if angular_momentum is None else orbital_label(angular_momentum)

    sefin = task.SEFIN()
    if sefin:
        state_label = f"{state_label}_SE{sefin}"
    yield f"{dataset}_{state_label}_*.agr"

    if sefin:
        yield f"{dataset}_SEfin_E_SE{sefin}_*.agr"
        yield f"{dataset}_SEfin_r_SE{sefin}_*.agr"


task = TaskDefinition("MEPLOT", supports={"3d", "2d"}, experimental=True, executable="kkrgen", mpi=False,
    result_files=(TaskFile(_matrix_element_files, kind="pattern"),))


@only_complete
def _validate_meplot(parameters):
    TASK = parameters.TASK
    core = TASK.INITIALSTATE() == "CORE"
    if parameters.MODE.MODE() is not None:
        yield DataValidityWarning(
            "MEPLOT constructs relativistic kappa/j/m_j channels. "
            "Other MODE.MODE settings are not verified; use fully relativistic mode.")

    if core:
        shell = TASK.CL()
        angular_momentum = "SPDF".index(shell[1])
        if angular_momentum >= int(shell[0]):
            yield DataValidityError("TASK.CL must describe a shell with l < n.")
        ignored = [name for name in ("L", "EPHOT", "NEPHOT", "EPHOTMIN", "EPHOTMAX")
                   if TASK[name].is_set()]
        if ignored:
            yield DataValidityWarning(
                f"MEPLOT ignores TASK.{', TASK.'.join(ignored)} for INITIALSTATE=CORE.")
    else:
        angular_momentum = TASK.L()
        if TASK.CL.is_set():
            yield DataValidityWarning("TASK.CL is ignored for INITIALSTATE=BAND.")
        nphot = TASK.NEPHOT()
        low, high = TASK.EPHOTMIN(), TASK.EPHOTMAX()
        if nphot > 1:
            if low is None or high is None:
                yield DataValidityError(
                    "NEPHOT>1 requires both TASK.EPHOTMIN and TASK.EPHOTMAX.")
            elif high < low:
                yield DataValidityError("TASK.EPHOTMAX must be >= TASK.EPHOTMIN.")
            if parameters.ENERGY.NE()[0] != 1:
                yield DataValidityError(
                    "Photon scans require ENERGY.NE=1: ME_PLOT otherwise overwrites "
                    "each photon curve at every initial electron energy.")
            if TASK.EPHOT.is_set():
                yield DataValidityWarning("TASK.EPHOT is ignored in a photon-energy scan.")
            if TASK.SEFIN() != 0:
                yield DataValidityWarning("SPR-KKR disables TASK.SEFIN when NEPHOT>1.")
        elif low is not None or high is not None:
            yield DataValidityError(
                "Use TASK.EPHOT for one photon energy; EPHOTMIN/EPHOTMAX require NEPHOT>1. "
                "The SPR-KKR range reader does not reliably handle partial ranges.")

    nl = parameters.SITES.NL()
    if nl is not None and len(set(nl)) == 1 and angular_momentum is not None:
        if angular_momentum >= int(nl[0]):
            yield DataValidityError("The selected initial orbital requires SITES.NL > l.")


def definition():
    # EMAX is left unset so SPR-KKR can use the actual Fermi energy.
    energy = ENERGY(allow_single_point=True, emax=None, emax_info="Upper electron energy in Ry; omitted means the Fermi energy",
                    grid=3, ne=300, ime=0.01)
    return InputParametersDefinition(
        "meplot",
        [
            CONTROL("MEPLOT"),
            MODE(),
            TAU(),
            energy,
            SITES(),
            STRCONST(),
            TASK("MEPLOT", add=[
                V("ITSEL", Integer(min=1), 1, is_always_added=False,
                  info="One-based atomic-type index. SPR-KKR defaults to 1."),
                V("IPRINT", int, Value("CONTROL.PRINT"), is_required=False, is_always_added=False,
                  info="Override CONTROL.PRINT inside ME_PLOT. The input key is IPRINT, not PRINT."),
                V("INITIALSTATE", Keyword("BAND", "CORE"), "BAND", is_always_added=False,
                  info="BAND: ENERGY specifies initial states; CORE: ENERGY specifies final states."),
                V("L", Integer(min=0), is_optional=True,
                  info="Select initial BAND orbital l. If omitted, all initial band orbitals are included."),
                V("CL", CoreShell(max_n=6, physical=False),
                  "2P", is_always_added=False, info="Initial CORE shell. Default: 2P."),
                V("NONMAG", False,
                  info="Suppress the selected type's magnetic field and apply nonmagnetic dipole selection rules. "
                       "This TASK flag is distinct from CONTROL.NONMAG."),
                V("SEFIN", Integer(min=0, max=3), 0, is_always_added=False,
                  info="Final-state self energy: 0 none; 1 Hedin-Lundqvist; 2 Dirac-Hara; "
                       "3 Dirac-Hara real and Hedin-Lundqvist imaginary part. Disabled in photon scans."),
                V("EPHOT", float, 100.0, is_always_added=False,
                  info="Fixed photon energy in eV, for INITIALSTATE=BAND. Default: 100 eV."),
                # Writing even NEPHOT=1 selects the range branch in ME_PLOT.
                V("NEPHOT", Integer(min=1), 1, is_always_added=False,
                  info="Number of photon energies. For >1 supply both bounds and ENERGY.NE=1."),
                V("EPHOTMIN", float, is_optional=True, info="Minimum photon energy in eV (NEPHOT>1)."),
                V("EPHOTMAX", float, is_optional=True, info="Maximum photon energy in eV (NEPHOT>1)."),
            ]),
        ],
        validators=_validate_meplot,
        info="Plot dipole matrix elements for core/band initial states (serial).",
        description="ME_PLOT fixes initial m_j=1/2 and polarization q=0. "
                    "Full-potential branches exist but have not been tested here. "
                    "Photon scans must use a single initial electron energy."
    )
