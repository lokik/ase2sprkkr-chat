"""WFPLOT input parameters, checked against SPR-KKR 9.7 public sources.

WFPLOT plots radial core or band wave functions and runs only in serial mode.
The implementation in wfplot.f rejects full-potential calculations. BAND uses
only ETAB(1, 1), not a spectrum over the supplied energy mesh.
"""

from ...common.configuration_expressions import Value
from ...common.grammar_types import Integer, Keyword
from ...common.warnings import DataValidityError, DataValidityWarning, only_complete
from ..input_parameters_definitions import InputParametersDefinition, InputValueDefinition as V
from ..task_definition import TaskDefinition
from ..task_file import TaskFile
from .shared.file_manifests import orbital_label
from .shared.filenames import dataset_adsi
from .sections import CONTROL, ENERGY, MODE, SITES, STRCONST, TASK, TAU


def _wavefunction_files(parameters):
    dataset = dataset_adsi(parameters)
    task = parameters.TASK

    if task.STATE() == "CORE":
        yield f"{dataset}_{task.CL()}_*.agr"
        return

    angular_momentum = task.L()
    label = "?" if angular_momentum is None else orbital_label(angular_momentum)
    yield f"{dataset}_{label}_*.agr"
    yield f"{dataset}_WF_match_l{label}_*.agr"


task = TaskDefinition("WFPLOT", supports={"3d", "2d"}, experimental=True, executable="kkrgen", mpi=False,
    result_files=(TaskFile(_wavefunction_files, kind="pattern"),))


def definition():
    energy = ENERGY(allow_single_point=True, grid=3, ne=1, ime=0.01,
                    emax=Value("ENERGY.EMIN", allow_dangerous=True),
                    emaxev=Value("ENERGY.EMINEV", allow_dangerous=True),
                    emax_info="The same value as EMIN",
                    emaxev_info="The same value as EMINEV")
    energy["EMAX"].is_hidden = energy["EMAXEV"].is_hidden = True
    return InputParametersDefinition(
        "wfplot",
        [
            CONTROL("WFPLOT"),
            TAU(),
            MODE(),
            STRCONST(),
            energy,
            TASK("WFPLOT", add=[
                # ITSEL=1 is an ASE2SPRKKR convenience. It MUST be written:
                # SECTION_SET_INTEGER('ITSEL', ITSEL, 9999, 1) requires it.
                V("ITSEL", Integer(min=1), 1, is_required=True,
                  info="One-based atomic-type index, not a lattice-site index. Required by WFPLOT."),
                V("STATE", Keyword("BAND", "CORE"), "BAND", is_always_added=False,
                  info="Plot band or core radial wave functions."),
                V("PRINT", int, Value("CONTROL.PRINT"), is_required=False, is_always_added=False,
                  info="Override CONTROL.PRINT inside WFPLOT."),
                V("L", Integer(min=0), is_optional=True,
                  info="BAND orbital angular momentum. If omitted, SPR-KKR uses NLQ(IQAT(1,ITSEL))-1."),
                V("CL", Keyword(*(f"{n}{shell}" for n in range(1, 7) for shell in "SPDF")),
                  "2P", is_always_added=False,
                  info="CORE shell, such as 1S or 2P. SPR-KKR defaults to 2P."),
                V("MJ", Keyword(*(f"{sign}{n}/2" for sign in ("", "+", "-") for n in range(1, 62, 2))),
                  "1/2", is_always_added=False,
                  info="Half-integer m_j, written as e.g. +3/2 or -1/2; decimals are not accepted."),
            ]),
            SITES(),
        ],
        validators=_validate_wfplot,
        info="Plot radial core or band wave functions (ASA, fully relativistic, serial).",
        description="BAND plots only the first ENERGY point. CORE uses CL and MJ. "
                    "FULLPOT, DMFT and LDA+U are unsupported by SPR-KKR 9.7."
    )


@only_complete
def _validate_wfplot(parameters):
    task = parameters.TASK
    state = task.STATE()
    if parameters.MODE.OP() in ("DMFT", "LDA+U"):
        yield DataValidityError("WFPLOT does not support MODE.OP=DMFT or LDA+U (GEN).")
    if parameters.MODE.MODE() is not None:
        yield DataValidityWarning("WFPLOT forces fully relativistic IREL=3; MODE.MODE is ignored.")

    nl = parameters.SITES.NL()
    uniform_nl = int(nl[0]) if nl is not None and len(set(nl)) == 1 else None
    if state == "CORE":
        core = task.CL()
        angular_momentum = "SPDF".index(core[1])
        if angular_momentum >= int(core[0]):
            yield DataValidityError("TASK.CL must describe a shell with l < n.")
        if task.L.is_set():
            yield DataValidityWarning("TASK.L is ignored for STATE=CORE; TASK.CL selects the shell.")
    else:
        angular_momentum = task.L()
        if angular_momentum is None and uniform_nl is not None:
            angular_momentum = uniform_nl - 1
        if task.CL.is_set():
            yield DataValidityWarning("TASK.CL is ignored for STATE=BAND.")
        if uniform_nl is not None and angular_momentum is not None and angular_momentum >= uniform_nl:
            yield DataValidityError("TASK.L must be smaller than SITES.NL.")
        if parameters.ENERGY.NE()[0] > 1:
            yield DataValidityWarning("WFPLOT uses only the first energy point ETAB(1,1).")

    mj = int(task.MJ().split("/")[0]) / 2.0
    if angular_momentum is not None and abs(mj) > angular_momentum + 0.5:
        yield DataValidityWarning("SPR-KKR reduces TASK.MJ to sign(MJ)*(l+1/2).")
