"""Angle-integrated valence photoemission in KKRGEN (SPR-KKR 9.7)."""
from ...common.configuration_expressions import And, Not, Value, WarnIf
from ...common.grammar_types import Integer, Keyword
from ...common.warnings import DataValidityError, DataValidityWarning, only_complete
from ..input_parameters_definitions import InputParametersDefinition, InputValueDefinition as V
from ..task_definition import TaskDefinition
from ..task_file import TaskFile
from .shared.file_manifests import TAU_DIR
from .shared.filenames import dataset_adsi
from .shared.geometry import direction_vector
from .sections import CONTROL, ENERGY, MODE, SITES, STRCONST, TASK, TAU


def _final_state_photon_label(parameters):
    """Return the integer photon-energy label used in VBPES final-state files."""
    energy = parameters.TASK.EPHOT()
    # Photon-energy aliases 1 and 2 select Mg and Al K-alpha; filenames truncate the resulting energy.
    if 0.5 <= energy < 1.5:
        return 1253
    if 1.5 <= energy < 2.5:
        return 1486
    return int(energy)


_USES_FINAL_STATE_TAU = And(Value("TASK.USETAUNN"), Not(Value("TASK.USETFIN")))


def _final_state_tau(parameters):
    return f"{dataset_adsi(parameters)}.tau.dir.F_{_final_state_photon_label(parameters)}"


def _final_state_dos(parameters):
    return f"{dataset_adsi(parameters)}.dos.F_{_final_state_photon_label(parameters)}"


task = TaskDefinition(
    "VBPES", supports={"3d", "2d"}, experimental=True,
    executable="kkrgen", mpi=False,
    input_files=(TAU_DIR,),
    cache_files=(TaskFile(_final_state_tau, kind="directory", condition=_USES_FINAL_STATE_TAU),),
    output_files=(TaskFile("arpes.dat", scientific=True),
                  TaskFile("arpes_spol.dat", scientific=True),
                  "spin.matrix.xps", TaskFile(_final_state_dos, condition=_USES_FINAL_STATE_TAU)),
)


@only_complete
def _validate_vbpes(parameters):
    TASK = parameters.TASK
    if TASK.GEOMETRY() in (3, 4):
        if TASK.TETPH() is not None:
            if TASK.PHIPH() is None:
                yield DataValidityError("TETPH requires PHIPH.", paths=(("TASK", "TETPH"), ("TASK", "PHIPH")))
            if TASK.QVECPH() is not None:
                yield DataValidityWarning("TETPH/PHIPH override QVECPH.")
        elif TASK.QVECPH() is None:
            yield DataValidityError("Custom geometry requires TETPH/PHIPH or QVECPH.",
                                    paths=[("TASK", name) for name in ("GEOMETRY", "TETPH", "PHIPH", "QVECPH")])
    elif TASK.QVEC() is not None:
        yield DataValidityWarning("Built-in geometry overwrites one QVEC component without renormalizing.")


def definition():
    energy = ENERGY(allow_single_point=True, emax=None, grid=3, ne=300, ime=0.01,
                    add=[V("ERANGE", float, is_optional=True, info="Occupied energy window below EF, in eV; overrides EMIN.")])
    return InputParametersDefinition(
        "vbpes",
        [
            CONTROL("VBPES"),
            MODE(allowed_modes=("FREL",)),
            TAU(directory=True),
            energy,
            SITES(),
            STRCONST(),
            TASK("VBPES", add=[
                V("EPHOT", float, 1253.6, is_always_added=False, info="Photon energy in eV; values rounding to 1/2 select 1253.6/1486.6 eV."),
                V("DEFEP0", float, 0.0, is_always_added=False, info="Read and printed in eV; not used to shift energies in VBPES."),
                V("ME", Keyword("ADA", "NAB"), "ADA", is_always_added=False),
                V("MODE", Integer(min=1, max=3), 2, is_always_added=False, info="Matrix-element mode; FULLPOT forces 2."),
                V("EWORK", float, is_optional=True, info="Work function in eV; only reported as EVAC in this routine."),
                V("GEOMETRY", Integer(min=0, max=4), 0, is_always_added=False),
                V("QVEC", direction_vector(), is_optional=True),
                V("QVECPH", direction_vector(), is_optional=True),
                V("TETPH", float, is_optional=True, info="Photon polar angle in degrees for custom geometry."),
                V("PHIPH", float, is_optional=True, info="Photon azimuth in degrees for custom geometry."),
                V("NSPIN", direction_vector(), is_optional=True, info="Spin direction; omitted means minus the resulting QHAT."),
                V("ImEFIN", float, is_optional=True, info="Final-state broadening in Ry; omitted means Im(ETAB(NE,1))."),
                V("USETAUNN", False, warning_condition=WarnIf(
                    And(Value("TASK.USETFIN"), Value("TASK.USETAUNN")),
                    "USETFIN disables USETAUNN in VBPES."),
                  info="Use or calculate the final-state TAU directory."),
                V("USETFIN", False, info="Single-site final state; disables USETAUNN."),
            ]),
        ],
        validators=_validate_vbpes,
        info="Angle-integrated valence-band photoemission (KKRGEN).",
        description="Requires the initial-state TAU directory. Full relativity is required. "
                    "This is a separate implementation from KKRSPEC ARPES. GRV stops as unimplemented. "
                    "Numerical output and FULLPOT have not been verified."
    )
