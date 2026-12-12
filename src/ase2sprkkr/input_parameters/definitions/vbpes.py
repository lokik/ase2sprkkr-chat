"""Angle-integrated valence photoemission in KKRGEN (SPR-KKR 9.7)."""
import math
import numpy as np
from ...common.configuration_expressions import And, Not, Value
from ...common.grammar_types import Integer, Keyword, SetOf
from ...common.warnings import DataValidityError, DataValidityWarning, only_complete
from ..input_parameters_definitions import InputParametersDefinition, InputValueDefinition as V
from ..task_definition import TaskDefinition
from ..task_file import TaskFile
from .shared.file_manifests import TAU_DIR
from .shared.filenames import dataset_adsi
from .sections import CONTROL, ENERGY, MODE, SITES, STRCONST, TASK, TAU


def _fortran_nint(value):
    """Match Fortran NINT for the VBPES EPHOT aliases."""
    return math.floor(value + 0.5) if value >= 0 else math.ceil(value - 0.5)


def _final_state_photon_label(parameters):
    """Return the integer photon-energy label used in VBPES final-state files."""
    photon_energy = parameters.TASK.EPHOT()
    rounded = _fortran_nint(photon_energy)
    if rounded == 1:
        photon_energy = 1253.6
    elif rounded == 2:
        photon_energy = 1486.6
    return int(photon_energy)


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
    for name in ("QVEC", "QVECPH", "NSPIN"):
        value = TASK[name]()
        if value is not None and np.linalg.norm(value) == 0:
            yield DataValidityError(f"TASK.{name} must be nonzero.")
    if TASK.GEOMETRY() in (3, 4):
        if TASK.TETPH() is not None:
            if TASK.PHIPH() is None:
                yield DataValidityError("TETPH requires PHIPH.")
            if TASK.QVECPH() is not None:
                yield DataValidityWarning("TETPH/PHIPH override QVECPH.")
        elif TASK.QVECPH() is None:
            yield DataValidityError("Custom geometry requires TETPH/PHIPH or QVECPH.")
    elif TASK.QVEC() is not None and np.linalg.norm(TASK.QVEC()) != 0:
        yield DataValidityWarning("Built-in geometry overwrites one QVEC component without renormalizing.")
    if TASK.USETFIN() and TASK.USETAUNN():
        yield DataValidityWarning("USETFIN disables USETAUNN in VBPES.")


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
                V("QVEC", SetOf(float, length=3), is_optional=True),
                V("QVECPH", SetOf(float, length=3), is_optional=True),
                V("TETPH", float, is_optional=True, info="Photon polar angle in degrees for custom geometry."),
                V("PHIPH", float, is_optional=True, info="Photon azimuth in degrees for custom geometry."),
                V("NSPIN", SetOf(float, length=3), is_optional=True, info="Spin direction; omitted means minus the resulting QHAT."),
                V("ImEFIN", float, is_optional=True, info="Final-state broadening in Ry; omitted means Im(ETAB(NE,1))."),
                V("USETAUNN", False, info="Use or calculate the final-state TAU directory."),
                V("USETFIN", False, info="Single-site final state; disables USETAUNN."),
            ]),
        ],
        validators=_validate_vbpes,
        info="Angle-integrated valence-band photoemission (KKRGEN).",
        description="Requires the initial-state TAU directory. Full relativity is required. "
                    "This is a separate implementation from KKRSPEC ARPES. GRV stops as unimplemented. "
                    "Numerical output and FULLPOT have not been verified."
    )
