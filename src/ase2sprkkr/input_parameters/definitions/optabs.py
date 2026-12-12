"""Absorptive optical conductivity, periodic ASA FREL workflow."""
from ...common.grammar_types import Integer
from ...common.warnings import DataValidityError, only_complete
from ..input_parameters_definitions import InputParametersDefinition, InputValueDefinition as V
from ..task_definition import TaskDefinition
from ..task_file import TaskFile
from .shared.file_manifests import TAU_DIR
from .sections import CONTROL, TAU, MODE, CPA, STRCONST, ENERGY, TASK, SITES, SCF_FULLPOT
from .shared.geometry import frame_angles


task = TaskDefinition("OPTABS", supports={"3d", "2d"}, experimental=True, executable="kkrchi", mpi=False, cache_files=(TAU_DIR,), result_files=(TaskFile("sig_?????_ISPR??_NV.dat", kind="pattern"), TaskFile("sig_?????_ISPR??_VC.dat", kind="pattern")))


@only_complete
def _validate_optabs(p):
    t = p.TASK
    if t.TEMPEL() <= 1:
        yield DataValidityError("TEMPEL must be greater than 1 K; native KBT is uninitialized otherwise.")
    if t.OMEGA2() <= 0:
        yield DataValidityError("OMEGA2 must be positive in eV.")
    if t.OMEGA1() != 0:
        yield DataValidityError("Use OMEGA1=0 for the native commensurate frequency mesh.")
    if t.NOMEGA() < t.NEB():
        yield DataValidityError("NOMEGA must be at least NEB to prevent native OMEGATAB overflow.")
    if p.ENERGY.ImE() <= 0:
        yield DataValidityError("ImE must be positive.")


def definition():
    return InputParametersDefinition(
        "optabs",
        [
            CONTROL("OPTABS"),
            MODE(allowed_modes=("FREL",), allowed_op=("NONE", "BROOKS")),
            TAU(directory=True, allowed_bzint=("POINTS",)),
            ENERGY(allowed_grids=(0,), ne_max=1, single_contour=True, emin=False, grid=0, ne=1, ime=0.01),
            SITES(),
            STRCONST(),
            CPA(),
            SCF_FULLPOT(allowed=False),
            TASK("OPTABS", add=[
                V("OMEGA1", 0.0, is_always_added=True, info="Use zero: native replaces it by OMEGA2/NEB; arbitrary offsets miss energy-pair matching."),
                V("OMEGA2", 8.0, info="Maximum photon energy in eV."),
                V("NEB", Integer(min=3), 30, info="Initial-state energy resolution; also actual frequency count before thermal extension."),
                V("NOMEGA", Integer(min=3), 100, info="Allocated frequency capacity; native later resets the actual count to NEB."),
                V("TEMPEL", 300.0, info="Electronic temperature in K; must exceed 1 K in this native version."),
                V("NKT", Integer(min=1), 6, info="Thermal energy extension in multiples of kT."),
                *frame_angles(),
            ]),
        ],
        validators=_validate_optabs,
        info="Absorptive optical conductivity",
        description="Standard periodic ASA FREL OPTABS. Native task name becomes OPTICS-ABS. "
                    "TASK.NEB controls energy and photon grids; initialization ENERGY bounds are unused by OPT_ABS. "
                    "Native low-temperature KBT and frequency allocation require safeguards. MPI not certified here."
    )
