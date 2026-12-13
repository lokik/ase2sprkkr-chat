"""Absorptive optical conductivity, periodic ASA FREL workflow."""
from ...common.configuration_expressions import In, WarnIf
from ...common.grammar_types import Integer, Real
from ...common.warnings import DataValidityError, only_complete
from ..input_parameters_definitions import InputParametersDefinition, InputValueDefinition as V
from ..task_definition import TaskDefinition
from ..task_file import TaskFile
from .shared.file_manifests import TAU_DIR
from .sections import CONTROL, TAU, MODE, CPA, STRCONST, ENERGY, TASK, SITES, SCF_FULLPOT
from .shared.geometry import frame_angles


task = TaskDefinition(
    "OPTABS",
    supports={"3d", "2d"},
    experimental=True,
    executable="kkrchi",
    mpi=False,
    cache_files=(TAU_DIR,),
    result_files=(
        TaskFile("sig_?????_ISPR??_NV.dat", kind="pattern"),
        TaskFile("sig_?????_ISPR??_VC.dat", kind="pattern"),
    ),
)


@only_complete
def _validate_optabs(parameters):
    TASK = parameters.TASK
    if TASK.NOMEGA() < TASK.NEB():
        yield DataValidityError("NOMEGA must be at least NEB to prevent native OMEGATAB overflow.")


def definition():
    energy = ENERGY(single_contour=True, emin=False, ime=0.01)
    energy["GRID"].fixed_value = 0
    energy["NE"].fixed_value = 1
    energy["ImE"].type.gt = 0
    return InputParametersDefinition(
        "optabs",
        [
            CONTROL("OPTABS"),
            # OPT_ABS selects projector 9 for IREL<=1; CHI_STD/CHI_TAB_STD reject IREL=2.
            MODE(allowed_modes=("FREL", "NREL", "SREL"), allowed_op=("NONE", "BROOKS"),
                 warning_condition=WarnIf(In("MODE.MODE", ("NREL", "SREL")),
                     "OPTABS NREL/SREL uses response projector 9; the complete workflow is unverified.")),
            TAU(directory=True, allowed_bzint=("POINTS",)),
            energy,
            SITES(),
            STRCONST(),
            CPA(),
            SCF_FULLPOT(allowed=False),
            TASK("OPTABS", add=[
                V("OMEGA1", float, fixed_value=0.0, is_always_added=True, info="Use zero: native replaces it by OMEGA2/NEB; arbitrary offsets miss energy-pair matching."),
                V("OMEGA2", Real(gt=0), 8.0, info="Maximum photon energy in eV."),
                V("NEB", Integer(min=3), 30, info="Initial-state energy resolution; also actual frequency count before thermal extension."),
                V("NOMEGA", Integer(min=3), 100, info="Allocated frequency capacity; native later resets the actual count to NEB."),
                V("TEMPEL", Real(gt=1), 300.0, info="Electronic temperature in K; must exceed 1 K because otherwise native KBT is uninitialized."),
                V("NKT", Integer(min=1), 6, info="Thermal energy extension in multiples of kT."),
                *frame_angles(),
            ]),
        ],
        validators=_validate_optabs,
        info="Absorptive optical conductivity",
        description="Standard periodic ASA OPTABS (FREL audited; NREL/SREL unverified). Native task name becomes OPTICS-ABS. "
                    "TASK.NEB controls energy and photon grids; initialization ENERGY bounds are unused by OPT_ABS. "
                    "Native low-temperature KBT and frequency allocation require safeguards. MPI not certified here."
    )
