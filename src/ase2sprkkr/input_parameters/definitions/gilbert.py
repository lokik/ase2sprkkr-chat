"""Gilbert task input parameters definition"""

from ...common.configuration_expressions import And, Equal, Value
from ...common.grammar_types import Real, Keyword, Integer
from ...common.warnings import DataValidityError, only_complete
from ..input_parameters_definitions import InputParametersDefinition, InputValueDefinition as V
from ..task_definition import TaskDefinition
from ..task_file import TaskFile
from .shared.file_manifests import TAU_DIR
from .sections import CONTROL, TAU, ENERGY, SITES, TASK, MODE, CPA, STRCONST
from .shared.filenames import map_filename


task = TaskDefinition("GILBERT", supports={"3d", "2d"}, executable="kkrchi", cache_files=(TAU_DIR,),
    input_files=(TaskFile("{TASK.FLUCTFIL}", condition=And(
        Equal("TASK.SETFLUCT", "M_T"), Value("TASK.FLUCTFIL"))),),
    result_files=(
        "{DATASET_ADSI}alfa_x.dat",
        "{DATASET_ADSI}alfa_T.dat",
        "{DATASET_ADSI}_alfa_T.agr",
    ))


@only_complete
def _validate_gilbert(parameters):
    if parameters.CONTROL.NONMAG():
        yield DataValidityError("This GILBERT definition requires magnetic FREL.")
    TASK = parameters.TASK
    mode = TASK.SETFLUCT()
    if mode == "M_T":
        if not TASK.FLUCTFIL():
            yield DataValidityError("SETFLUCT=M_T requires FLUCTFIL.")
        if any(TASK[name]() is not None for name in ("TMPMIN", "TMPMAX", "NTMP")):
            yield DataValidityError("M_T reads its temperature mesh from FLUCTFIL; omit TMPMIN/TMPMAX/NTMP.")
    elif mode == "MLIN":
        if TASK.TMPMIN() is None:
            yield DataValidityError("SETFLUCT=MLIN requires an explicit TMPMIN.")
        if TASK.NFPHI() is not None and TASK.NFPHI() > 1 and TASK.DMAGDT() is None:
            yield DataValidityError("MLIN with NFPHI>1 requires DMAGDT.")
        if TASK.NTMP() is not None and TASK.TMPMAX() is None:
            yield DataValidityError("MLIN NTMP without TMPMAX would be ignored.")
    elif any(TASK[name]() is not None for name in ("TMPMIN", "TMPMAX", "NTMP")):
        if not all(TASK[name]() is not None for name in ("TMPMIN", "TMPMAX", "NTMP")):
            yield DataValidityError("Lattice-only temperatures require TMPMIN, TMPMAX and NTMP together.")
    if TASK.TMPMIN() is not None and TASK.TMPMAX() is not None and TASK.TMPMIN() > TASK.TMPMAX():
        yield DataValidityError("TMPMAX must not be below TMPMIN.")


def definition():
    return InputParametersDefinition(
        "gilbert",
        [
            CONTROL("GILBERT"),
            MODE(allowed_modes=("FREL",)),
            TAU(directory=True, allowed_bzint=("POINTS",)),
            ENERGY(allowed_grids=(0,), ne_max=1, single_contour=True, emin=False, grid=0, ne=1),
            SITES(nl=4),
            STRCONST(),
            CPA(),
            TASK("GILBERT", add=[
                V(
                    "SETFLUCT",
                    Keyword(
                        {
                            "MLIN": "Linear temperature mesh with optional linear M(T)=1-DMAGDT*T spin fluctuations; lattice vibrations can be combined.",
                            "M_T": "Temperature mesh and magnetization read from FLUCTFIL; spin fluctuations and lattice vibrations can be combined.",
                        }
                    ),
                    default_value=None,
                    is_required=False,
                    info="Finite temperature calculation mode",
                ),
                V("NTMP", Integer(min=1), is_required=False, info="Number of temperature points used for α(T)"),
                V("TMPMIN", Real(min=0), is_required=False, info="Lower limit of the temperature region (SETFLUCT=MLIN)."),
                V("TMPMAX", Real(min=0), is_required=False, info="Upper limit of the temperature region (SETFLUCT=MLIN)"),
                V(
                    "FLUCTFIL",
                    str,
                    condition=Equal("TASK.SETFLUCT", "M_T"),
                    is_required=False,
                    value_mapping=map_filename,
                    info="Data ﬁle which contains the information about "
                    "temperature dependent magnetization, taken from the "
                    "experiment or Monte Carlo simulations",
                ),
                V("NFTET", Integer(min=1), is_required=False, info="Number of grid points specifying θ angle (SETFLUCT=M_T)"),
                V("NFPHI", Integer(min=1), is_required=False, info="Azimuthal spin grid for M_T or MLIN."),
                V("DMAGDT", Real(min=0), condition=Equal("TASK.SETFLUCT", "MLIN"),
                  is_optional=True, info="Slope of normalized M(T); required when NFPHI>1."),
                V(
                    "NVIBRA",
                    Integer(min=1),
                    is_required=False,
                    info="Number of directions for atomic displacements representing thermal lattice vibrations",
                ),
                V("TDEBYE", Real(min=0), is_optional=True, info="Debye temperature in K for lattice displacements."),
                V("INITSVEC", Integer(min=0, max=1), is_optional=True, info="0 uses native canonical displacement directions; 1 constructs directions."),
            ]),
        ],
        validators=_validate_gilbert,
        description="Standard periodic magnetic FREL Gilbert damping at EF. Native GIL requires KMROT=0. "
                    "RDTAU is set by native INITVAR; compatible initialization TAU data may be required. "
                    "MCS, RDLM and NLCPA workflows are not audited here.",
        info="The Gilbert damping parameter calculation"
    )
