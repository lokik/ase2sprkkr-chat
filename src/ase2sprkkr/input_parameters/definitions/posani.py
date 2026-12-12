"""Single-contour positron annihilation momentum densities."""
from ...common.warnings import DataValidityError, only_complete
from ..input_parameters_definitions import InputParametersDefinition, InputValueDefinition as V
from ..task_definition import TaskDefinition
from .shared.file_manifests import TAU_DIR, momentum_density_files
from .shared.momentum import momentum_options, validate_momentum
from .sections import TASK, CONTROL, TAU, ENERGY, SITES, STRCONST, MODE, CPA


task = TaskDefinition(
    "POSANI", supports={"3d"}, experimental=True, executable="kkrgen", mpi=True,
    input_files=("{DATASET_ADSI}_pos_dat.pan", TAU_DIR),
    output_files=momentum_density_files("mpa", md2d_suffix="_pan2d.dat"),
)


@only_complete
def _validate_posani(p):
    if p.TASK.SPLITSS():
        yield DataValidityError("This POSANI workflow requires one GRID=5 contour without SPLITSS.")
    if not p.CONTROL.RDTAU():
        yield DataValidityError("POSANI requires RDTAU for the existing electron TAU directory.")
    yield from validate_momentum(p.TASK, sqq_2d=False)


def definition():
    energy = ENERGY(allowed_grids=(5,), single_contour=True, grid=5, ne=30, ime=0.01)
    tau = TAU(directory=True, bzint="POINTS", allowed_bzint=("POINTS",))
    members = [
        V("SPLITSS", False, info="Excluded from this single-contour workflow."),
        *momentum_options(),
    ]
    control = CONTROL("POSANI", add=[V("RDTAU", True, is_always_added=True, info="Use existing electron TAU data.")])
    return InputParametersDefinition(
        "posani",
        [
            control,
            MODE(allowed_modes=("FREL",)),
            tau,
            energy,
            SITES(),
            STRCONST(),
            CPA(),
            TASK("POSANI", add=members),
        ],
        validators=_validate_posani,
        info="Positron annihilation momentum density and profiles",
        description="Periodic FREL workflow using electron potential, electron TAU data and DATASET_pos_dat.pan from POSANIPREP. Native TAUQQ reader/writer assumes NQ=NT; other systems are unsafe. "
                           "ONLY_CORE and USE_ZJOVZZ workflows are not audited. NONMAG is allowed. "
                           "Native code forces the ZJ wavefunction convention even for FULLPOT."
    )
