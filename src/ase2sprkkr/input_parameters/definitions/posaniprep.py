"""Prepare the s-like positron state used by POSANI."""
from ...common.warnings import DataValidityError, DataValidityWarning, only_complete
from ..input_parameters_definitions import InputParametersDefinition
from ..task_definition import TaskDefinition
from .sections import TASK, CONTROL, TAU, ENERGY, SITES, STRCONST, MODE, CPA, SCF_FULLPOT
from .shared.positron import POSVC


task = TaskDefinition("POSANIPREP", supports={"3d"}, experimental=True, executable="kkrgen", mpi=False, output_files=("{DATASET_ADSI}_pos_dat.pan",))


@only_complete
def _validate_posaniprep(parameters):
    if parameters.ENERGY.EMIN() is None or parameters.ENERGY.EMINEV() is not None:
        yield DataValidityError("Set a finite absolute EMIN for the chosen positron state, without EMINEV.")
    yield DataValidityWarning("Choose EMIN for the bottom of the positron band; the default -0.2 Ry does not determine it. "
                                     "Native preparation also requires 3D, KMROT=0 and NQ=NT for its TAUQQ export.")


def definition():
    tau = TAU(bzint="POINTS", allowed_bzint=("POINTS",))
    return InputParametersDefinition(
        "posaniprep",
        [
            CONTROL("POSANIPREP"),
            MODE(allowed_modes=("FREL",)),
            tau,
            ENERGY(allowed_grids=(0,), ne_max=1, single_contour=True, grid=0, ne=1),
            SITES(),
            STRCONST(),
            CPA(),
            SCF_FULLPOT(allowed=False),
            TASK("POSANIPREP", add=[POSVC()]),
        ],
        validators=_validate_posaniprep,
        info="Prepare positron wavefunction and scattering data for POSANI",
        description="Periodic 3D ASA FREL preparation at a user-chosen energy near the positron band bottom. "
                    "Uses an electronic potential and writes DATASET_pos_dat.pan. Native code keeps s_1/2 only. "
                    "Requires KMROT=0 and NQ=NT for the current export; an existing DATASET_positron.rho can suppress the energy loop and must not be reused as this task's cache."
    )
