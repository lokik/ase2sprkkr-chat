"""Integrate positron density and calculate the annihilation lifetime."""
from ...common.warnings import DataValidityError, DataValidityWarning, only_complete
from ..input_parameters_definitions import InputParametersDefinition
from ..task_definition import TaskDefinition
from .sections import TASK, CONTROL, TAU, ENERGY, SITES, STRCONST, MODE, CPA, SCF_FULLPOT
from .shared.positron import POSVC


task = TaskDefinition("POSANITAU", supports={"3d"}, experimental=True, executable="kkrgen", mpi=False, cache_files=("{DATASET_ADSI}_positron.rho",))


@only_complete
def _validate_posanitau(parameters):
    if parameters.ENERGY.EMIN() is None or parameters.ENERGY.EMINEV() is not None:
        yield DataValidityError("Set a finite absolute EMIN for the positron integration, without EMINEV.")
    if parameters.ENERGY.EMAXEV() is not None:
        yield DataValidityError("Use a finite absolute EMAX, without EMAXEV, for this workflow.")
    yield DataValidityWarning("Choose integration bounds for the positron band; omitted EMAX uses the electronic EF, which need not be appropriate. "
                                     "Native POSANITAU requires 3D; POSVC does not change the fixed lifetime enhancement factor.")


def definition():
    tau = TAU(bzint="POINTS", allowed_bzint=("POINTS",))
    return InputParametersDefinition(
        "posanitau",
        [
            CONTROL("POSANITAU"),
            MODE(allowed_modes=("FREL",)),
            tau,
            ENERGY(allowed_grids=(5,), single_contour=True, emax=None, ne=30, ime=0.01),
            SITES(),
            STRCONST(),
            CPA(),
            SCF_FULLPOT(allowed=False),
            TASK("POSANITAU", add=[POSVC()]),
        ],
        validators=_validate_posanitau,
        info="Positron annihilation rate and lifetime",
        description="Periodic 3D ASA FREL lifetime from integrated positron density. "
                    "Uses an electronic potential and may reuse DATASET_positron.rho. "
                    "Integration bounds need physical verification. Lifetime enhancement is fixed independently of POSVC."
    )
