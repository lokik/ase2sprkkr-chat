"""Experimental nuclear spin-spin coupling tensor, SPR-KKR 9.7."""
from ...common.warnings import DataValidityError, only_complete
from ..input_parameters_definitions import InputParametersDefinition, InputValueDefinition as V
from ..task_definition import TaskDefinition
from ..task_file import TaskFile
from .sections import CONTROL, ENERGY, MODE, SITES, STRCONST, TASK, TAU
from .shared.geometry import cluster_options, validate_cluster_selection


task = TaskDefinition("NUCSSCPL", supports=(), experimental=True, executable="kkrgen", mpi=False, output_files=(
        "{DATASET_ADSI}_A_ij.dat",
        "RK.dat",
        "tab_aij.dat",
        TaskFile("{DATASET_ADSI}_Aij_*.agr", kind="pattern"),
        TaskFile("{DATASET_ADSI}_Rij_*.agr", kind="pattern"),
    ))


@only_complete
def _validate(parameters):
    if not parameters.CONTROL.NONMAG():
        yield DataValidityError("NUCSSCPL requires NONMAG and fully relativistic IREL=3.")
    if parameters.CONTROL.FINNUC():
        yield DataValidityError("NUCSSCPL does not support FINNUC.")


def definition():
    control = CONTROL("NUCSSCPL", add=[V("FINNUC", False, info="Finite nucleus; forbidden by this task.")])
    control["NONMAG"].default_value = True
    control["NONMAG"].is_always_added = True
    tau = TAU(bzint="POINTS", allowed_bzint=("POINTS",))
    energy = ENERGY(allowed_grids=(5,), single_contour=True, emax=None, emax_info="GRID=5 uses the Fermi energy", ne=30, ime=0.01)
    task_section = TASK("NUCSSCPL", add=cluster_options(representative=False))
    return InputParametersDefinition(
        "nucsscpl",
        [
            control,
            MODE(allowed_modes=("FREL",)),
            tau,
            energy,
            SITES(),
            STRCONST(),
            task_section,
        ],
        validators=(_validate, validate_cluster_selection),
        info="Experimental nuclear spin-spin coupling tensor (ASA).",
        description="Native 9.7 deallocates unallocated arrays on intermediate energies and clears "
                    "previous types' matrix elements. Fortran repair is needed before numerical use. "
                    "FULLPOT and KMROT!=0 are rejected by native code. Isotopes come from TABMUQIN; "
                    "the task does not read isotope or nuclear-moment input parameters."
    )
