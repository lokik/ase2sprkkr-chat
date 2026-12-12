"""Fully relativistic AES, audited against SPR-KKR 9.7."""
from ...common.grammar_types import Integer
from ...sprkkr.sprkkr_grammar_types import CoreShell
from ..input_parameters_definitions import InputParametersDefinition, InputValueDefinition as V
from ..task_definition import TaskDefinition
from ..task_file import TaskFile
from .shared.file_manifests import TAU_DIR, xray_shell_label
from .shared.filenames import dataset_adsi
from .sections import CONTROL, ENERGY, MODE, SITES, STRCONST, TASK, TAU


def _aes_filename(parameters):
    dataset = dataset_adsi(parameters)
    shell = xray_shell_label(parameters.TASK.CL())
    return f"{dataset}*.{shell}.aes"


task = TaskDefinition(
    "AES", supports={"3d", "2d"}, experimental=True,
    executable="kkrgen", mpi=False,
    input_files=(TAU_DIR,),
    cache_files=("ME", *(f"ME{i}" for i in range(1, 13))),
    result_files=(TaskFile(_aes_filename, kind="pattern"),),
)


def definition():
    energy = ENERGY(emax=None, emax_info="Native AES forces the upper bound to EF.",
                    grid=3, ne=300, ne_min=3, single_contour=True, ime=.01)
    return InputParametersDefinition(
        "aes",
        [
            CONTROL("AES"),
            MODE(allowed_modes=("FREL",), allowed_op=("NONE", "BROOKS", "SIGMA")),
            TAU(directory=True),
            energy,
            SITES(),
            STRCONST(),
            TASK("AES", add=[
                V("IT", Integer(min=1), 1, is_always_added=False),
                V("CL", CoreShell(max_n=5, max_l=2), "2P", is_always_added=False),
                V("NEME", Integer(min=3), 10, is_always_added=False, info="Coarse matrix-element mesh; actual count is min(NEME, NE from TAU)."),
                V("PRINTME", False, info="Write matrix-element diagnostics."),
                V("PRINTAME", False, info="Print angular-matrix-element diagnostics."),
            ]),
        ],
        info="Fully relativistic Auger electron spectroscopy (ASA, NQ=1).",
        description="Requires an initial-state TAU directory on a uniform increasing mesh with at least three energies. "
                    "Only s, p and d core shells are supported (the native STRME array has 12 entries). "
                    "The source stops for NQ>1. ENERGY.NE must match the number of energies in the TAU file. "
                    "FULLPOT, DMFT and LDA+U are unsupported. Numerical output is unverified."
    )
