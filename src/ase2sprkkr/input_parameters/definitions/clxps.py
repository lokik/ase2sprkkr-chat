"""Core-level X-ray photoelectron spectroscopy."""
from ...common.configuration_expressions import WarnIf
from ...common.grammar_types import Integer, Keyword, SetOf
from ...sprkkr.sprkkr_grammar_types import CoreShell
from ...common.warnings import DataValidityError, DataValidityWarning, only_complete
from ..input_parameters_definitions import InputParametersDefinition, InputValueDefinition as V
from ..task_definition import TaskDefinition
from ..task_file import TaskFile
from .shared.file_manifests import TAU_DIR
from .sections import CONTROL, ENERGY, MODE, SITES, STRCONST, TASK, TAU


task = TaskDefinition(
    "CLXPS", supports={"3d", "2d"}, experimental=True,
    executable="kkrgen", mpi=False,
    cache_files=(TAU_DIR,),
    result_files=(TaskFile("{DATASET_ADSI}*.{TASK.CL:xray_shell}.xps", kind="pattern"),),
)


@only_complete
def _validate_clxps(parameters):
    TASK = parameters.TASK
    shell = TASK.CL(allow_dangerous=False)
    ne = parameters.ENERGY.NE(allow_dangerous=False)
    if shell is not None and ne is not None and len(ne):
        l = "SPDF".index(shell[1])
        if max(ne) < 4*l+2:
            yield DataValidityError("ENERGY.NE must allocate at least 4*l+2 core-state energies for CLXPS.",
                                    paths=(("TASK", "CL"), ("ENERGY", "NE")))
    present = []
    for i in range(11):
        values = [TASK[f"{name}{i}"]() for name in ("ANGQ", "ANGE", "ANGK")]
        if any(v is not None for v in values):
            present.append(i)
            if any(v is None for v in values):
                yield DataValidityError(f"Geometry {i} requires ANGQ{i}, ANGE{i} and ANGK{i}.",
                                        paths=[("TASK", f"{name}{i}") for name in ("ANGQ", "ANGE", "ANGK")])
    if 0 in present:
        if len(present) > 1:
            yield DataValidityWarning("Geometry 0 overrides numbered geometries 1..10.")
    elif present and present != list(range(1, max(present)+1)):
        yield DataValidityError("CLXPS geometries must be consecutive starting at 1.")
    if TASK.ANGRES() and not present:
        yield DataValidityError("ANGRES requires at least one complete geometry.", path=("TASK", "ANGRES"))
    if not TASK.ANGRES() and len(present) > 1:
        yield DataValidityWarning("Angle-integrated CLXPS uses only one geometry.")


def _near_zero(option):
    value = option(allow_dangerous=False)
    return value is not None and abs(value) < 1e-8


def definition():
    # A 4f shell can contain 14 states; SPR-KKR defaults to space for 18.
    energy = ENERGY(emax=None, grid=3, ne=18, ime=0.01)
    energy["EMAX"].set_info("Initialization bound; actual final energies come from core levels plus EPHOT")
    values = [
        V("ME", Keyword("ADA"), "ADA", is_always_added=False, info="Only ADA reaches the implemented matrix-element branch."),
        V("IT", Integer(min=1), 1, is_always_added=False, info="One-based atomic type index."),
        V("CL", CoreShell(max_n=5), "2P", is_always_added=False),
        V("EPHOT", float, 1253.6, is_always_added=False, info="Photon energy in eV; final states must lie above EF."),
        V("ImE", float, 0.01, is_always_added=False,
          warning_condition=WarnIf(_near_zero, "CLXPS replaces near-zero TASK.ImE with 0.01 Ry."), info="Final-state imaginary energy in Ry; near-zero values become 0.01."),
        V("MECHECK", False, info="Print diagnostic matrix elements."),
        V("LINPOL", False, info="Linear polarization; omitted means circular."),
        V("USETSS", False, info="Use the single-site t matrix instead of the scattering-path operator."),
        V("ANGRES", False, info="Angle-resolved case; supply a complete geometry."),
    ] + [V(f"{name}{i}", SetOf(float, length=2), is_optional=True,
           info="Polar and azimuthal angles in degrees; photon q, polarization e or electron k.")
         for i in range(11) for name in ("ANGQ", "ANGE", "ANGK")]
    return InputParametersDefinition(
        "clxps",
        [
            CONTROL("CLXPS"),
            MODE(allowed_modes=("FREL",), allowed_op=("NONE", "BROOKS", "SIGMA")),
            TAU(directory=True),
            energy,
            SITES(),
            STRCONST(),
            TASK("CLXPS", values),
        ],
        validators=_validate_clxps,
        info="Core-level XPS (ASA, fully relativistic).",
        description="TASK sets core shell, photon energy and optional angular geometries. "
                    "Final electron energies are core eigenenergies + EPHOT, not an ENERGY scan. "
                    "Geometries use index 0 for one overriding geometry, or consecutive indices 1..10. "
                    "FULLPOT, DMFT and LDA+U are unsupported; numerical output is unverified."
    )
