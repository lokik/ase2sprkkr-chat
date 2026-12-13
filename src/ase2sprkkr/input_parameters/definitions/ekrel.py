"""Ordered-system E(k) and Fermi-surface search, SPR-KKR 9.7."""
import numpy as np
from ...common.configuration_expressions import Greater, Value
from ...common.grammar_types import Integer, Keyword, SetOf
from ...common.warnings import DataValidityError, DataValidityWarning, only_complete
from ..input_parameters_definitions import InputParametersDefinition, InputValueDefinition as V
from ..task_definition import TaskDefinition
from .sections import CONTROL, ENERGY, MODE, SITES, STRCONST, TASK, TAU
from .bsf import kpaths


task = TaskDefinition(
    "EKREL",
    supports={"3d", "2d"},
    experimental=True,
    executable="kkrgen",
    mpi=True,
    result_files=("{DATASET_ADSI}.bnd",),
)


@only_complete
def _validate_ekrel(TASK):
    low, high = TASK.EMIN(allow_dangerous=False), TASK.EMAX(allow_dangerous=False)
    if low is not None and high is not None and high <= low:
        yield DataValidityError("EKREL requires TASK.EMIN < TASK.EMAX.",
                                paths=(("TASK", "EMIN"), ("TASK", "EMAX")))

    if TASK["F-SURF"](allow_dangerous=False):
        eslice = TASK.ESLICE(allow_dangerous=False)
        if eslice is not None and ((low is not None and eslice < low) or (high is not None and eslice > high)):
            yield DataValidityError("EKREL requires EMIN <= ESLICE <= EMAX.",
                                    paths=(("TASK", "EMIN"), ("TASK", "ESLICE"), ("TASK", "EMAX")))
        if TASK.NKDIR(allow_dangerous=False) or TASK.KPATH.is_set():
            yield DataValidityWarning("F-SURF uses the Brillouin-zone grid, not the selected k-path.")

    count = TASK.NKDIR(allow_dangerous=False)
    if count is None:
        return
    if count and TASK.KPATH.is_set():
        yield DataValidityWarning("Explicit NKDIR overrides TASK.KPATH.")
    for i in range(1, 10):
        ka, ke = (TASK[f"{name}{i}"](allow_dangerous=False) for name in ("KA", "KE"))
        if i <= count:
            if ka is not None and ke is not None and np.array_equal(ka, ke):
                yield DataValidityError(f"KA{i}/KE{i} must define a nonzero segment.",
                                        paths=(("TASK", f"KA{i}"), ("TASK", f"KE{i}")))
        elif ka is not None or ke is not None:
            yield DataValidityError("KA/KE indices must lie in 1..NKDIR; set NKDIR for a manual path.",
                                    paths=(("TASK", "NKDIR"), ("TASK", f"KA{i}"), ("TASK", f"KE{i}")))
            break


def definition():
    energy = ENERGY(
        single_contour=True, allow_single_point=True,
        emax=None, grid=1,
    )
    energy["NE"].fixed_value = 1
    energy["EMAX"].set_info("Initialization-only upper energy; native fallback EF")
    return InputParametersDefinition(
        "ekrel",
        [
            CONTROL("EKREL"),
            MODE(),
            TAU(),
            energy,
            SITES(),
            STRCONST(),
            TASK("EKREL", add=[
                    V("NK", Integer(min=2), 1000, is_always_added=False, info="Requested number of k-points; path/grid construction may change it."),
                    V("EMIN", float, 0.01, is_always_added=False, info="Search lower energy in absolute Ry (TASK, not ENERGY)."),
                    V("EMAX", float, 1.0, is_always_added=False, info="Search upper energy in absolute Ry."),
                    V("NE", Integer(min=2), 501, is_always_added=False, info="Number of search energies; >=2 avoids division by NE-1."),
                    V("F-SURF", False, info="Search Fermi-surface bands on a whole-Brillouin-zone grid."),
                    V("ESLICE", float, condition=Value("TASK.F-SURF"), is_optional=True, info="F-SURF slice in absolute Ry; omitted means the actual EF."),
                    V("KPATH", Keyword(kpaths), 1, is_always_added=False,
                      info="Predefined path; availability depends on Bravais lattice, as in BSF."),
                    V("NKDIR", Integer(min=0, max=9), 0, is_always_added=False, info="Manual segments, each requires KAi and KEi; native maximum 9."),
                ] + [V(f"{name}{i}", SetOf(float, length=3), is_optional=True,
                        is_required=Greater("TASK.NKDIR", i - 1), info="Manual segment endpoint in Cartesian multiples of 2*pi/a.")
                     for i in range(1, 10) for name in ("KA", "KE")], validators=_validate_ekrel),
        ],
        info="E(k) bands or Fermi-surface search for ordered systems.",
        description="CPA alloys are rejected by SPR-KKR: use BSF for disorder. TASK sets the actual "
                    "energy search and k-path; ENERGY initializes a single energy point. Without explicit "
                    "segments, the predefined k-path is used even for F-SURF. "
                    "Numerical results, including MPI runs, have not been verified."
    )
