"""Complete native SPR-KKR 9.7 TUTORIAL dispatch and input parameters."""
from ...common.configuration_expressions import Or, Value
from ...common.grammar_types import Integer, Keyword
from ...common.warnings import DataValidityError, only_complete
from ..input_parameters_definitions import (
    InputParametersDefinition, InputValueDefinition as V,
)
from ..task_definition import TaskDefinition
from .sections import CONTROL, TASK, TAU, ENERGY, SITES, MODE, CPA, STRCONST, SCF_FULLPOT

TUTORIAL_TASKS = {
    "YLM": "Plot a real spherical harmonic, with positive and negative parts separated",
    "JLX": "Plot spherical Bessel j_l(x) and Neumann n_l(x) functions",
    "JLX-ASYMPT": "Compare spherical Bessel/Neumann functions with small- or large-x asymptotes",
    "CHR-POT": "Plot stored potential, charge/spin density and FULLPOT shape functions",
    "POT-DECOMP": "Decompose an ASA potential; input XC must be VBH, MJW or VWN",
    "POT-XC": "Compare VBH, MJW, VWN and PBE XC potentials on the same stored ASA density",
    "RWF-L": "Compare regular scalar-relativistic radial wave functions for different l at EMIN",
    "RWF-E": "Compare regular scalar-relativistic radial wave functions across energies for one l",
    "CORE-ALL": "Plot nonmagnetic core states of potential type 1; ASA with occupied core shells required",
    "DOS-FEG": "Single-site DOS with constant V=0.0001 Ry and B=0 (free-electron demonstration)",
    "DOS-SS": "Single-site DOS using the supplied potential",
    "DOS-CLU": "DOS using an explicitly configured real-space cluster",
    "DOS-BULK": "DOS using an explicitly configured periodic BZ integration",
    "GEN": "General DOS/observable calculation with the supplied potential and TAU settings",
}


task = TaskDefinition("TUTORIAL", supports={"3d", "2d"}, experimental=True, executable="kkrgen", mpi=False)


def _subtask(option):
    return option._parent._parent.TASK["TUT-TASK"]()


def _tutorial_initializes_contour(parameters):
    task = parameters.TASK["TUT-TASK"](allow_dangerous=False)
    return bool(task and task.startswith(("GEN", "DOS")))


def _tutorial_ne(option):
    task = _subtask(option)
    return [10 if task.startswith("RWF-") else 300 if task.startswith("DOS-") or task == "GEN" else 1]


def _tutorial_grid(option):
    task = _subtask(option)
    return ["3" if task.startswith(("RWF-", "DOS-")) or task == "GEN" else "0"]


def _tutorial_emin(option):
    return 1e-7 if _subtask(option).startswith("RWF-") else -.2


def _tutorial_ime(option):
    task = _subtask(option)
    return .01 if task.startswith("DOS-") or task == "GEN" else 0.0


def _tutorial_mode(option):
    return "SREL" if _subtask(option).startswith("RWF-") else "FREL"


def _tutorial_bzint(option):
    tau = option._parent
    return "CLUSTER" if tau.CLUSTER() or tau.MOL() else "POINTS"


def _tutorial_kkrmode(option):
    return "STANDARD"


@only_complete
def _validate_tutorial(parameters):
    TASK, ENERGY = parameters.TASK, parameters.ENERGY
    task_name = TASK["TUT-TASK"]()
    if task_name == "YLM" and abs(TASK.M()) > TASK.L():
        yield DataValidityError("YLM requires abs(M)<=L; native silently clamps M.")
    if task_name in ("JLX", "JLX-ASYMPT"):
        if TASK.XMIN() < .001 or TASK.XMAX() <= TASK.XMIN():
            yield DataValidityError("JLX requires XMAX>XMIN>=0.001.")
        if task_name == "JLX-ASYMPT" and TASK["X-RANGE"]() == "SMALL" and TASK.XMIN() != .001:
            yield DataValidityError("JLX-ASYMPT SMALL forces XMIN=0.001.")
    if task_name in ("POT-DECOMP", "POT-XC", "CORE-ALL", "RWF-L", "RWF-E") and parameters.SCF.FULLPOT():
        yield DataValidityError(f"{task_name} requires ASA in this definition; native FULLPOT is unsupported or inconsistent.")
    if task_name.startswith("RWF-"):
        if ENERGY.GRID().tolist() != ["3"]:
            yield DataValidityError("RWF uses the fixed GRID=3 energy path (native EPATH(3)).")
        if parameters.MODE.MODE() not in ("NREL", "SREL", "SP-SREL"):
            yield DataValidityError("RWF uses WAVFUN_READ_SRA; choose NREL, SREL or SP-SREL.")
        if len(ENERGY.NE()) != 1 or parameters.splitss_requested():
            yield DataValidityError("RWF requires one mesh without SPLITSS (native EPATH(3)).")
        if ENERGY.EMINEV.is_set() or ENERGY.EMAXEV.is_set():
            yield DataValidityError("RWF rereads absolute EMIN/EMAX in Ry and ignores EMINEV/EMAXEV.")
        if ENERGY.EMIN() is None or ENERGY.EMAX() is None or ENERGY.EMAX() <= ENERGY.EMIN():
            yield DataValidityError("RWF requires absolute EMAX>EMIN.")
        nl = parameters.SITES.NL()
        if task_name == "RWF-E" and nl is not None and TASK.L() >= max(nl):
            yield DataValidityError("RWF-E requires L<NL; native clamps L to NL-1.")
    if task_name.startswith("DOS-") or task_name == "GEN":
        if len(ENERGY.NE()) != 1 or len(ENERGY.GRID()) != 1 or parameters.splitss_requested():
            yield DataValidityError("Use a single TUTORIAL DOS mesh without SPLITSS.")
        if ENERGY.ImE() < 0:
            yield DataValidityError("DOS ImE must be nonnegative.")
    cluster = parameters.TAU.CLUSTER() or parameters.TAU.MOL() or parameters.TAU.BZINT() == "CLUSTER"
    if task_name in ("DOS-FEG", "DOS-SS"):
        if cluster or parameters.TAU.KKRMODE() != "STANDARD":
            yield DataValidityError("DOS-FEG/DOS-SS require STANDARD KKR without a cluster to use native tau=t.")
    if task_name == "DOS-CLU":
        if not cluster:
            yield DataValidityError("DOS-CLU needs TAU.CLUSTER, MOL or BZINT=CLUSTER; its name alone does not configure a cluster.")
        if parameters.TAU.CLURAD() is None and parameters.TAU.NSHLCLU() is None:
            yield DataValidityError("DOS-CLU requires TAU.CLURAD or NSHLCLU.")
    if task_name == "DOS-BULK" and (cluster or parameters.TAU.BZINT() not in ("POINTS", "WEYL")):
        yield DataValidityError("DOS-BULK requires periodic POINTS or WEYL integration.")


from ..input_parameters_definitions import InputParametersDefinition


def definition():
    task_section = TASK("TUTORIAL", add=[
        V("TUT-TASK", Keyword(TUTORIAL_TASKS), "YLM", is_always_added=True,
          info="Select the native educational or diagnostic calculation."),
        V("L", Integer(min=0), 2, info="YLM angular momentum; RWF-E selected l (must be below NL)."),
        V("M", int, 0, info="YLM real harmonic index, abs(M)<=L."),
        V("LMAX", Integer(min=0, max=4), 2, info="Largest l in JLX plots."),
        V("NX", Integer(min=2), 300, info="JLX mesh point count."),
        V("XMIN", .001, info="JLX lower bound; SMALL asymptote forces .001."),
        V("XMAX", 5.0, info="JLX upper bound."),
        V("X-RANGE", Keyword("SMALL", "LARGE"), "SMALL", info="JLX-ASYMPT limit; ignored by plain JLX."),
        V("ITSEL", Integer(min=1), 1, info="Potential type used by RWF-L/RWF-E; must exist in POTFIL."),
        V("NORMALISATION", Keyword("1", "MST"), "1",
          info="RWF: 1 normalizes the plotted real radial part; MST retains multiple-scattering normalization."),
    ])
    scf = SCF_FULLPOT(
        info="Native potential format takes precedence; POT-DECOMP/POT-XC/CORE-ALL and audited RWF require ASA.")
    mode = MODE(_tutorial_mode, mode_type=Keyword("NREL", "SREL", "SP-SREL", "FREL"),
                is_expert=False, is_optional=False)
    tau = TAU(bzint=_tutorial_bzint)
    tau["KKRMODE"].default_value = _tutorial_kkrmode
    tau["KKRMODE"].is_always_added = True
    energy = ENERGY(initializes_contour=Or(_tutorial_initializes_contour, Value("CONTROL.RDTAU", default=False)), emin=_tutorial_emin, emin_info="Absolute lower energy in Ry; RWF ignores relative eV bounds",
        emax=1.0, emax_info="Absolute upper energy in Ry",
        grid=_tutorial_grid, ne=_tutorial_ne, ime=_tutorial_ime)
    return InputParametersDefinition(
        "tutorial",
        [
            CONTROL("TUTORIAL"),
            mode,
            tau,
            energy,
            SITES(),
            STRCONST(),
            CPA(),
            scf,
            task_section,
        ],
        validators=_validate_tutorial,
        info="Educational and diagnostic KKR calculations selected by TASK.TUT-TASK: real spherical harmonics "
             "(YLM), spherical Bessel/Neumann functions and asymptotes (JLX, JLX-ASYMPT), stored potential and "
             "densities (CHR-POT), potential decomposition (POT-DECOMP), XC comparison on one density (POT-XC), "
             "radial valence wave functions across l or energy (RWF-L, RWF-E), nonmagnetic core states of "
             "type 1 (CORE-ALL), and free-electron, single-site, cluster or bulk DOS (DOS-FEG, DOS-SS, "
             "DOS-CLU, DOS-BULK). GEN runs the general observable calculation. All branches use native "
             "kkrgen startup and require a potential file. Several branches have native limitations; see their descriptions.",
        description="POT-DECOMP requires ASA with XC=VBH/MJW/VWN. POT-XC compares VBH/MJW/VWN/PBE on the same density, "
                    "without separate SCF runs. CORE-ALL uses only type 1 and forces B=0. RWF uses scalar-relativistic "
                    "wave functions and absolute Ry bounds. DOS-CLU requires explicit TAU cluster geometry; DOS-BULK "
                    "and GEN retain the supplied TAU settings. Native diagnostic branches are not certified for MPI."
    )
