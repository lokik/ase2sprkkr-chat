"""Definitions of sections to be used in definitions of input parameters
(input files for SPR-KKR tasks)"""

from functools import partial
import os

from ...common.configuration_definitions import switch
from ...common.dangerous_values import DangerousValue
from ...common.grammar_types import SetOf, DefKeyword, flag, energy, Integer, Keyword
from ...common.warnings import DataValidityError, DataValidityWarning, only_complete
from ...sprkkr.sprkkr_grammar_types import Site, AtomicType
from ..input_parameters_definitions import InputValueDefinition as V, InputSectionDefinition as Section
from ._energy import energy_bound
from ._filenames import dataset_adsi
from ._identifiers import _DatasetString, _AdsiString, _FilenameString


def relative_energy_supported(section):
    """Whether this energy definition can represent both relative bounds."""
    return all(name in section for name in ('EMIN', 'EMAX', 'EMINEV', 'EMAXEV'))


@only_complete
def _validate_energy_reference(section):
    """Reject energy references silently ignored by INIT_MOD_ENERGY."""
    task = section._parent.TASK
    if 'INPVER' in task and (task.INPVER() == 0 or task.TASK() == 'SPLEED'):
        return
    if sum(name in section and section[name]() is not None
           for name in ('EMINEV', 'EMAXEV')) == 1:
        return DataValidityError(
            'ENERGY.EMINEV and ENERGY.EMAXEV must be supplied together. '
            'Use absolute energy for tasks without an upper relative bound.',
            path=('ENERGY', 'EMIN'),
        )


def _combined_energy_grid(section):
    grids = section.GRID(unpack=False)
    return (grids is not None and not isinstance(grids, DangerousValue)
            and len(grids) > 0 and grids[0] == "11")


def _validate_energy_mesh(section, why, *, allow_single_point=False):
    """Check the minimum sizes of the native EPATH meshes."""
    if why == "set":
        return
    grids = section.GRID(unpack=False)
    if grids is None or isinstance(grids, DangerousValue):
        return
    if "11" in grids:
        # The native E53 is absolute, even when the bounds are relative.
        # Only compare bounds that are known here, not the evolving Fermi energy.
        e53 = section["E53"](unpack=False) if "E53" in section and _combined_energy_grid(section) else None
        if e53 is not None and not isinstance(e53, DangerousValue):
            for name, valid in (("EMIN", lambda e: e < e53), ("EMAX", lambda e: e > e53)):
                if name in section and (name + "EV" not in section or section[name + "EV"]() is None):
                    bound = section[name](unpack=False)
                    if bound is not None and not isinstance(bound, DangerousValue) and not valid(bound):
                        yield DataValidityError(
                            "GRID=11 requires EMIN < E53 < EMAX for known absolute bounds.",
                            path=("ENERGY", "E53"),
                        )
        return
    counts = section.NE(unpack=False)
    if counts is None or isinstance(counts, DangerousValue):
        return
    # GRID=3 has zero integration weights for NE=1, but is valid for point tasks.
    minimum = {"2": 4, "3": 1 if allow_single_point else 2, "4": 4,
               "6": 3, "9": 3, "10": 12}
    if not len(grids) or not len(counts):
        return
    # Native SPLITSS repeats the last supplied value in either array.
    n = max(len(grids), len(counts)) if section._parent.uses_separate_single_site_contour() else 1
    for i in range(n):
        grid = str(grids[min(i, len(grids) - 1)])
        index = min(i, len(counts) - 1)
        required = minimum.get(grid, 1)
        if counts[index] < required:
            yield DataValidityError(
                f"GRID={grid} requires NE>={required}.",
                path=("ENERGY", "NE", index),
            )


def _split_grid_issue(parameters):
    """Diagnose a grid pair rejected by INIT_MOD_ENERGY when it builds contours."""
    task = parameters.task_name or ""
    if task in ("SOCPAR", "PSHIFT", "FSCAT"):
        return  # Native initialization explicitly resets SPLITSS.

    control = parameters["CONTROL"] if "CONTROL" in parameters else ()
    runloop = "RUNELOOP" in control and control["RUNELOOP"]()
    rd_tau = "RDTAU" in control and control["RDTAU"]()

    message = "SPLITSS requires GRID=5 for the first contour or GRID=3 for the second."
    if task.startswith(("BSF", "X")) or task in ("TDOBS", "TORQUE", "MEPLOT", "WFPLOT"):
        return DataValidityError(message, path=("ENERGY", "GRID"))

    # INITVAR normally disables INITELOOP for postprocessing/diagnostics.
    if not runloop and not rd_tau:
        if task in ("APS", "NRAES", "MECHECK", "PLOTPRS", "PLOT2DPR", "PLOT2DPOT", "PLOT2DRHO"):
            return
        if task == "TUTORIAL" and not parameters.TASK["TUT-TASK"]().startswith(("GEN", "DOS")):
            return

    # A reusable TAU directory disables INITELOOP in KKRMAIN; its availability
    # cannot be inferred from input parameters alone. Separate SPEC and CHI
    # executable paths have not all been audited.
    if (rd_tau or task in ("AES", "VBPES", "BIS", "CLXPS", "COMPTON", "POSANI",
                           "GILBERT", "STONER", "NEGF", "OPTABS")
            or "INPVER" in parameters.TASK
            or ("TAU" in parameters and parameters.TAU.KKRMODE() == "IMPURITY")):
        return DataValidityWarning(message + " SPR-KKR stops if it initializes the split energy contours.")
    return DataValidityError(message, path=("ENERGY", "GRID"))


def _validate_energy_contours(section, why, *, single_contour=False):
    if why == "set":
        return
    grids = section.GRID(unpack=False)
    valid_grids = grids is not None and not isinstance(grids, DangerousValue) and len(grids)
    combined = valid_grids and "11" in grids
    message = ("GRID=11 requires a single energy contour without SPLITSS."
               if combined else "This task requires a single energy contour without SPLITSS."
               if single_contour else None)

    if section._parent.uses_separate_single_site_contour():
        if message:
            yield DataValidityError(message, path=("ENERGY", "GRID"))
        elif valid_grids and grids[0] != "5" and grids[-1] != "3":
            issue = _split_grid_issue(section._parent)
            if issue is not None:
                yield issue
        return

    # For single-contour tasks, the types already enforce the length bounds.
    if single_contour:
        return
    if not message and why not in ("setup", "save"):
        return
    for name in ("GRID",) if combined else ("GRID", "NE"):
        values = grids if name == "GRID" else section.NE(unpack=False)
        if values is not None and not isinstance(values, DangerousValue) and len(values) != 1:
            yield DataValidityError(
                message or f"ENERGY.{name} requires exactly one value without SPLITSS.",
                path=("ENERGY", name),
            )
            if message:
                return


def _sections_tau_bzint_default_value(option):
    return None if option._parent.CLUSTER() or option._parent.MOL() else "POINTS"


def _sections_sfnfil_default_value(option):
    return option._parent.DATASET() + ".sfn"


def _sections_tau_bzint_weyl_write_condition(option):
    return option._parent.BZINT() == "WEYL"


def _sections_energy_emax_from_emin_default_value(option):
    return option._parent.EMIN()


def _sections_energy_emaxev_from_eminev_default_value(option):
    return option._parent.EMINEV()


_SECTIONS_XC_INFO = {
    "VWN": ("LDA", "LDA_C_VWN"),
    "MJW": ("LDA", "-"),
    "VBH": ("LDA", "LDA_C_VBH"),
    "PBE": ("GGA", "GGA_X_PBE"),
    "PW92": ("GGA", "GGA_X_PW91"),
    "EV-GGA": ("GGA", "GGA_X_EV93"),
    "BJ": ("metaGGA", "MGGA_X_BJ06"),
    "MBJ": ("metaGGA", "MGGA_X_BJ06"),
}


def _sections_xc_libxc_name(option):
    """Return libxc name of the potential."""
    return _SECTIONS_XC_INFO.get(option(), (None, None))[1]


def _sections_xc_jacobs_ladder(option):
    """Return NOMAD xc classification."""
    return _SECTIONS_XC_INFO.get(option(), (None, None))[0]


def _sections_xc_enrich(option):
    option.libxc_name = partial(_sections_xc_libxc_name, option)
    option.jacobs_ladder = partial(_sections_xc_jacobs_ladder, option)
    option.xc_info = _SECTIONS_XC_INFO


def _map_filename(option, value):
    if not os.path.isabs(value):
        return value
    # Without an explicit run directory, use this process's cwd. Dropping the
    # parent directory would silently redirect references to a different file.
    return os.path.relpath(value, option._root.directory)


def _tau_directory_default(option):
    """Make an absolute DATASET's implicit TAUDIR available for path mapping.

    Relative datasets keep SPR-KKR's ordinary omitted default. For an absolute
    prefix, writing TAUDIR explicitly prevents TAUPATH from being prepended to
    the newly relative DATASET prefix a second time.
    """
    control = option._parent._root.CONTROL
    dataset = control.DATASET()
    if not dataset or not os.path.isabs(dataset):
        return None
    return dataset_adsi(option._parent._root) + ".tau.dir"


def _map_tau_filename(option, value):
    """Render TAUDIR relative to TAUPATH, which is itself relative to cwd.

    Native SPR-KKR concatenates the two values. An absolute TAUDIR must
    therefore be made relative to its effective TAUPATH, rather than to cwd.
    """
    if not os.path.isabs(value):
        return value
    parent = option._parent.TAUPATH()
    if not parent or parent == ".":
        return _map_filename(option, value)
    if not os.path.isabs(parent):
        directory = option._root.directory or os.curdir
        parent = os.path.join(directory, parent)
    return os.path.relpath(value, parent)


def _adsi_write_condition(option):
    return bool(option())


def CONTROL(ADSI, add=(), *, single_contour=False):
    """Create the definition of the CONTROL section of the task input file.

    Parameters
    ----------
    ADSI: string
      the default value for the ADSI parameter of the resulting section
    add: iterable
      additional CONTROL options

    Return
    ------
    CONTROL: InputSectionDefinition
    """

    return Section(
        "CONTROL",
        [
            V(
                "DATASET",
                _DatasetString(),
                "case",
                is_required=True,
                result_is_visible=True,
                value_mapping=_map_filename,
                info="Native filename prefix, optionally including directories. Input delimiters, whitespace and shell "
                     "expansions are forbidden; the path cannot start with - or ~. "
                     "Nonempty ADSI is appended with an underscore for native DATSET outputs.",
            ),
            V(
                "SFNFIL",
                _FilenameString(),
                default_value=_sections_sfnfil_default_value,
                is_always_added=False,
                value_mapping = _map_filename,
                info="Shape-function file used for full-potential calculations.",
            ),
            V("ADSI", _AdsiString(), ADSI, is_required=False,
              write_condition=_adsi_write_condition,
              info="Native filename suffix, appended to DATASET with an underscore; empty means no suffix. "
                   "Directories and literal punctuation are allowed; input delimiters, whitespace and shell "
                   "expansions are forbidden."),
            V(
                "POTFIL",
                _FilenameString(),
                is_required="save",
                value_mapping = _map_filename,
                info="The potential file (see SPRKKR documentation for its format). It isn't necessary to set it, it will be set by the calculator.",
            ),
            V(
                "POTFIL_CLU",
                _FilenameString(),
                is_required=False,
                is_optional=True,
                value_mapping=_map_filename,
                info="Embedded cluster potential file, used together with the host POTFIL.",
            ),
            V(
                "CLUTYPE",
                str,
                is_required=False,
                is_optional=True,
                info="Native cluster mode; 'embedded' selects the embedded-cluster calculation.",
            ),
            V(
                "KRWS",
                Integer(min=0, max=1),
                1,
                info="If it is 0, RWS is taken from the potential file and scaled. If 1, RWS is calculated by scaling the muffin-tin radii by a common scaling factor. (This setting is forced in the case of FULLPOT.)",
            ),
            V(
                "KRMT",
                {
                    "0": "RMT is taken from the potential file",
                    "1": "RMT = min( x*RWS )",
                    "2": "RMT = min( d_ij / 2 )",
                    "3": "RMT from atomic charge density (=> KRWS=1)",
                    "4": "RMT from atomic Hartree potential (=> KRWS=1)",
                    "5": "RMT from total atomic potential (=> KRWS=1)",
                    "6": "take average of 3 and 4 (=> KRWS=1)",
                },
                default_value=None,
                info="It controls how the muffin-tin radii are calculated.",
                is_required=False,
            ),
            V(
                "PRINT",
                Integer(min=0, max=5),
                default_value=0,
                info="Verbosity of the output (0-5). Do not affect the results in any way, just the amount of the printed output.",
            ),
            V(
                "NONMAG",
                False,
                info="The system considered is non-magnetic. This leads to a higher symmetry and a faster calculation. ",
            ),
            V(
                "NOSYM",
                False,
                info="Set this flag, if you want to supress all symetry consideration. This leads to a slower calculation. ",
            ),
            V(
                "NOHFF",
                False,
                info="Disable hyper-fine-field calculation. It's disabled by default for SCF task. TASK.HFF takes precedence.",
            ),
            V(
                "FSOHFF",
                flag, False, fixed_value=False if single_contour else None,
                info="Calculate the relativistic decomposition of the hyperfine field into Fermi-contact, spin-dipolar, and orbital contributions. Sets SPLITSS automatically."
            ),
            *add,
        ],
    )


class TauSection(Section):
    """TAU Section of input parameters."""

    def set_from_atoms(self, section, atoms, io_data):
        """NKTAB[xD] values has to be set according to the type of the problem."""
        for i in (section.NKTAB, section.NKTAB2D, section.NKTAB3D, section.KKRMODE):
            i.clear_result()

        if atoms is not None:
            pbc = atoms.pbc.sum()
            # setting the dangerous value to the non-used options
            # prevents them to use its default values and so to be
            # writed to the output file
            if pbc == 3:
                section.NKTAB2D.result = section.NKTAB2D._create_dangerous_value(None)
                section.NKTAB3D.result = section.NKTAB3D._create_dangerous_value(None)
            else:
                section.NKTAB2D.result = section.NKTAB2D()
                section.NKTAB3D.result = section.NKTAB3D()
                section.NKTAB.result = section.NKTAB._create_dangerous_value(None)
                if not section.KKRMODE():
                    section.KKRMODE.result = "TB"


def _nktab_value(option):
    return option._parent.NKTAB()


def TAU(directory: bool = False, *, bzint=_sections_tau_bzint_default_value):
    """Create TAU, optionally with its directory and a task-specific BZINT default."""
    members = [
        V(
            "BZINT",
            Keyword(
                {"POINTS": "special points method", "WEYL": "Weyl method", "CLUSTER": "Cluster method"},
                description="""
The Weyl method (BZINT=WEYL) is a point sampling method using more or less ran-
dom points. The number of k-points used for the integration varies quadratically be-
tween 0.0 and ImE according to the imaginary part of the energy.

The special point method (BZINT=POINTS) uses a regular k-point grid with NKTAB
points. It is the standard method and gives a good compromise concerning accuracy
and efficiency. For BZINT=POINTS the parameter NKTAB will be adjusted to allow a
regular mesh.
""",
            ),
            is_required=False,
            default_value=bzint,
            info="The mode of BZ-integration used for calculation of the scattering  path operator τ",
        ),
        V(
            "NKTAB",
            250,
            info="Number of points for the special points method",
            is_optional=True,
            description="For 2D problem, it serves only as default value for NKTABxD.",
        ),
        V(
            "NKTAB2D",
            int,
            _nktab_value,
            info="Number of points for the special points method for 2D region of 2D problem",
            is_optional=True,
            description="If it is not specified, NKTAB is used.",
        ),
        V(
            "NKTAB3D",
            int,
            _nktab_value,
            info="Number of points for the special points method for 3D region of 2D problem",
            is_optional=True,
            description="If it is not specified, NKTAB is used",
        ),
        V(
            "NKMIN",
            300,
            info="Minimal number of k-points used for Weyl integration",
            write_condition=_sections_tau_bzint_weyl_write_condition,
        ),
        V(
            "NKMAX",
            500,
            info="Maximal number of k-points used for Weyl integration",
            write_condition=_sections_tau_bzint_weyl_write_condition,
        ),
        # expert
        V(
            "CLUSTER",
            flag,
            expert=False,
            info="""Do cluster type calculation.""",
            description="Cluster type calculation calculate τ by inverting the real space KKR matrix. "
            "Specify cluster center using IQCNTR or ITCNTR and its size using NSHLCLU or CLURAD.",
        ),
        V(
            "NSHLCLU",
            int,
            is_expert=True,
            is_optional=True,
            info="Number of atomic shells around the central atom of a cluster",
        ),
        V("CLURAD", float, is_expert=True, is_optional=True, info="Radius of the cluster in multiples of ALAT."),
        V(
            "IQCNTR",
            Site.I,
            is_expert=True,
            is_optional=True,
            info="The center of the cluster is set at the site position with number IQCNTR of the specified basis.",
        ),
        V(
            "ITCNTR",
            AtomicType.I,
            is_expert=True,
            is_optional=True,
            info="The center of the cluster is set at one of the site positions that is occupied by the atomic type ITCNTR.",
        ),
        V("NLOUT", expert=3, info="The calculated τ -matrix is printed up to lmax=NLOUT."),
        V(
            "MOL",
            expert=False,
            info="Cluster type calculation but for a molecular system. The system is specified as for CLUSTER.",
        ),
        V("KKRMODE", Keyword("STANDARD", "TB", "IMPURITY", aliases={"TB-KKR": "TB"}), is_optional=True),
    ]
    if directory:
        members += [
            V("TAUDIR", _FilenameString(), is_optional=True,
              value_mapping=_map_tau_filename, default_value=_tau_directory_default,
              info="Stored TAU directory; native default DATASET.tau.dir."),
            V("TAUPATH", _FilenameString(), is_optional=True,
              value_mapping=_map_filename,
              info="Parent of TAUDIR; native default is current directory."),
        ]
    return TauSection("TAU", members)


def WRTAU():
    return V("WRTAU", False, info="Write scattering-path matrices to the TAU directory.")
def RDTAU():
    return V("RDTAU", False, info="Reuse a compatible TAU directory, or calculate it if unavailable.")


def ENERGY(*, emin=..., emax=..., eminev=None, emaxev=None,
           emin_info="The real part of the lowest E-value", emax_info=None,
           eminev_info=None, emaxev_info=None,
           grid=5, ne=32, ime=0.0, ne_min=1, allow_single_point=False,
           allow_grid11=False, single_contour=False, add=()):
    """Define energy meshes and paired bounds.

    emin/emax are absolute defaults in Ry, eminev/emaxev relative defaults
    in eV. If unspecified, the lower bound defaults to -0.2 Ry and
    the upper bound is omitted. Supplying a relative default without an
    absolute default defines both representations with no absolute fallback.
    False omits a pair of bounds; None defines it without an absolute
    default. Use emax="emin" to link both upper bounds to the lower ones.
    Defaults may be callable. Explicit absolute bounds suppress relative
    defaults; explicit relative bounds take precedence. The *_info arguments
    override the corresponding descriptions. grid/ne accept one value or a pair.
    ne_min is an independent task-specific minimum mesh size (normally one).
    Grid-dependent minima are checked separately; allow_single_point permits
    one point on GRID=3 for tasks that do not need its integration weights.
    allow_grid11 enables the combined contour with required NE3, NE5 and E53
    in place of NE. GRID and active NE must each contain one value without
    SPLITSS; with SPLITSS each accepts one value (used twice) or two.
    single_contour disallows SPLITSS. Native SPLITSS
    interprets a zero second count as 200; specify 200 directly here.
    """
    if emin is ...:
        emin = -0.2 if eminev is None else None
    if emax is ...:
        emax = False if emaxev is None else None
    if (emin is False and eminev is not None) or (emax is False and emaxev is not None):
        raise ValueError("An omitted energy bound cannot have a relative default.")

    grids = {
       0:'only real energies -- Gauss integration mesh',
       1:'only real energies -- equidistant path',
       2:'rectangular complex path',
       3:'straight complex path parallel to real axis',
       4:'rectangular complex grid, return to real axis on log scale',
       5:'arc in the complex plain',
       6:'standard X-ray mesh from E_Fermi to 3.5 Ry',
       7:'X-ray mesh',
       8:'arc in the complex plane (logarithim)',
       9:"arc in the complex plane (Akai's scheme)",
      10:'ellipse in the complex plain',
    }
    if allow_grid11:
        grids[11] = "semicircle (5) plus straight line (3)"
    egrid = Keyword(grids, aliases={'REAL': 1, 'RECTANG': 2, 'STRAIGHT': 3, 'RECT-LOG': 4, 'ARC': 5, 'XAS': 6, 'XMOD': 7})
    max_length = 1 if single_contour else 2
    count = V("NE", SetOf(Integer(min=ne_min), min_length=1, max_length=max_length), ne,
              is_required=True, info="Number of points in energy-mesh")
    counts = switch(_combined_energy_grid, values={
        False: count,
        True: [
            V("NE3", Integer(min=2), is_required=True,
              info="Number of points on the straight part of GRID=11."),
            V("NE5", Integer(min=1), is_required=True,
              info="Number of Gauss-Legendre points on the semicircle of GRID=11."),
            V("E53", float, is_required=True,
              info="Absolute real energy (Ry) joining the semicircle and the straight path. Keep it between EMIN and EMAX (the evolving Fermi energy in SCF)."),
        ],
    }) if allow_grid11 else (count,)
    vals = [
        V(
            "GRID",
            SetOf(egrid, min_length=1, max_length=max_length),
            grid,
            is_required=True,
            info="Type of the grid for the energy-mesh",
        ),
        *counts,
        V("ImE", energy, ime),
        V("SPLITSS", flag, False, fixed_value=False if single_contour else None,
          info="Evaluate single-site contributions on a separate energy contour. GRID and NE each accept one value (used twice) or two values.",
          description="Forced to true, if TASK=COMPTON or CONTROL.FSOHFF")
    ]

    if emin is not False:
        vals += energy_bound("EMIN", emin, eminev, emin_info, eminev_info)
    if emax == "emin":
        if emin is False or emaxev is not None:
            raise ValueError("Linked upper bounds require lower bounds and no independent relative default.")
        vals += [
            V(
                "EMAX",
                float,
                _sections_energy_emax_from_emin_default_value,
                info=emax_info or "The same value as EMIN",
                is_hidden=True,
                is_optional=True,
            ),
            V(
                "EMAXEV",
                float,
                _sections_energy_emaxev_from_eminev_default_value,
                info=emaxev_info or "The same value as EMINEV",
                is_hidden=True,
                is_optional=True,
            ),
        ]
    elif emax is not False:
        if emax_info is None:
            emax_info = ("Upper energy in Ry; if omitted, native default is the Fermi energy."
                         if emax is None and emaxev is None else "The real part of the highest E-value")
        vals += energy_bound("EMAX", emax, emaxev, emax_info, emaxev_info)
    vals += add
    return Section("ENERGY", vals, validators=(_validate_energy_reference,
                          partial(_validate_energy_contours, single_contour=single_contour),
                          partial(_validate_energy_mesh, allow_single_point=allow_single_point)))


class XCValueDefinition(V):
    def enrich(self, option):
        super().enrich(option)
        _sections_xc_enrich(option)


def xc(*args, **kwargs):
    xc = XCValueDefinition(*args, **kwargs)
    for k, v in xc.type.choices.items():
        info = _SECTIONS_XC_INFO[k]
        xc.type.choices[k] = v + f" (type: {info[0]}, libxc equivalent: {info[1] or '-'})"
    return xc


def SCF(*, phagen=False):
    """Create SCF options; PHAGEN retains its less restricted input schema."""
    algorithms = {
        "BROYDEN2": "Broyden's second method",
        "TCHEBY": "Tchebychev mixing",
        "ANDERSON": "Anderson mixing",
    }
    if phagen:
        algorithms["PULAY"] = "Anderson-Pulay mixing"
    return Section(
        "SCF",
        [
            V("NITER", int if phagen else Integer(min=1), 200, info="Maximal number of iterations of the SCF cycle"),
            V("MIX", 0.2, info="Mixing parameter"),
            V("MIXOP", float, is_required=False,
              info="Orbital-polarization mixing; omitted native value is initialized before reading MIX and is not necessarily the user-supplied MIX."),
            xc(
                "VXC",
                DefKeyword(
                    {
                        "VWN": "Vosko, Wilk, Nusair",
                        "MJW": "Janak, Williams, Moruzzigit g",
                        "VBH": "von Barth, Hedin",
                        "PBE": "Perdew, Burke, Ernzendorfer GGA",
                        "PW92": "Perdew Wang",
                        "EV-GGA": "Engel and Vosko GGA",
                        "BJ": "Becke-Johnson",
                        "MBJ": "modified Becke-Johnson",
                    }
                ),
                info="parametrisation of the exchange-correlation potential",
            ),
            V("ALG", DefKeyword(algorithms) if phagen else Keyword(algorithms), "BROYDEN2",
              info="Mixing algorithm"),
            V("EFGUESS", float, is_required=False,
              info="Initial Fermi-energy guess in Ry; skips the initial search when building a starting potential, not all later EF updates."),
            V("TOL", 0.00001, info="Tolerance threshold for the mixing algorithm"),
            V("ISTBRY", int if phagen else Integer(min=1), 1, info="Start Broyden after ISTBRY iterations"),
            V("FULLPOT", False, info="Non-spherical callculation (full-potential) instead of ASA"),
            V("ITDEPT", int if phagen else Integer(min=3, max=40), 40,
              info="Broyden/Anderson history depth; native resets values below 3 to 40 and caps values above 40."),
            V("QION", SetOf(float), is_required=False, info="Guess for the ionic charges Qt for atomic types"),
            V("QIONSCL", float, is_required=False, info="Guess for the ionic charges Qt for atomic types"),
            V("MSPIN", SetOf(float), is_required=False, info="Guess for the magnetic moment μ_{spin,t} for atomic types"),
            V(
                "USEVMATT",
                False,
                info="Set up the starting potential using the original Mattheiss"
                "construction for the potential V instead of the charge density",
            ),
        ],
    )
"""The definition of the SCF section of the task input file """

def STRCONST():
    return Section(
        "STRCONST",
        [
            V("ETA", float, is_optional=True, info="Ewald parameter"),
            V("RMAX", float, is_optional=True, info="Convergency radius in real space"),
            V("GMAX", float, is_optional=True, info="Convergency radius in reciprocal space"),
        ],
        is_expert=True,
        is_optional=True,
        info="The calculation of the ~k-dependent KKR structure constant matrix G(~k, E) is controlled by "
        "three convergence parameters. ETA determines the relative weight of the real and reciprocal "
        "space lattice sums, that are determined by the convergence radii RMAX and GMAX, respectively. "
        "These convergence parameters have to be optimised anew if the lattice structure, the "
        "lattice parameter or the energy or ~k-range used is changed. This is done by the program if "
        "no values are applied via the input file. In some cases, in particular if one works at high "
        "energies, it might be necessery to set the convergence by hand. For this purpose one can start "
        "from the values set by kkrgen or kkrscf (see the output file).",
    )
"""The definition of the STRCONST section of the task input file """

def SITES(nl=None):
    return Section(
        "SITES",
        [
            V(
                "NL",
                SetOf(Integer.I), nl,
                is_optional=True,
                info="Angula momentum cutoff (the first discarded l-space)",
                description="The KKR-method is a minimum basis set method. This means that the angular-momentum "
                "expansion can be chosen according to the atomic properties of the atomic types. For transition "
                "metals it is therefore normally sufficient to have a maximum l-value of 2 (NL = 3). "
                "For systems with many atoms per unit cell it is in principle possible to set the l-expansion "
                "according to the atom types on the lattice sites. For US having the NaCl-structure one could "
                "choose NL = 4 for the U-site and NL = 2 for the S-site. At the moment this possibility, that "
                "would save storage and computer time, is not supported by all subroutines. For this reason "
                "a common l-expansion cutoff is used, that is fixed by the highest that occurs. For US "
                "this implies that NL = 4 is used for all sites. Default is 3 for common and 4 for heavy elements.",
            )
        ],
        is_optional=True
    )
"""The definition of the SITES section of the task input file """


def CPA():
    return Section(
        "CPA",
        [
            V("NITER", 20, info="Maximum number of CPA iterations"),
            V("TOL", 0.0001, info="Threshold for stopping CPA-cycle"),
        ],
        is_expert=True,
        is_optional=True,
        info="""For a system with substitutional disorder, the CPA is used. The listed variables control the CPA cycle """,
    )
"""CPA section definition"""


def MODE(default=None, *, warning_condition=None, mode_type=None,
         add=(), is_expert=True, is_optional=True):
    """Create MODE with an optional default, warning and extra options."""
    return Section(
        "MODE",
        [
            V(
                "MODE",
                mode_type if mode_type is not None else Keyword(
                    {
                        "NREL": "work in the nonrelativistic mode",
                        "SREL": "work in the scalar-relativistic mode",
                        "SP-SREL": "work in the spin-polarized scalar-relativistic mode",
                    },
                    aliases={"FREL": None},
                ),
                default,
                is_required=False,
                warning_condition=warning_condition,
                name_in_grammar=False,
                info="Using this option you can switch on the spin polarization and relativistic mode. If it"
                "s not set (or set to "
                "FREL"
                "), the "
                "full"
                " relativity mode is used.",
            ),
            V(
                "LLOYD",
                False,
                info="Use LLoyd formula for scattering operator. It can improve the accuracy of the Fermi energy.",
            ),
            V(
                "MDIR",
                SetOf(float, length=3),
                is_required=False,
                info="Common magnetisation direction vector with x, y and z in Cartesian coordinates. The normalisation is arbitrary.",
                is_repeated="DEFAULTDICT",
                is_always_added=False,
            ),
            V(
                "MALF",
                float,
                is_required=False,
                info="the (first) angle characterizing the orientation  of the magnetic moment direction n.",
                description="If it is not set, angle of MDIR is used",
            ),
            V(
                "MBET",
                float,
                is_required=False,
                info="the (second) angle characterizing the orientation of the magnetic moment direction n.",
                description="If it is not set, angle of MDIR is used",
            ),
            V(
                "MGAM",
                float,
                is_required=False,
                info="the (third) angle characterizing the orientation of the magnetic moment direction n.",
            ),
            V(
                "C",
                1.0,
                info="Scale the speed of light for a given atom type.",
                is_repeated="DEFAULTDICT",
                is_required=False,
                is_always_added=False,
            ),
            V(
                "SOC",
                1.0,
                info="Scale the strength of the spin-orbit coupling for atom type.",
                is_repeated="DEFAULTDICT",
                is_required=False,
                is_always_added=False,
            ),
            V(
                "OP",
                DefKeyword({
                  "NONE": "Use just DFT approach.",
                  "DMFT": "Density mean field theory",
                  "LDA+U": "Hubbard correction",
                  "BROOKS": "Brooks orbital polarization correction",
                  "SIGMA": "Self-energy–based many-body approach",
                }),
                info = "Beyond-DFT methods",
                is_required = False,
                is_always_added = False
            ),
            V(
                "LOPT",
                SetOf(Keyword("d", "f", "n")),
                info = "Correlated orbital manifold (d or f shell) where the Hubbard U correction is applied",
                is_required = False,
                is_always_added = False
            ),
            V(
                "IEREF",
                DefKeyword({
                  0: "EREF = EBAND_LOP/NOS_LOP, e.g. centre of mass for LOP band (Don't work well for f-states)",
                  1: "EREF = resonance energy of the phase shift.",
                  2: "EREF = energy where the single-site DOS shows a maximum for the desired d or f states",
                  -1: "EREF taken from input",
                }),
                info = "How is the reference energy EREF defined for the Hubbard correction?",
                is_required = False,
                is_always_added = False
            ),
            V(
                "EREF",
                0.7,
                info="The default value for the Hubbard correction reference energy, used if IEREF = -1",
                is_required = False,
                is_always_added = False
            ),
            V(
                "UMODE",
                DefKeyword({
                  "ROTI": 'Fully rotational invariant(Lichtenstein et al.)',
                  "DUDA": 'Spherically averaged (Dudarev et al.) (U_eff = U - J)',
                }),
                info="Choice of DFT+U formulation",
                is_required = False,
                is_always_added = False
            ),
            V( "UEFF",
                SetOf(float),
                info="Array of U parameter (on-site Coulomb repulsions) for each atomic type",
                is_required = False,
                is_always_added = False
            ),
            V( "JEFF",
                SetOf(float),
                info="Array of J parameter (Hund’s exchange interaction) for each atomic type",
                is_required = False,
                is_always_added = False
            ),
            *add,
        ],
        is_expert=is_expert,
        is_optional=is_optional,
        info="This section contains options that describe, how to consider relativity and/or spin. If the MODE is not specified otherwise the programs of the SPRKKR-package "
        "assume that a magnetic system should be treated in a fully relativistic way. By setting the parameter SP-SREL a slightly faster scalar relativistic calculation "
        "can be done instead for a magnetic system.",
    )
"""MODE Section definition"""

def SPEC():
    return Section(
        "SPEC",
        [V("FEGFINAL", flag, is_required=False)],
        is_expert=True,
        is_optional=True,
        info="Sets the final state as a free electron gas final state. By default it is TRLEED final state which is time reverse low energy electron diffraction final state.",
    )


def TASK(task, add=()):
    """Create the definition of the TASK section of the task input file.

    Parameters
    ----------
    TASK: string
      the default value for the TASK parameter of the resulting section

    Return
    ------
    TASK: InputSectionDefinition
    """
    if isinstance(task, str):
        task = DefKeyword(task)

    return Section("TASK", [
      V(
        "TASK", task, name_in_grammar=False
      ),
      V(
        "HFF",
        False,
        info=(
            "Enable the hyperfine-field calculation. "
            "It is disabled by default for SCF calculations. "
            "This option takes precedence over CONTROL.NOHFF."
        ),
      ),
    ] + list(add))


__all__ = ["CONTROL", "TAU", "ENERGY", "SCF", "SITES", "TASK", "STRCONST", "CPA", "MODE"]
