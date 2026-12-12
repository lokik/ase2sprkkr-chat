"""ENERGY section, energy bounds and mesh validation."""
from functools import partial

from ....common.configuration_definitions import switch
from ....common.configuration_expressions import Equal, First, If, In, IsSet, Or, Value
from ....common.grammar_types import SetOf, Energy, Integer, Keyword, flag
from ....common.warnings import DataValidityError, DataValidityWarning, only_complete
from ...input_parameters_definitions import InputValueDefinition as V, InputSectionDefinition as Section


RUNELOOP = Or(Value("CONTROL.RUNELOOP", default=False), In("CONTROL.TEST", (2, 3)))
RUNELOOP_OR_RDTAU = Or(RUNELOOP, Value("CONTROL.RDTAU", default=False))


def ENERGY(*, emin=..., emax=..., eminev=None, emaxev=None,
           grid=..., ne=32, ime=0.0, splitss=False,
           fixed_ne=None, fixed_splitss=None, fixed_ime=None,
           allowed_grids=range(11), ne_min=1, ne_max=None, ime_min=None,
           allow_single_point=False, single_contour=False,
           paired_relative_bounds=True, initializes_contour=True,
           emin_info="The real part of the lowest E-value", emax_info=None,
           eminev_info=None, emaxev_info=None, add=()):
    """Define the ENERGY section for a task.

    Parameters
    ----------
    emin, emax : float, callable, None or False, optional
        Default absolute bounds in Ry. None leaves the default unset;
        False omits the corresponding absolute/relative pair.
        If unspecified, emin defaults to -0.2 and emax is omitted,
        unless the corresponding relative default is supplied.
    eminev, emaxev : float or callable, optional
        Default bounds relative to the Fermi level, in eV.
        Callables for either representation receive the bound option.
    emin_info, emax_info, eminev_info, emaxev_info : str, optional
        Custom descriptions of the corresponding bounds.
    paired_relative_bounds : bool, optional
        Require both relative bounds or neither.
    grid, ne : int, sequence of int or callable, optional
        Default grid type and number of energy points.
    ime : float or callable, optional
        Default imaginary energy in Ry.
        Callables for grid, ne and ime receive the corresponding option.
    splitss : bool, optional
        Default of SPLITSS (normally False).
    fixed_ne : int or sequence of int, optional
        Fixed number of energy points, overriding ne.
    fixed_splitss : bool, optional
        Fixed SPLITSS value, overriding splitss.
    fixed_ime : float, optional
        Fixed imaginary energy in Ry, overriding ime.
    ime_min : float, optional
        Minimum imaginary energy, in Ry.
    ne_min, ne_max : int, optional
        Task-specific limits on the number of points in each contour.
    allowed_grids : int or iterable of int, optional
        An integer fixes GRID to a single value; omit grid in this case.
        An iterable restricts the available grid types without fixing GRID.
        When grid is omitted, use the sole allowed type, or the usual default
        of 5 for multiple types if allowed. Otherwise specify grid explicitly.
        Explicit grid=None leaves the default unset.
        The default choices are 0 through 10; GRID=11 uses NE3, NE5 and E53
        instead of NE.
    allow_single_point : bool, optional
        Permit NE=1 on GRID=3, where the integration weight is zero.
    single_contour : bool, optional
        Allow exactly one GRID and NE value and disallow SPLITSS.
    initializes_contour : bool or callable, optional
        Whether SPR-KKR initializes the contour when no reusable TAU is
        available. Used to validate split grids. A callable receives the
        input parameters. Shared predicates are RUNELOOP and RUNELOOP_OR_RDTAU.
    add : iterable of definitions, optional
        Additional section members.

    Notes
    -----
    An explicit absolute bound suppresses its relative default. An effective
    relative bound suppresses its absolute default.

    With SPLITSS, GRID and NE may each contain one value (reused for both
    contours) or two. Specify a second count of 200 rather than the native
    shorthand of zero.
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
       5:'arc in the complex plane',
       6:'standard X-ray mesh from E_Fermi to 3.5 Ry',
       7:'X-ray mesh',
       8:'arc in the complex plane (logarithmic)',
       9:"arc in the complex plane (Akai's scheme)",
      10:'ellipse in the complex plane',
      11:"semicircle (5) plus straight line (3)",
    }
    fixed_grid = None
    if isinstance(allowed_grids, int):
        if grid is not ...:
            raise ValueError("Omit grid when allowed_grids fixes GRID.")
        fixed_grid = [str(allowed_grids)]
        grid = allowed_grids
        allowed_grids = (allowed_grids,)
    allowed_grids = tuple(allowed_grids)
    if grid is ...:
        if len(allowed_grids) == 1:
            grid = allowed_grids[0]
        elif 5 in allowed_grids:
            grid = 5
        else:
            raise ValueError("Specify grid (or grid=None) when the standard default 5 is not allowed.")
    grids = {key: grids[key] for key in allowed_grids}
    aliases = {'REAL': 1, 'RECTANG': 2, 'STRAIGHT': 3, 'RECT-LOG': 4, 'ARC': 5, 'XAS': 6, 'XMOD': 7}
    egrid = Keyword(grids, aliases={key: str(value) for key, value in aliases.items() if value in grids})
    max_length = 1 if single_contour else 2

    def members():
        if emin is not False:
            yield from _energy_bound("EMIN", emin, eminev, emin_info, eminev_info)
        if emax is not False:
            yield from _energy_bound("EMAX", emax, emaxev, emax_info or (
                "Upper energy in Ry; if omitted, native default is the Fermi energy."
                if emax is None and emaxev is None else "The real part of the highest E-value"
            ), emaxev_info)

        yield V("SPLITSS", flag, splitss, fixed_value=fixed_splitss,
                info="Evaluate single-site contributions on a separate energy contour. GRID and NE each accept one value (used twice) or two values.",
                description="Forced to true, if TASK=COMPTON or CONTROL.FSOHFF")

        yield V("GRID", SetOf(egrid, min_length=1, max_length=max_length), grid,
                fixed_value=fixed_grid, is_required=True, info="Type of the grid for the energy-mesh")

        NE = V("NE", SetOf(Integer(min=ne_min, max=ne_max), min_length=1, max_length=max_length),
               ne, fixed_value=fixed_ne, is_required=True, info="Number of points in energy-mesh")
        if 11 in grids:
            yield from switch(Equal(First("ENERGY.GRID"), "11"), {
                False: NE,
                True: [
                    V("NE3", Integer(min=2), is_required=True,
                      info="Number of points on the straight part of GRID=11."),
                    V("NE5", Integer(min=1), is_required=True,
                      info="Number of Gauss-Legendre points on the semicircle of GRID=11."),
                    V("E53", float, is_required=True,
                      info="Absolute real energy (Ry) joining the semicircle and the straight path. Keep it between EMIN and EMAX (the evolving Fermi energy in SCF)."),
                ],
            })
        else:
            yield NE

        yield V("ImE", Energy(min=ime_min), ime, fixed_value=fixed_ime)
        yield from add

    validators = []
    if paired_relative_bounds:
        validators.append(_validate_energy_reference)
    validators.append(partial(_validate_energy_mesh, allow_single_point=allow_single_point,
                              single_contour=single_contour, initializes_contour=initializes_contour))
    return Section("ENERGY", members(), validators=validators)


def _energy_bound(name, absolute_default, relative_default, info, relative_info=None):
    """Define a paired absolute/relative bound with task-specific defaults.

    Either default may be a top-level callable accepting its Option. Shared
    precedence and validation are independent of the task's numerical values.
    Both absolute bounds are optional in the native input: when omitted,
    SPRKKR uses its task-specific or Fermi-energy fallback.
    """
    if absolute_default is not None:
        absolute_default = If(IsSet(f"ENERGY.{name}EV", allow_dangerous=True), None, absolute_default)
    if relative_default is not None:
        relative_default = If(IsSet(f"ENERGY.{name}", explicit=True, allow_dangerous=True), None, relative_default)
    return [
        V(name, float, absolute_default, info=info, is_optional=True),
        V(name + 'EV', float, relative_default,
          info=relative_info or f'{name}, given in eV with respect to the Fermi level', is_optional=True),
    ]


@only_complete
def validate_dos_energy(parameters):
    """Validate the shared DOS/TDOBS energy-grid requirements."""
    if "3" in parameters.ENERGY.GRID() and parameters.ENERGY.ImE() == 0:
        yield DataValidityWarning("DOS ImE=0 puts GRID=3 on the real axis; check poles and convergence.")


@only_complete
def _validate_energy_reference(section):
    """Reject energy references silently ignored by INIT_MOD_ENERGY."""
    if section._parent.get("TASK.INPVER", unknown=None, default=None) == 0:
        return
    if sum(name in section and section[name]() is not None
           for name in ("EMINEV", "EMAXEV")) == 1:
        return DataValidityError(
            'ENERGY.EMINEV and ENERGY.EMAXEV must be supplied together. '
            'Use absolute energy for tasks without an upper relative bound.',
            path=('ENERGY', 'EMIN'),
        )


def _validate_energy_mesh(section, why, *, allow_single_point=False,
                          single_contour=False, initializes_contour=True):
    """Validate the structure and minimum sizes of native energy contours."""
    if why == "set":
        return
    grids = section.GRID(allow_dangerous=False)
    if grids is None or not len(grids):
        return
    split = section._parent.splitss_requested()
    if "11" in grids:
        if split or len(grids) != 1:
            yield DataValidityError("GRID=11 requires a single energy contour without SPLITSS.",
                                    path=("ENERGY", "GRID"))
        else:
            yield from _validate_e53(section)
        return

    if split and single_contour:
        yield DataValidityError("This task requires a single energy contour without SPLITSS.",
                                path=("ENERGY", "GRID"))
        return

    counts = section.NE(allow_dangerous=False)
    if counts is None or not len(counts):
        return

    if split and grids[0] != "5" and grids[-1] != "3":
        if callable(initializes_contour):
            initializes_contour = initializes_contour(section._parent)
        if initializes_contour:
            yield DataValidityError(
                "SPLITSS requires GRID=5 for the first contour or GRID=3 for the second.",
                path=("ENERGY", "GRID"),
            )
    elif not split and not single_contour and why in ("setup", "save"):
        for name, values in (("GRID", grids), ("NE", counts)):
            if len(values) != 1:
                yield DataValidityError(f"ENERGY.{name} requires exactly one value without SPLITSS.",
                                        path=("ENERGY", name))
    # GRID=3 has zero integration weights for NE=1, but is valid for point tasks.
    minimum = {"2": 4, "3": 1 if allow_single_point else 2, "4": 4,
               "6": 4, "9": 3, "10": 12}
    # Native SPLITSS repeats the last supplied value in either array.
    indices = [(0, 0)]
    if split and (len(grids) > 1 or len(counts) > 1):
        indices.append((len(grids) - 1, len(counts) - 1))
    for grid_index, index in indices:
        grid = grids[grid_index]
        required = minimum.get(grid, 1)
        if counts[index] < required:
            yield DataValidityError(
                f"GRID={grid} requires NE>={required} "
                f"(ENERGY.GRID[{grid_index}], ENERGY.NE[{index}]).",
                path=("ENERGY", "NE", index),
            )


def _validate_e53(section):
    """Compare E53 only with known absolute bounds."""
    e53 = section.E53(allow_dangerous=False)
    if e53 is None:
        return

    def absolute_bound(name):
        relative = name + "EV"
        if name in section and (relative not in section or section[relative]() is None):
            return section[name](allow_dangerous=False)

    emin, emax = absolute_bound("EMIN"), absolute_bound("EMAX")
    if (emin is not None and not emin < e53) or (emax is not None and not e53 < emax):
        yield DataValidityError("GRID=11 requires EMIN < E53 < EMAX for known absolute bounds.",
                                path=("ENERGY", "E53"))
