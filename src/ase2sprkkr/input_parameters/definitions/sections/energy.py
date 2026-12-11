"""ENERGY section, energy bounds and mesh validation."""
from functools import partial

import numpy as np

from ....common.dangerous_values import DangerousValue
from ....common.grammar_types import SetOf, energy, Integer, Keyword
from ....common.warnings import DataValidityError, DataValidityWarning, only_complete
from ...input_parameters_definitions import InputValueDefinition as V, InputSectionDefinition as Section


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


def _validate_single_site_contour(section, why):
    if why not in ('setup', 'save') or not section._parent.uses_separate_single_site_contour():
        return
    for name in ("GRID", "NE"):
        values = section[name](unpack=False)
        if not isinstance(values, DangerousValue) and (values is None or len(values) < 2):
            yield DataValidityError(
                f"ENERGY.{name} requires a second value for the separate single-site contour.",
                path=("ENERGY", name, 1),
            )


def _emax_from_emin(option):
    return option._parent.EMIN()


def _emaxev_from_eminev(option):
    return option._parent.EMINEV()


@only_complete
def validate_dos_energy(p):
    """Validate the shared DOS/TDOBS energy-grid requirements."""
    for grid, ne in zip(p.ENERGY.GRID(), p.ENERGY.NE()):
        if grid in ("2", "3") and ne < 2:
            yield DataValidityError("DOS GRID=2/3 requires at least two energy points.")
    if not np.isfinite(p.ENERGY.ImE()) or p.ENERGY.ImE() < 0:
        yield DataValidityError("DOS ImE must be finite and nonnegative.")
    if "3" in p.ENERGY.GRID() and p.ENERGY.ImE() == 0:
        yield DataValidityWarning("DOS ImE=0 puts GRID=3 on the real axis; check poles and convergence.")
    for name in ("EMIN", "EMAX", "EMINEV", "EMAXEV"):
        value = p.ENERGY[name]()
        if value is not None and not np.isfinite(value):
            yield DataValidityError(f"DOS {name} must be finite.")

def _energy_default(value, option):
    """Evaluate a task-supplied default, which may depend on the current mode."""
    return value(option) if callable(value) else value

def _energy_absolute_default(value, option):
    #Suppress an absolute fallback when the relative representation is active."""
    return None if option._parent[option.name + 'EV']() is not None else _energy_default(value, option)


def _energy_relative_default(value, option):
    #Suppress a relative fallback when an absolute value was explicitly set.
    #Check storage with is_set(), not the absolute getter: that getter already
    #depends on this relative value, and calling it would recurse.
    return None if option._parent[option.name[:-2]].is_set() else _energy_default(value, option)


def _bound_default(callback, value, other_name):
    out = partial(callback, value)
    description = value.__doc__ if callable(value) else None if value is None else str(value)
    out.__doc__ = f"{description} (if {other_name} isn't set)" if description is not None else None
    return out


def energy_bound(name, absolute_default, relative_default, info, relative_info=None):
    """Define a paired absolute/relative bound with task-specific defaults.

    Either default may be a top-level callable accepting its Option. Shared
    precedence and validation are independent of the task's numerical values.
    Both absolute bounds are optional in the native input: when omitted,
    SPRKKR uses its task-specific or Fermi-energy fallback.
    """
    absolute = V(name, float, _bound_default(_energy_absolute_default, absolute_default, name + '_EV'), info=info,
                 is_optional=True)
    relative = V(name + 'EV', float, _bound_default(_energy_relative_default, relative_default, name),
                 info=relative_info or f'{name}, given in eV with respect to the Fermi level', is_optional=True)
    return [absolute, relative]


def ENERGY(*, emin=..., emax=..., eminev=None, emaxev=None,
           emin_info="The real part of the lowest E-value", emax_info=None,
           eminev_info=None, emaxev_info=None,
           grid=5, ne=32, ime=0.0, ne_min=1, add=()):
    """Define energy meshes and paired bounds.

    emin/emax are absolute defaults in Ry, eminev/emaxev relative defaults
    in eV. If unspecified, the lower bound defaults to -0.2 Ry and
    the upper bound is omitted. Supplying a relative default without an
    absolute default defines both representations with no absolute fallback.
    False omits a pair of bounds; None defines it without an absolute
    default. Use emax="emin" to link both upper bounds to the lower ones.
    Defaults may be callable. Explicit absolute bounds suppress relative
    defaults; explicit relative bounds take precedence. The ``*_info`` arguments
    override the corresponding descriptions. grid/ne accept one value or a pair.
    ne_min is the minimum explicit mesh size (normally one). Native SPLITSS
    interprets a zero second count as 200; specify 200 directly here.
    """
    if emin is ...:
        emin = -0.2 if eminev is None else None
    if emax is ...:
        emax = False if emaxev is None else None
    if (emin is False and eminev is not None) or (emax is False and emaxev is not None):
        raise ValueError("An omitted energy bound cannot have a relative default.")

    egrid = Keyword({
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
      11:'semi circle (5) plus straight line (3)',
      }, aliases={'REAL': 1, 'RECTANG': 2, 'STRAIGHT': 3, 'RECT-LOG': 4, 'ARC': 5, 'XAS': 6, 'XMOD': 7})
    vals = [
        V(
            "GRID",
            SetOf(egrid, min_length=1, max_length=2),
            grid,
            is_required=True,
            info="Type of the grid for the energy-mesh",
        ),
        V("NE", SetOf(Integer(min=ne_min), min_length=1, max_length=2), ne, is_required=True, info="Number of points in energy-mesh"),
        V("ImE", energy, ime),
        V("SPLITSS", False, info="Evaluate single-site contributions on a separate energy contour. GRID and NE must each contain two values.", description="Forced to true, if TASK=COMPTON or CONTROL.FSOHFF")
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
                _emax_from_emin,
                info=emax_info or "The same value as EMIN",
                is_hidden=True,
                is_optional=True,
            ),
            V(
                "EMAXEV",
                float,
                _emaxev_from_eminev,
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
    return Section("ENERGY", vals, validators=(_validate_energy_reference, _validate_single_site_contour))
