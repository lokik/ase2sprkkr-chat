"""Shared energy defaults must keep task values, precedence, and copy semantics."""
from io import StringIO

import pytest
from ase2sprkkr.common.configuration_expressions import Equal, First
from ase2sprkkr.input_parameters.definitions.sections.energy import conditional_energy_parameters

from ase2sprkkr.input_parameters.input_parameters import InputParameters
from ase2sprkkr.input_parameters.definitions.sections import ENERGY, TASK, TAU
from ase2sprkkr.input_parameters.input_parameters_definitions import InputParametersDefinition
from ase2sprkkr.common.warnings import DataValidityError, DataValidityWarning


@pytest.mark.parametrize("native, defaults", [(False, (-6., 4.)), (True, (-8., 5.))])
def test_energy_reference_precedence(native, defaults):
    if native:
        p = InputParameters.create("arpes")
        p.CONTROL.POTFIL = "Fe.pot"
        p.validate("save")
    else:
        definition = InputParametersDefinition('energy-test', [
            TASK('DOS'), ENERGY(emin=.1, eminev=-6., emax=.7, emaxev=4.)])
        p = definition.create_object()

    assert (p.ENERGY.EMINEV(), p.ENERGY.EMAXEV()) == defaults
    assert p.ENERGY.EMIN() is None
    if native:
        p.ENERGY.EMIN = .2
        with pytest.raises(DataValidityError, match="must be supplied together"):
            p.validate("save")

    absolute = {"EMIN": .2, "EMAX": .8}
    p.ENERGY.set(absolute)
    if native:
        source = p.to_string(validate=True)
        assert "EMINEV=" not in source and "EMAXEV=" not in source
        restored = InputParameters.create("arpes")
        restored.read_from_file(StringIO(source))
        assert (restored.ENERGY.EMIN(), restored.ENERGY.EMAX()) == (.2, .8)
    energy = p.ENERGY
    assert (energy.EMINEV(), energy.EMAXEV()) == (None, None)
    energy.set({"EMIN": None, "EMAX": None})
    assert (energy.EMINEV(), energy.EMAXEV()) == defaults

    energy.set({**absolute, "EMINEV": -3., "EMAXEV": 2.})
    assert (energy.EMINEV(), energy.EMAXEV()) == (-3., 2.)
    with pytest.warns(DataValidityWarning, match="relative energy bounds are present") as warnings:
        p.validate("save") if native else energy.validate("setup")
    assert warnings[0].message.paths == (("ENERGY", "EMIN"), ("ENERGY", "EMAX"))
    energy.EMAX.clear()
    with pytest.warns(DataValidityWarning, match="relative energy bounds are present") as warnings:
        energy.validate("setup")
    assert warnings[0].message.paths == (("ENERGY", "EMIN"),)
    energy.set({"EMIN": None, "EMAX": None, "EMINEV": None, "EMAXEV": None})
    assert (energy.EMINEV(), energy.EMAXEV()) == defaults


@pytest.mark.parametrize("task", ("DOS", "XAS", "WFPLOT"))
def test_absolute_energy_bounds_are_optional_in_parsed_input(task):
    p = InputParameters.create(task)
    p.CONTROL.POTFIL = "Fe.pot"
    original = p.to_string()
    omitted = ("EMAX=",) if task == "WFPLOT" else ("EMIN=", "EMAX=")
    lines = original.splitlines()
    missing_bounds = "\n".join(
        line for line in lines if not line.strip().startswith(omitted)
    ) + "\n"
    if task != "WFPLOT":
        assert missing_bounds != original
    restored = p._definition.read_from_string(missing_bounds)

    # Omitting a keyword must not change the Python task defaults or their
    # serialization policy; SPRKKR's native omitted-value behavior is separate.
    for name in ("EMIN", "EMAX"):
        assert restored.ENERGY[name]() == p.ENERGY[name]()
    if task == "WFPLOT":
        assert restored.ENERGY["EMAX"]() == restored.ENERGY.EMIN()
        restored.ENERGY.EMINEV = -3.0
        assert restored.ENERGY["EMAX"]() is None
        assert restored.ENERGY["EMAXEV"]() == -3.0
        restored.ENERGY.validate("setup")
    else:
        assert restored.to_string() == original
    if task == "DOS":
        p.ENERGY.EMINEV = -3.0
        assert p.ENERGY.EMIN() is None
        with pytest.raises(DataValidityError, match="must be supplied together") as error:
            p.validate("setup")
        assert error.value.paths == (("ENERGY", "EMINEV"), ("ENERGY", "EMAXEV"))
        p.ENERGY.EMINEV.clear()
        assert p.ENERGY.EMIN() == -.2


@pytest.mark.parametrize("relative", [None, 5.0])
def test_energy_bound_presence(relative):
    definition = InputParametersDefinition('energy-test', [
        TASK('DOS'), ENERGY(emin=False, emax=None, emaxev=relative)])
    energy = definition.create_object().ENERGY
    assert "EMIN" not in energy and "EMINEV" not in energy
    assert "EMAX" in energy and "EMAXEV" in energy
    assert energy.EMAX() is None and energy.EMAXEV() == relative


def test_relative_defaults_without_absolute_fallback():
    energy = InputParametersDefinition('energy-test', [
        TASK('DOS'), ENERGY(eminev=lambda option: None, emaxev=lambda option: None)
    ]).create_object().ENERGY
    assert energy.EMIN() is None and energy.EMAX() is None


def test_tau_definitions_are_independent():
    first = TAU(bzint="POINTS")
    first["BZINT"].default_value = "cluster"
    second = TAU(bzint="POINTS")
    assert first["BZINT"].default_value == "CLUSTER"
    assert second["BZINT"].default_value == "POINTS"

@pytest.mark.parametrize("grid, minimum", [(2, 4), (3, 2), (4, 4), (6, 4), (9, 3), (10, 12)])
def test_energy_grid_minimum(grid, minimum):
    p = InputParametersDefinition('energy-test', [
        TASK('DOS'), ENERGY(grid=grid, ne=minimum)]).create_object()
    p.ENERGY.validate("setup")
    p.ENERGY.NE.set(minimum - 1)
    with pytest.raises(DataValidityError, match=f"GRID={grid} requires NE>={minimum}"):
        p.ENERGY.validate("setup")


@pytest.mark.parametrize("task", ["WFPLOT", "T1", "BSFKK"])
def test_single_energy_point_exception(task):
    p = InputParameters.create(task)
    p.ENERGY.GRID.set(3)
    p.ENERGY.NE.set(1)
    p.ENERGY.validate("setup")


@pytest.mark.parametrize("grid,ne,index", [([5, 3], [20, 1], 1),
                                               ([5, 3], [1], 0), ([3], [20, 1], 1)])
def test_energy_mesh_minimum_applies_to_second_contour(grid, ne, index):
    e = InputParameters.create("SCF").ENERGY
    e.set(GRID=grid, NE=ne, SPLITSS=True)
    with pytest.raises(DataValidityError, match="GRID=3 requires NE>=2") as exc:
        e.validate("setup")
    assert exc.value.paths == (("ENERGY", "NE", index),)
    assert f"ENERGY.GRID[{min(1, len(grid) - 1)}]" in str(exc.value)
    assert f"ENERGY.NE[{index}]" in str(exc.value)
    e.NE.set(20)
    e.validate("setup")


@pytest.mark.parametrize("grid,ne,valid", [
    (5, [30, 50], True), (3, 30, True),
    ([5, 8], 30, True), ([8, 3], 30, True), (8, 30, False), ([8, 5], 30, False),
])
def test_split_energy_grid_combination(grid, ne, valid):
    e = InputParameters.create("SCF").ENERGY
    e.set(GRID=grid, NE=ne, SPLITSS=True)
    if valid:
        e.validate("setup")
    else:
        with pytest.raises(DataValidityError, match="SPLITSS requires GRID=5"):
            e.validate("setup")


@pytest.mark.parametrize("task,control,invalid", [
    ("DOS", {"RDTAU": True}, True),
    ("MECHECK", {"RDTAU": True}, False),
    ("MECHECK", {"TEST": 2}, True),
])
def test_split_grid_diagnostic_depends_on_initialization(task, control, invalid):
    p = InputParameters.create(task)
    p.CONTROL.set(control, unknown="add")
    e = p.ENERGY
    e.set(GRID=8, NE=30, SPLITSS=True)
    if invalid:
        with pytest.raises(DataValidityError, match="SPLITSS requires GRID=5"):
            e.validate("setup")
    else:
        assert not e.validate("setup", report_invalid="ignore")


def test_split_disabled_for_single_site_diagnostics():
    p = InputParameters.create("SOCPAR")
    e = p.ENERGY
    with pytest.raises((DataValidityError, ValueError)):
        e.SPLITSS.set(True)
    assert not e.SPLITSS()
    p.CONTROL.FSOHFF = True
    with pytest.raises(DataValidityError, match="requires a single energy contour"):
        e.validate("setup")


@pytest.mark.parametrize("task, bounds", [
    ("POSANIPREP", {"EMIN": -.1}),
    ("POSANITAU", {"EMIN": -.1, "EMAX": .1}),
])
def test_positron_requires_absolute_energy_bounds(task, bounds):
    p = InputParameters.create(task)
    p.CONTROL.POTFIL = "Fe.pot"
    e = p.ENERGY
    for name, value in bounds.items():
        with pytest.raises(DataValidityError, match=name):
            p.validate("save")
        e[name].set(value)
    p.validate("save")


def test_split_energy_control_flags():
    p = InputParameters.create("SCF")
    assert "SPLITSS" not in p.CONTROL
    p.CONTROL.FSOHFF = True
    p.ENERGY.set(GRID=[5, 3], NE=30)
    p.ENERGY.validate("setup")


def test_combined_energy_grid_roundtrip():
    p = InputParameters.create("SCF")
    p.CONTROL.POTFIL = "Fe.pot"
    e = p.ENERGY
    e.set(GRID=11, NE3=12, NE5=20, E53=.4)
    e.validate("setup")
    source = p.to_string()
    assert "NE3=12" in source and "NE5=20" in source and "E53=" in source
    assert "NE=" not in source
    restored = p._definition.read_from_string(source)
    assert (restored.ENERGY.NE3(), restored.ENERGY.NE5(), restored.ENERGY.E53()) == (12, 20, pytest.approx(.4))
    e.GRID.set(5)
    e.NE.set(44)
    e.GRID.set(11)
    assert e.NE3() == 12 and e.NE5() == 20
    e.GRID.set(5)
    assert e.NE().tolist() == [44]


@pytest.mark.parametrize("name", ["NE3", "NE5", "E53"])
def test_combined_energy_grid_requires_all_parameters(name):
    e = InputParameters.create("SCF").ENERGY
    e.set(GRID=11, NE3=12, NE5=20, E53=.4)
    e[name].clear()
    with pytest.raises(DataValidityError, match=name):
        e.validate("setup")


@pytest.mark.parametrize("name,value", [("NE3", 1), ("NE5", 0)])
def test_combined_energy_grid_minimum(name, value):
    e = InputParameters.create("SCF").ENERGY
    e.GRID.set(11)
    with pytest.raises(DataValidityError):
        e[name].set(value)


@pytest.mark.parametrize("grid,split", [(11, "ENERGY.SPLITSS"), (11, "CONTROL.FSOHFF"),
                                         ([11, 5], None), ([5, 11], "ENERGY.SPLITSS")])
def test_combined_energy_grid_cannot_be_split(grid, split):
    p = InputParameters.create("SCF")
    e = p.ENERGY
    e.GRID.set(grid)
    if split:
        p.set({split: True})
    if e["NE3"].is_allowed():
        e.set(NE3=12, NE5=20, E53=.4)
    errors = e.validate("setup", report_invalid="ignore")
    assert any("GRID=11 requires a single energy contour" in str(err) for err in errors)


def test_combined_energy_grid_requires_task_opt_in():
    e = InputParameters.create("DOS").ENERGY
    with pytest.raises(DataValidityError):
        e.GRID.set(11)


@pytest.mark.parametrize("e53", [-.3, .7])
def test_combined_energy_grid_absolute_bounds(e53):
    e = InputParameters.create("JALF").ENERGY
    e.set(GRID=11, NE3=12, NE5=20, EMIN=-.2, EMAX=.6, E53=e53)
    with pytest.raises(DataValidityError, match="EMIN < E53 < EMAX"):
        e.validate("setup")


def test_combined_energy_grid_relative_bounds_are_not_absolute():
    e = InputParameters.create("JALF").ENERGY
    e.set(GRID=11, NE3=12, NE5=20, E53=.4,
          EMIN=.5, EMAX=.6, EMINEV=-5., EMAXEV=0.)
    with pytest.warns(DataValidityWarning, match="relative energy bounds are present"):
        e.validate("setup")


@pytest.mark.parametrize("task", ["ARPES", "BAND"])
def test_spec_energy_mesh(task):
    p = InputParameters.create(task)
    e = p.ENERGY
    if task == "ARPES":
        assert e.GRID().tolist() == ["1"]
        with pytest.raises((DataValidityError, ValueError)):
            e.GRID.set(3)
        p.CONTROL.FSOHFF = True
        with pytest.raises(DataValidityError, match="requires a single energy contour"):
            e.validate("setup")
        p.CONTROL.FSOHFF = False
        with pytest.raises(DataValidityError):
            e.EWORK_EV = -1.
    if "SPEC_PH" in p:
        if task == "BAND":
            p.SPEC_PH.EPHOT = 0.
        else:
            with pytest.raises(DataValidityError):
                p.SPEC_PH.EPHOT = 0.
    if task == "ARPES":
        p.TASK.INPVER = 0
        assert all(not e[name].is_allowed() for name in ("EWORK_EV", "IMV_INI_EV", "IMV_FIN_EV"))
        assert not p.SPEC_PH["EPHOT"].is_allowed()
        assert all(not p.SPEC_EL[name].is_allowed() for name in ("THETA", "PHI", "NT", "NP"))
        e.validate("setup")


@pytest.mark.parametrize("grid,ne", [([5, 3], [30]), ([5], [30, 50])])
def test_unsplit_energy_requires_one_value(grid, ne):
    e = InputParameters.create("SCF").ENERGY
    e.set(GRID=grid, NE=ne)
    with pytest.raises(DataValidityError, match="requires exactly one value without SPLITSS"):
        e.validate("setup")
    e.set(GRID=5, NE=30)
    e.validate("setup")


@pytest.mark.parametrize("name", ["ENERGY.SPLITSS", "CONTROL.FSOHFF"])
def test_single_energy_contour(name):
    p = InputParameters.create("PHAGEN")
    p.set({name: True})
    with pytest.raises(DataValidityError, match="requires a single energy contour"):
        p.ENERGY.validate("setup")


@pytest.mark.parametrize("name,value", [("GRID", [5, 5]), ("NE", [20, 20])])
def test_single_contour_requires_one_value(name, value):
    e = InputParameters.create("PHAGEN").ENERGY
    with pytest.raises(DataValidityError):
        e[name].set(value)


def test_restricted_energy_grid_choices():
    e = InputParametersDefinition("energy-test", [
        TASK("DOS"), ENERGY(grid=3, allowed_grids=(3, 11))]).create_object().ENERGY
    e.GRID.set(["STRAIGHT"])
    assert e.GRID().tolist() == ["3"]
    with pytest.raises(DataValidityError):
        e.GRID.set(5)
    e.set(GRID=11, NE3=12, NE5=20, E53=.1)
    e.validate("setup")


def test_restricted_mode_and_bzint_defaults():
    p = InputParameters.create("CHI")
    p.MODE.MODE.set("FREL")
    assert p.MODE.MODE() == "FREL"
    assert p.MODE.MODE.is_set()
    p.MODE.MODE.clear()
    assert p.MODE.MODE() == "FREL" and not p.MODE.MODE.is_set()
    assert p.TAU.BZINT() == "POINTS"
    p.CONTROL.POTFIL = "Fe.pot"
    source = p.to_string().replace("BZINT=POINTS", "")
    assert p._definition.read_from_string(source).TAU.BZINT() == "POINTS"
    p.TAU.CLUSTER = True
    with pytest.raises(DataValidityError, match="TAU.BZINT"):
        p.TAU.validate("setup")
    p.TAU.BZINT = "POINTS"
    p.TAU.validate("setup")


@pytest.mark.parametrize("task,selector,active,inactive", [
    ("MECHECK", "INITIALSTATE", "CORE", "BAND"),
    ("WFPLOT", "STATE", "BAND", "CORE"),
    ("TUTORIAL", "TUT-TASK", "DOS-SS", "YLM"),
])
@pytest.mark.filterwarnings("ignore:^MECHECK BAND uses TASK.ERYDI:ase2sprkkr.common.warnings.DataValidityWarning")
def test_optional_energy_mesh(task, selector, active, inactive):
    p = InputParameters.create(task)
    p.CONTROL.POTFIL = "Fe.pot"
    e = p.ENERGY
    p.TASK[selector].set(inactive)
    assert "ImE=" not in p.to_string(validate=True)
    assert not e["EMIN"].is_allowed()
    p.TASK[selector].set(active)
    assert e.ImE.is_allowed()
    p.TASK[selector].set(inactive)
    p.CONTROL.set({"TEST": 2}, unknown="add")
    # INITVAR resets RUNELOOP for non-DOS/GEN tutorial branches.
    assert e["ImE"].is_allowed() == (task != "TUTORIAL")
    p.CONTROL["TEST"].remove()
    assert not e["ImE"].is_allowed()

    # Explicit native values survive even in initialization-only modes.
    if task == "MECHECK":
        e["ImE"].set(.025)
        restored = p._definition.read_from_string(p.to_string(validate=True))
        assert restored.ENERGY.ImE() == .025
        e.ImE.clear()
        assert not e["ImE"].is_allowed()


def test_auxiliary_energy_mesh():
    p = InputParameters.create("MECHECK")
    e = p.ENERGY
    p.TAU.BZINT = "WEYL"
    assert not e["EMIN"].is_allowed()
    p.MODE.LLOYD = True
    assert e.EMIN.is_allowed()
    p.MODE.LLOYD = False
    for name, value in (("WRNOS", True), ("POTFIX", 0.0), ("TEST", 5)):
        p.CONTROL.set({name: value}, unknown="add")
        assert e.EMIN.is_allowed()
        p.CONTROL[name].remove()
        assert not e["EMIN"].is_allowed()


def test_conditional_energy_parameters_with_fixed_value():
    energy = ENERGY(emax=None, grid=5, allowed_grids=(3, 5, 11))
    energy["ImE"].fixed_value = .01
    conditional_energy_parameters(energy, Equal(First("ENERGY.GRID"), "3"))
    definition = InputParametersDefinition("energy-test", [TASK("DOS"), energy])

    e = definition.create_object().ENERGY
    assert e.ImE() == .01
    assert not e["EMIN"].is_allowed()
    e.GRID.set(11)
    assert e.EMIN.is_allowed()
