"""Task enumeration reads module metadata without constructing native IPDs."""

import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest


def _cold_run(config_root, code):
    env = os.environ.copy()
    env["XDG_CONFIG_HOME"] = str(config_root)
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        env=env, capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr


@pytest.mark.smoke
def test_task_names_are_cached_without_materializing_ipds(tmp_path):
    _cold_run(tmp_path / "isolated-config", """
        from ase2sprkkr.input_parameters.input_parameters import InputParameters

        from ase2sprkkr.input_parameters.input_parameters_definitions import (
            _task_selector_map, _builtin_ipd_names, _BUILTIN_TASK_SELECTOR_ALIASES, _normalized_task_selectors,
        )
        schemas = InputParameters.input_parameters_registry
        tasks = InputParameters.task_registry
        assert not schemas._values
        assert not tasks.extra_tasks._values

        names = tasks.names()
        assert tasks.names() is names
        assert len(names) == len(set(names))
        assert names == tuple(sorted(names))
        assert {"SCF", "DOS", "XAS", "BSFEK", "BSFKK", "JXC", "DMI"} <= set(names)
        assert "BSF" not in names
        assert tasks["ARPES"] is schemas.definition_metadata("ARPES").task
        assert schemas._values == {}, sorted(schemas._values)

        assert tasks["DOS"] is schemas.definition_metadata("DOS").task
        assert tasks["SCF"] is schemas.definition_metadata("SCF").task
        assert tasks["BSFEK"].input_parameters_definition_name == "BSF"
        assert tasks["BSFKK"].input_parameters_definition_name == "BSF"
        assert tasks["DMI"].input_parameters_definition_name == "JXC"
        assert schemas._values == {}, sorted(schemas._values)

        filtered = tasks.names(name_contains="DO")
        assert filtered == tuple(name for name in names if "DO" in name)
        assert {"BSDOSIJ", "DOS", "TDOBS"} <= set(filtered)
        assert tasks.names(name_contains="DO") is filtered
        assert schemas._values == {}
        assert tasks.names.cache_info().hits >= 1
        all_names = names
        for name in ("BSFEK", "BSFKK", "DMI", "JXC"):
            assert tasks[name].input_parameters_definition_name in schemas
        declared = set()
        aliases = _BUILTIN_TASK_SELECTOR_ALIASES
        assert aliases == {'DMI': 'JXC'}
        builtins = set(_builtin_ipd_names())
        assert builtins == set(schemas.names(include_aliases=False))
        for name in schemas.names(include_aliases=False):
            metadata = schemas.definition_metadata(name)
            if name in builtins:
                from types import ModuleType
                assert isinstance(metadata, ModuleType), name
                assert callable(metadata.definition), name
                expected = {name, *(alias for alias, target in aliases.items() if target == name)}
                assert set(_normalized_task_selectors(getattr(metadata, "task_selectors", None), name)) == expected
            task = schemas.declared_task(metadata)
            if task is None:
                continue
            assert task.name == name, (name, task.name)
            assert tasks[name] is task
            assert name in all_names
            declared.add(name)
        assert declared
        assert not schemas._values
        selectors = _task_selector_map()
        assert not schemas._values
        assert 'DOS' in selectors
        assert 'DMI' in selectors and 'JXC' in selectors
        assert selectors['DMI'] == selectors['JXC']
        assert set(schemas._values) == {'JXC'}

        # Factories may return a base IPD, a specialized IPD, or a copy.
        for name in ("DOS", "SCF", "AIPES", "BAND", "SPLEED", "CLPES",
                     "PLOTPOT", "PLOT2DPOT", "PLOT2DRHO", "GILBERT"):
            expected = tasks[name]
            schema = schemas[name]
            assert schema._task_definition is expected, name
            assert schemas[name] is schema
            assert schema.accepted_task_selectors() == (name,)
        assert "ARPES" not in schemas._values
        assert "BSF" not in tasks.names()
        assert schemas["BSF"]._task_definition is None
        assert schemas["JXC"]._task_definition is None
        assert schemas["JXC"].copy().accepted_task_selectors() == ("JXC", "DMI")
    """)


@pytest.mark.smoke
def test_custom_task_is_declared_without_building_schema(tmp_path):
    config_root = tmp_path / "xdg"
    directory = config_root / "ase2sprkkr" / "input_parameters"
    directory.mkdir(parents=True)
    (directory / "custom.py").write_text(textwrap.dedent("""
        from ase2sprkkr.input_parameters.task_definition import TaskDefinition
        from ase2sprkkr.input_parameters.input_parameters_definitions import (
            InputParametersDefinition,
        )

        task = TaskDefinition("CUSTOM", executable="kkrgen")

        def definition():
            return InputParametersDefinition("custom", [])
    """))

    _cold_run(config_root, """
        from ase2sprkkr.input_parameters.input_parameters import InputParameters

        schemas = InputParameters.input_parameters_registry
        tasks = InputParameters.task_registry
        assert "CUSTOM" in tasks.names()
        task = tasks["CUSTOM"]
        assert schemas._values == {}
        schema = schemas["CUSTOM"]
        assert schema._task_definition is task
        assert schema is schemas["CUSTOM"]
    """)


@pytest.mark.smoke
def test_dos_autodetection_avoids_all_other_definition_modules(tmp_path):
    path = Path(__file__).resolve().parent.parent / "examples" / "dos.in"
    _cold_run(tmp_path, f"""
from ase2sprkkr.input_parameters.input_parameters import InputParameters
from ase2sprkkr.input_parameters.input_parameters_definitions import (
    InputParametersDefinition, _task_selector_map,
)

reg = InputParameters.input_parameters_registry
assert not reg._values
module = reg.definition_metadata('DOS')
original = module.definition
calls = []
def counted():
    calls.append('DOS')
    return original()
module.definition = counted

parameters = InputParametersDefinition.from_file({str(path)!r})
assert reg['DOS'] is reg['DOS'] is parameters._definition
assert calls == ['DOS'], calls
assert parameters.definition_name == 'DOS'
assert _task_selector_map.cache_info().currsize == 1
assert set(reg._values) == {{'DOS'}}
assert 'JXC' not in reg._modules
assert 'ARPES' not in reg._modules
""")


@pytest.mark.smoke
def test_explicit_task_grammar_does_not_discover_other_ipds(tmp_path):
    path = Path(__file__).resolve().parent.parent / "examples" / "dos.in"
    _cold_run(tmp_path, f"""
from ase2sprkkr.input_parameters.input_parameters import InputParameters
from ase2sprkkr.input_parameters.input_parameters_definitions import _task_selector_map, _user_task_selectors

reg = InputParameters.input_parameters_registry
parameters = reg['DOS'].read_from_file({str(path)!r})
assert parameters.task_name == 'DOS'
assert set(reg._values) == {{'DOS'}}
assert set(reg._modules) == {{'DOS'}}
assert _task_selector_map.cache_info().currsize == 0
assert _user_task_selectors.cache_info().currsize == 0
""")
