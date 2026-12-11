from dataclasses import FrozenInstanceError, replace
from pathlib import Path
import pickle

import pytest

from ..input_parameters import InputParameters
from ..input_parameters_definitions import InputParametersDefinition
from ..task_definition import TaskDefinition, TaskFile
from ...outputs.readers.default import DefaultOutputReader


def _schema_for(task):
    return InputParameters.input_parameters_registry.definition_for_task(task)


@pytest.mark.parametrize("initial, target, retain", [
    ("DOS", "SCF", False), ("SPLEED", "AIPES", False),
    ("ARPES", "AIPES", True), ("ARPES", "SPLEED", True),
])
def test_change_task_retargets_schema_and_preserves_explicit_values(initial, target, retain):
    parameters = InputParameters.create(initial)
    assert parameters.task_name == initial
    assert not parameters.TASK.TASK.is_set()
    parameters.TASK.TASK = initial
    parameters.CONTROL.POTFIL = "Fe.pot"
    parameters.change_task(target, retain_values=retain)
    assert parameters.requested_task_name == target
    assert parameters.task_name == parameters.task_definition.name == target
    assert parameters.TASK.TASK() == target
    assert not parameters.TASK.TASK.is_set()
    assert parameters.CONTROL.POTFIL.is_set() == retain
    if retain:
        assert parameters.CONTROL.POTFIL() == "Fe.pot"
    assert parameters._definition is _schema_for(parameters.task_definition)
    if target == "SCF":
        assert parameters.definition_name == "SCF"
        assert parameters.task_definition.executable == "kkrscf"
        assert parameters.task_definition.mpi is True
        assert parameters.task_definition_required() is parameters.task_definition


@pytest.mark.parametrize("schema,error,message", [
    (InputParametersDefinition.definition_from_dict({"TEST": []}), TypeError, "must be a string"),
    ("   ", ValueError, "must not be empty"),
])
def test_task_definition_requires_schema_name(schema, error, message):
    with pytest.raises(error, match=message):
        TaskDefinition(schema)


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"output_reader": DefaultOutputReader}, TypeError, "output_reader must be a string or None"),
        ({"output_reader": "SCF", "output_reader_name": "SCF"}, TypeError, "Specify only one"),
        ({"name": 1}, TypeError, "name must be a string"),
        ({"name": "   "}, ValueError, "name must not be empty"),
        ({"executable": 1}, TypeError, "executable must be a string"),
        ({"executable": "   "}, ValueError, "executable must not be empty"),
        ({"mpi": "banana"}, TypeError, "mpi must be a bool"),
        ({"mpi": 1}, TypeError, "mpi must be a bool"),
        ({"experimental": 1}, TypeError, "experimental must be a bool"),
        ({"supports": "3d"}, TypeError, "supports must be an iterable"),
        ({"supports": 1}, TypeError, "supports must be an iterable"),
        ({"supports": {"0d"}}, ValueError, "Unknown system kind"),
        ({"output_reader": "   "}, ValueError, "output_reader must not be empty"),
        ({"output_reader_name": "   "}, ValueError, "output_reader must not be empty"),
    ],
)
def test_task_definition_rejects_invalid_scalar_metadata(kwargs, error, message):
    with pytest.raises(error, match=message):
        TaskDefinition("SCF", **kwargs)


def test_task_definition_is_an_immutable_value_object():
    first = TaskDefinition(
        " scf ",
        name=" scf ",
        executable=" KkrScf ",
        output_reader=" scf ",
        supports={"3d", "2d", "embedded"},
        output_files=("{dataset}.out",),
    )
    second = TaskDefinition(
        "SCF",
        name="SCF",
        executable=" KkrScf ",
        output_reader_name="SCF",
        supports={"3d", "2d", "embedded"},
        output_files=("{dataset}.out",),
    )

    assert first.input_parameters_definition_name == first.name == first.output_reader_name == "SCF"
    assert first.executable == " KkrScf "
    assert first == second
    assert first.experimental is False and replace(first, experimental=True).experimental is True
    replaced = replace(first, output_reader_name="DOS")
    assert replaced.output_reader_name == "DOS"
    assert replaced.supports == frozenset({"3d", "2d", "embedded"})
    assert replace(first) == first
    custom = TaskDefinition("CUSTOM", executable="kkrgen")
    assert custom.supports == frozenset({"3d"})
    assert replace(custom, supports={"3d", "embedded"}).supports == frozenset({"3d", "embedded"})
    assert replace(custom, supports={"3d", "2d", "cluster"}).supports == frozenset({"3d", "2d", "cluster"})
    assert hash(first) == hash(second)
    with pytest.raises(FrozenInstanceError):
        first.output_reader_name = "BSF"


@pytest.mark.parametrize("kind", ("input", "output", "cache"))
def test_task_file_declarations(kind, tmp_path):
    field = f"{kind}_files"
    template = "{dataset}_optional-*.dat" if kind == "output" else "{dataset}.dos"
    file = TaskFile(template, type="DOS", info="DOS", optional=True)
    task = TaskDefinition("SCF", **{field: (Path("input.dat"), file)})
    declarations = getattr(task, f"{kind}_files")
    assert declarations == (TaskFile("input.dat"), file)
    parameters = InputParameters.create("SCF")
    parameters.CONTROL.DATASET = "Fe"
    resolved = parameters.input_parameters_registry._resolve_file_templates(parameters, str(tmp_path), declarations)
    assert len(resolved) == 2 and resolved[1].optional
    assert resolved[1].pathname == str(tmp_path / template.format(dataset="Fe"))
    assert resolved[1].type == file.type and resolved[1].info == file.info
    assert task != replace(task, **{field: (declarations[0], replace(file, optional=False))})
    replaced_task = replace(task, executable="custom-executable")
    assert getattr(replaced_task, field) == declarations
    assert pickle.loads(pickle.dumps(task)) == task
    with pytest.raises(FrozenInstanceError):
        file.optional = False
    with pytest.raises(TypeError, match=rf"{field}\[0\]"):
        TaskDefinition("SCF", **{field: ([1, 2],)})
    with pytest.raises(TypeError, match="iterable of path-like strings"):
        TaskDefinition("SCF", **{field: "{dataset}.dat"})
    if kind == "cache":
        import os
        from kkrunner import FileSpec
        from ..task_file import as_file_spec

        declaration = TaskFile("cache", optional=True, kind="directory", write=True)
        with pytest.raises(TypeError):
            os.fspath(declaration)
        assert as_file_spec(declaration) == FileSpec("cache", optional=True, kind="directory", write=True)
        with pytest.raises(TypeError):
            as_file_spec(TaskFile(lambda parameters: "cache"))


def test_file_template_and_callback_resolution(tmp_path):
    from types import SimpleNamespace

    registry = InputParameters.input_parameters_registry
    parameters = SimpleNamespace(CONTROL=SimpleNamespace(DATASET=lambda: None))
    with pytest.raises(ValueError, match="Required TaskFile template.*dataset"):
        registry._resolve_file_templates(
            parameters, str(tmp_path), (TaskFile("{dataset}.dos"),)
        )

    assert registry._resolve_file_templates(
        parameters, str(tmp_path),
        (TaskFile("{dataset}.dos", optional=True), TaskFile(lambda _: None),
         TaskFile(lambda _: "{literal}.dat")),
    ) == (TaskFile(tmp_path / "{literal}.dat"),)


def test_conditional_and_grouped_task_files(tmp_path):
    from ...common.configuration_expressions import Value
    parameters = InputParameters.create("SCF")
    parameters.CONTROL.DATASET = "Fe"
    declaration = TaskFile("{CONTROL.SFNFIL}", condition=Value("SCF.FULLPOT"))
    registry = parameters.input_parameters_registry
    restored = pickle.loads(pickle.dumps(declaration))
    assert registry._resolve_file_templates(parameters, str(tmp_path), (restored,)) == ()
    assert registry._resolve_file_templates(parameters, str(tmp_path), (
        replace(declaration, pathname="{NONEXISTENT.FIELD}"),
        declaration,
    )) == ()
    parameters.SCF.FULLPOT = True
    parameters.CONTROL.SFNFIL = "full.sfn"
    for file in (declaration, restored):
        assert registry._resolve_file_templates(parameters, str(tmp_path), (file,)) == (
            TaskFile(tmp_path / "full.sfn"),
        )
    group = TaskFile(lambda p: iter(("a{literal}", TaskFile("b", type="DOS"))),
                     scientific=True)
    task = TaskDefinition("SCF", output_files=(group, "diagnostic"))
    expected = (TaskFile(tmp_path / "a{literal}", scientific=True),
                TaskFile(tmp_path / "b", type="DOS", scientific=True))
    assert registry.files_for_task(task, parameters, str(tmp_path), "result") == expected
    assert registry.files_for_task(task, parameters, str(tmp_path), "output") == (
        *expected, TaskFile(tmp_path / "diagnostic"),
    )
    with pytest.raises(TypeError, match="scientific role"):
        registry._resolve_file_templates(parameters, str(tmp_path), (
            TaskFile(lambda p: TaskFile("unexpected", scientific=True)),
        ))
    with pytest.raises(TypeError, match="condition"):
        registry._resolve_file_templates(parameters, str(tmp_path), (
            TaskFile(lambda p: TaskFile("unexpected", condition=Value("SCF.FULLPOT"))),
        ))


def test_scientific_outputs_have_one_declaration(tmp_path):
    parameters = InputParameters.create("SCF")
    registry = parameters.input_parameters_registry
    task = TaskDefinition("SCF", output_files=("log.out",), result_files=("data.dos",))
    outputs = registry.files_for_task(task, parameters, str(tmp_path), "output")
    assert outputs == (TaskFile(tmp_path / "log.out"), TaskFile(tmp_path / "data.dos", scientific=True))
    assert registry.files_for_task(task, parameters, str(tmp_path), "result") == outputs[1:]
    assert replace(task) == task

    duplicate = TaskDefinition("SCF", output_files=("data.dos",), result_files=("data.dos",))
    with pytest.raises(ValueError, match="Duplicate output file declaration"):
        registry.files_for_task(duplicate, parameters, str(tmp_path), "output")
    with pytest.raises(ValueError, match="Scientific output must be collected"):
        TaskDefinition("SCF", result_files=(TaskFile("data.dos", collect=False),))


def test_result_resolution_skips_non_scientific_outputs(tmp_path):
    parameters = InputParameters.create("SCF")
    calls = []

    def diagnostic(p):
        calls.append("diagnostic")
        return "log.out"

    def spectrum(p):
        calls.append("spectrum")
        return "data.dos"

    task = TaskDefinition("SCF", output_files=(diagnostic,), result_files=(spectrum,))
    registry = parameters.input_parameters_registry
    assert registry.files_for_task(task, parameters, str(tmp_path), "result") == (
        TaskFile(tmp_path / "data.dos", scientific=True),
    )
    assert calls == ["spectrum"]


def test_output_and_result_declarations_resolve_once(tmp_path, monkeypatch):
    parameters = InputParameters.create("SCF")
    calls = []

    def spectrum(p):
        calls.append(p)
        return "data.dos"

    task = TaskDefinition("SCF", output_files=("log.out",), result_files=(spectrum,))
    monkeypatch.setattr(InputParameters, "task_definition_required", lambda self: task)
    files = parameters.file_declarations(str(tmp_path), "result", "output")
    assert files["output"] == (
        TaskFile(tmp_path / "log.out"), TaskFile(tmp_path / "data.dos", scientific=True),
    )
    assert files["result"] == files["output"][1:]
    assert len(calls) == 1 and calls[0] is parameters


@pytest.mark.parametrize("task, extension", [("APS", "aps"), ("NRAES", "aes")])
def test_spectroscopy_task_can_be_pickled(task, extension, tmp_path):
    p = InputParameters.create(task)
    p.CONTROL.DATASET = "Fe"
    p.CONTROL.ADSI = "CUSTOM"
    p.TASK.CL = "2P"
    p.TASK.CALCLS = True
    p.TASK.OUTGNU = True
    restored = pickle.loads(pickle.dumps(p.task_definition))
    files = p.input_parameters_registry.files_for_task(restored, p, str(tmp_path), "result")
    spectrum = f"Fe_CUSTOM.*.L23.{extension}"
    assert tuple(map(str, files)) == tuple(str(tmp_path / name) for name in (
        spectrum, spectrum + ".??", "D??[UD][UD]", "E??[UD][UD]", "W??[UD][UD]", "DE??",
    ))


def test_pickled_task_with_file_conditions_can_create_reader():
    parameters = InputParameters.create("DOS")
    restored = pickle.loads(pickle.dumps(parameters.task_definition))
    assert restored.output_reader(parameters).input_parameters is parameters
