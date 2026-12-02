"""Reconcile task output declarations with parser-observed result files."""
import os
from pathlib import Path

import pytest

from ase2sprkkr.input_parameters.input_parameters import InputParameters
from ase2sprkkr.outputs.readers.arpes import ArpesResult
from ase2sprkkr.outputs.readers.bsf import BsfResult
from ase2sprkkr.outputs.readers.dos import DosResult
from ase2sprkkr.outputs.readers.jxc import JxcResult
from ase2sprkkr.outputs.readers.spec import SpecResult
from ase2sprkkr.outputs.task_result import TaskResult
from ase2sprkkr.outputs import ResultLoader


def _parameters(task, dataset="Fe"):
    parameters = InputParameters.create(task)
    parameters.CONTROL.DATASET = dataset
    parameters.CONTROL.POTFIL = f"{dataset}.pot"
    return parameters


def _declare_file(parameters, directory, suffix):
    return next(
        Path(file.pathname)
        for file in parameters.output_files(str(directory))
        if file.pathname.endswith(suffix)
    )


def test_dos_is_registered_without_an_out_files_table_entry(tmp_path, monkeypatch):
    parameters = _parameters("DOS")
    output = tmp_path / "run.out"
    output.write_bytes(b"OUT")
    dos = _declare_file(parameters, tmp_path, ".dos")
    dos.write_bytes(b"DOS data")

    # The same scientific declarations drive selection and registration.
    declarations = InputParameters.file_declarations
    calls = []
    def file_declarations(self, directory, *kinds):
        if "output" in kinds:
            calls.append(directory)
        return declarations(self, directory, *kinds)
    monkeypatch.setattr(InputParameters, "file_declarations", file_declarations)

    # Emulate a parsed OUT stream which does not list the declared DOS file.
    reader = parameters.output_reader(directory=str(tmp_path))
    monkeypatch.setattr(
        reader.parser,
        "read_from_file",
        lambda output_stream, error_stream, results, code: (None, None, code),
    )
    result = reader.read_from_file(str(output))

    assert len(calls) == 1
    assert isinstance(result, DosResult)
    assert result.files["DOS"].path() == str(dos)
    assert result.output_values["DOS"].file_type == "dos"
    assert result.dos_filename == str(dos)
    manifest = result.file_manifest
    assert manifest is not None and manifest.outputs.captured_at is not None
    assert result.file_manifest is manifest
    assert len([v for v in result.files.items().values() if v.path() == str(dos)]) == 1

    # Reconciliation is idempotent and must not duplicate the GUI entry.
    assert ResultLoader().associate_result(result) is result
    assert len(calls) == 1
    assert len([v for v in result.files.items().values() if v.path() == str(dos)]) == 1


@pytest.mark.parametrize("kind", ["file", "pattern"])
def test_reader_uses_captured_membership_before_enriching_results(tmp_path, monkeypatch, kind):
    from ase2sprkkr.input_parameters.task_file import TaskFile
    from kkrunner.files import FileEntry, FileManifest, OutputFiles
    from kkrunner.files.availability import capture_local_manifest

    parameters = _parameters("DOS")
    output = tmp_path / "run.out"
    selected = tmp_path / "selected.dos"
    late = tmp_path / "late.dos"
    output.write_bytes(b"OUT")
    selected.write_bytes(b"captured DOS")
    manifest = capture_local_manifest(FileManifest(outputs=OutputFiles(
        declarations=(FileEntry(output), FileEntry(selected)), stdout_index=0,
    )))
    late.write_bytes(b"unrelated DOS")
    declaration = TaskFile(
        tmp_path / "*.dos" if kind == "pattern" else late,
        kind=kind, optional=True, type="dos", scientific=True, result_name="selected-result",
    )
    monkeypatch.setattr(InputParameters, "file_declarations",
                        lambda self, directory, *kinds: {kind: (declaration,) for kind in kinds})
    reader = parameters.output_reader(directory=str(tmp_path))

    def parse(output_stream, error_stream, results, code):
        assert results[0].file_manifest is manifest
        return None, None, code

    monkeypatch.setattr(reader.parser, "read_from_file", parse)
    from kkrunner.files import availability

    def unexpected(*args, **kwargs):
        pytest.fail("Captured membership must not be materialized again")

    monkeypatch.setattr(availability, "materialize_local_manifest", unexpected)
    result = reader.read_from_file(str(output), file_manifest=manifest)
    paths = {item.path() for item in result.files.items().values()}
    assert str(late) not in paths
    assert (str(selected) in paths) == (kind == "pattern")
    assert {file.path() for file in result.result_values.values()} == (
        {str(selected)} if kind == "pattern" else set()
    )
    assert ("selected-result" in result.files) == (kind == "pattern")


def test_output_values_keep_typed_files_first_and_hide_internal_caches(tmp_path):
    from kkrunner.files import FileEntry, FileManifest, OutputFiles

    result = TaskResult(None, None, tmp_path, task_name="DOS")
    result.files.add_file("output", "run.out")
    result.files.add_file("cache", "internal.tmp")
    result.files.add_file("TAUDIR", "tau")
    result.files.add_file("first", "a.dos", "dos")
    result.files.add_file("other", "other.txt")
    result.files.add_file("second", "b.dos", "dos")
    result.file_manifest = FileManifest(outputs=OutputFiles(
        declarations=None, caches=(FileEntry(tmp_path / "internal.tmp"),),
    ))
    assert tuple(result.output_values) == ("first", "second", "output", "other")


def test_literal_and_expanded_declarations_preserve_annotation_order(tmp_path):
    from ase2sprkkr.input_parameters.task_file import TaskFile
    from ase2sprkkr.outputs.file_provenance import match_result_declarations

    first, second = tmp_path / "b.dos", tmp_path / "a.dos"
    literal = TaskFile("a.dos")
    pattern = TaskFile("*.dos", kind="pattern")
    directory = TaskFile(".", kind="directory")
    declarations = (literal, pattern, directory, TaskFile("missing.dos"),
                    TaskFile("b.dos", collect=False))
    assert list(match_result_declarations(tmp_path, declarations, (first, second))) == [
        (second, literal), (first, pattern), (second, pattern),
        (first, directory), (second, directory),
    ]


@pytest.mark.parametrize("return_code", (0, 1))
def test_missing_output_diagnostic_comes_from_manifest(tmp_path, return_code):
    import warnings

    parameters = _parameters("DOS")
    output = tmp_path / "run.out"
    output.write_bytes(b"OUT")
    result = DosResult(parameters, None, str(tmp_path), output_file="run.out", task_name="DOS")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result.complete(None, return_code)
        ResultLoader().associate_result(result)

    assert "DOS" not in result.output_values
    assert "output" in result.output_values
    manifest = result.file_manifest
    expected = _declare_file(parameters, tmp_path, ".dos")
    declared = next(entry for entry in manifest.outputs.entries if entry.local_path == str(expected))
    if return_code == 0:
        assert declared.availability_state == "failed"
        assert not declared.optional
        assert [str(w.message) for w in caught] == [manifest.outputs.availability_message]
    else:
        assert declared.availability_state == "skipped"
        assert manifest.outputs.availability_message is None
        assert not caught


def test_bsf_main_and_optional_spin_output_keep_distinct_keys(tmp_path):
    parameters = _parameters("BSFEK")
    output_files = parameters.output_files(str(tmp_path))
    main = next(Path(x.pathname) for x in output_files if not x.optional)
    spin = next(Path(x.pathname) for x in output_files if x.optional)
    main.write_bytes(b"BSF data")

    result = BsfResult(parameters, None, str(tmp_path), task_name="BSFEK")
    result.complete(None, 0)
    ResultLoader().associate_result(result)
    assert result.files["Bloch-SF"].path() == str(main)
    assert spin.name not in result.files
    assert "Bloch-SF" in result.output_values

    spin.write_bytes(b"spin BSF")
    ResultLoader().associate_result(result)
    assert spin.name not in result.output_values

    imported_again = BsfResult(parameters, None, str(tmp_path), task_name="BSFEK")
    ResultLoader().associate_result(imported_again)
    assert imported_again.files[spin.name].file_type == "bsf"
    assert list(imported_again.files.items()).count("Bloch-SF") == 1


def test_jxc_registers_existing_dat_and_agr_without_overwriting_parser_files(tmp_path):
    parameters = _parameters("JXC")
    declared = parameters.output_files(str(tmp_path))
    jij = next(
        Path(x.pathname) for x in declared
        if x.pathname.endswith("_XCPLTEN_Jij.dat")
    )
    plot_pattern = next(
        x.pathname for x in declared
        if "_XCPLTEN_Jij_" in x.pathname and ".agr" in x.pathname
    )
    plot = Path(plot_pattern.replace("*", "Fe"))
    jij.write_bytes(b"couplings")
    plot.write_bytes(b"agr data")

    # A historical file manifest needs the primary OUT as its provenance root.
    (tmp_path / "run.out").write_bytes(b"OUT")
    result = JxcResult(
        parameters, None, str(tmp_path), output_file="run.out", task_name="JXC",
    )
    # A parser-provided entry wins, even if the task also declares its path.
    observed = result.files.add_file("jxc", str(jij), "jxc")
    with pytest.warns(RuntimeWarning, match="Required output file is missing"):
        result.complete(None, 0)
        ResultLoader().associate_result(result)

    assert result.files["jxc"] is observed
    assert result.files[plot.name].path() == str(plot)
    assert plot.name in result.output_values
    assert "open" in result.output_values[plot.name].actions()
    assert len([v for v in result.files.items().values() if v.path() == str(jij)]) == 1

    manifest = result.file_manifest
    assert str(plot) in {entry.local_path for entry in manifest.outputs.entries}


def test_existing_unreported_jxc_data_keeps_public_accessor(tmp_path):
    parameters = _parameters("JXC")
    jij = next(
        Path(x.pathname) for x in parameters.output_files(str(tmp_path))
        if x.pathname.endswith("_XCPLTEN_Jij.dat")
    )
    jij.write_bytes(b"couplings")

    result = JxcResult(parameters, None, str(tmp_path), task_name="JXC")
    ResultLoader().associate_result(result)
    assert result.files["jxc"].path() == str(jij)
    assert result.output_values["jxc"].file_type == "jxc"


def test_existing_optional_scf_startup_file_becomes_result(tmp_path):
    parameters = _parameters("SCF")
    (tmp_path / "Fe.pot_new").write_bytes(b"potential")
    startup = tmp_path / "Fe_SCFSTART.dos"
    startup.write_bytes(b"DOS from SCF startup")

    result = TaskResult(parameters, None, str(tmp_path), task_name="SCF")
    result.complete(None, 0)
    ResultLoader().associate_result(result)
    assert startup.name in result.output_values
    assert result.files[startup.name].file_type == "dos"


@pytest.mark.parametrize("task, file_type", [
    ("ARPES", "spc"), ("CLPES", "spc"), ("BAND", "band_spc"),
])
def test_spectra_are_registered_during_import(tmp_path, task, file_type):
    parameters = _parameters(task)
    spc = _declare_file(parameters, tmp_path, ".spc")
    spc.write_bytes(b"SPC result")

    result = parameters.output_reader(directory=str(tmp_path)).create_result(None, None)
    with pytest.warns(RuntimeWarning, match="Required output file is missing"):
        result.complete(None, 0)
        ResultLoader().associate_result(result)
    # The canonical SPC key already exists before the first presentation.
    assert spc.name not in result.files
    assert result.files["SPC"].path() == str(spc)
    assert result.files["SPC"].file_type == file_type
    assert result.spc_filenames == (str(spc),)
    assert "SPC" in result.output_values
    assert sum(x.path() == str(spc) for x in result.files.items().values()) == 1


def test_recorded_spectra_do_not_adopt_later_files(tmp_path, monkeypatch):
    from kkrunner.files import FileManifest
    from kkrunner.files.availability import capture_local_manifest

    parameters = _parameters("ARPES")
    output = tmp_path / "run.out"
    selected = tmp_path / "captured_data.spc"
    output.write_bytes(b"OUT")
    selected.write_bytes(b"captured spectrum")
    files = capture_local_manifest(FileManifest.from_declarations(
        output_file=output, output_files=(selected,),
    ))
    late = _declare_file(parameters, tmp_path, ".spc")
    late.write_bytes(b"unrelated spectrum")
    reader = parameters.output_reader(directory=str(tmp_path))
    def parse(output, error, results, code):
        results[0].files.add_file("native-spectrum", str(selected))
        return None, None, code

    monkeypatch.setattr(reader.parser, "read_from_file", parse)
    selected.unlink()
    reopened = reader.read_from_file(output, file_manifest=files)
    assert reopened.spc_filenames == (str(selected),)
    assert reopened.files["native-spectrum"].file_type == "spc"
    assert tuple(reopened.result_values) == ("native-spectrum",)
    assert "SPC" not in reopened.files
    assert reopened.output_values["native-spectrum"].actions() == ("open_directory",)


def test_spec_header_only_spc_is_not_promoted_to_spectrum(tmp_path):
    parameters = _parameters("SPLEED")
    parameters.SPEC_EL.TYP = 0  # The i(E) diagram is embedded in SPEC.out.
    spc = _declare_file(parameters, tmp_path, ".spc")
    spc.write_bytes(b"header only")

    result = SpecResult(parameters, None, str(tmp_path), task_name="SPLEED")
    result._file_content = ""
    with pytest.warns(RuntimeWarning, match="Required output file is missing"):
        result.complete(None, 0)
        ResultLoader().associate_result(result)
    assert spc.name not in result.files
    assert "SPC" not in result.files
    assert result.spc_filenames == ()
    assert "SPC" not in result.output_values


def test_only_existing_files_are_exposed_even_with_wildcard_declarations(tmp_path):
    parameters = _parameters("GILBERT")
    declared = parameters.output_files(str(tmp_path))
    plot = next(Path(x.pathname) for x in declared if x.pathname.endswith(".agr"))
    plot.write_bytes(b"agr test")

    result = TaskResult(parameters, None, str(tmp_path), task_name="GILBERT")
    with pytest.warns(RuntimeWarning, match="Required output file is missing"):
        result.complete(None, 0)
        ResultLoader().associate_result(result)

    assert plot.name in result.output_values
    assert "open" in result.output_values[plot.name].actions()
    assert all(
        os.path.isfile(option.path()) for key, option in result.output_values.items()
        if key not in {"output", "potential"}
    )


def test_historical_mismatched_schema_skips_declarations_but_keeps_result(tmp_path):
    parameters = _parameters("ARPES")
    parameters.TASK.TASK = "SPLEED"
    output = tmp_path / "run.out"
    output.write_text("historical output")

    # Execution validation stays strict: this is a historical, not runnable,
    # combination of effective task and input schema.
    with pytest.raises(RuntimeError, match="different input schema"):
        parameters.output_files(str(tmp_path))

    result = TaskResult(
        parameters, None, str(tmp_path), output_file="run.out", task_name="SPLEED",
    )
    result.complete(None, 0)
    ResultLoader().associate_result(result)
    assert result.task_name == "spleed"
    assert result.input_parameters.definition_name == "ARPES"
    assert "output" in result.output_values
    assert all(value.file_type != "spc" for value in result.output_values.values())

    # Do not infer SPLEED outputs using the incompatible ARPES schema.
    manifest = result.file_manifest
    assert manifest.outputs.stdout.local_path == str(output)
    assert manifest.outputs.entries == (manifest.outputs.stdout,)
    assert manifest.input_path is None
