"""Build manifests from parsed SPR-KKR file roles without a live execution."""
from pathlib import Path

import pytest

from kkrunner.files import FileManifest, FileState

from ase2sprkkr.outputs import ResultLoader, TaskResult


def _result(tmp_path):
    output = tmp_path / "run.out"
    output.write_text("OUT", encoding="utf-8")
    result = TaskResult(None, None, tmp_path, output_file="run.out", task_name="SCF")
    result.files.add_file("input", "run.inp")
    result.files.add_file("potential", "start.pot")
    result.files.add_file("converged", "start.pot_new")
    result.files.add_file("DOS", "run_DOS.dos", "dos")
    return result


def test_task_result_manifest_uses_native_files_section(tmp_path):
    result = _result(tmp_path)
    for name in ("run.inp", "start.pot", "start.pot_new", "run_DOS.dos"):
        (tmp_path / name).write_text(name, encoding="utf-8")
    manifest = ResultLoader().associate_result(result).file_manifest

    assert isinstance(manifest, FileManifest)
    assert manifest.outputs.stdout.local_path == str(tmp_path / "run.out")
    assert manifest.input.local_path == str(tmp_path / "run.inp")
    assert {Path(entry.local_path).name for entry in manifest.inputs} == {"run.inp", "start.pot"}
    assert manifest.input.version.is_current(manifest.input.local_path)
    assert manifest.outputs.stdout.version.is_current(manifest.outputs.stdout.local_path)
    assert {Path(entry.local_path).name for entry in manifest.outputs.entries} == {
        "run.out", "start.pot_new", "run_DOS.dos",
    }
    assert {Path(path).name for path in manifest.outputs.versions_by_path()} == {
        "run.out", "start.pot_new", "run_DOS.dos",
    }
    assert manifest.outputs.state is FileState.CURRENT


def test_manifest_keeps_missing_declarations_without_discovering_neighbor_files(tmp_path):
    result = _result(tmp_path)
    (tmp_path / "other.out").write_text("unrelated", encoding="utf-8")
    manifest = ResultLoader().associate_result(result).file_manifest
    paths = {Path(entry.local_path).name for entry in (*manifest.inputs, *manifest.outputs.entries)}
    assert paths == {"run.out", "start.pot_new", "run_DOS.dos"}
    assert manifest.input_path == str(tmp_path / "run.inp")
    assert manifest.input is None
    assert tuple(Path(path).name for path in manifest.outputs.versions_by_path()) == ("run.out",)
    assert manifest.outputs.state is FileState.CURRENT


def test_sfn_role_tracks_generation(tmp_path):
    result = _result(tmp_path)
    result.files.add_file("SFN", "structure.sfn", "sfn")
    (tmp_path / "structure.sfn").write_text("shape")
    result.sfn_generated = False
    previous = ResultLoader().associate_result(result).file_manifest
    assert "structure.sfn" in {Path(entry.local_path).name for entry in previous.inputs}
    assert "structure.sfn" not in {Path(entry.local_path).name for entry in previous.outputs.entries}

    result = _result(tmp_path)
    result.files.add_file("SFN", "structure.sfn", "sfn")
    result.sfn_generated = True
    generated = ResultLoader().associate_result(result).file_manifest
    assert "structure.sfn" in {Path(entry.local_path).name for entry in generated.outputs.entries}


def test_provided_versions_are_reused(tmp_path):
    from kkrunner.files import FileVersion
    from ase2sprkkr.outputs import ResultLoader

    result = _result(tmp_path)
    out = tmp_path / "run.out"
    version = FileVersion.capture(out, require_digest=True)
    manifest = ResultLoader().associate_result(result, output_version=version).file_manifest
    assert manifest.outputs.stdout.version is version
    assert ResultLoader().associate_result(result).file_manifest is manifest

    out.write_text("overwritten", encoding="utf-8")
    assert manifest.outputs.state is FileState.OVERWRITTEN


def test_import_accepts_digest_only_parser_evidence(tmp_path):
    from kkrunner.files import FileVersion

    result = _result(tmp_path)
    output = tmp_path / "run.out"
    observed = FileVersion.capture(output, require_digest=True)
    manifest = ResultLoader().associate_result(
        result, output_version=FileVersion(None, observed.digest),
    ).file_manifest
    assert manifest.outputs.stdout.version == observed


def test_effective_task_declarations_supply_unlisted_outputs(tmp_path):
    from ase2sprkkr import InputParameters

    parameters = InputParameters.create("DOS")
    parameters.CONTROL.DATASET = "Fe"
    parameters.CONTROL.POTFIL = "Fe.pot"
    (tmp_path / "run.out").write_text("output", encoding="utf-8")
    result = TaskResult(parameters, None, str(tmp_path), output_file="run.out", task_name="DOS")

    # The result parser observed no DOS file. The manifest must nevertheless
    # preserve the canonical file declaration from the effective task.
    manifest = ResultLoader().associate_result(result).file_manifest
    assert {Path(entry.local_path).name for entry in manifest.outputs.entries} == {"run.out", "Fe_DOS.dos"}
    assert "DOS" not in result.files
    assert tuple(Path(path).name for path in manifest.outputs.versions_by_path()) == ("run.out",)

    (tmp_path / "Fe_DOS.dos").write_text("actual data", encoding="utf-8")
    result = TaskResult(parameters, None, str(tmp_path), output_file="run.out", task_name="DOS")
    materialized = ResultLoader().associate_result(result).file_manifest
    assert {Path(path).name for path in materialized.outputs.versions_by_path()} == {
        "run.out", "Fe_DOS.dos",
    }
    assert result.result_values["DOS"].path() == str(tmp_path / "Fe_DOS.dos")
    assert result.file_manifest is materialized


def test_task_cache_and_optional_output_pattern_are_resolved(tmp_path):
    from ase2sprkkr import InputParameters

    parameters = InputParameters.create("SCF")
    parameters.CONTROL.DATASET = "Fe"
    parameters.CONTROL.POTFIL = "Fe.pot"
    parameters.SCF.FULLPOT = True
    parameters.CONTROL.SFNFIL = "Fe.sfn"
    (tmp_path / "run.out").write_text("output", encoding="utf-8")
    (tmp_path / "Fe_SCFSTART.dos").write_text("startup DOS", encoding="utf-8")
    (tmp_path / "unrelated.dat").write_text("other", encoding="utf-8")
    result = TaskResult(parameters, None, str(tmp_path), output_file="run.out", task_name="SCF")

    manifest = ResultLoader().associate_result(result).file_manifest
    assert {Path(cache.local_path).name for cache in manifest.outputs.caches} == {"Fe.sfn"}
    assert all(cache.version is None for cache in manifest.outputs.caches)
    assert {Path(entry.local_path).name for entry in manifest.outputs.entries} == {
        "run.out", "Fe.pot_new", "Fe_SCFSTART.dos",
    }
    optional = next(entry for entry in manifest.outputs.entries if entry.local_path.endswith("Fe_SCFSTART.dos"))
    assert optional.optional
    assert optional.kind == "file"
    assert optional.version.is_current(optional.local_path)
    assert "unrelated.dat" not in {
        Path(entry.local_path).name for entry in (*manifest.inputs, *manifest.outputs.entries)
    }
    # A missing pattern does not become an unsafe literal pathname.
    (tmp_path / "Fe_SCFSTART.dos").unlink()
    result = TaskResult(parameters, None, str(tmp_path), output_file="run.out", task_name="SCF")
    absent = ResultLoader().associate_result(result).file_manifest
    assert all("*" not in entry.local_path for entry in absent.outputs.entries)
    assert {Path(entry.local_path).name for entry in absent.outputs.entries} == {"run.out", "Fe.pot_new"}


def test_explicit_sfn_origin_overrides_task_cache_classification(tmp_path):
    from ase2sprkkr import InputParameters

    parameters = InputParameters.create("SCF")
    parameters.CONTROL.POTFIL = "Fe.pot"
    parameters.SCF.FULLPOT = True
    parameters.CONTROL.SFNFIL = "Fe.sfn"
    (tmp_path / "run.out").write_text("output", encoding="utf-8")
    result = TaskResult(parameters, None, str(tmp_path), output_file="run.out", task_name="SCF")
    result.files.add_file("SFN", "Fe.sfn", "sfn")
    (tmp_path / "Fe.sfn").write_text("shape")

    result.sfn_generated = True
    generated = ResultLoader().associate_result(result).file_manifest
    assert {Path(entry.local_path).name for entry in generated.outputs.entries} >= {"Fe.sfn"}
    assert all(cache.local_path != str(tmp_path / "Fe.sfn") for cache in generated.outputs.caches)

    result = TaskResult(parameters, None, str(tmp_path), output_file="run.out", task_name="SCF")
    result.files.add_file("SFN", "Fe.sfn", "sfn")
    result.sfn_generated = False
    reused = ResultLoader().associate_result(result).file_manifest
    assert "Fe.sfn" in {Path(entry.local_path).name for entry in reused.inputs}
    assert all(cache.local_path != str(tmp_path / "Fe.sfn") for cache in reused.outputs.caches)

def test_internal_tau_cache_stays_in_manifest_not_result_actions(tmp_path):
    from ase2sprkkr import InputParameters

    parameters = InputParameters.create("BSFEK")
    parameters.CONTROL.DATASET = "Fe"
    (tmp_path / "run.out").write_text("output", encoding="utf-8")
    tau = tmp_path / "Fe_BLOCHSF.tau.dir"
    tau.mkdir()
    result = TaskResult(parameters, None, str(tmp_path), output_file="run.out", task_name="BSFEK")
    result.files.add_file("TAUDIR", tau.name)

    # The old UI displayed and offered actions for every FILES entry.
    assert "TAUDIR" not in result.output_values
    manifest = ResultLoader().associate_result(result).file_manifest
    entry = next(item for item in manifest.outputs.caches if item.local_path == tau.as_posix())
    assert entry.kind == "directory"
    assert entry.availability_state == "available"
    assert tau.as_posix() not in {item.local_path for item in manifest.outputs.entries}


def test_missing_mandatory_output_reported_but_remains_in_manifest(tmp_path):
    from ase2sprkkr import InputParameters

    parameters = InputParameters.create("DOS")
    parameters.CONTROL.DATASET = "Fe"
    parameters.CONTROL.POTFIL = "Fe.pot"
    (tmp_path / "run.out").write_text("output", encoding="utf-8")
    result = TaskResult(parameters, None, str(tmp_path), output_file="run.out", task_name="DOS")
    result.complete(None, 0)
    with pytest.warns(RuntimeWarning, match="Required output"):
        manifest = ResultLoader().associate_result(result).file_manifest
    required = next(file for file in manifest.outputs.entries if file.local_path.endswith("Fe_DOS.dos"))
    assert not required.optional
    assert required.availability_state == "failed"
    assert "missing" in required.availability_message
    assert "DOS" not in result.output_values


def test_missing_parsed_result_file_has_no_actions(tmp_path):
    result = TaskResult(None, None, str(tmp_path), output_file="run.out", task_name="DOS")
    file = result.files.add_file("DOS", "missing.dos", "dos")
    assert file.actions() == ("open_directory",)
    (tmp_path / "missing.dos").write_text("some data", encoding="utf-8")
    assert "open" in file.actions()


def test_manifest_does_not_promote_starting_potential_to_primary_input(tmp_path):
    (tmp_path / "run.out").write_text("OUT", encoding="utf-8")
    (tmp_path / "start.pot").write_text("potential", encoding="utf-8")
    result = TaskResult(None, None, tmp_path, output_file="run.out", task_name="SCF")
    result.files.add_file("potential", "start.pot")
    manifest = ResultLoader().associate_result(result).file_manifest
    assert manifest.input is None
    assert manifest.input_path is None
    assert {Path(item.local_path).name for item in manifest.inputs} == {"start.pot"}
    assert {Path(item.local_path).name for item in manifest.inputs if item.version is not None} == {"start.pot"}


def test_imported_native_file_names_are_literal(tmp_path):
    result = _result(tmp_path)
    literal = tmp_path / "spectrum[1].dos"
    literal.write_text("actual result", encoding="utf-8")
    (tmp_path / "spectrum1.dos").write_text("unrelated", encoding="utf-8")
    result.files.add_file("spectrum", literal.name, "dos")
    manifest = ResultLoader().associate_result(result).file_manifest
    entry = next(item for item in manifest.outputs.entries if item.local_path == str(literal))
    assert entry.kind == "file"
    assert entry.version.is_current(entry.local_path)
    assert entry.availability_state == "available"
    assert str(literal) in manifest.outputs.versions_by_path()
    assert all(item.local_path != str(tmp_path / "spectrum1.dos") for item in manifest.outputs.entries)


def test_export_existing_manifest_does_not_replace_recorded_identity(tmp_path):
    result = _result(tmp_path)
    manifest = ResultLoader().associate_result(result).file_manifest
    assert result.file_manifest is manifest
    assert result.files["output"].recorded_version is manifest.outputs.stdout.version
    (tmp_path / "run.out").write_text("replacement")
    assert ResultLoader().associate_result(result).file_manifest is manifest
    assert not result.files["output"].is_current()
    assert manifest.outputs.stdout.version.state(manifest.outputs.stdout.local_path) is FileState.OVERWRITTEN


def test_manifest_import_does_not_promote_rejected_file_attribution(tmp_path):
    from ase2sprkkr.outputs import FileAttribution
    result = _result(tmp_path)
    potential = tmp_path / "start.pot_new"
    potential.write_text("later run")
    result.files["converged"].set_attribution(FileAttribution.NOT_THIS_RESULT,
                                             evidence="newer_scf_stdout")
    manifest = ResultLoader().associate_result(result).file_manifest
    entry = next(entry for entry in manifest.outputs.entries if entry.local_path == str(potential))
    assert entry.version is None
    assert entry.availability_state == "skipped"
    assert result.file_manifest is manifest


def test_manifest_can_snapshot_file_backed_result_without_stdout(tmp_path):
    result = TaskResult(None, None, tmp_path, task_name="DOS")
    path = tmp_path / "result.dos"
    path.write_text("scientific result")
    result.files.add_file("DOS", path)
    manifest = ResultLoader().associate_result(result).file_manifest
    assert manifest.outputs.stdout is None
    assert len(manifest.outputs.entries) == 1
    assert manifest.outputs.entries[0].version.is_current(manifest.outputs.entries[0].local_path)
    assert result.file_manifest is manifest
    assert result.files["DOS"].recorded_version is manifest.outputs.entries[0].version
    path.write_text("replacement")
    assert not result.files["DOS"].is_current()
    assert result.file_manifest is manifest


def test_captured_import_preserves_membership_and_non_execution_attribution(tmp_path):
    from ase2sprkkr import ResultLoader
    from ase2sprkkr.outputs import FileAttribution

    output = tmp_path / "scf.out"
    text = (Path(__file__).parents[1] / "examples" / "Al_SCF.out").read_text()
    output.write_text(text.replace("Al.pot_new\n", "Al.pot_new\n          curve : (9) curve.agr\n", 1))
    curve = tmp_path / "curve.agr"
    curve.write_text("@type xy\n0 1\n&\n")
    manifest = ResultLoader().load_file(output).file_manifest
    curve.write_text("@type xy\n0 999\n&\n")

    restored = ResultLoader().load_captured_import(manifest)
    assert restored.file_manifest is manifest
    assert restored.run_record is None
    assert restored.files["output"].attribution is FileAttribution.LIKELY
    assert not restored.files["curve"].is_current()

@pytest.mark.parametrize("role, second", [
    ("output", "output"),
    ("input", "output"),
    ("output", "cache"),
])
def test_import_does_not_hide_conflicting_task_declarations(tmp_path, monkeypatch, role, second):
    from ase2sprkkr import InputParameters
    from ase2sprkkr.input_parameters.task_file import TaskFile

    parameters = InputParameters.create("DOS")
    parameters.CONTROL.POTFIL = "Fe.pot"
    declarations = {"input": [], "cache": [], "output": []}
    for kind in (role, second):
        declarations[kind].append(TaskFile(str(tmp_path / "duplicate.dat")))
    for kind, files in declarations.items():
        monkeypatch.setattr(InputParameters, f"{kind}_files",
                            lambda self, directory, files=files: tuple(files))
    result = TaskResult(parameters, None, tmp_path, task_name="DOS")

    with pytest.raises(ValueError, match="Duplicate file declaration"):
        ResultLoader().associate_result(result).file_manifest


def test_import_keeps_task_write_policy_and_required_tau_input(tmp_path, monkeypatch):
    from ase2sprkkr import InputParameters
    from ase2sprkkr.input_parameters.task_file import TaskFile

    parameters = InputParameters.create("DOS")
    parameters.CONTROL.POTFIL = "Fe.pot"
    tau = tmp_path / "tau.dir"
    tau.mkdir()
    generated = tmp_path / "generated.inp"
    generated.write_text("preprocessed input")
    monkeypatch.setattr(InputParameters, "input_files", lambda self, directory: (
        TaskFile(str(tau), kind="directory"), TaskFile(str(generated), write=True),
    ))
    monkeypatch.setattr(InputParameters, "output_files", lambda self, directory: ())
    monkeypatch.setattr(InputParameters, "cache_files", lambda self, directory: ())
    result = TaskResult(parameters, None, tmp_path, task_name="DOS")
    result.files.add_file("TAUDIR", tau)

    manifest = ResultLoader().associate_result(result).file_manifest
    assert next(entry for entry in manifest.inputs
                if entry.local_path == str(tau)).availability_state == "available"
    assert not manifest.outputs.caches
    assert next(entry for entry in manifest.inputs if entry.local_path == str(generated)).write
