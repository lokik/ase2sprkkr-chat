from types import SimpleNamespace

from kkrunner.files.versions import FileState
from ase2sprkkr.outputs import ResultLoader, TaskResult
from ase2sprkkr.outputs.file_provenance import manifest_file_version


def test_import_manifest_uses_content_identity(tmp_path):
    path = tmp_path / "result.dat"
    path.write_bytes(b"result")
    result = TaskResult(None, None, tmp_path, task_name="DOS")
    result.files.add_file("DATA", str(path))

    version = manifest_file_version(ResultLoader().associate_result(result).file_manifest, path)
    assert version.digest is not None
    assert version.available
    assert version.state(path) is FileState.CURRENT


def test_empty_result_exports_no_file_members(tmp_path):
    result = TaskResult(None, None, tmp_path, task_name="DOS")
    assert result.file_manifest is None

    manifest = ResultLoader().associate_result(result).file_manifest
    assert tuple(manifest.outputs.entries) == ()
    assert manifest.inputs == ()


def test_historical_versions_survive_overwrite_without_loader_annotation(tmp_path):
    from kkrunner.files import FileEntry, FileManifest, FileVersion, OutputFiles

    output, curve, missing, unrelated = (
        tmp_path / name for name in ("run.out", "curve.agr", "missing.dat", "new.dat")
    )
    for path in (output, curve, missing, unrelated):
        path.write_text("original")
    recorded = tuple(
        FileVersion.capture(path, require_digest=True)
        for path in (output, curve, missing)
    )
    result = TaskResult(None, None, str(tmp_path), output_file=str(output), task_name="DOS")
    result.files.add_file("curve", str(curve), "agr")
    result.files.add_file("missing", str(missing))
    result.files.add_file("unrelated", str(unrelated))
    result.run_record = SimpleNamespace(files=FileManifest(outputs=OutputFiles(
        declarations=None, members=(FileEntry(output, version=recorded[0]),
                                    FileEntry(curve, version=recorded[1]),
                                    FileEntry(missing, version=recorded[2])),
        stdout_index=0, captured_at="2026-11-26T00:00:00+00:00",
    )))

    curve.write_text("replacement")
    missing.unlink()

    from ase2sprkkr.outputs.file_provenance import result_file_manifest

    manifest = result_file_manifest(result)
    assert manifest is result.run_record.files
    assert manifest_file_version(manifest, output) == recorded[0]
    assert manifest_file_version(manifest, curve) == recorded[1]
    assert manifest_file_version(manifest, missing) == recorded[2]
    assert manifest_file_version(manifest, unrelated) is None
    assert recorded[1].state(curve) is FileState.OVERWRITTEN
    assert recorded[2].state(missing) is FileState.MISSING
    assert result.files["curve"].actions() == ("open_directory",)


def test_captured_result_supersedes_input_version_but_not_original_input_role(tmp_path):
    from kkrunner.files import FileEntry, FileManifest, FileVersion, OutputFiles
    from ase2sprkkr.outputs.file_provenance import result_file_version

    path = tmp_path / "in-place.dat"
    path.write_text("original input")
    original = FileVersion.capture(path, require_digest=True)
    path.write_text("final result")
    final = FileVersion.capture(path, require_digest=True)
    result = TaskResult(None, None, tmp_path, input_file=str(path), task_name="DOS")
    result.file_manifest = FileManifest(
        input_path=path,
        input_members=(FileEntry(path, version=original),), input_declarations=None,
        outputs=OutputFiles(declarations=None, members=(FileEntry(path, version=final),),
                            captured_at="2026-11-26T00:00:00+00:00"),
    )
    result.files.add_file("DATA", str(path))

    assert result_file_version(result, path) == final
    assert result_file_version(result, path, original_input=True) == original
    assert result.files["DATA"].is_current()
    assert not result.files["input"].is_current()
    assert result.input_parameters_file is None
