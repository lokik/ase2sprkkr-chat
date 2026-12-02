"""ResultLoader discovery, caching and per-file provenance."""
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from kkrunner.files import FileEntry, FileManifest, FileOperations, FileVersion, OutputFiles
from ase2sprkkr.outputs import FileAttribution, ResultLoader
from ase2sprkkr.outputs.task_result import TaskResult


def test_association_uses_already_registered_converged_file(tmp_path):
    class ParsedSCF(TaskResult):
        produces_potential = True

        @property
        def potential_filename(self):
            pytest.fail("A registered potential does not need to be inferred again")

    output = tmp_path / "run.out"
    potential = tmp_path / "Fe.pot_new"
    output.write_text("parsed")
    potential.write_text("potential")
    result = ParsedSCF(None, None, tmp_path, output_file=output, task_name="SCF")
    result.files.add_file("converged", potential)
    ResultLoader().associate_result(result)
    assert result.files["converged"].is_current()


def test_associate_incomplete_result_records_file_provenance(tmp_path):
    output = tmp_path / "incomplete.out"
    output.write_text("partial output")
    result = TaskResult(None, None, tmp_path, output_file=output, task_name="DOS")

    assert ResultLoader().associate_result(result) is result
    assert result.files["output"].recorded_version.is_current(output)
    assert result.return_code is None


class _SCF(TaskResult):
    produces_potential = True

    @property
    def potential_filename(self):
        return str(Path(self.directory) / "Fe.pot_new")


class _DOS(TaskResult):
    @property
    def potential_filename(self):
        return str(Path(self.directory) / "Fe.pot_new")


def _output(path, *, scf=True):
    if scf:
        path.write_text(
            " * KKRSCF VERSION 9.7 *\nTASK = SCF\npot-file: Fe.pot_new\n"
        )
    else:
        path.write_text(" * KKRGEN VERSION 9.7 *\nTASK = DOS\n")
    return path


def test_loader_indexes_only_out_and_identifies_overwritten_scf(tmp_path, monkeypatch):
    potential = tmp_path / "Fe.pot_new"
    potential.write_text("current")
    first = _output(tmp_path / "older.out")
    second = _output(tmp_path / "newer.out")
    _output(tmp_path / "dos.out", scf=False)
    (tmp_path / "ignored.log").touch()
    os.utime(first, ns=(1_000_000_000, 1_000_000_000))
    os.utime(second, ns=(2_000_000_000, 2_000_000_000))

    reads = []

    def parse(_cls, path, *, on_files_parsed=None):
        reads.append(Path(path))
        cls = _DOS if Path(path).name == "dos.out" else _SCF
        return cls(None, None, tmp_path, output_file=path,
                   task_name="DOS" if cls is _DOS else "SCF")

    monkeypatch.setattr(TaskResult, "_parse_file", classmethod(parse))
    loader = ResultLoader()
    assert [p.name for p in loader.find_outputs(tmp_path)] == [
        "dos.out", "newer.out", "older.out",
    ]
    batch = loader.load_files((first, second, tmp_path / "dos.out"))
    assert not batch.failures
    older, newer, dos = batch.results
    assert older.files["converged"].attribution is FileAttribution.NOT_THIS_RESULT
    assert older.files["converged"].attributed_to == second.resolve()
    assert newer.files["converged"].attribution is FileAttribution.LIKELY
    assert dos.files["potential"].attribution is FileAttribution.LIKELY
    with pytest.raises(OSError, match="Result file"):
        older.require_current_file(potential)
    companion = loader.companion_scf(dos)
    assert companion.output_file == newer.output_file
    assert companion.files["converged"].is_current()
    assert len(reads) == 4


def test_scf_claims_reuse_observed_potfil_across_queries(tmp_path, monkeypatch):
    first = _output(tmp_path / "first.out")
    second = _output(tmp_path / "second.out")
    second.write_bytes(second.read_bytes().replace(b"Fe.pot_new", b"Other.pot_new"))
    _output(tmp_path / "dos.out", scf=False)
    real_open = Path.open
    reads = []

    def observe(path, *args, **kwargs):
        reads.append(path)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", observe)
    loader = ResultLoader()
    assert loader.scf_claims(tmp_path, tmp_path / "Fe.pot_new") == (first,)
    assert loader.scf_claims(tmp_path, tmp_path / "Other.pot_new") == (second,)
    assert loader.scf_claims(tmp_path, tmp_path / "absent.pot_new") == ()
    assert sorted(reads) == sorted((first, second, tmp_path / "dos.out"))


def test_tied_scf_mtimes_are_unknown(tmp_path, monkeypatch):
    (tmp_path / "Fe.pot_new").write_text("data")
    first = _output(tmp_path / "one.out")
    second = _output(tmp_path / "two.out")
    for path in (first, second):
        os.utime(path, ns=(1_000_000_000, 1_000_000_000))

    monkeypatch.setattr(
        TaskResult, "_parse_file",
        classmethod(lambda _cls, path, *, on_files_parsed=None:
                    _SCF(None, None, tmp_path, output_file=path, task_name="SCF")),
    )
    results = ResultLoader.load_directory(tmp_path).results
    assert len(results) == 2
    assert all(r.files["converged"].attribution is FileAttribution.UNKNOWN
               for r in results)


def test_historical_hash_is_stronger_than_mtime_heuristic(tmp_path, monkeypatch):
    potential = tmp_path / "Fe.pot_new"
    potential.write_text("original")
    old = _output(tmp_path / "old.out")
    new = _output(tmp_path / "new.out")
    os.utime(old, ns=(1_000_000_000, 1_000_000_000))
    os.utime(new, ns=(2_000_000_000, 2_000_000_000))
    version = FileVersion.capture(potential, require_digest=True)

    def parse(_cls, path, *, on_files_parsed=None):
        result = _SCF(None, None, tmp_path, output_file=path, task_name="SCF")
        if Path(path) == old:
            result.run_record = SimpleNamespace(
                files=FileManifest(outputs=OutputFiles(
                    declarations=None,
                members=(FileEntry(path, version=FileVersion.capture(path)),
                         FileEntry(potential, version=version)),
                stdout_index=0, captured_at="historical",
                ))
            )
            result.files.add_file("converged", potential)
        return result

    monkeypatch.setattr(TaskResult, "_parse_file", classmethod(parse))
    loader = ResultLoader()
    old_result = loader.load_file(old)
    option = old_result.files["converged"]
    assert option.attribution is FileAttribution.VERIFIED
    assert option.recorded_version == version
    potential.write_text("overwritten")
    # Querying the existing result must not keep claiming VERIFIED bytes.
    assert option.attribution is FileAttribution.NOT_THIS_RESULT
    assert option.attribution_evidence == "recorded_version_changed"
    loader.load_file(old)
    assert option.attribution is FileAttribution.NOT_THIS_RESULT
    potential.write_text("original")
    assert option.attribution is FileAttribution.VERIFIED


def test_file_attribution_reset_when_repointed(tmp_path):
    (tmp_path / "old.pot").write_text("old")
    (tmp_path / "other.pot").write_text("other")
    result = TaskResult(None, None, tmp_path, task_name="DOS")
    file = result.files.add_file("potential", "old.pot")
    file.set_attribution(FileAttribution.LIKELY, evidence="native_input")
    assert result.files.add_file("potential", "old.pot") is file
    assert file.attribution is FileAttribution.LIKELY
    # The option already stores a canonical absolute FilePath. A second
    # registration with a different spelling of the *same* path is not a
    # change of file identity and must preserve the association.
    result.files.add_file("potential", str(tmp_path / "old.pot"))
    assert file.attribution is FileAttribution.LIKELY
    result.files.add_file("potential", "other.pot")
    assert file.attribution is FileAttribution.UNKNOWN
    file.set_attribution(FileAttribution.LIKELY, evidence="repointed")
    file.set(str(tmp_path / "other.pot"))
    assert file.attribution is FileAttribution.LIKELY
    file.set("third.pot")
    assert file.attribution is FileAttribution.UNKNOWN


def test_explicit_import_reads_changed_input_without_changing_history(tmp_path, monkeypatch):
    output = _output(tmp_path / "dos.out", scf=False)
    inp = tmp_path / "dos.inp"
    inp.write_text("old")
    reads = []

    def parse(_cls, path, *, on_files_parsed=None):
        reads.append(path)
        result = TaskResult(None, None, tmp_path, output_file=path,
                            input_file=inp, task_name="DOS")
        on_files_parsed(result)
        return result

    monkeypatch.setattr(TaskResult, "_parse_file", classmethod(parse))
    loader = ResultLoader()
    original = loader.load_file(output)
    assert len(reads) == 1
    inp.write_text("newer input parameters")
    loader.file_operations.invalidate()
    changed = loader.load_file(output)
    assert changed is not original
    assert not original.files["input"].is_current()
    assert len(reads) == 2


def test_batch_preserves_good_results_after_one_bad_file(tmp_path, monkeypatch):
    valid = _output(tmp_path / "valid.out", scf=False)
    missing = tmp_path / "missing.out"
    monkeypatch.setattr(
        TaskResult, "_parse_file",
        classmethod(lambda _cls, path, *, on_files_parsed=None:
                    TaskResult(None, None, tmp_path, output_file=path, task_name="DOS")),
    )
    batch = ResultLoader().load_files((missing, valid))
    assert len(batch.results) == 1
    assert batch.results[0].task_name == "dos"
    assert len(batch.failures) == 1
    assert batch.failures[0].path == missing


@pytest.mark.parametrize("tie", (False, True))
def test_companion_ignores_header_false_positive_and_tries_older(tmp_path, monkeypatch, tie):
    potential = tmp_path / "Fe.pot_new"
    potential.write_text("current")
    consumer = _output(tmp_path / "dos.out", scf=False)
    correct = _output(tmp_path / "correct.out")
    misleading = _output(tmp_path / "misleading.out")
    os.utime(correct, ns=(1_000_000_000, 1_000_000_000))
    os.utime(misleading, ns=(2_000_000_000, 2_000_000_000))
    if tie:
        tied = _output(tmp_path / "tied.out")
        os.utime(tied, ns=(1_000_000_000, 1_000_000_000))

    class OtherSCF(_SCF):
        @property
        def potential_filename(self):
            return str(tmp_path / "other.pot_new")

    reads = []

    def parse(_cls, path, *, on_files_parsed=None):
        reads.append(Path(path).name)
        if Path(path) == consumer:
            kind = _DOS
        elif Path(path) == misleading:
            kind = OtherSCF
        else:
            kind = _SCF
        return kind(None, None, tmp_path, output_file=path,
                    task_name="DOS" if kind is _DOS else "SCF")

    monkeypatch.setattr(TaskResult, "_parse_file", classmethod(parse))
    loader = ResultLoader()
    dos = loader.load_file(consumer)
    found = loader.companion_scf(dos)
    if tie:
        assert found is None
        assert reads == ["dos.out", "misleading.out"]
    else:
        assert Path(found.path_to("output")) == correct.resolve()
        assert reads == ["dos.out", "misleading.out", "correct.out"]


def test_companion_rejects_disagreement_between_registered_file_and_result(tmp_path, monkeypatch):
    potential = tmp_path / "Fe.pot_new"
    potential.write_text("current")
    consumer = _output(tmp_path / "dos.out", scf=False)
    scf = _output(tmp_path / "scf.out")

    def parse(_cls, path, *, on_files_parsed=None):
        kind = _DOS if Path(path) == consumer else _SCF
        result = kind(None, None, tmp_path, output_file=path,
                      task_name="DOS" if kind is _DOS else "SCF")
        if kind is _SCF:
            result.files.add_file("converged", "wrong.pot_new")
        return result

    monkeypatch.setattr(TaskResult, "_parse_file", classmethod(parse))
    loader = ResultLoader()
    assert loader.companion_scf(loader.load_file(consumer)) is None


def test_historical_missing_file_is_unknown_not_wrong_result(tmp_path, monkeypatch):
    potential = tmp_path / "Fe.pot_new"
    potential.write_text("original")
    output = _output(tmp_path / "scf.out")
    captured = FileVersion.capture(potential, require_digest=True)

    def parse(_cls, path, *, on_files_parsed=None):
        result = _SCF(None, None, tmp_path, output_file=path, task_name="SCF")
        result.run_record = SimpleNamespace(files=FileManifest(
            outputs=OutputFiles(
                declarations=None,
                members=(FileEntry(path, version=FileVersion.capture(path)),
                         FileEntry(potential, version=captured)),
                stdout_index=0, captured_at="historical",
            ),
        ))
        result.files.add_file("converged", potential)
        return result

    monkeypatch.setattr(TaskResult, "_parse_file", classmethod(parse))
    result = ResultLoader().load_file(output)
    entry = result.files["converged"]
    assert entry.attribution is FileAttribution.VERIFIED

    potential.unlink()
    assert entry.attribution is FileAttribution.UNKNOWN
    assert entry.attribution_evidence == "recorded_file_missing"
    assert not entry.is_current()

    potential.write_text("overwritten")
    assert entry.attribution is FileAttribution.NOT_THIS_RESULT


def test_imported_result_refuses_potential_modified_after_loading(tmp_path, monkeypatch):
    potential = tmp_path / "Fe.pot_new"
    potential.write_text("at import")
    output = _output(tmp_path / "scf.out")
    monkeypatch.setattr(
        TaskResult, "_parse_file",
        classmethod(lambda _cls, path, *, on_files_parsed=None:
                    _SCF(None, None, tmp_path, output_file=path, task_name="SCF")),
    )
    result = ResultLoader().load_file(output)
    file = result.files["converged"]
    assert file.attribution is FileAttribution.LIKELY
    assert result.file_is_current(potential)

    potential.write_text("later modification")
    assert file.attribution is FileAttribution.UNKNOWN
    assert not file.is_current()
    assert not result.file_is_current(potential)
    with pytest.raises(OSError, match="Result file"):
        result.require_current_file(potential)


def test_overwritten_scf_does_not_capture_wrong_potential_as_history(tmp_path, monkeypatch):
    from ase2sprkkr.outputs.file_provenance import manifest_file_version, result_file_manifest

    potential = tmp_path / "Fe.pot_new"
    potential.write_text("current")
    older = _output(tmp_path / "old.out")
    newer = _output(tmp_path / "new.out")
    os.utime(older, ns=(1_000_000_000, 1_000_000_000))
    os.utime(newer, ns=(2_000_000_000, 2_000_000_000))
    monkeypatch.setattr(
        TaskResult, "_parse_file",
        classmethod(lambda _cls, path, *, on_files_parsed=None:
                    _SCF(None, None, tmp_path, output_file=path, task_name="SCF")),
    )
    old_result = ResultLoader().load_file(older)
    option = old_result.files["converged"]
    assert option.attribution_details() == (FileAttribution.NOT_THIS_RESULT, "newer_scf_stdout")
    assert not option.is_current()
    assert manifest_file_version(old_result.file_manifest, potential) is None


def test_historical_missing_potential_retains_recorded_version(tmp_path, monkeypatch):
    from ase2sprkkr.outputs.file_provenance import manifest_file_version

    potential = tmp_path / "Fe.pot_new"
    potential.write_text("historical")
    output = _output(tmp_path / "historical.out")
    captured = FileVersion.capture(potential, require_digest=True)
    def parse(_cls, path, *, on_files_parsed=None):
        result = _SCF(None, None, tmp_path, output_file=path, task_name="SCF")
        result.run_record = SimpleNamespace(files=FileManifest(
            outputs=OutputFiles(
                declarations=None,
                members=(FileEntry(path, version=FileVersion.capture(path)),
                         FileEntry(potential, version=captured)),
                stdout_index=0, captured_at="historical",
            ),
        ))
        result.files.add_file("converged", potential)
        return result
    monkeypatch.setattr(TaskResult, "_parse_file", classmethod(parse))
    result = ResultLoader().load_file(output)
    potential.unlink()
    assert manifest_file_version(result_file_manifest(result), potential) == captured


def test_explicit_import_can_discover_repaired_input(tmp_path, monkeypatch):
    output = _output(tmp_path / "dos.out", scf=False)
    inp = tmp_path / "dos.inp"
    inp.write_text("invalid input")
    reads = []

    def parse_output(_cls, path, *, on_files_parsed=None):
        reads.append(path)
        result = _DOS(None, None, tmp_path, output_file=path, task_name="DOS")
        on_files_parsed(result)
        if len(reads) == 1:
            inp.write_text("repaired native input")
        return result

    monkeypatch.setattr(TaskResult, "_parse_file", classmethod(parse_output))
    loader = ResultLoader()

    def parse_input(path):
        from ase2sprkkr.input_parameters.input_parameters import NativeInputError
        if inp.read_text() == "invalid input":
            raise NativeInputError("invalid input")
        from ase2sprkkr import InputParameters
        return InputParameters.create("DOS"), loader.file_operations.fingerprint(path)

    monkeypatch.setattr(loader, "_parse_input", parse_input)
    first = loader.load_file(output)
    assert "input" not in first.files

    loader.file_operations.invalidate()
    second = loader.load_file(output)
    assert second is not first
    assert Path(second.path_to("input")) == inp
    assert "input" not in first.files
    assert len(reads) == 2


def test_explicit_import_captures_replaced_potential(tmp_path, monkeypatch):
    potential = tmp_path / "Fe.pot_new"
    potential.write_text("before")
    output = _output(tmp_path / "scf.out")
    reads = []

    def parse(_cls, path, *, on_files_parsed=None):
        reads.append(path)
        return _SCF(None, None, tmp_path, output_file=path, task_name="SCF")

    monkeypatch.setattr(TaskResult, "_parse_file", classmethod(parse))
    loader = ResultLoader()
    first = loader.load_file(output)
    assert len(reads) == 1
    potential.write_text("after rewrite")
    loader.file_operations.invalidate()
    second = loader.load_file(output)
    assert second is not first
    assert len(reads) == 2
    assert second.files["converged"].attribution is FileAttribution.LIKELY
    assert not first.files["converged"].is_current()


def test_retained_result_does_not_keep_entire_loader_alive(tmp_path, monkeypatch):
    import gc
    import weakref
    from ase2sprkkr import InputParameters

    output = _output(tmp_path / "dos.out", scf=False)
    inp = tmp_path / "dos.inp"
    parameters = InputParameters.create("DOS")
    parameters.CONTROL.DATASET = "original"
    inp.write_text(parameters.to_string(validate=False))

    def parse(_cls, path, *, on_files_parsed):
        result = _DOS(None, None, tmp_path, output_file=path, task_name="DOS")
        on_files_parsed(result)
        return result

    monkeypatch.setattr(TaskResult, "_parse_file", classmethod(parse))
    loader = ResultLoader()
    result = loader.load_file(output)
    assert result.input_parameters_file == str(inp)
    assert result.input_parameters.CONTROL.DATASET() == "original"
    assert "_input_cache" not in vars(result)

    loader_ref = weakref.ref(loader)
    del loader
    gc.collect()
    assert loader_ref() is None

    # The parsed parameters are detached and remain usable without a loader.
    inp.write_text("overwritten after import")
    assert result.input_parameters.CONTROL.DATASET() == "original"


def test_standalone_from_file_uses_a_new_loader_each_time(tmp_path, monkeypatch):
    from ase2sprkkr import InputParameters

    output = _output(tmp_path / "dos.out", scf=False)
    native_input = tmp_path / "dos.inp"
    parameters = InputParameters.create("DOS")
    parameters.CONTROL.DATASET = "fresh"
    native_input.write_text(parameters.to_string(validate=False))

    def parse(_cls, path, *, on_files_parsed):
        result = _DOS(None, None, tmp_path, output_file=path, task_name="DOS")
        on_files_parsed(result)
        return result

    monkeypatch.setattr(TaskResult, "_parse_file", classmethod(parse))
    first = TaskResult.from_file(output)
    second = TaskResult.from_file(output)

    assert first is not second
    assert first.input_parameters is not second.input_parameters
    assert first.input_parameters_file == second.input_parameters_file == str(native_input)
    assert first.input_parameters.CONTROL.DATASET() == "fresh"
    assert "_input_cache" not in vars(first)


@pytest.mark.parametrize(("task", "native_task", "matches"), (
    ("DOS", "DOS", True), ("BSFEK", "BSF", True), ("BSFKK", "BSF", True),
    ("SCF", "DOS", False),
))
def test_native_input_is_available_after_files_header(tmp_path, monkeypatch, task, native_task, matches):
    from ase2sprkkr import InputParameters

    output = _output(tmp_path / "dos.out", scf=False)
    native_input = tmp_path / "dos.inp"
    parameters = InputParameters.create(task)
    parameters.CONTROL.POTFIL = "Fe.pot"
    parameters.CONTROL.DATASET = "prepared"
    native_input.write_text(parameters.to_string(validate=False))
    observed = []

    def parse(_cls, path, *, on_files_parsed=None):
        result = _DOS(None, None, tmp_path, output_file=path, task_name=native_task)
        assert result.input_parameters is None
        assert on_files_parsed is not None
        on_files_parsed(result)
        observed.append(result.input_parameters.CONTROL.DATASET() if matches else result.input_parameters)
        return result

    monkeypatch.setattr(TaskResult, "_parse_file", classmethod(parse))
    result = ResultLoader().load_file(output)
    assert observed == ["prepared" if matches else None]
    assert result.input_parameters_file == (str(native_input) if matches else None)
    assert result.task_name == (task if matches else native_task).lower()


def test_file_operations_cache_is_shared_by_nested_import(tmp_path, monkeypatch):
    first = _output(tmp_path / "one.out", scf=False)
    second = _output(tmp_path / "two.out", scf=False)
    operations = FileOperations()
    loader = ResultLoader(file_operations=operations)
    assert loader.file_operations is operations

    def parse(_cls, path, *, on_files_parsed=None):
        return _DOS(None, None, tmp_path, output_file=path, task_name="DOS")

    monkeypatch.setattr(TaskResult, "_parse_file", classmethod(parse))
    invalidations = []
    original_invalidate = operations.invalidate

    def invalidate():
        invalidations.append(1)
        original_invalidate()

    monkeypatch.setattr(operations, "invalidate", invalidate)
    batch = loader.load_files((first, second))
    assert len(batch.results) == 2
    assert not batch.failures
    # Neither nested nor independent calls may discard a supplied cache.
    assert len(invalidations) == 0

    assert loader.load_file(first) is not batch.results[0]
    assert len(invalidations) == 0


def test_file_operations_loader_preserves_cache_until_explicit_invalidation(tmp_path):
    loader = ResultLoader()
    first = _output(tmp_path / "first.out", scf=False)
    assert loader.find_outputs(tmp_path) == (first,)
    (tmp_path / "artifact.pot").write_bytes(b"ignore")
    second = _output(tmp_path / "second.out", scf=False)
    assert loader.find_outputs(tmp_path) == (first,)
    loader.file_operations.invalidate()
    assert loader.find_outputs(tmp_path) == (first, second)


def test_directory_scan_stats_only_candidate_files(tmp_path, monkeypatch):
    loader = ResultLoader()
    _output(tmp_path / "task.out", scf=False)
    (tmp_path / "task.inp").write_text("control")
    (tmp_path / "bulk.dat").write_bytes(b"unrelated")
    (tmp_path / "large.pot").write_bytes(b"unrelated")
    examined = []
    real_is_file = loader.file_operations.is_file

    def observe(path, *, refresh=False):
        examined.append(Path(path).name)
        return real_is_file(path, refresh=refresh)

    monkeypatch.setattr(loader.file_operations, "is_file", observe)
    assert [path.name for path in loader.find_outputs(tmp_path)] == ["task.out"]
    assert set(examined) == {"task.out", "task.inp"}


def test_loader_rejects_stdout_rewritten_while_parsing(tmp_path, monkeypatch):
    path = _output(tmp_path / "task.out", scf=False)

    def parse(_cls, output, *, on_files_parsed=None):
        Path(output).write_text("changed during parsing")
        return _DOS(None, None, tmp_path, output_file=output, task_name="DOS")

    monkeypatch.setattr(TaskResult, "_parse_file", classmethod(parse))
    with pytest.raises(RuntimeError, match="File changed after parsing"):
        ResultLoader().load_file(path)


def test_native_input_changed_during_parse_is_not_cached(tmp_path, monkeypatch):
    from ase2sprkkr.outputs import result_loader as module

    native_input = tmp_path / "calculation.inp"
    native_input.write_text("old")
    loader = ResultLoader()

    def mutate(_cls, path):
        native_input.write_text("changed during read")
        return SimpleNamespace(task_name="SCF")

    monkeypatch.setattr(module.input_parameters.InputParameters, "from_file", classmethod(mutate))
    with pytest.raises(RuntimeError, match="Native input changed during parsing"):
        loader._parse_input(native_input)

    # The old fingerprint's failed parse must not conceal a repaired input.
    monkeypatch.setattr(
        module.input_parameters.InputParameters,
        "from_file",
        classmethod(lambda _cls, path: SimpleNamespace(task_name="SCF")),
    )
    assert loader._parse_input(native_input)[0].task_name == "SCF"


def test_file_index_refreshes_symlink_target_without_parent_change(tmp_path):
    root = tmp_path / "results"
    root.mkdir()
    target = tmp_path / "target"
    target.mkdir()
    link = root / "linked.out"
    try:
        link.symlink_to(target / "linked.out")
    except OSError:
        pytest.skip("Symlinks not supported")
    loader = ResultLoader()
    assert loader.find_outputs(root) == ()
    before = root.stat()

    _output(target / "linked.out", scf=False)
    assert root.stat().st_mtime_ns == before.st_mtime_ns
    assert loader.find_outputs(root) == (link,)


def test_load_directory_scans_candidates_once_across_nested_calls(tmp_path, monkeypatch):
    from kkrunner.files import FileOperations

    first = _output(tmp_path / "first.out", scf=False)
    second = _output(tmp_path / "second.out", scf=False)
    (tmp_path / "irrelevant.dat").write_bytes(b"skip")
    scans = []
    original_listdir = FileOperations.listdir

    def listdir(self, directory, *, refresh=False):
        scans.append(Path(directory))
        return original_listdir(self, directory, refresh=refresh)

    monkeypatch.setattr(FileOperations, "listdir", listdir)
    monkeypatch.setattr(
        TaskResult,
        "_parse_file",
        classmethod(lambda _cls, path, *, on_files_parsed=None:
                    _DOS(None, None, tmp_path, output_file=path, task_name="DOS"))
    )
    batch = ResultLoader.load_directory(tmp_path)
    assert len(batch.results) == 2
    assert not batch.failures
    assert scans == [tmp_path]

def test_native_input_cache_is_caller_scoped(tmp_path, monkeypatch):
    from ase2sprkkr.outputs import result_loader as module

    native_input = tmp_path / "native.inp"
    native_input.write_text("initial")
    loader = ResultLoader()
    parsed = []

    def parse(_cls, path):
        value = Path(path).read_text()
        parsed.append(value)
        return SimpleNamespace(task_name="DOS", value=value)

    monkeypatch.setattr(module.input_parameters.InputParameters, "from_file", classmethod(parse))
    assert loader._parse_input(native_input)[0].value == "initial"
    native_input.write_text("modified")
    # This is an intentional cache: no automatic stat or parse on repeat.
    assert loader._parse_input(native_input)[0].value == "initial"
    assert parsed == ["initial"]

    loader.file_operations.invalidate()
    assert loader._parse_input(native_input)[0].value == "modified"
    assert parsed == ["initial", "modified"]


def test_run_record_without_available_manifest_never_adopts_scf_potential(tmp_path, monkeypatch):
    potential = tmp_path / "Fe.pot_new"
    potential.write_text("potential")
    output = _output(tmp_path / "historical.out")

    def parse(_cls, path, *, on_files_parsed=None):
        result = _SCF(None, None, tmp_path, output_file=path, task_name="SCF")
        result.run_record = SimpleNamespace(files=None)
        return result

    monkeypatch.setattr(TaskResult, "_parse_file", classmethod(parse))
    result = ResultLoader().load_file(output)
    option = result.files["converged"]
    assert option.attribution is FileAttribution.UNKNOWN
    assert not result.file_is_current(potential)


def test_late_file_requires_explicit_new_import(tmp_path, monkeypatch):
    output = _output(tmp_path / "dos.out", scf=False)
    potential = tmp_path / "Fe.pot_new"
    monkeypatch.setattr(TaskResult, "_parse_file", classmethod(
        lambda cls, path, **kwargs: _DOS(None, None, tmp_path, output_file=path, task_name="DOS")
    ))
    first = ResultLoader().load_file(output)
    manifest = first.file_manifest
    potential.write_text("now available")
    assert first.files["output"].is_current()
    assert not first.files["potential"].is_current()
    assert first.file_manifest is manifest
    second = ResultLoader().load_file(output)
    assert second.files["potential"].is_current()


def test_scf_ownership_is_recomputed_only_on_explicit_import(tmp_path, monkeypatch):
    (tmp_path / "Fe.pot_new").write_text("current potential")
    output = _output(tmp_path / "first.out")
    competitor = _output(tmp_path / "later.out", scf=False)
    os.utime(output, ns=(1_000_000_000, 1_000_000_000))
    os.utime(competitor, ns=(2_000_000_000, 2_000_000_000))
    monkeypatch.setattr(TaskResult, "_parse_file", classmethod(
        lambda cls, path, **kwargs: _SCF(None, None, tmp_path, output_file=path, task_name="SCF")
    ))
    first = ResultLoader().load_file(output)
    _output(competitor)
    os.utime(competitor, ns=(3_000_000_000, 3_000_000_000))
    assert first.files["converged"].is_current()
    second = ResultLoader().load_file(output)
    assert second.files["converged"].attribution is FileAttribution.NOT_THIS_RESULT
    assert second.files["converged"].attributed_to == competitor


@pytest.mark.parametrize("explicit_input", (True, False))
def test_input_rewrite_after_parse_cannot_adopt_new_version(tmp_path, monkeypatch, explicit_input):
    from ase2sprkkr.outputs import result_loader as module

    output = _output(tmp_path / "calc.out", scf=False)
    native_input = tmp_path / "calc.inp"
    native_input.write_text("original")
    monkeypatch.setattr(
        module.input_parameters.InputParameters, "from_file",
        classmethod(lambda cls, path: module.input_parameters.InputParameters.create("DOS")),
    )

    def parse(_cls, path, *, on_files_parsed):
        result = TaskResult(None, None, tmp_path, output_file=path,
                            input_file=native_input if explicit_input else None, task_name="DOS")
        on_files_parsed(result)
        assert result.files["input"].observed_version is not None
        native_input.write_text("replacement input")
        return result

    monkeypatch.setattr(TaskResult, "_parse_file", classmethod(parse))
    with pytest.raises(RuntimeError, match="File changed after parsing"):
        ResultLoader().load_file(output)


@pytest.mark.parametrize("error_type", (AttributeError, ValueError))
def test_input_discovery_propagates_programming_errors(tmp_path, monkeypatch, error_type):
    output = _output(tmp_path / "run.out", scf=False)
    native_input = tmp_path / "run.inp"
    native_input.write_text("external input")
    result = TaskResult(None, None, tmp_path, output_file=output,
                        input_file=native_input, task_name="DOS")
    loader = ResultLoader()

    def broken_parse(_path):
        raise error_type("broken parser contract")

    monkeypatch.setattr(loader, "_parse_input", broken_parse)
    with pytest.raises(error_type, match="broken parser contract"):
        loader.associate_result(result)


def test_declared_output_enrichment_propagates_programming_errors(tmp_path, monkeypatch):
    from ase2sprkkr import InputParameters

    output = _output(tmp_path / "dos.out", scf=False)
    native_input = tmp_path / "dos.inp"
    native_input.write_text(InputParameters.create("DOS").to_string(validate=False))
    result = TaskResult(None, None, tmp_path, output_file=output,
                        input_file=native_input, task_name="DOS")

    from ase2sprkkr.outputs import result_loader

    def broken_enrichment(*args, **kwargs):
        raise RuntimeError("broken output declarations")

    monkeypatch.setattr(result_loader, "register_declared_result_files", broken_enrichment)
    with pytest.raises(RuntimeError, match="broken output declarations"):
        ResultLoader().associate_result(result)


@pytest.mark.parametrize("error_type", (AttributeError, ValueError))
def test_optional_potential_does_not_hide_programming_errors(tmp_path, error_type):
    class BrokenResult(TaskResult):
        @property
        def potential_filename(self):
            raise error_type("broken potential contract")

    output = _output(tmp_path / "dos.out", scf=False)
    result = BrokenResult(None, None, tmp_path, output_file=output, task_name="DOS")
    with pytest.raises(error_type, match="broken potential contract"):
        ResultLoader().associate_result(result)

def test_file_declarations_do_not_hide_registry_errors(tmp_path, monkeypatch):
    from ase2sprkkr import InputParameters
    from ase2sprkkr.outputs.file_provenance import task_file_declarations

    parameters = InputParameters.create("DOS")
    result = TaskResult(parameters, None, tmp_path, task_name="DOS")

    def broken_lookup(_self):
        raise RuntimeError("broken task registry")

    monkeypatch.setattr(InputParameters, "task_definition_required", broken_lookup)
    with pytest.raises(RuntimeError, match="broken task registry"):
        task_file_declarations(result)


def test_invalid_native_input_remains_optional(tmp_path):
    output = _output(tmp_path / "dos.out", scf=False)
    native_input = tmp_path / "dos.inp"
    native_input.write_text("TASK\n  TASK=INVALID_TASK_SELECTOR\n")
    result = TaskResult(None, None, tmp_path, output_file=output, task_name="DOS")
    assert ResultLoader().associate_result(result) is result
    assert "input" not in result.files


def test_restored_historical_output_uses_manifest_content_identity(tmp_path):
    output = _output(tmp_path / "calc.out", scf=False)
    recorded = FileVersion.capture(output, require_digest=True)
    data = output.read_bytes()
    replacement = tmp_path / "replacement"
    replacement.write_bytes(data)
    replacement.replace(output)
    result = TaskResult(None, None, tmp_path, output_file=output, task_name="DOS")
    result.file_manifest = FileManifest(
        outputs=OutputFiles(declarations=None, members=(FileEntry(output, version=recorded),),
                            stdout_index=0, captured_at="historical"),
    )
    loader = ResultLoader()
    loader.associate_result(result)
    assert result.files["output"].is_current()
    output.write_text("changed")
    assert not result.files["output"].is_current()


def test_historical_input_uses_manifest_even_when_missing(tmp_path, monkeypatch):
    output = _output(tmp_path / "calc.out", scf=False)
    original = tmp_path / "original.inp"
    original.write_text("historical input")
    captured = FileVersion.capture(original, require_digest=True)
    original.unlink()
    (tmp_path / "calc.inp").write_text("unrelated input")
    result = TaskResult(None, None, tmp_path, output_file=output, task_name="DOS")
    result.file_manifest = FileManifest(
        input_path=original, input_members=(FileEntry(original, version=captured),),
        input_declarations=None,
        outputs=OutputFiles(declarations=None, members=(FileEntry(output, version=FileVersion.capture(output)),),
                            stdout_index=0, captured_at="historical"),
    )
    loader = ResultLoader()
    monkeypatch.setattr(loader, "_directory", lambda path: pytest.fail("Historical input discovery scanned directory"))
    loader.associate_result(result)
    assert Path(result.path_to("input")) == original
    assert result.input_parameters is None


def test_unrelated_historical_file_change_does_not_invalidate_stdout(tmp_path):
    output = _output(tmp_path / "calc.out", scf=False)
    auxiliary = tmp_path / "auxiliary.dat"
    auxiliary.write_text("original")
    result = TaskResult(None, None, tmp_path, output_file=output, task_name="DOS")
    result.files.add_file("auxiliary", auxiliary)
    ResultLoader().associate_result(result)
    auxiliary.unlink()
    assert result.files["output"].is_current()
    assert not result.files["auxiliary"].is_current()


def test_import_uses_one_membership_selection(tmp_path, monkeypatch):
    from ase2sprkkr import InputParameters, ResultLoader
    from ase2sprkkr.outputs.task_result import TaskResult
    from kkrunner.files import availability

    output = tmp_path / "run.out"
    output.write_text("output")
    parameters = InputParameters.create("DOS")
    parameters.CONTROL.DATASET = "Fe"
    parameters.CONTROL.POTFIL = "Fe.pot"
    (tmp_path / "Fe_DOS.dos").write_text("DOS")
    result = TaskResult(parameters, None, tmp_path, output_file=output, task_name="DOS")

    actual = availability.observe_members
    requests = []

    def observe(batch, **kwargs):
        requests.append(tuple(batch))
        return actual(batch, **kwargs)

    monkeypatch.setattr(availability, "observe_members", observe)
    observed = FileVersion.capture(output, digest=False)
    current = FileVersion.is_current
    checks = []

    def inspect(version, path):
        checks.append(Path(path))
        return current(version, path)

    monkeypatch.setattr(FileVersion, "is_current", inspect)
    assert ResultLoader().associate_result(result, output_version=observed) is result
    assert output not in checks
    assert len(requests) == 1
    assert result.file_manifest.outputs.captured_at is not None
    assert result.files["DOS"].is_current()
    assert result.files["DOS"].observed_version is None
    assert result.run_record is None


@pytest.mark.parametrize("observed_first", (True, False))
def test_import_preserves_earlier_observation_across_parser_aliases(tmp_path, observed_first):
    from ase2sprkkr.outputs import FileAttribution

    path = tmp_path / "source.dat"
    path.write_text("original")
    observed = FileVersion.capture(path, digest=False)
    path.write_text("replacement")
    result = TaskResult(None, None, tmp_path, task_name="DOS")
    for name in (("parsed", "alias") if observed_first else ("alias", "parsed")):
        item = result.files.add_file(name, path)
        if name == "parsed":
            item.set_attribution(FileAttribution.LIKELY, observed_version=observed)

    with pytest.raises(RuntimeError, match="File changed after parsing"):
        ResultLoader().associate_result(result)
    assert result.file_manifest is None


def test_raw_potential_cache_replaces_old_version(tmp_path, monkeypatch):
    import gc
    import weakref
    from ase2sprkkr import Potential

    class Parsed:
        def __init__(self, path):
            self.contents = Path(path).read_text()

    path = tmp_path / "source.pot"
    path.write_text("first")
    monkeypatch.setattr(Potential, "from_file", classmethod(
        lambda cls, path, **kwargs: Parsed(path)))
    loader = ResultLoader()
    old = weakref.ref(loader.potential(path))
    assert old().contents == "first"
    path.write_text("second version")
    assert loader.potential(path).contents == "second version"
    gc.collect()
    assert old() is None
