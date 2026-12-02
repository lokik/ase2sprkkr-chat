"""Ownership and single-pass validation for per-result file attribution."""

from types import SimpleNamespace

import pytest

from kkrunner.files import FileEntry, FileManifest, FileVersion, OutputFiles

from ase2sprkkr.outputs import FileAttribution, TaskResult


def test_registered_file_checked_once_for_each_public_operation(tmp_path, monkeypatch):
    path = tmp_path / "current.dat"
    path.write_text("original")
    result = TaskResult(None, None, tmp_path, task_name="DOS")
    option = result.files.add_file("current", path)
    observed = FileVersion.capture(path, digest=False)
    option.set_attribution(FileAttribution.LIKELY, observed_version=observed)

    actual_state = FileVersion.state
    checks = []

    def counted_state(self, path):
        if self is observed:
            checks.append(self)
        return actual_state(self, path)

    monkeypatch.setattr(FileVersion, "state", counted_state)

    for operation, expected in (
        (lambda: result.file_is_current(path), True),
        (lambda: result.require_current_file(path), None),
        (option.require_current, str(path)),
        (option.is_current, True),
        (option.attribution_details, (FileAttribution.LIKELY, None)),
    ):
        checks.clear()
        assert operation() == expected
        assert len(checks) == 1
    checks.clear()
    actions, reason = option.actions_with_reason()
    assert "open" in actions and reason is None
    assert len(checks) == 1


@pytest.mark.parametrize("attribution, evidence, owner", [
    (FileAttribution.NOT_THIS_RESULT, "newer_scf_stdout", "newer.out"),
    (FileAttribution.UNKNOWN, "scf_mtime_tie_or_unreadable", None),
])
def test_rejected_scf_attribution(tmp_path, attribution, evidence, owner):
    path = tmp_path / "Fe.pot_new"
    path.write_text("potential")
    result = TaskResult(None, None, tmp_path, task_name="SCF")
    option = result.files.add_file("converged", path)
    attributed_to = tmp_path / owner if owner else None
    option.set_attribution(attribution, evidence=evidence, attributed_to=attributed_to,
                           observed_version=FileVersion.capture(path, digest=False))
    assert option.attribution is attribution
    assert option.attributed_to == attributed_to
    assert not option.is_current()
    assert not result.file_is_current(path)
    for check in (option.require_current, lambda: result.require_current_file(path)):
        with pytest.raises(OSError, match="Result file"):
            check()


@pytest.mark.parametrize("digest", (False, True))
@pytest.mark.parametrize("registered", (False, True))
def test_historical_file_uses_manifest_proof(tmp_path, digest, registered):
    path = tmp_path / "saved.dat"
    path.write_text("old")
    version = FileVersion.capture(path, require_digest=digest, digest=digest)
    manifest = FileManifest(outputs=OutputFiles(
        declarations=None, members=(FileEntry(path, version=version),),
        captured_at="2026-11-22T00:00:00+00:00",
    ))
    result = TaskResult(None, None, tmp_path, task_name="DOS")
    result.run_record = SimpleNamespace(files=manifest)
    option = result.files.add_file("saved", path) if registered else None
    assert result.file_is_current(path)
    result.require_current_file(path)
    if registered:
        assert option.is_current()
        assert option.attribution is (FileAttribution.VERIFIED if digest else FileAttribution.LIKELY)
        if digest:
            assert option.attribution_evidence == "run_manifest_digest"
    path.write_text("overwritten")
    assert not result.file_is_current(path)
    with pytest.raises(OSError, match="Result file"):
        result.require_current_file(path)
    if registered:
        assert option.actions_with_reason() == (("open_directory",), "recorded_version_changed")
        assert not option.is_current()
    path.unlink()
    if registered:
        assert option.recorded_version is version
        assert option.actions_with_reason() == (("open_directory",), "recorded_file_missing")
        with pytest.raises(OSError, match="Result file"):
            option.require_current()


@pytest.mark.parametrize("captured", [False, True])
def test_unrecorded_historical_file_cannot_adopt_new_bytes(tmp_path, captured):
    path = tmp_path / "unknown.dat"
    path.write_text("fresh data")
    result = TaskResult(None, None, tmp_path, task_name="DOS")
    result.run_record = SimpleNamespace(
        files=FileManifest(outputs=OutputFiles(declarations=None, captured_at="2026-11-22T00:00:00+00:00"))
        if captured else None,
    )
    option = result.files.add_file("unknown", path)
    assert option.recorded_version is None

    assert option.attribution is FileAttribution.UNKNOWN
    assert option.attribution_evidence == "not_in_manifest"
    assert not option.is_current()
    with pytest.raises(OSError, match="Result file"):
        option.require_current()




def test_observed_version_fences_against_later_rewrites(tmp_path):
    path = tmp_path / "potential.dat"
    path.write_text("original")
    result = TaskResult(None, None, tmp_path, task_name="SCF")
    option = result.files.add_file("potential", path)
    option.set_attribution(
        FileAttribution.LIKELY, evidence="output_or_input_reference",
        observed_version=FileVersion.capture(path, digest=False),
    )
    assert option.attribution is FileAttribution.LIKELY
    path.write_text("rewritten contents")
    assert option.attribution is FileAttribution.UNKNOWN
    assert option.attribution_evidence == "observed_version_changed"
    assert not option.is_current()
    with pytest.raises(OSError, match="Result file"):
        result.require_current_file(path)


def test_currentness_checks_do_not_reenter_owner(tmp_path, monkeypatch):
    path = tmp_path / "result.dat"
    path.write_text("available")
    result = TaskResult(None, None, tmp_path, task_name="DOS")
    option = result.files.add_file("result", path)

    def owner_cannot_decide(_path):
        raise AssertionError("File option must not call TaskResult.file_is_current")

    monkeypatch.setattr(result, "file_is_current", owner_cannot_decide)
    assert option.is_current()
    assert option.require_current() == str(path)




def test_missing_unversioned_file_has_unknown_current_attribution(tmp_path):
    path = tmp_path / "unversioned.dat"
    path.write_bytes(b"temporary")
    result = TaskResult(None, None, tmp_path, task_name="DOS")
    option = result.files.add_file("auxiliary", path)
    assert option.attribution_details() == (FileAttribution.UNKNOWN, None)
    assert "open" in option.actions()
    assert option.recorded_version is None
    assert option.observed_version is None
    assert option.attributed_to is None
    option.set_attribution(FileAttribution.LIKELY, evidence="manual_reference")
    assert option.attribution is FileAttribution.LIKELY
    path.unlink()
    assert option.attribution is FileAttribution.UNKNOWN
    assert option.attribution_evidence == "missing"
    assert option.actions() == ("open_directory",)




def test_specific_result_file_action_uses_its_own_role(tmp_path, monkeypatch):
    from ase2sprkkr import result_files

    path = tmp_path / "shared.agr"
    path.write_text("@type xy\\n0 1\\n&\\n")
    result = TaskResult(None, None, tmp_path, task_name="SCF")
    valid = result.files.add_file("input_plot", path)
    rejected = result.files.add_file("output_plot", path)
    valid.set_attribution(FileAttribution.LIKELY, observed_version=FileVersion.capture(path, digest=False))
    rejected.set_attribution(FileAttribution.NOT_THIS_RESULT, evidence="newer_scf_stdout")
    assert valid.is_current()
    assert not rejected.is_current()
    assert not result.file_is_current(path)
    with pytest.raises(OSError, match="Result file"):
        result.require_current_file(path)

    parsed = object()
    monkeypatch.setattr(result_files, "read_plottable_file", lambda *_args, **_kwargs: parsed)
    assert result.parse_result_file(valid) is parsed
    with pytest.raises(OSError, match="Result file"):
        result.parse_result_file(rejected)


def test_verified_label_without_content_proof_is_only_likely(tmp_path):
    path = tmp_path / "unverified.dat"
    path.write_bytes(b"bytes")
    result = TaskResult(None, None, tmp_path, task_name="DOS")
    option = result.files.add_file("unverified", path)
    for observed in (None, FileVersion.capture(path, digest=False)):
        option.set_attribution(FileAttribution.VERIFIED, observed_version=observed)
        assert option.attribution is FileAttribution.LIKELY
        assert option.is_current()
    path.write_bytes(b"modified longer")
    assert option.attribution_details() == (FileAttribution.UNKNOWN, "observed_version_changed")
    assert not option.is_current()


def test_directory_snapshot_cannot_validate_a_file_option(tmp_path):
    folder = tmp_path / "output"
    folder.mkdir()
    result = TaskResult(None, None, tmp_path, task_name="DOS")
    option = result.files.add_file("unexpected", folder)
    option.set_attribution(
        FileAttribution.LIKELY,
        observed_version=FileVersion.capture(folder, digest=False),
    )
    assert option.attribution is FileAttribution.UNKNOWN
    assert option.attribution_evidence == "not_regular_file"
    assert not option.is_current()
    # Directory navigation does not read or validate the rejected file bytes.
    assert option.actions() == ("open_directory",)


def test_parse_result_file_rejects_foreign_file_option(tmp_path):
    path = tmp_path / "a.agr"
    path.write_text("@type xy\\n0 1\\n&\\n")
    owner = TaskResult(None, None, tmp_path, task_name="SCF")
    other = TaskResult(None, None, tmp_path, task_name="DOS")
    foreign = other.files.add_file("plot", path)
    with pytest.raises(ValueError, match="belong to this TaskResult"):
        owner.parse_result_file(foreign)


@pytest.mark.parametrize("source", ("none", "provided", "lazy", "replaced", "registered", "overwritten"))
def test_nexus_export_uses_known_input_and_checks_file_once(tmp_path, monkeypatch, source):
    from ase2sprkkr import InputParameters, result_files

    initial = InputParameters.create("ARPES") if source in ("provided", "lazy", "replaced") else None
    native = tmp_path / "run.inp"
    native.write_text("native input")
    result = TaskResult(initial if source != "lazy" else None, None, tmp_path,
                        input_file=native, task_name="ARPES")
    monkeypatch.setattr(InputParameters, "from_file", classmethod(lambda cls, path: initial))
    if source == "lazy":
        assert result.known_input_parameters is None
        assert result.input_parameters is initial
    expected = InputParameters.create("ARPES") if source == "replaced" else initial
    if source == "replaced":
        result.input_parameters = expected
    if source not in ("registered", "overwritten"):
        native.unlink()

    spectrum = tmp_path / "data.agr"
    spectrum.touch()
    option = result.files.add_file("spectrum", spectrum)
    version = FileVersion.capture(spectrum, digest=False)
    option.set_attribution(FileAttribution.LIKELY, observed_version=version)
    monkeypatch.setattr(result_files, "read_plottable_file", lambda *args, **kwargs:
                        SimpleNamespace(to_nexus=lambda dest, **kw: (dest, kw)))
    if source == "overwritten":
        result.file_manifest = FileManifest(
            input_path=native, input_declarations=None,
            input_members=(FileEntry(native, version=FileVersion.capture(native, require_digest=True)),),
            outputs=OutputFiles(declarations=None, members=(FileEntry(spectrum, version=version),),
                                captured_at="2026-11-22T00:00:00+00:00"),
        )
        native.write_text("replacement input bytes")
    original_state = FileVersion.state
    checks = []

    def counted_state(self, path):
        if self is version:
            checks.append(path)
        return original_state(self, path)

    monkeypatch.setattr(FileVersion, "state", counted_state)
    destination = tmp_path / "data.nxs"
    kwargs = {"discover_input": False}
    if expected is not None:
        kwargs["input_parameters"] = expected
    elif source == "registered":
        kwargs["input_file"] = str(native)
    assert option.export_nexus(destination) == (destination, kwargs)
    assert checks == [str(spectrum)]
    if source == "provided":
        other = InputParameters.create("ARPES")
        assert option.export_nexus(destination, input_parameters=other, discover_input=True) == (
            destination, {"input_parameters": other, "discover_input": True},
        )


@pytest.mark.parametrize("rollback", (False, True))
def test_historical_evidence_follows_transactional_path_changes(tmp_path, rollback):
    from ase2sprkkr.common.configuration_transaction import ConfigurationTransaction

    old, new = tmp_path / "old.dat", tmp_path / "new.dat"
    old.write_text("original")
    new.write_text("unrelated")
    version = FileVersion.capture(old, require_digest=True)
    observed = FileVersion.capture(old, digest=False)
    result = TaskResult(None, None, tmp_path, task_name="DOS")
    result.run_record = SimpleNamespace(files=FileManifest(
        outputs=OutputFiles(declarations=None, members=(FileEntry(old, version=version),),
                            captured_at="2026-11-22T00:00:00+00:00"),
    ))
    option = result.files.add_file("curve", old)
    option.set_attribution(FileAttribution.LIKELY, observed_version=observed)
    assert option.is_current()

    def change():
        # A section mutation calls stage(), not OutputFileOption.set().
        result.files.set({"curve": str(new)})
        assert option.path() == str(new)
        assert option.recorded_version is None
        assert option.observed_version is None
        assert not option.is_current()
        with pytest.raises(OSError, match="Result file"):
            option.require_current()

    if rollback:
        with pytest.raises(RuntimeError, match="rollback"):
            with ConfigurationTransaction(result.files):
                change()
                raise RuntimeError("rollback")
        assert option.path() == str(old)
        assert option.recorded_version is version
        assert option.observed_version is observed
        assert option.is_current()
    else:
        change()
        assert option.path() == str(new)
        assert not option.is_current()
