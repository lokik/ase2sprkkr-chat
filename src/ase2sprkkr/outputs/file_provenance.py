"""File provenance for path-backed values exposed by calculation results."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING
import glob
import os
import stat

from kkrunner.files import FileEntry, FileManifest, FileOperations, FileVersion, OutputFiles

if TYPE_CHECKING:
    from .task_result import TaskResult


def result_file_manifest(result: TaskResult) -> FileManifest | None:
    """Return the recorded manifest for either a persistent or a live run."""
    record = result.run_record
    return record.files if record is not None else result.file_manifest


def result_file_version(result: TaskResult, path, *, require_digest=False,
                        original_input=False) -> FileVersion | None:
    """Select the final recorded version, or the original named input's version.

    A collected output supersedes an input at the same path, as in KKRunner
    historical restoration. An explicitly requested original input instead
    requires the submitted bytes. Never adopt current bytes as new history.
    """
    files = result_file_manifest(result)
    if files is None and result.run_record is None:
        return FileVersion.capture(path, require_digest=require_digest)
    if files is None or files.outputs.captured_at is None:
        return None
    path = os.path.abspath(os.fspath(path))
    version = next((entry.version for entry in files.inputs
                    if entry.version is not None and entry.local_path == path), None)
    if not original_input:
        for entry in files.outputs.collected():
            if entry.local_path == path and entry.version is not None:
                version = entry.version
    return version


def capture_result_file_versions(result: TaskResult) -> Mapping[str, FileVersion]:
    """Capture path-backed output values exposed by *result*.

    Output options are owned by ASE2SPRKKR and expose ``path()`` when their
    value is backed by a file. Provenance enrichment is deliberately best-effort:
    an optional or unstable output is omitted rather than represented by a weak
    metadata-only identity.
    """
    from .result_options import OutputFileOption

    historical = (result_file_manifest(result) is not None
                  or result.run_record is not None)
    versions: dict[str, FileVersion] = {}
    for key, value in result.output_values.items():
        if not isinstance(value, OutputFileOption):
            continue
        try:
            path = value.path()
            if not historical and not value.is_current():
                continue
            version = result_file_version(result, path, require_digest=True,
                                          original_input=value.name.casefold() == "input")
            if version is not None:
                versions[str(key)] = version
        except (OSError, ValueError):
            # An optional or unstable file cannot establish content identity.
            continue
    return MappingProxyType(versions)



def task_file_declarations(result, *, kinds=("input", "cache", "output")):
    """Return resolved task file declarations, if historical input is usable.

    These declarations are expectations, not evidence that a particular output
    was written by the run. Keep the parser's observed file registry separate.
    """
    from ..input_parameters.input_parameters import InputParameters, NATIVE_INPUT_ERRORS, TaskSchemaError

    try:
        parameters = result.input_parameters
    except NATIVE_INPUT_ERRORS:
        return None, ()
    if parameters is None:
        return None, ()

    if not isinstance(parameters, InputParameters):
        return None, ()
    # Historical results may retain an original input schema even when the
    # effective TASK value selects another task. That input is useful for
    # inspection, but its values cannot safely resolve the new task's file
    # declarations. Keep observed output files available independently.
    try:
        parameters.task_definition_required()
    except TaskSchemaError:
        return parameters, ()
    directory = str(result.directory)
    declarations = tuple(
        (kind, value)
        for kind in kinds
        for value in getattr(parameters, f"{kind}_files")(directory)
    )
    return parameters, declarations



def register_declared_result_files(result, *, warn_missing=True, file_operations: FileOperations | None = None):
    """Add existing task-declared outputs to the parsed result file registry.

    The native OUT FILES table is authoritative for observed names and types.
    A task declaration fills gaps but never overrides a file already registered
    by the parser. Absent files are not registered; required ones can warn.
    This must run after the calculation's outputs have been made available
    locally (for persistent/remote runs, after result-file retrieval).
    """
    import warnings

    from ..result_files import ResultFile

    operations = file_operations if file_operations is not None else FileOperations()

    _parameters, declarations = task_file_declarations(result, kinds=("output",))
    if not declarations:
        return ()

    directory = Path(result.directory).expanduser().absolute()

    def local_path(value):
        path = Path(os.fspath(value)).expanduser()
        return Path(os.path.abspath(path if path.is_absolute() else directory / path))

    # A path is a stronger identity than a FILES-table key or extension:
    # preserve parser-owned entries and prevent duplicate buttons in the GUI.
    registered = {
        local_path(option.path()): key
        for key, option in result.files.items().items()
    }
    known_formats = ResultFile.definitions
    task = result.task_name.upper()
    registered_now = []
    missing_required = set()

    def result_key(path):
        """Retain the historical accessors for recognized structured outputs."""
        filename = path.name
        if task == "DOS" and filename.lower().endswith(".dos"):
            return "DOS"
        if task in {"BSFEK", "BSFKK"} and filename.lower().endswith(".bsf"):
            if not filename.lower().endswith("_spol.bsf"):
                return "Bloch-SF"
        if task in {"JXC", "DMI"}:
            if filename.endswith(("_XCPLTEN_Jij.dat", "_J_ij.dat")):
                return "jxc"
            if filename.endswith("_XCPLTEN_Dij.dat"):
                return "dij"
            if filename.endswith("_DMIVEC_Dij.dat"):
                return "dmi"
        return filename

    # The ARPES/SPEC result family already owns SPC registration (including
    # multiple polarizations, BAND formats, and header-only SPLEED). Let it
    # decide what is a useful spectrum rather than creating duplicate entries.
    special_spc_tasks = {"ARPES", "AIPES", "BAND", "SPLEED", "CLPES"}

    manifest = result_file_manifest(result)
    if manifest is not None:
        from kkrunner.files.paths import declaration_matches
        captured = (
            tuple(Path(entry.local_path) for entry in manifest.outputs.collected()
                  if entry.local_path is not None and entry.version is not None)
            if manifest.outputs.captured_at is not None else ()
        )

    for _kind, declaration in declarations:
        declared = local_path(declaration.pathname)
        pattern = os.fspath(declared)
        if manifest is not None:
            paths = (path for path in captured
                     if declaration_matches(path, declared, pattern=declaration.kind == "pattern"))
        elif declaration.kind == "pattern":
            paths = (local_path(match) for match in glob.glob(pattern))
        else:
            paths = (declared,)
        found = [path for path in paths if operations.is_file(path)]
        if not found and not declaration.optional:
            missing_required.add(pattern)

        hint = declaration.type
        file_type = hint.lower() if hint and hint.lower() in known_formats else None
        for path in found:
            if path in registered:
                if file_type and not result.files[registered[path]].file_type:
                    result.files.set_file_type(registered[path], file_type)
                continue
            if task in special_spc_tasks and path.suffix.lower() == ".spc":
                continue

            key = result_key(path)
            if key in result.files:
                # Different directories can contain files with the same name.
                # Keep the filename recognizable without shadowing an entry.
                key = os.path.relpath(path, directory)
                candidate = key
                index = 2
                while candidate in result.files:
                    key = f"{candidate} ({index})"
                    index += 1

            result.files.add_file(key, str(path), file_type)
            registered[path] = key
            registered_now.append(key)

    if warn_missing and missing_required:
        warnings.warn(
            f"{task} result is missing required output file(s): "
            + ", ".join(sorted(missing_required)),
            RuntimeWarning,
            stacklevel=2,
        )
    return tuple(registered_now)


def capture_result_file_manifest(
    result: TaskResult,
    *,
    output_path: str | os.PathLike | None = None,
    potential_path: str | os.PathLike | None = None,
    result_files: Mapping[str, FileVersion] | None = None,
    output_version: FileVersion | None = None,
    file_operations: FileOperations | None = None,
) -> FileManifest:
    """Snapshot files declared by the task and observed by the parser.

    InputParameters supplies resolved native input, output and cache files.
    The parsed FILES section provides actual filenames and their roles.
    Output wildcards are frozen to matching regular files at import time.
    Missing literal paths remain declarations; unmatched patterns do not
    become fictitious file paths.

    This does not attach a manifest or mutate result.files: a declaration
    does not prove that a file was produced by this particular calculation.
    Existing run manifests are returned unchanged.
    """
    existing = result_file_manifest(result)
    if existing is not None:
        # Never recapture current files as if they were the original run.
        return existing
    operations = file_operations if file_operations is not None else FileOperations()
    directory = Path(result.directory).expanduser().absolute()
    source = output_path if output_path is not None else result.output_file
    if source is None:
        raise ValueError("Cannot create a result file manifest without an OUT file")

    def absolute(value):
        path = Path(os.fspath(value)).expanduser()
        return path.absolute() if path.is_absolute() else (directory / path).absolute()

    output = absolute(source)
    # Each path has one semantic role; observed roles take precedence.
    entries: dict[Path, tuple[str, bool, str]] = {}

    def add(value, role, *, optional=False, observed=False, file_kind="file"):
        if value is None or not os.fspath(value):
            return
        path = absolute(value)
        if path == output:
            return
        if path not in entries or observed:
            previous = entries.get(path)
            entries[path] = (
                role,
                previous[1] if previous is not None else optional,
                previous[2] if previous is not None else file_kind,
            )

    parameters, declarations = task_file_declarations(result)
    for kind, declaration in declarations:
        path = absolute(declaration.pathname)
        optional = declaration.optional
        if declaration.kind == "pattern":
            for match in glob.glob(str(path)):
                if operations.is_file(match):
                    add(match, kind, optional=optional)
        else:
            add(path, kind, optional=optional, file_kind=declaration.kind)

    if parameters is not None:
        # The primary starting potential is a CONTROL value, not necessarily
        # an auxiliary TaskFile declaration or an item in the OUT FILES table.
        potential = parameters.CONTROL.POTFIL()
        if potential:
            add(potential, "input")

    primary = None if result.input_file is None else absolute(result.input_file)
    for name, option in result.files.items().items():
        role = str(name).casefold()
        if role == "output":
            continue
        location = option.path()
        if role in {"input", "potential", "start_potential"}:
            kind = "input"
            if role == "input" and primary is None:
                primary = absolute(location)
        elif role == "sfn":
            if result.sfn_generated is True:
                kind = "output"
            elif result.sfn_generated is False:
                kind = "input"
            else:
                kind = entries.get(absolute(location), ("input", False))[0]
        elif role in {"taudir", "tau_dir"}:
            kind = "cache"
        else:
            # A path which is a declared input/cache stays there even if
            # SPR-KKR also lists it in the OUT FILES section.
            kind = entries.get(absolute(location), ("output", False))[0]
        add(location, kind, observed=True)

    add(primary, "input", observed=True)
    if potential_path is not None:
        potential = absolute(potential_path)
        if potential not in entries:
            add(
                potential,
                "output" if str(result.task_name).casefold() == "scf" else "input",
            )

    # A parsed import may already have rejected a reused potential or other
    # pathname. Do not turn that rejected attribution into captured evidence.
    excluded = {absolute(option.path()) for option in result.files.items().values()
                if not option.is_current()}
    observed_output = result.files["output"].observed_version if "output" in result.files else None
    if observed_output is not None and not observed_output.is_current():
        raise ValueError("Result OUT changed since parsing")
    known = {absolute(v.path): v for v in (result_files or {}).values()}
    for path in known:
        if path != output and path not in entries:
            add(path, "output")

    def selected(kind):
        return tuple(sorted(path for path, item in entries.items() if item[0] == kind))

    def entry(path):
        kind, optional, file_kind = entries[path]
        if file_kind == "directory":
            try:
                exists = stat.S_ISDIR(operations.stat(path).st_mode)
            except (FileNotFoundError, NotADirectoryError):
                exists = False
        else:
            exists = operations.is_file(path)
        status = None
        message = None
        if kind in {"output", "cache"}:
            if exists:
                status = "available"
            elif kind == "cache" or optional:
                status = "skipped"
            else:
                status = "failed"
                message = f"Required result file is missing: {path}"
        if path in excluded and exists and kind != "cache":
            if kind == "output":
                status = "skipped" if optional else "failed"
                message = None if optional else f"Result file is not attributable: {path}"
            version = None
        else:
            version = (
                known.get(path) or (operations.capture_version(path, digest=kind == "output") if exists else None)
                if kind != "cache" and file_kind == "file" else None
            )
        return FileEntry(
            # Every imported pathname is literal, even if it contains glob syntax.
            local_path=str(path), optional=optional, kind=file_kind, version=version,
            availability_state=status, availability_message=message,
        )

    inputs, outputs, caches = (selected(kind) for kind in ("input", "output", "cache"))
    manifest = FileManifest(
        input_path=str(primary) if primary in inputs else None,
        inputs=tuple(entry(path) for path in inputs),
        inputs_materialized=True,
        outputs=OutputFiles(
            entries=tuple(entry(path) for path in outputs),
            caches=tuple(entry(path) for path in caches),
            stdout=FileEntry(
                local_path=str(output),
                version=output_version or known.get(output) or operations.capture_version(output, require_digest=True),
                availability_state="available" if operations.is_file(output) else "failed",
                availability_message=(
                    None if operations.is_file(output) else f"Result OUT file is missing: {output}"
                ),
            ),
            materialized=True,
            captured_at=datetime.now(timezone.utc).isoformat(),
        ),
    )
    if observed_output is not None and not observed_output.is_current():
        raise ValueError("Result OUT changed during manifest capture")
    return manifest


__all__ = ["capture_result_file_versions", "capture_result_file_manifest", "result_file_version"]
