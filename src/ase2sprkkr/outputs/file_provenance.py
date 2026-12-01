"""File provenance for path-backed values exposed by calculation results."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING
import os

from kkrunner.files import FileManifest, FileOperations, FileSpec, FileVersion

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
    return manifest_file_version(files, path, original_input=original_input)


def manifest_file_version(files, path, *, original_input=False) -> FileVersion | None:
    """Select a recorded identity by pathname and role without filesystem I/O."""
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

    from kkrunner.files.paths import declaration_matches
    from kkrunner.files.availability import materialize_local_manifest
    manifest = result_file_manifest(result)
    if manifest is None:
        manifest = getattr(result, "_import_selection", None)
        if manifest is None:
            manifest = materialize_local_manifest(import_declarations(result), require_outputs=True)
        result._import_selection = manifest
    captured = tuple(Path(entry.local_path) for entry in manifest.outputs.collected()
                     if entry.local_path is not None and entry.kind == "file"
                     and entry.availability_state == "available")

    for _kind, declaration in declarations:
        declared = local_path(declaration.pathname)
        pattern = os.fspath(declared)
        if not declaration.collect:
            continue
        found = [path for path in captured
                 if declaration_matches(path, declared, pattern=declaration.kind == "pattern",
                                        directory=declaration.kind == "directory")]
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


def import_declarations(result, *, output_path=None, potential_path=None, extra_paths=()):
    """Translate scientific roles into KKRunner declarations, without filesystem I/O."""
    from kkrunner.files.paths import declaration_matches

    directory = Path(result.directory).expanduser().absolute()

    def absolute(value):
        return os.path.abspath(directory / Path(os.fspath(value)).expanduser())

    source = output_path if output_path is not None else result.output_file
    output = absolute(source) if source is not None else None
    if result.output_file is not None and absolute(result.output_file) != output:
        raise ValueError("An imported manifest must refer to the parsed OUT")
    entries = {}

    def add(value, role, *, optional=False, kind="file", collect=True):
        if value is None or not os.fspath(value):
            return
        path = absolute(value)
        if path != output:
            entries[path, kind] = role, FileSpec(path, optional=optional, kind=kind, collect=collect)

    def covers(path, spec):
        return declaration_matches(path, spec.pathname, pattern=spec.kind == "pattern",
                                   directory=spec.kind == "directory")

    def role_for(path, default):
        exact = entries.get((path, "file"))
        if exact is not None:
            return exact[0]
        return next((role for role, spec in entries.values() if covers(path, spec)), default)

    parameters, declarations = task_file_declarations(result)
    for role, declaration in declarations:
        add(declaration.pathname, role, optional=declaration.optional,
            kind=declaration.kind, collect=declaration.collect)
    if parameters is not None:
        add(parameters.CONTROL.POTFIL(), "input")

    primary = None if result.input_file is None else absolute(result.input_file)
    for name, option in result.files.items().items():
        name = str(name).casefold()
        if name == "output":
            continue
        path = absolute(option.path())
        if name in {"input", "potential", "start_potential"}:
            role = "input"
            if name == "input" and primary is None:
                primary = path
        elif name == "sfn":
            role = ("output" if result.sfn_generated is True else "input"
                    if result.sfn_generated is False else role_for(path, "input"))
        elif name in {"taudir", "tau_dir"}:
            role = "cache"
        else:
            role = role_for(path, "output")
        if not any(existing_role == role and covers(path, spec)
                   for existing_role, spec in entries.values()):
            add(path, role, kind="directory" if name in {"taudir", "tau_dir"} else "file")
    if primary is not None:
        entries.pop((primary, "file"), None)
    if potential_path is not None and not any(
            covers(absolute(potential_path), spec) for _, spec in entries.values()):
        add(potential_path, "output" if str(result.task_name).casefold() == "scf" else "input")
    for path in extra_paths:
        if absolute(path) != primary and not any(covers(absolute(path), spec) for _, spec in entries.values()):
            add(path, "output")
    return FileManifest.from_declarations(
        directory=directory, input_file=primary, output_file=output,
        input_files=tuple(spec for role, spec in entries.values() if role == "input"),
        output_files=tuple(spec for role, spec in entries.values() if role == "output"),
        cache_files=tuple(spec for role, spec in entries.values() if role == "cache"),
    )


def capture_result_file_manifest(
    result: TaskResult, *, output_path=None, potential_path=None,
    result_files: Mapping[str, FileVersion] | None = None,
    output_version: FileVersion | None = None,
    file_operations: FileOperations | None = None,
) -> FileManifest:
    """Capture external members with the same materializer as a real run."""
    from kkrunner.files.availability import capture_local_manifest

    existing = result_file_manifest(result)
    if existing is not None:
        return existing
    directory = Path(result.directory).expanduser().absolute()

    def absolute(path):
        return os.path.abspath(directory / Path(path).expanduser())

    known = {absolute(path): version for path, version in (result_files or {}).items()}
    output = output_path if output_path is not None else result.output_file
    if output is not None and output_version is not None:
        known[absolute(output)] = output_version
    excluded = set()
    for option in result.files.items().values():
        path = absolute(option.path())
        if not option.is_current():
            excluded.add(path)
        elif option.observed_version is not None:
            known.setdefault(path, option.observed_version)
    selection = getattr(result, "_import_selection", None)
    if selection is None or output_path is not None or potential_path is not None or result_files:
        selection = import_declarations(result, output_path=output_path,
                                        potential_path=potential_path, extra_paths=known)
    return capture_local_manifest(selection, versions=known, excluded=excluded, require_outputs=True)


__all__ = ["capture_result_file_manifest", "manifest_file_version", "result_file_version"]
