"""File provenance for path-backed values exposed by calculation results."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING
import os

from kkrunner.files import FileManifest, FileSpec, FileVersion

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
    return next((entry.version for entry in files.versioned_entries(original_input=original_input)
                 if entry.local_path == path), None)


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



def register_declared_result_files(result, declarations, manifest):
    """Add existing task-declared outputs to the parsed result file registry.

    The native OUT FILES table is authoritative for observed names and types.
    A task declaration fills gaps but never overrides a file already registered
    by the parser. Availability and missing-output diagnostics belong to the manifest.
    This must run after the calculation's outputs have been made available
    locally (for persistent/remote runs, after result-file retrieval).
    """
    from ..result_files import ResultFile
    from .readers.arpes import ArpesResult

    spectral = isinstance(result, ArpesResult)
    if not spectral and not any(role == "output" for role, _ in declarations):
        return

    directory = Path(result.directory).expanduser().absolute()

    def local_path(value):
        path = Path(os.fspath(value)).expanduser()
        return Path(os.path.abspath(path if path.is_absolute() else directory / path))

    # A path is a stronger identity than a FILES-table key or extension:
    # preserve parser-owned entries and prevent duplicate buttons in the GUI.
    registered = {}
    for key, option in result.files.items().items():
        path = local_path(option.path())
        if path not in registered or (option.file_type and not result.files[registered[path]].file_type):
            registered[path] = key
    known_formats = ResultFile.definitions

    def result_key(path):
        """Retain the historical accessors for recognized structured outputs."""
        task = result.task_name.upper()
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

    from kkrunner.files.paths import declaration_matches
    captured = tuple(Path(entry.local_path) for entry in manifest.outputs.entries
                     if entry.local_path is not None and entry.kind == "file"
                     and entry.availability_state == "available")

    def register(path, key, file_type, *, scientific=False, spectrum=False):
        if path in registered:
            key = registered[path]
            option = result.files[key]
            if file_type and (spectrum or not option.file_type):
                result.files.set_file_type(key, file_type)
            option.scientific |= scientific
            return option
        if key in result.files:
            # Distinct paths may share a basename or a conventional accessor.
            candidate = os.path.relpath(path, directory)
            key, index = candidate, 2
            while key in result.files:
                key = f"{candidate} ({index})"
                index += 1
        option = result.files.add_file(key, str(path), file_type)
        registered[path] = key
        option.scientific = scientific
        return option

    # SPC is scientifically interpreted by its reader, but participates in
    # the same path-based registration as every other captured output.
    if spectral:
        spectra = sorted({path for path in captured if path.suffix.lower() == ".spc"})
        file_type = result._spectrum_file_type() if spectra else None
        if file_type is not None:
            for index, path in enumerate(spectra):
                register(path, "SPC" if index == 0 else f"SPC_{index + 1}",
                         file_type, scientific=True, spectrum=True)

    for role, declaration in declarations:
        if role != "output" or not declaration.collect:
            continue
        declared = local_path(declaration.pathname)
        found = [path for path in captured
                 if declaration_matches(path, declared, pattern=declaration.kind == "pattern",
                                        directory=declaration.kind == "directory")]

        hint = declaration.type
        file_type = hint.lower() if hint and hint.lower() in known_formats else None
        for path in found:
            if not spectral or path.suffix.lower() != ".spc":
                register(path, result_key(path), file_type, scientific=declaration.scientific)



def import_declarations(result, parameters, declarations, *, output_path=None, potential_path=None, extra_paths=()):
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

    for role, declaration in declarations:
        add(declaration.pathname, role, optional=declaration.optional,
            kind=declaration.kind, collect=declaration.collect)
    if parameters is not None:
        add(parameters.CONTROL.POTFIL(), "input")
    else:
        from .readers.arpes import ArpesResult

        if isinstance(result, ArpesResult):
            for filename in result._inferred_spectrum_names():
                add(filename, "output", optional=True)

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
    selection: FileManifest | None = None,
    task_declarations=None,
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
    if selection is None:
        if task_declarations is None:
            task_declarations = task_file_declarations(result)
        selection = import_declarations(result, *task_declarations,
                                        output_path=output_path, potential_path=potential_path, extra_paths=known)
    return capture_local_manifest(selection, versions=known, excluded=excluded,
                                  require_outputs=result.return_code in (None, 0))


__all__ = ["capture_result_file_manifest", "manifest_file_version", "result_file_version"]
