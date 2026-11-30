"""Human-facing run observation, deliberately independent of KKRunner's CLI.

KKRunner owns execution identity, persistence, and byte transport. This CLI
owns argparse, run selection, SCF interpretation, and text filtering.
"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

help = "Inspect, follow, snapshot, or cancel persisted runs or explicit backend handles."
description = "Show run status and live output, with SPR-KKR-specific progress reporting."
lazy_parser = True


class _FollowSourceAction(argparse.Action):
    """Reject persisted IDs with direct stream paths in either argument order."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        if namespace.run_id is not None and (
            namespace.stdout_path is not None or namespace.stderr_path is not None
        ):
            raise argparse.ArgumentError(
                self, "--stdout-path and --stderr-path require --remote-id instead of run_id"
            )


def parser(argument_parser):
    actions = argument_parser.add_subparsers(dest="remote_action", required=True)

    def identity(action, *, run_id_action="store"):
        source = action.add_mutually_exclusive_group(required=True)
        source.add_argument(
            "run_id", nargs="?", action=run_id_action, help="persistent run ID (default)"
        )
        source.add_argument(
            "--remote-id", metavar="HANDLE",
            help="use a low-level backend handle instead (no persisted file metadata)",
        )

    status = actions.add_parser("status", help="show run state and latest SCF progress")
    identity(status)
    status.add_argument(
        "--status-only", action="store_true",
        help="omit SCF progress and show backend state only",
    )

    follow = actions.add_parser("follow", help="observe an existing run's output")
    identity(follow, run_id_action=_FollowSourceAction)
    follow.add_argument(
        "--raw", action="store_true",
        help="send original binary stream frames rather than decoded text",
    )
    follow.add_argument("--info", action="store_true", help="show SCF iteration summaries")
    follow.add_argument(
        "--regex", action="append", metavar="PATTERN",
        help="print matching lines; may be repeated and combined with --info",
    )
    follow.add_argument(
        "--from-start", action="store_true",
        help="replay output from the beginning (default: observe new data only)",
    )
    paths = follow.add_argument_group(
        "Direct backend stream paths",
        "Only with --remote-id; persisted runs use their recorded file locations. Both paths may be supplied.",
    )
    paths.add_argument(
        "--stdout-path", action=_FollowSourceAction, help="backend standard-output file"
    )
    paths.add_argument(
        "--stderr-path", action=_FollowSourceAction, help="backend standard-error file"
    )

    cancel = actions.add_parser("cancel", help="cancel an execution")
    identity(cancel)

    snapshot = actions.add_parser(
        "snapshot", help="copy a declared output or cache without changing run history"
    )
    snapshot.add_argument("run_id", help="persistent run ID (not a backend handle)")
    snapshot.add_argument(
        "file", help="one concrete declared output, saved stream, or cache file"
    )
    snapshot.add_argument(
        "--destination", type=Path, required=True, metavar="PATH",
        help="local copy, atomically published; must not overlap a declared run file",
    )


def _identity(args):
    return args.remote_id if args.remote_id else args.run_id


def _manager_and_record(run_id):
    from ase2sprkkr.sprkkr.projects import project_execution_manager

    manager = project_execution_manager()
    return manager, manager.store.get(run_id)


def _task_is_scf(record):
    task = record.metadata.get("ase2sprkkr")
    return isinstance(task, dict) and str(task.get("task", "")).upper() == "SCF"


def _scf_summary(progress):
    return {
        "iteration": progress["iteration"],
        "error": progress["error"],
        "b_error": progress["b_error"],
        "fermi_energy": progress["energy"]["EF"],
        "spin_moment": progress["moment"]["spin"],
        "orbital_moment": progress["moment"]["orbital"],
        "converged": progress["converged"],
    }


def _snapshot_progress(record):
    """Read SCF progress from this run's declared stdout, including remote jobs.

    A snapshot is observational and does not update the canonical local output
    or the run record. Copying to a temporary destination bounds local memory.
    """
    if not _task_is_scf(record):
        return None
    output = record.files.output_file
    if output is None:
        return None

    from ase2sprkkr.outputs.readers.scf import ScfProgressParser

    if record.state.is_terminal:
        # Never interpret an arbitrary replacement of a completed run's
        # historical output as that run's SCF progress.
        from ase2sprkkr.outputs.project_results import _output_file_is_current

        if not _output_file_is_current(record):
            return None
        return ScfProgressParser.latest_from_file(output)

    with tempfile.TemporaryDirectory(prefix="ase2sprkkr-scf-progress-") as directory:
        filename = Path(directory) / "progress.out"
        try:
            from kkrunner.client import FileAccess

            FileAccess(record.execution.target).snapshot_file(record, output, destination=filename)
        except FileNotFoundError:
            return None
        return ScfProgressParser.latest_from_file(filename)


def _handle_operation(identifier, method):
    from kkrunner.backends import backend_for_handle
    from kkrunner.targets.contracts import Operation

    return Operation.for_backend(backend_for_handle(identifier), method)


def _call_handle(identifier, method):
    from kkrunner.support.async_utils import run_coro_sync
    from kkrunner.targets import LocalTarget

    target = LocalTarget()
    operation = _handle_operation(identifier, method)
    if method == "status":
        from functools import partial
        from kkrunner.backends.contracts import decode_job_status
        from kkrunner.client.backend_execution import query_status_replies

        reply, = run_coro_sync(query_status_replies(partial(target.call, operation), [identifier]))
        decode_job_status(reply)
        return reply
    return run_coro_sync(target.call(operation, identifier))


def _status(args):
    identifier = _identity(args)
    if args.remote_id:
        facts = _call_handle(identifier, "status")
    else:
        from kkrunner.runs.observation import status_record
        from kkrunner.support.async_utils import run_coro_sync

        manager, record = _manager_and_record(identifier)
        facts = {"run_id": record.id, **run_coro_sync(status_record(record))}
        if not args.status_only:
            progress = _snapshot_progress(record)
            if progress is not None:
                facts["scf"] = _scf_summary(progress)
    print(json.dumps(facts), flush=True)


class _TextSink:
    """Decode independent UTF-8 chunks without confusing flush with EOF."""

    def __init__(self, callback, kind):
        import codecs

        self._decoder = codecs.getincrementaldecoder("utf8")(errors="replace")
        self._callback = callback
        self._kind = kind

    def write(self, data):
        text = self._decoder.decode(data)
        if text:
            self._callback(text, self._kind)

    def flush(self):
        # Target flush is called on every chunk; not an end-of-stream.
        pass

    def finish(self):
        text = self._decoder.decode(b"", final=True)
        if text:
            self._callback(text, self._kind)


class _FramedSink:
    """Preserve the runner's binary stream protocol without parsing it."""

    def __init__(self, kind, destination):
        self.kind = kind
        self.destination = destination

    def write(self, data):
        from kkrunner.remote.stream import stream_protocol

        self.destination.write(stream_protocol().encode(self.kind, data))

    def flush(self):
        self.destination.flush()


def _observe(args, observer):
    if args.raw and (args.info or args.regex):
        raise ValueError("--raw cannot be combined with --info or --regex")

    if args.raw:
        from kkrunner.remote.stream import stream_protocol

        protocol = stream_protocol()

        destination = sys.stdout.buffer
        destination.write(protocol.magic)
        destination.flush()
        stdout, stderr = _FramedSink("out", destination), _FramedSink("err", destination)
        outcome = observer(stdout, stderr)
        destination.write(protocol.encode("terminal", outcome))
        destination.flush()
        return outcome

    from ase2sprkkr.common.output_printing import output_listeners

    listeners, _ = output_listeners(tuple(args.regex or ()) or (False if args.info else True))
    progress = None
    if args.info:
        from ase2sprkkr.outputs.readers.scf import ScfProgressParser

        progress = ScfProgressParser(print_info=True)

    def emit(text, kind):
        if kind == "out" and progress is not None:
            progress.feed(text)
        for listener in listeners:
            listener(text, kind)

    stdout, stderr = _TextSink(emit, "out"), _TextSink(emit, "err")
    try:
        return observer(stdout, stderr)
    finally:
        stdout.finish()
        stderr.finish()
        if progress is not None:
            progress.finish()
        for listener in listeners:
            listener.flush()


def _emit_to_sinks(stdout, stderr):
    def emit(data, kind):
        sink = stderr if kind == "err" else stdout
        sink.write(data)
        sink.flush()
    return emit


def _follow(args):
    from kkrunner.support.async_utils import run_coro_sync

    identifier = _identity(args)
    if args.remote_id:
        from kkrunner.backends import backend_for_handle
        from kkrunner.client.backend_execution import follow_native
        from kkrunner.targets import LocalTarget

        def observe(stdout, stderr):
            offset = 0 if args.from_start else None
            return run_coro_sync(follow_native(
                backend_for_handle(identifier), LocalTarget(), identifier, _emit_to_sinks(stdout, stderr),
                stdout_offset=offset, stderr_offset=offset,
                stdout_path=args.stdout_path, stderr_path=args.stderr_path,
            ))
    else:
        from kkrunner.runs.observation import follow_record

        _, record = _manager_and_record(identifier)

        def observe(stdout, stderr):
            return run_coro_sync(follow_record(
                record, _emit_to_sinks(stdout, stderr), from_start=args.from_start,
            ))

    return _observe(args, observe)


def _cancel(args):
    identifier = _identity(args)
    if args.remote_id:
        facts = _call_handle(identifier, "cancel")
    else:
        from kkrunner.runs.observation import record_facts

        manager, _ = _manager_and_record(identifier)
        record = manager.cancel(identifier)
        facts = {"run_id": record.id, **record_facts(record)}
    print(json.dumps(facts), flush=True)


def _snapshot(args):
    """Copy a declared file without modifying the canonical result."""
    from kkrunner.client import FileAccess

    _, record = _manager_and_record(args.run_id)
    copy = FileAccess(record.execution.target).snapshot_file(record, args.file, destination=args.destination)
    print(os.fspath(copy), flush=True)


def run(args, global_args):
    if args.remote_action == "status":
        return _status(args)
    if args.remote_action == "follow":
        return _follow(args)
    if args.remote_action == "cancel":
        return _cancel(args)
    if args.remote_action == "snapshot":
        return _snapshot(args)
    raise ValueError(f"Unknown remote action: {args.remote_action}")
