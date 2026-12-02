"""SPR-KKR execution declarations and real local KKRunner client runs."""

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from kkrunner import ExecutionSpec, Run, RunState
from kkrunner.execution import MpiSpec

from ..profile import SPRKKRProfile


@pytest.mark.smoke
def test_profile_builds_serial_command():
    input_file = SimpleNamespace(name="/tmp/Fe.inp")
    output_file = SimpleNamespace(name="/tmp/Fe.out")
    profile = SPRKKRProfile(mpi=False)
    spec = profile.create_execution(
        "kkrscf", input_file, output_file, "/tmp",
        input_files=(input_file, "/tmp/Fe.pot"),
        output_files=("/tmp/Fe_DOS.dos",),
        mpi_supported=True,
    )
    assert spec.argv == ("kkrscf",)
    assert spec.stdin is input_file
    assert spec.files.input_path == input_file.name
    assert spec.stdout is output_file
    assert tuple(entry.local_path for entry in spec.files.inputs) == (input_file.name, "/tmp/Fe.pot")
    assert tuple(entry.local_path for entry in spec.files.outputs.entries) == (output_file.name, "/tmp/Fe_DOS.dos")


def test_profile_builds_portable_mpi_intent():
    input_file = SimpleNamespace(name="/tmp/Fe.inp")
    profile = SPRKKRProfile(
        executable_dir="/opt/sprkkr", executable_suffix="_v97",
        mpi=["mpirun", "-np", "4"],
    )
    spec = profile.create_execution(
        "kkrscf", input_file, "/tmp/Fe.out", "/tmp", mpi_supported=True,
    )
    assert spec.argv == ("/opt/sprkkr/kkrscf_v97",)
    assert spec.mpi_argv == ("/opt/sprkkr/kkrscf_v97MPI", "Fe.inp")
    assert spec.mpi == MpiSpec(required=True, launcher=("mpirun", "-np", "4"))
    assert spec.stdin is input_file


@pytest.mark.parametrize(("task", "binary"), [("SCF", "embscf"), ("DOS", "embgen")])
def test_embedded_tasks_use_native_serial_and_mpi_binary_names(task, binary):
    from ase2sprkkr import InputParameters
    from ..executables import executables

    parameters = InputParameters.create(task)
    parameters.CONTROL.CLUTYPE = "embedded"
    executable = executables.resolve(parameters.task_definition.executable, parameters)
    spec = SPRKKRProfile(executable_dir="/opt/sprkkr", mpi=2).create_execution(
        executable, SimpleNamespace(name="/tmp/cluster.inp"), "/tmp/Fe.out", "/tmp",
        mpi_supported=True,
    )
    assert spec.argv == (f"/opt/sprkkr/{binary}",)
    assert spec.mpi_argv == (f"/opt/sprkkr/{binary}MPI", "cluster.inp")


def test_non_mpi_task_ignores_profile_mpi():
    input_file = SimpleNamespace(name="/tmp/Fe.inp")
    spec = SPRKKRProfile(mpi=["mpirun", "-np", "4"]).create_execution(
        "kkrgen", input_file, "/tmp/Fe.out", "/tmp", mpi_supported=False,
    )
    assert spec.argv == ("kkrgen",)
    assert spec.stdin is input_file
    assert spec.mpi == MpiSpec()


def _local_run(code, *, detached=False):
    directory = tempfile.TemporaryDirectory()
    source = Path(directory.name) / "run.inp"
    source.write_text("input")
    spec = ExecutionSpec.from_declarations(
        argv=(sys.executable, "-S", "-c", code),
        input_file=str(source),
        output_file=str(Path(directory.name) / "run.out"),
        error_file=str(Path(directory.name) / "run.err"),
        directory=directory.name,
    )
    runner = Run.create(spec, detached=detached)
    runner._test_directory = directory
    return runner


def test_local_run_streams_output_to_parser_and_listeners():
    runner = _local_run(
        "import sys; print('hello', flush=True); "
        "print('problem', file=sys.stderr, flush=True)"
    )
    seen = []
    runner.add_output_listener(lambda text, kind: seen.append((kind, text)))
    result = runner.run()
    assert runner.state == RunState.FINISHED
    assert Path(result.output_file).read_bytes() == b"hello\n"
    assert Path(result.error_file).read_bytes() == b"problem\n"
    assert result.return_code == 0
    assert ("out", "hello\n") in seen
    assert ("err", "problem\n") in seen


def test_local_run_submit_then_wait():
    runner = _local_run("print('ok')", detached=True)
    assert runner.state == RunState.NEW
    assert runner.backend_id is None
    runner.submit()
    result = runner.wait()
    assert Path(result.output_file).read_bytes() == b"ok\n"
    assert runner.state == RunState.FINISHED


def test_local_binary_output_uses_replacement_characters():
    runner = _local_run("import os; os.write(1, b'\\xff\\n')")
    seen = []
    runner.add_output_listener(lambda text, kind: seen.append((text, kind)))
    assert runner.run().return_code == 0
    assert seen == [("\ufffd\n", "out")]
