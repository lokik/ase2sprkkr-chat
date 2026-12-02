"""The planned filename/parameter snapshot is independent of file writes."""

from pathlib import Path
import os
from kkrunner import FileSpec

from ase.build import bulk
import pytest

from ..calculator import SPRKKR


def _calculator(tmp_path):
    return SPRKKR(atoms=bulk("Li"), directory=tmp_path, empty_spheres=False, mpi=False)


@pytest.mark.parametrize("temporary", (False, True))
def test_plan_resolves_paths_before_materializing(tmp_path, temporary):
    calculator = _calculator(tmp_path)
    if temporary:
        calculator.input_file = calculator.potential_file = calculator.output_file = True
    names = (False, False, False) if temporary else ("case.inp", "case.pot", "case.out")
    plan = calculator.plan(input_file=names[0], potential_file=names[1], output_file=names[2])
    paths = (*plan.written_inputs, *((plan.output_file,) if plan.output_file else ()))
    try:
        assert len(paths) == (2 if temporary else 3)
        if temporary:
            assert plan.input_plan.temporary and plan.potential_plan.temporary
            assert plan.output_plan is None
        else:
            assert set(paths) == {str(tmp_path / name) for name in names}
            assert plan.input_parameters.CONTROL.DATASET.result == "case"
            assert plan.input_parameters.CONTROL.POTFIL.result == str(tmp_path / "case.pot")
        assert not any(Path(path).exists() for path in paths)
        if temporary:
            plan.create_run(profile=calculator.profile).close()
            assert not any(Path(path).exists() for path in paths)
        prepared = plan.prepare()
        assert prepared.input_file.name == plan.input_file
        assert prepared.potential_file == plan.potential_file
        assert prepared.temporary_potential == temporary
        if not temporary:
            assert prepared.output_file.name == plan.output_file
        assert all(Path(path).exists() for path in paths)
        with pytest.raises(RuntimeError, match="already materialized"):
            plan.prepare()
    finally:
        plan.close()
    if temporary:
        assert not any(Path(path).exists() for path in paths)


def test_closing_unmaterialized_plan_does_not_modify_existing_files(tmp_path):
    for name in ("case.inp", "case.pot", "case.out"):
        (tmp_path / name).write_text("original")
    plan = _calculator(tmp_path).plan(
        input_file="case.inp", potential_file="case.pot", output_file="case.out",
    )
    plan.close()
    assert all((tmp_path / name).read_text() == "original" for name in ("case.inp", "case.pot", "case.out"))


def test_save_input_cannot_overwrite_reserved_potential(tmp_path):
    from kkrunner import FileManifest, RunManager, RunStore
    from kkrunner.runs import DuplicateSubmissionError

    calculator = _calculator(tmp_path)
    potential = tmp_path / "case.pot"
    potential.write_text("original")
    files = FileManifest.from_declarations(directory=tmp_path, input_files=(FileSpec(potential, write=True),))
    manager = RunManager(RunStore(tmp_path / "history"))
    with manager.preprocessing_reservation(files):
        # Even the default manager sees the process-wide temporary reservation.
        with pytest.raises(DuplicateSubmissionError):
            calculator.save_input(input_file="case.inp", potential_file="case.pot",
                                  output_file=False)
    assert potential.read_text() == "original"
    assert not (tmp_path / "case.inp").exists()
    calculator.save_input(input_file="case.inp", potential_file="case.pot",
                          output_file=False, run_manager=manager)
    assert (tmp_path / "case.inp").is_file()
    assert potential.read_text() != "original"
    assert not manager.store.runs()


def test_unstarted_runner_does_not_truncate_and_conflicts_before_materialization(tmp_path):
    from kkrunner import MemoryRunStore, RunManager, RunStore
    from kkrunner.runs import RunRecord
    from kkrunner.files import FileManifest
    from kkrunner.runs import DuplicateSubmissionError

    disk = RunStore(tmp_path / "runs")
    memory = MemoryRunStore()
    manager = RunManager(memory, conflict_stores=(disk,))
    persistent = RunManager(disk, conflict_stores=(memory,))
    calculator = _calculator(tmp_path)
    for name in ("case.inp", "case.pot", "case.out", "case.out.err"):
        (tmp_path / name).write_text("original")
    runner = calculator.create_run(input_file="case.inp", potential_file="case.pot",
                                   output_file="case.out", execution_manager=manager)
    assert runner.manager.store is memory
    try:
        assert all((tmp_path / name).read_text() == "original"
                   for name in ("case.inp", "case.pot", "case.out", "case.out.err"))
        old = persistent.reserve(RunRecord.new(
            directory=tmp_path, files=FileManifest.from_declarations(
                directory=tmp_path, input_file="case.pot")))
        with pytest.raises(DuplicateSubmissionError):
            runner.run()
        assert all((tmp_path / name).read_text() == "original"
                   for name in ("case.inp", "case.pot", "case.out", "case.out.err"))
        remaining, = disk.runs()
        assert remaining.id == old.id
        assert remaining.files == old.files
        assert not memory.runs()
    finally:
        runner.close()


@pytest.mark.parametrize("borrowed", ("input", "output"))
def test_borrowed_stream_uses_absolute_cwd_path(tmp_path, monkeypatch, borrowed):
    from kkrunner import RunManager, MemoryRunStore

    monkeypatch.chdir(tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    calculator = _calculator(work)
    manager = RunManager(MemoryRunStore())
    path = tmp_path / ("outside.inp" if borrowed == "input" else "outside.out")
    with open(path.name, "w+" if borrowed == "input" else "w+b") as handle:
        if borrowed == "input":
            owner = calculator.plan(input_file=handle, potential_file="case.pot", output_file=False)
            assert owner.input_file == str(path)
        else:
            owner = calculator.prepare(input_file="case.inp", potential_file="case.pot", output_file=handle)
        runner = owner.create_run(profile=calculator.profile, execution_manager=manager)
        try:
            if borrowed == "input":
                assert runner.spec.files.input_path == str(path)
                assert runner.record.files.input.write
                assert str(work / path.name) not in {entry.local_path for entry in runner.record.files.inputs}
                assert not (work / path.name).exists()
            else:
                assert runner.spec.files.outputs.stdout.local_path == str(path)
                assert runner.spec.files.outputs.stderr.local_path == str(path) + ".err"
        finally:
            runner.close()
            owner.close()


def test_rejected_plan_does_not_close_or_flush_borrowed_stream(tmp_path):
    from kkrunner import FileManifest, RunManager, MemoryRunStore
    from kkrunner.runs import DuplicateSubmissionError

    manager = RunManager(MemoryRunStore())
    path = tmp_path / "input.inp"
    path.write_text("original")
    with path.open("r+") as handle:
        handle.write("buffered")
        calculator = _calculator(tmp_path)
        plan = calculator.plan(input_file=handle, potential_file="case.pot", output_file=False)
        runner = plan.create_run(profile=calculator.profile, execution_manager=manager)
        with manager.preprocessing_reservation(
            FileManifest.from_declarations(directory=tmp_path, input_files=(FileSpec(path, write=True),))
        ):
            with pytest.raises(DuplicateSubmissionError):
                runner.run()
            assert not handle.closed
            assert path.read_text() == "original"
        runner.close()
        assert not handle.closed


def test_execution_preprocessing_does_not_open_output_streams(tmp_path, monkeypatch):
    from ase2sprkkr.sprkkr import _preparation
    from kkrunner.client import file_session

    from ...potentials.potentials import Potential

    potential = Potential.from_file(Path(__file__).parents[2] / "potentials" / "examples" / "FePt.new.pot")
    potential.SCF_INFO.SCFSTATUS = "START"
    calculator = SPRKKR(directory=tmp_path, empty_spheres=False, mpi=False)
    runner = calculator.create_run(potential=potential, input_parameters="SCF", task="DOS",
                                   input_file="case.inp", potential_file="case.pot",
                                   output_file="case.out")
    opened = []
    original = _preparation.open_file

    def record(filename, *args, **kwargs):
        opened.append(str(filename))
        return original(filename, *args, **kwargs)

    monkeypatch.setattr(_preparation, "open_file", record)
    def preflight(record, **kwargs):
        assert (tmp_path / "case.inp").is_file()
        assert Potential.from_file(tmp_path / "case.pot").SCF_INFO.SCFSTATUS() == "CONVERGED"
        assert not (tmp_path / "case.out").exists()
        assert not (tmp_path / "case.out.err").exists()
        raise ValueError("stop after preprocessing")

    monkeypatch.setattr(file_session, "prepare_submission", preflight)
    with pytest.raises(ValueError, match="stop after preprocessing"):
        runner.run()
    assert potential.SCF_INFO.SCFSTATUS() == "START"
    assert set(opened) == {str(tmp_path / "case.inp"), str(tmp_path / "case.pot")}
    assert {entry.local_path for entry in runner.record.files.inputs if entry.write} == set(opened)


def test_uncertain_submission_keeps_temporary_paths_and_closes_handles(tmp_path, monkeypatch):
    import shutil
    from kkrunner import RunState

    calculator = _calculator(tmp_path)
    plan = calculator.plan(directory=False, input_file=False, potential_file=False, output_file="case.out")
    runner = plan.create_run(profile=calculator.profile, error_file=False)
    directory = Path(plan.directory)
    try:
        def uncertain(*args, **kwargs):
            raise ConnectionError("lost submission reply")
        monkeypatch.setattr(runner, "_submit_native", uncertain)
        with pytest.raises(ConnectionError, match="lost submission reply"):
            runner.run()
        # An uncertain native submission must preserve its working paths.
        assert runner.record.state == RunState.SUBMITTING
        assert plan._prepared.closed
        assert plan._prepared.input_file.closed
        assert directory.is_dir()
        assert Path(plan.input_file).is_file()
        assert Path(plan.potential_file).is_file()
        assert runner.record is not None and not runner.record.state.is_terminal
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def test_detached_calculation_requires_persistent_inputs(tmp_path):
    from kkrunner.backends import SupervisedBackend

    calculator = _calculator(tmp_path)
    plan = calculator.plan(input_file=False, potential_file="case.pot", output_file="case.out")
    with pytest.raises(ValueError, match="persistent input and potential"):
        plan.create_run(profile=calculator.profile, backend=SupervisedBackend)
    assert not Path(plan.input_file).exists()
    assert not (tmp_path / "case.pot").exists()


@pytest.mark.parametrize("execute", [False, True])
def test_reused_input_changed_after_planning_is_rejected_before_writes(tmp_path, execute):
    calculator = _calculator(tmp_path)
    prepared = calculator.prepare(input_file="source.inp", potential_file="source.pot", output_file=False)
    prepared.close()
    source = tmp_path / "source.inp"
    plan = calculator.plan(input_parameters=source, potential=False, output_file="new.out")
    assert not plan.resolved_input.write
    source.write_text(source.read_text() + "\\n# changed after planning\\n")
    try:
        if execute:
            runner = plan.create_run(profile=calculator.profile)
            with pytest.raises(ValueError, match="Input parameters changed after planning"):
                runner.run()
        else:
            with pytest.raises(ValueError, match="Input parameters changed after planning"):
                plan.prepare()
        assert not (tmp_path / "new.out").exists()
    finally:
        plan.close()


def test_empty_sphere_generation_belongs_to_materialization(tmp_path, monkeypatch):
    from ase2sprkkr.sprkkr import _preparation

    calls = []
    monkeypatch.setattr(_preparation, "add_empty_spheres",
                        lambda atoms, **kwargs: calls.append(atoms))
    plan = _calculator(tmp_path).plan(input_file="case.inp", potential_file="case.pot",
                                     empty_spheres=True)
    try:
        assert calls == []
        plan.prepare()
        assert calls == [plan.resolved_potential.atoms]
    finally:
        plan.close()
