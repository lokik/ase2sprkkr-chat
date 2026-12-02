"""Scientifically meaningful result tabs are selected by task metadata."""
from pathlib import Path

from ase2sprkkr.input_parameters.input_parameters import InputParameters
from ase2sprkkr.outputs.task_result import TaskResult
from ase2sprkkr.outputs import ResultLoader


def _assemble(result):
    for option in result.files.items().values():
        Path(option.path()).touch()
    ResultLoader().associate_result(result)


def _result(parameters, directory):
    parameters.CONTROL.POTFIL = "Fe.pot"
    return TaskResult(
        parameters, None, str(directory), task_name=parameters.task_name
    )


def test_scf_potential_and_command_log_remain_managed_but_not_result_tabs(tmp_path):
    p = InputParameters.create("SCF")
    p.CONTROL.POTFIL = "Fe.pot"
    result = _result(p, tmp_path)
    result.files.add_file("potential-new", "Fe.pot_new")
    result.files.add_file("output", "Fe_SCF.out")

    _assemble(result)
    assert "potential-new" in result.output_values
    assert "output" in result.output_values
    assert result.result_values == {}


def test_dos_data_is_presented_but_log_and_input_are_not(tmp_path, monkeypatch):
    p = InputParameters.create("DOS")
    p.CONTROL.DATASET = "Fe"
    result = _result(p, tmp_path)
    result.files.add_file("DOS", "Fe_DOS.dos", "dos")
    result.files.add_file("output", "Fe_DOS.out")
    result.files.add_file("input", "Fe_DOS.inp")

    _assemble(result)

    def unexpected(*args):
        raise AssertionError("Presentation must not resolve scientific declarations")

    monkeypatch.setattr(InputParameters, "result_files", unexpected)
    monkeypatch.setattr(InputParameters, "output_files", unexpected)
    monkeypatch.setattr(p.input_parameters_registry, "files_for_task", unexpected)
    assert list(result.result_values) == ["DOS"]
    assert set(result.output_values) == {"DOS", "output", "input", "potential"}


def test_jxc_result_patterns_include_multiple_agr_outputs(tmp_path):
    p = InputParameters.create("JXC")
    p.CONTROL.DATASET = "Fe"
    p.MODE.MODE = "FREL"
    result = _result(p, tmp_path)
    result.files.add_file("jxc", "Fe_JXC_XCPLTEN_Jij.dat", "jxc")
    result.files.add_file("plot1", "Fe_JXC_XCPLTEN_Jij_x.agr", "agr")
    result.files.add_file("plot2", "Fe_JXC_XCPLTEN_Jij_y.agr", "agr")
    result.files.add_file("unrelated", "Fe_JXC_tmp.dat")

    _assemble(result)
    assert set(result.result_values) == {"jxc", "plot1", "plot2"}
    assert "unrelated" in result.output_values


def test_result_values_deduplicates_parser_aliases_for_same_output(tmp_path):
    p = InputParameters.create("DOS")
    p.CONTROL.DATASET = "Fe"
    result = _result(p, tmp_path)
    result.files.add_file("DOS", "Fe_DOS.dos", "dos")
    result.files.add_file("alias", "Fe_DOS.dos", "dos")
    _assemble(result)
    assert len([file for file in result.output_values.values() if file.path().endswith('.dos')]) == 2
    assert len(result.result_values) == 1
    assert next(iter(result.result_values)) == "DOS"


def test_recorded_cache_membership_does_not_reinterpret_task_declarations(tmp_path, monkeypatch):
    from kkrunner.files import FileEntry, FileManifest, OutputFiles

    result = _result(InputParameters.create("DOS"), tmp_path)
    result.file_manifest = FileManifest(outputs=OutputFiles(declarations=None, caches=(
        FileEntry(tmp_path / "cache.dat"), FileEntry(tmp_path / "typed.dos"),
    )))
    result.files.add_file("internal", "cache.dat")
    result.files.add_file("typed", "typed.dos", "dos")
    result.files.add_file("other", "other.dat")
    result.files.add_file("late", "cache-other.dat")

    def unexpected(*args):
        raise AssertionError("Recorded cache membership must not depend on current task declarations")

    monkeypatch.setattr(InputParameters, "cache_files", unexpected)
    assert tuple(result.output_values) == ("typed", "other", "late")
