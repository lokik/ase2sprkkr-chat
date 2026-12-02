"""Stderr routes are declarations, not opened application handles."""

import os
from pathlib import Path

from ase.build import bulk
from kkrunner.client import ExecutionClient
from ..calculator import SPRKKR
from ..profile import SPRKKRProfile


def _calculator(tmp_path):
    return SPRKKR(
        atoms=bulk("Fe"),
        directory=tmp_path,
        profile=SPRKKRProfile(mpi=False),
        empty_spheres=False,
    )


def test_default_error_file_is_output_file_plus_err(tmp_path):
    runner = _calculator(tmp_path).create_run(executor=ExecutionClient())
    try:
        output_name = os.fspath(runner.spec.output_file)
        error_name = os.fspath(runner.spec.error_file)
        assert error_name == output_name + ".err"
        assert not Path(error_name).exists()
    finally:
        runner.close()


def test_error_file_true_explicitly_merges_with_output(tmp_path):
    runner = _calculator(tmp_path).create_run(executor=ExecutionClient(), error_file=True)
    try:
        assert os.fspath(runner.spec.error_file) == os.fspath(runner.spec.output_file)
        assert sum(os.fspath(item) == os.fspath(runner.spec.output_file)
                   for item in runner.spec.output_files) == 1
    finally:
        runner.close()


def test_explicit_error_file_path_is_resolved_in_calculation_directory(tmp_path):
    runner = _calculator(tmp_path).create_run(
        executor=ExecutionClient(), error_file="logs/stderr.txt", create_subdirs=True,
    )
    try:
        assert os.fspath(runner.spec.error_file) == os.fspath(tmp_path / "logs" / "stderr.txt")
        assert not Path(runner.spec.error_file).exists()
    finally:
        runner.close()


def test_error_file_false_plans_temporary_path_without_opening_it(tmp_path):
    runner = _calculator(tmp_path).create_run(executor=ExecutionClient(), error_file=False)
    error_path = Path(runner.spec.error_file)
    try:
        assert error_path != Path(runner.spec.output_file)
        assert error_path.parent == tmp_path
        assert not error_path.exists()
    finally:
        runner.close()
    assert not error_path.exists()
