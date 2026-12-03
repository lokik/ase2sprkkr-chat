import argparse
from types import SimpleNamespace

import pytest

from ase2sprkkr_cli.commands import test as test_command


@pytest.mark.smoke
@pytest.mark.parametrize("arguments", [
    ["-k", "remote_executor_over_ssh or remote_executor_runs_psij_slurm_over_ssh"],
    ["test_remote.py", "-k", "remote", "--maxfail=1"],
])
def test_pytest_arguments_preserve_unknown_option_order(arguments):
    parser = argparse.ArgumentParser()
    test_command.parser(parser)
    args, remainder = parser.parse_known_args(arguments)
    getattr(args, test_command.unknowns).extend(remainder)
    assert args.pytest_arguments == arguments


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ([], []),
        (["--smoke"], ["-m", "(smoke)"]),
        (["--no-smoke"], ["-m", "(not smoke)"]),
        (["--fast"], ["-m", "(not slow)"]),
        (["--smoke", "--fast"], ["-m", "(smoke) and (not slow)"]),
        (["--no-smoke", "--fast"], ["-m", "(not smoke) and (not slow)"]),
    ],
)
def test_test_command_smoke_and_fast_flags(options, expected, monkeypatch):
    calls = []
    monkeypatch.setattr("subprocess.run", lambda argv: calls.append(argv) or SimpleNamespace(returncode=0))
    parser = argparse.ArgumentParser()
    test_command.parser(parser)
    args = parser.parse_args(options)
    with pytest.raises(SystemExit) as error:
        test_command.run(args, {})
    assert error.value.code == 0
    assert len(calls) == 1
    assert calls[0][1:3] == ["-m", "pytest"]
    assert calls[0][8:] == expected


def test_smoke_and_no_smoke_are_mutually_exclusive():
    parser = argparse.ArgumentParser()
    test_command.parser(parser)
    with pytest.raises(SystemExit) as error:
        parser.parse_args(["--smoke", "--no-smoke"])
    assert error.value.code == 2


def test_smoke_selection_intersects_forwarded_pytest_marker():
    assert test_command._pytest_selection(
        ["-q", "-m", "not remote", "-k", "parsing", "--durations=10"],
        fast=True, smoke=True,
    ) == ["-q", "-k", "parsing", "--durations=10",
          "-m", "(smoke) and (not slow) and ((not remote))"]

