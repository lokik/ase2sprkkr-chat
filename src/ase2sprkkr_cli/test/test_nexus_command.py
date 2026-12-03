"""Command-line SPC -> NeXus conversion and optional-dependency regressions."""

import argparse
import sys

import pytest

from ase2sprkkr_cli.commands import nexus
from ase2sprkkr_cli.errors import CLIUsageError
from ase2sprkkr_cli.main import run as cli_run



def parse_args(*argv):
    parser = argparse.ArgumentParser()
    nexus.parser(parser)
    return parser.parse_args(argv)


def test_nexus_requires_spc_file():
    with pytest.raises(SystemExit):
        parse_args()


def test_missing_optional_dependency_is_cli_usage_error(tmp_path, monkeypatch, capsys):
    source = tmp_path / "sample.spc"
    source.write_text("placeholder", encoding="utf-8")
    monkeypatch.setitem(sys.modules, "h5py", None)

    # Exercise the actual dispatcher: a normal usage error, no traceback.
    with pytest.raises(SystemExit) as exc:
        cli_run(["nexus", str(source)])
    assert exc.value.code == -2
    printed = capsys.readouterr()
    assert "ase2sprkkr[nexus]" in printed.out
    assert "pip install" in printed.out
    assert "Traceback" not in printed.err
    assert not source.with_suffix(".nxs").exists()


@pytest.mark.parametrize("option,match", [
    ("overwrite", "must not overwrite"),
    ("missing_input", "input file not found"),
    ("missing_source", "SPC file not found"),
])
def test_invalid_nexus_paths_are_usage_errors(tmp_path, option, match):
    source = tmp_path / "sample.spc"
    arguments = [str(source)]
    if option != "missing_source":
        source.write_text("native data")
    if option == "overwrite":
        arguments += ["-o", str(source)]
    elif option == "missing_input":
        arguments += ["-i", str(tmp_path / "missing.inp")]
    with pytest.raises(CLIUsageError, match=match):
        nexus.run(parse_args(*arguments))
    if source.exists():
        assert source.read_text() == "native data"


def test_explicit_input_file_is_forwarded_to_writer(tmp_path, monkeypatch, capsys):
    pytest.importorskip("h5py")
    from ase2sprkkr.result_files import ResultFile

    source = tmp_path / "spectrum.spc"
    source.touch()
    params = tmp_path / "experiment.inp"
    params.write_text("TASK ARPES\n", encoding="utf-8")
    target = tmp_path / "output.nxs"
    received = []

    class Spectrum:
        def to_nexus(self, path, *, input_file):
            received.append((path, input_file))
            return path

    monkeypatch.setattr(
        ResultFile, "from_file", staticmethod(
            lambda path, *, try_only: Spectrum()
        ),
    )
    cli_run(["nexus", str(source), "-o", str(target), "-i", str(params)])
    assert received == [(target, params)]
    assert str(target) in capsys.readouterr().out
