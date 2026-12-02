"""The SCF prefilter must avoid parsing unrelated outputs."""

from pathlib import Path

import pytest

from ase2sprkkr.outputs import looks_like_scf_output


EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def _banner(executable="KKRSCF", version="9.7"):
    return (
        b"**************************************************************\n"
        + f"  *       {executable}  VERSION  {version}     (C) H. Ebert    *\n".encode()
        + b"**************************************************************\n"
    )


@pytest.mark.parametrize("version", ["9.7", "10.0", "2026.1", "8.5.aug08"])
def test_scf_header_probe_accepts_multiple_versions(tmp_path, version):
    output = tmp_path / "calculation.out"
    output.write_bytes(_banner(version=version) + b"  TASK = SCF\n")
    assert looks_like_scf_output(output)


@pytest.mark.parametrize(("content", "expected"), [
    (b"  *       KKR DOS VERSION 9.7      *\n", False),
    (b"  *       KKRBSF VERSION 9.7       *\n", False),
    (b"  *       ANOTHERKKRSCF VERSION    *\n", False),
    (b"  *       KKRSCF_SUFFIX VERSION    *\n", False),
    (b"", False),
    (_banner("KKRGEN") + b" Previous executable: KKRSCF\n" + _banner() + b" TASK = BSF\n", False),
    *[(_banner() + f" TASK = {task}\n".encode(), False) for task in ("BSF", "DOS", "JXC", "ARPES")],
    *[(_banner() + b" preceding native output\n" * 700 + f" TASK = {task}\n".encode(), task == "SCF")
      for task in ("SCF", "BSF")],
    (_banner() + b" TASK = BSF\n TASK = SCF\n", False),
    (b" " * 8192 + _banner() + b" TASK = SCF\n", False),
])
def test_scf_header_probe_distinguishes_native_tasks(tmp_path, content, expected):
    output = tmp_path / "calculation.out"
    output.write_bytes(content)
    assert looks_like_scf_output(output) is expected


@pytest.mark.parametrize("suffix", [
    b"",
    b"  FILES:\n potential: Fe.pot\n",
    b"  TASK = NONE\n  FILES:\n",
])
def test_scf_header_probe_legacy_fallback_without_explicit_task(tmp_path, suffix):
    output = tmp_path / "legacy.out"
    output.write_bytes(_banner() + suffix)
    assert looks_like_scf_output(output)


def test_scf_header_probe_treats_unreadable_paths_as_non_matches(tmp_path):
    assert not looks_like_scf_output(tmp_path / "missing.out")
    assert not looks_like_scf_output(tmp_path)


@pytest.mark.parametrize(("filename", "expected"), [
    ("Al_SCF.out", True),
    ("Fe2Al_SCF.out", True),
    ("scf.out", True),
    ("Fe_jxc.out", False),
])
def test_scf_header_probe_on_real_sprkkr_examples(filename, expected):
    assert looks_like_scf_output(EXAMPLES / filename) is expected


@pytest.mark.parametrize(("reported", "expected", "matches"), [
    ("Fe.pot_new", "Fe.pot_new", True),
    ("Fe_other.pot_new", "Fe.pot_new", False),
    ("subdir/Fe.pot_new", "subdir/Fe.pot_new", True),
    ("subdir/Fe.pot_new", "Fe.pot_new", False),
])
def test_scf_header_probe_checks_produced_potential_not_input(
    tmp_path, reported, expected, matches,
):
    out = tmp_path / "Fe_SCF.out"
    out.write_bytes(
        _banner()
        + b"  TASK = SCF\n  FILES:\n"
        + b"  potential : ( 4) original_input.pot\n"
        + b"  parameters for SCF-cycle\n"
        + f"  pot-file :  {reported}\n".encode()
    )
    assert looks_like_scf_output(out, tmp_path / expected) is matches
    assert looks_like_scf_output(out)


@pytest.mark.parametrize(("body", "scf"), [
    (b" TASK = SCF\n FILES:\n potential: Fe.pot\n", True),
    (b" TASK = DOS\n pot-file : Fe.pot_new\n", False),
    (b" pot-file : Fe.pot_new\n TASK = DOS\n", False),
    (b" TASK = SCF\n" + b" unrelated output text\n" * 13000 + b" pot-file : Fe.pot_new\n", True),
    (b" TASK = SCF\n pot-file : \n", True),
])
def test_scf_header_probe_requires_produced_potential_within_scan_limit(tmp_path, body, scf):
    output = tmp_path / "case.out"
    output.write_bytes(_banner() + body)
    assert looks_like_scf_output(output) is scf
    assert not looks_like_scf_output(output, tmp_path / "Fe.pot_new")


@pytest.mark.parametrize(("example", "produced"), [
    ("Al_SCF.out", "Al.pot_new_new"),
    ("scf.out", "CoPt_mag001-bas.pot_new"),
])
def test_scf_header_probe_matches_native_scf_pot_file(example, produced):
    out = EXAMPLES / example
    assert looks_like_scf_output(out, out.parent / produced)
    assert not looks_like_scf_output(out, out.parent / "unrelated.pot_new")


@pytest.mark.parametrize("line", [
    b"          pot-file  :  Al.pot_new_new\n",
    b"\tpot-file\t: Fe.pot_new\r\n",
    b"pot-file : Fe.pot_new\n",
])
def test_scf_header_probe_reads_pot_file_with_native_whitespace(tmp_path, line):
    output = tmp_path / "sample.out"
    output.write_bytes(
        _banner()
        + b"TASK = SCF\nFILES:\npotential : original.pot\n"
        + b"parameters for SCF-cycle\n"
        + line
    )
    name = line.split(b":", 1)[1].strip().decode()
    assert looks_like_scf_output(output, tmp_path / name)
    assert not looks_like_scf_output(output, tmp_path / "unrelated.pot_new")
