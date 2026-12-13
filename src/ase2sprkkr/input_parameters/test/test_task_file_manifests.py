import pytest

from ase2sprkkr.input_parameters.task_file import TaskFile
from ase2sprkkr.input_parameters.input_parameters import InputParameters


def test_phagen_outputs_follow_explicit_potential_name(tmp_path):
    parameters = InputParameters.create("PHAGEN")
    parameters.CONTROL.POTFIL = "Fe.pot"
    parameters.CONTROL.DATASET = "unrelated"

    expected = (str(tmp_path / "Fe.pot_ex_sprkkr"),
                str(tmp_path / "Fe.pot.only_coulomb_new"))
    assert tuple(map(str, parameters.output_files(str(tmp_path)))) == expected
    assert tuple(map(str, parameters.result_files(str(tmp_path)))) == expected


@pytest.mark.parametrize("task", ["ARPES", "AIPES", "CLPES", "BAND", "SPLEED"])
def test_spec_outputs_follow_polarization_and_task(tmp_path, task):
    p = InputParameters.create(task)
    p.CONTROL.DATASET = "Fe"
    assert p.CONTROL.ADSI() == task
    prefix = f"Fe_{task}"
    directory = str(tmp_path)
    assert p.input_files(directory) == ()
    def check(suffixes):
        spectra = tuple(str(tmp_path / (prefix + suffix)) for suffix in suffixes)
        expected = (str(tmp_path / (prefix + "_SPEC.out")), *spectra)
        if task == "CLPES":
            expected += (str(tmp_path / (prefix + "_corewf")),)
        outputs = p.output_files(directory)
        collected = tuple(str(file) for file in outputs if file.collect)
        if task == "CLPES" or suffixes == ("_data.spc",) and task in ("ARPES", "AIPES"):
            assert set(collected) == set(expected)
        else:
            assert collected == expected
        assert tuple(map(str, p.result_files(directory))) == spectra
        assert {file.pathname for file in outputs if file.scientific} == set(spectra)
        assert {file.pathname for file in outputs if not file.collect} == {
            str(tmp_path / (prefix + ".dos")),
        }
        if task == "SPLEED":
            assert all(not file.optional for file in outputs)
        if task == "ARPES" and str(p.SPEC_PH.NPOL()) == "1" and p.SPEC_PH.POL_P() == "P":
            from kkrunner.files import FileEntry
            from ase2sprkkr.input_parameters.task_definition import TaskFile
            from ase2sprkkr.sprkkr.profile import SPRKKRProfile

            manifest = SPRKKRProfile(mpi=False).create_execution(
                "true", tmp_path / "run.inp", tmp_path / "run.out", directory,
                input_files=(*p.input_files(directory), TaskFile("generated.dat", write=True)),
                output_files=outputs, cache_files=(TaskFile("cache", type="TAU", info="Internal cache",
                                                          kind="directory", optional=True),),
            ).files
            assert tuple(item.local_path for item in manifest.outputs.entries if item.local_path.endswith(".spc")) == spectra
            assert manifest.outputs.caches == (FileEntry(tmp_path / "cache", kind="tree", optional=True),)
            assert manifest.input.local_path == str(tmp_path / "run.inp")
            assert any(item.local_path == str(tmp_path / "generated.dat") and item.write for item in manifest.inputs)
            assert tuple(entry.local_path for entry in manifest.outputs.uncollected) == (str(tmp_path / (prefix + ".dos")),)
            assert not {entry.local_path for entry in manifest.outputs.uncollected} & {entry.local_path for entry in manifest.outputs.entries}

    check(("_data.spc",))
    if task in ("ARPES", "CLPES"):
        p.SPEC_PH.POL_P = "S"
        check(("_data.spc",))
        if task == "ARPES":
            for npol in (0, 3):
                p.SPEC_PH.NPOL = npol
                check(("_data_pol1.spc", "_data_pol2.spc"))
    elif task == "SPLEED":
        for diagram in (0, 1, 2):
            p.SPEC_EL.TYP = diagram
            check(("_data.spc",))

    # Legacy input.inp determines both the calculation mode and polarization.
    p.TASK.INPVER = 0
    assert tuple(map(str, p.input_files(directory))) == (str(tmp_path / "input.inp"),)
    spectra = tuple(TaskFile(tmp_path / (prefix + suffix), optional=True, scientific=True)
                    for suffix in ("_data.spc", "_data_pol1.spc", "_data_pol2.spc"))
    assert p.result_files(directory) == spectra
    assert tuple(file for file in p.output_files(directory) if file.scientific) == spectra
    if task == "ARPES":
        p.TASK.STRVER = 0
        assert tuple(map(str, p.input_files(directory))) == (
            str(tmp_path / "input.inp"), str(tmp_path / "struc.inp"),
        )


def test_manifest_rejects_duplicate_output_declarations(tmp_path):
    from ase2sprkkr.input_parameters.task_definition import TaskFile
    from ase2sprkkr.sprkkr.profile import SPRKKRProfile

    result = tmp_path / "result.dat"
    with pytest.raises(ValueError, match="Duplicate file declaration"):
        SPRKKRProfile(mpi=False).create_execution(
            "true", directory=str(tmp_path),
            input_file=tmp_path / "input.inp",
            output_file=tmp_path / "stdout.out",
            output_files=(TaskFile(result, optional=True), TaskFile(result)),
        )


def test_embedded_jxc_and_dmi_use_cluster_tensor_filenames(tmp_path):
    # DMI selects a submode of the native JXC task: the output ADSI
    # remains JXC, and CLUXCPLTENSOR writes both J and D files.
    for task in ("JXC", "DMI"):
        parameters = InputParameters.create(task)
        parameters.CONTROL.DATASET = "Fe"
        parameters.CONTROL.CLUTYPE = "embedded"
        parameters.CONTROL.POTFIL_CLU = "cluster.clupot"
        parameters.CONTROL.POTFIL = "host.pot"

        assert parameters.CONTROL.ADSI() == "JXC"
        files = parameters.file_declarations(str(tmp_path), "input", "output", "cache")
        assert str(tmp_path / "cluster.clupot") in tuple(map(str, files["input"]))
        assert files["cache"] == parameters.cache_files(str(tmp_path))
        assert tuple(map(str, files["output"])) == (
            str(tmp_path / "Fe_JXC_JJij.dat"),
            str(tmp_path / "Fe_JXC_Jij_*.agr"),
            str(tmp_path / "Fe_JXC_Dij_x.dat"),
            str(tmp_path / "Fe_JXC_Dij_y.dat"),
            str(tmp_path / "Fe_JXC_Dij_z.dat"),
            str(tmp_path / "Fe_JXC_Dij_[xyz]_*.agr"),
        )
        if task == "JXC":
            from ase2sprkkr.common.warnings import DataValidityError
            parameters.MODE.MODE = "SP-SREL"
            with pytest.raises(DataValidityError, match="Embedded JXC/DMI currently requires FREL"):
                parameters.validate("save")


@pytest.mark.parametrize("task,extension,md_suffix,emd_suffix", [
    ("COMPTON", ".mcp", "_mcp2d.dat", "_emd2d.dat"),
    ("POSANI", ".mpa", "_pan2d.dat", "_pan2d.dat"),
])
def test_momentum_density_file_roles(tmp_path, task, extension, md_suffix, emd_suffix):
    p = InputParameters.create(task)
    p.CONTROL.DATASET = "Fe"
    p.CONTROL.PRINT = 1
    for md2d, emd2d, suffix in ((False, False, extension), (True, False, md_suffix),
                                (False, True, emd_suffix)):
        p.TASK.set(MD2D=md2d, EMD2D=emd2d)
        expected = tuple(str(tmp_path / f"Fe_{task}_{part}{suffix}")
                         for part in ("BND", "COR", "TOT"))
        assert tuple(map(str, p.result_files(str(tmp_path)))) == expected
        if not (md2d or emd2d):
            expected += (str(tmp_path / f"Fe_{task}_data{extension}"),)
        assert tuple(map(str, p.output_files(str(tmp_path)))) == expected


@pytest.mark.parametrize("task, role", [
    ("BSFEK", "cache"), ("BSFKK", "cache"), ("GILBERT", "cache"),
    ("STONER", "cache"), ("TDOBS", "cache"), ("XAS", "cache"),
    ("XES", "cache"), ("XRS", "cache"), ("AES", "input"),
    ("COMPTON", "input"), ("POSANI", "input"), ("VBPES", "input"),
    ("CLXPS", "cache"), ("OPTABS", "cache"),
])
def test_tau_directory_role(task, role, tmp_path):
    p = InputParameters.create(task)
    p.CONTROL.DATASET = "Fe"
    adsi = "BLOCHSF" if task in ("BSFEK", "BSFKK") else task
    assert p.CONTROL.ADSI() == adsi
    files = p.file_declarations(str(tmp_path), "input", "cache")
    expected = TaskFile(tmp_path / f"Fe_{adsi}.tau.dir", kind="directory")
    assert expected in files[role]
    assert expected not in files["input" if role == "cache" else "cache"]
    # Path resolution is shared by TAU_DIR consumers; exercise both roles.
    if task in ("AES", "BSFEK"):
        p.CONTROL.ADSI = "CUSTOM"
        assert TaskFile(tmp_path / "Fe_CUSTOM.tau.dir", kind="directory") in p.file_declarations(str(tmp_path), role)[role]
        p.TAU.set(TAUPATH="shared", TAUDIR="custom.tau.dir")
        assert TaskFile(tmp_path / "shared/custom.tau.dir", kind="directory") in p.file_declarations(str(tmp_path), role)[role]
        p.TAU.TAUDIR = str(tmp_path / "absolute.tau.dir")
        assert TaskFile(tmp_path / "absolute.tau.dir", kind="directory") in p.file_declarations(str(tmp_path), role)[role]

@pytest.mark.parametrize("task", ["SCF", "DOS"])
def test_requested_tau_files(task, tmp_path):
    p = InputParameters.create(task)
    p.CONTROL.DATASET = "Fe"
    p.TAU.TAUDIR = "custom.tau.dir"
    directory = str(tmp_path)
    expected = str(tmp_path / "custom.tau.dir")

    def roles():
        return {role for role, files in p.file_declarations(directory, "cache", "output").items()
                if any(file.pathname == expected for file in files)}

    assert not roles()
    p.CONTROL.WRTAU = True
    assert roles() == {"output"}
    if task == "DOS":
        p.CONTROL.RDTAU = True
        assert roles() == {"cache"}
        p.CONTROL.WRTAU = False
        assert roles() == {"cache"}

@pytest.mark.parametrize("task", (
    # Tasks whose default pattern names are not covered by the native-prefix tests.
    "MECHECK", "OPTABS",
    "PLOT2DPOT", "PLOT2DPR", "PLOT2DRHO", "PLOTPOT", "PLOTPRS", "PLOTRHO",
    "PLOTSFN", "SIGMA", "XES", "XRS",
))
def test_native_output_patterns_are_declared_as_patterns(tmp_path, task):
    from glob import has_magic
    from pathlib import Path

    parameters = InputParameters.create(task)
    parameters.CONTROL.DATASET = "Fe"
    if task == "MECHECK":
        parameters.TASK.INITIALSTATE = "CORE"
        parameters.ENERGY.NE = 2

    outputs = parameters.output_files(str(tmp_path))
    patterns = [file for file in outputs if has_magic(Path(file.pathname).name)]
    assert patterns
    assert all(declaration.kind == "pattern" for declaration in patterns)
    assert all(file.kind == "file" for file in outputs
               if not has_magic(Path(file.pathname).name) and file.kind != "directory")


@pytest.mark.parametrize("task,pattern", [
    ("AES", "Fe_CUSTOM*.{shell}.aes"),
    ("CLXPS", "Fe_CUSTOM*.{shell}.xps"),
    ("APS", "Fe_CUSTOM.*.{shell}.aps"),
    ("NRAES", "Fe_CUSTOM.*.{shell}.aes"),
])
def test_core_shell_filename_patterns(tmp_path, task, pattern):
    from glob import has_magic
    from pathlib import Path

    p = InputParameters.create(task)
    p.CONTROL.set(DATASET="Fe", ADSI="CUSTOM")
    # Exercise the shared shell-label conversion on one representative task.
    shells = (("1S", "K"), ("2P", "L23"), ("3D", "M45")) if task == "AES" else (("2P", "L23"),)
    for core, shell in shells:
        p.TASK.CL = core
        assert TaskFile(tmp_path / pattern.format(shell=shell), kind="pattern", scientific=True) in p.result_files(str(tmp_path))
        for file in p.output_files(str(tmp_path)):
            if file.kind != "directory":
                assert file.kind == ("pattern" if has_magic(Path(file.pathname).name) else "file")


def test_vbpes_final_state_filenames(tmp_path):
    p = InputParameters.create("VBPES")
    p.CONTROL.set(DATASET="Fe", ADSI="CUSTOM")
    p.TASK.USETAUNN = True
    for energy, label in ((0.49, 0), (0.5, 1253), (1.5, 1486), (2.5, 2), (1253.6, 1253)):
        p.TASK.EPHOT = energy
        files = p.file_declarations(str(tmp_path), "cache", "output")
        assert str(tmp_path / f"Fe_CUSTOM.tau.dir.F_{label}") in tuple(map(str, files["cache"]))
        assert str(tmp_path / f"Fe_CUSTOM.dos.F_{label}") in tuple(map(str, files["output"]))
