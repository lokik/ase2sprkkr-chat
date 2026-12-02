import pytest

from ase2sprkkr.input_parameters.input_parameters import InputParameters


def test_dos_output_is_namespaced_by_dataset(tmp_path):
    parameters = InputParameters.create("DOS")
    parameters.CONTROL.DATASET = "Fe"

    assert tuple(map(str, parameters.output_files(str(tmp_path)))) == (str(tmp_path / "Fe_DOS.dos"),)
    assert parameters.output_files(str(tmp_path))[0].type == "DOS"


def test_scf_declares_new_potential_as_output(tmp_path):
    parameters = InputParameters.create("SCF")
    parameters.CONTROL.POTFIL = "Fe.pot"

    files = parameters.output_files(str(tmp_path))
    assert tuple(map(str, files)) == (
        str(tmp_path / "Fe.pot_new"), str(tmp_path / "*_SCFSTART.dos"),
    )
    assert not files[0].optional
    assert files[1].optional

    # FULLPOT adds an optional shape-function cache for the same SCF task.
    parameters.SCF.FULLPOT = True
    parameters.CONTROL.SFNFIL = "Fe.sfn"
    assert tuple(map(str, parameters.cache_files(str(tmp_path)))) == (str(tmp_path / "Fe.sfn"),)


@pytest.mark.parametrize(
    ("task", "cache_name"),
    (
        pytest.param("XAS", "Fe_XAS.tau.dir", id="xas"),
        pytest.param("BSFEK", "Fe_BLOCHSF.tau.dir", id="bsfek"),
    ),
)
def test_task_reuses_dataset_tau_directory_as_optional_cache(tmp_path, task, cache_name):
    parameters = InputParameters.create(task)
    parameters.CONTROL.DATASET = "Fe"

    caches = parameters.cache_files(str(tmp_path))
    assert tuple(map(str, caches)) == (str(tmp_path / cache_name),)
    assert caches[0].kind == "directory"


def test_gilbert_fluctuation_file_is_required_for_m_t(tmp_path):
    parameters = InputParameters.create("GILBERT")
    parameters.TASK.SETFLUCT = "M_T"
    parameters.TASK.FLUCTFIL = "magnetization.dat"

    assert tuple(map(str, parameters.input_files(str(tmp_path)))) == (
        str(tmp_path / "magnetization.dat"),
    )


def test_phagen_outputs_follow_explicit_potential_name(tmp_path):
    parameters = InputParameters.create("PHAGEN")
    parameters.CONTROL.POTFIL = "Fe.pot"
    parameters.CONTROL.DATASET = "unrelated"

    assert tuple(map(str, parameters.output_files(str(tmp_path)))) == (
        str(tmp_path / "Fe.pot_ex_sprkkr"),
        str(tmp_path / "Fe.pot.only_coulomb_new"),
    )


def test_jxc_output_files_change_with_relativistic_mode(tmp_path):
    parameters = InputParameters.create("JXC")
    parameters.CONTROL.DATASET = "Fe"
    parameters.MODE.MODE = "FREL"

    assert tuple(map(str, parameters.output_files(str(tmp_path)))) == (
        str(tmp_path / "Fe_JXC_XCPLTEN_Jij.dat"),
        str(tmp_path / "Fe_JXC_XCPLTEN_Jij_*.agr"),
        str(tmp_path / "Fe_JXC_XCPLTEN_Dij.dat"),
        str(tmp_path / "Fe_JXC_XCPLTEN_Dij_[xyz]_*.agr"),
    )

    parameters.MODE.MODE = "SP-SREL"
    assert tuple(map(str, parameters.output_files(str(tmp_path)))) == (
        str(tmp_path / "Fe_JXC_J_ij.dat"),
        str(tmp_path / "Fe_JXC_Jij_*.agr"),
    )


def test_spec_inputs_follow_native_flags(tmp_path):
    for task in ("ARPES", "AIPES", "BAND", "SPLEED", "CLPES"):
        parameters = InputParameters.create(task)
        parameters.CONTROL.DATASET = "Fe"
        assert parameters.input_files(str(tmp_path)) == ()
        parameters.TASK.INPVER = 0
        assert tuple(map(str, parameters.input_files(str(tmp_path)))) == (
            str(tmp_path / "input.inp"),
        )
        parameters.TASK.STRVER = 0
        assert tuple(map(str, parameters.input_files(str(tmp_path)))) == (
            str(tmp_path / "input.inp"), str(tmp_path / "struc.inp"),
        )


def test_spec_outputs_follow_polarization_and_task(tmp_path):
    for task in ("ARPES", "AIPES", "CLPES"):
        parameters = InputParameters.create(task)
        parameters.CONTROL.DATASET = "Fe"
        outputs = (
            str(tmp_path / f"Fe_{task}_SPEC.out"),
            str(tmp_path / f"Fe_{task}_data.spc"),
        )
        if task == "CLPES":
            outputs += (str(tmp_path / "Fe_CLPES_corewf"),)
        assert {str(file) for file in parameters.output_files(str(tmp_path)) if file.collect} == set(outputs)

        # Selecting S polarization does not itself enable two output channels.
        parameters.SPEC_PH.POL_P = "S"
        assert {str(file) for file in parameters.output_files(str(tmp_path)) if file.collect} == set(outputs)

        if task != "CLPES":
            for npol in (0, 3):
                parameters.SPEC_PH.NPOL = npol
                output_files = parameters.output_files(str(tmp_path))
                expected = (
                    str(tmp_path / f"Fe_{task}_SPEC.out"),
                    str(tmp_path / f"Fe_{task}_data_pol1.spc"),
                    str(tmp_path / f"Fe_{task}_data_pol2.spc"),
                )
                assert tuple(str(file) for file in output_files if file.collect) == expected

    parameters = InputParameters.create("BAND")
    parameters.CONTROL.DATASET = "Fe"
    assert tuple(str(file) for file in parameters.output_files(str(tmp_path)) if file.collect) == (
        str(tmp_path / "Fe_BAND_SPEC.out"), str(tmp_path / "Fe_BAND_data.spc"),
    )

    parameters = InputParameters.create("SPLEED")
    parameters.CONTROL.DATASET = "Fe"
    for diagram in (0, 1, 2):
        parameters.SPEC_EL.TYP = diagram
        declared = parameters.output_files(str(tmp_path))
        assert tuple(map(str, (f for f in declared if f.collect))) == (
            str(tmp_path / "Fe_SPLEED_SPEC.out"), str(tmp_path / "Fe_SPLEED_data.spc"),
        )
        assert all(not f.optional for f in declared)
        assert {str(file) for file in declared if not file.collect} == {str(tmp_path / "Fe_SPLEED.dos")}


def test_scf_invalid_grid_and_mixing_are_rejected():
    from ase2sprkkr.common.warnings import DataValidityError

    parameters = InputParameters.create("SCF")
    parameters.ENERGY.GRID = 3
    parameters.ENERGY.NE = 1
    with pytest.raises(DataValidityError, match="NE>=2"):
        parameters.validate("save")

    parameters = InputParameters.create("SCF")
    parameters.SCF.FULLPOT = True
    parameters.SCF.ALG = "TCHEBY"
    with pytest.raises(DataValidityError, match="TCHEBY"):
        parameters.validate("save")

def test_dos_native_energy_constraints():
    from ase2sprkkr.common.warnings import DataValidityError, DataValidityWarning

    parameters = InputParameters.create("DOS")
    parameters.CONTROL.POTFIL = "Fe.pot"
    parameters.ENERGY.NE = 1
    with pytest.raises(DataValidityError, match="two energy points"):
        parameters.validate("save")
    parameters.ENERGY.NE = 300
    parameters.ENERGY.ImE = 0.0
    with pytest.warns(DataValidityWarning, match="real axis"):
        parameters.validate("save")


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


def test_embedded_jxc_requires_frel_in_current_native_audit():
    from ase2sprkkr.common.warnings import DataValidityError

    parameters = InputParameters.create("JXC")
    parameters.CONTROL.POTFIL = "host.pot"
    parameters.CONTROL.POTFIL_CLU = "cluster.clupot"
    parameters.CONTROL.CLUTYPE = "embedded"
    parameters.MODE.MODE = "SP-SREL"
    with pytest.raises(DataValidityError, match="Embedded JXC/DMI currently requires FREL"):
        parameters.validate("save")

def test_user_facing_result_files_are_also_collected_outputs(tmp_path):
    directory = str(tmp_path)
    for task in ("DOS", "BSFEK", "BSFKK", "XAS", "JXC", "DMI", "GILBERT", "ARPES", "AIPES", "BAND", "CLPES", "SPLEED"):
        parameters = InputParameters.create(task)
        parameters.CONTROL.DATASET = "Fe"
        results = parameters.result_files(directory)
        outputs = parameters.output_files(directory)
        assert results, task
        assert set(map(str, results)) <= set(map(str, outputs)), task
        assert {file.pathname for file in outputs if file.scientific} == {
            file.pathname for file in results if file.collect
        }, task
        if task in ("ARPES", "AIPES", "BAND", "CLPES", "SPLEED"):
            assert all(str(file).endswith(".spc") for file in results)


def test_scf_potential_is_output_but_not_a_scientific_result(tmp_path):
    p = InputParameters.create("SCF")
    p.CONTROL.POTFIL = "Fe.pot"
    outputs = p.output_files(str(tmp_path))
    assert str(tmp_path / "Fe.pot_new") in set(map(str, outputs))
    assert p.result_files(str(tmp_path)) == ()
    assert not any(file.scientific for file in outputs)


def test_spec_result_declarations_obey_polarization(tmp_path):
    parameters = InputParameters.create("ARPES")
    parameters.CONTROL.DATASET = "Fe"
    assert tuple(map(str, parameters.result_files(str(tmp_path)))) == (
        str(tmp_path / "Fe_ARPES_data.spc"),
    )
    parameters.SPEC_PH.NPOL = 0
    assert tuple(map(str, parameters.result_files(str(tmp_path)))) == (
        str(tmp_path / "Fe_ARPES_data_pol1.spc"),
        str(tmp_path / "Fe_ARPES_data_pol2.spc"),
    )


def test_spec_output_manifest_contains_collision_only_dos(tmp_path):
    p = InputParameters.create("ARPES")
    p.CONTROL.DATASET = "Fe"
    outputs = p.output_files(str(tmp_path))
    assert {str(f): f.collect for f in outputs} == {
        str(tmp_path / "Fe_ARPES_SPEC.out"): True,
        str(tmp_path / "Fe_ARPES_data.spc"): True,
        str(tmp_path / "Fe_ARPES.dos"): False,
    }
    assert tuple(str(f) for f in p.result_files(str(tmp_path))) == (
        str(tmp_path / "Fe_ARPES_data.spc"),
    )


@pytest.mark.parametrize(
    ("task", "diagnostic"),
    [("COMPTON", "Fe_COMPTON_data.mcp"), ("POSANI", "Fe_POSANI_data.mpa")],
)
def test_optional_diagnostic_dump_is_not_a_user_facing_result(tmp_path, task, diagnostic):
    p = InputParameters.create(task)
    p.CONTROL.DATASET = "Fe"
    p.CONTROL.PRINT = 1
    outputs = p.output_files(str(tmp_path))
    results = p.result_files(str(tmp_path))
    expected = str(tmp_path / diagnostic)
    assert expected in tuple(map(str, outputs))
    assert expected not in tuple(map(str, results))


def test_phagen_export_is_a_result_not_a_temporary_cache(tmp_path):
    p = InputParameters.create("PHAGEN")
    p.CONTROL.POTFIL = "Fe.pot"
    expected = (
        str(tmp_path / "Fe.pot_ex_sprkkr"),
        str(tmp_path / "Fe.pot.only_coulomb_new"),
    )
    assert tuple(map(str, p.result_files(str(tmp_path)))) == expected
    assert tuple(map(str, p.output_files(str(tmp_path)))) == expected


def test_task_definition_keeps_explicit_roles_and_resolves_full_output_contract(tmp_path):
    from ase2sprkkr.input_parameters.task_definition import TaskDefinition, TaskFile

    task = TaskDefinition(
        "DOS",
        output_files=("data.dos", "log.out"),
        result_files=(TaskFile("data.dos", type="DOS"),),
    )
    assert tuple(map(str, task.output_files)) == ("data.dos", "log.out")
    assert tuple(map(str, task.result_files)) == ("data.dos",)

    parameters = InputParameters.create("DOS")
    parameters.CONTROL.DATASET = "Fe"
    registry = parameters.input_parameters_registry
    assert tuple(map(str, registry.files_for_task(task, parameters, str(tmp_path), "output"))) == (
        str(tmp_path / "data.dos"), str(tmp_path / "log.out"),
    )

    dos = parameters.task_definition
    assert dos.output_files == ()
    assert tuple(map(str, dos.result_files)) == ("{DATASET_ADSI}.dos",)
    assert tuple(map(str, parameters.output_files(str(tmp_path)))) == (str(tmp_path / "Fe_DOS.dos"),)


@pytest.mark.parametrize("polarizations, expected", [
    (1, ("Fe_ARPES_data.spc",)),
    (0, ("Fe_ARPES_data_pol1.spc", "Fe_ARPES_data_pol2.spc")),
])
def test_execution_receives_concrete_file_specs_after_task_resolution(tmp_path, polarizations, expected):
    from kkrunner.files import FileEntry
    from ase2sprkkr.input_parameters.task_definition import TaskFile
    from ase2sprkkr.sprkkr.profile import SPRKKRProfile

    parameters = InputParameters.create("ARPES")
    parameters.CONTROL.DATASET = "Fe"
    parameters.TASK.INPVER = 0
    parameters.SPEC_PH.NPOL = polarizations
    declarations = parameters.output_files(str(tmp_path))
    spec = SPRKKRProfile(mpi=False).create_execution(
        "true", tmp_path / "run.inp", tmp_path / "run.out", str(tmp_path),
        input_files=(*parameters.input_files(str(tmp_path)),
                     TaskFile("generated.dat", write=True)),
        output_files=declarations,
        cache_files=(TaskFile("cache", type="TAU", info="Internal cache",
                              kind="directory", optional=True),),
    )
    manifest = spec.files
    assert tuple(item.local_path for item in manifest.outputs.entries if item.local_path.endswith(".spc")) == tuple(
        str(tmp_path / name) for name in expected
    )
    assert manifest.outputs.caches == (FileEntry(tmp_path / "cache", kind="tree", optional=True),)
    assert manifest.input.local_path == str(tmp_path / "run.inp")
    assert any(item.local_path == str(tmp_path / "generated.dat") and item.write
               for item in manifest.inputs)
    assert manifest.outputs.uncollected


def test_task_file_is_not_implicitly_a_path():
    import os
    from ase2sprkkr.input_parameters.task_file import TaskFile, as_file_spec
    from kkrunner import FileSpec

    declaration = TaskFile("cache", optional=True, kind="directory", write=True)
    with pytest.raises(TypeError):
        os.fspath(declaration)
    assert as_file_spec(declaration) == FileSpec(
        "cache", optional=True, kind="directory", write=True,
    )
    with pytest.raises(TypeError):
        as_file_spec(TaskFile(lambda parameters: "cache"))
