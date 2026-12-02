import os
import pickle
import re
import tempfile

import numpy as np
import pyparsing as pp
import pytest
from kkrunner import TaskFile

from ...common.grammar_types import Keyword
from ...common.warnings import DataValidityError, DataValidityWarning, catch_warnings_of
from ..input_parameters import InputParameters
from ..task_definition import TaskDefinition


# Expected native defaults and omission rules, checked during the universal
# input roundtrip rather than serializing each task again in a separate test.
# (MPI, option values, omitted TASK keys, absent input fragments, present fragments)
_NATIVE_DEFAULTS = {
    "AES": (False, {"TASK.NEME": 10, "TASK.CL": "2P"}, "NEME IT CL", ("EMAX=",), ()),
    "BONDING": (False, {"TAU.MOL": True, "TAU.BZINT": "CLUSTER", "TAU.NSHLCLU": 0},
                "", (), ("EMAX=1.0", "MOL", "NSHLCLU=0")),
    "BSDOSIJ": (True, {"ENERGY.GRID": ["3"], "TAU.BZINT": "POINTS"}, "", ("EMAX=",), ()),
    "CLXPS": (False, {"TASK.CL": "2P", "TASK.EPHOT": 1253.6, "TASK.ImE": .01,
                      "ENERGY.NE": [18]}, "ME IT CL EPHOT ImE", (), ()),
    "EKREL": (True, {"TASK.NK": 1000, "TASK.NE": 501, "TASK.EMIN": .01, "TASK.EMAX": 1,
                     "TASK.ESLICE": None, "TASK.NKDIR": 0}, "NK NE EMIN EMAX ESLICE KPATH NKDIR", (), ()),
    "PHAGEN": (False, {"SCF.VXC": "VWN", "ENERGY.NE": [32]}, "", (), ("PHAGEN",)),
    "PLOT2DPR": (False, {"TASK.AVEC": [2.,0.,0.], "TASK.BVEC": [0,2,0],
                         "TASK.DVEC": [0.,0.,0.], "TASK.NA": 50, "TASK.NB": None,
                         "ENERGY.NE": [1]}, "AVEC BVEC DVEC NA NB", (), ()),
    "PLOTPRS": (False, {"ENERGY.NE": [1], "ENERGY.GRID": ["1"], "ENERGY.EMAX": None,
                        "SITES.NL": None}, "", ("\tEMAX=",), ("\tNE={1}",)),
    "STONER": (False, {"ENERGY.GRID": ["0"], "ENERGY.NE": [1], "ENERGY.ImE": 0},
               "", ("EMIN=", "EMAX="), ()),
    "T1": (False, {"CONTROL.PRINT": 1, "CONTROL.RUNELOOP": True, "ENERGY.ImE": 0,
                   "ENERGY.NE": [1], "SITES.NL": None}, "", ("\tEMIN=", "\tEMAX="),
           ("\tPRINT=1", "\tRUNELOOP")),
    "TORQUE": (True, {"ENERGY.GRID": ["8"], "ENERGY.NE": [36], "TASK.THETAQ": [90.]}, "", (), ()),
    "VBPES": (False, {"TASK.EPHOT": 1253.6, "TASK.MODE": 2, "TASK.ImEFIN": None,
                      "TASK.NSPIN": None}, "EPHOT", ("ImEFIN=", "EMAX="), ()),
    "MEPLOT": (False, {"TASK.ITSEL": 1, "TASK.NEPHOT": 1, "TASK.INITIALSTATE": "BAND",
                       "TASK.L": None, "TASK.EPHOT": 100., "TASK.CL": "2P", "TASK.SEFIN": 0,
                       "ENERGY.EMAX": None, "ENERGY.NE": [300], "ENERGY.GRID": ["3"],
                       "ENERGY.ImE": .01, "SITES.NL": None},
               "ITSEL INITIALSTATE IPRINT L CL NONMAG SEFIN EPHOT NEPHOT EPHOTMIN EPHOTMAX",
               ("\tEMAX=",), ("TASK\n\tMEPLOT",)),
    "MECHECK": (False, {"TASK.ERYDI": [.5,.01], "TASK.ERYDF": [.8,.01],
                        "SITES.NL": None, "ENERGY.EMAX": None},
                "ITSEL PRINT INITIALSTATE CL ERYDI ERYDF NMEFORM", (), ("TASK\n\tMECHECK",)),
    "WFPLOT": (False, {"TASK.STATE": "BAND", "TASK.CL": "2P", "TASK.MJ": "1/2", "TASK.L": None,
                       "ENERGY.NE": [1], "ENERGY.GRID": ["3"], "ENERGY.EMIN": -.2,
                       "ENERGY.EMAX": -.2, "ENERGY.ImE": .01}, "STATE CL MJ L", (),
               ("TASK\n\tWFPLOT", "\tITSEL=1")),
}


def _check_native_defaults(name, ip, text):
    mpi, options, omitted, absent, present = _NATIVE_DEFAULTS[name]
    assert ip.task_definition.mpi == mpi
    assert ip.task_definition.executable == ("kkrscf" if name == "PHAGEN" else "kkrgen")
    for path, expected in options.items():
        section, option = path.split(".")
        np.testing.assert_equal(ip[section][option](), expected, err_msg=f"{name}.{path}")
    task_text = ip.TASK.to_string()
    assert all(f"\t{key}=" not in task_text for key in omitted.split())
    assert all(fragment not in text for fragment in absent)
    assert all(fragment in text for fragment in present)
    if name == "PHAGEN":
        assert "PHAGEN_CALCTYPE" not in ip.TASK
    if name == "PLOTPRS":
        assert task_text.strip() == "TASK\n\tPLOTPRS"
    if name == "WFPLOT":
        assert re.search(r"\tGRID=\{?3\}?\n", text)
        assert re.search(r"\tNE=\{?1\}?\n", text)


class TestDefinitions:
    @staticmethod
    def set_bsfkk_grid(ip):
        ip.TASK.NK1 = 10
        ip.TASK.K1 = [1.0, 0.0, 0.0]
        ip.TASK.NK2 = 10
        ip.TASK.K2 = [0.0, 1.0, 0.0]

    def test_set_option(self):
        ip = InputParameters.create("SCF")

        ip.set_option("DATASET", "changed")
        assert ip.CONTROL.DATASET() == "changed"

        with pytest.raises(KeyError, match="No option with name UNKNOWN_OPTION"):
            ip.set_option("UNKNOWN_OPTION", 1)

    def test_adsi_is_customizable_string_with_task_default(self):
        ip = InputParameters.create("SCF")

        assert ip.CONTROL.ADSI() == "SCF"

        ip.CONTROL.ADSI = "CUSTOM"
        assert ip.CONTROL.ADSI() == "CUSTOM"

        # This test checks ADSI preservation with an intentionally missing POTFIL.
        with pytest.warns(DataValidityError, match="CONTROL.POTFIL"):
            parsed = InputParameters.definition("SCF").read_from_string(ip.to_string())
        assert parsed.CONTROL.ADSI() == "CUSTOM"

    def test_task_files_and_schema_overrides(self, tmp_path):
        parameters = InputParameters.create("BSFEK")
        parameters.CONTROL.DATASET = "Fe"
        task = TaskDefinition(
            "BSF",
            name="CUSTOM",
            input_files=("{dataset}.aux",),
            cache_files=("{dataset}.cache",),
        )
        registry = InputParameters.input_parameters_registry

        assert registry.files_for_task(
            task, parameters, str(tmp_path), "input"
        ) == (str(tmp_path / "Fe.aux"),)
        assert registry.files_for_task(
            task, parameters, str(tmp_path), "cache"
        ) == (
            str(tmp_path / "Fe.cache"),
            TaskFile(str(tmp_path / "Fe_BLOCHSF.tau.dir"), kind="directory"),
        )

    def test_task_definitions_do_not_own_registries_and_are_pickleable(self):
        task_registry = InputParameters.task_registry
        input_registry = InputParameters.input_parameters_registry
        for name in task_registry.names():
            task = task_registry[name]
            assert not hasattr(task, "_input_parameters_registry")

            restored = pickle.loads(pickle.dumps(task))
            assert restored == task
            assert input_registry.definition_for_task(
                restored
            ) is input_registry.definition_for_task(task)
            restored_parameters = input_registry.create_for_task(restored)
            assert restored_parameters.task_name == task.name
            assert (
                restored_parameters._definition
                is input_registry.definition_for_task(task)
            )

    def test_input_parameters_delegate_file_manifests(self, tmp_path, monkeypatch):
        parameters = InputParameters.create("DOS")
        task = parameters.task_definition
        registry = InputParameters.input_parameters_registry
        calls = []

        def files_for_task(actual_task, actual_parameters, directory, kind):
            calls.append((kind, actual_task, actual_parameters, directory))
            return (f"{kind}.dat",)

        monkeypatch.setattr(registry, "files_for_task", files_for_task)

        assert parameters.input_files(str(tmp_path)) == ("input.dat",)
        assert parameters.output_files(str(tmp_path)) == ("output.dat",)
        assert calls == [
            ("input", task, parameters, str(tmp_path)),
            ("output", task, parameters, str(tmp_path)),
        ]

    def test_bsf_mode_is_inferred_when_parsing(self):
        definition = InputParameters.definition("BSFEK")
        for name in ("BSFEK", "BSFKK"):
            ip = InputParameters.create(name)
            ip.CONTROL.POTFIL = "x"
            if name == "BSFEK":
                ip.TASK.KPATH = 1
            else:
                self.set_bsfkk_grid(ip)
                ip.TASK.KA = [[0.0, 0.0, 0.0]]
            text = ip.to_string(validate=True)
            if name == "BSFEK":
                assert not any(key in text for key in ("NKDIR=", "KA1=", "KE1="))
            else:
                assert "\n\tKA={0.0,0.0,0.0}" in text and "\n\tKA1=" not in text
                assert ip.ENERGY.GRID().tolist() == ["0"]
                assert ip.ENERGY.NE().tolist() == [1]
                assert ip.ENERGY.EMAX() == ip.ENERGY.EMIN()
            parsed = definition.read_from_string(text)
            if name == "BSFEK":
                assert parsed.TASK.KPATH() == "1"
            assert ip.name == "bsf"
            assert parsed.name == "bsf"
            np.testing.assert_equal(ip.to_dict(), parsed.to_dict())
            assert pickle.loads(pickle.dumps(parsed)).to_string() == parsed.to_string()

    def test_bsfek_explicit_segments_require_input_members(self):
        ip = InputParameters.create("BSFEK")
        ip.CONTROL.POTFIL = "x"
        ip.TASK.NKDIR = 1
        text = ip.to_string(validate=True)
        assert "\n\tKA1=" in text and "\n\tKE1=" in text
        definition = InputParameters.definition("BSF")
        definition.read_from_string(text)

        def omit(name):
            return "".join(
                line for line in text.splitlines(keepends=True)
                if not line.lstrip().startswith(f"{name}=")
            )

        with pytest.raises(pp.ParseBaseException, match="Missing non-optional input item TASK.NKDIR"):
            definition.read_from_string(omit("NKDIR"))
        with pytest.raises(pp.ParseBaseException, match="Missing non-optional input item TASK.KE"):
            definition.read_from_string(omit("KE1"))

    def test_bsfkk_required_grid_is_checked_after_parse(self):
        ip = InputParameters.create("BSFKK")
        ip.CONTROL.POTFIL = "x"
        self.set_bsfkk_grid(ip)
        definition = InputParameters.definition("BSF")
        text = ip.to_string(validate=True)
        definition.read_from_string(text)
        without_k1 = "".join(
            line for line in text.splitlines(keepends=True)
            if not line.lstrip().startswith("K1=")
        )
        with pytest.raises(pp.ParseBaseException, match="Missing non-optional input item TASK.K1"):
            definition.read_from_string(without_k1)

    def test_bsfek_k_path_is_checked_when_saving(self):
        ip = InputParameters.create("BSFEK")
        ip.CONTROL.POTFIL = "x"

        assert ip.name == "bsf"
        assert ip.ENERGY.NE().tolist() == [200]

        with pytest.raises(DataValidityError, match="TASK.KPATH or TASK.KA"):
            ip.validate("save")

        ip.TASK.KPATH = 1
        ip.validate("save")

    def test_bsf_mode_is_selected_by_ne(self):
        bsfkk = InputParameters.create("BSFKK")

        assert bsfkk.name == "bsf"
        assert bsfkk.task_name == "BSFKK"
        assert bsfkk.ENERGY.NE().tolist() == [1]
        with pytest.warns(DataValidityWarning, match="ENERGY.NE selects BSF-EK"):
            bsfkk.ENERGY.NE = 2
        assert bsfkk.ENERGY.NE().tolist() == [2]
        assert bsfkk.task_name == "BSFEK"
        assert bsfkk.requested_task_name == "BSFKK"

        # Warn only when crossing away from the requested mode, not on
        # subsequent edits, validation, or a return to the requested mode.
        with catch_warnings_of(DataValidityWarning) as found:
            bsfkk.ENERGY.NE = 3
            bsfkk.CONTROL.DATASET = "Fe"
            bsfkk.validate("set")
            bsfkk.ENERGY.NE = 1
        assert not found
        assert bsfkk.task_name == "BSFKK"

        # Clearing NE is implemented through stage(), too; it must not
        # cause any duplicate mode-switch notification.
        with pytest.warns(DataValidityWarning, match="ENERGY.NE selects BSF-EK"):
            bsfkk.ENERGY.NE = 2
        with catch_warnings_of(DataValidityWarning) as found:
            bsfkk.ENERGY.NE.set(None)
        assert not found
        assert bsfkk.task_name == "BSFKK"

        bsfek = InputParameters.create("BSFEK")
        assert bsfek.task_name == "BSFEK"
        assert bsfek.ENERGY.NE().tolist() == [200]
        with pytest.warns(DataValidityWarning, match="ENERGY.NE selects BSF-KK"):
            bsfek.ENERGY.NE = 1
        assert bsfek.ENERGY.NE().tolist() == [1]
        assert bsfek.task_name == "BSFKK"
        assert bsfek.requested_task_name == "BSFEK"

        # Without an explicit requested task, NE may select either mode
        # without a mismatch warning.
        detached = InputParameters.for_definition("BSF")
        with catch_warnings_of(DataValidityWarning) as found:
            detached.ENERGY.NE = 2
        assert not found
        assert detached.task_name == "BSFEK"

    def test_bsf_modes_cannot_be_mixed(self):
        ip = InputParameters.create("BSFEK")
        ip.TASK.KPATH = 1

        with pytest.raises(DataValidityError, match="cannot be used in BSF-EK"):
            ip.TASK["K1"].set([1.0, 0.0, 0.0])

        ip = InputParameters.create("BSFKK")
        with pytest.raises(DataValidityError, match="cannot be used in BSF-KK"):
            ip.TASK["KPATH"].set(1)

    def test_bsf_mode_conflict_warns_when_parsing(self):
        definition = InputParameters.definition("BSFEK")

        bsfek = InputParameters.create("BSFEK")
        bsfek.CONTROL.POTFIL = "x"
        bsfek.TASK.KPATH = 1
        text = bsfek.to_string(validate=True).replace(
            "\tKPATH=1", "\tKPATH=1\n\tNK1=10"
        )
        with pytest.warns(DataValidityError, match="cannot be used in BSF-EK"):
            definition.read_from_string(text)

        bsfkk = InputParameters.create("BSFKK")
        bsfkk.CONTROL.POTFIL = "x"
        self.set_bsfkk_grid(bsfkk)
        text = bsfkk.to_string(validate=True).replace(
            "\tNK1=10", "\tNK=300\n\tNK1=10"
        )
        with pytest.warns(DataValidityError, match="cannot be used in BSF-KK"):
            definition.read_from_string(text)

    def test_bsfkk_grid_is_required(self):
        ip = InputParameters.create("BSFKK")
        ip.CONTROL.POTFIL = "x"

        with pytest.raises(DataValidityError, match="NK1.*NK2.*K1.*K2.*required"):
            ip.validate("save")

        self.set_bsfkk_grid(ip)
        ip.validate("save")

    def test_bsf_path_limits(self):
        ip = InputParameters.create("BSFEK")
        ip.CONTROL.POTFIL = "x"
        path_type = ip.TASK.KPATH._definition.type
        assert isinstance(path_type, Keyword)
        paths = (0, 1, 2, 3, 4, 5, 6, 7, 10)
        assert {value for value, _ in path_type.items()} == set(paths)
        for path in paths:
            # Both accepted input types select the same KPATH value.
            for value in (path, str(path)):
                ip.TASK.KPATH = value
                assert ip.TASK.KPATH() == str(path)

            # Formatting and parsing depend on the chosen path, not on
            # whether its setter received an int or a numeric string.
            text = ip.to_string(validate=True)
            assert f"\n\tKPATH={path}\n" in text
            parsed = InputParameters.definition("BSF").read_from_string(text)
            assert parsed.TASK.KPATH() == str(path)
        for path in (8, 9, 11, "custom"):
            with pytest.raises(DataValidityError):
                ip.TASK.KPATH = path
            assert ip.TASK.KPATH() == "10"

        ip.TASK.KPATH = None
        with pytest.raises(DataValidityError, match="NKDIR cannot be greater than 9"):
            ip.TASK.NKDIR = 10

    # This test checks default input serialization, not whether incomplete
    # physical defaults are suitable for a production calculation.
    @pytest.mark.filterwarnings("ignore:^CHISPN, CHIVV and numbered NEF arrays are required:ase2sprkkr.common.warnings.DataValidityError")
    @pytest.mark.filterwarnings("ignore:^PNMAX=0 collapses the longitudinal grid:ase2sprkkr.common.warnings.DataValidityWarning")
    @pytest.mark.filterwarnings("ignore:^MECHECK BAND uses TASK.ERYDI:ase2sprkkr.common.warnings.DataValidityWarning")
    @pytest.mark.filterwarnings("ignore:^Choose EMIN for the bottom of the positron band:ase2sprkkr.common.warnings.DataValidityWarning")
    @pytest.mark.filterwarnings("ignore:^Choose integration bounds for the positron band:ase2sprkkr.common.warnings.DataValidityWarning")
    def test_defaults(self, tmp_path):
        for name in InputParameters.task_registry.names():
            ip = InputParameters.for_task(name)
            ip.CONTROL.POTFIL = "Fe.pot"
            definition = ip._definition
            try:
                out = ip.to_string(validate=True)
            except DataValidityError:
                if name == "BSFEK":
                    ip.TASK.KPATH = 1
                    out = ip.to_string(validate=True)
                    with pytest.raises(Exception):
                        ip.TASK.NKDIR = 2
                    ip.TASK.KPATH = None
                    ip.TASK.NKDIR = 2
                    out = ip.to_string(validate=True)
                elif name == "BSFKK":
                    self.set_bsfkk_grid(ip)
                    out = ip.to_string(validate=True)
                elif name == "CHIXAS":
                    # CHIXAS intentionally requires physical type-dependent
                    # NEF/CHISPN/CHIVV arrays, which no generic default supplies.
                    out = ip.to_string(validate=False)
                else:
                    raise
            else:
                if name == "BSFEK":
                    raise Exception("This tasks should not be runnable using the defaults argument")

            if name in _NATIVE_DEFAULTS or name in {"FSCAT", "PSHIFT", "SOCPAR", "XAS", "XES", "XRS"}:
                path = tmp_path / (name.lower() + ".in")
                ip.save_to_file(path, atoms=False)
                ip2 = InputParameters.from_file(path)
                assert ip2.to_string() == out
                assert pickle.loads(pickle.dumps(ip)).to_string() == out
                assert ip.copy(copy_values=True).to_string() == out
                assert ip2.task_name == name
                assert ip2.task_definition is InputParameters.task_registry[name]
                if name in _NATIVE_DEFAULTS:
                    _check_native_defaults(name, ip, out)
            else:
                ip2 = definition.read_from_string(out)
            np.testing.assert_equal(ip.to_dict(), ip2.to_dict())

            if name == "SCF":
                ip.MODE.MDIR[1] = 1.0, 1.0, 1.0
                ip.MODE.MDIR[4] = 1.0, 1.0, 1.0
                ip2 = definition.read_from_string(ip.to_string())
                np.testing.assert_equal(ip.to_dict(), ip2.to_dict())

    def test_sfn_filename_default(self):
        ip = InputParameters.create("SCF")
        ip.CONTROL.DATASET = "calculation"
        ip.CONTROL.POTFIL = "potential.pot"

        assert ip.CONTROL.SFNFIL() == "calculation.sfn"
        assert "SFNFIL" not in ip.CONTROL.to_string()

        ip.CONTROL.DATASET = "renamed"
        assert ip.CONTROL.SFNFIL() == "renamed.sfn"
        assert "SFNFIL" not in ip.CONTROL.to_string()

        ip.CONTROL.SFNFIL = "custom.sfn"
        assert "SFNFIL=custom.sfn" in ip.CONTROL.to_string()

    @pytest.mark.slow
    def test_definitions(self):
        path = os.path.join(os.path.dirname(__file__), "../examples")

        def check(parameters, name):
            assert parameters.name == name
            uname = name.upper()
            assert parameters.__class__ is InputParameters
            assert parameters["CONTROL"]["ADSI"]() == uname
            assert parameters.TASK.TASK() == uname

        for filename_entry in os.listdir(path):
            try:
                if not filename_entry.endswith(".in"):
                    continue
                filename = os.path.join(path, filename_entry)
                assert filename_entry[:-3].upper() in InputParameters.definitions
                definition = InputParameters.definitions[filename_entry[:-3].upper()]
                parameters = definition.read_from_file(filename)

                name = filename_entry[:-3]
                check(parameters, name)
                parameters = InputParameters.from_file(filename)
                check(parameters, name)
                assert parameters.task_definition is not None
                assert (
                    parameters._definition
                    is parameters.input_parameters_registry.definition_for_task(
                        parameters.task_definition
                    )
                )

                if name == "scf":
                    assert "MODE" not in parameters.to_string()
                if name == "arpes":
                    for task in ["AIPES", "SPLEED", "BAND"]:
                        parameters.TASK.TASK = task

            except Exception as exc:
                raise Exception(
                    f'Parsing of "{filename_entry}" failed with the reason: \n {exc}'
                ).with_traceback(exc.__traceback__)

        definition = InputParameters.definitions["PHAGEN"]
        definition["TASK"]["TASK"].default_value = "scf"
        parameters = definition.read_from_file(os.path.join(path, "phagen.in"))
        assert parameters.TASK.TASK() == "PHAGEN"

        with tempfile.TemporaryFile("w+") as fp:
            parameters.save_to_file(fp)
            fp.seek(0)
            out = fp.read()
            assert "TASKPHAGEN" in re.sub(r"\s", "", out)
        definition["TASK"]["TASK"].default_value = "PHAGEN"
