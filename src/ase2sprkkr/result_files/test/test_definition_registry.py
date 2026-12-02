"""Registry contracts for distinct file formats sharing one extension."""

from types import SimpleNamespace

from ase2sprkkr.result_files.definition_registry import ResultFileDefinitionRegistry
from ase2sprkkr.result_files import ResultFile


def test_multiple_definitions_share_extension_without_overwrite():
    photo = SimpleNamespace(extension="spc")
    band = SimpleNamespace(extension="spc")

    class TestRegistry(ResultFileDefinitionRegistry):
        def names(self, *, include_aliases=True):
            return ("SPC", "BAND_SPC")

        def __getitem__(self, name):
            return {"SPC": photo, "BAND_SPC": band}[name.upper()]

        def values(self, *, include_aliases=False):
            return (photo, band)

    registry = TestRegistry()
    assert registry.by_extension() == {"spc": (photo, band)}
    assert registry.by_name() == {"spc": photo, "band_spc": band}


def test_existing_unique_extension_alias_is_preserved():
    definitions = ResultFile.definitions
    assert definitions["dat"] is definitions["jxc"]
    assert definitions["spc"] is not None

def test_format_detection_with_shared_extension(monkeypatch, tmp_path):
    import pytest
    import pyparsing as pp
    from ase2sprkkr.result_files import definition_registry

    filename = tmp_path / "example.spc"
    filename.write_text("BAND")

    class Candidate:
        extension = "spc"

        def __init__(self, name, valid):
            self.name, self.valid = name, valid

        def read_from_file(self, file, potential=None):
            if not self.valid:
                raise pp.ParseException("wrong file format")
            return self.name

    photo, band = Candidate("SPC", False), Candidate("BAND_SPC", True)
    registry = definition_registry.result_file_definition_registry
    definitions = {"spc": photo, "band_spc": band}
    monkeypatch.setattr(registry, "by_extension", lambda: {"spc": (photo, band)})
    monkeypatch.setattr(registry, "by_name", lambda: definitions)
    monkeypatch.setattr(registry, "values", lambda include_aliases=False: (photo, band))
    monkeypatch.setattr(ResultFile, "definitions", definitions)

    assert ResultFile.from_file(filename, unknown=False) == "BAND_SPC"
    assert ResultFile.from_file(filename, first_try="spc") == "BAND_SPC"
    assert ResultFile.from_file(filename, try_only="band_spc") == "BAND_SPC"

    photo.valid = True
    with pytest.raises(ValueError, match="Ambiguous result file"):
        ResultFile.from_file(filename)


def test_programmer_errors_are_not_swallowed_in_format_detection(monkeypatch, tmp_path):
    import pytest
    from ase2sprkkr.result_files import definition_registry

    filename = tmp_path / "sample.spc"
    filename.write_text("data")

    class Broken:
        name, extension = "SPC", "spc"
        def read_from_file(self, file, potential=None):
            raise RuntimeError("broken parser implementation")

    broken = Broken()
    registry = definition_registry.result_file_definition_registry
    monkeypatch.setattr(registry, "by_extension", lambda: {"spc": (broken,)})
    monkeypatch.setattr(registry, "by_name", lambda: {"spc": broken})
    monkeypatch.setattr(ResultFile, "definitions", {"spc": broken})
    with pytest.raises(RuntimeError, match="broken parser implementation"):
        ResultFile.from_file(filename)



def test_by_name_loads_each_registered_definition_once():
    photo = SimpleNamespace(extension="spc")
    band = SimpleNamespace(extension="spc")
    dos = SimpleNamespace(extension="dos")
    class CountingRegistry(ResultFileDefinitionRegistry):
        def __init__(self):
            self.lookups = []
        def names(self, *, include_aliases=True):
            return ("SPC", "BAND_SPC", "DOS")
        def __getitem__(self, key):
            self.lookups.append(key)
            return {"SPC": photo, "BAND_SPC": band, "DOS": dos}[key]
        def by_extension(self):
            raise AssertionError("by_name should not enumerate twice")
    registry = CountingRegistry()
    assert registry.by_name() == {"spc": photo, "band_spc": band, "dos": dos}
    assert registry.lookups == ["SPC", "BAND_SPC", "DOS"]


def test_autodetection_rewinds_open_stream_between_candidates(monkeypatch):
    import io
    import pyparsing as pp
    from ase2sprkkr.result_files import definition_registry

    class Candidate:
        extension = "spc"
        def __init__(self, name, accepts):
            self.name = name
            self.accepts = accepts
            self.reads = []
        def read_from_file(self, file, potential=None):
            self.reads.append(file.read())
            if not self.accepts:
                raise pp.ParseException("not this format")
            return self.name

    first = Candidate("SPC", False)
    second = Candidate("BAND_SPC", True)
    registry = definition_registry.result_file_definition_registry
    monkeypatch.setattr(registry, "by_extension", lambda: {"spc": (first, second)})
    monkeypatch.setattr(ResultFile, "definitions", {"spc": first, "band_spc": second})

    stream = io.StringIO("  HEADER\n  BAND DATA\n")
    stream.name = "test.spc"
    assert ResultFile.from_file(stream) == "BAND_SPC"
    assert first.reads == ["  HEADER\n  BAND DATA\n"]
    assert second.reads == first.reads


def test_nonseekable_stream_detection(monkeypatch):
    import io
    import pytest
    import pyparsing as pp
    from ase2sprkkr.result_files import definition_registry

    class NonSeekable(io.StringIO):
        name = "test.spc"

        def seekable(self):
            return False

        def tell(self):
            raise AssertionError("tell must not be called")

    class Candidate:
        extension = "spc"

        def __init__(self, name, accepts):
            self.name, self.accepts = name, accepts

        def read_from_file(self, stream, potential=None):
            if not self.accepts:
                raise pp.ParseException("wrong format")
            return stream.read()

    photo, band = Candidate("SPC", True), Candidate("BAND_SPC", False)
    registry = definition_registry.result_file_definition_registry
    monkeypatch.setattr(registry, "by_extension", lambda: {"spc": (photo,)})
    monkeypatch.setattr(ResultFile, "definitions", {"spc": photo})
    assert ResultFile.from_file(NonSeekable("data")) == "data"

    class CustomResult(ResultFile):
        definitions = {"spc": photo, "band_spc": band}

    photo.accepts = False
    with pytest.raises(ValueError, match="seekable"):
        CustomResult.from_file(NonSeekable("data"), unknown=False)


def test_subclass_extension_hint_uses_own_readers(tmp_path):
    path = tmp_path / "example.bsf"
    path.write_text("custom content")
    attempts = []

    class Reader:
        def __init__(self, name, extension):
            self.name = name
            self.extension = extension

        def read_from_file(self, file, potential=None):
            attempts.append(self.name)
            return self.name

    class CustomResult(ResultFile):
        definitions = {"custom_dos": Reader("DOS", "dos"), "custom_bsf": Reader("BSF", "bsf")}

    assert CustomResult.from_file(path, unknown=False) == "BSF"
    assert attempts == ["BSF"]

def test_task_file_help_uses_native_format_help_or_explicit_override():
    from ase2sprkkr.input_parameters.task_file import TaskFile
    from ase2sprkkr.result_files.definition_registry import result_file_definition_registry

    registry = result_file_definition_registry
    definition = registry["dos"]
    assert registry.info_for_task_file(TaskFile("example.dos", type="dos")) == definition.info()
    assert registry.info_for_task_file(TaskFile("example.dos", type="dos", info="Specific spectrum")) == "Specific spectrum"
    assert registry.info_for_task_file(TaskFile("example.txt")) is None
