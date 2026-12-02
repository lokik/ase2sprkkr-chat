"""ASE config.ini selection and atomic updates, independent of SPR-KKR binaries."""

import os
from pathlib import Path
import stat

import pytest

from ase2sprkkr import ase_profile_storage as storage


def _system_and_user_paths(tmp_path, monkeypatch):
    """Simulate Linux system and user config roots without writing to /etc."""
    system_dir = tmp_path / "etc"
    user_dir = tmp_path / "home" / "user"
    system_dir.mkdir(parents=True)
    user_dir.mkdir(parents=True)
    monkeypatch.setattr(storage.sys, "platform", "linux")
    monkeypatch.setattr(storage, "_SYSTEM_CONFIG_DIRECTORY", system_dir)
    system_file = system_dir / "ase.ini"
    user_file = user_dir / "ase.ini"
    monkeypatch.setenv("ASE_CONFIG_PATH", f"{system_file}:{user_file}")
    return system_file, user_file


@pytest.mark.parametrize("system", (False, True))
def test_linux_system_config_requires_opt_in(tmp_path, monkeypatch, system):
    system_file, user_file = _system_and_user_paths(tmp_path, monkeypatch)
    original = "[sprkkr]\ncommand = /system/kkrscf\n"
    system_file.write_text(original)
    target = system_file if system else user_file
    assert storage.ase_config_target(system=system) == target
    storage.write_ase_sprkkr({"command": "/updated/kkrscf"}, system=system)
    assert target.read_text() == "[sprkkr]\ncommand = /updated/kkrscf\n"
    if system:
        assert not user_file.exists()
    else:
        assert system_file.read_text() == original


@pytest.mark.parametrize("symlink", (False, True))
def test_linux_no_safe_user_config_raises(tmp_path, monkeypatch, symlink):
    system_file, user_file = _system_and_user_paths(tmp_path, monkeypatch)
    original = "[sprkkr]\ncommand = /system/kkrscf\n"
    system_file.write_text(original)
    if symlink:
        user_file.symlink_to(system_file)
    else:
        monkeypatch.setenv("ASE_CONFIG_PATH", str(system_file))
    with pytest.raises(PermissionError, match="system=True"):
        storage.ase_config_target()
    with pytest.raises(PermissionError, match="system=True"):
        storage.write_ase_sprkkr({"command": "/unsafe/kkrscf"})
    assert system_file.read_text() == original


def test_linux_higher_priority_system_config_requires_opt_in(tmp_path, monkeypatch):
    system_file, user_file = _system_and_user_paths(tmp_path, monkeypatch)
    monkeypatch.setenv("ASE_CONFIG_PATH", f"{user_file}:{system_file}")
    user_file.write_text("[sprkkr]\ncommand = /user/kkrscf\n")
    system_file.write_text("[sprkkr]\ncommand = /system/kkrscf\n")

    # Editing the user file would not take effect, because the system
    # section wins when ASE merges the configured paths.
    with pytest.raises(PermissionError, match="higher-priority system"):
        storage.ase_config_target()
    assert storage.ase_config_target(system=True) == system_file


def test_windows_programdata_is_system_config_but_user_home_is_not(monkeypatch):
    monkeypatch.setattr(storage.sys, "platform", "win32")
    assert storage._is_system_config_path(Path(r"C:\\ProgramData\\ASE\\config.ini"))
    assert storage._is_system_config_path(Path(r"C:\\Users\\Default\\config.ini"))
    assert not storage._is_system_config_path(Path(r"C:\\Users\\Alice\\.config\\ase.ini"))


@pytest.fixture
def editable_profile(tmp_path, monkeypatch):
    import configparser
    from types import SimpleNamespace
    import ase2sprkkr.configuration as configuration
    import ase2sprkkr.configuration_yaml as yaml
    from ase2sprkkr.profiles import ProfilesConfigurationContainer

    def create(system=False):
        if system:
            target, _ = _system_and_user_paths(tmp_path, monkeypatch)
        else:
            target = tmp_path / "ase.ini"
        original = "[sprkkr]\ncommand = /old/kkrscf\n"
        target.write_text(original)
        monkeypatch.setenv("ASE_CONFIG_PATH", str(target))
        parser = configparser.ConfigParser()
        parser.read(target)
        monkeypatch.setattr(ProfilesConfigurationContainer, "_ase_config",
                            staticmethod(lambda: SimpleNamespace(parser=parser)))
        monkeypatch.setattr(configuration, "user_preferences_file", lambda: str(tmp_path / "user.yaml"))
        calls = []
        monkeypatch.setattr(yaml, "save_configuration_yaml", lambda *_: calls.append(True))
        return configuration.definition.create_object(), target, original, calls

    return create


def test_staged_ase_option_is_not_saved_until_explicit_persistence(editable_profile):
    config, target, original, _ = editable_profile()
    profile = config.profiles.ase
    profile.executable_dir.set("/new")
    profile.mpi.set(4)
    assert profile.executable_dir() == "/new"
    assert profile.mpi() == 4
    assert target.read_text() == original
    profile.mpi.store_permanent()
    assert "command = /new/kkrscf" in target.read_text()
    assert "mpi = 4" in target.read_text()
    profile.mpi.set_permanent(8)
    assert "mpi = 8" in target.read_text()


@pytest.mark.parametrize("system", (False, True))
def test_root_save_user_preferences_persists_staged_ase_values(editable_profile, system):
    config, target, original, calls = editable_profile(system)
    config.profiles.ase.executable_dir.set("/new")
    config.profiles.ase.executable_suffix.set("_v9")
    assert target.read_text() == original
    if system:
        with pytest.raises(PermissionError, match="system=True"):
            config.save_user_preferences()
        assert target.read_text() == original
        assert calls == []
    config.save_user_preferences(system=system)
    assert "command = /new/kkrscf_v9" in target.read_text()
    assert calls == [True]


def test_set_permanent_system_flag_is_forwarded(editable_profile):
    config, target, _, _ = editable_profile(True)
    config.profiles.ase.mpi.set_permanent(4, system=True)
    assert "mpi = 4" in target.read_text()


def test_edit_existing_sprkkr_profile_in_precedence_order(tmp_path, monkeypatch):
    first, second, third = (
        tmp_path / name for name in ("first.ini", "second.ini", "third.ini")
    )
    first.write_text("[sprkkr]\ncommand = /first/kkrscf\n")
    second.write_text("[espresso]\ncommand = pw.x\n")
    third.write_text("[other]\nsetting = value\n")
    monkeypatch.setenv(
        "ASE_CONFIG_PATH", os.pathsep.join(map(str, (first, second, third)))
    )

    # The highest-priority file exists but does not define [sprkkr].
    assert storage.ase_config_target() == first
    storage.write_ase_sprkkr({"command": "/updated/kkrscf"})
    assert "command = /updated/kkrscf" in first.read_text()
    assert second.read_text() == "[espresso]\ncommand = pw.x\n"
    assert third.read_text() == "[other]\nsetting = value\n"

    # Another [sprkkr] section at a higher priority wins, even when it
    # supplies only one setting and inherits command from the first file.
    second.write_text("[sprkkr]\nmpi = 4\n")
    assert storage.ase_config_target() == second
    storage.write_ase_sprkkr({"command": "/second/kkrscf"})
    assert "command = /second/kkrscf" in second.read_text()
    assert "command = /updated/kkrscf" in first.read_text()
    assert third.read_text() == "[other]\nsetting = value\n"


@pytest.mark.parametrize("other_files_exist", (False, True))
def test_no_sprkkr_section_uses_highest_priority_path(tmp_path, monkeypatch, other_files_exist):
    first, second, third = (tmp_path / name for name in ("first.ini", "second.ini", "third.ini"))
    originals = ("[espresso]\ncommand = pw.x\n", "[abinit]\ncommand = abinit\n")
    if other_files_exist:
        for path, content in zip((first, second), originals):
            path.write_text(content)
    monkeypatch.setenv("ASE_CONFIG_PATH", os.pathsep.join(map(str, (first, second, third))))
    assert storage.ase_config_target() == third
    storage.write_ase_sprkkr({"command": "/new/kkrscf"})
    assert third.read_text() == "[sprkkr]\ncommand = /new/kkrscf\n"
    for path, content in zip((first, second), originals):
        if other_files_exist:
            assert path.read_text() == content
        else:
            assert not path.exists()


def test_no_configured_path_does_not_write_somewhere_else(monkeypatch):
    monkeypatch.setenv("ASE_CONFIG_PATH", "")
    with pytest.raises(ValueError, match="empty"):
        storage.ase_config_target()


@pytest.mark.parametrize("symlink", (False, True))
def test_existing_ini_sections_comments_and_permissions_preserved(tmp_path, monkeypatch, symlink):
    original = (
        "# my ASE settings\n[espresso]\ncommand = pw.x\n"
        "\n[sprkkr]\n# user comment\ncommand = /old/kkrscf\nmpi = auto\n"
        "\n[abinit]\ncommand = abinit\n"
    )
    target = tmp_path / "ase.ini"
    target.write_text(original)
    target.chmod(0o640)
    path = tmp_path / "config.ini" if symlink else target
    if symlink:
        path.symlink_to(target)
    monkeypatch.setenv("ASE_CONFIG_PATH", str(path))
    storage.write_ase_sprkkr({"command": "/new/kkrscf_v8", "mpi": "4"})
    if symlink:
        assert path.is_symlink()
    data = target.read_text()
    assert "[espresso]\ncommand = pw.x" in data
    assert "[abinit]\ncommand = abinit" in data
    assert "# user comment" in data
    assert "command = /new/kkrscf_v8" in data
    assert "mpi = 4" in data
    assert stat.S_IMODE(target.stat().st_mode) == 0o640


def test_failed_replace_preserves_original(tmp_path, monkeypatch):
    target = tmp_path / "ase.ini"
    original = "[sprkkr]\ncommand = kkrscf\n"
    target.write_text(original)
    monkeypatch.setenv("ASE_CONFIG_PATH", str(target))

    def fail_replace(*args):
        raise OSError("simulated rename failure")

    monkeypatch.setattr(storage.os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated"):
        storage.write_ase_sprkkr({"command": "kkrscf_v9"})
    assert target.read_text() == original
    assert list(tmp_path.iterdir()) == [target]


def test_invalid_existing_ini_is_not_overwritten(tmp_path, monkeypatch):
    target = tmp_path / "ase.ini"
    original = "[sprkkr\ncommand = invalid\n"
    target.write_text(original)
    monkeypatch.setenv("ASE_CONFIG_PATH", str(target))
    with pytest.raises(Exception):
        storage.write_ase_sprkkr({"command": "kkrscf"})
    assert target.read_text() == original


def test_append_missing_option_after_unterminated_line():
    original = "[sprkkr]\ncommand = kkrscf"
    updated = storage._rewrite_section(original, {"mpi": "4"})
    assert "command = kkrscf\nmpi = 4" in updated

def test_multiple_ase_files_merge_and_later_values_win(tmp_path, monkeypatch):
    import configparser
    earlier = tmp_path / "first.ini"
    later = tmp_path / "second.ini"
    earlier.write_text(
        "[sprkkr]\ncommand = /first/kkrscf\nmpi = 2\n"
        "[espresso]\ncommand = pw.x\n"
    )
    later.write_text("[sprkkr]\nmpi = 4\n")
    monkeypatch.setenv("ASE_CONFIG_PATH", str(earlier) + ":" + str(later))

    parser = configparser.ConfigParser()
    parser.read([earlier, later])
    assert parser["sprkkr"]["command"] == "/first/kkrscf"
    assert parser["sprkkr"]["mpi"] == "4"
    assert storage.ase_config_target() == later
    storage.write_ase_sprkkr({"command": "/updated/kkrscf"})
    parser = configparser.ConfigParser()
    parser.read([earlier, later])
    assert parser["sprkkr"]["command"] == "/updated/kkrscf"
    assert parser["sprkkr"]["mpi"] == "4"
    assert "[espresso]" in earlier.read_text()
