"""Helpers for task-specific auxiliary file manifests."""

import os
from dataclasses import dataclass

from ..task_file import TaskFile
from ._filenames import dataset_adsi


_XRAY_SHELLS = "KLMNO"
_XRAY_SUBSHELL_SUFFIXES = {"S": "1", "P": "23", "D": "45", "F": "67"}


def resolve_file(directory, filename):
    """Resolve a task file name relative to the calculation directory."""
    filename = os.fspath(filename)
    return filename if os.path.isabs(filename) else os.path.join(directory, filename)


def _optional_value(section, name):
    try:
        return section[name]()
    except KeyError:
        return None


def orbital_label(angular_momentum):
    """Return SPR-KKR's one-character FUNTXTL label for orbital angular momentum."""
    angular_momentum = int(angular_momentum)
    if angular_momentum <= 2:
        return "spd"[angular_momentum]
    return chr(ord("f") + angular_momentum - 3)


def xray_shell_label(core_level):
    """Return the native K/L/M/N/O filename label for a core shell."""
    principal = int(core_level[:-1])
    orbital = core_level[-1].upper()
    shell = _XRAY_SHELLS[principal - 1]
    if principal == 1:
        return shell
    return shell + _XRAY_SUBSHELL_SUFFIXES[orbital]


def tau_filename(parameters):
    """Return the effective native TAU-directory file path."""
    filename = _optional_value(parameters.TAU, "TAUDIR")
    if not filename:
        filename = dataset_adsi(parameters) + ".tau.dir"

    filename = os.fspath(filename)
    if os.path.isabs(filename):
        return filename

    taupath = _optional_value(parameters.TAU, "TAUPATH")
    return os.path.join(taupath, filename) if taupath else filename


TAU_DIR = TaskFile(tau_filename, kind="directory")


def requested_tau_cache(parameters):
    if parameters.CONTROL.RDTAU():
        return tau_filename(parameters)


def requested_tau_output(parameters):
    if parameters.CONTROL.WRTAU() and not _optional_value(parameters.CONTROL, "RDTAU"):
        return tau_filename(parameters)


REQUESTED_TAU_CACHE = TaskFile(requested_tau_cache, kind="directory")
REQUESTED_TAU_OUTPUT = TaskFile(requested_tau_output, kind="directory", optional=True)


def xray_rate_filename(parameters):
    dataset = dataset_adsi(parameters)
    shell = xray_shell_label(parameters.TASK.CL())
    return f"{dataset}_*_{shell}.rat"


XRAY_RATE = TaskFile(xray_rate_filename)


@dataclass(frozen=True)
class _NrSpectrum:
    extension: str
    resolved: bool = False

    def __call__(self, parameters):
        if self.resolved and not parameters.TASK.CALCLS():
            return None
        dataset = dataset_adsi(parameters)
        shell = xray_shell_label(parameters.TASK.CL())
        name = f"{dataset}.*.{shell}.{self.extension}"
        return name + ".??" if self.resolved else name


@dataclass(frozen=True)
class _NrGnuplotFile:
    pattern: str

    def __call__(self, parameters):
        if parameters.TASK.OUTGNU():
            return self.pattern


def nr_spectroscopy_files(extension):
    # D/E/W carry L1,L2 and two spin labels; DE carries only L1,L2.
    return (
        TaskFile(_NrSpectrum(extension)),
        TaskFile(_NrSpectrum(extension, resolved=True), kind="pattern"),
        *(TaskFile(_NrGnuplotFile(pattern), kind="pattern")
          for pattern in ("D??[UD][UD]", "E??[UD][UD]", "W??[UD][UD]", "DE??")),
    )
