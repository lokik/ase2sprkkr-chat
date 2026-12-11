"""Helpers for task-specific auxiliary file manifests."""

import os
from dataclasses import dataclass
from functools import partial

from ...task_file import TaskFile
from ....common.configuration_expressions import And, Greater, Not, Or, Value
from .filenames import dataset_adsi


_XRAY_SHELLS = "KLMNO"
_XRAY_SUBSHELL_SUFFIXES = {"S": "1", "P": "23", "D": "45", "F": "67"}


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


def _writes_tau(parameters):
    """WRTAU produces an output unless TAU is reused; SCF has no RDTAU."""
    control = parameters.CONTROL
    return control.WRTAU() and not ("RDTAU" in control and control.RDTAU())


TAU_CACHE = TaskFile(tau_filename, kind="directory", condition=Value("CONTROL.RDTAU"))
TAU_OUTPUT = TaskFile(tau_filename, kind="directory", optional=True, condition=_writes_tau)


def xray_rate_filename(parameters):
    dataset = dataset_adsi(parameters)
    shell = xray_shell_label(parameters.TASK.CL())
    return f"{dataset}_*_{shell}.rat"


XRAY_RATE = TaskFile(xray_rate_filename, kind="pattern")


@dataclass(frozen=True)
class _NrSpectrum:
    suffix: str

    def __call__(self, parameters):
        dataset = dataset_adsi(parameters)
        shell = xray_shell_label(parameters.TASK.CL())
        return f"{dataset}.*.{shell}.{self.suffix}"


def nr_spectroscopy_files(extension):
    # D/E/W carry L1,L2 and two spin labels; DE carries only L1,L2.
    return (
        TaskFile(_NrSpectrum(extension), kind="pattern"),
        TaskFile(_NrSpectrum(extension + ".??"), kind="pattern", condition=Value("TASK.CALCLS")),
        *(TaskFile(pattern, kind="pattern", condition=Value("TASK.OUTGNU"))
          for pattern in ("D??[UD][UD]", "E??[UD][UD]", "W??[UD][UD]", "DE??")),
    )


_MOMENTUM_2D = Or(Value("TASK.MD2D"), Value("TASK.EMD2D"))


def momentum_suffix(task, extension, md2d, emd2d=None):
    if task.EMD2D():
        return emd2d or md2d
    if task.MD2D():
        return md2d
    return "." + extension


def _momentum_spectra(extension, md2d, emd2d, parameters):
    suffix = momentum_suffix(parameters.TASK, extension, md2d, emd2d)
    dataset = dataset_adsi(parameters)
    for part in ("BND", "COR", "TOT"):
        yield f"{dataset}_{part}{suffix}"


def momentum_density_files(extension, *, md2d_suffix, emd2d_suffix=None):
    """BND/COR/TOT spectra and the auxiliary 1D diagnostic dump."""
    return (
        TaskFile(partial(_momentum_spectra, extension, md2d_suffix, emd2d_suffix),
                 scientific=True),
        TaskFile("{DATASET_ADSI}_data." + extension,
                 condition=And(Not(_MOMENTUM_2D), Value("CONTROL.PRINT"), Greater("CONTROL.PRINT", 0))),
    )
