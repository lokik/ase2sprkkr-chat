"""GILBERT input constraints, without numerical response calculation."""
import pytest
from ._pytest_helpers import native_parameters
from ...common.warnings import DataValidityError, DataValidityWarning


def parameters(mode=None):
    p = native_parameters("GILBERT")
    p.TASK.SETFLUCT = mode
    return p


def test_mlin_spin():
    p = parameters("MLIN")
    task = p.TASK
    p.validate("save")
    task.NFTET.set(3)
    with pytest.raises(DataValidityError, match="NFTET"):
        p.validate("save")
    task.NFTET.clear()
    task.NFPHI.set(4)
    with pytest.raises(DataValidityError, match="DMAGDT"):
        p.validate("save")
    task.DMAGDT.set(0.001)
    task.NFTET.set(4)
    with pytest.warns(DataValidityWarning, match="Weiss"):
        p.validate("save")


def test_mlin_temperature_mesh():
    p = parameters("MLIN")
    task = p.TASK
    task.NTMP.set(4)
    with pytest.warns(DataValidityWarning, match="ignores NTMP"):
        p.validate("save")
    task.TMPMAX.set(100.)
    p.validate("save")
    task.TMPMIN.set(300.)
    with pytest.warns(DataValidityWarning, match="descending"):
        p.validate("save")
    task.NTMP.clear()
    with pytest.warns(DataValidityWarning, match="ignores TMPMAX"):
        p.validate("save")


def test_lattice_temperatures():
    p = parameters()
    task = p.TASK
    task.TMPMIN.set(100.)
    with pytest.raises(DataValidityError, match="together"):
        p.validate("save")
    task.TMPMAX.set(300.)
    task.NTMP.set(4)
    with pytest.raises(DataValidityError, match="NVIBRA"):
        p.validate("save")
    task.NVIBRA.set(14)
    with pytest.warns(DataValidityWarning, match="repeat temperatures"):
        p.validate("save")


def test_lattice_temperatures_without_vibrations():
    p = parameters()
    task = p.TASK
    task.TMPMIN.set(0.)
    task.TMPMAX.set(300.)
    task.NTMP.set(2)
    with pytest.warns(DataValidityWarning, match="does not advance temperatures"):
        p.validate("save")
    task.NVIBRA.set(14)
    p.validate("save")


def test_mlin_magnetization():
    p = parameters("MLIN")
    task = p.TASK
    task.NFPHI.set(2)
    task.DMAGDT.set(0.01)
    task.TMPMAX.set(300.)
    task.NTMP.set(4)
    with pytest.raises(DataValidityError, match=r"DMAGDT\*T"):
        p.validate("save")
    task.TMPMAX.set(200.)
    p.validate("save")


def test_mlin_ignores_dmagdt_without_spin():
    p = parameters("MLIN")
    task = p.TASK
    with pytest.warns(DataValidityWarning, match="ignores DMAGDT"):
        task.DMAGDT.set(0.01)


def test_temperature_file_is_required():
    p = parameters("M_T")
    task = p.TASK
    with pytest.raises(DataValidityError, match="FLUCTFIL"):
        p.validate("save")
    task.FLUCTFIL = "mag.dat"
    p.validate("save")


@pytest.mark.parametrize("mode,option", [(None, "NTMP"), (None, "NVIBRA"),
                                         ("MLIN", "NFTET"), ("MLIN", "NFPHI")])
def test_positive_counts(mode, option):
    p = parameters(mode)
    with pytest.raises((DataValidityError, ValueError)):
        p.TASK[option].set(0)
