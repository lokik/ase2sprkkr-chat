"""Native momentum-density constraints independent of serialization."""
import pytest

from ._pytest_helpers import native_parameters
from ...common.warnings import DataValidityError, DataValidityWarning


def test_compton_momentum_grid():
    p = native_parameters("COMPTON")
    p.CONTROL.NONMAG = True
    p.TASK.set(PNMAX=3., PNVEC=[0., 0., 1.], PPVEC1=[1., 0., 0.],
               MEMODE=2, SHFT=True, NPN=51, NPP=51)
    p.TASK.PNVEC.clear()
    p.TASK.PPVEC2 = [0., 1., 0.]
    p.validate("save")
    p.TASK.SHFT_PP = True
    with pytest.raises(DataValidityError, match="at most one"):
        p.validate("save")
    p.TASK.SHFT_PP.clear()
    p.TASK.EMD2D = True
    with pytest.raises(DataValidityError, match="scaling twice"):
        p.validate("save")
    p.TASK.PNMAX.clear()
    p.validate("save")
    p.TASK.EMD2D.clear()
    with pytest.warns(DataValidityWarning, match="one point"):
        p.validate("save")
