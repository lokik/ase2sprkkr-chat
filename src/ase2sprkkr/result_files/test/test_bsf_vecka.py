"""Regression for optional VECKA in the native 2026 SPR-KKR CONST-E BSF header."""

from pathlib import Path

import numpy as np
import pytest

from .. import ResultFile


FIXTURE = Path(__file__).parent / "data" / "KK_BLOCHSF_VECKA_small.bsf"


@pytest.mark.smoke
@pytest.mark.parametrize("with_vecka", (True, False))
def test_const_e_bsf_accepts_optional_vecka(tmp_path, with_vecka, monkeypatch):
    # Native Fe BSFKK header with a synthetic rectangular grid to exercise orientation.
    text = FIXTURE.read_text()
    if not with_vecka:
        text = "".join(
            line for line in text.splitlines(keepends=True)
            if not line.startswith("VECKA ")
        )

    path = tmp_path / "KK_BLOCHSF.bsf"
    path.write_text(text)
    result = ResultFile.from_file(path, unknown=False)

    assert result.KEYWORD() == "BSF"
    assert result.MODE() == "CONST-E"
    assert (result.NK1(), result.NK2(), result.NQ_EFF()) == (2, 3, 2)
    np.testing.assert_allclose(result.VECK1(), (1, 0, 0))
    np.testing.assert_allclose(result.VECK2(), (0, 1, 0))
    if with_vecka:
        np.testing.assert_allclose(result.VECKA(), (0, 0, 0))
    else:
        assert result.VECKA() is None

    assert result.RAW_DATA().size == 36
    assert result.I().shape == result.I_UP().shape == result.I_DOWN().shape == (2, 2, 3)
    np.testing.assert_array_equal(result.K1(), [0., 1.])
    np.testing.assert_array_equal(result.K2(), [0., 0.5, 1.])
    np.testing.assert_array_equal(result.K2.as_dict(only_changed=False, generated=True, copy=True), [0., 0.5, 1.])
    assert result.K2[1] == 0.5
    assert result.MESH().shape == (2, 3, 2)
    np.testing.assert_array_equal(result.MESH[0, 0], result.K1())
    assert not {"K1", "K2", "MESH"} & result.as_dict(only_changed="explicit").keys()
    result.K2()[1] = -1
    assert result.K2[1] == 0.5
    result.NK2.set(4)
    assert result.MESH().shape == (2, 4, 2)
    result.NK2.set(3)
    with pytest.raises(ValueError, match="not allowed"):
        result.K2.set([0., 0.5, 1.])
    assert np.isfinite(result.RAW_DATA()).all()
    assert np.count_nonzero(result.RAW_DATA()) == 1


    if not with_vecka:
        return

    # The same fully validated native grid is the baseline for arithmetic.
    source = text
    other = tmp_path / "shifted.bsf"
    other.write_text(source.replace(
        "VECKA         0.0000    0.0000    0.0000",
        "VECKA         0.2500    0.0000    0.0000",
    ))
    shifted = ResultFile.from_file(other, unknown=False)
    np.testing.assert_allclose(shifted.VECKA(), (0.25, 0, 0))
    with pytest.raises(ValueError, match="BSF VECKA grids"):
        _ = result + shifted

    pytest.importorskip("matplotlib")
    from ..definitions import bsf
    from ase2sprkkr.gui.plot import colormesh

    channels = iter((result.I(), result.I_UP(), result.I_DOWN()))

    def check_grid(x, y, intensity, **kwargs):
        assert (kwargs["xlabel"], kwargs["ylabel"]) == ("K1", "K2")
        np.testing.assert_array_equal(x, result.K1())
        np.testing.assert_array_equal(y, result.K2())
        np.testing.assert_array_equal(intensity, next(channels).sum(axis=0).T)
        return colormesh(x, y, intensity, **kwargs)

    monkeypatch.setattr(bsf, "colormesh", check_grid)
    destination = tmp_path / "bsf.png"
    result.plot(filename=str(destination), show=False, dpi=72)
    assert destination.stat().st_size > 0
