import numpy as np
import pytest
from numpy.testing import assert_allclose

from survey import prf


def sample_nodes():
    g = np.exp(-((np.arange(-58, 59) / 9) ** 2) * 0.57)
    v = g[:, None] * g[None, :]
    v = v / np.tile(prf.stamps(v).sum((2, 3)), (13, 13))
    return [
        dict(
            ccdRow=y,
            ccdColumn=x,
            values=v,
            samplesPerPixel=9,
            gapIndicators=False,
            widthPixels=13,
            prfRow=np.arange(-58, 59) / 9,
            prfColumn=np.arange(-58, 59) / 9,
        )
        for x in prf.COLS
        for y in prf.ROWS
    ]


def test_phase_orientation_and_flux():
    nodes = sample_nodes()
    bank = prf.unpack(nodes[::-1])
    assert bank.shape == (5, 5, 9, 9, 13, 13)
    v = bank[0, 1]
    assert_allclose(v.sum((2, 3)), 1, atol=2e-7)
    dy, dx = np.indices((13, 13)) - 6
    y, x = (4 - np.indices((9, 9))) / 9
    assert_allclose((v * dx).sum((2, 3)), x, atol=2e-6)
    assert_allclose((v * dy).sum((2, 3)), y, atol=2e-6)


def test_validate():
    nodes = sample_nodes()
    with pytest.raises(ValueError, match="duplicate"):
        prf.unpack(nodes + nodes[:1])
    with pytest.raises(ValueError, match="missing"):
        prf.unpack(nodes[1:])
    with pytest.raises(ValueError, match="sampling"):
        prf.unpack([dict(nodes[0], gapIndicators=True)])
    with pytest.raises(ValueError, match="invalid"):
        prf.unpack([dict(nodes[0], values=nodes[0]["values"] * 2)])
    with pytest.raises(ValueError, match="phase axis"):
        prf.unpack([dict(nodes[0], prfRow=nodes[0]["prfColumn"] + 0.001)])
    with pytest.raises(ValueError, match="grid"):
        prf.stamps(np.zeros((80, 100)))


def test_inventory_and_guard(tmp_path):
    rows = prf.receipts()
    assert len(rows) == 16 and len({r["sha256"] for r in rows}) == 16
    assert rows[7]["file"].startswith("tess2018243163601-")
    with pytest.raises(ValueError):
        prf.filename(16)
    bad = tmp_path / rows[0]["file"]
    bad.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="length"):
        prf.load(tmp_path, rows[0])
    with bad.open("wb") as f:
        f.truncate(int(rows[0]["bytes"]))
    with pytest.raises(ValueError, match="unexpected bytes"):
        prf.load(tmp_path, rows[0])
