import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from survey import catalog, native, scoring, study


def fake_solution():
    out = np.zeros(native.SIZE_BOARD)
    out[0] = 1
    out[32:41] = out[41:50] = np.eye(3).flatten()
    mat = np.fromfile(native.ROOT / "models/optics.bin", dtype="<f8")
    out[52:92] = mat[:40]
    out[10] = out[11] = 2
    r = native.Report("log", "ok", out)
    ties = r.ties
    ties[:, 0] = [1, 2]
    ties[:, 1:3] = [[701, 902], [1112, 124]]
    ties[:, 3:6] = scoring.world(r, ties[:, 1:3])
    ties[:, 6] = 0.8
    ties[:, 8] = 1.0
    return r


def test_board_and_grid():
    r = fake_solution()
    scoring.check_solution(r)
    truth = scoring.world(r, scoring.GRID)
    assert scoring.grid_agreement(r, truth)["pass"] == 1
    truth[scoring.CENTER] *= -1
    assert scoring.grid_agreement(r, truth)["pass"] == 0
    bad = r.ties
    bad[1, 0] = 1
    with pytest.raises(ValueError, match="duplicated"):
        scoring.check_solution(r)
    bad[1, 0] = 4
    with pytest.raises(ValueError, match="reserved"):
        scoring.check_solution(r)
    bad[1, 0] = 2
    bad[1, 6] = 0
    with pytest.raises(ValueError, match="reliability"):
        scoring.check_solution(r)


def test_independent_matching():
    r = fake_solution()
    xy = np.array([[800, 150], [114, 180], [315, 650], [1200, 1700], [1500, 1600]])
    cat = catalog.Catalog(np.array([4, 9, 14, 19, 24]), scoring.world(r, xy), np.full(5, 7.0))
    other = catalog.Catalog(np.array([1]), cat.xyz[3:4], cat.mag[:1])
    with pytest.raises(ValueError, match="disjoint"):
        scoring.Reserved(cat, cat)
    finder = scoring.Reserved(cat, other)
    obs = np.zeros((6, 89), np.float32)
    obs[:5, :2] = xy
    obs[5, :2] = xy[0] + 1
    obs[:, 2] = 50000
    obs[:, 3] = 10.0 ** ((20.57 - 7.0) / 2.5)
    obs[:, 8:] = 1.0
    obs[1, 3] *= 2.0
    obs[2, 5] = 0.4

    class Ref:
        def at(self, p):
            return scoring.world(r, p)

    panel = finder.panel(obs, Ref())
    # The duplicate, photometric outlier, blend and close fitting neighbor all go.
    assert_array_equal(panel.hip, [4, 24])
    assert_array_equal(panel.rows, [0, 4])
    values = scoring.Positions(None, panel).evaluate(r, Ref())
    assert len(values) == 16
    assert max(values.values()) < 1.0e-9
    assert len(finder.panel(obs[:0], Ref())) == 0


def test_log_quadratic_and_plateau():
    y, x = np.indices((9, 9)) - 4
    a = np.zeros((2, 89), np.float32)
    a[0, 8:] = np.exp(-0.5 * ((x - 0.2) ** 2 + (y + 0.35) ** 2) + 0.5 * (0.2**2 + 0.35**2)).ravel()
    a[1, 8:] = 1.0
    assert_allclose(scoring.log_peak(a), [[0.2, -0.35], [0.0, 0.0]], atol=1.0e-6)


def test_tile_control_has_no_fixed_patch():
    labels = np.arange(64, dtype=np.uint8)
    a = np.repeat(np.repeat(labels.reshape(8, 8), 256, 0), 256, 1)
    b = study.shuffled(a, 131)
    assert np.all(b != a)
    assert_array_equal(np.sort(b[::256, ::256].ravel()), labels)
    assert_array_equal(b, study.shuffled(a, 131))
    assert np.all(b[255::256, 255::256] == b[::256, ::256])
