"""This test module requires cargo build --release --lib."""

import copy

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS
from numpy.testing import assert_allclose

from survey import catalog, native, sky


def miniature():
    a = np.array([29.1, 35, 28.0, 38.0])
    pos = sky.direction(np.column_stack([a, [0.0, 1.0, 3.0, 6.0]]))
    return catalog.pack(
        catalog.Catalog(np.array([1, 2, 3, 5]), pos, np.array([5.7, 6.2, 6.1, 6.0]))
    )


def test_handle_lifecycle():
    with pytest.raises(ValueError, match="catalog"):
        native.Index(b"corrupt")
    empty = np.zeros((2048, 2048), dtype=np.float32)
    handle = native.Index(miniature())
    with handle as idx:
        with pytest.raises(TypeError):
            copy.copy(idx)
        with pytest.raises(TypeError):
            copy.deepcopy(idx)
        assert idx.initial(empty)[0] == 1
        for method in native.METHODS:
            result = idx.solve(empty, method)
            assert not result.ok and result.status == "few"
            with pytest.raises(ValueError, match="no solution"):
                _ = result.ties
        empty[34, 11] = np.nan
        with pytest.raises(ValueError, match="native solve"):
            idx.solve(empty)
        with pytest.raises(ValueError, match="not in tuple|tuple.index"):
            idx.solve(empty, "unsupported")
    handle.close()
    with pytest.raises(ValueError, match="closed"):
        handle.solve(empty)
    with pytest.raises(ValueError, match="closed"), handle:
        pass


def test_stamps_and_outputs():
    yy, xx = np.indices((15, 15))
    key = np.exp(-((xx - 7.3) ** 2 + (yy - 6.85) ** 2) * 0.7)
    im = np.zeros((2048, 2048), np.float32)
    im[200:215, 700:715] = 10000 * key
    pool = native.detect(im)
    assert len(pool.bright) == len(pool.probes) == pool.accepted == 1
    assert_allclose(pool.probes[0, :2], [707, 207])
    assert_allclose(pool.probes[0, 6:8], [0.3, -0.15], atol=0.01)
    assert native.scores(im).shape == (1, 16)
    for i in range(16):
        x = native.centroids(im, i)
        assert x.shape == (1, 5)
        assert np.isfinite(x).all()
        assert x[0, 4] > 0
    with pytest.raises(ValueError):
        native.centroids(im, 16)


@pytest.mark.parametrize("raw", [True, False])
@pytest.mark.parametrize(
    "ra,dec,theta", [(359.999, 10, 47), (25, 89.999, -85), (121, -89.999, 93), (0.01, -46, 176)]
)
def test_sip_equivalence(ra, dec, theta, raw):
    coeff = np.fromfile(native.ROOT / "models/optics.bin", dtype="<f8").reshape(18, 20, 2)
    z = sky.direction([ra, dec])
    x = sky.direction([ra + 90.0, 0])
    t = np.deg2rad(theta)
    axes = sky.basis(z, x * np.cos(t) + np.cross(z, x) * np.sin(t))
    p = sky.grid(11)
    pixels = p + [44 if raw else 0, 0]
    for i in range(18):
        text = native.sip(axes, i, raw)
        assert len(text.splitlines()) == 53
        header = fits.Header.fromstring(text, sep="\n")
        w = WCS(header, fix=False)
        assert w.sip is not None
        expected = sky.unproject(sky.design(p) @ coeff[i], axes)
        angle = w.all_pix2world(pixels, 0)
        error = sky.separation(sky.direction(angle), expected)
        assert np.max(error) < 1.0e-6
        again = w.all_world2pix(sky.angles(expected), 0, tolerance=1e-9, maxiter=64)
        assert_allclose(again, pixels, atol=1.0e-7, rtol=0)


def test_bad_axes():
    for bad in [np.zeros((3, 3)), np.diag([1.0, 1.0, -1.0]), np.full((3, 3), np.nan)]:
        with pytest.raises(ValueError, match="invalid"):
            native.sip(bad, 0)
