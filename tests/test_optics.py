import numpy as np
import pytest
from astropy.io.fits import Header
from numpy.testing import assert_allclose

from survey import optics, sky
from survey.ffi import OFFSET


def metadata(ra=359.999, dec=89.99, reflected=False):
    return Header(
        {
            "NAXIS": 2,
            "NAXIS1": 2136,
            "NAXIS2": 2078,
            "CTYPE1": "RA---TAN-SIP",
            "CTYPE2": "DEC--TAN-SIP",
            "CUNIT1": "deg",
            "CUNIT2": "deg",
            "CRVAL1": ra,
            "CRVAL2": dec,
            "CRPIX1": sky.MID + OFFSET + 1,
            "CRPIX2": sky.MID + 1,
            "CD1_1": 21 / 3600,
            "CD1_2": 0.0,
            "CD2_1": 0.0,
            "CD2_2": (-1 if reflected else 1) * 21 / 3600,
            "A_ORDER": 3,
            "B_ORDER": 3,
            "A_2_0": 1e-5,
            "B_1_2": 1e-9,
        }
    )


def test_spherical_roundtrip():
    points = [[0.0, 0.0], [359.9, 89.999], [123.123, -67], [346, -89.9999]]
    assert_allclose(sky.angles(sky.direction(points)), points, atol=1e-12)
    assert sky.separation([1, 0, 0], [-1, 0, 0]) == pytest.approx(648000)
    assert sky.separation([1, 0, 0], [1, 1e-13, 0]) == pytest.approx(1e-13 * sky.ARCSEC)
    assert sky.angles([1.0, -1.0e-30, 0.0])[0] < 360


@pytest.mark.parametrize("ra,dec", [(359.999, 0), (1.1, 89.99), (181.4, -89.99), (10, -40)])
def test_projection_and_sip_origin(ra, dec):
    ref = sky.Reference(metadata(ra, dec))
    assert_allclose(ref.axes @ ref.axes.T, np.eye(3), atol=1e-13)
    assert_allclose(ref.at([1023.5, 1023.5]), sky.direction([ra, dec]), atol=1e-14)
    p = sky.grid(15)
    u, v = (p - 1023.5).T
    expected = np.column_stack([u + u**2 * 1e-5, v + u * v**2 * 1e-9])
    assert_allclose(ref.tangent(p), expected, atol=2e-8, rtol=0)
    assert_allclose(sky.unproject(expected, ref.axes), ref.at(p), atol=3e-12)
    c = sky.fit(p, ref.tangent(p))
    assert c[0, 1] == 0
    q = sky.grid(18)
    assert_allclose(sky.design(q) @ c, ref.tangent(q), atol=2e-8, rtol=0)


def test_invalid_wcs_and_directions():
    with pytest.raises(ValueError, match="parity"):
        sky.Reference(metadata(reflected=True))
    with pytest.raises(ValueError, match="SIP"):
        sky.Reference(Header())
    with pytest.raises(ValueError, match="invalid"):
        sky.Reference(metadata()).at([np.nan, 1])
    with pytest.raises(ValueError, match="behind"):
        sky.project([0, 0, -1], np.eye(3))
    for v in ([np.inf, 0, 0], [0, 0, 0]):
        with pytest.raises(ValueError, match="normalize"):
            sky.unit(v)
    with pytest.raises(ValueError, match="underdetermined"):
        sky.fit(sky.grid(2), np.ones((4, 2)))
    with pytest.raises(ValueError, match="aligned"):
        sky.fit(sky.grid(10), sky.grid(11))
    with pytest.raises(ValueError):
        sky.grid(1)


def test_robust_fit_recovers_geometry_and_mirror_medians():
    p = sky.grid(11)
    u, v = (p - sky.MID).T
    observations = []
    for s in range(16):
        truth = np.column_stack([u + (0.02 * (-1) ** s + s / 1e4) * v, v])
        observations.extend([truth, truth, truth + 123])
    ids = np.repeat(np.arange(16), 3)
    c = optics.learn(p, observations, ids)
    assert c.shape == optics.MODEL_SHAPE
    assert_allclose(c[:16, 1, 0], [(0.02 * (-1) ** s + s / 1e4) * 1024 for s in range(16)])
    assert_allclose(c[:16, 1, 1], 1024)
    assert np.all(c[:, 0, 1] == 0)
    assert c[16, 1, 0] > 0 > c[17, 1, 0]
    assert optics.encode(c).startswith(b"\x93NUMPY")
    c[3, 0, 1] = 0.01
    with pytest.raises(ValueError, match="invalid"):
        optics.encode(c)
    with pytest.raises(ValueError, match="balanced"):
        optics.learn(p, observations[:-1], ids[:-1])


def test_no_test_optics():
    with pytest.raises(ValueError, match="development"):
        next(optics.development(None, "test", None))
