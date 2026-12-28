import csv
import io

import numpy as np
import pytest
import torch
from numpy.testing import assert_allclose
from scipy.spatial import cKDTree

from survey import cones, corner, plan, prf_fit, sky, synthetic, transfer


def test_sampling_and_calendar():
    fields = cones.frames("test")
    assert [f.sensor for f in fields] == list(range(16))
    assert {f.sector for f in fields} == set(range(14, 27))
    assert {cones.Cone(f, "0", "0").quadrant for f in cones.frames("validation")} == set(range(4))
    assert cones.origins(2) == (0, 1536)
    assert cones.year("2020184000000") == 2020.5
    with pytest.raises(ValueError):
        cones.origins(4)
    with pytest.raises(ValueError):
        cones.frames("train")
    receipts = plan.read_csv(cones.receipt("validation").read_bytes(), cones.FIELDS)
    assert sum(int(row["sources"]) for row in receipts) == 58842


def single(ra=33.0, epoch=2016.0, mag=12.0):
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(["source_id", "ra", "dec", "ref_epoch", "pmra", "pmdec", "phot_rp_mean_mag"])
    writer.writerow([42, ra, 31.0, epoch, 1000, 0, mag])
    return stream.getvalue().encode("ascii")


def test_cone_epoch_and_invalid_rows():
    source = cones.Cone(cones.frames("validation")[0], "33.000", "31.000")
    a, b = cones.parse(single(), source)
    assert b["sources"] == "1"
    assert_allclose(
        sky.separation(a, source.center), cones.year(source.frame.stamp) - 2016.0, atol=1.0e-7
    )
    for bad in (single(ra=0), single(epoch=0), single(mag=13.6), single(mag=float("nan")), b""):
        with pytest.raises(ValueError):
            cones.parse(bad, source)
    with pytest.raises(ValueError):
        corner.directions(single())


def test_chance_and_unique_counts():
    rays = sky.direction([[88.0, 11.0], [88.0, 11.0], [44.0, -70.0]])
    tree = cKDTree(rays[[0, 2]])
    offsets = list(corner.offsets(rays))
    assert len(offsets) == 9
    assert corner.measure(tree, rays)[3:] == [2, 2, 2]
    for _, p in offsets[1:]:
        assert_allclose(sky.separation(p, rays), 120.0, atol=1.0e-7)
        assert corner.measure(tree, p)[3:] == [0, 0, 0]
    cone = cones.Cone(cones.frames("validation")[0], "88", "11")
    assert transfer.results(tree, cone, rays)["status"] == "outside"


def gaussian():
    g = torch.exp(-0.6 * (torch.arange(-58, 59).float() / 9) ** 2)
    m = g[:, None] * g[None, :]
    x = m.reshape(13, 9, 13, 9).permute(1, 3, 0, 2)
    return (x / x.sum((2, 3), keepdim=True)).expand(16, 5, 5, 9, 9, 13, 13).clone()


def test_psf_gradient_and_intercept():
    bank = gaussian()
    xy = np.array([[10.0, 20.0], [512.0, 800.0], [1408.0, 1966.0]])
    field = prf_fit.StampField(bank.numpy(), 4, xy)
    offset = np.array([[0.18, -0.09], [-0.41, 0.29], [0.11, 0.16]])
    val, gx, gy = field.sample(offset)
    for j, grad in enumerate((gx, gy)):
        v = np.eye(2)[j] * 1.0e-6
        numeric = (field.sample(offset + v)[0] - field.sample(offset - v)[0]) / 2.0e-6
        assert_allclose(grad, numeric, atol=1.0e-8)
    obs = (
        synthetic.Renderer(bank)
        .render(torch.full((3,), 4), torch.from_numpy(xy).float(), torch.from_numpy(offset).float())
        .numpy()
    )
    assert_allclose(val, obs[:, 3:10, 3:10].reshape(3, 49), atol=1.0e-7)
    patch = obs[:, 2:11, 2:11].reshape(3, 81)
    actual = prf_fit.fit(field, 3.4 * patch + 0.051, np.zeros_like(xy))
    assert_allclose(actual, offset, atol=1.0e-6)
    with pytest.raises(ValueError):
        field.sample(offset + 2.0)


def test_full_gaia_page(monkeypatch):
    source = cones.Cone(cones.frames("validation")[0], "33.000", "31.000")
    line = single().splitlines(keepends=True)
    blobs = [single() + line[1].replace(b"42,", b"47,"), single().replace(b"42,", b"52,")]

    def get(query):
        if len(blobs) == 1:
            assert " AND source_id > 47 ORDER BY" in query
        return blobs.pop(0)

    monkeypatch.setattr(cones, "page", get)
    monkeypatch.setattr(cones, "LIMIT", 2)
    _, r = cones.parse(cones.get(source), source)
    assert r["sources"] == "3" and not blobs
    monkeypatch.setattr(cones, "page", lambda _: single() + line[1])
    with pytest.raises(ValueError, match="non-increasing"):
        cones.get(source)
