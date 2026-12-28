"""An independent Gaia DR3 cone check of the anomalous corner of s0001-2-1."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

from . import acquire, catalog, native, plan, scoring, sky

SERVICE = "https://gea.esac.esa.int/tap-server/tap/sync"
QUERY = "SELECT TOP 50000 source_id,ra,dec,ref_epoch,pmra,pmdec,phot_rp_mean_mag FROM gaiadr3.gaia_source WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',337.25,-57.5,3.0)) AND phot_rp_mean_mag BETWEEN 9 AND 13.5 AND pmra IS NOT NULL AND pmdec IS NOT NULL ORDER BY source_id"
CACHE = "gaia-corner.csv"
HASH = "0a6824b4d895c0bbdeb263a3d9e9f89183719cda3f3a4910e19484304f888dca"
COLUMNS = ("map", "shift", "n", "median_arcsec", "p95_arcsec", "within_5", "within_10", "within_21")
MAXIMUM = 10_000_000


def fetch():
    params = urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": QUERY, "MAXREC": "50000"}
    )
    url = SERVICE + "?" + params
    with urlopen(
        Request(url, headers={"User-Agent": plan.UA, "Accept-Encoding": "identity"}), timeout=90
    ) as response:
        if response.status != 200 or response.geturl() != url:
            raise ValueError("unexpected Gaia response")
        return response.read(MAXIMUM + 1)


def directions(data):
    if not 0 < len(data) <= MAXIMUM or plan.digest(data) != HASH:
        raise ValueError("unexpected Gaia byte receipt, check archive updates")
    rows = list(csv.DictReader(io.StringIO(data.decode("ascii"))))
    ids = [int(r["source_id"]) for r in rows]
    if len(ids) != 4634 or ids != sorted(set(ids)):
        raise ValueError("unexpected Gaia source list")
    a = np.array(
        [
            [float(r[k]) for k in ("ra", "dec", "ref_epoch", "pmra", "pmdec", "phot_rp_mean_mag")]
            for r in rows
        ]
    )
    ra, dec, epoch, px, py, mag = a.T
    if not np.isfinite(a).all() or not np.all(epoch == 2016.0) or np.any((mag < 9) | (mag > 13.5)):
        raise ValueError("wrong Gaia selection")
    pm = 1 / (sky.ARCSEC * 1000.0)
    return catalog.propagate(np.deg2rad(ra), np.deg2rad(dec), px * pm, py * pm, years=2.58)


def patches_for_check(image, x0, y0):
    if x0 not in (0, 1536) or y0 not in (0, 1536):
        raise ValueError("expected a corner origin")
    return patches(image, x0, y0, 512)


def patches(image, x0=0, y0=0, side=2048):
    pool = native.detect(image)
    y, x = np.where((image == maximum_filter(image, size=7)) & (image > 600) & (image < 8000))
    q = (
        (x >= max(x0, 4))
        & (y >= max(y0, 4))
        & (x <= min(2043, x0 + side - 1))
        & (y <= min(2043, y0 + side - 1))
    )
    xy = np.column_stack([x[q], y[q]])
    off = np.concatenate([pool.bright[:, :2], pool.probes[:, :2]])
    near = cKDTree(off).query(xy, p=np.inf)[0]
    ij = np.arange(-4, 5)
    patches = image[
        xy[:, 1, None, None] + ij[None, :, None], xy[:, 0, None, None] + ij[None, None, :]
    ].astype(float)
    j, i = np.indices((9, 9)) - 4
    bg = np.median(patches[:, np.maximum(abs(i), abs(j)) == 4], axis=1)
    patch = patches - bg[:, None, None]
    peak = patch[:, 4, 4]
    ratio = patch / np.maximum(peak[:, None, None], 1.0)
    edge = ratio[:, np.maximum(abs(i), abs(j)) == 4].max(1)
    flux = np.maximum(0, patch[:, 1:8, 1:8]).sum((1, 2))
    pick = (
        (near > 8)
        & (peak >= 600)
        & (peak <= 4000)
        & (edge < 0.25)
        & (flux >= 1.45 * peak)
        & (flux <= 15 * peak)
    )
    obs = np.zeros((len(xy), 89))
    obs[:, 8:] = ratio.reshape(-1, 81)
    obs[:, :2] = xy
    obs[:, 2:6] = np.column_stack([peak, flux, bg, edge])
    v = ratio[:, 2:7, 2:7].clip(0.0, 1.0) ** 2
    total = np.maximum(v.sum((1, 2)), 1.0e-10)
    obs[:, 6] = (v * i[2:7, 2:7]).sum((1, 2)) / total
    obs[:, 7] = (v * j[2:7, 2:7]).sum((1, 2)) / total
    return obs[pick]


def faint(image):
    obs = patches_for_check(image, 1536, 1536)
    return obs[:, :2] + scoring.log_peak(obs), obs[:, 3]


def offsets(rays):
    yield "none", rays
    east = sky.unit(np.cross([0.0, 0.0, 1.0], rays))
    north = np.cross(rays, east)
    phi = 120.0 / sky.ARCSEC
    for i in range(8):
        theta = i * np.pi / 4.0
        tangent = np.cos(theta) * east + np.sin(theta) * north
        yield str(i * 45), np.cos(phi) * rays + np.sin(phi) * tangent


def measure(index, rays):
    d, k = index.query(rays)
    d = 2.0 * sky.ARCSEC * np.arcsin(d / 2.0)
    return [
        len(d),
        f"{np.median(d):.6f}",
        f"{np.quantile(d, 0.95):.6f}",
        *(len(np.unique(k[d <= r])) for r in (5.0, 10.0, 21.0)),
    ]


def rows(root, table, index):
    f = acquire.frames("train")[4]
    if f.name != "s0001-2-1":
        raise ValueError("wrong diagnostic image")
    image = acquire.check(root, f, acquire.receipts("train")[4])
    with native.Index(table.read_bytes()) as solver:
        result = solver.solve(image.pixels)
    p, _ = faint(image.pixels)
    if len(p) != 365:
        raise ValueError("peak list changed")
    ref = sky.Reference(image.metadata)
    for name, rays in (("hybrid", scoring.world(result, p)), ("reference", ref.at(p))):
        for shift, values in offsets(rays):
            if sky.separation(values, sky.direction([337.25, -57.5])).max() >= 2.95 * 3600:
                raise ValueError("control outside the cone")
            values = [name, shift, *measure(index, values)]
            yield dict(zip(COLUMNS, values, strict=True))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("table", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    path = args.data / CACHE
    if path.is_file():
        if path.stat().st_size > MAXIMUM:
            raise ValueError("oversized Gaia response")
        data = path.read_bytes()
    elif args.download:
        data = fetch()
    else:
        raise FileNotFoundError(path)
    index = cKDTree(directions(data))
    plan.store(path, data)
    body = plan.table(rows(args.data, args.table, index), COLUMNS)
    plan.store(args.output, body)
    print(body.decode("ascii"))


if __name__ == "__main__":
    main()
