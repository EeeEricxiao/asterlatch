"""Post-inference scoring. Reserved coordinates are used only in this module."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.spatial import cKDTree

from . import native, sky

GRID = sky.grid(33)
CENTER = len(GRID) // 2
ONE_PIXEL = 21.0
RADII = ("all", "dim")
METRICS = ("map", "point", "official", "common")
STATS = ("p50", "p95")


def uv(coeff, p):
    return sky.design(p) @ coeff[1:] + coeff[0]


def world(report, p):
    return sky.unproject(uv(report.coeff, p), report.axes)


def check_solution(report):
    """Check internal and ABI invariants before trusting any measurement."""
    for axes in (report.axes, report.initial):
        np.testing.assert_allclose(axes @ axes.T, np.eye(3), rtol=0, atol=1e-11)
        if not np.linalg.det(axes) > 0:
            raise ValueError("left-handed solution")
    stars = report.ties
    if len(np.unique(stars[:, 0])) != len(stars) or (stars[:, 0] % 5 == 4).any():
        raise ValueError("duplicated or reserved catalog row")
    if np.any((stars[:, 1:3] < 0) | (stars[:, 1:3] > 2047)):
        raise ValueError("association outside field")
    d = world(report, stars[:, 1:3]) - stars[:, 3:6]
    error = np.linalg.norm(d, axis=1) * sky.FOCAL
    np.testing.assert_allclose(error, stars[:, 7], atol=1.0e-8, rtol=1.0e-10)
    if np.any((stars[:, 7] < 0.55) != stars[:, 8]) or stars[:, 8].sum() != report.board[11]:
        raise ValueError("inlier count mismatch")
    if np.any((stars[:, 6] <= 0) | (stars[:, 6] > 1)):
        raise ValueError("invalid reliability factor")


def sip_agreement(report, p=GRID):
    truth = world(report, p)
    worst = 0.0
    for raw in (False, True):
        text = native.sip(report.axes, int(report.board[2]), raw)
        transform = WCS(fits.Header.fromstring(text, sep="\n"), fix=False)
        coords = p + [44 if raw else 0, 0]
        actual = sky.direction(transform.all_pix2world(coords, 0))
        error = float(sky.separation(truth, actual).max())
        if not 0 <= error < 1.0e-6:
            raise ValueError("bad WCS export")
        again = transform.all_world2pix(sky.angles(truth), 0, tolerance=1e-9, maxiter=64)
        np.testing.assert_allclose(again, coords, atol=1e-7, rtol=0)
        worst = max(error, worst)
    return worst


def grid_agreement(report, ref):
    err = sky.separation(world(report, GRID), ref)
    init = sky.separation(sky.unproject(uv(report.coeff, GRID), report.initial), ref)
    p50, p95 = np.quantile(err, [0.5, 0.95])
    return {
        "coarse_center": float(init[CENTER]),
        "coarse_p95": float(np.quantile(init, 0.95)),
        "center": float(err[CENTER]),
        "grid_p50": float(p50),
        "grid_p95": float(p95),
        "grid_max": float(err.max()),
        "pass": int(max(err[CENTER], p95) <= ONE_PIXEL),
    }


def log_peak(bright):
    a = bright[:, 8:].clip(1.0e-4, 1.0)

    def offset(d):
        left, right = np.log(a[:, 40 - d]), np.log(a[:, 40 + d])
        return np.clip((left - right) / (2.0 * np.minimum(left + right, -1.0e-6)), -0.5, 0.5)

    return np.column_stack([offset(1), offset(9)])


@dataclass(frozen=True)
class Panel:
    rows: np.ndarray
    hip: np.ndarray
    target: np.ndarray
    peaks: np.ndarray
    log: np.ndarray
    common_ref: np.ndarray

    def __len__(self):
        return len(self.hip)


class Reserved:
    def __init__(self, cat, fit):
        self.catalog = cat.reserved()
        self.index = cKDTree(self.catalog.xyz)
        self.fitting = cKDTree(fit.xyz)
        if len(np.intersect1d(self.catalog.hip, fit.hip)):
            raise ValueError("non-disjoint star lists")

    def panel(self, bright, reference):
        """Choose identifications identically for all methods using integer peaks only."""
        r = self.catalog
        if not len(bright):
            return Panel(
                np.empty(0, int), r.hip[:0], r.xyz[:0], bright, np.zeros((0, 2)), r.xyz[:0]
            )
        ray = reference.at(bright[:, :2])
        d, j = self.index.query(ray)
        d = d * sky.FOCAL
        mag = 20.57 - 2.5 * np.log10(bright[:, 3].astype(np.float64))
        sel = np.flatnonzero((d <= 3.0) & (np.abs(mag - r.mag[j]) <= 0.30) & (bright[:, 5] <= 0.25))
        overlap = self.fitting.query(r.xyz[j[sel]])[0] * sky.FOCAL
        sel = sel[overlap > 3.0]
        # Sort by id, separation and original peak rank.
        order = sel[np.lexsort((sel, d[sel], r.hip[j[sel]]))]
        rows = order[np.unique(r.hip[j[order]], return_index=True)[1]]
        targets = j[rows]
        peaks = bright[rows]
        sub = log_peak(peaks)
        same_ref = reference.at(peaks[:, :2].astype(np.float64) + sub) if len(rows) else r.xyz[:0]
        return Panel(rows, r.hip[targets], r.xyz[targets], peaks, sub, same_ref)


class Positions:
    def __init__(self, image, panel):
        self.image = image
        self.panel = panel
        self.by_sensor = {}

    def location(self, report):
        p = self.panel
        if report.method in ("log", "geometric", "pooled"):
            return p.log
        if report.method == "moment":
            return p.peaks[:, 6:8]
        sensor = int(report.board[2])
        if sensor not in self.by_sensor:
            self.by_sensor[sensor] = native.centroids(self.image, sensor)[p.rows, :2]
        net = self.by_sensor[sensor]
        if report.method == "neural":
            return net
        if report.method in ("hybrid", "fixed"):
            return (net + p.log) * 0.5
        raise ValueError("unknown locator")

    def evaluate(self, report, reference):
        p = self.panel
        if not len(p):
            return {}
        xy = p.peaks[:, :2].astype(np.float64)
        point = xy + self.location(report)
        err = {
            "point": sky.separation(world(report, point), p.target),
            "map": sky.separation(world(report, xy + p.log), p.target),
            "official": sky.separation(reference.at(point), p.target),
            "common": sky.separation(p.common_ref, p.target),
        }
        result = {}
        for group, mask in [("all", np.ones(len(p), bool)), ("dim", p.peaks[:, 2] < 80000.0)]:
            if not mask.any():
                continue
            for name in METRICS:
                values = np.quantile(err[name][mask], [0.5, 0.95])
                for stat, x in zip(STATS, values, strict=True):
                    result[f"{group}_{name}_{stat}"] = float(x)
        return result
