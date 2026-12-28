"""Unit-vector astrometry and independent WCS evaluation in original array order."""

from __future__ import annotations

import numpy as np
from astropy.wcs import WCS

from .ffi import OFFSET

MID = 1023.5
RADIUS = 1024.0
ARCSEC = 180 * 3600 / np.pi
FOCAL = ARCSEC / 21
DEGREE = 5
POWERS = tuple((d - j, j) for d in range(1, DEGREE + 1) for j in range(d + 1))


def grid(n):
    if n < 2:
        raise ValueError("need two or more samples on each axis")
    a = np.linspace(0, 2 * MID, n)
    return np.stack(np.meshgrid(a, a), axis=-1).reshape(-1, 2)


def unit(v):
    a = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    if not np.isfinite(n).all() or np.any(n < 1e-14):
        raise ValueError("cannot normalize a zero or nonfinite direction")
    return a / n


def direction(angles):
    """ICRS longitude in degrees, latitude in degrees to Cartesian direction."""
    lon, lat = np.moveaxis(np.deg2rad(angles), -1, 0)
    c = np.cos(lat)
    return np.stack((np.cos(lon) * c, np.sin(lon) * c, np.sin(lat)), axis=-1)


def angles(xyz):
    x, y, z = np.moveaxis(unit(xyz), -1, 0)
    longitude = np.degrees(np.arctan2(y, x)) % 360
    latitude = np.degrees(np.arctan2(z, np.hypot(x, y)))
    return np.stack((longitude % 360, latitude), axis=-1)


def separation(a, b):
    """Small and large great-circle distances in arcseconds without an acos floor."""
    a, b = unit(a), unit(b)
    return ARCSEC * 2 * np.arctan2(np.linalg.norm(a - b, axis=-1), np.linalg.norm(a + b, axis=-1))


def basis(z, horizontal):
    """Rows map a sky vector to the detector's central tangent frame."""
    z = unit(z)
    y = unit(np.cross(z, horizontal))
    return np.stack((np.cross(y, z), y, z))


def project(xyz, axes):
    v = np.asarray(xyz) @ axes.T
    if np.any(v[..., 2] <= 0):
        raise ValueError("point behind the tangent plane")
    return v[..., :2] * (FOCAL / v[..., 2:])


def unproject(uv, axes):
    p = np.asarray(uv, dtype=np.float64)
    v = np.concatenate((p, np.full_like(p[..., :1], FOCAL)), axis=-1)
    return unit(v @ axes)


def design(p):
    x, y = np.moveaxis((np.asarray(p) - MID) / RADIUS, -1, 0)
    return np.stack([x**i * y**j for i, j in POWERS], axis=-1)


class Reference:
    """Only for the training optics fit and for scoring. Never part of inference."""

    def __init__(self, metadata):
        # Avoid modifying time cards. WCS uses original FITS pixel coordinates.
        w = WCS(metadata, fix=False)
        if (
            not w.has_celestial
            or w.world_n_dim != 2
            or list(w.wcs.ctype)[:2] != ["RA---TAN-SIP", "DEC--TAN-SIP"]
        ):
            raise ValueError("expected a two-axis celestial SIP solution")
        self.wcs = w
        z, left, right, up = self.at(
            np.array([[MID, MID], [MID - 0.5, MID], [MID + 0.5, MID], [MID, MID + 1]])
        )
        self.axes = basis(z, right - left)
        if np.dot(self.axes[1], up - z) <= 0:
            raise ValueError("unexpected detector parity")

    def at(self, p):
        p = np.asarray(p, dtype=np.float64)
        if p.shape[-1] != 2 or not np.isfinite(p).all():
            raise ValueError("invalid pixel coordinates")
        # Astropy origin 0 maps the first science column to 44.
        sky = self.wcs.all_pix2world(p.reshape(-1, 2) + [OFFSET, 0], 0)
        if not np.isfinite(sky).all():
            raise ValueError("nonfinite reference coordinate")
        return direction(sky).reshape(*p.shape[:-1], 3)

    def tangent(self, p):
        return project(self.at(p), self.axes)


def fit(p, uv):
    """Fix the orientation gauge by removing the linear x term from vertical output."""
    x = design(p)
    target = np.asarray(uv)
    if x.ndim != 2 or target.shape != (len(x), 2) or not np.isfinite(target).all():
        raise ValueError("expected aligned sample vectors")
    result = np.zeros((len(POWERS), 2))
    for j in range(2):
        c, _, rank, _ = np.linalg.lstsq(x[:, j:], target[:, j], rcond=None)
        if rank != len(POWERS) - j:
            raise ValueError("optical fit is underdetermined")
        result[j:, j] = c
    return result
