"""Open a science.fits and sources.csv exported by either the CLI or the browser."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS


def read(directory):
    with fits.open(directory / "science.fits", checksum=True) as hdus:
        science = hdus[0]
        if science.verify_checksum() != 1 or science.verify_datasum() != 1:
            raise ValueError("missing or invalid FITS checksum")
        wcs = WCS(science.header, fix=False)
        center = wcs.pixel_to_world(1023.5, 1023.5)
    # Crop coordinates are zero based. No extra 44-column offset belongs here.
    print("Field center", center.to_string("hmsdms", precision=3))
    with (directory / "sources.csv").open(encoding="ascii", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print("No faint peaks")
        return
    x, y, ra, dec = np.array(
        [[r[k] for k in ("x", "y", "ra_deg", "dec_deg")] for r in rows], float
    ).T
    points = SkyCoord(ra, dec, unit="deg", frame="icrs")
    extracted = wcs.pixel_to_world(x, y)
    delta = points.separation(extracted).arcsec
    print(len(rows), "peaks, largest WCS vs CSV discrepancy", float(delta.max()), "arcsec")
    # Agreement of two representations of the same solution measures numerical
    # consistency only. External accuracy needs an independent reference.
    if not np.isfinite(delta).all() or delta.max() >= 1e-6:
        raise ValueError("inconsistent exports")
    closest = int(np.argmin(center.separation(points)))
    print("Nearest peak to center", points[closest].to_string("hmsdms", precision=3))
    print("Back-projected pixel", tuple(map(float, wcs.world_to_pixel(points[closest]))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    read(p.parse_args().directory)
