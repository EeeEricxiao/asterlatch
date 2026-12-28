"""Fetch the small Gaia DR3 panels used only to assess faint object positions."""

from __future__ import annotations

import argparse
import csv
import io
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np

from . import acquire, catalog, corner, plan, sky

LIMIT = 100000
PAGE_BYTES = 16000000
PAGES = 5
BYTES = PAGES * PAGE_BYTES
FIELDS = ("frame", "quadrant", "ra", "dec", "sources", "bytes", "raw_sha256", "canonical_sha256")
VALIDATION = ((4, 0), (7, 6), (11, 11), (4, 13))


@dataclass(frozen=True)
class Cone:
    frame: plan.Frame
    ra: str
    dec: str

    @property
    def quadrant(self):
        return (self.frame.camera - 1) ^ (self.frame.ccd - 1)

    @property
    def query(self):
        return (
            "SELECT TOP 100000 source_id,ra,dec,ref_epoch,pmra,pmdec,phot_rp_mean_mag "
            "FROM gaiadr3.gaia_source "
            f"WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{self.ra},{self.dec},3.0)) "
            "AND phot_rp_mean_mag BETWEEN 9 AND 13.5 AND pmra IS NOT NULL "
            "AND pmdec IS NOT NULL ORDER BY source_id"
        )

    @property
    def center(self):
        return sky.direction([float(self.ra), float(self.dec)])


def origins(q):
    if q not in range(4):
        raise ValueError("bad quadrant")
    return (q % 2) * 1536, (q // 2) * 1536


def frames(role):
    if role not in ("validation", "test"):
        raise ValueError("not a Gaia split")
    keys = VALIDATION if role == "validation" else [(14 + (7 * s + 3) % 13, s) for s in range(16)]
    by_key = {(f.sector, f.sensor): f for f in acquire.frames(role)}
    return [by_key[k] for k in keys]


def select(source):
    f = source.frame
    q = (f.camera - 1) ^ (f.ccd - 1)
    p = np.array(origins(q)) + 255.5
    ra, dec = sky.angles(sky.Reference(source.metadata).at(p))
    return Cone(f, f"{ra:.3f}", f"{dec:.3f}")


def year(stamp):
    t = datetime.strptime(stamp, "%Y%j%H%M%S")
    a = datetime(t.year, 1, 1)
    return t.year + (t - a) / (datetime(t.year + 1, 1, 1) - a)


def page(query):
    params = urlencode(
        {
            "REQUEST": "doQuery",
            "LANG": "ADQL",
            "FORMAT": "csv",
            "QUERY": query,
            "MAXREC": str(LIMIT),
        }
    )
    url = corner.SERVICE + "?" + params
    for i in range(3):
        try:
            with urlopen(
                Request(url, headers={"User-Agent": plan.UA, "Accept-Encoding": "identity"}),
                timeout=100,
            ) as response:
                if response.status != 200 or response.geturl() != url:
                    raise ValueError("unexpected Gaia query result")
                return response.read(PAGE_BYTES + 1)
        except OSError:
            if i == 2:
                raise
            time.sleep(5 * (i + 1))
    raise AssertionError("unreachable")


def get(cone):
    """Read through a full TOP page by ID without changing the sky or magnitude cut."""
    merged = bytearray()
    last = 0
    heading = None
    for i in range(PAGES):
        query = cone.query
        if i:
            query = query.replace(" ORDER BY", f" AND source_id > {last} ORDER BY")
        raw = page(query)
        if not 0 < len(raw) <= PAGE_BYTES:
            raise ValueError("missing or oversized Gaia page")
        lines = raw.splitlines(keepends=True)
        if not i:
            heading = lines[0]
            merged.extend(heading)
        if lines[0] != heading or len(lines) > LIMIT + 1:
            raise ValueError("invalid Gaia page")
        merged.extend(b"".join(lines[1:]))
        if len(lines) < LIMIT + 1:
            return bytes(merged)
        new = int(lines[-1].split(b",", 1)[0])
        if new <= last or not raw.endswith(b"\n"):
            raise ValueError("non-increasing or incomplete Gaia page")
        last = new
    raise ValueError("too many Gaia pages")


def parse(blob, cone):
    if not 0 < len(blob) <= BYTES:
        raise ValueError("invalid Gaia table length")
    rows = list(csv.DictReader(io.StringIO(blob.decode("ascii"), newline="")))
    if not 0 < len(rows) < PAGES * LIMIT:
        raise ValueError("empty or truncated Gaia selection")
    ids = [int(r["source_id"]) for r in rows]
    if ids != sorted(set(ids)):
        raise ValueError("reordered Gaia records")
    fields = ("ra", "dec", "ref_epoch", "pmra", "pmdec", "phot_rp_mean_mag")
    a = np.array([[float(r[k]) for k in fields] for r in rows], dtype="<f8")
    ra, dec, epoch, px, py, mag = a.T
    if not np.isfinite(a).all() or not np.all(epoch == 2016.0) or np.any((mag < 9) | (mag > 13.5)):
        raise ValueError("invalid source or magnitude")
    if np.max(sky.separation(sky.direction(a[:, :2]), cone.center)) > 10800.01:
        raise ValueError("source outside requested cone")
    body = np.asarray(ids, dtype="<u8").tobytes() + a.tobytes()
    vals = (
        cone.frame.name,
        cone.quadrant,
        cone.ra,
        cone.dec,
        len(ids),
        len(blob),
        plan.digest(blob),
        plan.digest(body),
    )
    record = {key: str(v) for key, v in zip(FIELDS, vals, strict=True)}
    pm = 1 / (sky.ARCSEC * 1000.0)
    years = year(cone.frame.stamp) - 2016.0
    directions = catalog.propagate(np.deg2rad(ra), np.deg2rad(dec), px * pm, py * pm, years)
    return directions, record


def receipt(role):
    if role not in ("validation", "test"):
        raise ValueError("bad split")
    return plan.RECORDS / f"gaia-{role}.csv"


def load(root, cone, expected, download=False):
    path = root / "gaia" / (cone.frame.name + ".csv")
    exists = path.is_file()
    if exists:
        if path.stat().st_size > BYTES:
            raise ValueError("unexpected file length")
        blob = path.read_bytes()
    elif download:
        blob = get(cone)
    else:
        raise FileNotFoundError(path)
    directions, record = parse(blob, cone)
    if expected is not None:
        for key in FIELDS:
            if key not in ("bytes", "raw_sha256") and record[key] != expected[key]:
                raise ValueError(f"different {key} in {path.name}")
    if not exists:
        plan.store(path, blob)
    return directions, record


def prepare(action, root, role):
    if role == "test":
        from . import freeze

        freeze.verify()
    source = receipt(role)
    if action == "record" and source.exists():
        raise ValueError("already recorded, use download or verify")
    chosen = frames(role)
    records = (
        [None] * len(chosen) if action == "record" else plan.read_csv(source.read_bytes(), FIELDS)
    )
    im_receipts = {r["name"]: r for r in acquire.receipts(role)}
    got = []
    for f, row in zip(chosen, records, strict=True):
        cone = select(acquire.check(root, f, im_receipts[f.name]))
        _, obs = load(root, cone, row, action != "verify")
        got.append(obs)
        print(f.name, cone.quadrant, obs["sources"], obs["canonical_sha256"][:16], flush=True)
    if action == "record":
        plan.store(root / source.name, plan.table(got, FIELDS))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("record", "download", "verify"))
    p.add_argument("data", type=Path)
    p.add_argument("role", choices=("validation", "test"))
    args = p.parse_args()
    prepare(args.action, args.data, args.role)


if __name__ == "__main__":
    main()
