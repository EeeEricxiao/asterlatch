"""Build the separate CC BY-SA star table from pinned HYG v4.1 source rows."""

from __future__ import annotations

import argparse
import csv
import io
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

from . import plan, sky

VERSION = "c7f7f883fe678cc7680169a50ccd7dcc49b060ce"
NAME = "hygdata_v41.csv"
URL = f"https://raw.githubusercontent.com/astronexus/HYG-Database/{VERSION}/hyg/CURRENT/{NAME}"
SHA = "d9f69fd86bbf90a4e4d52b4c5c53eacfa6dfc0bfdef85bfd94f095e0bebe4ebd"
SIZE = 33932548
FIELDS = ("hip", "rarad", "decrad", "pmrarad", "pmdecrad", "mag", "ci")
MAGIC = b"ALSTARS1"
SCALE = 1 << 30
ROW = np.dtype([("id", "<u4"), ("direction", "<i4", (3,)), ("magnitude", "<i2")])


def get(root, fetch=False):
    source = root / NAME
    exists = source.is_file()
    if exists:
        if source.stat().st_size != SIZE:
            raise ValueError("bad source length")
        raw = source.read_bytes()
    elif fetch:
        with urlopen(Request(URL, headers={"User-Agent": plan.UA}), timeout=120) as stream:
            if stream.geturl() != URL or stream.status != 200:
                raise ValueError("unexpected star table response")
            raw = stream.read(SIZE + 1)
    else:
        raise FileNotFoundError(source)
    if len(raw) != SIZE or plan.digest(raw) != SHA:
        raise ValueError("different HYG source")
    if not exists:
        plan.store(source, raw)
    return raw


@dataclass(frozen=True)
class Catalog:
    hip: np.ndarray
    xyz: np.ndarray
    mag: np.ndarray

    def __len__(self):
        return len(self.hip)

    def subset(self, mask):
        return Catalog(self.hip[mask], self.xyz[mask], self.mag[mask])

    def fitting(self):
        return self.subset(self.hip % 5 != 4)

    def reserved(self):
        return self.subset(self.hip % 5 == 4)


def propagate(ra, dec, pm_east, pm_north, years=19.5):
    c = np.cos(dec)
    direction = np.column_stack([c * np.cos(ra), c * np.sin(ra), np.sin(dec)])
    east = np.column_stack([-np.sin(ra), np.cos(ra), np.zeros_like(ra)])
    north = np.cross(direction, east)
    return sky.unit(direction + years * (pm_east[:, None] * east + pm_north[:, None] * north))


def read(raw):
    rows = csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""))
    a = np.array([[float(row[name] or "nan") for name in FIELDS] for row in rows if row["hip"]])
    if a.ndim != 2 or not np.isfinite(a[:, :-1]).all() or np.isinf(a[:, -1]).any():
        raise ValueError("invalid HYG measurements")
    ids, ra, dec, pe, pn, v, color = a.T
    if (
        (ids < 1).any()
        or (ids > 200000).any()
        or len(np.unique(ids)) != len(ids)
        or (ids != np.floor(ids)).any()
    ):
        raise ValueError("invalid HIP ids")
    if (np.abs(dec) > np.pi / 2).any() or (ra < 0.0).any() or (ra >= 2 * np.pi).any():
        raise ValueError("invalid sky angles")
    mag = v - 0.8 * np.nan_to_num(color, nan=0.6)
    if (np.abs(mag) > 25).any():
        raise ValueError("invalid proxy magnitude")
    return Catalog(ids.astype(np.uint32), propagate(ra, dec, pe, pn), mag)


def pack(cat):
    """Use increasing millimagnitude then HIP so brightness windows are contiguous."""
    if not 1 <= len(cat) <= 125000 or (cat.hip % 5 == 4).any():
        raise ValueError("invalid fitting table or reserved HIP")
    rows = np.zeros(len(cat), dtype=ROW)
    rows["id"] = cat.hip
    rows["direction"] = np.rint(cat.xyz * SCALE).astype(np.int32)
    rows["magnitude"] = np.rint(cat.mag * 1000).astype(np.int16)
    order = np.lexsort((rows["id"], rows["magnitude"]))
    body = MAGIC + struct.pack("<I", len(cat)) + rows[order].tobytes()
    return body + struct.pack("<I", zlib.crc32(body))


def unpack(raw):
    if len(raw) < 16 or raw[:8] != MAGIC:
        raise ValueError("invalid catalog header")
    n = struct.unpack_from("<I", raw, 8)[0]
    if not 1 <= n <= 125000 or len(raw) != 16 + n * ROW.itemsize:
        raise ValueError("invalid catalog length")
    if zlib.crc32(raw[:-4]) != struct.unpack_from("<I", raw, len(raw) - 4)[0]:
        raise ValueError("catalog CRC mismatch")
    rows = np.frombuffer(raw, ROW, count=n, offset=12)
    xyz = rows["direction"].astype(np.float64) / SCALE
    if np.max(np.abs(np.linalg.norm(xyz, axis=1) - 1)) > 1.0e-8:
        raise ValueError("invalid direction")
    hip = rows["id"]
    if np.any((hip % 5 == 4) | (hip < 1) | (hip > 200000)) or len(np.unique(hip)) != n:
        raise ValueError("invalid or reserved HIP")
    mag = rows["magnitude"].astype(np.float64) / 1000
    if (
        (np.abs(mag) > 25).any()
        or (np.diff(mag) < 0).any()
        or ((np.diff(mag) == 0) & (hip[1:] < hip[:-1])).any()
    ):
        raise ValueError("bad magnitude or row order")
    return Catalog(hip, sky.unit(xyz), mag)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    cat = read(get(args.cache, args.download))
    raw = pack(cat.fitting())
    public = unpack(raw)
    if (len(public), len(cat.reserved())) != (94364, 23587):
        raise ValueError("unexpected partition")
    plan.store(args.output, raw)
    print(
        len(public),
        "fitting stars",
        len(cat.reserved()),
        "held back",
        len(raw),
        "bytes",
        plan.digest(raw),
    )


if __name__ == "__main__":
    main()
