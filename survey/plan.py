"""Select dates from public MAST keys without reading any photometry or coordinates."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from xml.etree import ElementTree

RECORDS = Path(__file__).resolve().parent / "records"
DATES = RECORDS / "dates.csv"
BUCKET = "https://stpubdata.s3.us-east-1.amazonaws.com/"
PREFIX = "tess/public/ffi/"
FIELDS = ("sector", "split", "days", "position", "cadences", "stamp", "config")
SPLITS = ("train", "validation", "test")
UA = "AsterLatch-Research/0.1 (public TESS FFI study)"


def digest(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def store(path: Path, payload: bytes):
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"existing file differs {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(payload)


def table(rows, fields):
    out = io.StringIO(newline="")
    w = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return out.getvalue().encode("ascii")


def read_csv(raw: bytes, fields):
    rows = list(csv.DictReader(io.StringIO(raw.decode("ascii"), newline="")))
    if table(rows, fields) != raw:
        raise ValueError("noncanonical CSV")
    return rows


def get(path, limit, *, last=None):
    """Read one bounded public HTTPS object. Never accept a full file for a range."""
    if not path.startswith(("?list-type=2&", PREFIX)):
        raise ValueError("unexpected source")
    headers = {"User-Agent": UA, "Accept-Encoding": "identity"}
    expected = 200
    if last is not None:
        headers["Range"] = f"bytes=0-{last}"
        expected = 206
        if last + 1 > limit or last < 0:
            raise ValueError("invalid range")
    for i in range(5):
        try:
            with urlopen(Request(BUCKET + path, headers=headers), timeout=90) as r:
                if r.status != expected or r.geturl() != BUCKET + path:
                    raise ValueError("unexpected HTTP response")
                if last is not None:
                    received = r.headers.get("Content-Range", "")
                    m = re.fullmatch(r"bytes 0-(\d+)/(\d+)", received)
                    if not m or int(m[1]) != last or int(m[2]) <= last:
                        raise ValueError("wrong FITS extent")
                n = int(r.headers.get("Content-Length", "0"))
                if n < 0 or n > limit:
                    raise ValueError("response too large")
                data = r.read(limit + 1)
                if not 0 < len(data) <= limit:
                    raise ValueError("empty or oversized response")
                if (last is not None and len(data) != last + 1) or (n and len(data) != n):
                    raise OSError("incomplete download")
                return data
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            if i == 4 or isinstance(exc, HTTPError) and exc.code in {400, 401, 403, 404}:
                raise
            time.sleep(2**i)
    raise AssertionError("unreachable")


def listing(prefix, *, folders):
    params = {"list-type": "2", "prefix": prefix}
    if folders:
        params["delimiter"] = "/"
    raw = get("?" + urlencode(params), 1_500_000)
    root = ElementTree.fromstring(raw)
    if root.findtext("{*}IsTruncated") != "false" or root.findtext("{*}Prefix") != prefix:
        raise ValueError("unexpected listing")
    where = "./{*}CommonPrefixes/{*}Prefix" if folders else "./{*}Contents/{*}Key"
    names = [n.text for n in root.findall(where)]
    if not names or names != sorted(set(names)) or any(not n.startswith(prefix) for n in names):
        raise ValueError("missing or misordered keys")
    return names


def split(sector):
    if not 1 <= sector <= 26:
        raise ValueError("not a prime mission sector")
    if sector > 13:
        return "test"
    return "validation" if sector in (4, 7, 11) else "train"


def sector_path(sector):
    return f"{PREFIX}s{sector:04d}/"


def choose(sector, days, files):
    ordered = sorted(days)
    pos = len(ordered) // 4
    key = ordered[pos]
    if not re.fullmatch(sector_path(sector) + r"\d{4}/\d{3}/", key):
        raise ValueError("wrong calendar key")
    date = "".join(key.split("/")[-3:-1])
    expr = re.compile(key + rf"1-1/tess({date}\d{{6}})-s{sector:04d}-1-1-(\d{{4}})-s_ffic\.fits")
    found = [m.groups() for f in files if (m := expr.fullmatch(f))]
    if not found or len(set(found)) != len(found):
        raise ValueError("missing or duplicate calibrated images")

    def rank(item):
        stamp, config = item
        instant = datetime.strptime(stamp, "%Y%j%H%M%S")
        noon = instant.replace(hour=12, minute=0, second=0)
        return abs((instant - noon).total_seconds()), stamp, config

    stamp, config = min(found, key=rank)
    return dict(
        zip(FIELDS, (sector, split(sector), len(days), pos, len(found), stamp, config), strict=True)
    )


def select(sector):
    days = [d for y in listing(sector_path(sector), folders=True) for d in listing(y, folders=True)]
    row = choose(sector, days, listing(sorted(days)[len(days) // 4] + "1-1/", folders=False))
    print(sector, row["stamp"], row["split"], flush=True)
    return row


@dataclass(frozen=True)
class Frame:
    sector: int
    camera: int
    ccd: int
    stamp: str
    config: str

    def __post_init__(self):
        split(self.sector)
        if self.camera not in range(1, 5) or self.ccd not in range(1, 5):
            raise ValueError("bad sensor")
        if not re.fullmatch(r"[0-9]{13}", self.stamp) or not re.fullmatch(r"[0-9]{4}", self.config):
            raise ValueError("invalid source key")
        dt = datetime.strptime(self.stamp, "%Y%j%H%M%S")
        if dt.strftime("%Y%j%H%M%S") != self.stamp or not 2018 <= dt.year <= 2020:
            raise ValueError("bad timestamp")

    @property
    def name(self):
        return f"s{self.sector:04d}-{self.camera}-{self.ccd}"

    @property
    def key(self):
        s = self.stamp
        path = sector_path(self.sector) + f"{s[:4]}/{s[4:7]}/{self.camera}-{self.ccd}/"
        return path + f"tess{s}-{self.name}-{self.config}-s_ffic.fits"

    @property
    def sensor(self):
        return 4 * (self.camera - 1) + self.ccd - 1


def plan(raw=None):
    rows = read_csv(DATES.read_bytes() if raw is None else raw, FIELDS)
    result = []
    for sector, r in zip(range(1, 27), rows, strict=True):
        if (
            int(r["sector"]) != sector
            or split(sector) != r["split"]
            or int(r["days"]) // 4 != int(r["position"])
            or min(int(r["cadences"]), int(r["days"])) < 1
        ):
            raise ValueError("invalid acquisition plan")
        for camera in range(1, 5):
            for ccd in range(1, 5):
                result.append(Frame(sector, camera, ccd, r["stamp"], r["config"]))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, help="optionally materialize a fresh plan")
    args = p.parse_args()
    with ThreadPoolExecutor(3) as workers:
        data = table(workers.map(select, range(1, 27)), FIELDS)
    frames = plan(data)
    if args.output:
        store(args.output, data)
    elif data != DATES.read_bytes():
        raise ValueError("different public file selection")
    print(len(frames), "files", digest(data))


if __name__ == "__main__":
    main()
