"""Obtain the 16 early-mission TESS pixel response models and extract their phase grids."""

from __future__ import annotations

import argparse
import io
import time
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from scipy.io import loadmat

from .plan import BUCKET, RECORDS, UA, digest, read_csv, store

ROWS = (1, 513, 1025, 1536, 2048)
COLS = (45, 557, 1069, 1580, 2092)
SOURCES = RECORDS / "calibration.csv"
FIELDS = ("file", "bytes", "sha256")
PREFIX = BUCKET + "tess/public/models/"


def filename(sensor):
    if sensor not in range(16):
        raise ValueError("invalid sensor")
    date = 2018243163600 + int(sensor >= 7)
    return f"tess{date}-00072_035-{sensor // 4 + 1}-{sensor % 4 + 1}-characterized-prf.mat"


def stamps(grid):
    """Phase (j,i) corresponds to center shift ((4-i)/9,(4-j)/9) in pixel units."""
    if grid.shape != (117, 117):
        raise ValueError("invalid calibration grid")
    return grid.reshape(13, 9, 13, 9).transpose(1, 3, 0, 2)


def unpack(nodes):
    """Record order is not spatial order. Use the FITS row and column labels."""
    seen = set()
    result = np.empty((5, 5, 9, 9, 13, 13), dtype=np.float32)
    for item in nodes:
        j = ROWS.index(item["ccdRow"])
        i = COLS.index(item["ccdColumn"])
        if (j, i) in seen:
            raise ValueError("duplicate calibration node")
        seen.add((j, i))
        if (
            item["widthPixels"] != 13
            or item["samplesPerPixel"] != 9
            or np.any(item["gapIndicators"])
        ):
            raise ValueError("unexpected sampling or gaps")
        expected = np.arange(-58, 59) / 9
        for key in ("prfRow", "prfColumn"):
            if item[key].shape != (117,) or not np.allclose(item[key], expected, rtol=0, atol=1e-8):
                raise ValueError("unexpected phase axis")
        a = stamps(item["values"])
        total = a.sum(axis=(2, 3), keepdims=True)
        if not np.isfinite(a).all() or a.min() < 0 or np.max(np.abs(total - 1)) > 0.005:
            raise ValueError("invalid pixel response")
        # A few nodes have truncated outer wings. Restore unit integral per phase.
        result[j, i] = a / total
    if len(seen) != 25:
        raise ValueError("missing calibration node")
    return result


def receipts():
    rows = read_csv(SOURCES.read_bytes(), FIELDS)
    if [r["file"] for r in rows] != [filename(s) for s in range(16)]:
        raise ValueError("invalid calibration list")
    return rows


def download(url, size):
    for attempt in range(4):
        try:
            with urlopen(Request(url, headers={"User-Agent": UA}), timeout=75) as response:
                if response.status != 200 or response.geturl() != url:
                    raise ValueError("unexpected calibration response")
                data = response.read(size + 1)
                if len(data) != size:
                    raise OSError("wrong response length")
                return data
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** (attempt + 1))
    raise AssertionError("unreachable")


def load(root, row, fetch=False):
    size = int(row["bytes"])
    if not 5_000_000 < size < 5_500_000:
        raise ValueError("wrong model size")
    path = root / row["file"]
    exists = path.is_file()
    if exists:
        if path.stat().st_size != size:
            raise ValueError("bad cached calibration length")
        data = path.read_bytes()
    elif fetch:
        data = download(PREFIX + path.name, size)
    else:
        raise FileNotFoundError(path)
    if digest(data) != row["sha256"]:
        raise ValueError(f"unexpected bytes for {path.name}")
    values = unpack(
        loadmat(io.BytesIO(data), simplify_cells=True, variable_names=["prfStruct"])["prfStruct"]
    )
    if not exists:
        store(path, data)
    return values


def bank(root):
    return np.stack([load(root, row) for row in receipts()])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("download", "verify"))
    p.add_argument("root", type=Path)
    args = p.parse_args()
    for row in receipts():
        grid = load(args.root, row, args.action == "download")
        print(row["file"], digest(grid.astype("<f4", copy=False).tobytes()), flush=True)
    print("400 nodes, 32400 normalized patches")


if __name__ == "__main__":
    main()
