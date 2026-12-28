"""Pack a real metadata-free science plane using only public, pinned input bytes."""

from __future__ import annotations

import argparse
import array
import csv
import gzip
from pathlib import Path

from survey import plan

SAMPLE = "s0007-2-3"
CHECKSUM = "b2dfe8399e3e1cfdbf6ce9e62fdbe4f64e6f4c9a74f0d3c9022c6945c46ac527"
PREFIX_BYTES = 17775360
PIXEL_BYTES = 2048 * 2048 * 4


def receipt():
    with (plan.RECORDS / "validation-sources.csv").open(encoding="ascii", newline="") as f:
        return next(r for r in csv.DictReader(f) if r["name"] == SAMPLE)


def get(path, download=False):
    r = receipt()
    if path.is_file():
        if path.stat().st_size != PREFIX_BYTES:
            raise ValueError("unexpected example prefix size")
        buf = path.read_bytes()
    elif download:
        f = next(f for f in plan.plan() if f.name == SAMPLE)
        buf = plan.get(f.key, PREFIX_BYTES, last=PREFIX_BYTES - 1)
    else:
        raise FileNotFoundError(path)
    if plan.digest(buf) != r["sha256"]:
        raise ValueError("example is not the selected public exposure")
    plan.store(path, buf)
    return buf


def unpack(data):
    # The exact source receipt fixes a 20,160-byte FITS header pair.
    offset = 20160 + 44 * 4
    xs = array.array("I")
    for y in range(2048):
        start = offset + y * 2136 * 4
        xs.frombytes(data[start : start + 8192])
    if xs.itemsize != 4:
        raise RuntimeError("expected 32-bit words")
    xs.byteswap()
    raw = xs.tobytes()
    if len(raw) != PIXEL_BYTES or plan.digest(raw) != receipt()["pixel_sha256"]:
        raise ValueError("wrong science plane")
    return raw


def packed(raw):
    # Byte planes preserve every IEEE bit, including the sign of zero.
    planes = b"".join(raw[k::4] for k in range(4))
    return gzip.compress(planes, compresslevel=6, mtime=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prefix", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--raw", type=Path, help="also save the exact little-endian .f32 sample")
    args = p.parse_args()
    raw = unpack(get(args.prefix, args.download))
    if args.raw:
        plan.store(args.raw, raw)
    zipdata = packed(raw)
    plan.store(args.output, zipdata)
    print(SAMPLE, len(raw), plan.digest(raw))
    print("pack", len(zipdata), plan.digest(zipdata))


if __name__ == "__main__":
    main()
