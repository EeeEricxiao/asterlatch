"""Exercise the actual CLI, independent FITS interoperability and metadata isolation."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from . import acquire, native, plan, scoring, sky, study

PIXELS = np.array([[0, 0], [2047, 2047], [1000.875, 1842.3], [1023.5, 1023.5]])


def require(condition, msg):
    if not condition:
        raise AssertionError(msg)


def execute(binary, table, *args, expect=0):
    cmd = [binary, "solve", "--catalog", table, *args]
    r = subprocess.run(cmd, capture_output=True, timeout=180)
    require(r.returncode == expect, f"CLI returned {r.returncode}: {r.stderr[:200]}")
    return [json.loads(row) for row in r.stdout.splitlines()]


def chart(plate, xy):
    return sky.direction(plate.all_pix2world(xy, 0))


def close(a, b):
    worst = sky.separation(a, b).max(initial=0.0)
    require(worst < 1e-6, f"export mismatch {worst} arcsec")
    return worst


def compare_files(output, row, source, native_report):
    require(
        json.loads((output / "summary.json").read_text(encoding="ascii")) == row,
        "different summary",
    )
    grid = scoring.GRID
    expected = scoring.world(native_report, grid)
    with fits.open(output / "science.fits", memmap=False, checksum=True) as hdus:
        hdus.verify("exception")
        require(len(hdus) == 1, "wrong output HDU count")
        im = hdus[0]
        require(im.verify_checksum() == 1 and im.verify_datasum() == 1, "bad output checksums")
        require("CAMERA" not in im.header and "CCD" not in im.header, "metadata copied")
        np.testing.assert_array_equal(
            im.data.astype("<f4").view("<u4"), source.pixels.view(np.uint32)
        )
        mapping = WCS(im.header, fix=False)
        errors = [close(chart(mapping, grid), expected)]
        for name, dx in (("input", 44), ("science", 0)):
            raw = (output / f"{name}.hdr").read_text(encoding="ascii")
            hdr = fits.Header.fromstring(raw, sep="\n")
            errors.append(close(chart(WCS(hdr, fix=False), grid + [dx, 0]), expected))
        for file, key in [("ties", "ties"), ("sources", "faint_count")]:
            with (output / f"{file}.csv").open(encoding="ascii", newline="") as stream:
                entries = list(csv.DictReader(stream))
            require(len(entries) == row[key], "bad CSV count")
            if not entries:
                continue
            if file == "ties":
                require(
                    sum(int(t["inlier"]) for t in entries) == row["inliers"], "bad inlier count"
                )
                require(all(int(t["hip"]) % 5 != 4 for t in entries), "reserved star in ties")
            tag = "measured_" if file == "ties" else ""
            positions = np.asarray([[float(t["x"]), float(t["y"])] for t in entries])
            angles = np.asarray(
                [[float(t[tag + "ra_deg"]), float(t[tag + "dec_deg"])] for t in entries]
            )
            errors.append(close(chart(mapping, positions), sky.direction(angles)))
    return max(errors)


def equivalent(ref, other):
    for k in (
        "center_deg",
        "template",
        "logit_margin",
        "inliers",
        "cells",
        "fit_p50_px",
        "fit_p95_px",
        "ties",
    ):
        require(ref[k] == other[k], "misleading metadata or input order changed " + k)


def isolated(binary, table, data, folder, solver):
    frame = acquire.frames("validation")[0]
    source = acquire.check(data, frame, acquire.receipts("validation")[0])
    coord = solver.solve(source.pixels)
    queries = sky.angles(scoring.world(coord, PIXELS))
    flags = []
    for p, q in zip(PIXELS, queries, strict=True):
        flags.extend(["--pixel", *map(str, p), "--radec", *map(str, q)])
    anti = sky.angles(-scoring.world(coord, PIXELS[-1]))
    flags.extend(["--radec", *map(str, anti)])
    name = acquire.path(data, frame)
    output = folder / "solve results"
    (row,) = execute(
        binary, table, name, "--out", output, "--fits", "--sources", "--require-checksum", *flags
    )
    require(row["checked"] and row["format"] == "ffi", "wrong FITS status")
    np.testing.assert_allclose(row["pixel_to_deg"], queries, atol=1e-9, rtol=0)
    np.testing.assert_allclose(row["deg_to_pixel"][:-1], PIXELS, atol=1e-7, rtol=0)
    require(row["deg_to_pixel"][-1] is None, "direction behind detector")
    worst = compare_files(output, row, source, coord)
    marker = (output / "summary.json").read_bytes()
    execute(binary, table, name, "--out", output, expect=2)
    require((output / "summary.json").read_bytes() == marker, "overwritten output")

    # Vary dimensions, filename, detector tags, pointing, time and WCS.
    h = fits.PrimaryHDU(data=source.pixels.copy())
    for k, v in {
        "CCD": 4,
        "CAMERA": 3,
        "CRVAL1": 17.5,
        "CRVAL2": -88.0,
        "RA_OBJ": 179.0,
        "DATE-OBS": "2001-01-01",
        "CTYPE1": "misleading",
        "BZERO": 0,
        "BSCALE": 1,
    }.items():
        h.header[k] = v
    false = folder / "s0026-3-4 false header.fits"
    h.writeto(false, checksum=True)
    invalid = folder / "invalid.fits"
    bad = bytearray(false.read_bytes())
    bad[-4000] ^= 8
    invalid.write_bytes(bad)
    truncated = folder / "partial"
    truncated.write_bytes(bad[:1304])
    batch = folder / "group"
    batch_rows = execute(
        binary, table, "--out", batch, invalid, false, truncated, output / "science.fits", expect=1
    )
    require(
        [r["status"] for r in batch_rows] == ["failed", "ok", "failed", "ok"], "mixed batch failure"
    )
    for i in [1, 3]:
        equivalent(row, batch_rows[i])
        require(batch_rows[i]["checked"], "missing checksum")
        require((batch / f"{i + 1:04d}" / "summary.json").exists(), "missing batch output")
    require(not (batch / "0001").exists() and not (batch / "0003").exists(), "wrote rejected input")
    raw = folder / "plain"
    source.pixels.astype("<f4").tofile(raw)
    (plain,) = execute(binary, table, raw, "--raw-f32")
    equivalent(row, plain)
    require(not plain["checked"], "raw array cannot be checked")
    # Explicit independent noise and invalid-data controls.
    rng = np.random.default_rng(706)
    for i, a in enumerate(
        [
            np.full_like(source.pixels, 212.0),
            rng.normal(200.0, 25.0, source.pixels.shape),
            rng.uniform(90.0, 4500.0, source.pixels.shape),
        ]
    ):
        a = a.astype("<f4")
        for method in study.CONTROLS:
            require(not solver.solve(a, method).ok, f"accepted control {i} with {method}")
    a[15, 15] = np.nan
    a.tofile(raw)
    execute(binary, table, raw, "--raw-f32", expect=1)
    print("CLI, FITS checksums, pixel bits, false metadata, inverse, mixed batch and controls OK")
    print("largest export difference", float(worst), "arcsec, faint count", row["faint_count"])


def batch(binary, table, data, role):
    if role == "test":
        from . import freeze

        freeze.verify()
        freeze.auxiliary(table)
    prior = plan.RECORDS / f"plates-{role}.csv"
    records = [
        r for r in plan.read_csv(prior.read_bytes(), study.FIELDS) if r["method"] == "hybrid"
    ]
    files = acquire.frames(role)
    expect = int(any(r["status"] != "ok" for r in records))
    rows = execute(
        binary, table, "--require-checksum", *(acquire.path(data, f) for f in files), expect=expect
    )
    solved = 0
    for i, (row, record, frame) in enumerate(zip(rows, records, files, strict=True), 1):
        require(row["input"] == i and record["frame"] == frame.name, "mismatched input order")
        good = record["status"] == "ok"
        require((row["status"] == "ok") == good, frame.name + " different decision")
        if good:
            solved += 1
            require(row["checked"] and row["format"] == "ffi", "input not verified")
            for key in ("template", "ties", "inliers", "cells", "anchors", "probes"):
                require(row[key] == int(record[key]), frame.name + " different " + key)
            np.testing.assert_allclose(
                row["center_deg"], [float(record[k]) for k in ("ra", "dec")], atol=1e-8, rtol=0
            )
    print(role, solved, "solved,", len(rows), "CLI/ABI decisions agree")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("table", type=Path)
    p.add_argument("--batch", nargs="+", choices=plan.SPLITS, default=[])
    args = p.parse_args()
    binary = args.binary.resolve(strict=True)
    with native.Index(args.table.read_bytes()) as s, tempfile.TemporaryDirectory() as td:
        isolated(binary, args.table, args.data, Path(td), s)
    for role in args.batch:
        batch(binary, args.table, args.data, role)


if __name__ == "__main__":
    main()
