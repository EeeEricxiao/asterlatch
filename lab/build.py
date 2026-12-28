"""Build a single-file offline edition and an equivalent split-asset Pages site."""

from __future__ import annotations

import argparse
import array
import base64
import csv
import gzip
import html
import json
import math
import struct
import sys
from pathlib import Path

from survey import plan

from . import assets

LAB = Path(__file__).resolve().parent
NAMES = {"module": "plate.wasm", "catalog": "stars.acat", "example": "science.alz"}


def source(name):
    return (LAB / name).read_text(encoding="utf8").strip()


def verify_wasm(raw):
    if not raw.startswith(b"\x00asm\x01\x00\x00\x00") or len(raw) > 2_000_000:
        raise ValueError("invalid worker module")
    markers = [b"/home/", b"/Users/", b"/runner/", b"\\Users\\", b"\\_work\\"]
    if len(LAB.parent.parts) > 1:
        markers.extend([str(LAB.parent).encode(), LAB.parent.as_posix().encode()])
    if any(key in raw for key in markers):
        raise ValueError("build path in worker diagnostics, rebuild with python -m lab.compile")


def pack(wasm, catalog, sample):
    values = {
        "module": wasm.read_bytes(),
        "catalog": catalog.read_bytes(),
        "example": sample.read_bytes(),
    }
    verify_wasm(values["module"])
    if plan.digest(values["catalog"]) != assets.CHECKSUM:
        raise ValueError("unexpected catalog")
    if len(values["example"]) > assets.PIXEL_BYTES:
        raise ValueError("oversized sample")
    p = gzip.decompress(values["example"])
    if len(p) != assets.PIXEL_BYTES:
        raise ValueError("wrong byte planes")
    n = len(p) // 4
    raw = bytearray(len(p))
    for j in range(4):
        raw[j::4] = p[j * n : (j + 1) * n]
    if plan.digest(raw) != assets.receipt()["pixel_sha256"]:
        raise ValueError("example pixels differ")
    return values, thumbnail(raw)


def thumbnail(raw):
    """8x8 maximum projection for the loading screen, never a solver input."""
    if len(raw) != assets.PIXEL_BYTES:
        raise ValueError("wrong thumbnail source")
    pixels = array.array("f")
    pixels.frombytes(raw)
    if sys.byteorder != "little":
        pixels.byteswap()
    background = sorted(x for x in pixels[::251] if math.isfinite(x))
    median = background[len(background) // 2] if background else 0.0
    levels = bytearray(256 * 256)
    for j in range(256):
        rows = [pixels[s : s + 2048] for s in range(j * 16384, (j + 1) * 16384, 2048)]
        for i in range(256):
            peak = max(
                (x for row in rows for x in row[i * 8 : i * 8 + 8] if math.isfinite(x)),
                default=median,
            )
            levels[(255 - j) * 256 + i] = min(
                255, round(64 * math.asinh(max(0, peak - median) / 4500))
            )
    return bytes(levels)


def evidence():
    with (plan.RECORDS / "plates-test.csv").open(encoding="ascii", newline="") as f:
        raw = list(csv.DictReader(f))
    methods = ["hybrid", "neural", "fixed", "log", "moment", "geometric", "pooled"]
    data = []
    for name in methods:
        rows = [r for r in raw if r["method"] == name]
        if len(rows) != 208:
            raise ValueError(f"incomplete plate table for {name}")
        block = []
        for i, r in enumerate(rows):
            if (int(r["sector"]), int(r["sensor"])) != (14 + i // 16, i % 16):
                raise ValueError("unexpected panel ordering")
            fields = [
                "grid_p95",
                "all_point_p50",
                "center",
                "grid_max",
                "reserved",
                "pass",
                "quality",
            ]
            block.append([float(r[k]) if r[k] else None for k in fields])
        data.append(block)
    return json.dumps(data, separators=(",", ":"), allow_nan=False)


def atlas():
    """Pack centi-arcseconds and independent, aggregate-only cross-checks."""

    def rows(name):
        with (plan.RECORDS / f"{name}.csv").open("r", encoding="ascii", newline="") as f:
            return list(csv.DictReader(f))

    data = bytearray()
    plates = [r for r in rows("plates-test") if r["method"] == "hybrid"]
    squares = {r["frame"]: r for r in rows("gaia-extremes")}
    cases = {
        (r["frame"], r["region"], r["map"]): r for r in rows("extremes") if r["locator"] == "faint"
    }
    checks = {}
    for i, (r, t) in enumerate(zip(rows("atlas"), plates, strict=True)):
        name = r.pop("frame")
        vals = [int(r[f"y{y:02d}_x{x:02d}"]) for y in range(33) for x in range(33)]
        if name != t["frame"] or abs(max(vals) / 100 - float(t["grid_max"])) > 0.005001:
            raise ValueError("atlas build mismatch")
        data.extend(struct.pack("<1089H", *vals))
        if name not in squares:
            continue
        q = squares[name]
        v = [int(q[k]) for k in ("x", "y", "worst_i", "worst_j")]
        for group in ("square", "over_21"):
            h, a = (cases[name, group, k] for k in ("hybrid", "header"))
            if h["peaks"] != a["peaks"]:
                raise ValueError("unpaired star count")
            v.extend((int(h["peaks"]), int(h["within_5"] or 0), int(a["within_5"] or 0)))
        checks[i] = v
    if len(checks) != 23 or len(plates) != 208:
        raise ValueError("incomplete grid")
    return json.dumps(
        {"maps": base64.b64encode(data).decode("ascii"), "checks": checks}, separators=(",", ":")
    )


def page(values, offline, preview=b""):
    parts = {
        "preview": base64.b64encode(preview).decode("ascii"),
        "style": source("style.css"),
        "license": html.escape((LAB.parent / "LICENSE").read_text(encoding="utf8"), quote=False),
        "worker": source("engine.js") + "\n" + source("worker.js"),
        "script": "globalThis.observations="
        + evidence()
        + ";\nglobalThis.atlas="
        + atlas()
        + ";\n"
        + "\n".join(source(n) for n in ("sky.js", "view.js", "atlas.js", "evidence.js", "app.js")),
        "connect": "'none'" if offline else "'self'",
    }
    parts["assets"] = "".join(
        f'<script id="asset-{key}" type="application/octet-stream" data-file="{NAMES[key]}" '
        + f'data-size="{len(data)}" data-digest="{plan.digest(data)}">'
        + (base64.b64encode(data).decode("ascii") if offline else "")
        + "</script>"
        for key, data in values.items()
    )
    text = source("index.html")
    for key, value in parts.items():
        token = "<!--" + key + "-->"
        if text.count(token) != 1:
            raise ValueError(f"expected template marker {key}")
        if key in ("worker", "script") and "</script" in value.lower():
            raise ValueError("embedded closing tag")
        text = text.replace(token, value)
    return (text + "\n").encode("utf8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wasm", type=Path)
    p.add_argument("catalog", type=Path)
    p.add_argument("sample", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    values, preview = pack(args.wasm, args.catalog, args.sample)
    folder = args.output
    site = folder / "site"
    site.mkdir(parents=True, exist_ok=True)
    for k, v in values.items():
        (site / NAMES[k]).write_bytes(v)
    for offline in (False, True):
        file = folder / "AsterLatch.html" if offline else site / "index.html"
        html = page(values, offline, preview)
        file.write_bytes(html)
        print(file.name, len(html), plan.digest(html))


if __name__ == "__main__":
    main()
