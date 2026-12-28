"""Build the two research figures from aggregate measurements. No plotting dependency."""

from __future__ import annotations

import argparse
from html import escape
from pathlib import Path
from statistics import median

from . import plan, report

DOCS = plan.RECORDS.parents[1] / "docs"
INK, MUTED, TEAL, RUST, LINE = "#112d3d", "#415e68", "#007865", "#b74225", "#cad8d5"


class Chart:
    def __init__(self, title, note, height):
        self.lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{height}" viewBox="0 0 1200 {height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(note)}</desc>',
            "<style>text{font-family:Inter,Arial,sans-serif; font-variant-numeric:tabular-nums}</style>",
            '<rect width="100%" height="100%" fill="#f4f7f4"/>',
        ]
        self.label(42, 51, title, 32, INK, bold=True)
        self.label(42, 85, note, 18, MUTED)

    def label(self, x, y, s, size=16, color=INK, anchor="start", *, bold=False):
        self.lines.append(
            f'<text x="{x:g}" y="{y:g}" font-size="{size}" font-weight="{650 if bold else 400}" text-anchor="{anchor}" fill="{color}">{escape(str(s))}</text>'
        )

    def path(self, d, color=LINE, width=1):
        self.lines.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}"/>')

    def dot(self, x, y, color, r=3):
        self.lines.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color}"/>')

    def bytes(self):
        return ("\n".join(self.lines) + "\n</svg>\n").encode("utf8")


def comparison():
    c = Chart(
        "Where do the learned components help?",
        "Hybrid minus geometric error in arcseconds. Each dot is one northern image. Negative values favor hybrid.",
        748,
    )
    t, _ = report.plates(report.rows("plates-test"))
    panels = [
        ("grid_p95", "Field p95", "Archive WCS", 0.4, 0.2),
        ("all_map_p50", "Held-out stars", "Same log-peak positions", 0.3, 0.15),
        ("all_point_p50", "Held-out stars", "Each method locates peaks", 0.8, 0.2),
    ]
    left = 305
    for j, (key, label, note, limit, step) in enumerate(panels):
        top = 122 + j * 188
        zero = top + 75
        low = -limit
        high = limit if j < 2 else 0.2
        if j == 2:
            zero = top + 30
        scale = 150 / (high - low)
        c.label(42, top + 27, label, 21, INK, bold=True)
        c.label(42, top + 54, note, 16, MUTED)
        values = [float(t["hybrid", k][key]) - float(t["geometric", k][key]) for k in report.FIELDS]
        report.require(min(values) >= low and max(values) <= high, "plot would clip measurements")
        c.label(42, top + 98, f"{sum(x < 0 for x in values)} of 208 lower", 18, TEAL, bold=True)
        c.label(42, top + 124, f"Median Δ  {median(values):+.4f}″", 17, INK)
        for k in range(round(low / step), round(high / step) + 1):
            value = step * k
            y = zero - value * scale
            c.path(f"M{left} {y:g}h845", MUTED if k == 0 else LINE, 1.5 if k == 0 else 1)
            c.label(left - 10, y + 5, f"{value:g}", 14, MUTED, "end")
        for k in range(14):
            x = left + k * 65
            c.path(f"M{x} {top}v150")
            if k < 13 and j == 2:
                c.label(x + 32.5, top + 180, k + 14, 16, INK, "middle")
        for i, d in enumerate(values):
            c.dot(left + (i + 0.5) * 65 / 16, zero - d * scale, TEAL if d < 0 else RUST, 3)
    c.label(42, 680, "TESS sector", 18, INK, bold=True)
    c.label(
        42,
        720,
        "Each sector contains 16 detectors in camera and CCD order. The three panels use different vertical scales.",
        17,
        MUTED,
    )
    return c.bytes()


def regions():
    c = Chart(
        "A passing plate can still disagree at an edge",
        "Hybrid versus archive WCS. Each cell is a measured angular separation on the 33 × 33 grid, with the origin at lower left.",
        690,
    )
    data = {t["frame"]: t for t in report.rows("plates-test") if t["method"] == "hybrid"}
    grid = {r["frame"]: r for r in report.rows("atlas")}
    cases = {r["frame"]: r for r in report.rows("gaia-extremes")}
    counts = report.keyed(
        [
            r
            for r in report.rows("extremes")
            if r["locator"] == "faint" and r["region"] == "over_21"
        ],
        "frame",
        "map",
    )
    keys = [
        sorted(data, key=lambda k: float(data[k]["grid_p95"]))[103],
        max(data, key=lambda k: float(data[k]["grid_max"])),
        max(data, key=lambda k: float(data[k]["grid_p95"])),
    ]
    titles = ["Lower middle by p95", "Largest local gap", "Only failed plate"]
    palette = [
        "#183453",
        "#186177",
        "#188779",
        "#7eba92",
        "#d6d782",
        "#e99c51",
        "#cf542b",
        "#892540",
    ]
    levels = [0, 1, 2, 4, 8, 21, 50, 100]
    for i, key in enumerate(keys):
        x = 42 + i * 392
        y = 177
        r = data[key]
        c.label(x, 130, titles[i], 22, INK, bold=True)
        c.label(x, 157, key, 17, MUTED)
        c.label(
            x + 330,
            157,
            "PASS" if int(r["pass"]) else "FAIL",
            16,
            TEAL if int(r["pass"]) else RUST,
            "end",
            bold=True,
        )
        mosaic = [[] for _ in levels]
        for j in range(33):
            for u in range(33):
                a = int(grid[key][f"y{j:02d}_x{u:02d}"])
                idx = max(k for k, v in enumerate(levels) if a >= 100 * v)
                mosaic[idx].append(f"M{x + 10 * u} {y + 10 * (32 - j)}h10v10h-10z")
        for d, color in zip(mosaic, palette, strict=True):
            if d:
                c.lines.append(
                    f'<path d="{"".join(d)}" fill="{color}" shape-rendering="crispEdges"/>'
                )
        c.label(x, 539, f"P95  {float(r['grid_p95']):.2f}″", 19, INK, bold=True)
        c.label(x + 330, 539, f"Max  {float(r['grid_max']):.2f}″", 19, INK, "end")
        if key in cases:
            q = cases[key]
            a = x + 5 + int(q["x"]) * 320 / 2047
            b = y + 325 - (int(q["y"]) + 511) * 320 / 2047
            rect = f"M{a:.2f} {b:.2f}h80v80h-80z"
            c.path(rect, INK, 4)
            c.path(rect, "#ffffff", 2)
            h = counts[key, "hybrid"]
            external = counts[key, "header"]["within_5"]
            c.label(
                x, 568, f"Gaia   {h['within_5']} vs {external} of {h['peaks']} peaks", 17, MUTED
            )
        else:
            c.label(x, 568, "No follow-up triggered", 17, MUTED)
    for i, (v, color) in enumerate(zip(levels, palette, strict=True)):
        x = 42 + 137 * i
        c.path(f"M{x} 605h132", color, 11)
        c.label(x, 633, f"≥ {v}″", 15, MUTED)
    c.label(
        42,
        668,
        "Boxed regions only, where the maps differ by >21″. Counts are unique Gaia matches within 5″, hybrid versus archive.",
        17,
        MUTED,
    )
    return c.bytes()


def locators():
    c = Chart(
        "Finding faint peaks on a fixed sky map",
        "Gaia DR3 separation in arcseconds. A shared hybrid plate isolates the change in peak location. Smaller values are better.",
        760,
    )
    rows = [r for r in report.rows("faint-test") if r["map"] == "hybrid"]
    idx = report.keyed(rows, "frame", "locator")
    names = [r["frame"] for r in rows if r["locator"] == "faint"]
    colors = [TEAL, "#355fab", RUST]
    for x, label, color in zip(
        (42, 348, 690),
        ("Real sky training", "8-step PRF fit", "Blank background training"),
        colors,
        strict=True,
    ):
        c.dot(x + 6, 123, color, 6)
        c.label(x + 23, 129, label, 18, INK)
    c.label(42, 180, "Field", 18, INK, bold=True)
    c.label(209, 180, "Peaks", 18, INK, "end", bold=True)
    for j, name in enumerate(names):
        c.label(42, 220 + j * 29, name, 17, INK)
        c.label(209, 220 + j * 29, idx[name, "faint"]["peaks"], 16, MUTED, "end")
    for key, title, x, limit, step in (
        ("median_arcsec", "Field median", 266, 3, 0.5),
        ("p95_arcsec", "Field p95", 742, 12, 2),
    ):
        c.label(x, 180, title, 18, INK, bold=True)
        length = 404
        for v in range(round(limit / step) + 1):
            pos = x + v * step * length / limit
            c.path(f"M{pos:.2f} 199v466")
            c.label(pos, 690, f"{step * v:g}″", 15, MUTED, "middle")
        for j, name in enumerate(names):
            y = 214 + j * 29
            values = [float(idx[name, m][key]) for m in ("faint", "prf", "blank")]
            report.require(min(values) > 0 and max(values) <= limit, "locator plot range")
            c.path(
                f"M{x + min(values) * length / limit:.2f} {y}H{x + max(values) * length / limit:.2f}",
                "#9eb1b1",
                2,
            )
            for r, (v, color) in enumerate(zip(values, colors, strict=True)):
                c.dot(x + v * length / limit, y + (r - 1) * 5, color, 4.8)
    c.label(
        42,
        735,
        "One preselected corner per detector. Points are offset vertically for visibility. The panels use different scales.",
        17,
        MUTED,
    )
    return c.bytes()


def files():
    return {"paired.svg": comparison(), "regions.svg": regions(), "locators.svg": locators()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", default=DOCS, type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    for file, raw in files().items():
        path = args.output / file
        if args.check:
            report.require(raw == path.read_bytes(), f"outdated figure {file}")
        else:
            plan.store(path, raw)
        print(file, plan.digest(raw))


if __name__ == "__main__":
    main()
