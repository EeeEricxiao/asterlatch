"""Reproduce a fixed split, with inference completed before reference-based scoring."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import acquire, catalog, native, plan, scoring, sky

FIELDS = (
    "frame",
    "sector",
    "sensor",
    "quality",
    "method",
    "status",
    "reference",
    "pass",
    "template",
    "sources",
    "probes",
    "anchors",
    "hypotheses",
    "trials",
    "votes",
    "ties",
    "inliers",
    "cells",
    "margin",
    "residual_p50_px",
    "residual_p95_px",
    "coarse_center",
    "coarse_p95",
    "center",
    "grid_p50",
    "grid_p95",
    "grid_max",
    "ra",
    "dec",
    "reserved",
    "dim",
    "hip_digest",
) + tuple(
    f"{group}_{key}_{stat}"
    for group in scoring.RADII
    for key in scoring.METRICS
    for stat in scoring.STATS
)
NEGATIVE = ("frame", "sector", "sensor", "control", "method", "status", "inliers")
CONTROLS = ("hybrid", "geometric")


def shuffled(image, seed):
    """Single-cycle shuffle of 64 native 256 × 256 blocks. No block stays in place."""
    order = np.arange(64)
    rng = np.random.default_rng(seed)
    for i in range(63, 0, -1):
        j = rng.integers(i)
        order[i], order[j] = order[j], order[i]
    tiles = image.reshape(8, 256, 8, 256).transpose(0, 2, 1, 3).reshape(64, 256, 256)
    return tiles[order].reshape(8, 8, 256, 256).transpose(0, 2, 1, 3).reshape(2048, 2048)


def negatives(index, source):
    image = source.pixels
    f = source.frame
    for control, perturb in (
        ("reflected", np.ascontiguousarray(image[:, ::-1])),
        ("tiles", shuffled(image, 1821 + 16 * f.sector + f.sensor)),
    ):
        for m in CONTROLS:
            r = index.solve(perturb, m)
            good = int(r.board[11]) if r.ok else 0
            yield dict(
                zip(NEGATIVE, (f.name, f.sector, f.sensor, control, m, r.status, good), strict=True)
            )


def count_stars(row, panel):
    if panel is not None:
        row.update(
            reserved=len(panel),
            dim=int((panel.peaks[:, 2] < 80000).sum()),
            hip_digest=plan.digest(panel.hip.astype("<u4").tobytes()),
        )


def basic(report):
    scoring.check_solution(report)
    b = report.board
    pos = sky.angles(scoring.world(report, np.array([sky.MID, sky.MID])))
    err = report.ties[:, 7]
    return {
        "template": int(b[2]),
        "sources": int(b[3]),
        "probes": int(b[4]),
        "anchors": int(b[5]),
        "hypotheses": int(b[6]),
        "trials": int(b[7]),
        "votes": int(b[8]),
        "ties": int(b[10]),
        "inliers": int(b[11]),
        "cells": int(b[12]),
        "margin": float(b[14]) if b[15] >= 0 else "",
        "residual_p50_px": float(np.median(err)),
        "residual_p95_px": float(np.quantile(err, 0.95)),
        "ra": f"{pos[0]:.10f}",
        "dec": f"{pos[1]:.10f}",
    }


def rows(index, stars, source, methods):
    results = [index.solve(source.pixels, m) for m in methods]
    frame = source.frame
    quality = int(source.metadata["DQUALITY"])
    panel = None
    try:
        reference = sky.Reference(source.metadata)
        truth = reference.at(scoring.GRID)
    except (ValueError, RuntimeError) as e:
        print(frame.name, "reference unavailable", type(e).__name__, str(e)[:100], flush=True)
        reference = None
    if reference is not None:
        panel = stars.panel(native.detect(source.pixels).bright, reference)
        positions = scoring.Positions(source.pixels, panel)
    for report in results:
        row = dict.fromkeys(FIELDS, "")
        row.update(
            frame=frame.name,
            sector=frame.sector,
            sensor=frame.sensor,
            quality=quality,
            method=report.method,
            status=report.status,
            reference=int(reference is not None),
        )
        row["pass"] = 0
        count_stars(row, panel)
        if report.ok:
            row.update(basic(report))
            if report.method == "hybrid":
                scoring.sip_agreement(report)
            if reference is not None:
                row.update(scoring.grid_agreement(report, truth))
                row.update(positions.evaluate(report, reference))
        yield {k: f"{v:.6f}" if isinstance(v, float) else v for k, v in row.items()}


def run(data, source_dir, table, role, output):
    if role == "test":
        from . import freeze

        freeze.verify()
        freeze.auxiliary(table)
    if role not in plan.SPLITS:
        raise ValueError("unknown role")
    skydata = table.read_bytes()
    raw = catalog.read(catalog.get(source_dir))
    if skydata != catalog.pack(raw.fitting()):
        raise ValueError("different star table")
    stars = scoring.Reserved(raw, catalog.unpack(skydata))
    entries = []
    decoys = []
    methods = ("hybrid", "geometric") if role == "train" else native.METHODS
    with native.Index(skydata) as index:
        for i, (frame, receipt) in enumerate(
            zip(acquire.frames(role), acquire.receipts(role), strict=True), 1
        ):
            im = acquire.check(data, frame, receipt)
            entries.extend(rows(index, stars, im, methods))
            if role != "train":
                decoys.extend(negatives(index, im))
            if i % 16 == 0:
                print(role, i, frame.name, flush=True)
    path = output / f"plates-{role}.csv"
    payload = plan.table(entries, FIELDS)
    plan.store(path, payload)
    print(len(entries), "rows", plan.digest(payload), flush=True)
    if decoys:
        b = plan.table(decoys, NEGATIVE)
        plan.store(output / f"negatives-{role}.csv", b)
        print(len(decoys), "negative runs", plan.digest(b), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("source_dir", type=Path, help="directory containing the pinned HYG source CSV")
    p.add_argument("table", type=Path, help="solver catalog with the reserved entries excluded")
    p.add_argument("output", type=Path)
    p.add_argument("role", choices=plan.SPLITS)
    args = p.parse_args()
    run(args.data, args.source_dir, args.table, args.role, args.output)


if __name__ == "__main__":
    main()
