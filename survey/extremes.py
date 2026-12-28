"""Diagnostic only, selected by the largest discrepancies in a completed test."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from . import (
    acquire,
    cones,
    corner,
    faint,
    freeze,
    native,
    plan,
    scoring,
    sky,
    study,
    tensors,
    transfer,
)

QUERIES = (
    "frame",
    "x",
    "y",
    "worst_i",
    "worst_j",
    "maximum",
    "order",
    "ra",
    "dec",
    "sources",
    "bytes",
    "raw_sha256",
    "canonical_sha256",
)
FIELDS = tuple(k for k in transfer.FIELDS if k != "quadrant") + ("region",)
RECEIPT = plan.RECORDS / "gaia-extremes.csv"


@dataclass(frozen=True)
class Region:
    cone: cones.Cone
    x: int
    y: int
    worst_i: int
    worst_j: int
    maximum: float
    order: int


def select(source, solution, ref, target):
    e = sky.separation(scoring.world(solution, scoring.GRID), ref.at(scoring.GRID))
    k = int(e.argmax())
    if e[k] <= 21 or abs(e[k] - float(target)) > 0.001:
        raise ValueError("different maximum discrepancy")
    xy = np.clip(np.rint(scoring.GRID[k]).astype(int) - 256, 0, 1536)
    a, d = sky.angles(ref.at(xy + 255.5))
    query = cones.Cone(source.frame, f"{a:.3f}", f"{d:.3f}")
    return Region(
        query, int(xy[0]), int(xy[1]), k % 33, k // 33, float(e[k]), int(source.metadata["A_ORDER"])
    )


def targets(data, solver):
    entries = plan.read_csv((plan.RECORDS / "plates-test.csv").read_bytes(), study.FIELDS)
    maxima = {
        row["frame"]: row["grid_max"]
        for row in entries
        if row["method"] == "hybrid" and row["grid_max"] and float(row["grid_max"]) > 21.0
    }
    if len(maxima) != 23:
        raise ValueError("unexpected extreme count")
    for frame, r in zip(acquire.frames("test"), acquire.receipts("test"), strict=True):
        if frame.name not in maxima:
            continue
        source = acquire.check(data, frame, r)
        solution = solver.solve(source.pixels)
        ref = sky.Reference(source.metadata)
        region = select(source, solution, ref, maxima[frame.name])
        yield region, source, solution, ref


def fetch(data, region, expected, existing, download):
    q = region.cone
    name = q.frame.name
    same = existing.get(name, {})
    root = data if same.get("ra") == q.ra and same.get("dec") == q.dec else data / "extremes"
    directions, row = cones.load(root, q, None, download)
    row.update(
        x=region.x,
        y=region.y,
        worst_i=region.worst_i,
        worst_j=region.worst_j,
        maximum=f"{region.maximum:.6f}",
        order=region.order,
    )
    result = {k: str(row[k]) for k in QUERIES}
    if expected is not None:
        for k in QUERIES:
            if k not in {"bytes", "raw_sha256", "maximum"} and result[k] != expected[k]:
                raise ValueError(f"changed query or selection for {name}")
    return directions, result


def compare(region, source, solution, ref, model, directions):
    index = cKDTree(directions)
    p = corner.patches(source.pixels, region.x, region.y, 512)
    xy = p[:, :2]
    if len(p):
        diff = sky.separation(scoring.world(solution, xy), ref.at(xy))
        offsets = {
            "faint": transfer.network(model, int(solution.board[2]), p, gated=False),
            "log": scoring.log_peak(p),
        }
    else:
        diff = np.zeros(0)
        offsets = {"faint": xy, "log": xy}
    for tag, keep in [("square", np.ones(len(xy), bool)), ("over_21", diff > 21.0)]:
        for locator, offset in offsets.items():
            selected = (xy + offset)[keep]
            for plate in ("hybrid", "header"):
                row = dict.fromkeys(FIELDS, "")
                row.update(
                    frame=source.frame.name,
                    region=tag,
                    map=plate,
                    locator=locator,
                    peaks=len(selected),
                    sources=len(directions),
                    status="ok" if len(selected) else "no peaks",
                )
                if len(selected):
                    rays = (
                        scoring.world(solution, selected) if plate == "hybrid" else ref.at(selected)
                    )
                    row.update(transfer.results(index, region.cone, rays))
                yield row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("record", "download", "measure"))
    p.add_argument("data", type=Path)
    p.add_argument("table", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    freeze.verify()
    freeze.auxiliary(args.table)
    torch.set_num_threads(1)
    model = tensors.restore(faint.Faint(), native.ROOT / "models/faint.bin")
    existing = {
        x["frame"]: x for x in plan.read_csv(cones.receipt("test").read_bytes(), cones.FIELDS)
    }
    record = args.action == "record"
    if record and RECEIPT.exists():
        raise ValueError("already recorded")
    known = [None] * 23 if record else plan.read_csv(RECEIPT.read_bytes(), QUERIES)
    results = []
    with native.Index(args.table.read_bytes()) as solver:
        for (region, source, solution, ref), expected in zip(
            targets(args.data, solver), known, strict=True
        ):
            points, current = fetch(args.data, region, expected, existing, args.action != "measure")
            if args.action == "measure":
                results.extend(compare(region, source, solution, ref, model, points))
            else:
                results.append(current)
            print(
                current["frame"],
                current["maximum"],
                "arcseconds",
                len(points),
                "sources",
                flush=True,
            )
    if args.action != "download":
        body = plan.table(results, QUERIES if record else FIELDS)
        plan.store(args.output / (RECEIPT.name if record else "extremes.csv"), body)
        print(len(results), "rows", plan.digest(body))


if __name__ == "__main__":
    main()
