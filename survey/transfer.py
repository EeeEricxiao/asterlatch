"""Cross-check disjoint faint stars against Gaia DR3 in preselected detector corners."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from . import (
    acquire,
    centroid,
    cones,
    corner,
    faint,
    native,
    plan,
    prf,
    prf_fit,
    scoring,
    sky,
    tensors,
)

PAIRS = (
    ("hybrid", "hybrid"),
    ("geometric", "log"),
    ("header", "log"),
    ("hybrid", "net"),
    ("hybrid", "log"),
    ("hybrid", "prf"),
    ("hybrid", "moment"),
    ("neural", "net"),
    ("header", "net"),
    ("header", "prf"),
    ("hybrid", "faint"),
    ("hybrid", "blank"),
)
FIELDS = (
    "frame",
    "quadrant",
    "sources",
    "peaks",
    "map",
    "locator",
    "status",
    "median_arcsec",
    "p95_arcsec",
    "within_5",
    "within_10",
    "within_21",
    *(f"shift5_{i * 45}" for i in range(8)),
)
TIMING = ("frame", "peaks", "locator", "run", "milliseconds")


@torch.no_grad()
def network(model, sensor, rows, gated=True):
    x = torch.as_tensor(rows, dtype=torch.float32)
    moment = x[:, 6:8]
    ids = torch.full((len(rows),), sensor, dtype=torch.long)
    pred, log_scale = model(ids, x[:, :2], x[:, 8:], x[:, 2:3], moment)
    if not gated:
        return pred.numpy().astype(np.float64)
    w = ((0.12 - log_scale.exp()[:, None]) / 0.06).clamp(0.0, 1.0)
    return (moment + w * (pred - moment)).numpy().astype(np.float64)


def results(index, cone, directions):
    if not np.isfinite(directions).all():
        raise ValueError("nonfinite sky estimate")
    if sky.separation(directions, cone.center).max() >= 2.9 * 3600:
        return {"status": "outside"}
    measurements = {}
    for angle, p in corner.offsets(directions):
        if angle == "none":
            row = corner.measure(index, p)
            measurements.update(zip(corner.COLUMNS[3:], row[1:], strict=True))
        else:
            d, k = index.query(p)
            good = 2.0 * sky.ARCSEC * np.arcsin(d / 2.0) <= 5.0
            measurements["shift5_" + angle] = len(np.unique(k[good]))
    return measurements


def locate(models, bank, rows, sensor, frame, timings):
    xy = rows[:, :2]
    log = scoring.log_peak(rows)
    locators = {"log": log, "moment": rows[:, 6:8]}
    if sensor is None or not len(xy):
        return locators

    def direct():
        field = prf_fit.StampField(bank, sensor, xy)
        return prf_fit.fit(field, rows[:, 8:], log)

    calls = {
        key: (lambda k=key: network(models[k], sensor, rows, gated=k == "net")) for key in models
    }
    calls["prf"] = direct
    for key, fn in calls.items():
        locators[key] = fn()
    if timings is not None:
        for i in range(7):
            order = list(calls)
            if i % 2:
                order.reverse()
            for key in order:
                start = time.perf_counter_ns()
                again = calls[key]()
                ms = (time.perf_counter_ns() - start) / 1.0e6
                np.testing.assert_array_equal(again, locators[key])
                timings.append(
                    dict(zip(TIMING, (frame, len(xy), key, i + 1, f"{ms:.6f}"), strict=True))
                )
    locators["hybrid"] = (log + locators["net"]) * 0.5
    return locators


def frame_rows(root, frame, receipt, row, solver, models, bank, timing):
    source = acquire.check(root, frame, receipt)
    solved = {m: solver.solve(source.pixels, m) for m in ("hybrid", "geometric", "neural")}
    cone = cones.select(source)
    data, _ = cones.load(root, cone, row)
    index = cKDTree(data)
    reference = sky.Reference(source.metadata)
    p = corner.patches_for_check(source.pixels, *cones.origins(cone.quadrant))
    chosen = solved["hybrid"]
    sensor = int(chosen.board[2]) if chosen.ok else None
    offsets = locate(models, bank, p, sensor, frame.name, timing)
    if sensor is not None:
        from .parity import check_faint

        check_faint(models["faint"], source.pixels, sensor, cones.origins(cone.quadrant))
    for method, locator in PAIRS:
        record = dict.fromkeys(FIELDS, "")
        record.update(
            frame=frame.name,
            quadrant=cone.quadrant,
            sources=len(data),
            peaks=len(p),
            map=method,
            locator=locator,
            status="ok",
        )
        if not len(p):
            record["status"] = "no peaks"
        elif method != "header" and not solved[method].ok:
            record["status"] = solved[method].status
        elif locator not in offsets:
            record["status"] = "locator unavailable"
        else:
            xy = p[:, :2] + offsets[locator]
            rays = reference.at(xy) if method == "header" else scoring.world(solved[method], xy)
            record.update(results(index, cone, rays))
        yield record


def run(root, table, role, output, benchmark=None):
    if role == "test":
        from . import freeze

        freeze.verify()
        freeze.auxiliary(table)
    torch.set_num_threads(1)
    weights = native.ROOT / "models"
    models = {
        "net": tensors.restore(centroid.Centroid(), weights / "centroid.bin"),
        "faint": tensors.restore(faint.Faint(), weights / "faint.bin"),
        "blank": tensors.restore(faint.Faint(), weights / "controls" / "blank.bin"),
    }
    bank = prf.bank(root / "prf")
    ims = {r["name"]: r for r in acquire.receipts(role)}
    cones_csv = plan.read_csv(cones.receipt(role).read_bytes(), cones.FIELDS)
    records = []
    timings = [] if benchmark else None
    with native.Index(table.read_bytes()) as solver:
        for frame, row in zip(cones.frames(role), cones_csv, strict=True):
            records.extend(
                frame_rows(root, frame, ims[frame.name], row, solver, models, bank, timings)
            )
            print(frame.name, records[-1]["peaks"], "peaks", flush=True)
    data = plan.table(records, FIELDS)
    plan.store(output / f"faint-{role}.csv", data)
    print(len(records), "rows", plan.digest(data))
    if benchmark:
        plan.store(benchmark, plan.table(timings, TIMING))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("table", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("role", choices=("validation", "test"))
    p.add_argument("--benchmark", type=Path)
    args = p.parse_args()
    run(args.data, args.table, args.role, args.output, args.benchmark)


if __name__ == "__main__":
    main()
