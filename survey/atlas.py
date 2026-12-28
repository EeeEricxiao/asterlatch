"""Resample every northern hybrid plate for the explorer, checking the archived scores."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import acquire, freeze, native, plan, scoring, sky, study

SIDE = 33
FIELDS = ("frame", *(f"y{y:02d}_x{x:02d}" for y in range(SIDE) for x in range(SIDE)))


def encode(key, errors):
    """Hundredths of an arcsecond. Row zero is the bottom in the viewer."""
    a = np.asarray(errors)
    if a.shape != (SIDE**2,) or not np.isfinite(a).all() or a.min() < 0 or a.max() >= 655.35:
        raise ValueError("unexpected residual grid")
    return dict(zip(FIELDS, (key, *np.rint(a * 100).astype(int)), strict=True))


def measure(data, solver):
    rows = plan.read_csv((plan.RECORDS / "plates-test.csv").read_bytes(), study.FIELDS)
    expected = [row for row in rows if row["method"] == "hybrid"]
    for f, receipt, row in zip(
        acquire.frames("test"), acquire.receipts("test"), expected, strict=True
    ):
        source = acquire.check(data, f, receipt)
        solution = solver.solve(source.pixels)
        predictions = scoring.world(solution, scoring.GRID)
        reference = sky.Reference(source.metadata).at(scoring.GRID)
        e = sky.separation(predictions, reference)
        recorded = [float(row[k]) for k in ("grid_p50", "grid_p95", "grid_max", "center")]
        observed = [*np.quantile(e, [0.50, 0.95, 1]), e[len(e) // 2]]
        if f.name != row["frame"] or not np.allclose(observed, recorded, rtol=0, atol=1e-3):
            raise ValueError(f"test record mismatch {f.name}")
        yield encode(f.name, e)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    freeze.verify()
    freeze.auxiliary(args.catalog)
    with native.Index(args.catalog.read_bytes()) as solver:
        rows = list(measure(args.data, solver))
    raw = plan.table(rows, FIELDS)
    plan.store(args.output, raw)
    print(len(rows), "maps", len(rows) * SIDE**2, "directions", plan.digest(raw))


if __name__ == "__main__":
    main()
