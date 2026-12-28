"""Paired errors with resampling by sector. No star-level independence assumption."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import acquire, native, plan, study

DRAWS = 20000
SEED = 58717
KEYS = (
    "center",
    "grid_p50",
    "grid_p95",
    "all_point_p50",
    "all_point_p95",
    "all_map_p50",
    "dim_point_p50",
)
FIELDS = (
    "estimate",
    "other",
    "quantity",
    "n",
    "smaller",
    "equal",
    "larger",
    "first_median",
    "other_median",
    "paired_median",
    "lo",
    "hi",
    "draws_used",
)


def matrix(values, sectors):
    if len(values) != 16 * len(sectors):
        raise ValueError("wrong number of detector slots")
    return np.array([float(v) if v != "" else np.nan for v in values], dtype=float).reshape(
        len(sectors), 16
    )


def bootstrap(delta, pick):
    """Median of the paired differences, dropping only empty measurements."""
    if (
        len(delta.shape) != 2
        or delta.shape[1] != 16
        or pick.ndim != 2
        or pick.shape[1] != len(delta)
    ):
        raise ValueError("invalid comparison layout")
    scores = []
    for start in range(0, len(pick), 500):
        a = delta[pick[start : start + 500]].reshape(-1, delta.size)
        good = np.isfinite(a).any(1)
        if good.any():
            scores.extend(np.nanmedian(a[good], axis=1))
    if not scores:
        return "", "", 0
    lo, hi = np.quantile(scores, [0.025, 0.975])
    return f"{lo:.7f}", f"{hi:.7f}", len(scores)


def compare(a, b, pick):
    if a.shape != b.shape or np.isinf(a).any() or np.isinf(b).any():
        raise ValueError("invalid paired arrays")
    mask = np.isfinite(a) & np.isfinite(b)
    d = a - b
    if not mask.any():
        return 0, 0, 0, 0, "", "", "", "", "", 0
    stats = [np.median(a[mask]), np.median(b[mask]), np.median(d[mask])]
    return (
        int(mask.sum()),
        int((d < 0).sum()),
        int((d == 0).sum()),
        int((d > 0).sum()),
        *(f"{x:.7f}" for x in stats),
        *bootstrap(d, pick),
    )


def ordered(records, role):
    frames = acquire.frames(role)
    n = len(native.METHODS)
    if len(records) != len(frames) * n:
        raise ValueError("wrong row count")
    data = {m: [] for m in native.METHODS}
    for i, f in enumerate(frames):
        group = records[i * n : (i + 1) * n]
        for m, r in zip(native.METHODS, group, strict=True):
            if (r["frame"], int(r["sector"]), int(r["sensor"]), r["method"]) != (
                f.name,
                f.sector,
                f.sensor,
                m,
            ):
                raise ValueError("wrong pairing")
            if any(
                r[k] != group[0][k]
                for k in ["reserved", "dim", "reference", "hip_digest", "quality"]
            ):
                raise ValueError("unequal target sets")
            if r["status"] != "ok" and any(r[k] for k in KEYS):
                raise ValueError("failure with a numeric score")
            data[m].append(r)
    return data


def pairs(records, role):
    methods = ordered(records, role)
    sectors = sorted({int(r["sector"]) for r in methods["hybrid"]})
    n = len(sectors)
    rng = np.random.default_rng(SEED)
    pick = rng.integers(n, size=(DRAWS, n))

    def col(method, key):
        return matrix([r[key] for r in methods[method]], sectors)

    for m in native.METHODS:
        if m == "hybrid":
            continue
        for key in KEYS:
            left = col("hybrid", key)
            right = col(m, key)
            yield ("hybrid", m, key, *compare(left, right, pick))
    for tag in ("all", "dim"):
        key = tag + "_point_p50"
        for kind in ("official", "common"):
            other = tag + "_" + kind + "_p50"
            yield (
                "hybrid",
                "header_" + kind,
                key,
                *compare(col("hybrid", key), col("hybrid", other), pick),
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=("validation", "test"))
    p.add_argument("output", type=Path)
    p.add_argument("--input", type=Path, default=plan.RECORDS)
    args = p.parse_args()
    if args.role == "test":
        from . import freeze

        freeze.verify()
    path = args.input / f"plates-{args.role}.csv"
    records = plan.read_csv(path.read_bytes(), study.FIELDS)
    rows = [dict(zip(FIELDS, r, strict=True)) for r in pairs(records, args.role)]
    payload = plan.table(rows, FIELDS)
    plan.store(args.output / f"pairs-{args.role}.csv", payload)
    print(len(rows), "comparisons", plan.digest(payload))
    for r in rows:
        if r["other"] == "geometric":
            print(r["quantity"], r["n"], r["paired_median"], r["lo"], r["hi"])


if __name__ == "__main__":
    main()
