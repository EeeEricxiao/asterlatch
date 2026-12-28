"""Validate pairings and summarize the northern study using only the standard library."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import median

from . import freeze, plan

METHODS = ("hybrid", "neural", "fixed", "log", "moment", "geometric", "pooled")
FIELDS = [
    f"s{sector:04}-{cam}-{ccd}"
    for sector, cam, ccd in product(range(14, 27), range(1, 5), range(1, 5))
]
COLUMNS = (
    "center",
    "grid_p50",
    "grid_p95",
    "grid_max",
    "coarse_p95",
    "all_point_p50",
    "all_point_p95",
    "all_map_p50",
    "all_official_p50",
    "all_common_p50",
    "dim_point_p50",
)
SUMMARY = plan.RECORDS / "summary.json"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def rows(name):
    with (plan.RECORDS / f"{name}.csv").open(encoding="ascii", newline="") as f:
        return list(csv.DictReader(f))


def keyed(data, *keys):
    index = {}
    for row in data:
        k = tuple(row[x] for x in keys)
        require(k not in index, f"duplicate key {k}")
        index[k] = row
    return index


def total(seq, col):
    return sum(int(r[col] or "0") for r in seq)


def middle(seq, col):
    return round(median(float(r[col]) for r in seq), 8)


def plates(records):
    index = keyed(records, "method", "frame")
    require(set(index) == set(product(METHODS, FIELDS)), "unbalanced plate rows")
    obs = keyed(rows("test-sources"), "name")
    require(list(obs) == [(k,) for k in FIELDS], "different test images")
    for i, key in enumerate(FIELDS):
        base = index["hybrid", key]
        require(base["quality"] == obs[key,]["quality"], "changed data quality")
        for m in METHODS:
            r = index[m, key]
            require(
                (int(r["sector"]), int(r["sensor"])) == (14 + i // 16, i % 16), "wrong observation"
            )
            require(
                all(
                    r[k] == base[k]
                    for k in ("quality", "hip_digest", "reserved", "dim", "reference")
                ),
                "methods did not use the same stars or reference",
            )
            if r["status"] == "ok":
                require(
                    all(math.isfinite(float(r[k])) and float(r[k]) >= 0 for k in COLUMNS),
                    "bad error",
                )
                e = max(float(r["grid_p95"]), float(r["center"]))
                require(r["pass"] == str(int(e <= 21)), "inconsistent grid pass")
            else:
                require(not any(r[k] for k in COLUMNS) and r["pass"] == "0", "scored a rejection")
    summary = {}
    for m in METHODS:
        panel = [index[m, k] for k in FIELDS]
        valid = [r for r in panel if r["status"] == "ok"]
        failures = [r["frame"] for r in panel if r["status"] != "ok"]
        summary[m] = {
            "returned": len(valid),
            "passed": total(panel, "pass"),
            "rejected": failures,
            "correct_sensor": None
            if m == "pooled"
            else sum(r["template"] == r["sensor"] for r in valid),
            "median_arcsec": {k: middle(valid, k) for k in COLUMNS},
            "maximum_arcsec": max(float(r["grid_max"]) for r in valid),
        }
    return index, summary


def comparisons(index):
    summary = {}
    for row in rows("pairs-test"):
        m, k = row["other"], row["quantity"]
        if m not in METHODS:
            continue
        a, b = [], []
        for f in FIELDS:
            x, y = index["hybrid", f][k], index[m, f][k]
            if x and y:
                a.append(float(x))
                b.append(float(y))
        d = [u - v for u, v in zip(a, b, strict=True)]
        require(
            len(d) == int(row["n"])
            and sum(v < 0 for v in d) == int(row["smaller"])
            and sum(v > 0 for v in d) == int(row["larger"])
            and abs(median(d) - float(row["paired_median"])) < 1e-7,
            "mismatched pairs",
        )
        require(
            int(row["draws_used"]) == 20000 and float(row["lo"]) <= float(row["hi"]), "bad interval"
        )
        if m == "geometric":
            summary[k] = {u: int(row[u]) for u in ("smaller", "equal", "larger")}
            summary[k].update({u: float(row[u]) for u in ("paired_median", "lo", "hi")})
    return summary


def shape():
    seq = rows("shape-test")
    t = keyed(seq, "frame", "method", "seed", "budget")
    variants = [("templates", ""), *product(("spatial", "blind", "shuffled"), ("91", "92", "93"))]
    budgets = ("1", "4", "16", "64", "512", "all")
    require(len(t) == len(variants) * len(budgets) * len(FIELDS), "incomplete shape panel")
    summary = {}
    for m, s in variants:
        item = {}
        for n in budgets:
            panel = [t[f, m, s, n] for f in FIELDS]
            for i, r in enumerate(panel):
                expected = 1 if n == "all" else 512 // int(n)
                require(
                    int(r["probes"]) == 512
                    and int(r["groups"]) == expected
                    and 0 <= int(r["correct"]) <= expected,
                    "invalid group size",
                )
                if n == "all":
                    require(int(r["correct"]) == int(int(r["winner"]) == i % 16), "invalid winner")
            a, b = total(panel, "correct"), total(panel, "groups")
            item[n] = {"correct": a, "groups": b, "percent": round(100 * a / b, 5)}
        summary[m + ("-" + s if s else "")] = item
    return summary


def controls():
    seq = rows("negatives-test")
    keys = keyed(seq, "method", "control", "frame")
    methods = ("hybrid", "geometric")
    require(
        set(keys) == set(product(methods, ("reflected", "tiles"), FIELDS)), "unpaired negatives"
    )
    return {
        m: {
            "tested": sum(r["method"] == m for r in seq),
            "returned": sum(r["status"] == "ok" and r["method"] == m for r in seq),
        }
        for m in methods
    }


def gaia(seq, frames, variants):
    t = keyed(seq, "map", "locator", "frame")
    require(len(t) == len(frames) * len(variants), "panel size mismatch")
    summary = {}
    for m, k in variants:
        panel = [t[m, k, f] for f in frames]
        for r in panel:
            anchor = t[*variants[0], r["frame"]]
            require(
                (r["peaks"], r["sources"]) == (anchor["peaks"], anchor["sources"]), "unpaired peaks"
            )
            n = int(r["peaks"])
            if n:
                require(
                    r["status"] == "ok"
                    and 0 <= float(r["median_arcsec"]) <= float(r["p95_arcsec"])
                    and 0 <= int(r["within_5"]) <= int(r["within_10"]) <= int(r["within_21"]) <= n,
                    "invalid Gaia measurement",
                )
            else:
                require(r["status"] == "no peaks" and not r["within_5"], "unavailable peak count")
        valid = [r for r in panel if r["status"] == "ok"]
        summary[f"{m}/{k}"] = {
            "nonempty": len(valid),
            "peaks": total(panel, "peaks"),
            "sources": total(panel, "sources"),
            "median_arcsec": middle(valid, "median_arcsec"),
            "p95_arcsec": middle(valid, "p95_arcsec"),
            "unique_5": total(valid, "within_5"),
            "unique_10": total(valid, "within_10"),
            "unique_21": total(valid, "within_21"),
            "shift_5": [total(valid, f"shift5_{angle}") for angle in range(0, 360, 45)],
        }
    return summary


def plates_clock(index):
    seq = rows("timing/time-test")
    clock = keyed(seq, "frame", "method", "repeat")
    runs = ("1", "2", "3")
    require(set(clock) == set(product(FIELDS, METHODS, runs)), "timing rows missing")
    data = defaultdict(list)
    for f in FIELDS:
        for trial in runs:
            positions = {int(clock[f, m, trial]["slot"]) for m in METHODS}
            require(positions == set(range(1, 8)), "bad timing order")
        for m in METHODS:
            values = []
            for trial in runs:
                r = clock[f, m, trial]
                result = index[m, f]
                require(
                    r["status"] == result["status"]
                    and r["template"] == result["template"]
                    and int(r["inliers"]) == int(result["inliers"] or 0),
                    "different timed solve",
                )
                require(int(r["ns"]) > 0, "bad time")
                values.append(int(r["ns"]))
            data[m].append(median(values) / 1e6)
    ratios = [g / h for g, h in zip(data["geometric"], data["hybrid"], strict=True)]
    return {
        "ms": {m: round(median(v), 7) for m, v in data.items()},
        "hybrid_faster": sum(r > 1 for r in ratios),
        "median_geometric_over_hybrid": round(median(ratios), 6),
    }


def faint_clock(seq, fields):
    t = keyed(rows("timing/time-faint-test"), "frame", "locator", "run")
    methods = ("net", "faint", "prf", "blank")
    require(len(t) == len(fields) * 7 * len(methods), "wrong timing count")
    peaks = {r["frame"]: int(r["peaks"]) for r in seq}
    out = {}
    for m in methods:
        times = []
        for f in fields:
            block = [t[f, m, str(i)] for i in range(1, 8)]
            require(all(int(r["peaks"]) == peaks[f] for r in block), "timed different peaks")
            times.append(1e3 * middle(block, "milliseconds") / peaks[f])
        out[m] = round(median(times), 8)
    return out


def report():
    locked = freeze.verify()
    index, solutions = plates(rows("plates-test"))
    primary = [index["hybrid", f] for f in FIELDS]
    pre = [r["frame"] for r in rows("gaia-test")]
    require(len(pre) == 16 and len(set(pre)) == 16, "wrong preselected fields")
    post = [r["frame"] for r in rows("gaia-extremes")]
    require(post == [r["frame"] for r in primary if float(r["grid_max"]) > 21], "wrong follow-up")
    records = rows("faint-test")
    variants = list(dict.fromkeys((r["map"], r["locator"]) for r in records))
    require(len(variants) == 12, "missing Gaia arm")
    extra = rows("extremes")
    diagnostic = {
        tag: gaia(
            [r for r in extra if r["region"] == tag],
            post,
            list(product(("hybrid", "header"), ("faint", "log"))),
        )
        for tag in ("square", "over_21")
    }
    return {
        "freeze_sha256": locked,
        "test_images": len(FIELDS),
        "reserved_associations": total(primary, "reserved"),
        "dim_associations": total(primary, "dim"),
        "hybrid_outside": [r["frame"] for r in primary if r["pass"] != "1"],
        "plate": solutions,
        "negative": controls(),
        "shape": shape(),
        "paired_hybrid_minus_geometric_arcsec": comparisons(index),
        "plate_clock": plates_clock(index),
        "gaia": gaia(records, pre, variants),
        "locator_us_per_peak": faint_clock(records, pre),
        "post_hoc": diagnostic,
    }


def encode(summary):
    return (json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("ascii")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, help="create a separate JSON file")
    p.add_argument(
        "--check", action="store_true", help="compare with the version in the repository"
    )
    args = p.parse_args()
    raw = encode(report())
    if args.output:
        plan.store(args.output, raw)
    if args.check:
        require(raw == SUMMARY.read_bytes(), "summary differs")
        print("Paired study and summary checked", plan.digest(raw))
    elif not args.output:
        print(raw.decode("ascii"), end="")


if __name__ == "__main__":
    main()
