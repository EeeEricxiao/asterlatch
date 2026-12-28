"""Regenerate measured CSVs using the frozen weights, without downloading anything."""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
from pathlib import Path

from . import freeze, plan


def stages(data, root, full):
    cache = root / "cache"
    table = cache / "stars.acat"
    output = root / "records"
    binary = (
        Path(os.environ.get("CARGO_TARGET_DIR", freeze.ROOT / "target"))
        / "release"
        / ("asterlatch.exe" if os.name == "nt" else "asterlatch")
    )
    yield "catalog", data / "pilot", table
    for role in plan.SPLITS:
        yield "study", data, data / "pilot", table, output, role
        if role != "train":
            yield "variation", role, output, "--input", output
    yield "cli_audit", binary, data, table, "--batch", *plan.SPLITS
    yield "atlas", data, table, output / "atlas.csv"
    if not full:
        return
    model = cache / "weights"
    yield "weights", "copy", model
    yield "probes", data, cache
    yield "parity", data
    yield "injections", data, model, output / "injections.csv"
    for role in ("validation", "test"):
        extra = ("--test", data) if role == "test" else ()
        yield "shape_study", model, cache, output / f"shape-{role}.csv", *extra
        yield "transfer", data, table, output, role
    yield "extremes", "measure", data, table, output


def similar(a, b):
    # Counts, indices and sorted identifiers must be identical. Handle float
    # rounding separately without treating identifiers as approximate numbers.
    if a == b:
        return True
    if "." not in a or "." not in b:
        return False
    try:
        x, y = float(a), float(b)
    except ValueError:
        return False
    return math.isfinite(x) and math.isfinite(y) and abs(x - y) <= 1e-5


def differences(a, b):
    if a == b:
        return 0

    def read(raw):
        return plan.read_csv(raw, raw.splitlines()[0].decode("ascii").split(","))

    left, right = read(a), read(b)
    errors = 0
    for i, (r, s) in enumerate(zip(left, right, strict=True), 1):
        if list(r) != list(s):
            raise ValueError("different columns")
        for k, v in r.items():
            if not similar(v, s[k]):
                if errors < 3:
                    print("Different row", i, k, v, s[k], flush=True)
                errors += 1
    return errors


def compare(root, full):
    names = [
        "plates-train",
        "plates-validation",
        "plates-test",
        "pairs-validation",
        "pairs-test",
        "negatives-validation",
        "negatives-test",
        "atlas",
    ]
    if full:
        names += [
            "train-probes",
            "validation-probes",
            "injections",
            "shape-validation",
            "shape-test",
            "faint-validation",
            "faint-test",
            "extremes",
        ]
    for name in names:
        dest = root / ("cache" if name.endswith("-probes") else "records")
        file = name + ".csv"
        a = (plan.RECORDS / file).read_bytes()
        b = (dest / file).read_bytes()
        count = differences(a, b)
        yield {
            "file": file,
            "expected": plan.digest(a),
            "observed": plan.digest(b),
            "identical": int(a == b),
            "different_values": count,
        }


def run(data, output, full, exact):
    print("Development snapshot", freeze.verify(), flush=True)
    output.mkdir(parents=True, exist_ok=False)
    for name, *args in stages(data, output, full):
        print("\n---", name, *args, flush=True)
        subprocess.run([sys.executable, "-u", "-m", f"survey.{name}", *args], check=True)
    records = list(compare(output, full))
    plan.store(output / "comparison.csv", plan.table(records, tuple(records[0])))
    errors = sum(r["different_values"] for r in records)
    same = sum(r["identical"] for r in records)
    print(f"{same}/{len(records)} byte-identical tables, {errors} nonmatching values.")
    if errors or (exact and same != len(records)):
        raise SystemExit("Replay mismatch. Inspect comparison.csv and stage outputs.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path, help="new output directory")
    p.add_argument(
        "--plates-only", action="store_true", help="skip auxiliary models, PRF and Gaia checks"
    )
    p.add_argument(
        "--expect-exact", action="store_true", help="fail even on small rounding changes"
    )
    a = p.parse_args()
    run(a.data, a.output, not a.plates_only, a.expect_exact)


if __name__ == "__main__":
    main()
