"""Materialize or compare the complete set of frozen training outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import plan

ROOT = plan.RECORDS.parents[1] / "models"


def paths():
    yield "centroid-313.bin", ROOT / "centroid.bin"
    for seed in (91, 92, 93):
        for kind in ("spatial", "blind"):
            name = f"fingerprint-{kind}-{seed}.bin"
            yield (
                name,
                ROOT / "fingerprint.bin"
                if (seed, kind) == (91, "spatial")
                else ROOT / "controls" / name,
            )
    for seed in (521, 522, 523):
        for key in ("faint", "blank"):
            name = f"{key}-{seed}.bin"
            if seed == 521:
                yield (
                    name,
                    ROOT / "faint.bin" if key == "faint" else ROOT / "controls" / "blank.bin",
                )
            else:
                yield name, ROOT / "controls" / name


def check(root, write=False):
    for name, path in paths():
        target = root / name
        raw = path.read_bytes()
        if write:
            plan.store(target, raw)
        if target.read_bytes() != raw:
            raise ValueError(f"weight mismatch for {name}")
        print(plan.digest(raw), name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("copy", "check"))
    p.add_argument("weights", type=Path)
    args = p.parse_args()
    check(args.weights, write=args.action == "copy")


if __name__ == "__main__":
    main()
