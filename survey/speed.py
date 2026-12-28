"""Interleaved, warm single-image timings of the CPU entry point."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from . import acquire, native, plan

FIELDS = ("frame", "method", "repeat", "slot", "ns", "status", "inliers", "template")
REPEATS = 3


def measure(data, table, role):
    if role == "test":
        from . import freeze

        freeze.verify()
        freeze.auxiliary(table)
    raw = table.read_bytes()
    rng = np.random.default_rng(18036)
    start = time.perf_counter_ns()
    with native.Index(raw) as index:
        opened = time.perf_counter_ns() - start
        print("index ms", round(opened / 1e6, 3), flush=True)
        for i, (f, r) in enumerate(zip(acquire.frames(role), acquire.receipts(role), strict=True)):
            image = acquire.check(data, f, r).pixels
            if i == 0:
                for method in native.METHODS:
                    index.solve(image, method)
            reference = {}
            for run in range(REPEATS):
                for pos, k in enumerate(rng.permutation(len(native.METHODS))):
                    m = native.METHODS[k]
                    a = time.perf_counter_ns()
                    out = index.solve(image, m)
                    dt = time.perf_counter_ns() - a
                    if run == 0:
                        reference[m] = out
                    elif reference[m].status != out.status or not np.array_equal(
                        reference[m].board, out.board
                    ):
                        raise ValueError("non-repeatable plate")
                    inliers = int(out.board[11]) if out.ok else 0
                    template = int(out.board[2]) if out.ok else ""
                    yield f.name, m, run + 1, pos + 1, dt, out.status, inliers, template
            if (i + 1) % 16 == 0:
                print(role, i + 1, f.name, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("table", type=Path)
    p.add_argument("role", choices=("test", "validation"))
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rows = list(measure(args.data, args.table, args.role))
    payload = plan.table((dict(zip(FIELDS, r, strict=True)) for r in rows), FIELDS)
    plan.store(args.output, payload)
    for m in native.METHODS:
        ms = np.array([r[4] for r in rows if r[1] == m]).reshape(-1, REPEATS) / 1e6
        print(m, np.quantile(np.median(ms, axis=1), [0.1, 0.5, 0.9]).round(3), "ms")


if __name__ == "__main__":
    main()
