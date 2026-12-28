"""Generate training probes from original science pixels using the native library."""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import numpy as np

from . import acquire, native, plan


def path(root, role):
    if role not in ("train", "validation"):
        raise ValueError("development only")
    return root / f"{role}-probes.npy"


def extract(root, role):
    if role not in ("train", "validation"):
        raise ValueError("development only")
    frames = acquire.frames(role)
    output = []
    records = []
    for f, r in zip(frames, acquire.receipts(role), strict=True):
        im = acquire.check(root, f, r)
        pool = native.detect(im.pixels)
        if len(pool.probes) != native.PROBES:
            raise ValueError("development view has too few probes")
        output.append(pool.probes)
        records.append(
            {
                "frame": f.name,
                "accepted": pool.accepted,
                "probes": len(pool.probes),
                "bright": len(pool.bright),
            }
        )
    return np.stack(output).astype("<f4", copy=False), records


def read(root, role):
    x = np.load(path(root, role), allow_pickle=False)
    frames = acquire.frames(role)
    if (
        x.shape != (len(frames), native.PROBES, native.COLUMNS)
        or x.dtype != np.float32
        or not np.isfinite(x).all()
    ):
        raise ValueError("bad probe array")
    return x, np.array([f.sensor for f in frames], dtype=np.int64)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    for role in ("train", "validation"):
        file = path(args.output, role)
        a, rows = extract(args.data, role)
        f = io.BytesIO()
        np.save(f, a, allow_pickle=False)
        plan.store(file, f.getvalue())
        plan.store(file.with_suffix(".csv"), plan.table(rows, tuple(rows[0])))
        print(role, a.shape, plan.digest(f.getvalue()), flush=True)


if __name__ == "__main__":
    main()
