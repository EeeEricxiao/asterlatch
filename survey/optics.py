"""Learn a detector-specific polynomial and a cheaper two-template control."""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import numpy as np

from . import acquire, plan, sky

SAMPLES = 23
CHECK = 33
MODEL_SHAPE = (18, len(sky.POWERS), 2)


def learn(samples, targets, sensors):
    """Pool directions first so one bad high-order solution cannot dominate a lens."""
    labels = np.asarray(sensors)
    targets = np.asarray(targets)
    if (
        labels.ndim != 1
        or set(labels) != set(range(16))
        or targets.shape != (len(labels), len(samples), 2)
        or not np.isfinite(targets).all()
        or len(set(np.bincount(labels))) != 1
    ):
        raise ValueError("expected balanced optical measurements of all detectors")
    result = []
    for n in (16, 2):
        for i in range(n):
            target = np.median(targets[labels % n == i], axis=0)
            result.append(sky.fit(samples, target))
    return np.stack(result)


def training(root):
    # No choice of role on this path. Training never opens a validation header.
    p = sky.grid(SAMPLES)
    frames = acquire.frames("train")
    targets = []
    for f, receipt in zip(frames, acquire.receipts("train"), strict=True):
        ref = sky.Reference(acquire.check(root, f, receipt).metadata)
        targets.append(ref.tangent(p))
    return learn(p, targets, [f.sensor for f in frames])


def encode(coeff):
    a = np.asarray(coeff, dtype="<f8")
    if a.shape != MODEL_SHAPE or not np.isfinite(a).all() or np.any(a[:, 0, 1] != 0):
        raise ValueError("invalid optical model")
    out = io.BytesIO()
    np.save(out, a, allow_pickle=False)
    return out.getvalue()


def development(root, role, coeff):
    """Oracle diagnostics only. The detector id and central orientation are known here."""
    if role not in ("train", "validation"):
        raise ValueError("development only")
    points = sky.grid(CHECK)
    x = sky.design(points)
    for f, r in zip(acquire.frames(role), acquire.receipts(role), strict=True):
        source = acquire.check(root, f, r)
        ref = sky.Reference(source.metadata)
        reference = ref.at(points)
        record = {"frame": f.name, "quality": r["quality"]}
        for name, index in (("mirror", 16 + f.sensor % 2), ("sensor", f.sensor)):
            prediction = sky.unproject(x @ coeff[index], ref.axes)
            e = sky.separation(prediction, reference)
            for key, q in (("p50", 0.50), ("p95", 0.95), ("max", 1)):
                record[f"{name}_{key}_arcsec"] = f"{np.quantile(e, q):.6f}"
        yield record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--diagnostics", type=Path)
    args = p.parse_args()
    coeff = training(args.data)
    payload = encode(coeff)
    plan.store(args.output, payload)
    plan.store(args.output.with_suffix(".bin"), coeff.astype("<f8", copy=False).tobytes())
    print("Optics", plan.digest(payload), flush=True)
    if args.diagnostics:
        rows = []
        for role in ("train", "validation"):
            scores = list(development(args.data, role, coeff))
            rows.extend(scores)
            for method in ("mirror", "sensor"):
                field = f"{method}_p95_arcsec"
                e = np.array([float(s[field]) for s in scores])
                print(
                    role,
                    method,
                    len(scores),
                    "p95 arcsec median · p90 · worst",
                    np.quantile(e, [0.5, 0.9, 1]).round(4),
                    flush=True,
                )
        plan.store(args.diagnostics, plan.table(rows, tuple(rows[0])))


if __name__ == "__main__":
    main()
