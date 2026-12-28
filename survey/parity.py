"""Compare both Rust networks against CPU PyTorch on development inputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import acquire, centroid, fingerprint, native, tensors


@torch.no_grad()
def check(data):
    model = tensors.restore(fingerprint.Fingerprint(), native.ROOT / "models/fingerprint.bin")
    localizer = tensors.restore(centroid.Centroid(), native.ROOT / "models/centroid.bin")
    positions, worst = 0, 0.0
    total, delta, different, frames = 0, 0.0, 0, 0
    for role in ("train", "validation"):
        for f, r in zip(acquire.frames(role), acquire.receipts(role), strict=True):
            im = acquire.check(data, f, r).pixels
            pool = native.detect(im)
            row = pool.probes
            a = torch.from_numpy(pool.bright)
            ids = torch.full((len(a),), f.sensor, dtype=torch.long)
            pred, logs = localizer(ids, a[:, :2], a[:, 8:], a[:, 2:3], a[:, 6:8])
            scale = logs.exp()[:, None]
            w = ((0.12 - scale) / 0.06).clamp(0.0, 1.0)
            offset = a[:, 6:8] + w * (pred - a[:, 6:8])
            e = torch.cat([offset, pred, scale], dim=1).numpy()
            result = native.centroids(im, f.sensor)
            np.testing.assert_allclose(result, e, atol=4.0e-6, rtol=4.0e-6)
            worst = max(worst, float(np.abs(e - result).max()))
            positions += len(e)
            ref = model(*fingerprint.transform(torch.from_numpy(row))).numpy()
            scores = native.scores(im)
            np.testing.assert_allclose(scores, ref, atol=1e-4, rtol=3e-6)
            delta = max(delta, float(np.abs(ref - scores).max()))
            different += int(np.sum(ref.argmax(1) != scores.argmax(1)))
            if (
                ref.mean(axis=0, dtype=np.float64).argmax()
                != scores.mean(axis=0, dtype=np.float64).argmax()
            ):
                raise ValueError(f"detector disagreement on {f.name}")
            total += scores.size
            frames += 1
        print(role, "cumulative", positions, "centroids", worst, "max absolute", flush=True)
        print(
            role,
            "cumulative",
            frames,
            "frames",
            total,
            "scores",
            delta,
            "max absolute",
            different,
            "probe disagreements",
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    check(args.data)


if __name__ == "__main__":
    main()
