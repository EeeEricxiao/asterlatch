"""Compare all Rust detector outputs against CPU PyTorch on development inputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import acquire, fingerprint, native, tensors


@torch.no_grad()
def check(data):
    model = tensors.restore(fingerprint.Fingerprint(), native.ROOT / "models/fingerprint.bin")
    total, delta, different, frames = 0, 0.0, 0, 0
    for role in ("train", "validation"):
        for f, r in zip(acquire.frames(role), acquire.receipts(role), strict=True):
            im = acquire.check(data, f, r).pixels
            row = native.detect(im).probes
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
