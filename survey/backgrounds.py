"""Build a bank of 13 × 13 observed backgrounds from training pixels alone."""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import numpy as np

from . import acquire, plan

PER_IMAGE = 1024
SEED = 62041
COLUMNS = 3 + 13 * 13


def draw(image, sensor, seed):
    if image.shape != (2048, 2048) or sensor not in range(16):
        raise ValueError("expected a trimmed plane and a detector")
    rng = np.random.default_rng(seed)
    xy = rng.integers(6, 2042, (PER_IMAGE, 2), dtype=np.int64)
    axis = np.arange(-6, 7)
    p = image[
        xy[:, 1, None, None] + axis[None, :, None], xy[:, 0, None, None] + axis[None, None, :]
    ]
    row = np.empty((len(xy), COLUMNS), np.float32)
    row[:, 0] = sensor
    row[:, 1:3] = xy
    row[:, 3:] = p.reshape(len(xy), -1)
    return row


def build(data):
    frames = acquire.frames("train")
    output = np.empty((len(frames), PER_IMAGE, COLUMNS), np.float32)
    for j, (frame, row) in enumerate(zip(frames, acquire.receipts("train"), strict=True)):
        obs = acquire.check(data, frame, row)
        output[j] = draw(obs.pixels, frame.sensor, SEED + j)
    return output.reshape(-1, COLUMNS)


def read(file):
    a = np.load(file, allow_pickle=False)
    if (
        a.shape != (len(acquire.frames("train")) * PER_IMAGE, COLUMNS)
        or a.dtype != np.float32
        or not np.isfinite(a).all()
    ):
        raise ValueError("bad injection backgrounds")
    expected = np.repeat([f.sensor for f in acquire.frames("train")], PER_IMAGE)
    if np.any(a[:, 0] != expected) or (a[:, 1:3] < 6).any() or (a[:, 1:3] >= 2042).any():
        raise ValueError("bad training labels")
    return a


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    values = build(args.data)
    stream = io.BytesIO()
    np.save(stream, values.astype("<f4", copy=False), allow_pickle=False)
    plan.store(args.output, stream.getvalue())
    print(len(values), "training patches", plan.digest(stream.getvalue()))


if __name__ == "__main__":
    main()
