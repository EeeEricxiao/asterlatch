"""Measure detector identity using equal star budgets per image."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import acquire, fingerprint, native, plan, probes

BUDGETS = (1, 4, 16, 64, 512)
KEYS = ("method", "seed", "frame", "probes", "budget", "correct", "groups", "winner")


def schedule(probe_count, sector, sensor):
    """One fixed random partition per frame, shared across all methods and seeds."""
    rng = np.random.default_rng(7919 * sector + sensor)
    return rng.permutation(probe_count)


def template_fit(items, labels):
    """Mean root-transformed PSF in each of 64 spatial cells per detector."""
    pixels = (items[..., :2] // 256).astype(np.int32)
    cell = pixels[..., 1] * 8 + pixels[..., 0]
    bands = np.arange(64)
    if cell.shape[1] != 512 or not np.all(np.sort(cell, axis=1) == np.repeat(bands, 8)):
        raise ValueError("incomplete training coverage")
    v = np.sqrt(np.clip(items[..., 8:], 0, 1)) * 4.0
    if not np.array_equal(cell, np.sort(cell, axis=1)):
        raise ValueError("wrong cell order")
    return np.stack(
        [
            v[labels == idx].reshape(-1, 64, 8, 81).mean(axis=(0, 2), dtype=np.float64)
            for idx in range(16)
        ]
    )


def templates(bank, row):
    coords = (row[:, :2] // 256).astype(np.int32)
    x = np.sqrt(np.clip(row[:, 8:], 0, 1)) * 4.0
    means = bank[:, coords[:, 1] * 8 + coords[:, 0]]
    return -np.square(means - x).sum(-1).T


def scores(method, seed, f, logits):
    if logits.ndim != 2 or logits.shape[1] != 16 or not np.isfinite(logits).all():
        raise ValueError("invalid detector predictions")
    n = len(logits)
    order = schedule(n, f.sector, f.sensor)
    for k in BUDGETS:
        groups = n // k
        if not groups:
            continue
        pred = (
            logits[order[: groups * k]]
            .reshape(groups, k, 16)
            .mean(axis=1, dtype=np.float64)
            .argmax(-1)
        )
        yield (method, seed, f.name, n, k, int((pred == f.sensor).sum()), groups, "")
    # If extraction returns <512 probes, the all-probe result is still recorded.
    winner = int(logits.mean(axis=0, dtype=np.float64).argmax()) if n else -1
    yield (method, seed, f.name, n, "all", int(winner == f.sensor), 1, winner)


@torch.no_grad()
def evaluate_frame(models, bank, row, f):
    yield from scores("templates", "", f, templates(bank, row))
    p, v = fingerprint.transform(torch.from_numpy(row))
    for (method, seed), model in models.items():
        yield from scores(method, seed, f, model(p, v).numpy())
    # Break only the association between the shape and its position.
    order = schedule(len(row), f.sector, f.sensor)
    for seed in fingerprint.SEEDS:
        aware = models["spatial", seed]
        yield from scores("shuffled", seed, f, aware(p[order], v).numpy())


def evaluate(weights, cache, role, data=None):
    if role == "test":
        from . import freeze
        from .weights import check

        freeze.verify()
        check(weights)
        freeze.auxiliary(probes.path(cache, "train"))
    bank = template_fit(*probes.read(cache, "train"))
    models = {
        (k, seed): fingerprint.load(weights, k, seed)
        for seed in fingerprint.SEEDS
        for k in fingerprint.VARIANTS
    }
    if role == "validation":
        matrix, _ = probes.read(cache, role)
        for f, row in zip(acquire.frames(role), matrix, strict=True):
            yield from evaluate_frame(models, bank, row, f)
    elif role == "test":
        for f, r in zip(acquire.frames(role), acquire.receipts(role), strict=True):
            row = native.detect(acquire.check(data, f, r).pixels).probes
            yield from evaluate_frame(models, bank, row, f)
    else:
        raise ValueError("unknown role")


def display(rows):
    for method, seed in dict.fromkeys(r[:2] for r in rows):
        summary = []
        for k in (*BUDGETS, "all"):
            results = [(r[5], r[6]) for r in rows if r[:2] == (method, seed) and r[4] == k]
            if results:
                a, b = np.sum(results, axis=0)
                summary.append(f"{k} {a}/{b} ({100 * a / b:.2f}%)")
        print(method, seed, " · ".join(summary))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--test", type=Path, metavar="DATA", help="run the frozen northern experiment")
    args = p.parse_args()
    torch.set_num_threads(1)
    role = "test" if args.test else "validation"
    rows = list(evaluate(args.weights, args.cache, role, args.test))
    records = (dict(zip(KEYS, r, strict=True)) for r in rows)
    plan.store(args.output, plan.table(records, KEYS))
    display(rows)


if __name__ == "__main__":
    main()
