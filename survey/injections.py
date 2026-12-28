"""Score known injected phases on the 48 validation skies, always on CPU."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import acquire, backgrounds, centroid, faint, native, plan, prf, prf_fit, tensors
from .synthetic import Renderer

SEEDS = (521, 522, 523)
FIELDS = (
    "frame",
    "method",
    "draws",
    "kept",
    "p50_pixel",
    "p95_pixel",
    "p99_pixel",
    "over_0_2",
    "rank_half_p50",
    "rank_half_p95",
)


def row(name, method, truth, pred, good, rank=None):
    d = (truth[good] - pred[good]).norm(dim=1).numpy()
    if not len(d) or not np.isfinite(d).all():
        raise ValueError("missing or invalid injection result")
    values = [
        name,
        method,
        len(truth),
        len(d),
        *(f"{q:.8f}" for q in np.quantile(d, [0.5, 0.95, 0.99])),
        int((d > 0.2).sum()),
    ]
    if rank is None:
        values += ["", ""]
    else:
        idx = np.argsort(rank[good].numpy(), kind="stable")[: (len(d) + 1) // 2]
        values += [f"{q:.8f}" for q in np.quantile(d[idx], [0.5, 0.95])]
    return dict(zip(FIELDS, values, strict=True))


@torch.no_grad()
def evaluate(name, sensor, bank, batch, good, net, models):
    v = batch.stamp
    xy = batch.xy
    truth = batch.truth
    moment = batch.moment
    vertex = faint.log_peak(v)
    yield row(name, "moment", truth, moment, good)
    yield row(name, "log", truth, vertex, good)
    field = prf_fit.StampField(bank, sensor, xy.numpy())
    fit = prf_fit.fit(field, v.numpy(), vertex.numpy())
    yield row(name, "prf", truth, torch.as_tensor(fit), good)
    pos, s = centroid.infer(net, batch)
    w = ((0.12 - s.exp()[:, None]) / 0.06).clamp(0, 1)
    yield row(name, "net", truth, moment + w * (pos - moment), good, s)
    for key, model in models.items():
        pos, s = centroid.infer(model, batch)
        yield row(name, key, truth, pos, good, s)


def run(root, weights):
    torch.set_num_threads(1)
    bank = prf.bank(root / "prf")
    renderer = Renderer(torch.from_numpy(bank))
    net = tensors.restore(centroid.Centroid(), native.ROOT / "models/centroid.bin")
    models = {}
    for seed in SEEDS:
        for blank in (False, True):
            file = weights / faint.filename(seed, blank)
            models[file.stem] = tensors.restore(faint.Faint(), file)
    tensors.seed(32185)
    for j, (frame, r) in enumerate(
        zip(acquire.frames("validation"), acquire.receipts("validation"), strict=True)
    ):
        obs = acquire.check(root, frame, r)
        rows = backgrounds.draw(obs.pixels, frame.sensor, 10873 + j)
        batch, good = faint.inject(renderer, torch.from_numpy(rows))
        yield from evaluate(frame.name, frame.sensor, bank, batch, good, net, models)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    records = list(run(args.data, args.weights))
    data = plan.table(records, FIELDS)
    plan.store(args.output, data)
    print(len(records), "records", plan.digest(data))
    for key in dict.fromkeys(r["method"] for r in records):
        keep = [r for r in records if r["method"] == key]
        print(
            key,
            sum(int(r["kept"]) for r in keep),
            "p50 / p95 / p99",
            np.median([[float(r[k]) for k in FIELDS[4:7]] for r in keep], axis=0).round(5),
            "above 0.2 pixel",
            sum(int(r["over_0_2"]) for r in keep),
        )


if __name__ == "__main__":
    main()
