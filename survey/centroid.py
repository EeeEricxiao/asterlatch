"""Learn a residual position and a joint noise scale from randomized TESS star patches."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from . import prf, tensors
from .synthetic import Renderer

DIMS = (102, 96, 64, 32, 3)
STEPS = 4000
SIZE = 1536
SEED = 313


def features(sensor, xy, stamp, peak, moment):
    # 81 stamp, 2 location, 16 detector identity, 1 brightness, 2 classical centroid.
    image = stamp.clamp(0.0, 1.0).sqrt() * 3.0
    location = (xy - 1023.5) / 1024.0
    hardware = F.one_hot(sensor, num_classes=16).float()
    amplitude = (peak / 100000.0).clamp(0, 1.5)
    return torch.cat((image, location, hardware, amplitude, moment * 2.0), dim=-1)


class Centroid(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = tensors.affine(DIMS)

    def forward(self, sensor, xy, stamp, peak, moment):
        raw = self.layers(features(sensor, xy, stamp, peak, moment))
        prediction = moment + 0.1 * raw[..., :2].clamp(-4.0, 4.0)
        log_scale = (raw[..., 2] - 3.0).clamp(-5.8, -0.5)
        return prediction, log_scale


def objective(prediction, log_scale, truth):
    # Isotropic bivariate Student t, three degrees of freedom. Constants cancel.
    squared = (prediction - truth).square().sum(dim=-1)
    scaled = squared * torch.exp(-2 * log_scale)
    return (2 * log_scale + 2.5 * torch.log1p(scaled / 3.0)).mean()


def infer(net, batch):
    return net(batch.sensor, batch.xy, batch.stamp, batch.peak, batch.moment)


def fit(bank, seed=SEED, steps=STEPS, size=SIZE):
    tensors.seed(seed)
    renderer = Renderer(bank)
    net = Centroid().to(bank.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.0035, pct_start=0.08, total_steps=steps
    )
    for i in range(steps):
        batch = renderer.draw(size)
        pred, s = infer(net, batch)
        loss = objective(pred, s, batch.truth)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        scheduler.step()
        if (i + 1) % 500 == 0 or i + 1 == steps:
            print("fit", i + 1, "/", steps, "objective", round(loss.item(), 5), flush=True)
    return net.eval()


@torch.no_grad()
def check(model, bank):
    tensors.seed(1024)
    renderer = Renderer(bank)
    for noisy in (False, True):
        rows = []
        for _ in range(16):
            batch = renderer.draw(1024, noisy)
            pos, logs = infer(model, batch)
            rows.append(
                torch.stack(
                    [
                        (batch.moment - batch.truth).norm(dim=1),
                        (pos - batch.truth).norm(dim=1),
                        logs.exp(),
                    ],
                    dim=1,
                ).cpu()
            )
        a = torch.cat(rows)
        print(
            "simulation",
            "perturbed" if noisy else "clean",
            "p50 and p95 for moments, network, scale",
        )
        print(torch.quantile(a, torch.tensor([0.5, 0.95]), dim=0).numpy().round(6), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("calibration", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()
    device = tensors.choose(args.device)
    bank = torch.as_tensor(prf.bank(args.calibration), device=device)
    net = fit(bank, seed=args.seed)
    path = args.output / f"centroid-{args.seed}.bin"
    tensors.save(net, path)
    check(net, bank)


if __name__ == "__main__":
    main()
