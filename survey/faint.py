"""Recover injected point sources on training skies. No sky coordinates are needed."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from . import backgrounds, centroid, prf, tensors
from .synthetic import Batch, Renderer

DIMS = (131, 128, 96, 48, 3)
SEED = 521
STEPS = 6000
SIZE = 2048


def log_peak(stamp):
    a = stamp[:, [39, 31, 41, 49]].clamp(1.0e-4, 1.0).log()
    lo, hi = a.chunk(2, dim=1)
    return ((lo - hi) / (2.0 * (lo + hi).clamp_max(-1.0e-6))).clamp(-0.5, 0.5)


def features(sensor, xy, stamp, peak, moment, vertex):
    image = stamp.clamp(-1.0, 1.0)
    wing = image.sign() * image.abs().sqrt() * 2.0
    core = image.reshape(-1, 9, 9)[:, 2:7, 2:7].flatten(1) * 3.0
    loc = (xy - 1023.5) / 1024.0
    chip = F.one_hot(sensor, num_classes=16).float()
    light = (peak.clamp(500, 5000) / 1500).log()
    return torch.cat(
        (wing, core, loc, chip, light, moment * 2, vertex * 2, (vertex - moment) * 5), dim=-1
    )


class Faint(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = tensors.affine(DIMS)

    def forward(self, sensor, xy, stamp, peak, moment):
        vertex = log_peak(stamp)
        raw = self.layers(features(sensor, xy, stamp, peak, moment, vertex))
        return vertex + 0.1 * raw[:, :2].clamp(-3, 3), (raw[:, 2] - 3.0).clamp(-6, -0.5)


@torch.no_grad()
def inject(renderer, rows, blank=False):
    """Place targets on unaltered cutouts. Return a selection mask to avoid GPU sync."""
    n = len(rows)
    sensor = rows[:, 0].long()
    xy = rows[:, 1:3]
    sky = rows[:, 3:].reshape(n, 13, 13)

    def rand(*shape):
        return torch.rand((n, *shape), device=rows.device)

    shift = rand(2) - 0.5
    response = renderer.render(sensor, xy, shift)
    smooth = F.avg_pool2d(response[:, None], 3, stride=1, padding=1).squeeze(1)
    star = torch.lerp(response, smooth, 0.155 * rand(1, 1) - 0.035).clamp_min(0)
    level = 550.0 * (10.0 ** rand(1, 1))
    image = star * (level / star.amax((1, 2), keepdim=True))
    noise = torch.randn_like(image) * (image / 1500.0 + 1.0).sqrt()
    # Blank-sky control uses identical detector positions, phases, perturbations and noise.
    signal = image + noise + (115.0 if blank else sky)
    center, v, height, moment = renderer.observe(signal)
    good = (
        (center.abs().amax(1) <= 1)
        & (height[:, 0] >= 550)
        & (height[:, 0] <= 5500)
        & (v[:, renderer.edge].amax(1) < 0.25)
        & (v.view(-1, 9, 9)[:, 1:8, 1:8].amax((1, 2)) <= 1)
    )
    return Batch(sensor, xy + center, v, height, moment, shift - center), good


def objective(prediction, log_scale, truth, good):
    err = (prediction - truth).square().sum(-1)
    t = 2 * log_scale + 2.5 * torch.log1p(err * torch.exp(-2 * log_scale) / 3.0)
    loss = t + 5.0 * (err + 1.0e-4).sqrt()
    return (good * loss).sum() / good.sum().clamp_min(1)


def fit(bank, skies, seed=SEED, blank=False, steps=STEPS, size=SIZE):
    tensors.seed(seed)
    renderer = Renderer(bank)
    net = Faint().to(bank.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.003, pct_start=0.08, total_steps=steps
    )
    for i in range(steps):
        ids = torch.randint(len(skies), (size,), device=bank.device)
        batch, good = inject(renderer, skies[ids], blank)
        pred, s = centroid.infer(net, batch)
        loss = objective(pred, s, batch.truth, good)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        scheduler.step()
        if (i + 1) % 750 == 0 or i + 1 == steps:
            print(
                "fit",
                i + 1,
                "/",
                steps,
                "loss",
                round(loss.item(), 5),
                "kept",
                int(good.sum()),
                flush=True,
            )
    return net.eval()


def filename(seed, blank):
    return ("blank" if blank else "faint") + f"-{seed}.bin"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("calibration", type=Path)
    p.add_argument("skies", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--blank", action="store_true")
    args = p.parse_args()
    device = tensors.choose(args.device)
    bank = torch.as_tensor(prf.bank(args.calibration), device=device)
    skies = torch.as_tensor(backgrounds.read(args.skies), device=device)
    net = fit(bank, skies, args.seed, args.blank)
    tensors.save(net, args.output / filename(args.seed, args.blank))


if __name__ == "__main__":
    main()
