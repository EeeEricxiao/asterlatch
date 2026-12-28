"""Train a permutation-invariant detector classifier on star shapes from southern fields."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from . import probes, tensors

SEEDS = (91, 92, 93)
STEPS = 1600
BATCH = 96
GROUP = 16
VARIANTS = ("spatial", "blind")
DIMS = {"spatial": (81, 64, 48, 160), "blind": (81, 96, 72, 16)}


def transform(data):
    p = (data[..., :2] - 1023.5) / 1024.0
    v = data[..., 8:].clamp(0.0, 1.0).sqrt() * 4.0
    return p, v


def basis(p):
    """Scaled tensor-product Legendre basis through total degree three."""

    def axis(z):
        sq = z * z
        return (torch.ones_like(z), 1.7 * z, 3 * sq - 1, z * (5 * sq - 3))

    a, b = (axis(z) for z in p.unbind(-1))
    return torch.stack([a[d - j] * b[j] for d in range(4) for j in range(d + 1)], dim=-1)


class Fingerprint(nn.Module):
    def __init__(self, kind="spatial"):
        super().__init__()
        self.spatial = kind == "spatial"
        self.layers = tensors.affine(DIMS[kind])

    def forward(self, p, v):
        raw = self.layers(v)
        if not self.spatial:
            return raw
        weights = basis(p)
        return (raw.unflatten(-1, (16, 10)) * weights.unsqueeze(-2)).sum(-1)


def fit(positions, stars, labels, kind, seed, steps=STEPS):
    """Only the same image supplies the GROUP patches in a bag."""
    tensors.seed(seed)
    device = stars.device
    net = Fingerprint(kind).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.004, total_steps=steps, pct_start=0.08)
    for _ in range(steps):
        ids = torch.randint(len(labels), (BATCH,), device=device)
        indices = torch.randint(stars.shape[1], (BATCH, GROUP), device=device)
        p = positions[ids[:, None], indices]
        v = stars[ids[:, None], indices]
        q = net(p, v + torch.randn_like(v) * 0.009)
        local = F.cross_entropy(q.flatten(0, 1), labels[ids].repeat_interleave(GROUP))
        pooled = F.cross_entropy(q.mean(1), labels[ids])
        loss = local + 0.35 * pooled
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sch.step()
    return net.eval()


def file(root, kind, seed):
    return root / f"fingerprint-{kind}-{seed}.bin"


def load(root, kind, seed):
    return tensors.restore(Fingerprint(kind), file(root, kind, seed))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()
    device = tensors.choose(args.device)
    data, y = probes.read(args.cache, "train")
    positions, stars = transform(torch.as_tensor(data, device=device))
    labels = torch.as_tensor(y, device=device)
    for seed in SEEDS:
        for kind in VARIANTS:
            net = fit(positions, stars, labels, kind, seed)
            tensors.save(net, file(args.output, kind, seed))


if __name__ == "__main__":
    main()
