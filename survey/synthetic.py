"""Differentiable tensor operations for drawing stars from calibrated pixel responses.

These simulate training perturbations. They are not a physical noise or saturation
model of the TESS readout electronics.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F


def coordinates(n, device):
    axis = torch.arange(n, device=device) - n // 2
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    return torch.stack([x, y], dim=-1)


def weights(xy):
    # Science pixel centers are at 0..2047. The five exact node labels follow the MAT.
    t = ((xy.clamp(0, 2047) + (xy >= 1535).float()) / 512).floor().long().clamp(max=3)
    lo = t * 512 - (t == 3).long()
    z = (xy - lo) / (512.0 - (t == 2).float())
    return t, z.clamp(0, 1)


class Renderer:
    def __init__(self, bank):
        if bank.shape != (16, 5, 5, 9, 9, 13, 13):
            raise ValueError("unexpected response bank")
        self.device = bank.device
        # Interleave the phase axes as in the measured 117 × 117 fields.
        dense = bank.permute(0, 1, 2, 5, 3, 6, 4).contiguous().view(-1, 117, 117)
        # Half-pixel samples extend 0.5 sub-samples beyond the outermost wing.
        self.grid = F.pad(dense, (1, 1, 1, 1)).flatten()
        self.offsets = coordinates(13, self.device)
        self.delta = (self.offsets[..., 0] + 119 * self.offsets[..., 1]) * 9
        self.unit = coordinates(9, self.device).float()
        r = self.unit.abs().amax(-1)
        self.edge = (r == 4).flatten().nonzero().flatten()
        self.center = coordinates(5, self.device).float()

    def render(self, sensor, xy, shift):
        """Bilinear in field and in subpixel phase, including a continuous edge wrap."""
        ij, w = weights(xy)
        a = 59 - shift * 9
        base = a.floor().long()
        frac = a - base
        tx, ty = (v[:, None, None] for v in frac.unbind(-1))
        wx, wy = (v[:, None, None] for v in w.unbind(-1))
        node = sensor * 25 + ij[:, 1] * 5 + ij[:, 0]
        idx = (node * 119 * 119 + base[:, 1] * 119 + base[:, 0])[:, None, None] + self.delta

        def one(offset):
            k = idx + offset * 119 * 119
            low = torch.lerp(self.grid[k], self.grid[k + 1], tx)
            high = torch.lerp(self.grid[k + 119], self.grid[k + 120], tx)
            return torch.lerp(low, high, ty)

        return torch.lerp(torch.lerp(one(0), one(1), wx), torch.lerp(one(5), one(6), wx), wy)

    def perturb(self, image):
        """Random mild blur or sharpening, companions, clipping and charge spread."""
        n = len(image)

        def rand(*shape):
            return torch.rand((n, *shape), device=self.device)

        # Apply a 3 × 3 PSF perturbation around the measured shape.
        smooth = F.avg_pool2d(image[:, None], 3, stride=1, padding=1).squeeze(1)
        image = torch.lerp(image, smooth, 0.30 * rand(1, 1) - 0.075).clamp_min(0.0)
        # A second, different phase from the batch stands in for a nearby source.
        off = torch.randint(-4, 5, (n, 2), device=self.device)
        target = self.offsets[None] - off[:, None, None, :]
        ok = (target.abs() <= 6).all(-1)
        idx = target[..., 1] * 13 + target[..., 0] + 84
        other = image.roll(1, 0).flatten(1).gather(1, idx.clamp(0, 168).flatten(1)).view_as(image)
        ratio = 0.55 * rand(1, 1) ** 2 * (rand(1, 1) < 0.48)
        image = image + other * ok * ratio
        flux = 10.0 ** (4.15 + 1.85 * rand(1, 1))
        intensity = flux * image
        cap = 85000.0 + 32000.0 * rand(1, 1)
        for _ in range(3):
            excess = (intensity - cap).clamp_min(0.0)
            intensity = intensity - excess + 0.5 * (excess.roll(1, 1) + excess.roll(-1, 1))
        # Include a slowly varying sky and both absolute and signal-dependent noise.
        sky = 70.0 + 1500.0 * rand(1, 1) ** 3
        gradient = (self.offsets * (rand(1, 1, 2) - 0.5)).sum(-1)
        intensity = intensity + sky * (1.0 + 0.03 * gradient)
        noise = 2.0 + 8.0 * rand(1, 1) + intensity.sqrt() * 0.05
        return intensity + torch.randn_like(intensity) * noise

    def observe(self, signal):
        """Recenter on a local maximum and match the native lower-median convention."""
        n = len(signal)
        peak = signal[:, 4:9, 4:9].flatten(1).argmax(1)
        center = torch.stack([peak % 5, peak // 5], dim=-1) - 2
        rel = self.unit.long() + center[:, None, None, :]
        idx = (rel[..., 1] * 13 + rel[..., 0] + 84).flatten(1)
        patch = signal.flatten(1).gather(1, idx)
        ring = patch[:, self.edge]
        bg = ring.sort(dim=1).values[:, 15:16]
        height = (patch[:, 40:41] - bg).clamp_min(1.0)
        v = ((patch - bg) / height).clamp(-1.0, 2.0)
        mid = v.reshape(n, 9, 9)[:, 2:7, 2:7].clamp_min(0.0).square()
        m = (mid[..., None] * self.center).sum((1, 2)) / mid.sum((1, 2))[:, None].clamp_min(1.0e-8)
        return center.float(), v, height, m

    @torch.no_grad()
    def draw(self, n, noisy=True):
        sensor = torch.randint(16, (n,), device=self.device)
        xy = torch.rand((n, 2), device=self.device) * 2035.0 + 6
        shift = torch.rand((n, 2), device=self.device) - 0.5
        signal = self.render(sensor, xy, shift)
        im = self.perturb(signal) if noisy else signal * 1.0e5
        center, v, height, m = self.observe(im)
        return Batch(sensor, xy + center, v, height, m, shift - center)


@dataclass
class Batch:
    sensor: torch.Tensor
    xy: torch.Tensor
    stamp: torch.Tensor
    peak: torch.Tensor
    moment: torch.Tensor
    truth: torch.Tensor
