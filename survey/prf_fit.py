"""Classical response fitting with free flux, free background and analytic phase slopes."""

from __future__ import annotations

import numpy as np

NODE = np.array([0.0, 512.0, 1024.0, 1535.0, 2047.0])


class StampField:
    """Interpolate one sensor's normalized early-mission responses."""

    def __init__(self, bank, sensor, xy):
        if sensor not in range(16) or bank.shape != (16, 5, 5, 9, 9, 13, 13):
            raise ValueError("invalid bank or sensor")
        if (
            xy.ndim != 2
            or xy.shape[1] != 2
            or not np.isfinite(xy).all()
            or np.any((xy < 0) | (xy > 2047))
        ):
            raise ValueError("invalid locations")
        self.grid = bank[sensor].transpose(0, 1, 4, 2, 5, 3).reshape(-1).astype(np.float64)
        left = np.searchsorted(NODE, xy, side="right").clip(1, 4) - 1
        w = (xy - NODE[left]) / (NODE[left + 1] - NODE[left])
        ix, iy = left.T
        tx, ty = w.T
        self.nodes = [((iy + j) * 5 + ix + i)[:, None] * 117**2 for j in range(2) for i in range(2)]
        self.weights = [
            ((ty if j else 1.0 - ty) * (tx if i else 1.0 - tx))[:, None]
            for j in range(2)
            for i in range(2)
        ]
        y, x = (np.indices((7, 7)) - 3).reshape(2, -1)
        self.basis = 9 * (117 * y + x)

    def sample(self, shift):
        """Return response and both partial derivatives on the inner 7 × 7 support."""
        if (
            shift.shape != (len(self.nodes[0]), 2)
            or not np.isfinite(shift).all()
            or np.max(np.abs(shift), initial=0) > 1.5
        ):
            raise ValueError("shift outside interpolation domain")
        point = 58.0 - 9.0 * shift
        base = np.floor(point).astype(np.int64)
        dx, dy = (point - base).T[:, :, None]
        idx = (base[:, 1] * 117 + base[:, 0])[:, None] + self.basis

        def plane(offset):
            return sum(
                w * self.grid[node + idx + offset]
                for node, w in zip(self.nodes, self.weights, strict=True)
            )

        a, b, c, d = plane(0), plane(1), plane(117), plane(118)
        above = a + (b - a) * dx
        below = c + (d - c) * dx
        response = above + (below - above) * dy
        gx = -9.0 * ((1.0 - dy) * (b - a) + dy * (d - c))
        gy = -9.0 * (below - above)
        return response, gx, gy


def fit(field, stamps, start, steps=8):
    """Gauss-Newton on intensity with bounded steps and robust residual weights."""
    if steps < 1 or stamps.shape != (len(start), 81):
        raise ValueError("invalid stamp batch")
    signal = stamps.reshape(-1, 9, 9)[:, 1:8, 1:8].reshape(-1, 49).astype(np.float64)
    if not np.isfinite(signal).all():
        raise ValueError("invalid intensities")
    xy = np.array(start, dtype=np.float64, copy=True)
    w = np.ones_like(signal)
    for i in range(steps):
        p, px, py = field.sample(xy)
        # Coefficients represent flux times x/y steps, flux and a constant background.
        matrix = np.stack([px, py, p, np.ones_like(p)], axis=-1)
        h = matrix.transpose(0, 2, 1) * w[:, None, :]
        lhs = h @ matrix + 1e-8 * np.eye(4)
        rhs = h @ signal[..., None]
        beta = np.linalg.solve(lhs, rhs)[:, :, 0]
        change = beta[:, :2] / np.maximum(beta[:, 2:3], 0.1)
        xy = (xy + change.clip(-0.25, 0.25)).clip(-1.0, 1.0)
        if i >= 2:
            residual = signal - (matrix @ beta[..., None])[:, :, 0]
            w = np.minimum(1.0, 0.04 / np.maximum(np.abs(residual), 1.0e-9))
    return xy
