"""Small deterministic training utilities. Native weights are raw little-endian affine layers."""

from __future__ import annotations

import random

import numpy as np
import torch
from torch import nn

from .plan import digest, store


def seed(number):
    random.seed(number)
    np.random.seed(number)
    torch.manual_seed(number)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def choose(name):
    if name not in {"cpu", "cuda"}:
        raise ValueError("expected cpu or cuda")
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    return torch.device(name)


def affine(dims):
    layers = []
    for k, (a, b) in enumerate(zip(dims[:-1], dims[1:], strict=True)):
        if k:
            layers.append(nn.LeakyReLU(1 / 16))
        layers.append(nn.Linear(a, b))
    return nn.Sequential(*layers)


def encode(model):
    out = bytearray()
    for p in model.parameters():
        a = p.detach().cpu().numpy().astype("<f4", copy=False)
        if not np.isfinite(a).all():
            raise ValueError("nonfinite weight")
        out.extend(a.tobytes())
    return bytes(out)


def save(model, path):
    payload = encode(model)
    store(path, payload)
    print(path.name, len(payload) // 4, "parameters", digest(payload), flush=True)


@torch.no_grad()
def restore(model, path):
    n = sum(p.numel() for p in model.parameters())
    if path.stat().st_size != n * 4:
        raise ValueError("unexpected model size")
    a = np.frombuffer(path.read_bytes(), dtype="<f4")
    if not np.isfinite(a).all():
        raise ValueError("nonfinite weight")
    pos = 0
    for p in model.parameters():
        end = pos + p.numel()
        p.copy_(torch.from_numpy(a[pos:end].copy()).view_as(p))
        pos = end
    return model.eval()
