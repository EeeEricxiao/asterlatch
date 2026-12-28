"""Replay all training branches and compare their bytes to the pre-test snapshot."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from . import freeze, plan, weights


def stages(data, root, device):
    model = root / "weights"
    cache = root / "cache"
    prf = data / "prf"
    skies = cache / "sky.npy"
    yield "catalog", data / "pilot", cache / "stars.acat"
    yield "probes", data, cache
    yield "optics", data, model / "optics.npy", "--diagnostics", cache / "optics-dev.csv"
    yield "backgrounds", data, skies
    yield "fingerprint", cache, model, "--device", device
    yield "centroid", prf, model, "--device", device
    for seed in (521, 522, 523):
        for extra in ((), ("--blank",)):
            yield "faint", prf, skies, model, "--device", device, "--seed", str(seed), *extra
    yield "shape_study", model, cache, cache / "shape-validation.csv"
    yield "injections", data, model, cache / "injections.csv"


def expectations():
    for name, path in weights.paths():
        yield f"weights/{name}", plan.digest(path.read_bytes())
    yield "weights/optics.bin", plan.digest((weights.ROOT / "optics.bin").read_bytes())
    for name, digest in freeze.AUXILIARY.items():
        yield f"cache/{name}", digest
    for name in (
        "optics-dev",
        "train-probes",
        "validation-probes",
        "shape-validation",
        "injections",
    ):
        yield f"cache/{name}.csv", plan.digest((plan.RECORDS / f"{name}.csv").read_bytes())


def compare(root):
    for name, expected in expectations():
        got = plan.digest((root / name).read_bytes())
        yield {
            "file": name,
            "expected": expected,
            "observed": got,
            "identical": int(expected == got),
        }


def run(data, root, device, exact):
    print("Baseline", freeze.verify(), flush=True)
    root.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    # Separate processes reproduce the standalone entry points and reset RNG, CUDA and thread pools.
    for name, *args in stages(data, root, device):
        print(f"\n--- {name}", *args, flush=True)
        subprocess.run([sys.executable, "-u", "-m", f"survey.{name}", *args], check=True, env=env)
    rows = list(compare(root))
    plan.store(root / "comparison.csv", plan.table(rows, tuple(rows[0])))
    for row in rows:
        if not row["identical"]:
            print("Bytes differ", row["file"])
    count = sum(row["identical"] for row in rows)
    print(f"{count}/{len(rows)} byte-identical files. Comparisons in {root / 'comparison.csv'}")
    if count != len(rows) and exact:
        raise SystemExit("Exact replay failed. Platform, BLAS, GPU and PyTorch builds matter.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path, help="verified train/, validation/, prf/ and pilot/ inputs")
    p.add_argument("output", type=Path, help="new directory for models, caches and comparison.csv")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument(
        "--expect-exact", action="store_true", help="require byte identity (same training stack)"
    )
    a = p.parse_args()
    run(a.data, a.output, a.device, a.expect_exact)


if __name__ == "__main__":
    main()
