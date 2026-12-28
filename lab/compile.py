"""Build both dependency-free crates with checkout-relative source paths."""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

from survey import plan

from . import build

ROOT = build.LAB.parent
TARGET = "wasm32-unknown-unknown"


def compile_module():
    # Cargo normally passes the absolute source of a path dependency to rustc.
    # Even remapping it via RUSTFLAGS can affect the order of emitted functions.
    # Use the two relative crate roots for this standalone release target.
    out = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "lab/wasm/target")).resolve()
    module = out / TARGET / "release/asterlatch_lab.wasm"
    module.parent.mkdir(parents=True, exist_ok=True)
    rustc = [
        "rustc",
        "--edition=2024",
        "--target",
        TARGET,
        "-Copt-level=3",
        "-Ccodegen-units=1",
        "-Cpanic=abort",
    ]
    with tempfile.TemporaryDirectory(dir=module.parent) as folder:
        dep = Path(folder) / "libasterlatch_core.rlib"
        product = Path(folder) / module.name
        subprocess.run(
            [*rustc, "--crate-type=rlib", "--crate-name=asterlatch_core", "src/lib.rs", "-o", dep],
            check=True,
            cwd=ROOT,
        )
        subprocess.run(
            [
                *rustc,
                "--crate-type=cdylib",
                "--crate-name=asterlatch_lab",
                "-Clto",
                "-Cstrip=symbols",
                "--extern",
                f"core_sky={dep}",
                "lab/wasm/src/lib.rs",
                "-o",
                product,
            ],
            check=True,
            cwd=ROOT,
        )
        raw = product.read_bytes()
        build.verify_wasm(raw)
        product.replace(module)
    print(module, len(raw), plan.digest(raw))
    return module


if __name__ == "__main__":
    compile_module()
