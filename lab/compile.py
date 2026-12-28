"""Build the WebAssembly release without embedding checkout paths in diagnostics."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from survey import plan

from . import build

ROOT = build.LAB.parent
TARGET = "wasm32-unknown-unknown"


def compile_module():
    env = os.environ.copy()
    flags = "CARGO_ENCODED_RUSTFLAGS"
    inherited = env[flags].split("\x1f") if flags in env else env.get("RUSTFLAGS", "").split()
    # A path dependency normally uses the absolute path in Rust location strings.
    # The encoded form keeps the remapping intact even with spaces in the path.
    env[flags] = "\x1f".join([*filter(None, inherited), f"--remap-path-prefix={ROOT}=asterlatch"])
    out = Path(env.get("CARGO_TARGET_DIR", ROOT / "lab/wasm/target")).resolve()
    subprocess.run(
        [
            "cargo",
            "build",
            "--locked",
            "--release",
            "--offline",
            "--target",
            TARGET,
            "--manifest-path",
            ROOT / "lab/wasm/Cargo.toml",
            "--target-dir",
            out,
        ],
        check=True,
        env=env,
        cwd=ROOT,
    )
    module = out / TARGET / "release/asterlatch_lab.wasm"
    raw = module.read_bytes()
    build.verify_wasm(raw)
    print(module, len(raw), plan.digest(raw))
    return module


if __name__ == "__main__":
    compile_module()
