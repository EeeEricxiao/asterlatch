"""A byte-level record of the development study before the northern pixel runs."""

from __future__ import annotations

import argparse
import json
import re
import subprocess

from . import plan, weights

ROOT = plan.RECORDS.parents[1]
LOCK = plan.RECORDS / "freeze.json"
# This inventory is fixed. Later reports, test observations, packaging, CLI
# ergonomics and the browser harness do not define the scientific comparison.
RUST = ["associate", "catalog", "center", "detect", "faint", "ffi", "fits", "geometry", "identity", "lib", "net", "optics", "orient", "pairs", "rotation", "sip", "solve"]
PYTHON = ["__init__", "acquire", "backgrounds", "catalog", "centroid", "cones", "corner", "faint", "ffi", "fingerprint", "freeze", "injections", "native", "optics", "parity", "plan", "prf", "prf_fit", "probes", "scoring", "shape_study", "sky", "speed", "study", "synthetic", "tensors", "transfer", "variation", "weights"]
RECORDS = ["calibration", "dates", "edge", "faint-validation", "gaia-validation", "injections", "negatives-validation", "optics-dev", "plates-train", "plates-validation", "shape-validation", "train-probes", "train-sources", "validation-probes", "validation-sources"]
AUXILIARY = {
    "train-probes.npy": "7973796a6c61331a74d238b29ebbfaae97255467b441b2cf1e222ef4d6e185f9",
    "stars.acat": "b2dfe8399e3e1cfdbf6ce9e62fdbe4f64e6f4c9a74f0d3c9022c6945c46ac527",
    "sky.npy": "0ff0be2825bd1371a9e4168e7b61b64bb64f9bbf6bd4985bd99d62f36d445d16",
}


def inventory():
    paths = [ROOT / "src" / f"{n}.rs" for n in RUST]
    paths += [ROOT / "survey" / f"{n}.py" for n in PYTHON]
    paths += [plan.RECORDS / f"{n}.csv" for n in RECORDS]
    paths += [ROOT / "survey" / f"{n}.md" for n in ("PROTOCOL", "EDGE", "TRANSFER")]
    paths += [path for _, path in weights.paths()]
    paths += [weights.ROOT / "optics.bin", ROOT / "Cargo.toml", ROOT / "Cargo.lock"]
    return {p.relative_to(ROOT).as_posix(): plan.digest(p.read_bytes()) for p in paths}


def auxiliary(path):
    if path.name not in AUXILIARY or plan.digest(path.read_bytes()) != AUXILIARY[path.name]:
        raise ValueError(f"unexpected derived input {path.name}")


def payload(revision):
    if not isinstance(revision, str) or not re.fullmatch("[a-f0-9]{40}", revision):
        raise ValueError("expected a full Git revision")
    data = {"format": 1, "revision": revision, "repo": inventory(), "local": AUXILIARY}
    return (json.dumps(data, indent=2, sort_keys=True) + "\n").encode("ascii")


def create():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT).decode("ascii").strip()

    if git("status", "--porcelain") or LOCK.exists():
        raise ValueError("record a committed clean development tree exactly once")
    if (plan.RECORDS / "test-sources.csv").exists():
        raise ValueError("test records already present")
    paths = inventory()
    if not paths.keys() <= set(git("ls-files").splitlines()):
        raise ValueError("untracked protocol inputs")
    plan.store(LOCK, payload(git("rev-parse", "HEAD")))


def verify():
    raw = LOCK.read_bytes()
    ref = json.loads(raw)
    actual = payload(ref["revision"])
    if raw != actual:
        changed = [p for p, h in inventory().items() if ref.get("repo", {}).get(p) != h]
        raise ValueError(f"development inputs changed {changed}")
    return plan.digest(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("verify", "create"), nargs="?", default="verify")
    args = p.parse_args()
    if args.action == "create":
        create()
    print(len(inventory()), "development files", verify())


if __name__ == "__main__":
    main()
