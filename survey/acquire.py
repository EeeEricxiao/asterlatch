"""Cache checked MAST science prefixes and compare them to the study receipts."""

from __future__ import annotations

import argparse
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import ffi, plan

COLUMNS = ("name", "bytes", "sha256", "pixel_sha256", "quality", "nonfinite")


def path(root, frame):
    return root / plan.split(frame.sector) / (frame.name + ".fits-prefix")


def fetch(frame, size=None):
    count = ffi.NORMAL if size is None else size
    if not ffi.DATA_BYTES < count <= ffi.MAX_PREFIX or count % ffi.BLOCK:
        raise ValueError("invalid receipt length")
    data = plan.get(frame.key, count, last=count - 1)
    end = ffi.layout(data)[3] + ffi.DATA_BYTES
    if end > len(data) and size is None:
        data = plan.get(frame.key, end, last=end - 1)
    return data[:end]


def same(source, expected):
    if expected is not None and {k: str(v) for k, v in source.record().items()} != expected:
        raise ValueError(f"different image bytes or metadata for {source.frame.name}")


def check(root, frame, receipt=None, *, download=False):
    filename = path(root, frame)
    if filename.is_file():
        if filename.stat().st_size > ffi.MAX_PREFIX:
            raise ValueError(f"oversized image {frame.name}")
        source = ffi.parse(filename.read_bytes(), frame)
        same(source, receipt)
        return source
    if not download:
        raise FileNotFoundError(filename)
    data = fetch(frame, None if receipt is None else int(receipt["bytes"]))
    source = ffi.parse(data, frame)
    same(source, receipt)
    filename.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=filename.parent) as td:
        p = Path(td) / filename.name
        p.write_bytes(data)
        if filename.exists():
            raise FileExistsError(filename)
        os.replace(p, filename)
    return source


def frames(role):
    if role not in plan.SPLITS:
        raise ValueError("unsupported split")
    return [f for f in plan.plan() if plan.split(f.sector) == role]


def receipt_file(role):
    return plan.RECORDS / f"{role}-sources.csv"


def receipts(role):
    source = receipt_file(role)
    rows = plan.read_csv(source.read_bytes(), COLUMNS)
    if [r["name"] for r in rows] != [f.name for f in frames(role)]:
        raise ValueError(f"bad source records for {role}")
    return rows


def run(action, root, role, workers):
    if role == "test":
        if not (plan.RECORDS / "freeze.json").is_file():
            raise ValueError("freeze the development results before opening the northern campaign")
        from . import freeze

        freeze.verify()
    if action not in {"record", "download", "verify"} or workers not in range(1, 5):
        raise ValueError("expected a supported action and one to four workers")
    jobs = frames(role)
    if action == "record" and receipt_file(role).exists():
        raise ValueError("the study receipts already exist, use download or verify")
    expected = [None] * len(jobs) if action == "record" else receipts(role)

    def one(pair):
        frame, receipt = pair
        try:
            result = check(root, frame, receipt, download=action != "verify")
        except Exception as exc:
            raise ValueError(f"failed at {frame.key}") from exc
        return result.record()

    rows = []
    with ThreadPoolExecutor(workers) as pool:
        for item in pool.map(one, zip(jobs, expected, strict=True)):
            rows.append(item)
            if len(rows) % 4 == 0:
                print(role, len(rows), "/", len(jobs), item["name"], flush=True)
    body = plan.table(rows, COLUMNS)
    if action == "record":
        plan.store(root / receipt_file(role).name, body)
    elif body != receipt_file(role).read_bytes():
        raise ValueError("receipts differ")
    print(role, sum(r["bytes"] for r in rows), "bytes", plan.digest(body), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["verify", "download", "record"])
    p.add_argument("root", type=Path)
    p.add_argument("roles", choices=plan.SPLITS, nargs="+")
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    for role in args.roles:
        run(args.action, args.root, role, args.workers)


if __name__ == "__main__":
    main()
