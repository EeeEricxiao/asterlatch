"""Build a portable CLI ZIP and run the extracted executable on both sample layouts."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import platform
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from survey import plan

from . import assets

ROOT = Path(__file__).resolve().parents[1]
VERSION = tomllib.loads((ROOT / "Cargo.toml").read_text("utf8"))["package"]["version"]
EXE = "asterlatch.exe" if sys.platform == "win32" else "asterlatch"


def target():
    system = {"win32": "windows", "darwin": "macos", "linux": "linux"}[sys.platform]
    arch = platform.machine().lower()
    cpu = {"x86_64": "x86_64", "amd64": "x86_64", "arm64": "aarch64", "aarch64": "aarch64"}[arch]
    return f"{system}-{cpu}"


def artifact_name():
    return f"asterlatch-{VERSION}-{target()}"


def instructions():
    binary = ".\\asterlatch.exe" if sys.platform == "win32" else "./asterlatch"
    return f"""AsterLatch {VERSION}    {target()}

Extract the archive first. Keep stars.acat beside the executable.
From this folder, open a terminal and run

  {binary} --help
  {binary} solve observation.fits --out plate --fits --sources

Use a new output directory for every run. Supported inputs are calibrated
prime-mission TESS float32 FFIs or trimmed 2048 x 2048 science images.
Queries use zero-based science pixels. Coordinates are in degrees.
A successful fit still needs independent verification for scientific use.

For a complete example, download s0007-2-3.f32 from the same release.
This is the header-free TESS validation array used in the interactive lab.

  {binary} solve --raw-f32 s0007-2-3.f32 --out sample --fits --sources

Expect camera 2, CCD 3, center near (121.029055, -15.969653) degrees
and 202 registration inliers. Read sample/summary.json, sample/ties.csv
and sample/sources.csv or open sample/science.fits in a FITS viewer.

Guide and format     https://github.com/EeeEricxiao/asterlatch/blob/v{VERSION}/docs/usage.md
Study and controls   https://github.com/EeeEricxiao/asterlatch/blob/v{VERSION}/survey/RESULTS.md
License              MIT for source and trained models. See LICENSE.
Data                 HYG v4.1 by David Nash, The Astronomy Nexus.
                     EeeEricxiao adapted the star data for this solver.
                     stars.acat is separately licensed CC BY-SA 4.0.
                     https://creativecommons.org/licenses/by-sa/4.0/
                     TESS sample from NASA via MAST. See DATA.md.
""".encode()


def archive(exe, table):
    if plan.digest(table) != assets.CHECKSUM:
        raise ValueError("wrong catalog for distribution")
    files = {
        EXE: exe,
        "stars.acat": table,
        "LICENSE": (ROOT / "LICENSE").read_bytes(),
        "DATA.md": (ROOT / "DATA.md").read_bytes(),
        "README.txt": instructions(),
    }
    files["SHA256SUMS"] = "".join(
        f"{plan.digest(raw)}  {name}\n" for name, raw in files.items()
    ).encode("ascii")
    buf = io.BytesIO()
    with ZipFile(buf, "w", compression=ZIP_DEFLATED) as out:
        for name, raw in files.items():
            entry = ZipInfo(f"{artifact_name()}/{name}", date_time=(2026, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = (0o100755 if name == EXE else 0o100644) << 16
            out.writestr(entry, raw, compress_type=ZIP_DEFLATED, compresslevel=9)
    return buf.getvalue()


def check(payload, prefix):
    """Only extracts an archive created in memory by the current build."""
    raw = assets.unpack(assets.get(prefix))
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        with ZipFile(io.BytesIO(payload)) as z:
            if z.testzip() is not None:
                raise ValueError("damaged archive")
            z.extractall(root)
        product = root / artifact_name()
        for line in (product / "SHA256SUMS").read_text("ascii").splitlines():
            digest, name = line.split("  ", 1)
            if plan.digest((product / name).read_bytes()) != digest:
                raise ValueError("bad file digest " + name)
        exe = product / EXE
        exe.chmod(0o755)

        def run(*args, code=0):
            job = subprocess.run([exe, *args], capture_output=True, cwd=root, timeout=90)
            if job.returncode != code:
                raise RuntimeError(f"{job.returncode} {job.stderr[:200]!r}")
            return job.stdout

        if run("--version").strip() != f"asterlatch {VERSION}".encode("ascii"):
            raise ValueError("binary version mismatch")
        sample = root / "sample.f32"
        sample.write_bytes(raw)
        args = [
            "solve",
            "--raw-f32",
            sample,
            "--out",
            "result",
            "--fits",
            "--sources",
            "--pixel",
            "1023.5",
            "1023.5",
            "--radec",
            "121.66",
            "-17.29",
        ]
        headerless = json.loads(run(*args))
        full = json.loads(run("solve", "--require-checksum", prefix.resolve()))
        for info in (headerless, full):
            if (info["camera"], info["ccd"], info["ties"], info["inliers"]) != (2, 3, 202, 202):
                raise ValueError("unexpected sample registration")
            if math.dist(info["center_deg"], [121.029054706, -15.969653405]) > 1e-6:
                raise ValueError("unexpected boresight")
        if (
            headerless["checked"]
            or not full["checked"]
            or headerless["center_deg"] != full["center_deg"]
        ):
            raise ValueError("the lossless crop must yield the same solution")
        if (
            headerless["pixel_to_deg"] != [full["center_deg"]]
            or math.dist(headerless["deg_to_pixel"][0], [882.42649, 1231.25445]) > 0.001
        ):
            raise ValueError("coordinate query disagreement")
        folder = root / "result"
        if json.loads((folder / "summary.json").read_bytes()) != headerless:
            raise ValueError("summary mismatch")
        for name, expected in (("ties", 202), ("sources", 8514)):
            with (folder / (name + ".csv")).open(encoding="ascii", newline="") as f:
                if len(list(csv.DictReader(f))) != expected:
                    raise ValueError("different sample count")
        recovered = json.loads(run("solve", "--require-checksum", folder / "science.fits"))
        if recovered["center_deg"] != full["center_deg"]:
            raise ValueError("FITS round trip changed the solution")
        run(*args, code=2)
        sample.write_bytes(raw[:-4])
        run("solve", "--raw-f32", sample, code=1)
        print("Extracted CLI passed sample, new FITS, coordinate and rejection checks")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary", type=Path)
    p.add_argument("catalog", type=Path)
    p.add_argument("prefix", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    data = archive(args.binary.read_bytes(), args.catalog.read_bytes())
    check(data, args.prefix)
    file = args.output / (artifact_name() + ".zip")
    plan.store(file, data)
    print(file.name, len(data), plan.digest(data))


if __name__ == "__main__":
    main()
