# Reproducing AsterLatch

There are three independent starting points. You can audit the summary with the standard library, solve the released example with Rust alone, or reconstruct the full study with Python and the public inputs. All commands below run from a checkout at the repository root. The examples use a POSIX shell. On Windows, use `.exe` for binaries and `.venv\Scripts\Activate.ps1` to activate the environment.

## Check the evidence without downloading models or imagery

With Python 3.12 run

```sh
python -m survey.freeze
python -m survey.report --check
python -m survey.figures --check
python -m lab.docs
```

This checks the development inventory, pairing, counts, timings, study summary, figures and local links. Run `python -m survey.report` to emit the [JSON](../survey/records/summary.json). The reporting code works from aggregates. Regenerating tables from pixels is a separate check below.

The [development manifest](../survey/records/freeze.json) records 80 files at revision `4f3871a` and three derived inputs. It was [committed separately](https://github.com/EeeEricxiao/asterlatch/commit/398d97f178cb7cf7bc2131c6136456ab615e85ee) before opening the northern test images. The manifest SHA-256 is `b9661682a2be7ff4ab5fa2df6014cbb8adfece100347e0b7545a5595831aa8ef`. This is an internal record. It cannot prove access chronology to a third party. The historical comparison excludes the later interface, reports and [post hoc diagnostic](../survey/DISAGREEMENT.md).

## Build

The CLI and library have no third-party Rust crates. We tested Rust **1.91.1**, edition 2024. The examples assume Cargo's standard target locations. If you set `CARGO_TARGET_DIR`, use the same absolute path in both Python and Rust sessions. The Python harness loads the release shared library from `$CARGO_TARGET_DIR/release` or `target/release`.

```sh
cargo test --locked --offline
cargo build --release --locked --offline
cargo run --release --locked --offline --example pointing -- stars.acat s0007-2-3.f32
target/release/asterlatch solve --catalog stars.acat --raw-f32 s0007-2-3.f32 --out sample --fits --sources
```

For the last two commands, save [stars.acat](https://github.com/EeeEricxiao/asterlatch/releases/download/v0.1.0/stars.acat) and [s0007-2-3.f32](https://github.com/EeeEricxiao/asterlatch/releases/download/v0.1.0/s0007-2-3.f32) in the repository root, or create them from public sources below and adjust the two paths. Use a new output directory on each run. Before using a release download, check it against [SHA256SUMS](https://github.com/EeeEricxiao/asterlatch/releases/download/v0.1.0/SHA256SUMS).

## Python environment

Python 3.12.14 was used for the study. Use a new environment. Install the CPU version of PyTorch on Windows or Linux for the evaluation. On macOS use `python -m pip install torch==2.11.0`. For a CUDA refit, use the GPU command in the training section **in place of** the CPU command.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.11.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -q
python -m ruff check survey lab tests examples
python -m ruff format --check survey lab tests examples
```

Build the release library first. The native bridge tests need it. NumPy, SciPy, Astropy, PyERFA and other development dependencies are in [requirements.txt](../requirements.txt). In our Windows replay the thread environment was

```sh
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
```

## One original exposure and the sky table

Here `data` and `scratch` are local directories, both ignored by Git. The following commands fetch about 52 MB before any package downloads. They verify the public HYG source and the 17,775,360-byte FITS prefix from [this TESS observation](https://stpubdata.s3.us-east-1.amazonaws.com/tess/public/ffi/s0007/2019/013/2-3/tess2019013115936-s0007-2-3-0131-s_ffic.fits), then check the hash of the trimmed pixel plane. To use previously downloaded inputs, omit `--download`.

```sh
python -m survey.catalog data/pilot scratch/stars.acat --download
python -m lab.assets data/validation/s0007-2-3.fits-prefix scratch/sample.alz --download --raw scratch/s0007-2-3.f32
target/release/asterlatch solve --require-checksum --catalog scratch/stars.acat data/validation/s0007-2-3.fits-prefix --out full --fits --sources
python examples/read_plate.py full
```

The original CSV, extracted catalog and example have separate attribution and license information in [DATA.md](../DATA.md). The CLI defaults to the catalog beside the executable. When building locally, pass `--catalog` as above.

## Rebuild the browser app

Once the native release and example exist, add the target with Rustup. We use Node 24 for the native comparison. The website and offline HTML are both built locally. For the standalone WebAssembly release, `lab.compile` calls `rustc` on the two dependency-free crates with checkout-relative paths. This keeps private paths out of diagnostics. CI compares the module against a second build in another directory on the same runner. This check does not guarantee identical bytes across hosts, Rust versions or compression libraries.

```sh
rustup target add wasm32-unknown-unknown
cargo test --locked --offline --manifest-path lab/wasm/Cargo.toml
python -m lab.compile
wasm=lab/wasm/target/wasm32-unknown-unknown/release/asterlatch_lab.wasm
node lab/check.mjs "$wasm" scratch/stars.acat target/release/asterlatch data/validation/s0007-2-3.fits-prefix
python -m lab.build "$wasm" scratch/stars.acat scratch/sample.alz dist
python -m playwright install chromium firefox webkit
python -m lab.browser_check dist/AsterLatch.html data/validation/s0007-2-3.fits-prefix --local-site
```

On Linux, Playwright may require system packages. The [workflow](../.github/workflows/verify.yml) shows the installation on a clean Ubuntu runner. `--local-site` also tests the four split assets with a temporary loopback server. Browser tests inspect both languages at eight widths, run all plate methods, exercise lookups and the atlas, reject malformed files, download the output products and independently verify positions and pixel bits. The harness rejects unexpected external web requests. A second loopback scenario checks the local-file entry point, simulates a 503 response and a stalled request, then interrupts the download with a real FITS file and restores the original sample. To test an installed Google Chrome instead of bundled Chromium, specify `--engine chrome`.

## From all 416 images to the tables

The initial observation list is already fixed in [dates.csv](../survey/records/dates.csv). The plan is reproducible from public object names via `python -m survey.plan` if desired. Public services can change or rate limit requests. No credentials are needed. A verified input cache can be reused offline. If a cached record disagrees, inspect it or use a fresh directory. These scripts refuse to overwrite differing files.

After the single-image steps above, fetch the 416 science prefixes. Together they occupy 7,394,590,080 bytes. The remaining calibration and sky inputs add roughly 180 MB including HYG. This fetch omits the uncertainty extension. Use `--workers 1` on a constrained connection.

```sh
python -m survey.acquire download data train validation test --workers 3
python -m survey.acquire verify data train validation test
```

At this point `python -m survey.reproduce data runs/plates --plates-only` checks eight output tables, including the full CLI batch, negative controls, sector-block statistics and spatial atlas. It uses the original HYG source in `data/pilot` to reproduce the fitting and scoring subsets. For all 16 tables, also run

```sh
python -m survey.prf download data/prf
python -m survey.cones download data validation
python -m survey.cones download data test
python -m survey.extremes download data scratch/stars.acat scratch/diagnostic
python -m survey.reproduce data runs/measurements
```

The PRF input is the single 2018 generation for all detectors. Gaia cones use an ordered selection with canonical row digests. The exploratory regions are chosen from the recorded maximum discrepancies. `survey.reproduce` performs no downloads. It writes its own cache, records and comparison CSV inside a new folder. It checks all decisions and identifiers exactly and compares decimal fields with 0.00001 absolute tolerance. Pass `--expect-exact` for byte equality. This leaves timing observations out because they depend on machine conditions.

The [measurement replay](../survey/records/measurement-replay.csv) was made with `--expect-exact` from [ce62dc4](https://github.com/EeeEricxiao/asterlatch/commit/ce62dc4ed25392aa084fc73b94e57ded1d110f3b) in a separate clean tree using CPU-only PyTorch 2.11.0. All 16 tables matched exactly. The original solver outputs and the optional heads can also be tested separately via `python -m survey.parity data`. Development parity covered 1,703,936 detector scores, 319,488 bright positions and 312,637 faint positions. The largest absolute differences versus PyTorch were 0.0000191 for the scores, 0.00000120 for bright offsets or scales and 0.00000194 for faint offsets or scales. There were no individual probe classification disagreements.

## Refit every model and control

Use a separate environment for training on an NVIDIA GPU. Substitute the following build for the CPU install, then install `requirements.txt`. A torch build without GPU support can use `--device cpu`. Expect differences in floating-point weights and training trajectories across devices and libraries.

```sh
python -m pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m survey.refit data runs/refit --device cuda --expect-exact
```

Only `data/train`, `data/validation`, `data/pilot` and `data/prf` are required. The orchestrator calls each standalone trainer in a fresh process. It builds the optics, probes and training backgrounds, fits 13 networks and repeats validation injection and sensor studies. It does not replace shipped models. The [training replay](../survey/records/replay.csv) on Windows x86-64, GeForce RTX 5070 Ti Laptop GPU, CUDA 12.8 PyTorch build, [a1fb41d](https://github.com/EeeEricxiao/asterlatch/commit/a1fb41d61812ff285a3277af177764a869ea17e6) matched 22/22 files including all network weights and `optics.bin`. Omit `--expect-exact` to inspect differences on another stack.

## Benchmark locally

Use a fresh destination. The first command interleaves all seven plate methods. The second reruns the preselected Gaia comparison and times four localization routines independently.

```sh
python -m survey.speed data scratch/stars.acat test runs/timing/time-test.csv
python -m survey.transfer data scratch/stars.acat runs/timing test --benchmark runs/timing/time-faint-test.csv
```

See the [runtime definitions](../survey/PROTOCOL.md#aggregation-and-speed) before comparing results across machines. CI rechecks the evidence from stored tables and a real public image. The multi-gigabyte campaign and GPU retraining are separate local acceptance runs.
