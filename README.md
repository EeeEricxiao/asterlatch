# AsterLatch

**Recover the sky coordinates of a TESS image from its pixels.** Drop in a calibrated frame without a pointing, timestamp or detector ID. AsterLatch identifies the detector from star shapes, matches the field to a star catalog and exports a FITS image with a new sky map.

[**Solve a real image in your browser**](https://eeeericxiao.github.io/asterlatch/?lang=en) · [Downloads](https://github.com/EeeEricxiao/asterlatch/releases/latest) · [中文说明](README.zh-CN.md) · [Field study](survey/RESULTS.md) · [Build checks](https://github.com/EeeEricxiao/asterlatch/actions/workflows/verify.yml)

[![The lab solving the TESS Sector 7 sample, with 202 matched stars, sky directions and a local pixel inspector](docs/lab.png)](https://eeeericxiao.github.io/asterlatch/?lang=en)

The example starts with a header-free 2,048 × 2,048 science array. Try **Detector → 1 → Resample** to see how much a single 9 × 9 patch reveals. Turn on the sky grid, look up HIP 39688 or export `science.fits`. Your own images stay in the browser. [Open a local FITS directly](https://eeeericxiao.github.io/asterlatch/?lang=en&sample=0) to skip the 13 MB sample download. [The offline edition](https://github.com/EeeEricxiao/asterlatch/releases/download/v0.1.0/AsterLatch.html) works as one local file.

## What runs

* **Learn the detector.** A spatially conditioned network combines star shapes with a polynomial basis of their chip positions. It selects a fifth-order optical model trained on southern observations.
* **Match a sky without an initial guess.** A Rust index of 2,865,206 angular pairs proposes bright-star identities. A robust three-parameter rotation fits the orientation, with a learned subpixel correction and geometric support checks.
* **Measure the faint stars separately.** A second locator was trained by injecting measured instrument responses into real sky backgrounds. Its measurement patches exclude all those used for detector identity or registration.
* **Export a usable plate.** An algebraic conversion produces TAN-SIP WCS cards. The native CLI writes checksummed FITS, JSON, registration ties and optional faint-source CSV. Native and WebAssembly builds share the Rust inference code and 68,566 trained parameters. Neither requires Python or a GPU.

[Algorithm and model card](docs/algorithm.md) · [Input and file reference](docs/usage.md) · [Rust API example](examples/pointing.rs) · [Astropy example](examples/read_plate.py)

## Try the CLI

Extract a [platform ZIP](https://github.com/EeeEricxiao/asterlatch/releases/tag/v0.1.0). Leave `stars.acat` beside the executable. Use an uncompressed, calibrated **TESS prime-mission** FFI, or download the same [header-free sample](https://github.com/EeeEricxiao/asterlatch/releases/download/v0.1.0/s0007-2-3.f32) used in the lab. Use a new output directory for each run.

```sh
./asterlatch solve --raw-f32 s0007-2-3.f32 --out sample --fits --sources
./asterlatch solve observation.fits --out plate --fits --pixel 1023.5 1023.5
```

On Windows use `.\asterlatch.exe`. The sample returns camera 2, CCD 3, center near (121.029055°, −15.969653°), 202 inliers and 8,514 faint peaks. Pixel coordinates are always zero based in the science crop. Consult the [input contract](docs/usage.md#input-contract) before using your own data.

To build the CLI from source, install Rust 1.91.1 and run `cargo build --release --locked --offline`. The crate has no external dependencies. Pass the separate [star table](https://github.com/EeeEricxiao/asterlatch/releases/download/v0.1.0/stars.acat) with `--catalog stars.acat`, or [rebuild it from HYG](docs/reproduce.md#one-original-exposure-and-the-sky-table).

## What did the neural networks improve?

We developed on 160 training and 48 validation images in the southern campaign. We [froze the weights, code and measurement plan](https://github.com/EeeEricxiao/asterlatch/commit/398d97f178cb7cf7bc2131c6136456ab615e85ee) before opening the 208 northern test images. The geometric baseline selects the lens using star matches and uses a log-peak locator. It gets the same optical priors and catalog.

| Northern images | Hybrid | Geometric |
| --- | ---: | ---: |
| Returned solutions | 208 / 208 | 208 / 208 |
| Center and field p95 both within 21″ of the archive | 207 / 208 | 207 / 208 |
| Median field p95, 33 × 33 grid | 1.934″ | 2.017″ |
| Median of held-out star medians | 1.001″ | 1.232″ |
| Warm solve, one laptop CPU | 10.95 ms | 13.82 ms |

**The clearest gain is in individual star positions.** Hybrid reduced the held-out star median on 204 of 208 images. At identical pixel positions the geometric maps had slightly lower median error on 131 images. The sector-block interval for the paired grid p95 change crosses zero. Timings exclude file I/O, index construction and optional faint readout.

The center of the only failed image was within 0.679″ of the archive, but the field p95 reached 26.129″. A different image passed with a local discrepancy of 482.690″. We kept the original decisions and used Gaia DR3 to examine all 23 large disagreements in a separate exploratory analysis.

[![Three actual residual grids, the worst local discrepancy and the failure, with independent Gaia checks](docs/regions.svg)](https://eeeericxiao.github.io/asterlatch/?lang=en#evidence)

On a separate preselected panel of 5,654 faint peaks, the dedicated locator reduced field p95 versus an iterative response fit in 12 of 16 corners. Its median field p95 was 3.208″ versus 3.955″. These are nearest-neighbor distances to Gaia, subject to crowding and catalog selection. [Explore the full atlas](https://eeeericxiao.github.io/asterlatch/?lang=en#evidence) or [read all seven methods, controls and limitations](survey/RESULTS.md).

## Reproduce the evidence

Check the [development manifest](survey/records/freeze.json), [result tables](survey/records) and figures with Python 3.12 and the standard library.

```sh
python -m survey.freeze
python -m survey.report --check
python -m survey.figures --check
```

The [reproduction guide](docs/reproduce.md) covers retraining, public data downloads, native and browser comparisons and timing. On the same Windows host, a clean CUDA refit reproduced all 13 networks and nine supporting files byte for byte. A separate CPU environment regenerated 16/16 measurement tables. Cross-machine bitwise reproducibility is unverified.

## Scope and credits

This is a research solver for one instrument and calibration regime. Images from other instruments, exposure settings, processing pipelines or epochs can yield rejection or incorrect solutions. Fit residuals and model scales do not measure absolute sky accuracy.

Code and original trained weights use the [MIT license](LICENSE). The separate HYG v4.1 star table adapted from David Nash's work retains CC BY-SA 4.0. The image and calibration data come from NASA TESS via MAST. Gaia DR3 supplies independent sky measurements. [Sources, credits and data terms](DATA.md).
