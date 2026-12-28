# User guide

[Sky lab](https://eeeericxiao.github.io/asterlatch/) · [Downloads](https://github.com/EeeEricxiao/asterlatch/releases/latest) · [中文快速入门](../README.zh-CN.md) · [Research results](../survey/RESULTS.md)

## Pick a way to run it

**Browser** — The hosted lab fetches a WebAssembly module, a catalog and a lossless example from this site. A worker solves your file locally. The standalone `AsterLatch.html` contains all three assets and has a no-network connection policy. Save it to disk and open the file directly in a current full browser. It needs JavaScript, WebAssembly, workers, canvas and gzip decompression streams. A preview inside a file manager or messaging app may disable scripts. If you prefer a terminal, use a platform archive below.

[Start with your own file](https://eeeericxiao.github.io/asterlatch/?lang=en&sample=0) to skip the 13 MB sample. On the default page, you can also select a file while the example downloads. The browser cancels the pending sample request. During the download, the 256 × 256 preview shows the peak of each 8 × 8 block with a display stretch. It never enters the solver. If the download fails, retry with **Load sample** or use a local file.

**Command line** — Unpack the ZIP for your CPU and OS into a new folder. It includes the executable, `stars.acat`, notices and checksums. These binaries are unsigned. The Linux builds target glibc systems and were tested on Ubuntu 24.04 runners. You can also [build from source](reproduce.md#build). On Windows use `.\asterlatch.exe` in place of `./asterlatch`.

Download [s0007-2-3.f32](https://github.com/EeeEricxiao/asterlatch/releases/download/v0.1.0/s0007-2-3.f32) into the same directory. The sample is a lossless crop of a public **southern validation** image from NASA TESS via MAST. There is no FITS header. It is the same plane the browser solves at startup. Its [pixel SHA-256](../survey/records/validation-sources.csv) is `b51be6534ec36b68c4e2f5fb174834ca622eefcde384908c9923354bcd8a4689`.

```sh
./asterlatch solve --raw-f32 s0007-2-3.f32 --out sample --fits --sources \
  --pixel 1023.5 1023.5 --radec 121.66 -17.29
```

The expected center is near (121.029055°, −15.969653°), with 202 inliers across all 16 coarse cells. The sky query should return approximately (882.4265, 1231.2544). The released models identify camera 2, CCD 3. The optional source pass finds 8,514 faint peaks. The example demonstrates interoperability and gives you a check on array order. See the [northern study](../survey/RESULTS.md) for test results.

## Input contract

* Use **calibrated TESS prime-mission full frame images** (FFIs) in electrons per second. A FITS file must present the supported image as its primary HDU or as the first image extension directly after an empty primary. The reader accepts uncompressed `BITPIX=-32` with identity scaling. It ignores later extensions. It validates declared data and HDU checksums and fails on mismatches. `--require-checksum` additionally requires `CHECKSUM` on every consumed HDU.
* Full arrays are 2,136 columns by 2,078 rows. In a NumPy view the science array is `image[:2048, 44:2092]`. Trimmed 2,048 × 2,048 inputs are also supported. No transpose, rotation, row flip, debayering or display stretch should be applied. The caller is responsible for physical units. Science samples must be finite and have magnitude at most $10^9$.
* Raw input is exactly 16,777,216 bytes of little-endian float32 in FITS row order, trimmed to the science array. In the browser choose a file ending in `.f32`. The CLI requires `--raw-f32`. Use a separate call for FITS files.
* Pointing, detector identifiers, names and time are never inference features. The frozen star table uses approximate positions at a common epoch of 2019.5. Different cadences, reductions, saturation, fields with too few reliable anchors and other instruments can cause rejection or plausible but incorrect matches. Cuts are specific to the calibrated intensity range.

## Reading the sky lab

A click on a visible marked star selects its local stamp. A click away from markers selects a pixel. The square in the inspector is 9 × 9, with a local intensity scale. The overview emphasizes small bright features. Stretch only affects display. Drag or pinch to navigate. With the image focused, use the wheel, `+`, `-`, arrow keys and `0`. **Find** accepts sky coordinates in decimal degrees, science pixels or a HIP number already in the fit. The compass and scale bar refer to the current viewport center.

| Layer or tab | Meaning |
| --- | --- |
| Matches | Teal rings are inliers. Red rings are rejected associations. |
| Residuals | Vectors point from measured centers toward the catalog projections. A one-pixel displacement draws as 80 screen pixels independent of zoom. |
| Sky grid | Adaptive lines of right ascension α and declination δ. |
| Faint stars | A second, disjoint measurement of selected peaks after registration. No catalog match is implied. |
| Detector | Subsample the spatial classifier's 512 probes when present. Observe how scores change when resampling. This does not change the fitted plate. |
| Export | Download WCS cards, a cropped FITS file, registration ties, faint measurements or a browser report. |
| Field test | Compare every test field and inspect the hybrid maps on the original grid. The selected method changes the matrix. The lower spatial panel always shows hybrid versus archive. |

The matrix supports arrow keys. Its difference switch subtracts the geometric control image by image. Stripes identify missing solutions. A border marks a miss under the plate rule regardless of which statistic is displayed. The spatial panel gives measured grid samples rounded to 0.01″ for display. The CSV files keep their original precision. **Show failed plate** and **Largest gap** navigate to different exposures.

## Batch and query conventions

```sh
./asterlatch solve first.fits second.fits --require-checksum --out run --fits
./asterlatch solve first.fits --method geometric --pixel 0 0 --pixel 2047 2047
./asterlatch solve first.fits --catalog /path/to/stars.acat --radec 120.0 -16.0
```

Queries always use **zero-based centers in the trimmed science image**. Pixel (0,0) is at the lower left in the viewer. For a full image extension add 44 to science x to obtain zero-based extension x. FITS header reference pixels are one based. Sky inputs are decimal degrees with `0 ≤ RA < 360` and `−90 ≤ Dec ≤ 90`. Out-of-field inverse queries yield JSON `null`. The output directions use the ICRS convention.

The CLI emits one JSON object per input in order, starting at index 1. Diagnostics on stderr can include local paths. For one input the products go directly into the new output directory. Multiple inputs get numbered subdirectories such as `0001`, with gaps for failed inputs. Passing an existing output root is a setup error. An interrupted write can leave partial products. `summary.json` is written last. The solver does not modify input files.

| Exit code | Meaning |
| ---: | --- |
| 0 | Every requested solve and write succeeded. |
| 1 | At least one input failed. Inspect each record's `status`. |
| 2 | Invalid invocation or setup failure, including catalog and output root errors. |

The seven `--method` keys are `hybrid`, `neural`, `fixed`, `log`, `moment`, `geometric` and `pooled`. [Method definitions](../survey/PROTOCOL.md#pre-test-endpoints). The last two use no neural inference for plate solving. `--sources` and `--fits` require `--out`. The pooled control has no individual sensor and cannot run the faint model. After a geometric solve, `--sources` uses the estimated sensor and the faint network.

## File products

| File | What to use it for |
| --- | --- |
| `input.hdr` | 53 WCS cards, 80 ASCII characters per line, for the **original** image dimensions. These are header cards only. |
| `science.hdr` | CLI only, with full-size inputs. WCS for the crop. Trimmed and raw inputs already use that geometry in `input.hdr`. |
| `science.fits` | Optional, a single checksummed 2,048 × 2,048 float32 HDU with new TAN-SIP WCS. The science bits are preserved. Other metadata and extensions are omitted. |
| `ties.csv` | HIP identifier, measured pixel and sky positions, fit weight before robust reweighting, chord residual in nominal pixels and inlier flag. |
| `sources.csv` | Optional, faint peak positions, local peak, 7 × 7 positive aperture sum, background, rim ratio and model scale in pixels. The scale is a ranking signal. Fluxes are uncorrected aperture measurements. |
| `summary.json` | CLI schema 1 includes the method, center, one-based camera and CCD, zero-based template, support, fit residuals and ordered query arrays. The browser uses its own diagnostic JSON with lens coefficients and axes. |

The fit residual is measured against **registration ties**. It does not estimate external angular error. Use independent stars to validate any intended scientific measurement. Raw pointing and time cards from your original observation may still matter to a subsequent analysis. Keep the original data.

## Code examples

* [Rust direct API](../examples/pointing.rs) reuses a `Solver`, projects a detector location and checks the inverse ray lies on the chip.
* [Python/Astropy](../examples/read_plate.py) reads a downloaded `science.fits` and `sources.csv` from the same run. With NumPy and Astropy installed, run `python examples/read_plate.py sample` from a source checkout.
* [The star table](../survey/catalog.py) is a separate HYG derivative. See [the license and transformation](../DATA.md) before sharing a modified table.
