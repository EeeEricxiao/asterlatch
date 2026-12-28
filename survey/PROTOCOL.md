# Observation plan

AsterLatch studies a specific blind astrometry problem. Given the calibrated **science pixels** from a single TESS prime-mission full frame image (FFI), find the sky coordinates without reading its pointing, time, camera or CCD number. Input size, pixel order and instrument family are known. The intended use is offline analysis of archived images. We use the official WCS for training targets and for measurement. It is a reference solution with its own errors.

## Select before solving

Use one cadence from each of the [26 prime mission sectors](https://heasarc.gsfc.nasa.gov/docs/tess/what-is-tess.html). Within a sector, enumerate the UTC date prefixes in the public MAST object store. Sort the n available dates and select zero-based rank `floor(n / 4)`. Enumerate calibrated FFI names for camera 1, CCD 1 on that date. Pick the timestamp closest to 12:00:00 UTC in the filename, breaking ties by earlier stamp and then smaller configuration string. Form names for the four cameras and four chips using that cadence. This policy does not depend on coordinates, weather, source density or brightness.

| Role | Sectors | Dates | Images |
| --- | --- | ---: | ---: |
| Training | 1, 2, 3, 5, 6, 8, 9, 10, 12, 13 | 10 | 160 |
| Validation | 4, 7, 11 | 3 | 48 |
| Test | 14 through 26 | 13 | 208 |

The [date records](records/dates.csv) and [selection code](plan.py) fix all 416 names. The southern ecliptic hemisphere is used for development, the next year's northern ecliptic campaign for the final comparison. All 16 detectors occur in every split. Repeated sky coverage near a pole and hardware shared across dates make images within a split dependent. Validation may revisit parts of the training sky. The study measures transfer across pointings of the **same instrument**.

Before this plan we explored the MAST tutorial frame `tess2018206192942-s0001-4-2-0120-s_ffic.fits`. Its pixels, catalog overlap and reference geometry informed the design. That extra southern image is outside the 416 planned inputs. No additional date will replace a difficult observation. Record unavailable or unsuitable reference solutions explicitly.

## Input boundary

For each public calibrated file we need only HDU 0 and the complete first image extension. Check the [FITS checksum convention](https://fits.gsfc.nasa.gov/registry/checksum.html) on their original bytes including padding and pin the SHA-256 of this prefix. The separate uncertainty extension is excluded. Keep the original bytes in a local cache. For the 2,136 × 2,078 plane, extract zero-based columns [44,2092) and rows [0,2048) in FITS array order as defined by the [TESS instrument](https://heasarc.gsfc.nasa.gov/docs/tess/telescope_information.html). Use zero-based pixel centers throughout.

The solver receives only the 2,048 × 2,048 array in electrons per second and fixed model and star table. It may use known detector dimensions, local pixel locations and fixed optical priors learned from the training split. It must never read timestamps, observation names, world-coordinate headers, masks derived from the test WCS, or detector labels. Scoring is a separate operation.

We keep image acquisition and model development separate from opening the northern pixels. Commit the pipeline, comparison definitions, selected parameters and weights before acquiring the test images. This is an internal experimental record. No independent registration or verification is implied.
