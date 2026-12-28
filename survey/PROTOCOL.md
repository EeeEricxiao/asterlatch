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


## What detector identity buys

For diagnostics only, remove each reference's unknown rigid orientation. Put the +Z axis on the ray through (1023.5, 1023.5). Take the +X direction from the central one-pixel horizontal difference, projected into its tangent plane. Choose +Y to complete a right-handed basis. The polynomials output tangent offsets at a fixed scale of 21 arcseconds per virtual pixel. Refuse reversed parity.

For each detector, take a componentwise median over its ten training pointings at each location of a 23 × 23 grid including the edges. Fit all monomials of degrees 1–5 in centered coordinates divided by 1024. The vertical output omits the linear x term to fix the roll. For a two-template control pool by CCD number modulo 2 before the median, using 80 views per template. The control captures the two dominant directions of shear. Neither fit has a free translation.

The [diagnostic table](records/optics-dev.csv) uses true detector identity **and** the central frame from the reference, evaluated on a 33 × 33 grid with great-circle distances. On 48 validation frames, switching from the two-template fit to the individual fit improved the 95th percentile on 48/48. The median of those percentiles fell from 8.580 to 1.138 arcseconds. These measurements isolate optical shape. A blind solver also has to find the orientation and decide which prior to use.

* `s0001-2-1` is a training outlier. Its individual-template p95 is 119.67 arcseconds. The robust fit includes it. A large discrepancy alone cannot identify which of the two maps is wrong.
* All 16 validation images from sector 4 carry `DQUALITY=128`. The general [MAST flag table](https://outerspace.stsci.edu/spaces/TESS/pages/14563420/2.0%2B-%2BData%2BProduct%2BOverview) lists bit 8 as manual exclusion. Applicability of individual flags to early FFIs varies. We report the raw value without inferring a specific spacecraft event. This group's median individual-template p95 is 0.955 arcseconds against 1.314 on the other 32. The flag and date coincide here, so the comparison does not estimate a flag effect.


## Stars kept out of registration

Use the rows with a Hipparcos number in [HYG v4.1](https://github.com/astronexus/HYG-Database/tree/c7f7f883fe678cc7680169a50ccd7dcc49b060ce/hyg/CURRENT). Keep every HIP with `HIP % 5 == 4` out of the solver table. This reserves 23,587 of 117,951 stars. The other 94,364 can vote or refine. Auxiliary tests can use the reserved coordinates to measure registration on real sources, including the reference WCS as a comparator. The earlier exploratory tutorial overlap check used the full table. All catalog-based algorithm choices after this split use the fitting subset or are explicitly marked as validation. Do not train networks on stellar positions from HYG.

Use a single fixed epoch of 2019.5, propagating the J2000 direction by the tabulated proper motions along the local east and north. Use the same sky in every solve, with no timestamps, radial velocity, parallax or aberration correction. Use `V − 0.8 (B−V)` as a brightness proxy, with 0.6 for missing color. This rough ranking does not measure physical TESS magnitudes. Derivatives of the HYG table retain its data license separately from the MIT solver.
