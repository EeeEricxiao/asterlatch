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


## From prototypes to the comparison

All method choices below used southern data. During development we inspected bright-star overlaps, plate errors and the residuals of photometrically compatible stars in the fitting part of HYG. We tried affine and higher-order plate adjustments with ridge penalties and a low-rank prior from training lenses. Those boosted flexibility but did not improve validation grid accuracy enough to justify the added degrees of freedom. For example, in a preliminary 33 × 33 grid calculation the mean per-image p95 for a network-only centroid was about 1.49 arcseconds with rigid correction and 1.57 with twelve lens modes. We kept rigid rotation. These are development observations.

The classifier and point locator have different objectives. Aggregate 512 probes when available for the deployed classifier (spatial, seed 91). The localization network (seed 313) learns a correction to a squared-intensity moment from simulated stars. Its Student t scale is systematically too small for the discrepancy with real sky tables. Use it as a relative weight. Blend the correction toward zero between scales 0.06 and 0.12. One validation trial found the gated model had smaller individual position errors than a log peak fit but somewhat larger grid p95. A 50/50 average gave a useful compromise on field and location error. This is the default. The log fit remains a competitive control.

## Pre-test endpoints

Evaluate all 208 northern inputs. Preserve rows for no solution and missing reference. Put the array and method choice across the inference boundary before invoking coordinate scoring.

1. **Plate agreement.** Compare with the official WCS in great-circle arcseconds on a 33 × 33 uniform grid including corners and center. Use linear sample quantiles, first within a frame and then across frames. Report returned solutions, reference availability and plate passes out of **all** planned frames. Require center and p95 within 21 arcseconds (one nominal pixel) for a plate pass. A returned plate may fail this criterion. Keep the median, maximum and worst-frame identity alongside p95.
2. **Independent identifiers.** Use the reference only to associate reserved HYG rows to integer peaks in the common candidate list. Allow at most 3 nominal pixels from the peak and 0.30 magnitude from the aperture proxy. Exclude candidates with outer-ring signal above 25% of peak or a fitting catalog neighbor within 3 nominal pixels of the reserved direction. Retain one closest peak per reserved ID. The sky comparison is conditioned on this reference-based association, so it can miss stars where the reference is poor. The reserved sky coordinates never enter the solver. They share the same external catalog and coordinate conventions as the fitting stars.
3. **Position error.** For the matched peaks, measure angular error to the reserved directions at each method's own subpixel location. This evaluates the two operations together. Separately report errors using the same log-peak location for every map and errors with the official WCS at the same locations. Show all eligible stars and a peak-below-80,000 electrons/s subset. This threshold is a brightness cut, not a detector saturation mask.
4. **Identification and controls.** Report classifier decisions by frame and by disjoint groups of 1, 4, 16, 64 and 512 probes. Repeat the budget study for three seeds. Retain every method in the table below regardless of ranking. Accuracy comparisons use paired frames with both measurements. Use the 13 sectors as resampling blocks for uncertainty intervals. They can share stars and hardware, so the intervals describe variation under block resampling only.
5. **Rejection.** Reflect the columns of each planned northern image and independently scramble a disjoint grid of tiles. Both preserve real flux patterns while breaking instrument geometry. Count every returned plate on these controls. Also test synthetic empty, invalid and noise-only inputs. This is a finite set of negative checks.

| Method key | Detector and lens | Subpixel location in attitude fit | Relative reliability |
| --- | --- | --- | --- |
| `hybrid` | spatial model | mean of gated network and log peak | learned scale |
| `neural` | spatial model | gated network | learned scale |
| `fixed` | spatial model | same as hybrid | fixed brightness rule |
| `log` | spatial model | log peak | fixed brightness rule |
| `moment` | spatial model | squared-intensity moment | fixed brightness rule |
| `geometric` | two family searches, score individual templates within viable families | log peak | fixed brightness rule |
| `pooled` | two family searches, keep pooled optics | log peak | fixed brightness rule |

All variants use the same intensity, isolation and brightness matching conventions. The geometric and pooled variants perform no neural inference. Pooled templates only identify a family, so they have no 16-class sensor accuracy. A family whose coarse search fails cannot enter template scoring. Time is measured separately from the accuracy run.

## Aggregation and speed

Use the median of the per-frame quantiles for summaries. For paired comparisons also compute the median of per-image differences (hybrid minus comparator, in arcseconds). A negative difference favors hybrid. The two medians need not give the same ordering because they are different summaries. Use 20,000 draws with replacement of the full list of sectors, keeping all 16 slots together including any missing measurements. Take percentiles 2.5 and 97.5 of the resulting paired medians. Omit and count any empty draws. The exact sampling and treatment of missing fields are in [variation.py](variation.py). Comparisons are descriptive. No independence of measurements or multiplicity-adjusted significance is claimed.

Time all seven CPU methods separately from the accuracy run. Reuse one initialized catalog, warm every method once, shuffle method order independently for each of three repetitions per frame, and take the median time per method per frame. Include the Python bridge, its argument checks, the native detector, identification, orientation, refinement and return buffer. Exclude image I/O, catalog construction, FITS writing, optional faint readout and reference comparisons. Compare reports across repetitions bit for bit. Rejection is timed too. The separate faint microbenchmark includes conversion of the input matrix and interpolation setup for the iterative control. Its PyTorch and NumPy/SciPy implementations have different costs.

## Reproducibility boundary

[freeze.py](freeze.py) records the development commit, per-file SHA-256 values, derived input hashes and the complete model set. Commit the resulting manifest before requesting the first northern science prefix. The manifest is an internal consistency check. It cannot establish independent preregistration or prove when an archive was accessed. Analysis after the test belongs in a separate report. If a technical fault requires a deviation, keep the original record and describe the change.

All seven plate variants use the same 94,364-entry sky. The shape comparison also includes a control that shuffles the locations of star patches within a detector before evaluating the spatial model. Runtime choices and the faint-source addendum in [TRANSFER.md](TRANSFER.md) were made on development data. Diagnostics on validation date blocks are exploratory. All 13 test dates are used for the main paired comparison.
