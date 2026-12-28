# What transfers to a different sky?

We asked a blind plate solver to recover a sky map for each of 208 northern TESS images. Every solve started with a calibrated array, a fixed sky catalog and fixed instrument priors. We withheld pointing, time, camera and CCD number. We used southern images to make development choices and froze the [protocol](PROTOCOL.md), [transfer study](TRANSFER.md), model weights and scoring code [before opening the northern arrays](https://github.com/EeeEricxiao/asterlatch/commit/398d97f178cb7cf7bc2131c6136456ab615e85ee).

**The main gain was in locating individual stars.** The hybrid and geometric methods each returned 208 solutions and passed the same 207 plates. The hybrid method improved median held-out star error on 204 images when each method found its own subpixel centers. With the same log-peak positions, the geometric maps had lower median error on 131 images. An image-level pointing benchmark alone misses the difference.

[Interactive atlas](https://eeeericxiao.github.io/asterlatch/#evidence) · [Machine-readable results](records/summary.json) · [Reproduction](../docs/reproduce.md) · [Data and credit](../DATA.md)

## Units and denominators

* We selected one cadence in each of 26 sectors, all 16 detectors per cadence. The development split contains 160 training and 48 validation images. The test split spans sectors 14–26. All 208 [test inputs](records/test-sources.csv) had verifiable checksums and a usable reference. All 208 remain in the pass denominator.
* For each returned solution, compare sky directions on a 33 × 33 grid including the center and edges to the archived world coordinate system (WCS). A plate passes if both the center and the 95th percentile of the 1,089 great-circle distances are at most 21 arcseconds, one nominal pixel. This measures agreement with a reference that can itself have local errors.
* A table entry such as “grid p95” is the **median across images of each image's p95**. We use the same convention for stellar measurements. The reported maxima across all grid points are separate. We never turn a missing solution into a zero distance.
* 23,587 of 117,951 HIP identifiers were withheld from voting and refinement. The reference WCS and a photometric filter associate common integer peaks with those stars for measurement. There were **12,249 associations**, 34–86 per image, including 10,184 with peak below 80,000 electrons/s. These are observations, so repeat appearances count again. Poor reference positions can hide an association and different identifiers can describe blended light.

## Seven ways to solve the same images

All error columns are in arcseconds. The star columns include the method's own locator. The last column applies every map to the same log-peak positions. The [raw table](records/plates-test.csv) keeps the status, sensor, residuals, association digest and brightness splits for all 1,456 attempts.

| Method | Returned | Passed | Center | Grid p95 | Star median | Star p95 | Same positions, median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hybrid | 208 | 207 | 0.445 | 1.934 | 1.001 | 2.874 | 1.257 |
| Neural centers | 208 | 207 | 0.459 | 1.983 | 0.874 | 2.229 | 1.315 |
| Fixed weights | 208 | 207 | 0.456 | 1.962 | 0.995 | 2.889 | 1.256 |
| Log peak | 208 | 207 | 0.528 | 2.017 | 1.232 | 4.268 | 1.232 |
| Moment | 208 | 207 | 0.846 | 2.332 | 1.228 | 2.986 | 1.401 |
| Geometric search | 208 | 207 | 0.528 | 2.017 | 1.232 | 4.268 | 1.232 |
| Two pooled lenses | 206 | 181 | 0.864 | 8.107 | 3.047 | 8.359 | 3.047 |

All six individual-template methods chose the correct sensor on all 208 images. The two-family pooled method failed the support check on `s0015-4-3` and `s0021-4-3`. The geometric baseline is strong. It also has access to all 16 learned optical fits, using pair geometry and association quality to choose among them. Its accuracy is very close to the classifier plus log peak. Choosing the right optical prior matters more here than the choice of search strategy.

`neural` gave the best held-out bright-star medians, at a small cost to grid agreement relative to the default. The hybrid method averages the gated neural center with a log peak. It was chosen on development data. We kept that default through the test.

### What the pairing changes

![208 per-frame differences for field p95, held-out stars at fixed positions, and held-out stars with each locator](../docs/paired.svg)

The median of paired differences can be much smaller than the difference of two medians. We used the former with 20,000 sector-block resamples. Each resampled sector carries all 16 detectors. The interval is the central 95% of resampled medians. There are only 13 blocks, with shared sensors and occasional repeated coverage. These are descriptive intervals and we did not adjust them for multiple comparisons.

| Hybrid minus geometric | Lower / 208 | Paired median | Block interval |
| --- | ---: | ---: | ---: |
| Center | 122 | −0.04724″ | [−0.08782, −0.00005] |
| Grid median | 120 | −0.01190″ | [−0.03165, +0.00317] |
| Grid p95 | 108 | −0.00393″ | [−0.01931, +0.01172] |
| Stars, own locations, median | 204 | −0.26396″ | [−0.27914, −0.24770] |
| Stars, own locations, p95 | 204 | −1.31342″ | [−1.41780, −1.24170] |
| Stars, shared locations, median | 77 | +0.01838″ | [+0.00312, +0.03205] |
| Stars below 80,000, own locations, median | 203 | −0.24298″ | [−0.25798, −0.22942] |

The grid p95 comparison crosses zero. Fitting a learned center can change which small biases the rigid rotation absorbs. Holding the input locations fixed helps distinguish that map effect from improved local positions, though the common log peak is itself the geometric method's locator. [All paired results](records/pairs-test.csv) include the same-position archive WCS comparisons and [validation results](records/pairs-validation.csv).

### Sensor identity from small patches

The classifier receives star shapes and positions on the chip. We evaluated disjoint groups within each image, with 106,496 single-probe decisions down to 208 full-image decisions. Each group votes by mean logits. Stars in one exposure are dependent. The table shows percent correct, with the seed range over all three runs for learned methods. [All group counts](records/shape-test.csv) include the full-image winners.

| Model | 1 | 4 | 16 | 64 | 512 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mean templates | 33.50 | 57.19 | 83.70 | 96.33 | 99.52 |
| Shape only | 82.64–83.41 | 97.53–97.84 | 99.59–99.77 | 99.88–100 | 100 |
| Spatially conditioned | 91.06–91.36 | 99.05–99.23 | 99.98 | 100 | 100 |
| Spatial, shuffled positions | 41.84–44.04 | 64.33–67.01 | 84.51–88.42 | 92.43–95.13 | 94.23–96.15 |

The benefit of spatial information is clear with a few probes. At full budget the shape-only network also solves the identification task on this sample. Shuffling breaks the correspondence between the response shape and its detector location. This diagnostic reuses the trained spatial models.


## Faint sources outside the registration patches

The [preselected panel](TRANSFER.md) contains one corner per sensor, covering all 13 northern sectors. We checked **5,654** pixel-selected peaks against Gaia DR3. Every 9 × 9 measurement patch avoids every detector probe and bright registration patch. The input sky may still contain some of the same physical objects. Directions were measured against the nearest eligible Gaia source. We queried 134,597 source rows across the 16 cones.

The first comparison was hybrid with its bright locator against geometric with the log peak. Hybrid's typical error was smaller in 13 of 16 fields, but its p95 was larger in 14 of 16. A better bright-star fit does not guarantee a better tail on faint stars. We therefore report the entire [12-way pre-test comparison](records/faint-test.csv), including the dedicated faint model that was added on southern data before testing.

| Sky map | Location rule | Median (″) | p95 (″) | Unique ≤5″ | Unique ≤10″ |
| --- | --- | ---: | ---: | ---: | ---: |
| Hybrid | Hybrid bright | 1.042 | 4.135 | 5,332 | 5,555 |
| Geometric | Log peak | 1.448 | 3.972 | 5,413 | 5,571 |
| Archive | Log peak | 1.498 | 4.358 | 5,137 | 5,553 |
| Hybrid | Gated bright | 0.964 | 4.758 | 5,272 | 5,503 |
| Hybrid | Log peak | 1.435 | 4.089 | 5,404 | 5,574 |
| Hybrid | 8-step PRF fit | 0.943 | 3.955 | 5,390 | 5,549 |
| Hybrid | Moment | 1.601 | 6.649 | 5,006 | 5,403 |
| Neural | Gated bright | 1.008 | 4.825 | 5,267 | 5,504 |
| Archive | Gated bright | 1.104 | 4.910 | 5,047 | 5,475 |
| Archive | 8-step PRF fit | 1.075 | 4.448 | 5,165 | 5,532 |
| Hybrid | Faint, real backgrounds | 0.893 | 3.208 | 5,436 | 5,571 |
| Hybrid | Faint, blank backgrounds | 1.053 | 5.611 | 5,142 | 5,506 |

![All 16 preselected corners with real and blank background models and PRF fitting](../docs/locators.svg)

On the same hybrid map the dedicated faint model improved p95 over the iterative pixel response function (PRF) fit in **12/16** fields and the median in **11/16**. Its median within-field p95 change versus PRF was −0.482″. It improved p95 over the blank-background control in 15/16 fields. This compares complete training procedures, including any differences in which injected examples pass selection. See the [injection experiment](TRANSFER.md#southern-checks) for known synthetic positions.

“Unique” counts distinct nearest neighbors within each field and then sums over fields. Distances use all eligible peaks, including misses. Shifting the directions by 120″ in eight directions left an average of 9.125 distinct 5″ neighbors for hybrid/faint. This is a chance-alignment diagnostic. Confusion, motion errors, magnitude cuts and repeats mean these counts cannot estimate catalog completeness, classification accuracy or true positive rates.

## One failure and 22 other fields with large local differences

![A representative field, the largest single discrepancy and the failure, with actual residual maps and Gaia counts](../docs/regions.svg)

On `s0024-1-2` the center agreed to 0.679″ and p95 was **26.129″**. That fails the fixed 21″ requirement. Its worst grid point was 88.459″ apart. The **largest single gap**, 482.690″, came from a different field, `s0023-2-2`, which passed at p95 12.262″. The p95 criterion allows severe, spatially concentrated edge effects.

We designed an [exploratory follow-up](DISAGREEMENT.md) after observing these results. For every hybrid field whose maximum exceeded 21″, we examined a 512 × 512 square near that point. We evaluated exactly the same peak positions under both sky maps. The second subset tests only positions with a discrepancy above 21″ at the integer peak. Two squares contained no eligible peak in that subset. The [records](records/extremes.csv) preserve them.

| Selection | Eligible peaks | Locator | Hybrid ≤5″ | Archive ≤5″ |
| --- | ---: | --- | ---: | ---: |
| 23 full squares | 10,400 | Faint model | 9,929 | 4,600 |
| 23 full squares | 10,400 | Log peak | 9,836 | 4,464 |
| Above 21″ | 1,590 | Faint model | 1,515 | 7 |
| Above 21″ | 1,590 | Log peak | 1,500 | 7 |

In the above-21″ subset for the failed frame, the faint model gave 174 of 178 positions a distinct nearby Gaia match on the hybrid map and zero on the archive map. The corresponding counts on the largest-gap frame were 101 of 104 and zero. Across that subset, shifted controls yielded 4–10 matches for the hybrid map and 2–8 for the archive map with the same faint centers.

The independent directions support a local problem with some archive solutions. This selected sample cannot establish an absolute ranking across the mission. The measurements are conditional on large initial disagreement. **We keep the original failure and the original pass rule.**

## Rejection and quality flags

Both hybrid and geometric rejected every reflected image and every tile scramble, **416 rejections per method**. We kept the [832 decisions](records/negatives-test.csv). Checks with a flat field, Gaussian noise, uniform noise, corrupted files, invalid floats and false pointing metadata are in the [CLI audit](cli_audit.py). A finite set of controls cannot bound the false acceptance rate on arbitrary instruments.

For hybrid, 199 of 200 frames with `DQUALITY=0` passed. All eight with `DQUALITY=2048` passed. The flagged frames are from camera 1 in sectors 25 and 26. Their median grid p95 was 1.769″, versus 1.934″ in the rest. We kept the raw flags and did not infer a specific observing event or any causal effect. All 48 [southern validation](records/plates-validation.csv) frames passed. Of 160 [training frames](records/plates-train.csv), 159 passed, including all but the outlier discussed in the [optics study](PROTOCOL.md#what-detector-identity-buys).

## Runtime and replay

On one Intel Core Ultra 9 275HX laptop CPU with the Rust 1.91.1 release build, we warmed the index and solver and interleaved methods three times for every frame. Medians below first summarize each frame and then all 208 frames. They include the Python call boundary, the full detection and alignment and the result buffer. Reading files, building the index, measuring faint stars, checking the reference and writing exports are separate. A single observed index build took 72.651 ms.

| Method | Hybrid | Geometric | Neural | Fixed | Log | Moment | Pooled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Warm ms | 10.954 | 13.815 | 11.259 | 11.002 | 10.844 | 10.903 | 14.092 |

Hybrid was faster on 206/208 images with a median geometric/hybrid time ratio of 1.224. [Raw plate timings](records/timing/time-test.csv) include 4,368 measurements. In the separate [CPU locator microbenchmark](records/timing/time-faint-test.csv) the median of 16 field medians across seven repetitions was 1.555 μs per peak for the faint network and 30.249 μs for the response fit. This compares two particular batched implementations in PyTorch and NumPy/SciPy, including field setup. It does not establish an intrinsic algorithmic speed ratio or predict browser performance.

An independent clean checkout on the same Windows host with CPU-only PyTorch regenerated [16 of 16 tables](records/measurement-replay.csv) byte for byte. A separate CUDA refit reproduced [22 of 22 files](records/replay.csv), including all 13 weight files. [Reproduction steps](../docs/reproduce.md) specify the environments, inputs and checks. These local checks do not imply identical floating-point bytes on other machines or independent validation by another team.
