# Faint stars outside the fit

The [sector 1 corner check](EDGE.md) motivated this second experiment. The sampling rule below was decided before downloading any northern exposure. There is one field per detector, and each of the 13 northern sectors appears. The experiment complements the 208-image plate panel. It does not estimate mission-wide rates.

## Design

Number cameras and CCDs from zero, with `s = 4 × camera + CCD`. Use sector `14 + (7s + 3) mod 13` and the corner `q = camera XOR CCD`. A set low bit selects the high-x interval and a set high bit selects high y. Low is [0,512) and high is [1536,2048) in science pixels. Use the same rule on four development fields (sector, s) = (4,0), (7,6), (11,11), (4,13) to check the implementation.

Place a three-degree Gaia DR3 cone on the archived header's projected square center rounded to 0.001 degree. Keep RP magnitudes from 9 to 13.5 inclusive with both proper motions. Propagate each direction to the fractional UTC year of the public exposure using the supplied motions and reference epoch, without parallax or aberration terms. Run all plate methods without feeding this table to the solver. The archive header is used for cone placement and as a comparator, never to choose matches or to select a winning solution. Require all comparison positions to be inside the query with margin.

Choose peaks by the same pixel-only procedure as [the original check](EDGE.md), including the four-pixel image margin and exclusion around every input probe and bright registration candidate. The only change is the corner. Score every eligible peak against the nearest member of the downloaded cone. Report distances, distinct Gaia counterparts inside 5, 10 and 21 arcseconds, and counts at 5 arcseconds for eight local offset controls. Nearest neighbors can be chance alignments, especially in crowded fields. The independent data release can contain the same physical stars as HYG. Peak exclusion separates the measurement pixels, not the input sky.

## Comparisons

The primary pair is hybrid coordinates and hybrid positions versus geometric coordinates and log positions. Both estimate the pose and the peak position from pixels. Also keep the original archive WCS and log positions. On the same hybrid map vary the locator alone, including a classical iterative fit to the measured 2018 response and a neural-only readout. The neural-only readout uses the gated centroid network after hybrid registration. These additional localizations do not change the plate. Fit the response with the sensor estimated by the classifier, giving the model-based control access to the same spatial field as the network. Both estimators reuse the same underlying calibration release.

Use the 16 field medians as the summary units. Keep missing results visible and record query digests. Do not use Gaia measurements to select weights. See [data sources and acknowledgments](../DATA.md#gaia-cross-checks).

## Addendum after the initial southern comparison

The four validation panels exposed a limitation of the bright-star network. Using the same hybrid plate for each estimator, its median field p95 on the fainter sample was 6.95 arcseconds. The eight-step classical response fit reached 4.50. This outcome motivated a separate faint-source head. It does not update the plate, the pool of peaks or any of the original comparisons.

* Draw 1,024 random 13 × 13 backgrounds per training image. Inject a measured response at a known uniform subpixel phase, perturb its width, choose a target peak log-uniformly between 550 and 5,500 electrons/s and add noise. Supervise the displacement from the resulting integer maximum. Use an equal-capacity blank-sky ablation with the same sequence of phases, chip locations, response perturbations and additive noise. Selection masks can differ because the measured local maxima change.
* Use the final update of 6,000 with seed 521 for deployment and 522 and 523 for repetition. A separate injection experiment uses the 48 validation skies with a fresh draw of 1,024 backgrounds per image. Compare all six networks, the original bright head, the log fit and the response fit using the **known** injected position and sensor. These are simulations with a shared rendering model, not real sky errors. Include difficult blends under the same pixel-only selection.
* Add the seed-521 sky and blank heads to the fixed hybrid plate comparison for both Gaia panels, after committing the model choice. Use the estimated sensor. No Gaia positions or associations enter training, checkpoint selection or pose estimation. Report either outcome. Repeat on actual measurements because calibration drift, neighboring stars and possible training-sky overlap differ from the controlled test.
