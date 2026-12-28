# Faint stars outside the fit

The [sector 1 corner check](EDGE.md) motivated this second experiment. The sampling rule below was decided before downloading any northern exposure. There is one field per detector, and each of the 13 northern sectors appears. The experiment complements the 208-image plate panel. It does not estimate mission-wide rates.

## Design

Number cameras and CCDs from zero, with `s = 4 × camera + CCD`. Use sector `14 + (7s + 3) mod 13` and the corner `q = camera XOR CCD`. A set low bit selects the high-x interval and a set high bit selects high y. Low is [0,512) and high is [1536,2048) in science pixels. Use the same rule on four development fields (sector, s) = (4,0), (7,6), (11,11), (4,13) to check the implementation.

Place a three-degree Gaia DR3 cone on the archived header's projected square center rounded to 0.001 degree. Keep RP magnitudes from 9 to 13.5 inclusive with both proper motions. Propagate each direction to the fractional UTC year of the public exposure using the supplied motions and reference epoch, without parallax or aberration terms. Run all plate methods without feeding this table to the solver. The archive header is used for cone placement and as a comparator, never to choose matches or to select a winning solution. Require all comparison positions to be inside the query with margin.

Choose peaks by the same pixel-only procedure as [the original check](EDGE.md), including the four-pixel image margin and exclusion around every input probe and bright registration candidate. The only change is the corner. Score every eligible peak against the nearest member of the downloaded cone. Report distances, distinct Gaia counterparts inside 5, 10 and 21 arcseconds, and counts at 5 arcseconds for eight local offset controls. Nearest neighbors can be chance alignments, especially in crowded fields. The independent data release can contain the same physical stars as HYG. Peak exclusion separates the measurement pixels, not the input sky.

## Comparisons

The primary pair is hybrid coordinates and hybrid positions versus geometric coordinates and log positions. Both estimate the pose and the peak position from pixels. Also keep the original archive WCS and log positions. On the same hybrid map vary the locator alone, including a classical iterative fit to the measured 2018 response and a neural-only readout. The neural-only readout uses the gated centroid network after hybrid registration. These additional localizations do not change the plate. Fit the response with the sensor estimated by the classifier, giving the model-based control access to the same spatial field as the network. Both estimators reuse the same underlying calibration release.

Use the 16 field medians as the summary units. Keep missing results visible and record query digests. Do not use Gaia measurements to select weights. See [data sources and acknowledgments](../DATA.md#gaia-cross-checks).
