# A discrepancy worth checking

One of the 160 training views fails the plate threshold. On `s0001-2-1`, two plate maps disagree by about 0.17 arcseconds at center and 1,867 at (2047, 2047). The file uses a ninth-order SIP solution. [NASA's sector 1 issue list](https://heasarc.gsfc.nasa.gov/docs/tess/sector_1_star_list.html) mentions camera 2 geometry errors affecting some target stamps. It does not diagnose this particular FFI.

This is a post hoc diagnostic on an already identified outlier. We have inspected the image, both maps, their HYG residuals and the number of eligible peaks. Before requesting an independent catalog, fix the following check. Do not use its outcome to change any fit or to reclassify the training result.

* Use the corner with both zero-based science coordinates at least 1536. Leave a four-pixel margin at the outer border. Detect 7 × 7 maxima with raw values strictly between 600 and 8,000. Subtract the 9 × 9 rim median. Require a peak of 600–4,000 electrons/s, rim height below 25% of peak and a positive 7 × 7 aperture sum of 1.45–15 times peak. Keep only candidates with Chebyshev distance greater than eight pixels from **every** selected classifier probe and bright registration candidate. This leaves 365 faint peaks. Measure positions with the same axis-wise log peak for both maps.
* Query Gaia DR3 in a three-degree cap enclosing both projected corners. Propagate directions with the tabulated proper motions from the reference epoch to 2018.58. Use no parallax or annual aberration adjustment. Skip missing proper motion. The solver never receives this catalog.
* For every peak under each map, report nearest-source angular distances and count unique sources inside 5, 10 and 21 arcseconds. Apply the same test to eight directions offset by 120 arcseconds around each prediction, as a local chance-coincidence check. These are associations, not known stellar identities. Do not discard a peak for failing either coordinate map. The corner and flux interval were chosen for this investigation and are not a representative mission sample.

```sql
SELECT TOP 50000 source_id,ra,dec,ref_epoch,pmra,pmdec,phot_rp_mean_mag FROM gaiadr3.gaia_source WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',337.25,-57.5,3.0)) AND phot_rp_mean_mag BETWEEN 9 AND 13.5 AND pmra IS NOT NULL AND pmdec IS NOT NULL ORDER BY source_id
```


## What the independent table shows

The archive returned 4,634 rows. [All distances and counts](records/edge.csv) include every candidate peak. The [script](corner.py) checks a pinned response digest and uses a common photometric position under both maps. See [Gaia credits](../DATA.md#gaia-cross-checks).

| Position map | Nearest-source median | Nearest-source p95 | Unique within 5″ | Within 10″ | Within 21″ |
| --- | ---: | ---: | ---: | ---: | ---: |
| AsterLatch hybrid | 1.30″ | 3.42″ | 356 | 358 | 359 |
| Archived FFI header | 90.80″ | 226.52″ | 0 | 3 | 18 |
| Eight shifts of hybrid | 118–120″ | 120–123″ | 0 | 0–2 | 2–8 |
| Eight shifts of header | 77–134″ | 209–246″ | 0–2 | 1–5 | 4–18 |

The spatial agreement of the first row is strong evidence of a **local discrepancy in this header**. The nearest Gaia neighbor of a badly shifted prediction need not be the true counterpart, so even a 90.80″ median does not measure the full systematic displacement. There is no direct stellar observation at the extreme corner pixel. We keep the original training miss (159/160 hybrid plate passes). This frame contributed to the training of the detector classifier and its own optical prior. It cannot establish generalization.
