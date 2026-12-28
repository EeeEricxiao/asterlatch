# Data and credit

## What this repository licenses

The [MIT license](LICENSE) covers AsterLatch source, our numerical fit and our trained neural network weights. A star table, when supplied separately or bundled as a distinct data block for the offline lab, keeps its own terms. You can replace the table without editing the solver or rebuilding the models.

## Star table

[HYG Database v4.1](https://github.com/astronexus/HYG-Database/tree/c7f7f883fe678cc7680169a50ccd7dcc49b060ce/hyg/CURRENT) by [David Nash](https://github.com/astronexus), [The Astronomy Nexus](https://www.astronexus.com/projects/hyg). The database combines Hipparcos, the Yale Bright Star Catalog and the Gliese catalog. See the [field definitions](https://github.com/astronexus/HYG-Database/blob/c7f7f883fe678cc7680169a50ccd7dcc49b060ce/hyg/README.md) and the [original notice](https://github.com/astronexus/HYG-Database/blob/c7f7f883fe678cc7680169a50ccd7dcc49b060ce/LICENSE).

**HYG and our adapted data are licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)**. [Legal code](https://creativecommons.org/licenses/by-sa/4.0/legalcode.en). When sharing the data, retain credit and the license link, indicate changes and keep adaptations under the same license. No endorsement by the source authors is implied.

The [conversion](survey/catalog.py) keeps HIP identifiers, omits a scoring subset, propagates stellar directions to 2019.5, combines visual magnitude and color into a proxy, sorts and quantizes the results. This derivative by EeeEricxiao is distributed as `stars.acat`. It contains 94,364 rows. The fitting table deliberately omits the 23,587 HIP numbers ending with a 4 or a 9. Any adapted HYG rows in demonstrations carry the same data license. The software does not require access to the original CSV at inference.

| Asset | SHA-256 |
| --- | --- |
| `hygdata_v41.csv` | `d9f69fd86bbf90a4e4d52b4c5c53eacfa6dfc0bfdef85bfd94f095e0bebe4ebd` |
| `stars.acat` | `b2dfe8399e3e1cfdbf6ce9e62fdbe4f64e6f4c9a74f0d3c9022c6945c46ac527` |

## Space telescope imagery and calibration

This project uses data from NASA's Transiting Exoplanet Survey Satellite (TESS). The NASA Explorer Program funds participating U.S. institutions. The observations came from the Mikulski Archive for Space Telescopes (MAST) at the Space Telescope Science Institute. Under NASA contract NAS5-26555, the Association of Universities for Research in Astronomy operates the institute. See the archive's [data-use policy](https://archive.stsci.edu/publishing/data-use) and [mission acknowledgments](https://archive.stsci.edu/publishing/mission-acknowledgements).

The [observation plan](survey/PROTOCOL.md) defines the calibrated images. For synthetic localization training we use the 2018 pixel response files from [the public MAST bucket](https://stpubdata.s3.us-east-1.amazonaws.com/?list-type=2&prefix=tess%2Fpublic%2Fmodels%2Ftess20182431636). The [receipt list](survey/records/calibration.csv) pins the 16 MAT files. See [MAST's PRF tutorial](https://spacetelescope.github.io/mast_notebooks/notebooks/TESS/interm_tess_prf_retrieve/interm_tess_prf_retrieve.html) for the instrument's phase sampling and the later revision. We keep the early response for all sectors to study transfer. We do not assert that this is the recommended photometry response for later observations.
The lab and standalone raw sample contain the [sector 7, camera 2, CCD 3 observation](https://stpubdata.s3.us-east-1.amazonaws.com/tess/public/ffi/s0007/2019/013/2-3/tess2019013115936-s0007-2-3-0131-s_ffic.fits) from the validation split. The conversion removes the headers, uncertainty extension and overscan, and serializes the science array in little-endian order. The hosted `science.alz` is a lossless gzip of its four byte planes. The [pixel digest](survey/records/validation-sources.csv) identifies the exact source crop. No image from an end user is included.

## Gaia cross-checks

The plate solver has no Gaia input. Independent diagnostics query [ESA's Gaia mission](https://www.cosmos.esa.int/gaia) data, processed by the [Gaia Data Processing and Analysis Consortium (DPAC)](https://www.cosmos.esa.int/web/gaia/dpac/consortium). DPAC receives support from national institutions, especially those party to the Gaia Multilateral Agreement. See [credit instructions](https://gea.esac.esa.int/archive/documentation/GDR3/Miscellaneous/sec_credit_and_citation_instructions/) and the [DR3 source data model](https://gea.esac.esa.int/archive/documentation/GDR3/Gaia_archive/chap_datamodel/sec_dm_main_source_catalogue/ssec_dm_gaia_source.html).

* Gaia Collaboration et al. (2016), [The Gaia mission](https://arxiv.org/abs/1609.04153).
* Gaia Collaboration et al. (2023), [Gaia Data Release 3. Summary of the content and survey properties](https://doi.org/10.1051/0004-6361/202243940).

The repository stores measurements and retrieval details. Source rows from Gaia remain external.
