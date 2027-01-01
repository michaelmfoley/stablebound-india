# StableBound-India

**District-level crop statistics for India, 1998–2022, on boundaries that do not change.**

- **Download the data:** https://doi.org/10.5281/zenodo.21653283 (Zenodo)
- **Explore it on a map:** https://michaelmfoley.github.io/stablebound-india/crops.html
- **See how the districts changed:** https://michaelmfoley.github.io/stablebound-india/lineage.html
- **Read the paper:** Foley et al., *Earth System Science Data*, submitted
- **The method as a Python package:** [stablebound](https://github.com/michaelmfoley/stablebound)

## Motivation

Districts in India frequently change boundaries. There were 478 districts by the end of 1991 and 785 districts by 2024. From 1991 to 2025, we documented 1,031 total changes along the way, including splits, merges, renamings, and state shifts. Each change potentially breaks a district crop statistics time series. For example, when a district is split, its rice area may appear to drop suddenly overnight as part of it is now reported under a new name. If we recombine the new districts, though, the total should match the statistics of the old district. Doing this for every district change produces a "stable boundary".

StableBound-India does this for all of India. Using seasonal, district-level crop statistics (1998 - 2022), we group districts into **stable units**, whose outer boundary stays the same through the whole record, to produce a stabilized record of crop production in India. Each stable unit aggregates the area and production data for the districts contained within it. Every time series then covers the same land in every year, so a change in the numbers reflects an actual change in data.

## What you get

- **Crop statistics:** area, production and yield of 48 crops in up to six seasons, for 518 stable units (on the 1998 stable boundary -- options exist for stable boundaries back to other base years), every year from 1998 to 2022. They come from the district tables of the Directorate of Economics and Statistics (DES), Ministry of Agriculture and Farmers' Welfare.
- **Maps of the stable units** (GeoJSON), one for each possible starting year from 1998 to 2022. The 1998 stable boundary has 518 stable units. A later starting year gives smaller units and a shorter record.
- **The administrative history:** every documented change to India's districts from 1991 to 2025, as a table linking each district to the ones it came from.
- **Everything needed to rebuild it:** the Ministry's original tables and every intermediate file.

## Quick start

1. Download `stablebound-india-deposit.zip` from [Zenodo](https://doi.org/10.5281/zenodo.21653283) (about 100 MB) and unzip it anywhere (0.9 GB).
2. To use the data, you need nothing else. The main file is `products/crop_stats_stabilized_wide.csv`, with one row per stable unit, crop, season and year:

   ```python
   import pandas as pd
   import geopandas as gpd

   stats = pd.read_csv("stablebound-india-deposit/products/crop_stats_stabilized_wide.csv")
   units = gpd.read_file("stablebound-india-deposit/products/stable_boundaries/stable_1998.geojson")

   rice_2010 = stats.query("crop == 'Rice' and year == 2010").groupby("stable_id")["area_ha"].sum()
   units.merge(rice_2010, on="stable_id").plot(column="area_ha", legend=True)
   ```
3. To rebuild it, or to reproduce the paper, clone this repository and run:

   ```bash
   conda env create -f environment.yml
   conda activate stablebound-india
   make data-root DATA=/path/to/stablebound-india-deposit   #  set once to where you unzipped the data deposit

   make all      # rebuilds the statistics from the deposit (about a minute)
   make paper    # every number, table and figure in the paper (about 50 minutes - the largest component is the different breakpoint runs discussed in the paper)
   ```

**New to using data like this?** [`docs/GETTING_STARTED.md`](https://github.com/michaelmfoley/stablebound-india/blob/main/docs/GETTING_STARTED.md) walks through loading the dataset and making standard plots, such as one crop in one year, national and state series by season, and one district's crop time series. [`docs/REFERENCE.md`](https://github.com/michaelmfoley/stablebound-india/blob/main/docs/REFERENCE.md) describes what is in the data and why: every file and column, the `notes` codes, how the statistics are processed, and the known and suspected issues. [`docs/RUNNING_PIPELINE.md`](https://github.com/michaelmfoley/stablebound-india/blob/main/docs/RUNNING_PIPELINE.md) explains how to rebuild the dataset and the paper from the code.

## Before you use it

- **The record ends in 2022.** In 2023-24 the Ministry changed how it assigns crops to seasons. Most states now report their Autumn and Winter crops as Kharif. Kharif rice therefore jumps from 29 to 41 million hectares between 2022 and 2023, which primarily reflects this change in labels. The incomplete years 1997, 2023 and 2024 are in the deposit's `supplementary/` folder, as reported and not stabilized. Updates to the new reporting system will be released in a forthcoming version.
- **A missing district is not the same as zero.** Each row says which districts a stable group value came from and which districts did not report in that stable group (`constituent_ids`, `missing_unit_ids`, `complete`). The source cannot tell "grows none of that crop" from "did not report that crop".
- **Eight source values are suspected to be wrong.** We published them as reported and flag them in the `notes` column, so filtering out rows whose `notes` contain `suspected_defect:` removes them (the column carries other codes too; see "Data notes"). One example is Haryana's 2020-21 cotton, which was entered in thousands of bales under a header of bales.
- **Some crops are not here.** Chickpea (gram) is in the Ministry's tables we use starting only in 2021, so it is left out of the whole record.
- **The source has gaps.** Jharkhand reports nothing in 2000–2001, and Delhi has no district figures. A blank region on the map is not necessarily a boundary problem and may reflect gaps in the source data.
- **Seasonal resolution is preferred to annual resolution.** Where a district reports a crop both for the whole year and by season, the seasonal rows are kept and the whole-year row is dropped (405 rows; `make all` lists each in `out/05_model_inputs/dropped_whole_year.csv`).

The full list of considerations is in [`docs/REFERENCE.md`](https://github.com/michaelmfoley/stablebound-india/blob/main/docs/REFERENCE.md#4-known-and-suspected-issues).

## Data notes

The statistics come in two files. The long file, `crop_stats_stabilized.csv`, is the complete record. The wide file, `crop_stats_stabilized_wide.csv`, puts area, production and yield on one row. The wide file is easier to plot but leaves out some of that detail. Both start with a `base_year` column (1998) and join to `stable_1998.geojson` on `stable_id`.

The `notes` column is empty on almost every row. When it is not, it holds one or more of these codes separated by `;`:

| code                         | found in                                    | what it means                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| ---------------------------- | ------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `suspected_defect:<name>`  | both statistics files and the district file | The value includes a source figure suspected to be wrong, but the value is published as reported. Each `<name>` is described with its evidence in `pipeline/suspected_defects.csv`.                                                                                                                                                                                                                                                                                         |
| `whole_year_dated_as_rabi` | both statistics files and the district file | A `Whole Year` row dated at the second calendar year of its agricultural year, its harvest year, instead of the first, because the state files the crop by season almost only as Rabi or Summer (at least 99 % of its seasonal area in every year it does). Like a Rabi row, it belongs to the agricultural year one before its `year`. The rule and its evidence are in `pipeline/_whole_year_rule.py` and the deposit's `supplementary/whole_year_rabi_dating.csv`. |
| `shared_id`                | the district file                           | The source reported a new district before it officially existed, so its rows are filed under the district it came from, e.g. Raipur, Baloda Bazar and Gariaband all under Raipur in 2011. The stable statistics are unaffected. In the district file, group by district name, not by `ADM2_ID`, around such years.                                                                                                                                                            |

## What is in this repository

```
pipeline/    the steps that build the dataset, 01 to 09, run in order by the Makefile
analysis/    the paper's checks, including comparisons with ICRISAT and FAOSTAT along with the breakpoint analyses
figures/     one script per figure in the paper
viewer/      builds the two interactive pages: crop explorer and district lineage explorer
tools/       preparing the district boundary file
tests/       automated checks (pytest)
docs/        guides for users, and the full reference
data/        the present-day district boundaries, and where they come from
```

[`docs/RUNNING_PIPELINE.md`](https://github.com/michaelmfoley/stablebound-india/blob/main/docs/RUNNING_PIPELINE.md) explains how to run each part, which script makes each figure and table in the paper, and how to check a run. [`docs/REFERENCE.md`](https://github.com/michaelmfoley/stablebound-india/blob/main/docs/REFERENCE.md) describes what each output contains.

## Sources and acknowledgements

- **Crop statistics:** Directorate of Economics and Statistics (DES), Ministry of Agriculture and Farmers' Welfare, Government of India, district-wise crop tables ([data.desagri.gov.in](https://data.desagri.gov.in/website/crops-apy-report-web)), and the 2021-22 to 2024-25 workbook from the Unified Portal for Agricultural Statistics ([upag.gov.in](https://www.upag.gov.in/)).
- **District boundaries:** derived from Geolocet's India district boundaries ([geolocet.com](https://geolocet.com), 2024), published with Geolocet's written permission, which we gratefully acknowledge. India's national outline comes from geoBoundaries ([geoboundaries.org](https://www.geoboundaries.org)). See [`data/README.md`](https://github.com/michaelmfoley/stablebound-india/blob/main/data/README.md).
- **Reference series used to check the data:** ICRISAT's District Level Database and FAOSTAT, as cited in the paper.

## Citation

Please cite the paper (Foley, M. M., Eilerts, G., Anderson, W., Huybers, P., and Proctor, J.: StableBound-India: A District-Level Crop Production Dataset for India with Statistics Stabilized Across Changing Boundaries Using Administrative Lineage Records, *Earth System Science Data*, submitted) and the dataset (https://doi.org/10.5281/zenodo.21653283). [`CITATION.cff`](https://github.com/michaelmfoley/stablebound-india/blob/main/CITATION.cff) has both in machine-readable form.

## License

The code is released under the MIT License ([`LICENSE`](https://github.com/michaelmfoley/stablebound-india/blob/main/LICENSE)). The dataset is released under CC BY 4.0, as stated in the Zenodo record. The boundary files are derived from Geolocet's district boundaries and published with Geolocet's permission.
