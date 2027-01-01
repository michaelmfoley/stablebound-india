# Reference: what is in the data, and why

This document describes every file and column, every code in the `notes` column, every processing decision with its reason, and every known issue in the full data release. This is a reference document, while the two following documents are meant to guide a user through the data and code:

- To learn to use the data with worked examples, read [`GETTING_STARTED.md`](GETTING_STARTED.md).
- To rebuild the data or reproduce the paper, read [`RUNNING_PIPELINE.md`](https://github.com/michaelmfoley/stablebound-india/blob/main/docs/RUNNING_PIPELINE.md) in the code
  repository on Github.

Contents:

1. [What the release contains](#1-what-the-release-contains)
2. [Columns and codes](#2-columns-and-codes)
3. [How the statistics are processed](#3-how-the-statistics-are-processed)
4. [Known and suspected issues](#4-known-and-suspected-issues)
5. [Version history](#version-history)

---

## 1. What the release contains

|                                              |                                                                                                                                                                             |
| -------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Source                                       | District crop statistics of the Directorate of Economics and Statistics (DES), Ministry of Agriculture and Farmers' Welfare: the historical tables and the 2021-24 workbook |
| Years                                        | harvest years 1998–2022 (see [Harvest years](#harvest-years-and-agricultural-years))                                                                                        |
| Crops                                        | 48                                                                                                                                                                          |
| Seasons                                      | Kharif, Autumn, Winter, Rabi, Summer, Whole Year                                                                                                                            |
| Measures                                     | area (ha), production (MT), yield (MT/ha)                                                                                                                                   |
| Spatial unit                                 | the stable group: one or more districts whose combined outline does not change from 1998 to 2022                                                                            |
| Stable groups                                | 529 at base year 1998, of which 518 carry statistics                                                                                                                        |
| District-level records in the release window | 701,097                                                                                                                                                                     |
| Rows of the stabilized long file             | 857,721 (288,127 area, 284,797 production, 284,797 yield)                                                                                                                   |

### Stable groups and the base year

A district can split, merge with another, redistribute territory, or be renamed. A **stable group** is the smallest set of districts whose combined land is the same in every year of the data record, meaning that every district that exchanged land with another district over a given time period is placed into the same stable group. About three quarters of the groups are a single present-day district, and the largest stable group holds 13 present-day districts. A stable group's `stable_id` is the id of one of its districts, which is why it looks like a district id.

The stable groups are defined from a **base year**, and a set of stable groups is valid only from its base year forward. The release uses base year **1998**, the first harvest year with every season (see [The release window](#the-release-window-19982022)). A later base year gives finer stable groups and a shorter data record:

| base year      | stable groups with statistics | years covered        |
| -------------- | ----------------------------- | -------------------- |
| **1998** | **518**                 | **1998–2022** |
| 2005           | 568                           | 2005–2022           |
| 2015           | 641                           | 2015–2022           |

The data release ships the boundaries for every base year from 1998 to 2022, but we include statistics only on base year 1998. Building the statistics on another base year is covered in `RUNNING_PIPELINE.md`.

### The deposit

The Zenodo deposit holds the dataset (`products/`), everything needed to rebuild it, and the supporting files:

```
products/          the dataset
intermediates/     the inputs to the stabilizing step and the district-level statistics
supplementary/     files that support the dataset but are not part of it
raw/               the Ministry's tables as downloaded: 12 crop-family .xls files and the
                   DES 2021-24 workbook
adaptive/          the breakpoint counts behind the paper's adaptive-coarsening figure
posteriors/        the two breakpoint (BEAST) files the paper's figures read
results/           outputs of the paper's comparison steps that need files the deposit
                   cannot ship (see RUNNING_PIPELINE.md)
external/          README.txt only, covering where to put those files
docs/              this file, the README, GETTING_STARTED.md, the list of suspected source
                   defects, and LICENSE.txt
```

**Files in `products/`, which covers the dataset:**

| file                                               | what it holds                                                                                                                                                                                         |
| -------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `crop_stats_stabilized.csv`                      | **the authoritative stable file.** One row per stable group, year, season, crop and measure, with the districts each value came from ([columns](#the-stabilized-long-file))                     |
| `crop_stats_stabilized_wide.csv`                 | the same statistics with area, production and yield on one row; a convenience for plotting, without the per-measure district lists ([columns](#the-wide-file))                                         |
| `stable_boundaries/stable_<year>.geojson`        | the stable groups of each base year 1998–2022, one polygon per group; each lists its present-day districts in `source_ids`. The stable statistics join to `stable_1998.geojson` on `stable_id` |
| `remap.json`                                     | every district id to the 1998 stable group that contains it                                                                                                                                           |
| `name_history.csv`                               | the name of every district in every stable group in every year (10,553 rows)                                                                                                                          |
| `snapshots.json`                                 | the district ids that exist in each year                                                                                                                                                              |
| `completeness_report.csv`                        | for each crop measure and year, how many group values are complete                                                                                                                                    |
| `suspected_defect_cells.csv`                     | every cell of the long file that contains a suspected source defect (1,872 rows; [Suspected defects in the source](#suspected-defects-in-the-source))                                                  |
| `India_modern_with_ids.geojson`                  | present-day district boundaries with our district ids                                                                                                                                                 |
| `unmatched_features.geojson`                     | the one boundary feature with no district id, named in the file "Disputed area, no statistics (Indian claim; source geoBoundaries)"                                                                   |
| `summary.json`, `shapefile_vintage_report.txt` | counts and the boundary file's dating, for checking                                                                                                                                                   |

**Files in `intermediates/`, which covers outputs of the pipeline:**

| file                                         | what it holds                                                                                                                                                                            |
| -------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `04_crop_stats_with_ids.csv`               | **the district file**: the statistics as the Ministry reports them, one row per district, year, season and crop, with our district id (`ADM2_ID`) ([columns](#the-district-file)) |
| `02_crop_stats_merged.csv`                 | the same before district ids are attached                                                                                                                                                |
| `lineage_adm2.xlsx`, `lineage_adm1.xlsx` | the relationship tables: every split, merge, transfer and rename of districts and states                                                                                                 |
| `baseline_1991.csv`, `name_changes.xlsx` | the 1991 starting list of districts, and the renames                                                                                                                                     |
| `03_admin_snapshots.csv`                   | every district's name and state in every year                                                                                                                                            |
| `04_matching/match_log.csv`                | how each district name in the statistics was matched to an id, for every harvest year 1997–2024                                                                                         |
| `cpcv2_crosswalk_IN.csv`                   | the Ministry's crop names to CPCv2 codes                                                                                                                                                 |

The two large CSVs stop at agricultural year 2022-23, because the stabilizing step needs that year's Rabi and Summer rows (harvest year 2023 for the dataset's last agricultural year). Those seasons are not included in the dataset.

**Files in `supplementary/`, which covers files that may be useful but are not directly produced from the pipeline:**

| file                             | what it holds                                                                                                                                                                                      |
| -------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `crop_stats_partial_years.csv` | harvest years 1997 (11,370 rows), 2023 (22,460) and 2024 (6,884), as reported, by district id, not stabilized ([why](#the-release-window-19982022))                                                 |
| `whole_year_rabi_dating.csv`   | the 32 state–crop pairs whose Whole Year rows are dated at the harvest year, with the evidence for each ([why](#harvest-years-and-agricultural-years))                                             |
| `dropped_whole_year.csv`       | the 405 Whole Year values removed because the same district, crop and year also has season rows, each with the seasonal total that replaces it ([why](#whole-year-rows-that-duplicate-season-rows)) |

### Not in the deposit

Five files that the paper's comparisons use are not redistributed here: ICRISAT's district statistics, GADM 4.1 and GAUL 2025 (public downloads), and ICRISAT's 1966 district boundaries and the documentation of its apportioned data (not publicly distributed, available from the authors on request). The dataset itself does not depend on any of them. `RUNNING_PIPELINE.md`, section 2, says where to get each file and what the rebuild does without them. `external/README.txt` gives each file's checksum.

---

## 2. Columns and codes

### The stabilized long file

`crop_stats_stabilized.csv`. One row is one measurement.

| column               | meaning                                                                                                                                                                        |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `base_year`        | the base year of the stable groups (1998); join to `stable_<base_year>.geojson` on `stable_id`. A join to another base year's groups silently drops the ids that set lacks |
| `stable_id`        | the stable group                                                                                                                                                               |
| `year`             | the harvest year ([Harvest years](#harvest-years-and-agricultural-years))                                                                                                       |
| `season`           | Kharif, Autumn, Winter, Rabi, Summer or Whole Year                                                                                                                             |
| `crop`             | the Ministry's crop name, for example `Rice` or `Moong(Green Gram)`                                                                                                        |
| `crop_code`        | its CPCv2 code                                                                                                                                                                 |
| `indicator`        | `area`, `production` or `yield`                                                                                                                                          |
| `unit`             | `ha`, `MT` or `MT/ha`                                                                                                                                                    |
| `value`            | the measurement, in `unit`                                                                                                                                                   |
| `constituent_ids`  | the districts this value was summed from                                                                                                                                       |
| `missing_unit_ids` | the districts of the group that were on that year's district list and did not report                                                                                           |
| `complete`         | true when `missing_unit_ids` is empty                                                                                                                                        |
| `notes`            | empty, or codes ([below](#codes-in-the-notes-column))                                                                                                                           |
| `variable`         | the internal variable name, for example `rice_area_ha`                                                                                                                       |

**A missing district may simply not grow the crop.** The source does not distinguish a district that grows none of a crop from one that did not report it, so `complete = False` means only that "not every district reported", not "the value is too low".

**A yield is computed only from the districts that reported both area and production.** Its `constituent_ids` can therefore be fewer than the area row's, and the yield is not always the production row divided by the area row. For a yield over a larger region, divide its production by its area, using only rows where both exist.

### The wide file

`crop_stats_stabilized_wide.csv` has one row per stable group, year, season and crop, with `area_ha`, `production_mt` and `yield_mt_ha` side by side, `crop_code`, `notes`, and two provenance columns:

- `complete_all`: true when every measure present on the row is complete;
- `yield_constituent_ids`: the districts the yield was computed from.

 It should be noted that area, production and yield do not all come from the same districts for 671 of the total 284,797 rows with a yield. The long file details which districts contribute to which measurements for those rows.

### The district file

`intermediates/04_crop_stats_with_ids.csv` has reformatted the Ministry's rows and columns and adds three new ones:

| column      | meaning                                                  |
| ----------- | -------------------------------------------------------- |
| `ADM2_ID` | our id for the district the row was matched to           |
| `FNID`    | the FEWS NET code for that district, derived from our id |
| `notes`   | empty, or codes ([below](#codes-in-the-notes-column))     |

`Year` is the harvest year, `Source Year` the agricultural year as the Ministry writes it (`2012-13`), `Crop` the CPCv2 code and `Source crop` the Ministry's crop name. The rows with `ADM2_ID = __FILTER__` are Delhi's state total, which the dataset leaves out.

### Codes in the `notes` column

Empty on almost every row; otherwise one or more codes joined with `;`.

| code                         | in                            | meaning                                                                                                                                                                                                                                                                                                                                                                                                                                                  | rows                                   | listed in                                                                                     |
| ---------------------------- | ----------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------- | --------------------------------------------------------------------------------------------- |
| `suspected_defect:<name>`  | long, wide and district files | The value contains a source figure suspected to be wrong, but it is published as reported ([Suspected defects in the source](#suspected-defects-in-the-source))                                                                                                                                                                                                                                                                                           | 1,872 long, 668 wide, 849 district     | `docs/suspected_defects.csv`, one row per defect with its evidence                          |
| `whole_year_dated_as_rabi` | long, wide and district files | A Whole Year row dated at its harvest year, because its state files the crop almost only as Rabi or Summer. The data belongs to the agricultural year before its `year`, like a Rabi row ([why](#harvest-years-and-agricultural-years))                                                                                                                                                                                                                | 7,624 long, 2,548 wide, 2,731 district | `supplementary/whole_year_rabi_dating.csv`                                                  |
| `shared_id`                | district file                 | The row's `ADM2_ID` carries more than one source district name in that year. The source reported a new district before our list has it, so its rows are filed under the district it came from (in 2011, Raipur, Baloda Bazar and Gariaband are all filed under the old Raipur). The stabilized statistics are unaffected, because every part lies in the same stable group. Group the district file by `Admin 2`, not `ADM2_ID`, around such years | 1,327 rows in 32 district-years        | the district file itself; `intermediates/04_matching/match_log.csv` gives each name's match |

The partial-years file carries one code, `partial_harvest_year`, which names the seasons its year lacks.

---

## 3. How the statistics are processed

Each rule below is applied in code, and the reason is also written at the place in the code where it is applied.

### Harvest years and agricultural years

India's agricultural year runs from July to June and is written `2012-13`. The dataset dates every row at its **harvest year**:

| season                 | harvested in                             | agricultural year 2012-13 is `year` |
| ---------------------- | ---------------------------------------- | ------------------------------------- |
| Kharif, Autumn, Winter | the first calendar year                  | 2012                                  |
| Rabi, Summer           | the second calendar year                 | 2013                                  |
| Whole Year             | the first calendar year, except as below | 2012                                  |

A Whole Year row is an annual total with no season. It is dated at the first calendar year, except where a state files a crop by season almost only as Rabi or Summer. In those cases, the state's Whole Year rows are harvests of the second calendar year, and we date them like Rabi rows. In other words, for a state and an annual crop, if at least 99% of the seasonal area for that crop is Rabi or Summer in every agricultural year the state reports that crop by season (over at least five such years in 1998–2022), the Whole Year rows for that state and crop are dated at the second year and marked `whole_year_dated_as_rabi` (`pipeline/_whole_year_rule.py`). Perennial crops are excluded. This rule affects 32 state–crop pairs (2,731 district rows, 10.77 million ha), and the same pairs were selected for any seasonal area threshold we tested from 90% to 99% and any minimum timespan from three to five years.

Without the rule, Madhya Pradesh's 2009-10 record, which the state filed entirely as Whole Year, puts that year's wheat harvest in 2009, and national wheat area reads 16% above FAOSTAT in 2009 and 16% below it in 2010. With the rule both years are within 0.3%.

To recover the agricultural year from `year`, subtract one for Rabi, Summer and rows marked `whole_year_dated_as_rabi`, and nothing otherwise.

### The release window, 1998–2022

The source covers agricultural years 1997-98 to 2023-24, but harvest years 1997, 2023 and 2024 each lack whole seasons:

- **1997** has no Rabi or Summer, which belong to agricultural year 1996-97, outside the source.
- **2023 and 2024** follow the Ministry's season classification from agricultural year 2023-24, in which most states report their Autumn and Winter crops as Kharif, and Tamil Nadu and Kerala report Winter rice as Rabi. Kharif rice jumps from 28.56 to 40.73 million ha between 2022 and 2023, a change of labels, not of planting. 2024 has no Kharif at all, and both years were still marked preliminary when this release was built.

Appending them would put a definitional step at the start or end of every seasonal series, so the dataset covers 1998–2022 and the three years ship separately, as reported, in `supplementary/crop_stats_partial_years.csv`. Anyone extending the record past 2022 needs to re-express one side in the other's season classification. The window is set in `pipeline/_window.py`.

### Why the older Ministry tables, not the UPAG portal

The Ministry now publishes district statistics on the Unified Portal for Agricultural Statistics (UPAG). This release is built from the older DES district tables, because UPAG publishes fewer crops (no horticulture or spices) and three seasons (Kharif, Rabi and Summer) where the older tables have six. Where the two overlap they agree: over agricultural years 2013-14 to 2022-23, 99.29% of matched district area figures agree within 0.5%. The one systematic difference is moong (green gram) in the northwest. The comparison is in `upag_stats/UPAG_PORTAL_COMPARISON.md` in the repository, and is the starting point for any later version built from UPAG.

### Rows the source carries twice

The 2021-24 workbook repeats some rows the historical tables already have. We keep only one copy:

- **The same district under another spelling.** Konaseema (Andhra Pradesh) and Manendragarh (Chhattisgarh) appear in both sources for 2022-23 under different spellings and with identical figures. The workbook's names are mapped to the historical ones (`pipeline/_combine.py`). The build stops if any district still carries a row from both sources for the same year, season and crop.
- **The same crop under another name and season.** For Odisha in 2021-22 and 2022-23, the workbook repeats the historical tables' Autumn and Winter moong as Kharif and Rabi, under the name "Moong". The 72 copies are removed where area and production both agree, and they are listed in
  `out/02_diagnostics/issues_rename_and_season_duplicates_removed.csv`.

### Whole Year rows that duplicate season rows

Where a district, crop and agricultural year has both a Whole Year row and season rows, the season rows are kept and the Whole Year row is removed. This is the only place the dataset removes source values that are not duplicates or state totals:

- 405 values: 203 area values (163,028 ha) and 202 production values;
- 189 of the 405 differ by more than 1% from the seasonal total that replaces them;
- 203 of 74,972 Whole Year area values, 0.3%.

Every removed value is listed, with the seasonal total it was compared with, in `supplementary/dropped_whole_year.csv` (`pipeline/05_prepare_model_inputs.py`).

### Chickpea (Gram) and "Other Pulses" are left out

Neither is in the historical tables. Both appear only in the 2021-24 workbook, so they could cover at most 2021 and 2022. Both are removed before crop codes are assigned (`EXCLUDED_CROPS` in `pipeline/02b_apply_crop_codes.py`), and the removed rows are listed in
`out/02b_crop_codes/excluded_crops.csv`. As a result, India's largest pulse is absent from the data record. The workbook's Tur, Moong and Lentil are merged into Arhar/Tur, Moong (Green Gram) and Masoor by their CPCv2 code and have no such gap.

### Units

Area is in hectares, production in metric tonnes, yield in tonnes per hectare. Where the source uses other units, production is converted (`pipeline/_standardize.py`):

| crop        | source unit | conversion                                                   |
| ----------- | ----------- | ------------------------------------------------------------ |
| Coconut     | nuts        | 1,563 nuts per tonne, the Coconut Development Board's factor |
| Cotton      | bales       | 0.17 tonnes per bale                                         |
| Jute, Mesta | bales       | 0.18 tonnes per bale                                         |

Rice production is the Ministry's figure for milled ("cleaned") rice. FAOSTAT reports paddy, which the Ministry puts at 3/2 of milled rice.

### Matching district names to district ids

Each district name in the statistics is matched to the id of a district that exists in that year in the relationship table (`pipeline/_india_matcher.py`). The source sometimes reports a new district a year before or after the official date, so the matcher accepts an id up to one year outside its lifetime. When several ids fit, it prefers:

1. an id that carries the reported name;
2. then an id that existed in the year itself;
3. then the oldest.

Where a new district is reported before our list has it and no id of its own fits, its rows go to the district it came from and are marked `shared_id`. Every match is in `intermediates/04_matching/match_log.csv`.

### Which boundary changes form the stable groups

The present-day boundary file is dated 2024. Changes in the relationship table dated in or after the map's own year are left out when the stable groups are formed, because the map does not draw them (`pipeline/06_harmonize.py`). The relationship table itself ships with them. Four Rajasthan merges that the 2024 map itself requires (Neem Ka Thana, Anupgarh, Beawar, Kotputli-Behror) are kept.

### The boundary file

`India_modern_with_ids.geojson` is derived from Geolocet's district boundaries and redistributed with their permission. We repaired invalid polygons, added Aksai Chin to Leh and the disputed area with no statistics as one feature with no district id (both from geoBoundaries), and filled gaps inside India's outline from the neighbouring district. The details are in `data/README.md` in the repository (`tools/prepare_shapefile.py`).

### Our validated corrections to the relationship table after data processing had begun

The relationship table is our own record of district changes that may be updated or corrected as new information is incorporated to it. The corrections we made to it during the analysis are found in `lineage/fixes/`, with the sources for the corrections in each script. Each change has been fully incorproated and the analysis fully rerun after the incorporation.

| script                              | correction                                                                                                                                                                                                                                             |
| ----------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `fix_01_assam_2023.py`            | Assam's Bajali, Hojai, Biswanath and Tamulpur were merged into their parents on 1 January 2023 and restored on 1 January 2024; all four are recorded as existing throughout                                                                          |
| `fix_02`, `fix_07`              | Siddharthnagar is recorded as the second parent of Sant Kabir Nagar (1997), with the continuation it needs to survive the split (new id from 1998)                                                                                                     |
| `fix_03`, `fix_08`              | Ladakh (the union territory) and Leh (its district) had their names swapped; the district is Leh throughout                                                                                                                                            |
| `fix_04_kamrup_name.py`           | Assam's Kamrup district is called Kamrup, not "Kamrup Rural", so its statistics after its 2003 split can be matched                                                                                                                                    |
| `fix_05_nagaru_typo.py`           | a 2023 misspelling, "Nagaru", had given Nagaur two ids; it has one                                                                                                                                                                                     |
| `fix_06_missing_continuations.py` | West Tripura (lost in the 2012 reorganisation) and Central Delhi are restored                                                                                                                                                                          |
| `fix_09_sambhal_parent.py`        | Sambhal (2012) was carved from Moradabad and Budaun, not Amroha. Moradabad, Sambhal and Budaun form one 1998 stable group (`IN.ADM2.00400`); Amroha is a group of its own (`IN.ADM2.00659`); Moradabad after 2012 has the new id `IN.ADM2.01128` |

Potential issues in the table that are not yet corrected are listed under [Known and suspected issues](#potential-revisions-in-the-relationship-table).

---

## 4. Known and suspected issues

### Suspected defects in the source

Eight source figures or tables are marked as suspected defects. They are published as reported, and every cell that contains a suspected defect is marked `suspected_defect:<name>` in `notes`, so they can be left out with one filter. The list is short by design: it holds only defects large enough to show in a national series and is not a quality audit of the record. Evidence for each suspected defect is in `docs/suspected_defects.csv`.

| code                                     | what looks wrong                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| ---------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `odisha_2013_summer_rice_area`         | Odisha's Summer rice area for 2012-13 is about 32 times its usual level; production is not                                                                                                                                                                                                                                                                                                                                                                                   |
| `mh_2011_rabi_small_millets_total_row` | Maharashtra's 2010-11 Rabi table has, under the crop name "Small millets", a row in every district equal to 95–99% of that district's total Rabi area and production (4.48 million ha against about 0.01 million ha in the years around): a total row filed as a crop                                                                                                                                                                                                       |
| `mp_2009_whole_year_filing`            | Madhya Pradesh files almost all of its 2009-10 record as Whole Year (32 crops, 16.23 million ha; only six Kharif crops are filed by season) instead of by season, so a single-season series loses the state that year. The values are right; their season is not. The flag covers the 18 crops the state files by season in neighbouring years. The seven it otherwise files only as Rabi, wheat among them, are dated at 2010 by the Whole Year rule; the rest stay at 2009 |
| `mp_rajgarh_1999_kharif_soybean`       | Rajgarh's 1999-00 Kharif soybean area reads 3 ha                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `gj_2021_kharif_cotton_production`     | Gujarat's 2021-22 cotton production is about 1/100 of its usual crop                                                                                                                                                                                                                                                                                                                                                                                                         |
| `hr_2020_kharif_cotton_production`     | Haryana's 2020-21 cotton is entered in thousands of bales under a header of bales                                                                                                                                                                                                                                                                                                                                                                                            |
| `mp_2021_kharif_cotton_production`     | Madhya Pradesh's 2021-22 cotton is at about six times its usual lint yield                                                                                                                                                                                                                                                                                                                                                                                                   |
| `mp_2022_kharif_rice_production`       | Madhya Pradesh's 2022-23 Kharif rice production appears to be the paddy figure filed as rice                                                                                                                                                                                                                                                                                                                                                                                 |

### Other things to know before using the data

| issue                                                     | where and when                                                                                                                                                                                                                                                                                                                                                  | size                                                                                                                                                                                                                                                                                          | what to do                                                                                                                                                                                                                                                                                                                                                                                    |
| --------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Gaps in the source**                              | Jharkhand reports nothing in harvest years 2000 and 2001. In 1999 Bihar and Jharkhand report no Autumn or Winter rice, leaving 0.87 million ha of rice for the two against 4.35 in 1998. Jammu and Kashmir has no rice in 2008, 2013, 2021 and 2022. Delhi has no district rows (the source gives only a state total, 2008–2020, which the dataset leaves out) |                                                                                                                                                                                                                                                                                               | A blank group on a map, or a dip in a series, may be a gap in the source, not a boundary effect                                                                                                                                                                                                                                                                                               |
| **Kanpur Nagar and Kanpur Dehat reported together** | agricultural years 1999-00 to 2002-03                                                                                                                                                                                                                                                                                                                           | Their combined area stays near 500,000 ha, but nearly all of it is filed under Kanpur Nagar (460,000–524,000 ha), while Kanpur Dehat reports one crop or none (8,000 ha, nothing, nothing, 13,000 ha), against 246,000–253,000 ha each in 1997-98 and 1998-99. The split returns in 2003-04 | The two are separate stable groups (`IN.ADM2.00422`, `IN.ADM2.00421`). We recommend combining them before using either district in those years. State and national totals are unaffected. Not flagged in `notes`                                                                                                                                                                        |
| **A district's own figure in its split year**       | the year a district splits                                                                                                                                                                                                                                                                                                                                      | The source sometimes reports some new districts separately in that year, and the old district's figure then covers only the part not reported separately                                                                                                                                      | We recommend using the stabilized statistics, which add every part back into the same group. One probable case of the reverse, the old district still at full size while a new one also reports the same crop, would count the overlap twice: Lohit's 2014 potato (872 ha, against 389 ha the next year) beside Namsai's 119 ha, under 0.01% of India's potato area. It is left as published |
| **About a fifth of the record has no season**       | every year                                                                                                                                                                                                                                                                                                                                                      | 20.7% of area rows in 1998–2022 are Whole Year, 7.5% of the area                                                                                                                                                                                                                             | A Whole Year row cannot be split into seasons. One can sum all seasons for a total in this case. Check a single-season series for districts that report annually                                                                                                                                                                                                                             |
| **Chickpea is absent**                              | all years                                                                                                                                                                                                                                                                                                                                                       |                                                                                                                                                                                                                                                                                               | See [above](#chickpea-gram-and-other-pulses-are-left-out)                                                                                                                                                                                                                                                                                                                                      |
| **The record stops at 2022**                        |                                                                                                                                                                                                                                                                                                                                                                 |                                                                                                                                                                                                                                                                                               | See [The release window](#the-release-window-19982022)                                                                                                                                                                                                                                                                                                                                         |

### Potential revisions in the relationship table

A review against gazette notifications and census records found these potential revisions in this version's relationship table. These redistributions or potential revisions will be investigated thoroughly before incorporation. A test was run to see if incorporating any of these revisions changed the findings or results of the paper, finding no substantial shift to any headline numbers if these changes are validated and recorded.

| kind                                                                                                                                         | cases                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| -------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Land transfers of more than 10% of a district that are missing**, so two districts that exchanged land are in separate stable groups | North West Delhi to North Delhi, North Delhi to Central Delhi, and South West Delhi to New Delhi (2012); Davanagere to Ballari (2018); Firozpur to Moga (1999); Karauli to Gangapur City (2023, reversed 2024); Krishna to Eluru, and West Godavari to East Godavari (2022); Churu to Bikaner (2001); Patiala to Sahibzada Ajit Singh Nagar (2006); North Goa to South Goa (2015); Khammam to Jayashankar Bhupalpally and Mahabubabad (2016); the exchange between Dhubri and Kokrajhar (2004) |
| **Event years one year late**                                                                                                          | Chitrakoot's split from Banda (1997, not 1998; renamed Chitrakoot in 1998); Chamarajanagar's from Mysore (1997, not 1998); Sambhal's (first named Bhim Nagar; 2011, not 2012). Surajpur and Balrampur were split from Surguja by one order in 2012; the table shows Surajpur a year earlier                                                                                                                                                                                                    |
| **Links that did not happen**                                                                                                          | Nagaur as a parent of Beawar (2023); the 2018 transfers from Chennai to Kancheepuram and to Thiruvallur, and between Kancheepuram and Thiruvallur (land moved only into Chennai); Dausa to Sawai Madhopur (1992)                                                                                                                                                                                                                                                                               |

---

## Version history

- **1.0.0** (date to be set at release): first release.
