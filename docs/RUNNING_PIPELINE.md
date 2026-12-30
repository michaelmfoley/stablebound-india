# Running the pipeline: a guide for first-time users

This guide assumes you have not seen this dataset before and are not familiar with Indian agricultural statistics. It covers what the data is, how to produce it, how to read it, and the things about it that are likely to catch you out. In other words, this document walks through building the dataset from scratch.

If you only want the data and not the code, check out `GETTING_STARTED.md` instead. The finished data product is on Zenodo under `products/` in the deposit,  and both `GETTING_STARTED.md` and Section 5 below explain how to use it and read it.

---

## 1. What this dataset is, and the problem it solves

India publishes crop statistics for each of its approximately 800 districts. These data cover how much land was planted with each crop, how much of that crop was produced, and the season in which the growing occured. The data come from the Directorate of Economics and Statistics (DES), part of the Indian Ministry of Agriculture. We have assembled and standardized the records from DES covering harvest years 1998 to 2022. The Ministry also publishes data 1997, 2023 and 2024, but each currently lacks whole seasons or the same seasonality as the other years. Section 6 explains why they are left out of the dataset and where they ship instead.

The difficulty is that districts do not stay the same. Over this period India's districts repeatedly split, merged, redistributed, renamed, and moved between states. We identify roughly a thousand such changes. A district called "Bilaspur" in 1999 and a district called "Bilaspur" in 2003 may cover different land or have shifted between states. If you plot a time series for one district across such a change, you may see a step in the numbers that reflects an administrative decision, not anything that happened in a field.

This pipeline addresses that by building **stable boundaries**. The idea is to give up some spatial detail in exchange for units that mean the same thing in every year. Any districts that interact through a split or a merge over the study period are dissolved together into a single stable group, which we define to be the smallest unit such that it's boundary stays consistent over the study period. Since a stable group's border does not change even though the borders of the individual members do, a change in the numbers for a stable group actually reflects a change in planting or harvesting versus a change in boundaries.

The spatial resolution vs. data quantity trade-off is set by a base year. Boundaries are stable forward in time from that base year, so a later base year gives finer stable groups over a shorter usable record. The default base year in StableBound-India is 1998, the first complete harvest year.

---

## 2. What you need to run the pipeline

Three things: the code, the data, and the software environment.

**The code** refers to this repository.

**The data** refers to the Zenodo deposit, about 0.9 GB. It contains the raw DES tables, the derived intermediate files, the reference datasets used for cross-checking, and the published products themselves. If you only want to run the pipeline and not rebuild from raw data, a version without the raw tables is about 580 MB. The district boundary file (`data/India_modern_with_ids.geojson`, 6.9 MB) also lives in the code repository rather than the data deposit, so figures produced from that map work directly from a repository clone. Downloads from the Unified Portal for Agricultural Statistics (UPAG), the new portal for crop production data in India, are used for a DES-UPAG comparison in the paper and are in the repository too (`upag_stats/`).

The deposit is one file on Zenodo, `stablebound-india-deposit.zip`. The folder it creates after unzipping, `stablebound-india-deposit`, is the folder you point the code at in the next step. The full contents of the folder are described in `REFERENCE.md`, section 1.

**The environment** is specified in `environment.yml` and pins every package version:

```sh
conda env create -f environment.yml
conda activate stablebound-india
```

This installs the `stablebound` package from GitHub at a pinned tag. That package does the boundary work, while this repository provides the analysis code and data that uses it.

### Telling the pipeline where the data is

To run the pipeline, first tell the code where the unzipped deposit is:

```sh
make data-root DATA=/path/to/deposit
```

This saves the path in a file, `.data_root`, at the top of the repository (gitignored). Every stage, `make` target and notebook reads it, including notebooks opened in Jupyter. To check where the paths point, run `python pipeline/_paths.py`. To delete the paths file, run `python pipeline/_paths.py --clear`. If no data root is found, the error message explains what to do.

Precedence for maintainers: Set `--data-root` on a single stage, then `$STABLEBOUND_INDIA_DATA`, then `.data_root`. The layout (a deposit or a working tree) is detected from the folder's structure.

### Files the deposit does not contain

Five files the paper's comparisons use are not redistributed due to licensing: ICRISAT's district statistics, GADM 4.1 and GAUL 2025 (public downloads), and ICRISAT's 1966 district boundaries and the documentation of its apportioned data. The dataset does not need any of them; only these steps do: `analysis/icrisat_comparison.py`, `analysis/matched_event_breakpoints.py`, `analysis/national_comparison.py`, `figures/adaptive_coarsening_rate.py`, and the GADM and GAUL datings of `tools/shapefile_vintage.py`.

- `external/README.txt` in the deposit lists each file with its source and the sha256 of the copy the paper used. Put a file in `external/` under that name and the steps that use it are recomputed. A file with a different sha256 still runs, with a warning.
- Without them, `make paper` runs every other step and, for those, copies the results shipped in the deposit's `results/` folder into `out/`, after checking each against the deposit's `MANIFEST.json`. At the end it lists every step it did not recompute. The paper's numbers are
  then complete, but those steps' numbers are as published, not reproduced.

#### How to get them

Below are the URLs (as of this publication) that host the different files needed for each comparison. The full pipeline can be run entirely independent from these files, but they are used to reproduce some comparison numbers and shapefile dating results reported in the paper. If a user wishes to download them and run the comparisons, place each downloaded file in the data deposit's `external/` folder under the name in the second column. `external/README.txt` gives the sha256 of the copy the paper used.

| File                                                                    | Save as `external/…`                                                                      | Where to get it                                                                                                                                                                                | Needed by                                                                                                              |
| ----------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| GADM 4.1, India level 2                                                 | `gadm41_IND_2.json.zip` (as downloaded; do not unzip)                                      | https://geodata.ucdavis.edu/gadm/gadm4.1/json/gadm41_IND_2.json.zip                                                                                                                            | `tools/shapefile_vintage.py --preset gadm41`                                                                         |
| FAO GAUL 2025, level 2 (global, about 640 MB)                           | `GAUL_2025_L2.zip` (as downloaded; do not unzip)                                           | https://storage.googleapis.com/fao-maps-catalog-data/boundaries/GAUL_2025_L2.zip, linked from FAO's catalogue entry https://data.apps.fao.org/catalog/iso/b261410b-5e03-40e8-834f-1dab67aa2f8a | `tools/shapefile_vintage.py --preset gaul2025`                                                                       |
| ICRISAT District Level Database, apportioned area, production and yield | `ICRISAT-District Level Data_Apportioned.csv`                                              | ICRISAT's portal, http://data.icrisat.org/dld/src/crops.html (Crops, Apportioned)                                                                                                              | `analysis/icrisat_comparison.py`, `analysis/matched_event_breakpoints.py`, `analysis/national_comparison.py`     |
| ICRISAT's 1966 district boundaries, with ICRISAT district codes         | `icrisat_boundary_match.shp`, with its `.shx`, `.dbf`, `.prj` and `.cpg` beside it | Not publicly distributed; available from the authors on request                                                                                                                                | `analysis/icrisat_comparison.py`, `analysis/matched_event_breakpoints.py`, `figures/adaptive_coarsening_rate.py` |
| ICRISAT's documentation of the apportioned data                         | `DLD-Apportioned-Data-Documentation.pdf`                                                   | Not publicly distributed; available from the authors on request                                                                                                                                | `analysis/icrisat_comparison.py`                                                                                     |

At release, the two boundary downloads were byte-identical to the copies the paper used. The paper's ICRISAT copy covers 1966–2017 (20 states, 311 districts, 80 columns); a copy downloaded later may not be identical. A file that differs still runs, with a warning, and its results may differ from the paper's.

The code is in `pipeline/_paths.py` (`OUTSIDE_FILES`, `use_shipped_results`).

---

## 3. Running it

There are two routes, and they produce the same result. The first starts from the intermediate files in the deposit and is the recommended starting point:

```sh
make all           # a couple of minutes
```

The second starts from the raw Ministry tables and rebuilds those intermediates as well. Use it if you want to confirm the intermediates really do follow from the source, or if you have changed something early in the pipeline.

```sh
make all-from-raw  # roughly ten minutes; the extra time is HTML parsing
```

Both have been checked to produce byte-identical output. `make all` is faster only because it skips the first two stages, which is why the deposit carries both the raw inputs and the files they produce.

`make help` lists every target.

### The stages

The pipeline runs in numbered stages, each writing to `out/`. In order:

| stage | what it does                                                              |
| ----- | ------------------------------------------------------------------------- |
| 01    | reads the raw Ministry tables and puts them in one long-form file        |
| 02    | adds the separate 2021–24 workbook to the historical record              |
| 02b   | assigns each crop a standard CPCv2 code and merges crops that share one   |
| 03    | works out which districts existed in each year, and what they were called |
| 04    | matches every statistics row to a district ID                             |
| 05    | reshapes into the form the boundary model expects                         |
| 06    | builds the stable boundaries and aggregates the statistics onto them      |

Three further stages are not part of `make all` because they answer separate questions: `07` regenerates the numbers quoted in the paper, `08` measures how much area a name-based match would misattribute, and `09` checks the boundary file against the lineage records.

**What `make all` cannot rebuild.** The deposit's intermediates stop at agricultural year 2022-23, so the partial-years file that `make all` writes lacks Kharif 2023 and harvest year 2024. The complete file is in the deposit's `supplementary/`, and `make all-from-raw` rebuilds it. `make all` also will not rebuild the figures in the paper. Section 7 in this documentation covers how to do that.

### Where things are

```
pipeline/     code producing the data products: stages 01 to 09 run in order by the Makefile
analysis/     the comparisons with ICRISAT and FAOSTAT, the breakpoint
              analyses, the base-year trade-off, adaptive coarsening, the UPAG portal check,
              and paper_macros.py, which writes every number the paper prints (stats.tex)
figures/      one script per paper figure, each with a notebook twin
tools/        utilities a maintainer runs on their own inputs: preparing the boundary file,
              dating a shapefile against the lineage (shapefile_vintage.py)
viewer/       builds the crop viewer and the lineage explorer, one self-contained HTML file each
lineage/      the relationship tables, the crop-code crosswalk, and the scripts of our
              corrections to the tables (fixes/)
tests/        pytest; no data root needed
out/          everything generated, plus manifest.json with a sha256 per output. Each
              analysis/<name>.py writes to out/analysis/<name>/, each figures/<name>.py to
              out/figures/<name>/, tools/shapefile_vintage.py to out/tools/shapefile_vintage/
```

### Building on another base year

The release is built on base year 1998. To build the statistics on another base year:

```sh
python pipeline/06_harmonize.py --base-year 2010 --out-dir out/06_stabilized_2010
```

`make viewer` does this for every base year from 1998 to 2022 (see Section 4).

### Building a deposit

To build a deposit from a working tree, or to check one you have downloaded:

```sh
python package_deposit.py --out ~/deposit                  # build the deposit with the raw tables
python package_deposit.py --out ~/deposit --skip-raw       # smaller; supports make all, not make all-from-raw
python package_deposit.py --out ~/deposit --dry-run        # show what would be copied, without copying
python package_deposit.py --out ~/deposit --verify-only    # check a deposit against its MANIFEST.json
```

---

## 4. What you get

All code outputs land in `out/`. The file most people want is:

```
out/06_stabilized/crop_stats_stabilized.csv
```

That file is the authoritative file for the stabilized product: crop statistics aggregated onto boundaries that do not move. It is presented in tidy format — one row per stable group, year, season, crop and indicator (area, production or yield) — and has 857,721 rows covering 1998–2022. A wide companion, `crop_stats_stabilized_wide.csv` (288,127 rows), puts area, production and yield for one (stable group, year, season, crop) on a single row. Both are written by stage 06b from stage 06's `stats_aggregated.csv`, but the wide file is not included in the Zenodo deposit.

Other outputs worth knowing about:

- `out/06_stabilized/stable_<year>.geojson` — the boundary geometries, with one file per base year from 1998 to 2022. `stable_1998.geojson` is the one that matches the statistics file above. The later files are finer spatial resolution but are only valid over shorter windows.
- `out/04_crop_stats_with_ids.csv` — the statistics before boundary aggregation with the matched ID on every row. Use this if you want the districts as reported rather than aggregated into the stable groups.
- `out/05_model_inputs/crop_stats_partial_years.csv` — the harvest years outside the release (1997, 2023, 2024), as reported by district id and not stabilized, with each row's `notes` naming the seasons that year lacks. A copy of this file ships in the deposit's `supplementary/`
  folder.
- `out/04_matching/unmatched.csv` — any rows whose district could not be identified. This file is written on every run. If it contains only a header row, nothing was dropped.
- `out/analysis/paper_macros/stats.tex` — the numbers quoted in the paper that are generated from the data (`make paper`).
- `out/viewer/stable_boundary_viewer.html` — a self-contained interactive map of the crop production data, built by
  `make viewer`, with a slider for the base year (1998–2022) as well as the harvest year. The first build runs stage 06 once per base year (about 20 minutes), while later builds reuse those runs. The same file is hosted at [https://michaelmfoley.github.io/stablebound-india/crops.html](https://michaelmfoley.github.io/stablebound-india/crops.html).
- `out/viewer/lineage_explorer.html` — a self-contained map and timeline of how the districts changed from 1991 to 2025, also built by `make viewer` and hosted at [https://michaelmfoley.github.io/stablebound-india/lineage.html](https://michaelmfoley.github.io/stablebound-india/lineage.html). `viewer/build_lineage_explorer.py` builds it in a few seconds from the released lineage table, the 1991 baseline, the name-change list and the district file. The page code is `viewer/lineage_explorer.html`, and `viewer/vendor/` holds the one library it uses (d3 7.8.5, ISC licence).

The hosted site (landing page `index.html`, from `viewer/index.html`, plus `crops.html` and `lineage.html`) is served by GitHub Pages from the `gh-pages` branch, which `make pages` rebuilds from the current outputs.

---

## 5. Reading the data

Each row of the stabilized product is one measurement:

| column               | meaning                                                                                                                                                                                                                                                                                                                                                                                              |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `base_year`        | the base year of the boundary set these rows belong to (1998); join to `stable_<base_year>.geojson`                                                                                                                                                                                                                                                                                                |
| `stable_id`        | the stable group this measurement belongs to                                                                                                                                                                                                                                                                                                                                                         |
| `year`             | harvest year — see below                                                                                                                                                                                                                                                                                                                                                                            |
| `season`           | Kharif, Rabi, Summer, Autumn, Winter, or Whole Year                                                                                                                                                                                                                                                                                                                                                  |
| `crop`             | the Ministry's crop name, for example `Rice` or `Moong(Green Gram)`                                                                                                                                                                                                                                                                                                                              |
| `crop_code`        | its CPCv2 code                                                                                                                                                                                                                                                                                                                                                                                       |
| `indicator`        | `area`, `production` or `yield`                                                                                                                                                                                                                                                                                                                                                                |
| `unit`             | `ha` (hectare), `MT` (metric tonne) or `MT/ha` (metric tonne/hectare)                                                                                                                                                                                                                                                                                                                          |
| `value`            | the measurement in that unit                                                                                                                                                                                                                                                                                                                                                                         |
| `complete`         | true when every district in the group reported                                                                                                                                                                                                                                                                                                                                                       |
| `missing_unit_ids` | which districts did not report                                                                                                                                                                                                                                                                                                                                                                       |
| `constituent_ids`  | which districts did                                                                                                                                                                                                                                                                                                                                                                                  |
| `notes`            | empty, or short codes joined with `;`. In this file the codes are `suspected_defect:<code>`, a suspected defect in the source tables that this cell contains (`REFERENCE.md`, section 4; the value is as published), and `whole_year_dated_as_rabi`, a `Whole Year` row dated at its harvest year (Agricultural years and harvest years, below). README "Data notes" lists every code |
| `variable`         | the raw variable name, for example `rice_area_ha`                                                                                                                                                                                                                                                                                                                                                  |

### Yield

Yield is computed only from the districts in a stable group that reported **both** production and area in that (crop, season, year), so a district that reported area alone counts toward the total area figure for the stable group but not toward the yield. In those cases, the yield row's `constituent_ids` and `missing_unit_ids` describe that smaller set that did report both (or did not). When no district in a stable group reports, there is no yield row.

### Agricultural years and harvest years

An Indian agricultural year runs from July to June and is written like "2012-13". Crops grown in it may be harvested in either calendar year:

- Kharif, Autumn and Winter are sown and harvested within the first calendar year.
- Rabi and Summer are sown in the first calendar year and harvested in the second.

The `year` column in this dataset is the harvest year. So a Rabi crop from agricultural year 2012-13 appears in the dataset as year 2013. If you are comparing against a source that uses the agricultural start year, ensure the analysis accounts for this and introduces any offsets necessary to match year conventions. Data for years with only partial season coverage are in the deposit's `supplementary/crop_stats_partial_years.csv`.

`Whole Year` rows have no season. Most `Whole Year` rows in the dataset carry the first calendar year of their agricultural year, which is a sowing-year label rather than a harvest-year one. The exception is a state that files a crop by season almost only as Rabi or Summer, specifically where at least 99% of the state's seasonal area for that crop is Rabi or Summer in every agricultural year the state reports the crop by season (over at least five such years in 1998–2022), perennial crops excluded (`pipeline/_whole_year_rule.py`). In that case, the `Whole Year` rows are dated at the second year like Rabi rows and carry `whole_year_dated_as_rabi` in `notes`. The data deposit's `supplementary/whole_year_rabi_dating.csv` lists each of these cases with their evidence. This rule affects 32 state–crop pairs (2,731 district rows, 10.77 million ha), among them Madhya Pradesh's wheat and the other Rabi crops of its 2009-10 `Whole Year` filing (`REFERENCE.md`, section 4), and the same pairs were selected for any seasonal area threshold we tested from 90% to 99% and any minimum timespan from three to five years.

For a crop filed as `Whole Year` throughout the tables (coconut, black pepper, cassava, banana, arecanut, cashew, garlic at 85% or more of planted area) the harvest falls mostly in the following calendar year, as it does for sugarcane no matter what season label a state uses. For these crops, though, we continue to follow our convention of dating `Whole Year` in the first calendar year. A source that dates those crops at harvest, as FAOSTAT documents it does, therefore labels those crops one year later than this record. When comparing those crops with FAOSTAT in the paper, we move those crops forward one year to meet FAOSTAT's next label, crop by crop (never row by row: a state switching between `Whole Year` and Kharif filing would otherwise double-count a year). Because the whole series moves, the rows that already date those crops in their harvest years (data that reflects Rabi and Summer rows, and garlic's marked rows) meet FAOSTAT one year after their harvest. This is most pronounced for garlic and arecanut. For the mixed-season crops (onion, potato, ginger, chillies, tobacco, sweet potato, sesame) the comparison joins as published, and a user should expect their unmarked `Whole Year` rows to sit one year earlier than a harvest-dated source.

### Completeness

A stable group can contain several districts. If only some of them reported in a given year, the group's total is lower than it should be. This may appear like a decline, so users are encouraged to check the flag/descriptor columns `complete`, `constituent_ids` and `missing_unit_ids` to investigate if this is happening. For most analyses, we recommend filtering to rows where `complete` is true, or allowing a fixed number of missing districts for any stable groups included in the analyses.

---

## 6. Extending the record past 2022

The release stops at harvest year 2022 because the Ministry reclassified its seasons from agricultural year 2023-24. From then on, only Kharif, Rabi and Summer exist as seasons in the Ministry tables. Each state appears to move its old Autumn and Winter crops in its own way. The rows for harvest years 2023 and 2024 ship as reported in the deposit's `supplementary/crop_stats_partial_years.csv`. Harvest year 2024 has only Rabi and Summer rows, so 2023-24 is the last agricultural year with every season.

To visualize the shifts, here are some examples of how rice area changed from agricultural year 2022-23 against 2023-24:

- West Bengal, Odisha, Assam and Meghalaya reported no Kharif rice area before the change. Their 2023-24 Kharif is within 3% of their old Autumn plus Winter. Bihar's rice area rises by 6%. Tripura's rice area equals its old Kharif data plus Autumn plus Winter, and its old Summer rice area is now filed as Rabi.
- Tamil Nadu and Kerala file their old Winter rice as Rabi (Tamil Nadu 1.41 million ha of Winter rice in 2022-23, 1.18 million ha of Rabi rice in 2023-24; Kerala about 71,000 and 72,000 ha), and their Autumn rice area is shifted to Kharif.
- Manipur files almost all of its 2023-24 rice area as Summer (165,000 of 170,000 ha), where before it had filed its rice area as Kharif.

In other words, no single season sum is continuous everywhere. `Kharif + Autumn + Winter` up to 2022 against `Kharif` from 2023 holds in the eastern states, but this rule drops Tamil Nadu's and Kerala's Winter rice and Manipur's rice almost entirely. Extending the dataset requires going state by state to confirm the new reporting structure, which is left to future work.

Everything else about the source data that can lead to potential issues (missing crops, suspected defects, reporting gaps, Whole Year rows) is covered in more detail in `REFERENCE.md`, particularly in section 4, "Known and suspected issues".

---

## 7. The notebooks

Thirteen analysis and figure notebooks sit alongside the pipeline in `analysis/` and `figures/`. Each notebook can be regenerated and run from a Python script twin by running the following:

```sh
make notebooks
```

The copies with their figures are saved to `out/executed/`. Be sure to run them within the `stablebound-india` environment.

Four things to know:

**Figures styles can be changed for the whole repository.** `figures/_plot_config.py` sets the font (Avenir Next; run `make fonts` once on a Mac to split the system font into faces matplotlib can weight), the sizes, the colour roles (black = this record, red = name matching, blue = ICRISAT or FAOSTAT) and the three canvas widths that match the manuscript. Each notebook's first cell after the imports is "Parameters you may want to change"; lines elsewhere that are meant to be edited carry an `# EDIT:` tag. `make figures-check` verifies the rendered widths and writes `out/figures/_contact_sheet/contact_sheet.png`, every paper figure at print scale on one page.

**The `.py` files are the source, while the `.ipynb` files are generated from them.** If you edit a notebook in Jupyter, your changes are in the `.ipynb`, and the next `make notebooks` will overwrite them. Be sure to copy those changes into the .py files before running `make notebooks` again.

**Never run `jupytext --sync` on these files.** It is bidirectional: it takes whichever of the two files has the more recent modification time as the source. A notebook left open in Jupyter is almost always newer than its `.py`, so `--sync` silently overwrites the source with the notebook.

**Set `MPLBACKEND=Agg` when running any of these outside Jupyter.** Without it, `analysis/breakpoint_attribution.py` waits forever at `plt.show()` for a window that will never open, and looks like it has hung. `make notebooks` handles this for you.

---

**Turning a line on or off.** Each notebook's parameters cell declares a `LINES` dict, one `Line` per drawn series (`_plot_config.Line`), and prints the table of them when run. `LINES['faostat'].show = False` in any cell hides that line in every panel the notebook draws and drops it from the legend, and the y-axis refits to whatever lines still remain. `save_figure` then prints the hidden names. Change `color`, `lw`, `ls`, `marker`, `ms`, `alpha` or `zorder` in the same place to restyle.

**The two comparison notebooks.** `analysis/national_comparison.py` writes `national_comparison.csv` (one row per crop: offsets, correlations, groups, letters and the hand-set FAOSTAT year switch), its JSON, the FAOSTAT table body `faostat_table.tex` and the appendix grids, all in `out/analysis/national_comparison/`. `analysis/icrisat_comparison.py` writes `icrisat_table.tex` and the ECDF figure into `out/analysis/icrisat_comparison/`.

### Reproducing the paper

```sh
make paper           # every paper number, table and figure, from raw (about 50 min)
make figures-check   # rendered widths and dpi, plus out/figures/_contact_sheet/contact_sheet.png at print scale
```

These commands will regenerate every number and figure used in the paper. If the 5 files from Section 2 have not been downloaded into `external/`, the steps that need them will use the results shipped in the deposit instead of recomputing them. `make paper` will list the steps that used pre-computed results at the end.

`make paper` runs every script in the table below followed by `analysis/paper_macros.py`, which writes every number the paper prints to `out/analysis/paper_macros/stats.tex` (`--strict` stops if one of its inputs is missing). Every figure is drawn at the width the paper places it at (8.3, 12 or 17 cm), so nothing is scaled in LaTeX. Without `make fonts`, the figures render in Helvetica or DejaVu Sans and `save_figure` says so; the layout is otherwise identical. Crop names and their order come from `figures/_crops.py`.

Paper items are named by their LaTeX label. Outputs are under `out/`. Where the paper's image file has a different name from the script's output, both are given.

| paper item                                                                         | made by                                                                                                            | output                                                                                                                       |
| ---------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------- |
| Fig. `case_study_amritsar`                                                       | `figures/case_study_amritsar.py`                                                                                 | `figures/case_study_amritsar/case_study_amritsar.png` (in the paper: `part1_case_study_amritsar.png`)                    |
| Fig. `DistrictReporting`                                                         | `figures/data_coverage.py`                                                                                       | `figures/data_coverage/district_reporting.png`                                                                             |
| Fig. `chhattisgarh`                                                              | `figures/chhattisgarh_lineage_network.py`                                                                        | `figures/chhattisgarh_lineage_network/chhattisgarh_lineage_network.png` (in the paper: `chhattisgarh_network.png`)       |
| Fig. `split_overview`                                                            | `figures/split_overview_map.py`                                                                                  | `figures/split_overview_map/split_overview_map.png`                                                                        |
| Fig. `stable_boundary_map`                                                       | `figures/stable_boundary_map.py`; the Rajasthan close-up from `figures/rajasthan_merge_schematic.py`           | `figures/stable_boundary_map/stable_boundary_map.png`; `figures/rajasthan_merge_schematic/rajasthan_merge_schematic.png` |
| Fig. `resolution_volume_tradeoff`                                                | `figures/base_year_tradeoff_plot.py`, from `analysis/base_year_tradeoff.py`                                    | `figures/base_year_tradeoff_plot/base_year_tradeoff.png`                                                                   |
| Fig. `sensitivity`                                                               | `figures/breakpoint_enrichment.py`, from the BEAST posteriors that `analysis/breakpoint_attribution.py` writes | `figures/breakpoint_enrichment/breakpoint_enrichment.png`                                                                  |
| Fig. `icrisat_ecdf`, Table `icrisat` (appendix)                                | `analysis/icrisat_comparison.py`                                                                                 | `analysis/icrisat_comparison/icrisat_ecdf.png`, `icrisat_table.tex`                                                      |
| Table `icrisat_headline`                                                         | typed in the paper from the `\Icr...` macros                                                                     | `analysis/icrisat_comparison/numbers.json`                                                                                 |
| Table `faostat_headline`                                                         | typed in the paper from `faostat_headline` in the JSON                                                           | `analysis/national_comparison/national_comparison.json`                                                                    |
| Table `faostat`, Figs. `comparison_area`, `comparison_production` (appendix) | `analysis/national_comparison.py`                                                                                | `analysis/national_comparison/faostat_table.tex`, `national_comparison_area.png`, `national_comparison_production.png` |
| Fig. `breakpoint_rate` (appendix)                                                | `figures/adaptive_coarsening_rate.py`, from `analysis/adaptive_coarsening.py` (seeded)                         | `figures/adaptive_coarsening_rate/adaptive_coarsening_rate.png`                                                            |
| Fig. `season_breakdown` (appendix)                                               | `figures/data_coverage.py`                                                                                       | `figures/data_coverage/crop_seasons.png`                                                                                   |
| Fig. `stable_boundary_viewer` (appendix)                                         | a screenshot of the crop viewer (`make viewer`): rice yield, all seasons, base year 1998, 2016                   | `viewer/stable_boundary_viewer.html`                                                                                       |
| Table `crop_names` (appendix)                                                    | `analysis/paper_macros.py`                                                                                       | `analysis/paper_macros/crop_table.tex`                                                                                     |
| Tables `data_records`, `dictionary`, `lineage_types`                         | typed in the paper                                                                                                 |                                                                                                                              |
| Every `\Macro` in the text                                                       | `analysis/paper_macros.py`                                                                                       | `analysis/paper_macros/stats.tex`                                                                                          |

The two comparison scripts are independent. `analysis/national_comparison.py` compares the national totals with FAOSTAT and ICRISAT, while `analysis/icrisat_comparison.py` compares with ICRISAT district by district on ICRISAT's 1966 districts.

**The figure switches.** Besides `LINES`, each notebook's parameters cell has the list of crops or seasons it draws (`CROPS`, `TOP_N`, ...), and maps and the network figure have `SHOW_*` switches for their optional overlays. The comparison grids fit each panel's y-axis to its own data. In other words, their 10% reference bar is keyed to the data, not to what is drawn, so it does not move when a line is hidden. `tests/test_lines.py` fails if a notebook draws data with a bare `ax.plot`, and `tests/snapshot_figures.py` (see its docstring) shows that a change to the plotting code moved no pixel and no number.

---

## 8. Checking that your run is correct

```sh
make fingerprint
```

compares your `out/` against a recorded set of file checksums and named quantities (`tests/fingerprint_baseline.json`), and tells you if any of them moved. A clean run prints:

```
OK — bytes identical and every invariant holds.
```

If something moved, it names the quantity and explains what its moving would mean. For example, `national_rice_area_2023_Mha` should be about 48 million hectares. A value near 61 million hectares means the Winter season has been shifted to the wrong year somewhere.

After `make all` rather than `make all-from-raw`, two files report as "not built". That is expected: the fast path does not rebuild the first two stages. Two geometry checks report the same way until you run `make check-geometry`.

```sh
make verify
```

runs the fingerprint plus each stage's comparison against reference files. Certain per-stage comparisons compare against older files that this pipeline deliberately corrects, so large differences there are expected and are explained in each stage's docstring.

```sh
pytest tests/
```

runs the unit tests (about 150, in a few seconds; two modules skip until `make all` has produced the outputs they check).

```sh
make check-geometry
```

checks the boundary file's district IDs against the lineage files. `out/manifest.json`, written by every run, records a sha256 for every generated file.

---

## 9. Common Errors

**`DataRootError: no data root found`** — no data root has been recorded. Run `make data-root DATA=/path/to/deposit` (section 2).

**`required input not found: <path>`** — the data root is set but does not contain that file. The message names the logical input, the root it looked under, and the variable to change. Check that the path was pointed at the deposit directory itself rather than its parent directory.

**`Usecols do not match columns ... ['Source Year']`** — an intermediate file predates a change to the pipeline. Run `make clean && make all-from-raw`.

**`REFUSING TO COMPUTE: N unit_id(s) are shared by M features`** — stage 08 found duplicate IDs in the boundary file and will not produce a number it cannot attribute. This should not happen with the current data. If it does, run `make check-geometry` for detail.

The run appears to hang with no output — you are probably running a notebook-style script without `MPLBACKEND=Agg`. See Section 7.

**`Invalid projection: EPSG:4326`** — a different PROJ installation is being picked up. The pipeline calls `ensure_proj()` before importing geopandas to prevent this; if you see it in your own script, import `ensure_proj` from `pipeline/_paths.py` and call it first.

---

## 10. Where to look next

- `GETTING_STARTED.md` — the companion to this guide that provides runnable cells that load the product and build the usual plots and series, along with all of the joins (state, district names, crop code).
- `README.md` — the short overview of the data product and pipeline
- `REFERENCE.md` — what exactly is in the data. This file documents every file and column, the `notes` codes, every processing decision with its reason, and every known and suspected issue with the data.
- The module docstring at the top of each `pipeline/` stage — what it reads, what it writes, and every place it departs from the source or from an earlier version.
- `UPAG_PORTAL_COMPARISON.md` — how the Ministry's new portal compares with the tables this release is built from.
- The `stablebound` package's own documentation, for the boundary-stabilizing method itself: [https://github.com/michaelmfoley/stablebound](https://github.com/michaelmfoley/stablebound).
- The paper, for the method and the validation.
