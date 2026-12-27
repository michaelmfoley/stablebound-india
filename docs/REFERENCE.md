# Reference: how the repository and the data are built

This is the detailed companion to the [README](../README.md). It was the second half of the
README until 2026-12-18 and was moved here unchanged, except where noted, so that the README
can be a short introduction. Read [`RUNNING.md`](RUNNING.md) first if you are new to the data.

Contents: setup details; what ships where; where the data comes from; layout; where each paper figure and
table comes from; two paths through the pipeline; choosing a base year; what is released and
what is analysed; data notes in full; verification; known issues (the full list); changes to the data since the
first release; looking ahead to the UPAG portal; figures.

## Setup details

The interactive viewers are also hosted at
[https://michaelmfoley.github.io/stablebound-india/](https://michaelmfoley.github.io/stablebound-india/) (GitHub Pages, served from
the `gh-pages` branch; `make pages` rebuilds that branch from the current
outputs). The site has a landing page (`index.html`, from `viewer/index.html`) and two
self-contained HTML files, the same ones `make viewer` writes to `out/viewer/`: the crop
viewer (`crops.html`) and the district lineage explorer (`lineage.html`), which draws the districts of any year from 1991 to 2025 and the
splits, merges and renamings between them. `viewer/build_lineage_explorer.py` builds the
second from the released lineage table, 1991 baseline, name-change list and district file
in a few seconds. The page code is `viewer/lineage_explorer.html`; `viewer/vendor/` holds
the one library it uses (d3 7.8.5, ISC licence).

The deposit is one file on Zenodo, `stablebound-india-deposit.zip` (about 100 MB; 0.9 GB
unzipped). Unzip it anywhere; `DATA` is the `stablebound-india-deposit` folder it creates.
`make data-root` records the path in a gitignored `.data_root`, which every stage,
make target and notebook kernel reads. It replaces the old `export STABLEBOUND_INDIA_DATA=...`, which still works and takes precedence when set, but
which a Jupyter kernel started from an IDE never sees. `make help` lists every target.

Nothing needs a Google Drive mount or a checkout of any other repository.

`environment.yml` installs `stablebound` from a tagged git URL (`v0.2.1`).

If an input is missing, the error names the logical input, the data root it looked under,
and the environment variable to set — not the line that crashed.

`make viewer` builds the interactive explorer for every base year 1998-2022 (see "Choosing a base year").

## What ships where, and why

Three pieces, deliberately separated.

|                           | size    | contents                                                                                              |
| ------------------------- | ------- | ----------------------------------------------------------------------------------------------------- |
| **this repo**       | ~27 MB  | all code, plus the two data files a figure needs to draw a map                                        |
| **Zenodo deposit**  | ~0.9 GB | the raw Ministry tables, the derived intermediates and the published products                         |
| **`stablebound`** | —      | the boundary package, a separate dependency                                                           |

**In the repo**, because they are small and remove a download from the critical
path: `data/India_modern_with_ids.geojson` (6.9 MB, derived from Geolocet district
boundaries and redistributed with their permission; see `data/README.md`) and
`upag_stats/` (18 MB). Because the shapefile is here,
`figures/data_coverage.py` and `figures/split_overview_map.py` redraw
their maps from a bare clone with **no environment variable and no download**.

**In the deposit**, roughly half raw inputs and half derived intermediates:

```
raw/                     12 .xls crop families + the DES 2021-24 workbook
products/                the published outputs: the stabilized statistics in tidy
                         (crop_stats_stabilized.csv) and wide form, one stable
                         boundary per base year 1998-2022 (in stable_boundaries/,
                         stable_<year>.geojson), the remap, the
                         completeness report, the name history, and the modern
                         shapefile
intermediates/           lineage, baseline, name changes, crop crosswalk,
                         ICRISAT + FAOSTAT reference tables, the admin snapshots,
                         the matcher's log/unmatched/code map (04_matching/), and
                         the two large derived CSVs (02_crop_stats_merged,
                         04_..._with_ids), both cut at agricultural year
                         2022-23 (so they hold its Rabi and Summer rows,
                         harvest year 2023, which stage 05 needs, and the
                         Whole Year rows the Whole Year rule dates at 2023)
adaptive/                the adaptive-coarsening breakpoint counts behind the appendix
                         figure (seeded, 1998-2022) and their provenance
posteriors/              the two BEAST breakpoint files the figures read
supplementary/           the partial harvest years 1997, 2023 and 2024, as reported and
                         not stabilized; not part of the dataset (see its README.txt);
                         and the evidence for the Whole Year rule
                         (whole_year_rabi_dating.csv, one row per state-crop pair)
```

Total about 0.9 GB (`package_deposit.py --dry-run`). The dataset (`products/`) ends at
harvest year 2022 (see "What is released, and what is analysed" below); statistics for later years appear only in
`supplementary/`, as reported, and in the two intermediates above.

The deposit carries **both** the raw inputs and the intermediates those inputs
regenerate — about 213 MB of deliberate redundancy. That is a choice, not an
oversight: it lets `make all` finish in about a minute instead of rebuilding from
raw for ten. `make all-from-raw` verifies the redundant half actually reproduces,
and it does, byte for byte. Build a smaller deposit with
`python package_deposit.py --out DIR --skip-raw` (~580 MB), which supports
`make all` but not `make all-from-raw`.

**What needs the deposit:** the pipeline itself, and the figures and analyses that
read ICRISAT, FAOSTAT or the BEAST posteriors (`breakpoint_enrichment`, `breakpoint_attribution`,
`icrisat_comparison` and `national_comparison`). They fail
with an error naming the environment variable to set, not a stack trace.

The comparison with the two references is two notebooks (since 2026-11-22).
`analysis/national_comparison.py` compares this record's national totals with
FAOSTAT and ICRISAT: it writes `national_comparison.{csv,json}`, the FAOSTAT table
body `faostat_table.tex` and the appendix grids, which overlay ICRISAT and FAOSTAT,
all in `out/analysis/national_comparison/`; `make paper` runs it.
`analysis/icrisat_comparison.py` compares with ICRISAT district by district, on
ICRISAT's 1966 districts, and writes `icrisat_table.tex` and the ECDF figure into
`out/analysis/icrisat_comparison/`.

**Turning lines on and off.** Every notebook declares its drawn series once, in
its "Parameters you may want to change" cell, as a `LINES` dict of
`_plot_config.Line` objects, and draws through them. To hide a line everywhere
that notebook draws it, or to restyle it, edit that one entry, or do it in any
later cell and re-run the plotting cell:

```python
LINES['faostat'].show = False      # drop FAOSTAT from every panel and the legend
LINES['ours'].lw = 2.0             # thicker black line
LINES['icrisat'].marker = 's'      # squares instead of circles
```

The parameters cell prints the table of lines a notebook has. A hidden line
leaves the legend, the y-axis refits to what is still shown, and `save_figure`
prints `hidden lines: ...` so a saved figure never omits a series silently. The
comparison grids fit each panel's y-axis to its data with a small margin, so a
crop's own variance structure is visible; the 10% reference bar, in the empty
strip right of the data, is keyed to the data, not to what is drawn, so it does
not move when a line is hidden and is the fixed scale a gap can be read against. Which crops or seasons a
figure draws is still the list knob next to `LINES` (`CROPS`, `TOP_N`, ...);
`LINES` decides how each is drawn. Maps and the network figure are not lines;
their optional overlays have a `SHOW_*` switch beside `LINES`.
`tests/test_lines.py` fails if a notebook draws data with a bare `ax.plot`
again, and `tests/snapshot_figures.py` (see its docstring) proves a change to
the plotting code moved no pixel and no number.

## Where the data comes from

| you have              | do                                                    | supports                                          |
| --------------------- | ----------------------------------------------------- | ------------------------------------------------- |
| either, recorded once | `make data-root DATA=/path` (writes `.data_root`) | everything, including notebooks opened in Jupyter |
| the Zenodo deposit    | `export STABLEBOUND_INDIA_DATA=/path`               | everything run from that shell                    |

The layout is detected by structure, not declared. Precedence is `--data-root`, then
the environment variable, then `.data_root`; `python pipeline/_paths.py` prints
which one is in effect.

To build a deposit from a working tree, and to check one you have downloaded:

```bash
python package_deposit.py --out ~/deposit          # ~0.9 GB with the raw tables
python package_deposit.py --out ~/deposit --skip-raw   # ~580 MB, no `make all-from-raw`
python package_deposit.py --out ~/deposit --verify-only
```

## Layout

```
pipeline/     the product: 01..09, one stage per file, run in order by the Makefile
analysis/     the paper's evidence: the comparisons with ICRISAT and FAOSTAT, the breakpoint
              analyses, the base-year trade-off, adaptive coarsening, the UPAG portal check,
              and paper_macros.py, which writes every number the paper prints (stats.tex)
figures/      one notebook per manuscript figure, jupytext-paired
tools/        utilities a maintainer runs on their own inputs: preparing the boundary file,
              dating a shapefile against the lineage (shapefile_vintage.py)
viewer/       builds the crop explorer and the lineage explorer, one self-contained HTML file each
tests/        pytest; no data root needed
out/          everything generated, plus manifest.json with a sha256 per output. Each
              analysis/<name>.py writes to out/analysis/<name>/, each figures/<name>.py to
              out/figures/<name>/, tools/shapefile_vintage.py to out/tools/shapefile_vintage/
```

The `.py` twins are the committed source and the `.ipynb` are regenerated from them
one way (`jupytext --to ipynb`, never `--sync`), so diffs stay readable and no outputs
are stored in git. `make notebooks` regenerates and executes them headless.

## Where each paper figure and table comes from

In the order they appear in the paper. `make paper` runs every script below, then
`analysis/paper_macros.py`. "Output" is under `out/`; upload a figure to Overleaf under
its file name, and copy a table into `section_tex/` under its file name. Stage 05 means
`out/05_model_inputs/`, stage 06 `out/06_stabilized/`; the modern shapefile is
`data/India_modern_with_ids.geojson`; ICRISAT and FAOSTAT come from the data root.

| Paper item | Made by | Output | Reads |
|---|---|---|---|
| Fig. `case_study_amritsar` | `figures/case_study_amritsar.py` | `figures/case_study_amritsar/case_study_amritsar.png` | stage 05 baseline, lineage and statistics; stage 06 `stats_aggregated.csv`, `remap.json` |
| Fig. `DistrictReporting` | `figures/data_coverage.py` | `figures/data_coverage/district_reporting.png` | stage 05 statistics, the lineage, the modern shapefile |
| Fig. `chhattisgarh` | `figures/chhattisgarh_lineage_network.py` | `figures/chhattisgarh_lineage_network/chhattisgarh_lineage_network.png` | stage 05 `lineage.csv` |
| Fig. `split_overview` | `figures/split_overview_map.py` | `figures/split_overview_map/split_overview_map.png` | stage 05 `lineage.csv`, `03_admin_snapshots.csv`, the modern shapefile |
| Fig. `stable_boundary_map` | assembled by hand in Keynote from two panels (`fig13_rajasthan_all_india_1997.png` in the paper) | a) `figures/stable_boundary_map/stable_boundary_map.png` from `figures/stable_boundary_map.py`; b) `figures/rajasthan_merge_schematic/rajasthan_merge_schematic.png` from `figures/rajasthan_merge_schematic.py` | stage 06 `stable_1997.geojson` and the modern shapefile; panel b also `name_history.csv` and `03_admin_snapshots.csv` |
| Table `data_records` | typed in the paper | | |
| Fig. `resolution_volume_tradeoff` | `figures/base_year_tradeoff_plot.py` | `figures/base_year_tradeoff_plot/base_year_tradeoff.png` | `analysis/base_year_tradeoff/base_year_tradeoff.csv`, from `analysis/base_year_tradeoff.py` (one stage-06 run per base year 1998-2022) |
| Fig. `sensitivity` | `figures/breakpoint_enrichment.py` | `figures/breakpoint_enrichment/breakpoint_enrichment.png` | the BEAST posteriors in `analysis/posteriors/` (written by `analysis/breakpoint_attribution.py`), stage 05 `lineage.csv`, stage 06 `remap.json`, `stable_1998.geojson` |
| Fig. `icrisat_ecdf` | `analysis/icrisat_comparison.py` | `analysis/icrisat_comparison/icrisat_ecdf.png` | ICRISAT's district statistics and 1966 districts, stages 03-05, the modern shapefile |
| Table `icrisat_headline` | typed in the paper; the values are the `\Icr...` macros | `analysis/icrisat_comparison/numbers.json` | as above |
| Table `faostat_headline` | typed in the paper; the values are in `faostat_headline` of `national_comparison.json` | `analysis/national_comparison/national_comparison.json` | as for `faostat` below |
| Table `dictionary` (appendix) | typed in the paper | | |
| Table `crop_names` (appendix) | `analysis/paper_macros.py` | `analysis/paper_macros/crop_table.tex` | the CPCv2 crosswalk, `02b_crop_stats_coded.csv` |
| Table `lineage_types` (appendix) | typed in the paper | | |
| Table `icrisat` (appendix) | `analysis/icrisat_comparison.py` | `analysis/icrisat_comparison/icrisat_table.tex` | as for Fig. `icrisat_ecdf` |
| Table `faostat` (appendix) | `analysis/national_comparison.py` | `analysis/national_comparison/faostat_table.tex` | stage 06b `crop_stats_stabilized.csv`, FAOSTAT, ICRISAT's national totals, `pipeline/suspected_defects.csv` |
| Figs. `comparison_area`, `comparison_production` (appendix) | `analysis/national_comparison.py` | `analysis/national_comparison/national_comparison_area.png`, `..._production.png` | as for Table `faostat` |
| Fig. `breakpoint_rate` (appendix) | `figures/adaptive_coarsening_rate.py` | `figures/adaptive_coarsening_rate/adaptive_coarsening_rate.png` | `out/analysis/adaptive_coarsening/breakpoint_counts.csv`, written by `analysis/adaptive_coarsening.py` (seeded; run by `make paper`). The frozen 1997 table `analysis/adaptive/breakpoint_counts_1997_2022.csv` is no longer read; its fate is decided with the adaptive-coarsening question |
| Fig. `season_breakdown` (appendix) | `figures/data_coverage.py` | `figures/data_coverage/crop_seasons.png` | stage 05 statistics |
| Fig. `stable_boundary_viewer` (appendix) | a screenshot of the viewer (`make viewer`), taken by hand: rice yield, all seasons, base year 1998, 2016 | `viewer/stable_boundary_viewer.html` | stage 06 for every base year |
| Every `\Macro` in the text | `analysis/paper_macros.py` | `analysis/paper_macros/stats.tex` | the files in its `PAPER_INPUTS` list (`--strict` stops if one is missing) |

Paper items are named by their LaTeX label (`\label{fig:...}`, `\label{tab:...}`). The
figure scripts have no figure numbers in their names because the paper's order changes.
Until 2026-12-16 they were `fig01`-`fig13`, and the paper's image files had other names
(old -> new): `part1_case_study_amritsar` -> `case_study_amritsar`; `fig04_temporal_coverage`
-> `district_reporting`; `fig03b_top_crops_seasons` -> `crop_seasons`; `chhattisgarh_network`
-> `chhattisgarh_lineage_network`; `Split_overview_map` -> `split_overview_map`;
`fig12_base_year_tradeoff` -> `base_year_tradeoff`; `breakpoint_enrichment_sensitivity` ->
`breakpoint_enrichment`; `ICRISAT_ECDF` -> `icrisat_ecdf`; `Comparison_area` /
`Comparison_production` -> `national_comparison_area` / `national_comparison_production`;
`BreakpointRate` -> `adaptive_coarsening_rate`.

## Two paths through the pipeline

```bash
make all             # from the archived intermediates — minutes
make all-from-raw    # from the raw ministry tables — adds ~3 min of HTML parsing
```

`make all-from-raw` exists so a reader can start from what the Ministry of Agriculture
publishes rather than trusting our intermediates. The parse and merge stages reproduce
their reference files **exactly** — 0 key differences, 0 value differences on 365,989 and
376,553 rows. Later stages differ from the authors' earlier reference files only by the
lineage corrections described in the docstrings of stages 04 to 06, each traced to a
named cause.

**What a user of the deposit can expect.** `make all` rebuilds the released statistics from
the deposit's intermediates. Checked on 2026-12-18 in a fresh clone with its own
environment: both released statistics files match the authors' build except for 49 values
that differ in the 16th significant digit (summation order; largest relative difference
4.4e-16). The intermediates in the deposit stop at agricultural year 2022-23, so the
partial-years file that `make all` writes lacks Kharif 2023 and harvest year 2024; the
complete file is in the deposit's `supplementary/`, and `make all-from-raw` rebuilds it.
`make all` is an alias of a target named `figures` for historical reasons: it builds the
statistics, not the figures (`make paper` builds those).

## Choosing a base year

A stable boundary belongs to a base year and is valid only forward from it. The published
product uses **1998**, the first complete harvest year of the DES window, but that is a choice:

| base year      | stable groups | usable years         |
| -------------- | ------------- | -------------------- |
| **1998** | **518** | **1998–2022** |
| 2005           | 568           | 2005–2022           |
| 2015           | 641           | 2015–2022           |

"Stable groups" counts the distinct `stable_id` values that carry statistics, which is
slightly below the number of groups the geometry defines (529 polygons with a district id
at 1998) because a few groups have no reported crop data. At 1998, 518 groups carry
statistics (the paper's `\NstableGroupsWithData`). All three rows were measured on the
shipped build (`out/analysis/base_year_tradeoff/base_year_tradeoff.csv`). Until 2026-12-17
the product used base year 1997 (474 groups with statistics); 1997 lacks Rabi and Summer, so
it is no longer a base year (see "Changes to the data"). The release ships one boundary file
per base year from 1998 to 2022; earlier and later base years are not built.

A later base year buys spatial resolution and pays in record length. To build the
statistics on another base year:

```bash
python pipeline/06_harmonize.py --base-year 2010 --out-dir out/06_stabilized_2010
```

The viewer needs no such step: `make viewer` runs stage 06 once for every base year from
1998 to 2022 (about 50 s each, so about 20 minutes the first time; later runs reuse them)
and builds one page with a base-year slider.

The whole curve, one product per base year from 1998 to 2022, is drawn by
`figures/base_year_tradeoff_plot.py` from the counts that `analysis/base_year_tradeoff.py`
writes (`out/analysis/base_year_tradeoff/base_year_tradeoff.csv`; about 35 s of stage 06 per base year,
each into its own folder with its own manifest). The count that matters is data points,
not polygons times years: a group that must be pooled from 1998 reports once where its
districts report separately from a later base year, so the count can rise for the first
few base years even though each drops a year of record.

## What is released, and what is analysed

Since 2026-12-17 the release and the analysis cover the same years:

|                                    | years      | district-level records |
| ---------------------------------- | ---------- | ---------------------- |
| **released dataset**         | 1998–2022 | 701,097                |
| **analysis window**          | 1998–2022 | 701,097                |
| stage 05's long form (not stabilized) | 1997–2024 | 741,811                |

The source also publishes harvest year 1997, and 2023 and 2024, and stage 05 keeps them in
its internal long form. They are not in the stabilized dataset. They ship, as reported and
not stabilized, in the deposit's `supplementary/crop_stats_partial_years.csv`, outside
`products/`, because each is missing whole seasons. 1997 has no Rabi or Summer (they belong
to agricultural year 1996-97, which the source does not cover). Under the Ministry's post-2023 season taxonomy those years carry only
Kharif, Rabi and Summer (most states report their Autumn and Winter crops as Kharif;
Tamil Nadu and Kerala report Winter rice as Rabi), 2024 has no Kharif at
all, and the values were still marked preliminary when this was built, so appending them
would put a definitional step at the end of every seasonal series. Stage 06 trims the
statistics to 1998–2022 before aggregation and `package_deposit.py` cuts the deposited
intermediates at 2022 (they keep 1997, as reported). Both windows come from
`pipeline/_window.py`.

The stabilized product carries **yield** as well as area and production: 284,919 yield
rows, one per (crop, season, year, stable group) in which at least one district reported
both production and area. A yield is computed only from the districts that reported both,
so its `constituent_ids` can be a subset of the area row's; this is stablebound's
`aggregate(intensive=...)` rule (since 0.1.4).

Two files carry the stabilized statistics. **The long (tidy) file,
`crop_stats_stabilized.csv`, is the authoritative one**: one row per (crop, season,
year, stable group, indicator) with the `constituent_ids`, `missing_unit_ids` and
completeness columns that say exactly which districts each value came from. The wide
file, `crop_stats_stabilized_wide.csv`, puts area, production and yield for one
(crop, season, year, stable group) on one row and drops that per-indicator provenance;
it is a convenience for plotting, not the record. Both files carry `base_year` as their first
column (1998 for the release): the statistics belong to that year's boundary set and join to
`stable_<base_year>.geojson` on `stable_id`; a join to another year's set silently drops the
identifiers that set lacks, which the column makes checkable. Both also carry `notes`, empty
on almost every row; the README's "Data notes" lists its codes.

## Data notes in full

The README's "Data notes" is the short version of this section.

Everything a user needs to know about a single row is in that row, in at most four columns,
and every code those columns can carry is listed here. (Until 2026-12-16 the same information
was spread over eight columns; see "Changes to the data".)

**Is the figure whole?** Each row of the long file says which districts its value came from
(`constituent_ids`), which districts of the stable group were on that year's district list
and did not report (`missing_unit_ids`), and whether that list is empty (`complete`). A
missing district may simply not grow the crop; the source cannot tell the two apart. The
wide file keeps one flag for its three measures, `complete_all` (every measure present was
complete), and the yield's district list, `yield_constituent_ids`. In 667 of its 284,919 rows
with a yield, area, production and yield do not all come from the same districts; the long
file has the detail.

**`notes`.** Empty, or short codes joined with `;`:

| code | in | meaning | rows | the cases are listed in |
|---|---|---|---|---|
| `suspected_defect:<name>` | long, wide, district file | the cell contains a source value suspected to be wrong (Known issues below); the value is published as reported | 1,872 long, 668 wide, 849 district | `pipeline/suspected_defects.csv`, one row per defect with its evidence |
| `whole_year_dated_as_rabi` | long, wide, district file | a `Whole Year` row dated at the second calendar year of its agricultural year, its harvest year, because its state files the crop by season almost only as Rabi or Summer (Changes to the data, 2026-12-23); it belongs to the agricultural year one before its `year`, like a Rabi row | 7,660 long, 2,560 wide, 2,731 district | `pipeline/_whole_year_rule.py` (the rule); the deposit's `supplementary/whole_year_rabi_dating.csv` (the 32 state–crop pairs and their evidence) |
| `shared_id` | district file | this row's `ADM2_ID` carries more than one source district name in this year: the source reported a new district before our list has it, so its rows are filed under the district it came from (Raipur, Baloda Bazar and Gariaband all under old Raipur in 2011). The stable statistics are unaffected, because every part lies in the same stable group; group the district file by `Admin 2`, not by `ADM2_ID`, around such years | 1,327 rows in 32 id-years | the district file itself (filter `notes`); `intermediates/04_matching/match_log.csv` gives each name's match |

Two properties of the record are not marked row by row, because they cannot be told from a
single row; both are under Known issues: in the year a district splits, the old district's
own figure can be only the part not yet reported separately, and stage 05 drops the 405
`Whole Year` rows whose district, crop and year also has season rows (listed in
`dropped_whole_year.csv`).

## Verification

```bash
make verify           # every stage diffed against its reference outputs
make check-geometry   # shapefile ids vs the lineage (referential integrity)
pytest tests/
```

`out/manifest.json` (written by `make all`) records a sha256 for every generated file.
`tests/` needs no data root; two modules skip until `make all` has produced the outputs
they check.

## Known issues

**Read [`RUNNING.md`](RUNNING.md) §6, "Things that are likely to surprise you", before plotting
anything.** The items below are the short version. Where this pipeline found a defect
in the `stablebound` package it was filed and fixed upstream (ten issues, all closed in
v0.1.3 and v0.1.4 except the hardcoded output filename worked around in stage 06).

**This pipeline removes source data in exactly one place.** Where a district, crop and
agricultural year carries both an annual (`Whole Year`) row and season rows, the season rows
are kept and the annual one is dropped: **405 rows, and 189 of them disagree** with the
seasonal total that replaces them (203 area values totalling 163,028 ha, and the 202
matching production values). Every one is listed with its counterpart in
`out/05_model_inputs/dropped_whole_year.csv` (written by `make all`). It is a 0.3% edge
case — 74,739 of 74,941 annual cells are kept — but it is a deletion, so it is stated
here rather than left to a log line. Note also that **20% of the record is annual-only and cannot be split into seasons.**

Worth knowing before you plot anything:

- **The record stops at harvest year 2022 on purpose.** The Ministry reclassified its
  seasons at agricultural year 2023-24: most states now report their Autumn and Winter crops
  as Kharif, while Tamil Nadu and Kerala report Winter rice as Rabi. In the internal long form
  Kharif rice jumps from 28.56 to 40.73 million hectares between 2022 and 2023, a change of
  labels rather than of planting. Rather than ship that step, the release ends at 2022.
  Anyone extending it must re-express either side in the other's taxonomy.
- **Gram (chickpea) and "Other Pulses" are not in the release.** The twelve DES crop
  families the historical record was built from include neither; both enter only with the
  2021-24 workbook, so they could cover at most 2021–2022. Both are left out (see "Changes to
  the data"), which makes India's largest pulse absent from the whole record. Tur, Moong and
  Lentil in the workbook are merged into Arhar/Tur, Moong (Green Gram) and Masoor by their
  CPCv2 code and have no such gap.
- **The source statistics have real gaps.** Jharkhand reports nothing in 2000–2001, and in 1999-2000 the Autumn rice rows of Bihar and Jharkhand are absent (0.87 Mha of rice for the two against about 4.4 Mha in the years around, with every district and every other crop present); Delhi
  has no district rows at all (the source gives only a Delhi total, for 2008–2020, which is
  a state figure and is left out; until 2026-12-17 this note said Delhi was absent for 13
  of 26 years); J&K's rice series has
  four missing years. None of these are introduced by this pipeline. A blank unit on a map
  is not necessarily a boundary artifact.
- **In the year a district splits, its own figure can be only part of it.** The source
  sometimes already reports some of the new districts separately in that year, and then the
  figure under the old district's id (in `intermediates/04_..._with_ids`) covers only the part
  not reported separately; the stabilized statistics are unaffected, because they add every
  part back into the same stable group (2026-12-16). The reverse, the old district still at
  its whole size while a new one also reports the same crop, would count the new district's
  land twice. A check of every split found one probable case, small: Lohit's 2014 potato
  (872 ha, its whole-district level; 389 ha the next year) alongside Namsai's 119 ha, which
  is about 0.04% of India's potato area. It is left as published.
- **Eight source cells or tables are suspected to be wrong; they are flagged, not corrected.**
  Odisha's Summer rice area for 2012-13 is inflated about 32 times while its production is not
  (`odisha_2013_summer_rice_area`); Maharashtra's 2010-11 Rabi table carries, under the crop
  name "Small millets", a row in every district equal to 95--99% of that district's total
  Rabi area and production (4.48 Mha and 4.75 million MT for the state against about 0.01 Mha and
  10,000 MT in the years around): a total row filed as a crop
  (`mh_2011_rabi_small_millets_total_row`); Madhya Pradesh's 2009-10 record is filed
  under `Whole Year` rather than split across seasons, so a season-filtered series loses the
  state that year (`mp_2009_whole_year_filing`, flagged for the 18 crops the state
  files seasonally in the neighbouring years; its values are right, their season is not;
  since 2026-12-23 the Whole Year rule dates the seven it otherwise files only as Rabi,
  wheat among them, at their harvest year, 2010, while barley and the rest stay at 2009);
  Rajgarh's 1999-00 Kharif soybean reads 3 ha (`mp_rajgarh_1999_kharif_soybean`); and four
  production figures added on 2026-12-15: Gujarat's 2021-22 cotton at about 1/100 of its usual
  crop (`gj_2021_kharif_cotton_production`), Haryana's 2020-21 cotton entered in thousands of
  bales under a header of bales (`hr_2020_kharif_cotton_production`), Madhya Pradesh's 2021-22 cotton at about six
  times its usual lint yield (`mp_2021_kharif_cotton_production`), and Madhya Pradesh's 2022-23
  Kharif rice, where the state's paddy figure appears to be filed as rice
  (`mp_2022_kharif_rice_production`). All are reproduced as published; the `notes`
  column of both statistics files names them, so a user can leave them out with one filter, and
  the paper's comparison does. The list is closed and short by design
  (`pipeline/suspected_defects.csv`, one row per defect with its evidence): it is not a quality
  audit of the record, only the defects large enough to show in a national series.

## Changes to the data since the first release (2026-12-15)

Every change below is made in code, with the reason at the place it is made, and the
fingerprint (`tests/fingerprint.py`) pins the new values.

- **Two districts were counted twice in 2022.** The historical DES tables and the 2021-24
  workbook both carry agricultural year 2022-23 for Konaseema (Andhra Pradesh) and
  Manendragarh (Chhattisgarh), under different spellings and with identical figures. Both
  copies reached the same district id and were summed: 12 crop-season cells of 2022 in the
  two 1997 stable groups that contain them (`IN.ADM2.00007`, `IN.ADM2.00245`), each with its
  area, production and yield row (36 released rows), 99,210 ha of area in all. National Kharif rice for 2022
  reads 28.56 Mha, not 28.65. Fixed in `pipeline/_combine.py` (the workbook's names are mapped
  to the historical ones, so the existing de-duplication sees one district), and stage 05 now
  refuses to build if any district carries a row from both sources for the same year, season
  and crop. The same mapping also removed Manendragarh's workbook "Other Pulses" for 2022-23,
  a total of pulses the historical tables already report crop by crop.
- **Odisha moong was counted twice in 2021-22 and 2022-23.** The workbook repeats the
  historical tables' Autumn and Winter moong as Kharif and Rabi, under its own crop name
  ("Moong" for "Moong(Green Gram)"): 72 district rows, 218,748 ha. The copies are now dropped in stage 02
  (`_combine.find_rename_and_season_duplicates`, which requires area and production both to
  agree) and listed in `out/02_diagnostics/issues_rename_and_season_duplicates_removed.csv`.
  150 released rows no longer exist: 147 Odisha moong rows (Kharif 2021 and 2022 and Rabi 2022
  in the release's harvest years) and Manendragarh's three "Other Pulses" rows of 2022.
- **Coconut production is converted at 1,563 nuts per tonne**, the Coconut Development
  Board's factor, instead of 5,000. Released coconut production
  and yield are 3.2 times their earlier values; area is unchanged
  (`pipeline/_standardize.py`, `COCONUT_NUTS_PER_TONNE`).
- **Four production figures are now flagged as suspected source defects** (Gujarat and
  Haryana cotton, Madhya Pradesh cotton and Kharif rice; see Known issues). Their values are
  unchanged.
- **Ten district-years were given a district that no longer existed** (189 source rows).
  Ballari and Amroha in 1998, and Bastar, Bilaspur, Dantewada, Janjgir-Champa, Koriya, Raipur,
  Rajnandgaon and Surguja in 1999, each received the id of the district they were split from,
  which had been retired the year before (for example Raipur 1999 went to the undivided
  Raipur, `IN.ADM2.00231`, instead of the 1999 Raipur, `IN.ADM2.00686`). The matcher accepts
  ids one year either side of their lifetime and, when several fitted, took the oldest; it now
  takes one that existed in the year itself when there is one (`pipeline/_india_matcher.py`).
  Stage 06 had filed all of these rows as `late_reporting` rows under the retired ids, outside
  any stable group, three of which (`00231`, `00234`, `00432`) have no polygon: 424 released
  rows (142 area, 141 production, 141 yield) holding 5.45% of national rice area in 1999. They
  are now summed into the stable groups that contain those districts, and the release has no
  `late_reporting` rows. No value changed and national totals are identical; Bastar's 1999
  Kharif rice, for example, reads 628,468 ha instead of 163,928 ha plus a separate late row.
- **Eleven new districts were filed under the district they were carved from, although their
  own id was available** (161 source rows, 2026-12-16). A district the source reports one year
  before our list has it may use its own id. When its name also belongs to a later id
  (Baloda Bazar splits again in 2022), the matcher fell back to the parent: Baloda Bazar 2012
  went to old Raipur (`IN.ADM2.00686`) while its sibling Gariaband 2012 kept its own id. The
  matcher now prefers a candidate that carries the reported name (`pipeline/_india_matcher.py`).
  The eleven: Kanchipuram, Tiruvallur, Imphal East and Amroha in 1997; Dantewada,
  Janjgir-Champa, Koriya and Champhai in 1998; Paschim Medinipur in 2002; Baloda Bazar in 2012;
  Jayashankar Bhupalpally in 2016. An old name in its split year (Raipur 2012) still takes the
  old id. No released value changed; 57 released rows now read `complete = False`, each because
  another part of the old district reported nothing for that crop (for example Medinipur 2002
  arhar: Paschim Medinipur reported 558 ha, Purba Medinipur nothing). Stage 05's long form has
  194 more rows, because the moved districts are no longer summed with the parent's rows.
- **Chickpea (Gram) and "Other Pulses" are left out** (2026-12-15, Michael). Neither is in the
  historical DES tables; both appear only in the 2021-24 workbook, so the release carried them
  for 2021 and 2022 alone: 570 source rows (Gram 530, Other Pulses 40) in the release window,
  2,603 with 2023-24. Stage 02b now removes both before assigning crop codes
  (`EXCLUDED_CROPS` in `pipeline/02b_apply_crop_codes.py`) and lists every removed row in
  `out/02b_crop_codes/excluded_crops.csv`; their three rows are gone from the crop code table
  (`lineage/cpcv2_crosswalk_IN.csv`). The release has 48 crops (was 50) and 1,164 fewer
  stabilized rows. No other value changed.
- **Boundary changes the map does not show no longer merge districts** (2026-12-15, Michael).
  The modern shapefile is dated 2024, but the relationship table also holds changes dated 2024
  (Bichom and Keyi Panyor in Arunachal Pradesh, and the Rajasthan reorganisation of December
  2024). Stage 06 used them all when deciding which districts must be grouped, so it merged
  East and West Kameng for a split the map does not draw. It now leaves out territorial changes
  dated in or after the map's own year (27 rows) when grouping; the relationship table ships
  unchanged. West Kameng (`IN.ADM2.00035`) is again its own stable group (475 groups carry
  statistics, was 474), East Kameng's values (`IN.ADM2.00028`) change accordingly, and
  national totals are identical. The four Rajasthan merges the 2024 map itself forces
  (Neem Ka Thana, Anupgarh, Beawar, Kotputli-Behror) remain.
- **The flag columns were consolidated** (2026-12-16; no value changed). The long file drops
  `n_constituents`, `n_in_group` and `completeness` (counts of the two id lists it keeps) and
  `late_reporting` (always empty since the 2026-12-15 matcher fix; stage 06 now refuses to
  build if any row would come out late); `suspected_defect` becomes `notes`, with each code
  written `suspected_defect:<name>`. The wide file drops `n_in_group` and `late_reporting` and
  renames its defect column the same way. The completeness report drops `mean_completeness`,
  `min_completeness` and `n_late_reporting_rows`. The district file gains `notes`, with the
  same defect codes and `shared_id` (see the README, "Data notes"). `stats_aggregated.csv`, the package's
  own long form of the same rows, is no longer in the deposit.
- **The release and the base year start in 1998** (2026-12-17, Michael). Harvest year 1997
  lacks Rabi and Summer, because agricultural year 1996-97 is not in the source, so it is no
  longer in the release or the analysis, and the stable boundary is now built for 1998, the
  first complete harvest year (`pipeline/_window.py`). The release covers 1998-2022. The
  rows outside it, 1997 (11,370), 2023 (22,460) and 2024 (6,884), are written as reported,
  by district id and not stabilized, to `out/05_model_inputs/crop_stats_partial_years.csv`,
  shipped in the deposit's `supplementary/` folder and not part of the dataset; each row's
  `notes` names the seasons its year lacks (1997: Rabi, Summer; 2023: Autumn, Winter; 2024:
  all but Rabi and Summer). (Until the Whole Year rule of 2026-12-23 this gave 11,740 rows
  for 1997 and 22,440 for 2023, and 2023 lacked Whole Year too.) The finer base gives 518 stable polygons with
  statistics instead of 475, and 288,079 area rows instead of 268,498. National area and
  production totals for 1998-2022 are unchanged. The breakpoint comparison now runs both
  series over the same years, 1998-2022 (before, the name-matched series kept 1997).
- **District boundary file repaired, and India's northern outline added** (2026-12-17,
  Michael; `tools/prepare_shapefile.py`, `repair_geometry`; details in `data/README.md`).
  35 self-intersecting polygons made valid; a stray 0.9 km2 feature with no district
  removed; Aksai Chin (32,708 km2) added to Leh and the Pakistan-administered areas
  (82,882 km2) added as one feature with no district id, both from geoBoundaries IND ADM2
  (2021); and every gap inside the outline filled from the neighbouring district, the
  largest 1,161 km2 around the Gir forest (1,097 km2 to Gir Somnath). The statistics do not
  change. Shares of India's area do, because the districts' total area grows from 3,180,323
  to 3,214,428 km2 (the disputed feature is not counted): at base 1998, name-only matching
  misplaces 24.47 % of India's area instead of 24.69 % (21.43 % misattributed and 3.03 %
  unmatched, instead of 21.63 % and 3.07 %).
- **Whole Year rows of Rabi-only state-crops are dated at their harvest year** (2026-12-23,
  Michael; `pipeline/_whole_year_rule.py`). A `Whole Year` row has no season and was dated
  at the first calendar year of its agricultural year, a sowing-year label. Where a state
  files a crop by season almost only as Rabi or Summer, that put its `Whole Year` harvests a
  year early: Madhya Pradesh's 2009-10 record, filed entirely as `Whole Year`, set national
  wheat area 16.4% above FAOSTAT in 2009 and 15.6% below in 2010. The rule: for a state and
  an annual crop with at least 99% of its seasonal area in Rabi or Summer in every
  agricultural year it reports the crop by season, over at least five such years in
  1998-2022, its `Whole Year` rows are dated at the second year, like its Rabi rows, take
  the Rabi period (1 October to 30 April) in the district file, and carry
  `whole_year_dated_as_rabi` in `notes`. It selects 32 state-crop pairs (2,731 district
  rows, 10.77 Mha); any share threshold from 90% to 99% and any minimum from three to five
  years selects the same pairs. Their list and evidence ship in the deposit's
  `supplementary/whole_year_rabi_dating.csv`. National wheat area then reads 0.3% and 0.1%
  above FAOSTAT in 2009 and 2010. National totals by agricultural year are unchanged; by
  harvest year, the moved rows change years, and those at the window's edges enter (1997-98
  rows, now 1998) or leave (2022-23 rows, now 2023, in the partial years file) the release.
  The ICRISAT comparison moves the marked rows back to their agricultural year, so it is
  unchanged. Released records 700,745 to 701,097; stabilized long rows 857,569 to 858,091.

The released dataset (1998-2022) therefore has 701,097 district-level records and the
stabilized long file 858,091 rows (`tests/fingerprint.py`, 2026-12-23; 700,745 and 857,569
before the Whole Year rule of that date). The last release with
base year 1997 had 712,485 and 799,294 (1997-2022); the first release had 713,437 and
800,330. (Until 2026-12-17 this sentence gave 713,431 and 799,834, which an earlier fix had
already changed.)

## Looking ahead: the UPAG portal

The Ministry has moved publication to the Unified Portal for Agricultural Statistics.
`UPAG_PORTAL_COMPARISON.md` reports how the two sources compare over 2013–2023: they agree
on **99.29%** of matched area cells, but UPAG publishes 30 crops to our 50 and three seasons
to our six. The one systematic disagreement that survives like-for-like comparison is a
decade-long difference in moong (green gram) in the northwest. This release stays on the
older tables; that report is the input to a version 2.0 migration decision, and
`archive/pipeline/02c_merge_upag.py`, a first UPAG merge step, is where that work would start.

Appending later UPAG years to this release would introduce a step that is not real. From
agricultural year 2023-24 the district series equals the Ministry's state estimates, while
several states keep their own higher figures (Rajasthan wheat: 12.02 million MT in the state's
publication against 9.70 million MT); see the paper's appendix on the crop statistics.
It and the Kharif-only product built with it for a collaborator in September 2026 are
archived (`archive/README.md`).

## Figures

Every figure takes its font, sizes, colours and canvas width from
`figures/_plot_config.py`, and is drawn at the width the manuscript places it at
(8.3, 12 or 17 cm) so nothing is scaled in LaTeX. Crop names and the order crops
appear in come from `figures/_crops.py`. Each notebook opens with a
"Parameters you may want to change" cell; lines elsewhere meant to be edited by
hand carry an `# EDIT:` tag.

```bash
make fonts           # once per Mac: split Avenir Next into per-face files matplotlib can weight
make paper           # every paper number, table and figure, from raw (about 50 min)
make notebooks       # regenerate and execute every .ipynb twin (overwrites the twins)
make figures-check   # widths/dpi test + out/figures/_contact_sheet/contact_sheet.png at print scale
```

Without the font step the figures render in Helvetica or DejaVu Sans and
`save_figure` says so; the layout is otherwise identical.

The stable boundary itself is drawn by `figures/stable_boundary_map.py`
(`stable_boundary_map.{png,pdf}`): one map of the present-day districts at the reference
shapefile's resolution, the districts the 1998 grouping unites tinted and the 1998 stable
boundary overdrawn; the counts go to its `numbers.json` for the caption.

One state close up, `figures/rajasthan_merge_schematic.py`
(`rajasthan_merge_schematic.{png,pdf}`): Rajasthan's present-day districts beside its 1998
stable polygons, a few groups filled in the same colour on both panels so a reader sees
which districts the stable boundary unites and into what. The state and the highlighted
groups are parameters; the counts go to its `numbers.json`.
