# Running the pipeline: a guide for first-time users

This guide assumes you have not seen this dataset before and are not familiar with Indian
agricultural statistics. It covers what the data is, how to produce it, how to read it, and
the things about it that are likely to catch you out.

If you only want the data and not the code, you do not need this pipeline at all. The
finished product is in the Zenodo deposit under `products/`, and section 5 below explains
how to read it.

---

## 1. What this dataset is, and the problem it solves

India publishes crop statistics for each district: how much land was planted with each crop,
and how much was produced. These come from the Directorate of Economics and Statistics, part
of the Ministry of Agriculture. The record here covers harvest years 1998 to 2022. The
Ministry also publishes 1997, 2023 and 2024, but each lacks whole seasons; section 6 explains
why they are left out of the dataset and where they ship instead.

The difficulty is that districts do not stay the same. Over this period India's districts
repeatedly split, merged, were renamed, and moved between states — roughly a thousand such
changes. A district called "Bilaspur" in 1999 and a district called "Bilaspur" in 2003 may
cover different land. If you plot a time series for one district across such a change, you
see a step in the numbers that reflects an administrative decision, not anything that
happened in a field.

This pipeline addresses that by building what we call stable boundaries. The idea is to give
up some spatial detail in exchange for units that mean the same thing in every year. Any
districts that interact through a split or a merge over the study period are dissolved
together into a single group. That group's outline does not change even though its members'
outlines do, so a change in its numbers is a change in the world rather than in the
administrative map.

The trade-off is set by a base year. Boundaries are stable forward from that year, so a
later base year gives finer units over a shorter usable record. The default is 1998, the
first complete harvest year.

---

## 2. What you need before you start

Three things: the code, the data, and the software environment.

**The code** is this repository.

**The data** is the Zenodo deposit, about 0.9 GB. It contains the raw Ministry tables, the
derived intermediate files, the reference datasets used for cross-checking, and the
published products themselves. If you only want to run the pipeline and not rebuild from
raw, a version without the raw tables is about 580 MB. One file also lives in the
repository rather than the deposit: the district boundary file
(`data/India_modern_with_ids.geojson`, 6.9 MB), so that map figures work from a clone alone.

**The environment** is specified in `environment.yml` and pins every package version:

```sh
conda env create -f environment.yml
conda activate stablebound-india
```

This installs the `stablebound` package from GitHub at a pinned tag. That package does the
boundary work; this repository is the analysis that uses it.

### Telling the pipeline where the data is

The pipeline never guesses. Record the location once, after cloning:

```sh
make data-root DATA=/path/to/deposit
```

That writes the path to `.data_root` in the repository root (gitignored, so it never
leaves your machine). Every stage, every `make` target and every notebook reads it, so
nothing else needs setting. To see what is in effect, run `python pipeline/_paths.py`; to
forget it, `python pipeline/_paths.py --clear`.

Two environment variables do the same job for a single shell session and take precedence
over the file when set:

```sh
export STABLEBOUND_INDIA_DATA=/path/to/deposit    # the Zenodo deposit
```

The file exists because of notebooks: a Jupyter kernel started from an IDE or the launcher
inherits none of your shell's exports, so with only the variables set, figures 6, 8 and 9
failed in Jupyter while working from `make`. You can also pass `--data-root` to any
individual stage. If nothing is set, the error message says exactly this.

---

## 3. Running it

There are two routes, and they produce the same result.

```sh
make all           # a couple of minutes
```

starts from the intermediate files in the deposit. This is what most people want.

```sh
make all-from-raw  # roughly ten minutes; the extra time is HTML parsing
```

starts from the raw Ministry tables and rebuilds those intermediates as well. Use it if you
want to confirm the intermediates really do follow from the source, or if you have changed
something early in the pipeline.

Both have been checked to produce byte-identical output. `make all` is faster only because
it skips the first two stages, which is why the deposit carries both the raw inputs and the
files they produce.

`make help` lists every target.

### The stages

The pipeline runs in numbered stages, each writing to `out/`. In order:

| stage | what it does |
|---|---|
| 01 | reads the raw Ministry tables and puts them in one long-form file |
| 02 | adds the separate 2021–24 workbook to the historical record |
| 02b | assigns each crop a standard CPCv2 code and merges crops that share one |
| 03 | works out which districts existed in each year, and what they were called |
| 04 | matches every statistics row to a district identifier |
| 05 | reshapes into the form the boundary model expects |
| 06 | builds the stable boundaries and aggregates the statistics onto them |

Three further stages are not part of `make all` because they answer separate questions:
`07` regenerates the numbers quoted in the paper, `08` measures how much area a name-based
match would misattribute, and `09` checks the boundary file against the lineage records.

---

## 4. What you get

Everything lands in `out/`. The file most people want is:

```
out/06_stabilized/crop_stats_stabilized.csv
```

That is the stabilized product: crop statistics aggregated onto boundaries that do not move.
It is tidy — one row per stable group, year, season, crop and indicator (area, production or
yield) — and has 858,091 rows covering 1998–2022. It is the authoritative file. A wide
companion, `crop_stats_stabilized_wide.csv` (288,253 rows), puts area, production and yield for one
(stable group, year, season, crop) on a single row. Both are written by stage 06b from
stage 06's `stats_aggregated.csv`, which is the same data keyed by the raw variable name.
`stats_aggregated.csv` stays in `out/` for the analyses and figures that read it, but is not
in the deposit (since 2026-12-16): the release has one authoritative long file.

Other outputs worth knowing about:

- `out/06_stabilized/stable_<year>.geojson` — the boundary geometry, one file per base
  year from 1998 to 2022. `stable_1998.geojson` is the one that matches the statistics file
  above; the later files are finer but valid over shorter windows.
- `out/04_crop_stats_with_ids.csv` — the statistics before boundary aggregation, at
  original district resolution, with the matched identifier on every row. Use this if you
  want the districts as reported rather than the stable groups. (The deposited copy is cut
  at harvest year 2022 and keeps 1997 as reported; stage 05's `crop_stats_long.csv` keeps
  1997–2024 and does not ship.)
- `out/05_model_inputs/crop_stats_partial_years.csv` — the harvest years outside the
  release (1997, 2023, 2024), as reported by district id and not stabilized, each row's
  `notes` naming the seasons its year lacks. It ships in the deposit's `supplementary/`
  folder and is not part of the dataset.
- `out/04_matching/unmatched.csv` — any rows whose district could not be identified. This
  file is written on every run. If it contains only a header row, nothing was dropped, which
  is the current state.
- `out/analysis/paper_macros/stats.tex` — the numbers quoted in the paper, generated from the data
  (`make paper`).
- `out/viewer/stable_boundary_viewer.html` — a self-contained interactive map, built by
  `make viewer`, with a slider for the base year (1998–2022) as well as the harvest year. The
  first build runs stage 06 once per base year (about 20 minutes); later builds reuse those
  runs. The same file is hosted at <https://michaelmfoley.github.io/stablebound-india/crops.html>.
- `out/viewer/lineage_explorer.html` — a self-contained map and timeline of how the districts
  changed from 1991 to 2025, also built by `make viewer` and hosted at
  <https://michaelmfoley.github.io/stablebound-india/lineage.html>.

---

## 5. Reading the data

Each row of the stabilized product is one measurement:

| column | meaning |
|---|---|
| `base_year` | the base year of the boundary set these rows belong to (1998); join to `stable_<base_year>.geojson` |
| `stable_id` | the stable group this measurement belongs to |
| `year` | harvest year — see below |
| `season` | Kharif, Rabi, Summer, Autumn, Winter, or Whole Year |
| `crop` | the Ministry's crop name, for example `Rice` or `Moong(Green Gram)` |
| `crop_code` | its CPCv2 code |
| `indicator` | `area`, `production` or `yield` |
| `unit` | `ha` (hectare), `MT` (metric tonne) or `MT/ha` (metric tonne/hectare) |
| `value` | the measurement in that unit |
| `complete` | true when every district in the group reported |
| `missing_unit_ids` | which districts did not report |
| `constituent_ids` | which districts did |
| `notes` | empty, or short codes joined with `;`. In this file the codes are `suspected_defect:<code>`, a suspected defect in the source tables that this cell contains (section 6; the value is as published), and `whole_year_dated_as_rabi`, a `Whole Year` row dated at its harvest year (Agricultural years and harvest years, below). README "Data notes" lists every code |
| `variable` | the raw variable name, for example `rice_area_ha` |

### Yield

A yield row is not the area row divided by the production row. It is computed only from the
districts that reported **both** production and area in that (crop, season, year), so a
district that reported area alone counts toward the area figure but not toward the yield,
and the yield row's `constituent_ids` and `missing_unit_ids` describe that smaller set.
Where every district reported both, the two agree exactly. Where none did, there is no yield
row. This is the `intensive=` rule of stablebound v0.1.4.

### Agricultural years and harvest years

An Indian agricultural year runs from July to June and is written like "2012-13". Crops
grown in it may be harvested in either calendar year:

- Kharif, Autumn and Winter are sown and harvested within the first calendar year.
- Rabi and Summer are sown in the first and harvested in the second.

The `year` column in this dataset is the harvest year, because that is when the crop existed
as a crop. So a Rabi crop from agricultural year 2012-13 appears here as year 2013. If you
are comparing against a source that uses the agricultural start year, you will need to
account for this, and the offset differs by season.

`Whole Year` rows have no season. Most carry the first calendar year of their agricultural
year, which is a sowing-year label rather than a harvest-year one: nothing better is known
row by row. The exception (since 2026-12-23, `pipeline/_whole_year_rule.py`) is a state
that files a crop by season almost only as Rabi or Summer: at least 99% of its seasonal
area in every agricultural year it reports the crop by season, over at least five such
years in 1998–2022, perennial crops excluded. Its `Whole Year` rows are dated at the second
year, the harvest year, like its Rabi rows, and carry `whole_year_dated_as_rabi` in
`notes`. That covers 32 state–crop pairs, among them Madhya Pradesh's wheat and the other
Rabi crops of its 2009-10 `Whole Year` filing (section 6); the deposit's
`supplementary/whole_year_rabi_dating.csv` lists them with their evidence. Any share
threshold from 90% to 99% and any minimum from three to five years selects the same 32. To
recover the agricultural year from `year`, subtract one for Rabi, Summer and marked rows.
The moved rows of agricultural year 2022-23 are dated 2023 and so are not in the release;
they are in the deposit's `supplementary/crop_stats_partial_years.csv`.

For a crop the tables file as `Whole Year` throughout
(coconut, black pepper, cassava, banana, arecanut, cashew, garlic at 85% or more of planted
area) the harvest falls mostly in the following calendar year, as it does for sugarcane
whatever season label a state uses. A source that dates at harvest, as FAOSTAT documents
it does, therefore labels those crops one year later than this record, and the paper's
comparison meets them with FAOSTAT's next label, crop by crop (never row by row: a state
switching between `Whole Year` and Kharif filing would otherwise double-count a year).
Because the whole series moves, those crops' rows already at their harvest year (their Rabi
and Summer rows, and garlic's marked rows) meet FAOSTAT one year after their harvest;
garlic and arecanut have the largest such share. For the mixed-season crops (onion, potato,
ginger, chillies, tobacco, sweet potato, sesame) the comparison joins as published, and a
user should expect their unmarked `Whole Year` rows to sit one year earlier than a
harvest-dated source.

### Completeness

A stable group can contain several districts. If only some of them reported in a given year,
the group's total is lower than it should be, and that will look like a decline. The
`complete`, `constituent_ids` and `missing_unit_ids` tell you when this is happening. For
most analyses it is worth filtering to rows where `complete` is true, or allowing a number of
missing districts you choose, and saying which you used.

---

## 6. Things that are likely to surprise you

These are properties of the source data, not of this pipeline. Each one is a place where a
reasonable reading of the numbers gives the wrong answer.

**The record ends at 2022, and the reason is the Ministry's 2023 season change.** At
agricultural year 2023-24 the Ministry reclassified its seasons, so from 2023 only three
season labels exist: Kharif, Rabi and Summer. The old Autumn and Winter crops did not all go
to the same place. For rice area (checked state by state, 2026-12-15): in West Bengal, Odisha,
Bihar, Assam, Tripura and Meghalaya, which reported no Kharif rice in 2022, the 2023 Kharif
equals the old Autumn plus Winter within a few percent; in Tamil Nadu and Kerala Kharif takes
the old Autumn while Winter rice reappears as Rabi; Manipur files its 2023-24 rice as Summer.
In the internal long form national Kharif rice area rises from 28.56 million hectares in 2022
to 40.73 in 2023, a change of labels rather than of planting; rice summed over all seasons
goes from 48.73 to 47.99 by harvest year (50.48 to 47.82 by agricultural year, a fall we have
not explained). Year 2024 also has no Kharif at all, and both years were still marked
preliminary. Rather than publish a definitional step, the release stops at harvest year 2022;
the 2023 and 2024 rows ship only in the deposit's `supplementary/crop_stats_partial_years.csv`,
as reported and not stabilized. If you extend the record yourself, no
single season sum is continuous everywhere: `Kharif + Autumn + Winter` through 2022 against
`Kharif` from 2023 holds in the eastern states but drops Tamil Nadu's and Kerala's Winter rice
(their 2023-24 Rabi), so compare state by state, or use all seasons summed by agricultural
year.

**Gram (chickpea) and "Other Pulses" are not in the release.** The twelve historical DES crop
families include neither; both arrive only with the 2021-24 workbook, so they could cover at
most 2021–2022, and stage 02b leaves both out (`REFERENCE.md`, "Changes to the data"). India's largest
pulse is therefore absent from the whole record. The workbook's Tur, Moong and Lentil are
merged into the historical Arhar/Tur, Moong (Green Gram) and Masoor series by CPCv2 code and
have no such gap.

**Eight source cells or tables are suspected to be wrong, and are published here unchanged but
flagged.** Odisha's Summer rice area for 2012-13 is inflated roughly 32 times while its
production is not, which puts national rice area about 19% above its neighbouring years.
Maharashtra's 2010-11 Rabi table carries, under the crop name "Small millets", a row in
every district equal to 95--99% of that district's total Rabi area and production (4.48 Mha
and 4.75 million MT for the state against about 0.01 Mha and 10,000 MT in the years around): a total row filed as a crop, which multiplies national small-millets area by seven for that year.
Madhya Pradesh's 2009-10 record — 16.23 Mha across 38 crops — is filed under
`Whole Year` instead of being split by season, so any season-filtered analysis loses that
state for that year; the values are right, their season label is not. Since 2026-12-23 the
Whole Year rule (section 5, "Agricultural years and harvest years") dates the crops the state otherwise files only as Rabi (wheat,
rapeseed and mustard, masoor, linseed, peas and beans, khesari, safflower) at their harvest
year, 2010; its other crops, barley among them, stay at 2009, so a harvest-year series of
those carries their 2010 Rabi harvests at 2009. Rajgarh's 1999-00 Kharif soybean reads 3 ha and
3 MT against more than 200,000 ha in the years around. Four production figures were added on
2026-12-15: Gujarat's 2021-22 cotton (12,560 MT, about 1/100 of its usual crop), Haryana's
2020-21 cotton (310 MT against a state figure of 308,000 MT), Madhya Pradesh's 2021-22 cotton
(lint yield 1.43 MT/ha against 0.22-0.33) and Madhya Pradesh's 2022-23 Kharif rice (13.13 million MT, district yields a median 1.52 times the year before, as if paddy were filed as rice). All are
reproduced as published. The `notes` column names the cells they reach, as
`suspected_defect:<code>`
(`odisha_2013_summer_rice_area`, `mh_2011_rabi_small_millets_total_row`,
`mp_2009_whole_year_filing`, `mp_rajgarh_1999_kharif_soybean`,
`gj_2021_kharif_cotton_production`, `hr_2020_kharif_cotton_production`,
`mp_2021_kharif_cotton_production`, `mp_2022_kharif_rice_production`; the third covers only
the 18 crops the state files seasonally in the neighbouring years, not the ones it always
files as `Whole Year`), and a yield row carries the flag of the area or production it was computed
from. Filter on it (`notes` containing `suspected_defect:`) if you want those cells out; the
paper's national comparison does. The list is closed and short by design
(`pipeline/suspected_defects.csv`, one row per defect with its evidence): it names the defects
large enough to show in a national series, and is not a quality audit of the record. The
double counts and the coconut factor corrected on 2026-12-15 are listed in `REFERENCE.md`
("Changes to the data since the first release").

**The record starts at 1998, not 1997.** The source's 1997 has no Rabi or Summer rows
(those belong to agricultural year 1996-97, which the source does not cover), so since
2026-12-17 it is neither in the release nor a base year; its rows ship, as reported, in the
deposit's `supplementary/crop_stats_partial_years.csv`. The first released year is not
thinner than the rest: 1998 has 46 crops and 505 stable groups with data, against a median of
48 and 514 over 1999–2022.

**About 20% of the record is annual-only.** Some district-crop-years are reported only as
`Whole Year` with no seasonal breakdown, and this is not consistent across districts or
years for the same crop. `Whole Year` is not a clean category of perennial crops; it is a
reporting convention applied unevenly.

**A small number of annual rows are dropped.** Where a district, crop and agricultural year
carries both a `Whole Year` row and seasonal rows, the seasonal rows are kept and the annual
one is discarded: 405 rows, being 203 area values totalling about 163,000 hectares and the
202 matching production values. In 47% of those cases the discarded annual figure and the
seasonal total that replaces it differ by more than 1%, so this is not purely a duplicate
removal. Every dropped row is written to `out/05_model_inputs/dropped_whole_year.csv` with
both values side by side. This is the only place the pipeline removes source observations.

**The source has real reporting gaps.** Jharkhand reports nothing in 2000 or 2001, and in 1999-2000 the Autumn rice rows of Bihar and Jharkhand are missing while every district and every other crop is present: 0.87 Mha of rice for the two states against about 4.4 Mha in the years around. ICRISAT carries 3.05 Mha there, so the two records disagree on rice's 1998-to-1999 change for that reason. Delhi
is missing for 13 of the 26 years — every year up to 2007, and 2021 and 2022. Jammu
and Kashmir's rice series has four missing years (2008, 2013, 2021, 2022). A blank district
on a map is usually missing data, not zero planting, and the gaps are per crop as well as
per state, so a state that looks fully covered in aggregate may still be absent for the
crop you are plotting.

**Rice production is milled rice, not paddy.** It sits about 33.6% below FAOSTAT's figure
for India, which reports paddy. The two are related by a conversion factor of about 0.6656.
Area agrees closely.

**No late-reporting rows.** A late-reporting row was one filed under an individual district
identifier rather than a stable group, because the district reported outside the years the
lineage says it existed. Until 2026-12-15 the release had 424 (142 area, 141 production, 141
yield, from 7 retired district ids in 1998-1999); they came from a matching error, now fixed,
and their values are now in the stable groups that contain those districts (`REFERENCE.md`, "Changes
to the data"). Since 2026-12-16 the release has no `late_reporting` column, and stage 06
refuses to build if any row would come out late.

---

## 7. The notebooks

Fourteen analysis and figure notebooks sit alongside the pipeline in `analysis/` and `figures/`.

```sh
make notebooks
```

regenerates each `.ipynb` from its `.py` twin and then executes it, writing the executed
copies with their figures to `out/executed/`.

Four things to know:

**Figures share one style.** `figures/_plot_config.py` sets the font (Avenir Next; run
`make fonts` once on a Mac to split the system font into faces matplotlib can weight),
the sizes, the colour roles (black = this record, red = name matching, blue = ICRISAT
or FAOSTAT) and the three canvas widths that match the manuscript. Each notebook's
first cell after the imports is "Parameters you may want to change"; lines elsewhere
that are meant to be edited carry an `# EDIT:` tag. `make figures-check` verifies the
rendered widths and writes `out/figures/_contact_sheet/contact_sheet.png`, every paper figure at print
scale on one page.

**The `.py` files are the source; the `.ipynb` files are generated from them.** If you edit
a notebook in Jupyter, your changes are in the `.ipynb`, and the next `make notebooks` will
overwrite them.

**Never run `jupytext --sync` on these files.** It is bidirectional: it takes whichever of
the two files has the more recent modification time as the source. A notebook left open in
Jupyter is almost always newer than its `.py`, so `--sync` silently overwrites the source
with the notebook. This has already caused one real regression here, replacing a shared
constant with a hard-coded value that was also wrong. The Makefile uses one-way generation
(`jupytext --to ipynb`) for this reason.

**Set `MPLBACKEND=Agg` when running any of these outside Jupyter.** Without it,
`analysis/breakpoint_attribution.py` waits forever at `plt.show()` for a window that will
never open, and looks like it has hung. `make notebooks` handles this for you.

Each script also runs on its own, from any directory:

```sh
MPLBACKEND=Agg python figures/data_coverage.py
```

`case_study_amritsar`, `data_coverage`, `chhattisgarh_lineage_network` and `split_overview_map`
need no data root at all. They read only files the pipeline has already
written into `out/`, plus the boundary file that ships in the repository. You still have to
run `make all` first. The remaining figures and the analysis notebooks do need the deposit,
because they read the ICRISAT and FAOSTAT reference tables or the breakpoint model output;
they find it through `.data_root` (section 2), so they run in Jupyter without any export.
Open the `.ipynb` twins with the `stablebound-india` environment's kernel (it registers as
`python3` inside that environment); `make notebooks` regenerates them from the `.py` files
if they are missing.

---

**Turning a line on or off.** Each notebook's parameters cell declares a `LINES`
dict, one `Line` per drawn series (`_plot_config.Line`), and prints the table of
them when run. `LINES['faostat'].show = False` in any cell hides that line in
every panel the notebook draws and drops it from the legend; the y-axis refits
to what remains; `save_figure` prints the hidden names. Change `color`, `lw`,
`ls`, `marker`, `ms`, `alpha` or `zorder` in the same place to restyle. The
analysis is untouched by any of this: only the drawing call reads `LINES`.

**The two comparison notebooks.** `analysis/national_comparison.py` writes
`national_comparison.csv` (one row per crop: offsets, correlations, groups, letters and the
hand-set FAOSTAT year switch), its JSON, the FAOSTAT table body `faostat_table.tex` and the
appendix grids, all in `out/analysis/national_comparison/`; `make paper` runs it, with every
other step, before the macro script. `analysis/icrisat_comparison.py` compares with ICRISAT
district by district and writes `icrisat_table.tex` into `out/analysis/icrisat_comparison/`.
Neither reads the other's output. (Until 2026-11-22 the national notebook read
fig06's district statistic and `figures/fig10_national_table.py` drew the combined
table; fig10 is in `archive/`.)

## 8. Checking that your run is correct

```sh
make fingerprint
```

compares your `out/` against a recorded set of file checksums and named quantities (the
2026-09-04 baseline has 13 checksums and 16 invariants), and tells you if any of them
moved. A clean run prints:

```
OK — bytes identical and every invariant holds.
```

If something moved, it names the quantity and explains what its moving would mean. For
example, `national_rice_area_2023_Mha` should be about 48 million hectares; a value near 61
means the Winter season has been shifted to the wrong year somewhere.

After `make all` rather than `make all-from-raw`, two files report as "not built". That is
expected: the fast path does not rebuild the first two stages. Two geometry checks report
the same way until you run `make check-geometry`.

```sh
make verify
```

runs the fingerprint plus each stage's comparison against reference files. Note what it does
and does not guarantee: the fingerprint can fail the build, but the per-stage comparisons
only print. Those compare against older files that this pipeline deliberately corrects, so
large differences there are expected and are explained in each stage's docstring.

```sh
pytest tests/
```

runs the unit tests (about a hundred, in a few seconds; two modules skip until `make all` has
produced the outputs they check).

---

## 9. When something fails

**`DataRootError: no data root found`** — neither environment variable is set. See section 2.

**`required input not found: <path>`** — the data root is set but does not contain that file.
The message names the logical input, the root it looked under, and the variable to change.
Check you pointed at the deposit directory itself rather than its parent.

**`Usecols do not match columns ... ['Source Year']`** — an intermediate file predates a
change to the pipeline. Run `make clean && make all-from-raw`.

**`REFUSING TO COMPUTE: N unit_id(s) are shared by M features`** — stage 08 found duplicate
identifiers in the boundary file and will not produce a number it cannot attribute. This
should not happen with the current data; if it does, run `make check-geometry` for detail.

**The run appears to hang with no output** — you are probably running a notebook-style script
without `MPLBACKEND=Agg`. See section 7.

**`Invalid projection: EPSG:4326`** — a different PROJ installation is being picked up. The
pipeline calls `ensure_proj()` before importing geopandas to prevent this; if you see it in
your own script, import `ensure_proj` from `pipeline/_paths.py` and call it first.

---

## 10. Where to look next

- `GETTING_STARTED.md` — the companion to this guide: runnable cells that load the
  product and build the usual plots and series, with the joins (state, district names,
  crop code) that the files do not carry themselves.
- `README.md` — the short overview.
- `REFERENCE.md` — what ships where, which script makes each paper figure, the full list of
  known issues, and every change to the data since the first release.
- The module docstring at the top of each `pipeline/` stage — what it reads, what it
  writes, and every place it departs from the source or from an earlier version.
- `UPAG_PORTAL_COMPARISON.md` — how the Ministry's new portal compares with the tables
  this release is built from.
- The `stablebound` package's own documentation, for the boundary-stabilizing method
  itself: <https://github.com/michaelmfoley/stablebound>.
- The paper, for the method and the validation.
