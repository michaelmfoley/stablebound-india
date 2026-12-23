# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: stablebound-india
#     language: python
#     name: python3
# ---

# %% [markdown]
# # The national comparison: this record against FAOSTAT, and the appendix grids
#
# --- Stage B (2026-11-22): this notebook is now the FAOSTAT comparison. The paper's comparison
# with ICRISAT is district by district, in analysis/icrisat_comparison.py; ICRISAT's national
# totals stay here only for the appendix grids, which overlay both references, and for the
# legacy columns analysis/paper_macros.py reads until its national block is rewritten. ---
#
# One notebook computes every number of the paper's FAOSTAT comparison (the
# FAOSTAT table, the groups the text names, the FAOSTAT year label) and draws the
# appendix grids (this record, ICRISAT and FAOSTAT, one panel per crop) and the
# year-tile figure. Nothing about the comparison lives anywhere else: every window,
# floor, threshold, letter and label is in the "Parameters" cell below, and each
# statistic is a short function defined right above the cell that uses it.
#
# ## The year conventions, stated once
#
# **Our record carries the harvest year.** Kharif, Autumn and Winter rows sit at
# the first calendar year of the agricultural year (July–June); Rabi and Summer
# rows sit at the second. So agricultural year 2012-13 puts its Kharif harvest at
# 2012 and its Rabi harvest at 2013. Whole Year rows sit at the first year, except
# those of a crop its state files only as Rabi or Summer, which sit at the second
# and carry the code `whole_year_dated_as_rabi` in `notes` (2026-12-23;
# `pipeline/_whole_year_rule.py`).
#
# **Each reference is compared on the year it documents.** A reference's values
# are never changed; what is chosen is which of our years meets which of its
# labels:
#
# | reference | publishes | how our record is summed to it |
# |---|---|---|
# | ICRISAT | the **agricultural year**, named by its first calendar year (2012 = 2012-13) | Rabi and Summer rows, and the Whole Year rows marked `whole_year_dated_as_rabi`, moved back one year, then summed: exact, because our rows carry the season and the mark |
# | FAOSTAT | one year per crop, which its methodology defines as the year in which most of the **harvest** occurred | summed by our harvest year and joined on the year as published, except for the crops below |
#
# **The Whole Year crops.** The source tables file some crops without a season,
# as "Whole Year", and this record dates most of those rows at the first calendar
# year of the agricultural year: a sowing-year label, not a harvest-year one. For a
# crop the tables file that way throughout (Whole Year share of planted area at
# least `WHOLE_YEAR_SHARE_MIN` over the window: coconut, black pepper, cassava,
# banana, arecanut, cashew, garlic), and for sugarcane, whose harvest is the
# November-to-April crushing season whatever season label a state uses, FAOSTAT's
# documented convention puts the harvest in the following calendar year. Those
# crops' national series are therefore joined to FAOSTAT's **next** label. The
# join is applied per crop to the whole series, never per row: a per-row rule
# would double-count or hollow out a year every time a state switched between
# Whole Year and Kharif filing (measured: sugarcane 2004 +62%, garlic 2014
# +101%). A known limit of the whole-series join (2026-12-23, Michael): a joined
# crop's rows already at their harvest year, its Rabi and Summer rows and the Whole
# Year rows the rule dated at the second year (garlic in Uttar Pradesh and Himachal
# Pradesh), move with the series and meet FAOSTAT one year after their harvest.
# Among the joined crops FAOSTAT carries, garlic and arecanut have the largest such
# share. Joining on the agricultural year instead would put every row at its
# harvest; it is not done, because it rests on FAOSTAT's dating of these crops,
# which has not been checked. Moving only the rule's rows back (tried 2026-12-23)
# split Uttar Pradesh garlic, Whole Year to 2005-06 and Rabi from 2006-07, and
# left FAOSTAT 2007 without it. Mixed-season crops (onion, potato, ginger,
# chillies, tobacco, sweet potato, sesame) are joined as published; their Whole
# Year rows sit one year earlier than a harvest-dated source except where the
# rule dated them at the second year (onion, potato, tobacco, ginger, chillies and
# sweet potato in some states; the rows marked `whole_year_dated_as_rabi`).
#
# **The FAOSTAT year label (hand-set, 2026-11-22; it replaced a fitted label test).**
# After that join, FAOSTAT's label is still one year later than this record's for
# some crops, throughout or from some year on, which no documentation predicts.
# That is shown, not fitted: `FAOSTAT_SWITCH` is a hand-set table (crop -> the
# first year FAOSTAT labels a year later, with the reason), chosen by eye from the
# appendix grids and the year-tile figure (section 10). For those crops the
# year-to-year r is reported twice, with FAOSTAT as published and with FAOSTAT's
# next value moved one year earlier from the switch year; the grids draw both.
# FAOSTAT's values are never changed, and the agree/disagree verdicts use the
# series as published.
#
# ## The suspected defects
#
# The release carries the defect codes in its `notes` column (stage 06b; the closed list is
# `pipeline/suspected_defects.csv`). Every statistic here leaves out the national
# totals those cells enter, by rule rather than by name:
#
# * a **value** defect (Odisha's Summer rice area of 2012-13, about 32 times its
#   true size; Maharashtra's 2010-11 Rabi small-millets total row; and, added
#   2026-12-15, the cotton production of Gujarat 2021-22, Haryana 2020-21 and Madhya
#   Pradesh 2021-22 and Madhya Pradesh's 2022-23 Kharif rice production) excludes that
#   crop's total for the measure and year it touches, on both axes, and the
#   millet sum that meets FAOSTAT's pooled millet item inherits the exclusion;
# * a **season-label** defect (Madhya Pradesh's 2009-10 tables filed as Whole
#   Year, for the crops it files seasonally) leaves the agricultural-year axis
#   alone, because every row still lands in its own agricultural year, and on the
#   harvest-year axis excludes the year and the year after (the displaced Rabi
#   harvests leave it too low) for the crops where the rows it actually moves are
#   at least `SEASON_LABEL_MATERIALITY` of the national total. Only rows that should
#   have been Rabi or Summer move; Kharif rows sit at the same harvest year under
#   either label, so a crop the state files only as Kharif (soybean, maize, pigeon
#   pea, cotton in Madhya Pradesh) keeps its years (2026-11-22). Since 2026-12-23
#   the Whole Year rule dates Madhya Pradesh's Rabi-only crops (wheat among them)
#   at their harvest year already, so their flagged rows no longer move and count
#   for nothing here; the crops it does not re-date (barley) still do.
#
# The excluded years are written to the JSON so the caption can list them.
#
# ## Sections
# 1. Setup
# 2. Parameters
# 3. Our record on both year axes
# 4. The references, as published
# 5. The two statistics
# 6. The FAOSTAT year label: the hand-set switch table
# 7. One row per crop
# 8. The verdicts and the groups the text names
# 9. Outputs: CSV, JSON, the FAOSTAT table body
# 10. The appendix grids and the year tiles
# 11. What can and cannot be said

# %% [markdown]
# ## 1. Setup

# %%
# %matplotlib inline
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, MultipleLocator

# Find the repo without depending on the working directory: `__file__` exists
# when this runs as a script, a notebook cell has none, so fall back to the cwd
# and walk up until the pipeline is found.
try:
    _START = Path(__file__).resolve().parent
except NameError:                                  # notebook: no __file__
    _START = Path.cwd().resolve()
REPO = next(p for p in (_START, *_START.parents)
                  if (p / "pipeline" / "_paths.py").exists())
for sub in ("analysis", "pipeline", "figures"):
    sys.path.insert(0, str(REPO / sub))

import national_cross_validation as X          # noqa: E402  the three file loaders and their crop-name maps
from _paths import record, require, resolve_root  # noqa: E402  where the reference files are
from _window import ANALYSIS_START, ANALYSIS_END  # noqa: E402  the analysis window (1998-2022)
import _plot_config as pc                       # noqa: E402  the shared figure style; importing it applies the style
from _crops import SOURCE_TO_SLUG, comparison_grid_order, display  # noqa: E402  crop names and panel order
import _table_macros as M                      # noqa: E402  the LaTeX cell macros shared with the ICRISAT table

pd.set_option("display.width", 200)
pd.set_option("display.max_rows", 200)

# Inputs. The product is the released tidy file (its `notes` carry the defect codes). The list of
# crops no reference carries is computed below from the two reference keys (2026-12-16; it was
# read from out/cross_validation/summary.json, written only by the district-level CLI archived
# that day, so a clean build silently got an empty list).
# The two reference files are found through pipeline/_paths.py like every other input.
PRODUCT = REPO / "out" / "06_stabilized" / "crop_stats_stabilized.csv"
DEFECT_LIST = REPO / "pipeline" / "suspected_defects.csv"
DATA_ROOT, LAYOUT = resolve_root(os.environ.get("SBI_DATA_ROOT"))
ICRISAT_CSV = require("icrisat_stats", DATA_ROOT, LAYOUT, what="ICRISAT apportioned statistics")
ICRISAT_KEY = require("icrisat_cropkey", DATA_ROOT, LAYOUT, what="ICRISAT crop key")
FAOSTAT_CSV = require("faostat_qcl", DATA_ROOT, LAYOUT, what="FAOSTAT QCL export for India")

# Outputs, all in this script's own folder (until 2026-12-16 they were split across
# out/cross_validation/, out/figures/national_comparison/ and out/).
OUT_DIR = REPO / "out" / "analysis" / "national_comparison"
TABLE_CSV = OUT_DIR / "national_comparison.csv"          # one row per crop, every number and mark
TABLE_JSON = OUT_DIR / "national_comparison.json"        # the scalars the paper's macros quote
TABLE_TEX = OUT_DIR / "faostat_table.tex"                # the FAOSTAT table's body (Stage B; was national_table.tex)
MANIFEST = REPO / "out" / "manifest.json"
OUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"product:  {PRODUCT}")
print(f"ICRISAT:  {ICRISAT_CSV}")
print(f"FAOSTAT:  {FAOSTAT_CSV}")

# %% [markdown]
# ## 2. Parameters
#
# Everything the comparison depends on. Style (font, sizes, widths) comes from
# `figures/_plot_config.py` and is shared with every figure.

# %%
# --- Years ----------------------------------------------------------------------
YEARS = (ANALYSIS_START, ANALYSIS_END)     # the analysis window, 1998-2022 (pipeline/_window.py)
ICRISAT_YEARS = (1998, 2017)               # agricultural years ICRISAT and we share (ICRISAT ends at 2017)
FAOSTAT_YEARS = (1998, 2022)               # harvest years FAOSTAT and we share
EARLY, LATE = (1998, 2010), (2018, 2022)   # the two windows the Supplement's year table reports area offsets in
SECOND_YEAR_SEASONS = ("Rabi", "Summer")   # our seasons harvested in the second calendar year of the agricultural year

# --- The crops joined to FAOSTAT's next label (see the header) ---------------------
WHOLE_YEAR_SHARE_MIN = 0.85                # a crop the tables file as Whole Year at this share of its planted area or more
FAOSTAT_NEXT_LABEL_ALWAYS = {              # crop -> the reason it is joined to the next label whatever its Whole Year share
    "sugarcane": "harvested in the November-to-April crushing season whatever season label a state files it under",
}

# --- Floors and minimum counts ---------------------------------------------------
FLOOR_AREA_HA = 50_000      # a year below this on either side is too small for a percentage comparison
FLOOR_PROD_T = 10_000       # lower than the area floor: a 50 kha crop at 0.3 t/ha (black pepper) is 15 kt
MIN_YEARS_OFFSET = 4        # fewer shared years than this: no offset, no shift test
MIN_CHANGES_R = 4           # fewer year-to-year changes than this: no correlation
SEASON_LABEL_MATERIALITY = 0.05   # a season-label defect excludes a crop's harvest year only where the rows it moves (Rabi/Summer) are this share of it

# --- The FAOSTAT year label (section 6) -------------------------------------------
# Hand-set (2026-11-22): crop -> {"from": first year FAOSTAT labels one year later than this record
# (the first year of the window = throughout), "why": what the grids and tiles show}. Left empty
# until the grids and the year tiles have been looked at; then filled by hand and rerun.   # EDIT
FAOSTAT_SWITCH = {}
TILE_EPS = 0.01             # year tiles: added to the two errors' sum, so tiny changes on both sides read as no evidence

# --- Agreement --------------------------------------------------------------------
AGREE_PCT = 5               # |median area offset| within this: the crop agrees with the reference (the groups)
HEADLINE_R = 0.8            # the headline counts the planted area of crops whose production r reaches this
# The table's colour thresholds are not set here: they live in the paper's preamble
# (analysis/_table_macros.py), so they are changed on Overleaf without a rerun.

# --- Adjusted and convention cells -----------------------------------------------
# Both conversions below are the Ministry of Agriculture's own, from its Table 21, "Conversion
# Factors between Important Primary and Secondary Agricultural Commodities", in Agricultural
# Statistics at a Glance (editions 2013-2020; 2018 edition p. 428; our copies in
# data/ministry_state_estimates/raw/): "Rice (Cleaned) Production: 2/3 of Paddy Production" and
# "Cotton Lint Production: 1/3 of Kapas Production" (kapas = seed cotton).
RICE_MILLING_RATE = 2 / 3       # DES reports milled ("cleaned") rice, FAOSTAT paddy
RICE_MILLING_RATE_TEXT = "2/3"
from _standardize import COCONUT_NUTS_PER_TONNE  # noqa: E402  the record's own nut-to-tonne factor (stage 01)
COCONUT_NUTS_PER_T = COCONUT_NUTS_PER_TONNE    # 1,563 (Coconut Development Board) since 2026-12-15; 5,000 before
# Coconut production is compared as released, at the Board's 1,563 nuts per tonne, against FAOSTAT's
# tonnage as published. FAO defines the coconut item as husked-nut weight (FAO 1994, Definition and
# Classification of Commodities, code 0249). Until 2026-12-17 our count was reconverted at 1,450 nuts
# per tonne, a ratio derived here from the Ministry's tonnage against the Board's counts and stated by
# no source; that made the comparison agree with FAOSTAT by construction, so it was dropped.
# FAOSTAT carries the Ministry's tonnage from 2018 and its series steps up 47% in 2018.
# --- cotton (begin, 2026-11-22) --- FAOSTAT reports seed cotton ("Seed cotton, unginned"); we report lint.
# Area is the same crop's area and is compared as is. Production: our lint is divided by the
# Ministry's lint share of kapas, 1/3 (Table 21 above; FAO's Technical Conversion Factors, India,
# also gives 33%). Until 2026-12-17 the rate was 0.33.
COTTON_FAO_ITEM = "Seed cotton, unginned"
COTTON_LINT_RATE = 1 / 3
COTTON_LINT_RATE_TEXT = "1/3"
# --- cotton (end) ---
FAOSTAT_UNIT_FACTORS = {        # crop -> our production multiplied by this before it meets FAOSTAT (production only)
    "rice": 1 / RICE_MILLING_RATE,                         # milled rice -> paddy
    "cottonlint": 1 / COTTON_LINT_RATE,                    # lint -> seed cotton
}
MILLETS = ["bajra", "ragi", "small_millets"]   # FAOSTAT's single "Millet" item pools these; compared with their sum
MILLET_ROW = "bajra"                            # the table row whose FAOSTAT cells carry the summed comparison
GUR_FACTOR = 10                                 # ICRISAT reports sugarcane production as gur (jaggery), about a tenth of cane
LETTERS = {                                     # (reference, crop, measure) -> letter; the caption spells them out
    ("FAOSTAT", "rice", "prod"): "a",           # milled rice converted to paddy at the Ministry's rate (adjustment: colour kept)
    ("FAOSTAT", "coconut", "prod"): "b",        # nuts converted at the Board's factor in the record; compared as released
    ("FAOSTAT", "bajra", "area"): "c",          # our three millets summed against FAOSTAT's millet item (adjustment: colour kept)
    ("FAOSTAT", "bajra", "prod"): "c",
    ("FAOSTAT", "bajra", "r"): "c",             # the year-to-year r of production is of the summed millets too
    ("FAOSTAT", "cottonlint", "prod"): "d",     # lint converted to seed cotton at the Ministry's 1/3 (adjustment)
}
LETTER_TEXT = {
    "a": f"DES reports milled rice, FAOSTAT paddy; our production is divided by {RICE_MILLING_RATE_TEXT}, the Ministry of "
         "Agriculture's factor (Agricultural Statistics at a Glance, Table 21: cleaned rice is 2/3 of paddy)",
    "b": f"coconut is counted in nuts in the source and converted at {COCONUT_NUTS_PER_T:,} per tonne in the record (the Coconut "
         "Development Board's factor); compared as released against FAOSTAT's tonnage, which is the Ministry's from 2018",
    "c": "FAOSTAT's single millet item pools pearl, finger and small millets; these cells compare our three summed",
    "d": f"FAOSTAT reports seed cotton, we report lint; our lint is divided by {COTTON_LINT_RATE_TEXT}, the Ministry of "
         "Agriculture's factor (Agricultural Statistics at a Glance, Table 21: lint is 1/3 of kapas)",
}

# --- The groups the text names, in table order -----------------------------------
GROUP_ORDER = ["agree_both", "icrisat_not_fao", "fao_not_icrisat", "disagree_both",
               "icrisat_only_agree", "icrisat_only_disagree", "fao_only_agree", "fao_only_disagree", "untestable"]
GROUP_LABEL = {"agree_both": "Agree with both", "icrisat_not_fao": "Agree with ICRISAT, not FAOSTAT",
               "fao_not_icrisat": "Agree with FAOSTAT, not ICRISAT", "disagree_both": "Agree with neither",
               "icrisat_only_agree": "ICRISAT only", "icrisat_only_disagree": "ICRISAT only",
               "fao_only_agree": "FAOSTAT only", "fao_only_disagree": "FAOSTAT only", "untestable": "Not testable"}

# --- The appendix grids and the year tiles (section 10) ----------------------------
GRID_NCOL = 5                                   # panels per row (4 -> 5, Michael 2026-11-23)      # EDIT
GRID_HORTICULTURE = ["potato", "onion", "sweet_potato", "tapioca", "banana", "coconut", "arecanut",   # drawn last in the grids, # EDIT
                     "cashewnut", "dry_chillies", "garlic", "ginger", "black_pepper"]                # in this order
GRID_PANEL_H = 1.15                             # inches per row of panels                          # EDIT
SCALE_BAR = dict(frac=0.10, loc="right strip")  # the grey bar: 10% of our national mean over ICRISAT_YEARS, in an empty strip right of the data
STRIP_YEARS = 4                                 # the empty years added right of the data for the bar
LEGEND_LOC = "outside upper center"             # one legend above the grid
DAGGER = "†"                               # panel-title mark: a crop in FAOSTAT_SWITCH, from the year after the mark
C_MOVED = "#E69F00"                        # amber (Okabe-Ito): FAOSTAT moved one year earlier from the switch year
LINES = {                                       # one switch per drawn series: LINES['faostat_moved'].show = False hides it everywhere
    "ours":            pc.Line("this record", color=pc.C_OURS, lw=pc.LINE_OURS, zorder=5),
    "excluded":        pc.Line("left out (suspected defect)", color=pc.C_OURS, marker="o",
                               ms=pc.MARKER_REF, lw=0, zorder=6,
                               extra={"markerfacecolor": "white", "markeredgewidth": 0.8}),
    "icrisat":         pc.Line("ICRISAT (agricultural year, at its larger season)", color=pc.C_REF, marker="o",
                               ms=pc.MARKER_REF - 0.5, lw=pc.LINE_REF, zorder=4),
    "faostat":         pc.Line("FAOSTAT, as compared", color=pc.C_REF2, marker="s", ms=pc.MARKER_REF - 0.5,
                               lw=pc.LINE_REF, zorder=3),
    "faostat_moved":   pc.Line("FAOSTAT moved one year earlier († crops)", color=C_MOVED,
                               ls=(0, (2, 1.2)), lw=pc.LINE_REF + 0.4, zorder=7),   # above ours: where it fits, it shows on the black line
    "scale":           pc.Line(None, color=pc.C_SEAM),                                   # the 10% bar; frac/loc in SCALE_BAR
}
pc.lines_table(LINES)

# %% [markdown]
# ## 3. Our record on both year axes
#
# The release carries one row per (stable polygon, harvest year, season, crop,
# indicator). Summed nationally by its own year it is the harvest-year series;
# summed with Rabi and Summer moved back one year it is the agricultural-year
# series. Both are built here, in the open, and shown side by side for wheat.
# Alongside each total the flags travel: whether a suspected value defect entered
# the sum, and what share of it the season-label rows are.

# %%
DEFECT_CLASS = pd.read_csv(DEFECT_LIST, dtype=str).set_index("code")["class"]
product = pd.read_csv(PRODUCT, usecols=["stable_id", "year", "season", "variable", "value", "notes"], low_memory=False)
# The release's `notes` column (was `suspected_defect` until 2026-12-16): keep the bare defect codes.
product["suspected_defect"] = product["notes"].fillna("").astype(str).map(
    lambda v: ";".join(c.removeprefix("suspected_defect:") for c in v.split(";") if c.startswith("suspected_defect:")))
parts = product["variable"].str.extract(r"^(?P<crop>.+)_(?P<measure>area_ha|production_mt)$")
product["crop"] = parts["crop"]
product["measure"] = parts["measure"].map({"area_ha": "area", "production_mt": "prod"})
product = product[product["measure"].notna()]                      # yield rows are not summable
product["harvest_year"] = product["year"].astype(int)
# A Whole Year row stage 02 dated at the second year carries this code (2026-12-23,
# pipeline/_whole_year_rule.py): it is a Rabi/Summer harvest and goes back a year to its
# agricultural year like one.
from _whole_year_rule import MARKER as DATED_AS_RABI_CODE   # noqa: E402
DATED_AS_RABI = product["notes"].fillna("").astype(str).str.split(";").map(lambda c: DATED_AS_RABI_CODE in c)
product["agricultural_year"] = (product["harvest_year"]
                                - (product["season"].isin(SECOND_YEAR_SEASONS) | DATED_AS_RABI).astype(int))
codes = product["suspected_defect"].fillna("").astype(str)
product["value_defect"] = codes.map(lambda c: any(DEFECT_CLASS.get(k) == "value" for k in c.split(";") if k))
product["label_defect"] = codes.map(lambda c: any(DEFECT_CLASS.get(k) == "season_label" for k in c.split(";") if k))

# --- season-label materiality by what moves (begin) --- why: a season-label defect displaces only
# the rows that should have been Rabi or Summer; Kharif rows sit at the same harvest year whether
# labelled Kharif or Whole Year. Madhya Pradesh's 2009-10 filing therefore leaves soybean, maize,
# pigeon pea and cotton totals intact (the state files them only as Kharif in the years around)
# and moves its Rabi crops. The materiality test counts only the share that moves: the flagged
# value times the Rabi+Summer share of the same stable groups, crop and measure in the
# agricultural years either side (decision 2026-11-22). The release's flag itself is unchanged.
_flagged = product[product["label_defect"]]
MOVING_SHARE = {}
for (crop, measure), g in _flagged.groupby(["crop", "measure"]):
    around = {y + d for y in set(g["agricultural_year"]) for d in (-1, 1)}
    nb = product[(product["crop"] == crop) & (product["measure"] == measure)
                 & product["stable_id"].isin(set(g["stable_id"])) & product["agricultural_year"].isin(around)]
    total = nb["value"].sum()
    MOVING_SHARE[(crop, measure)] = float(nb.loc[nb["season"].isin(SECOND_YEAR_SEASONS), "value"].sum() / total) if total > 0 else 1.0
_share = pd.Series([MOVING_SHARE.get(k, 1.0) for k in zip(product["crop"], product["measure"])], index=product.index)
product["label_moving_value"] = product["value"].where(product["label_defect"], 0.0) * _share
product.loc[DATED_AS_RABI, "label_moving_value"] = 0.0   # already at its harvest year (2026-12-23): nothing left to move
print("season-label rows: share that moves (Rabi+Summer share of the flagged groups in the years around):",
      {f"{c} {m}": round(v, 2) for (c, m), v in sorted(MOVING_SHARE.items()) if m == "area"})
# --- season-label materiality by what moves (end) ---
print(f"suspected defects in the release: {product.loc[product['suspected_defect'] != '', 'suspected_defect'].value_counts().to_dict()}")


def totals_on(year_column, mask):
    """National totals by (crop, year, measure) on one year axis, with two companions:
    whether a value defect entered each total, and the share of it filed under a
    season-label defect."""
    rows = product[mask]
    keys = ["crop", year_column, "measure"]
    total = rows.groupby(keys)["value"].sum(min_count=1).unstack("measure")
    flagged = rows.groupby(keys)["value_defect"].any().unstack("measure").fillna(False)
    labelled = (rows.assign(_lv=rows["label_moving_value"])   # only the share that moves (see above)
                    .groupby(keys)["_lv"].sum().unstack("measure"))
    label_share = (labelled / total).fillna(0.0)
    for frame in (total, flagged, label_share):
        frame.index.names = ["crop", "year"]
    return total, flagged, label_share


# Harvest-year totals: the product's own year, within the analysis window.
in_window = product["harvest_year"].between(*YEARS)
ours_harvest, flagged_harvest, label_share_harvest = totals_on("harvest_year", in_window)
# Agricultural-year totals. The last agricultural year needs the next harvest
# year's Rabi rows, which the product does not carry, so it stops one year early.
complete = product["agricultural_year"].between(YEARS[0], YEARS[1] - 1)
ours_agricultural, flagged_agricultural, _ = totals_on("agricultural_year", complete)

# The crops joined to FAOSTAT's next label: filed as Whole Year at WHOLE_YEAR_SHARE_MIN
# of their planted area or more over the window, plus the named exceptions.
area_rows = product[in_window & (product["measure"] == "area")]
whole_year_share = (area_rows[area_rows["season"] == "Whole Year"].groupby("crop")["value"].sum()
                    .reindex(area_rows["crop"].unique()).fillna(0.0) / area_rows.groupby("crop")["value"].sum())
faostat_next_label_reason = {crop: f"filed as Whole Year for {share:.0%} of its planted area"
                             for crop, share in whole_year_share.items() if share >= WHOLE_YEAR_SHARE_MIN}
faostat_next_label_reason.update(FAOSTAT_NEXT_LABEL_ALWAYS)
faostat_next_label_crops = sorted(faostat_next_label_reason)


def our_series(crop, axis, measure):
    """Our national series for one crop on one axis, indexed by year; empty if the
    product has no such crop. 'harvest' and 'agricultural' are the two sums above;
    'faostat' is the harvest-year series, moved one year later for the crops joined
    to FAOSTAT's next label. `measure` 'yield' is production over area (t/ha)."""
    if axis == "faostat":
        series = our_series(crop, "harvest", measure)
        if crop in faostat_next_label_crops and len(series):
            series = series.copy()
            series.index = series.index + 1
        return series
    if measure == "yield":                                          # national yield: total production over total area
        return (our_series(crop, axis, "prod") / our_series(crop, axis, "area")).dropna()
    totals = ours_harvest if axis == "harvest" else ours_agricultural
    if crop not in totals.index.get_level_values("crop"):
        return pd.Series(dtype=float)
    return totals.loc[crop][measure].dropna()


def excluded_years(crop, axis, measure, pooled=True):
    """The years a crop's statistics leave out on one axis, from the suspected-defect
    flags: a value defect excludes the year it entered; a season-label defect, on the
    FAOSTAT axis only, excludes the year and the next where the flagged rows are
    SEASON_LABEL_MATERIALITY of the total. The millet row's FAOSTAT years pool the
    three millets (pooled=False: the crop's own flags only, for a panel that draws bajra alone);
    a crop joined to the next label moves its years with it."""
    if measure == "yield":                                          # a yield inherits its area's and production's
        return excluded_years(crop, axis, "area", pooled) | excluded_years(crop, axis, "prod", pooled)
    members = MILLETS if (axis == "faostat" and crop == MILLET_ROW and pooled) else [crop]
    flagged = flagged_agricultural if axis == "agricultural" else flagged_harvest
    years = set()
    for member in members:
        if member in flagged.index.get_level_values("crop"):
            hit = flagged.loc[member][measure]
            years |= set(int(y) for y in hit[hit.astype(bool)].index)
        if axis == "faostat" and member in label_share_harvest.index.get_level_values("crop"):
            share = label_share_harvest.loc[member][measure]
            for year in share[share >= SEASON_LABEL_MATERIALITY].index:
                years |= {int(year), int(year) + 1}
    if axis == "faostat" and crop in faostat_next_label_crops:
        years = {year + 1 for year in years}
    return years


print(f"\n{ours_harvest.index.get_level_values('crop').nunique()} crops; harvest years "
      f"{ours_harvest.index.get_level_values('year').min()}-{ours_harvest.index.get_level_values('year').max()}, "
      f"agricultural years {ours_agricultural.index.get_level_values('year').min()}-"
      f"{ours_agricultural.index.get_level_values('year').max()}")
print("\nWheat area (Mha), the two axes side by side. Wheat is a Rabi crop, so the harvest-year "
      "series is the agricultural-year series one year later; Madhya Pradesh's 2009-10 'Whole Year' "
      "filing is dated at its harvest year, 2010, by the Whole Year rule (2026-12-23):")
print(pd.DataFrame({"harvest year": our_series("wheat", "harvest", "area"),
                    "agricultural year": our_series("wheat", "agricultural", "area")}).loc[2007:2012].div(1e6).round(2))
print("\nCrops joined to FAOSTAT's next label, and why:")
for crop in faostat_next_label_crops:
    print(f"  {crop:14s} {faostat_next_label_reason[crop]}")
print("\nWhole Year share of planted area for the mixed-season crops left as published (>= 30%):")
print(whole_year_share[(whole_year_share >= 0.30) & (whole_year_share < WHOLE_YEAR_SHARE_MIN)]
      .sort_values(ascending=False).round(2).to_string())
print("\nYears the flags exclude, per crop and axis (value defects; season-label defects on the FAOSTAT axis):")
for crop in sorted(set(flagged_harvest.index.get_level_values("crop"))):
    parts_ = [f"{axis} {measure}: {sorted(ys)}" for axis in ("agricultural", "faostat") for measure in ("area", "prod")
              if (ys := excluded_years(crop, axis, measure))]
    if parts_:
        print(f"  {crop:14s} " + "; ".join(parts_))

# %% [markdown]
# ## 4. The references, as published
#
# ICRISAT's national totals by agricultural year, FAOSTAT's by its own label. The
# loaders in `analysis/national_cross_validation.py` read the files and map their
# crop names to ours; the maps are printed so nothing is hidden. Two adjustments
# are made here and nowhere else: ICRISAT's sugarcane production (gur) is
# multiplied by `GUR_FACTOR`, and FAOSTAT's millet item is set against our three
# millets summed (in `our_series_for`, below).

# %%
# --- ICRISAT: agricultural year, crops mapped through the shipped crop key ----------
icrisat_raw, icrisat_names = X.load_icrisat(ICRISAT_CSV, ICRISAT_KEY)
icrisat_raw = icrisat_raw[~icrisat_raw["crop"].str.startswith("__group__")]   # group totals belong to the district-level CLI
icrisat_raw = icrisat_raw.assign(crop=icrisat_raw["crop"].map(SOURCE_TO_SLUG)).dropna(subset=["crop"])
icrisat = icrisat_raw.set_index(["crop", "ag"]).sort_index()[["area", "prod"]]
icrisat.index.names = ["crop", "year"]
print("ICRISAT columns used, our crop -> ICRISAT column stem:")
print(pd.Series({SOURCE_TO_SLUG.get(ours, ours): stem for ours, stem in icrisat_names.items()}).sort_index().to_string())

# ICRISAT's sugarcane is gur, roughly a tenth of cane. The yearly cane-to-gur
# ratio our record implies is printed, then the factor is applied.
gur_ratio = (our_series("sugarcane", "agricultural", "prod") / icrisat.loc["sugarcane"]["prod"]).dropna()
gur_ratio = gur_ratio[gur_ratio.index.to_series().between(*ICRISAT_YEARS)]
print(f"\nour sugarcane / ICRISAT sugarcane, {ICRISAT_YEARS[0]}-{ICRISAT_YEARS[1]}: "
      f"{gur_ratio.min():.1f} to {gur_ratio.max():.1f}, median {gur_ratio.median():.1f}; "
      f"ICRISAT's production is compared multiplied by {GUR_FACTOR}")
icrisat.loc[("sugarcane", slice(None)), "prod"] *= GUR_FACTOR

# --- FAOSTAT: the year as published, taken as the harvest year FAOSTAT says it is --
faostat_raw = X.load_faostat(FAOSTAT_CSV)
faostat_raw = faostat_raw.rename(columns={"ag": "year"})     # the loader names the column `ag`; it is FAOSTAT's published year
# --- cotton (begin) --- the loader's crop key leaves seed cotton out; it is read here, area and production as published.
_fao_all = pd.read_csv(FAOSTAT_CSV, encoding="utf-8-sig", low_memory=False)
_cotton = _fao_all[(_fao_all["Item"] == COTTON_FAO_ITEM) & _fao_all["Element"].isin(["Area harvested", "Production"])]
_cotton = (_cotton.assign(Value=pd.to_numeric(_cotton["Value"], errors="coerce"))
                  .pivot_table(index="Year", columns="Element", values="Value", aggfunc="first").reset_index()
                  .rename(columns={"Area harvested": "area", "Production": "prod", "Year": "year"}).assign(crop="Cotton(lint)"))
faostat_raw = pd.concat([faostat_raw, _cotton[["crop", "year", "area", "prod"]]], ignore_index=True)
# --- cotton (end) ---
faostat_raw = faostat_raw.assign(crop=faostat_raw["crop"].map(SOURCE_TO_SLUG)).dropna(subset=["crop"])
faostat = faostat_raw.set_index(["crop", "year"]).sort_index()[["area", "prod"]]
print("\nFAOSTAT items used, FAOSTAT item -> our crop:")
print(pd.Series({item: SOURCE_TO_SLUG.get(ours, ours) for item, ours in X.FAOSTAT_CROPKEY.items()}).to_string())
print(f"\n(cotton: FAOSTAT's seed cotton is compared with our lint divided by {COTTON_LINT_RATE_TEXT}, the Ministry's lint share of kapas; area as is)")


def reference_series(reference, crop, measure):
    """A reference's national series for one crop, indexed by its own year; empty if it has none."""
    table = icrisat if reference == "ICRISAT" else faostat
    if crop not in table.index.get_level_values("crop"):
        return pd.Series(dtype=float)
    if measure == "yield":                                          # from its own totals, so the join is the same
        return (table.loc[crop]["prod"] / table.loc[crop]["area"]).dropna()
    return table.loc[crop][measure].dropna()


def our_series_for(reference, crop, measure):
    """Our series on the reference's axis: agricultural year for ICRISAT; for FAOSTAT
    the harvest year, moved one label later for the crops joined to the next label.
    FAOSTAT's millet item is met with our three millets summed; rice and cotton
    production are converted to FAOSTAT's units (FAOSTAT_UNIT_FACTORS)."""
    axis = "agricultural" if reference == "ICRISAT" else "faostat"
    if measure == "yield":
        return (our_series_for(reference, crop, "prod") / our_series_for(reference, crop, "area")).dropna()
    if reference == "FAOSTAT" and crop == MILLET_ROW:
        return pd.concat([our_series(m, axis, measure) for m in MILLETS], axis=1).sum(axis=1, min_count=1)
    series = our_series(crop, axis, measure)
    if reference == "FAOSTAT" and measure == "prod" and crop in FAOSTAT_UNIT_FACTORS:
        series = series * FAOSTAT_UNIT_FACTORS[crop]                # rice to paddy, lint to seed cotton
    return series


def axis_of(reference):
    return "agricultural" if reference == "ICRISAT" else "faostat"


icrisat_crops = sorted(set(icrisat.index.get_level_values("crop")) & set(ours_harvest.index.get_level_values("crop")))
faostat_crops = sorted(set(faostat.index.get_level_values("crop")) & set(ours_harvest.index.get_level_values("crop")))
print(f"\n{len(icrisat_crops)} crops shared with ICRISAT, {len(faostat_crops)} with FAOSTAT")
print(f"of the crops joined to FAOSTAT's next label, FAOSTAT carries: "
      f"{sorted(set(faostat_next_label_crops) & set(faostat_crops))}")

# %% [markdown]
# ## 5. The two statistics
#
# * **median offset**: the median over the shared years of $100\,(\text{ours}/\text{reference} - 1)$,
#   negative when our total is below the reference, of area and of production;
# * **year-to-year $r$**: the Pearson correlation between the year-to-year changes of
#   $\log$ ours and $\log$ reference over consecutive shared years, of **production**,
#   which carries the weather-driven variation both records should share (area moves
#   little from year to year for the large crops). Near 1 the two records rise and
#   fall together whatever their levels; a constant offset or a shared trend does not
#   affect it; a one-year misalignment destroys it. It is computed for area too.
#
# (The district-level r against ICRISAT that used to be read from fig06 is gone:
# the district comparison is analysis/icrisat_comparison.py.)
#
# Every statistic leaves out the years `excluded_years` names for the crop, axis and
# measure (the suspected defects); the shared-years frame drops them first.

# %%
def shared_years(ours, ref, years, floor, skip_years=()):
    """The years both series carry inside `years`, both above `floor` and not in
    `skip_years`, as a sorted two-column frame."""
    both = pd.DataFrame({"ours": ours, "ref": ref}).dropna()
    keep = (both.index.to_series().between(*years) & (both["ours"] > floor) & (both["ref"] > floor)
            & ~both.index.isin(list(skip_years)))
    return both[keep].sort_index()


def median_offset(ours, ref, years, floor, skip_years=()):
    """Median % offset of ours from the reference over the shared years; NaN below MIN_YEARS_OFFSET."""
    both = shared_years(ours, ref, years, floor, skip_years)
    if len(both) < MIN_YEARS_OFFSET:
        return np.nan
    return round(float((100 * (both["ours"] / both["ref"] - 1)).median()), 1)


def year_to_year_changes(both, skip_years=()):
    """Changes of log values between consecutive years of a shared_years frame,
    indexed by the later year; a change touching a year in `skip_years` is left out."""
    consecutive = both.index.to_series().diff().eq(1)
    changes = np.log(both).diff()[consecutive.values].dropna()
    touched = [y for y in changes.index if y in skip_years or (y - 1) in skip_years]
    return changes.drop(index=touched)


def year_to_year_r(ours, ref, years, floor, skip_years=()):
    """Pearson r of the year-to-year changes of log ours and log reference; NaN below MIN_CHANGES_R."""
    changes = year_to_year_changes(shared_years(ours, ref, years, floor, skip_years), skip_years)
    if len(changes) < MIN_CHANGES_R or changes["ours"].std() == 0 or changes["ref"].std() == 0:
        return np.nan
    return round(float(changes["ours"].corr(changes["ref"])), 2)


# A worked example: wheat against FAOSTAT, on the harvest year as published.
wheat, wheat_fao = our_series_for("FAOSTAT", "wheat", "prod"), reference_series("FAOSTAT", "wheat", "prod")
wheat_skip = excluded_years("wheat", "faostat", "prod")
print(f"wheat vs FAOSTAT, production, {FAOSTAT_YEARS[0]}-{FAOSTAT_YEARS[1]}: median offset "
      f"{median_offset(wheat, wheat_fao, FAOSTAT_YEARS, FLOOR_PROD_T, wheat_skip):+.1f}%; year-to-year r "
      f"{year_to_year_r(wheat, wheat_fao, FAOSTAT_YEARS, FLOOR_PROD_T):.2f} with every year, "
      f"{year_to_year_r(wheat, wheat_fao, FAOSTAT_YEARS, FLOOR_PROD_T, wheat_skip):.2f} "
      f"leaving out {sorted(wheat_skip)} (the years a suspected defect excludes)")

# %% [markdown]
# ## 6. The FAOSTAT year label: the hand-set switch table
#
# For a crop in `FAOSTAT_SWITCH`, FAOSTAT is *composed*: as published before the
# switch year T, and with its value for Y+1 placed at Y from T on (T equal to the
# first year of the window means throughout). The year-to-year r of production
# and of area is then computed again against the composed series. The table and
# the CSV carry both; the verdicts use the published series. The switch years are
# chosen by eye from the grids and the year tiles (section 10), not fitted; each
# carries its reason in the table above. (This replaced the fitted label test,
# with its least-squares change year and bootstrap, on 2026-11-22.)

# %%
def one_year_earlier(ref):
    """FAOSTAT's value for Y+1 placed at Y: the series as it would read with its label moved one year earlier."""
    moved = ref.copy()
    moved.index = moved.index - 1
    return moved


def composed(ref, change_year):
    """FAOSTAT as published before `change_year`, moved one year earlier from it on; None: as published."""
    if change_year is None:
        return ref
    moved = one_year_earlier(ref)
    return pd.concat([ref[ref.index < change_year], moved[moved.index >= change_year]]).sort_index()


def switch_year(crop):
    """The hand-set first year FAOSTAT labels one year later than this record, or None."""
    entry = FAOSTAT_SWITCH.get(crop)
    return None if entry is None else int(entry["from"])


print("FAOSTAT_SWITCH:", FAOSTAT_SWITCH or "empty (the grids and tiles are drawn first; then the table is filled by hand)")


# %% [markdown]
# ## 7. One row per crop
#
# The loop below is the whole comparison. Every column of the CSV is assigned
# here by name, so a column can be traced back to one line.

# %%
def letter(reference, crop, measure):
    return LETTERS.get((reference, crop, measure), "")


rows = []
for crop in sorted(set(icrisat_crops) | set(faostat_crops)):
    row = {"crop": crop, "name": display(crop)}

    # --- ICRISAT's national totals, agricultural year. Kept for the appendix grids, the gur
    # check and the legacy macros of analysis/paper_macros.py; the paper's comparison with
    # ICRISAT is district by district (analysis/icrisat_comparison.py). ---------------------
    ours_area, ref_area = our_series_for("ICRISAT", crop, "area"), reference_series("ICRISAT", crop, "area")
    ours_prod, ref_prod = our_series_for("ICRISAT", crop, "prod"), reference_series("ICRISAT", crop, "prod")
    skip_area, skip_prod = excluded_years(crop, "agricultural", "area"), excluded_years(crop, "agricultural", "prod")
    row["icrisat_n_years"] = len(shared_years(ours_area, ref_area, ICRISAT_YEARS, FLOOR_AREA_HA, skip_area))
    row["icrisat_n_years_prod"] = len(shared_years(ours_prod, ref_prod, ICRISAT_YEARS, FLOOR_PROD_T, skip_prod))
    row["icrisat_area_offset_pct"] = median_offset(ours_area, ref_area, ICRISAT_YEARS, FLOOR_AREA_HA, skip_area)
    row["icrisat_prod_offset_pct"] = median_offset(ours_prod, ref_prod, ICRISAT_YEARS, FLOOR_PROD_T, skip_prod)
    row["icrisat_r"] = year_to_year_r(ours_prod, ref_prod, ICRISAT_YEARS, FLOOR_PROD_T, skip_prod)
    row["icrisat_r_area"] = year_to_year_r(ours_area, ref_area, ICRISAT_YEARS, FLOOR_AREA_HA, skip_area)

    # --- FAOSTAT, on the year it documents ------------------------------------------
    ours_area, ref_area = our_series_for("FAOSTAT", crop, "area"), reference_series("FAOSTAT", crop, "area")
    ours_prod, ref_prod = our_series_for("FAOSTAT", crop, "prod"), reference_series("FAOSTAT", crop, "prod")
    skip_area, skip_prod = excluded_years(crop, "faostat", "area"), excluded_years(crop, "faostat", "prod")
    row["faostat_n_years"] = len(shared_years(ours_area, ref_area, FAOSTAT_YEARS, FLOOR_AREA_HA, skip_area))
    row["faostat_n_years_prod"] = len(shared_years(ours_prod, ref_prod, FAOSTAT_YEARS, FLOOR_PROD_T, skip_prod))
    row["faostat_area_offset_pct"] = median_offset(ours_area, ref_area, FAOSTAT_YEARS, FLOOR_AREA_HA, skip_area)
    row["faostat_area_offset_pct_early"] = median_offset(ours_area, ref_area, EARLY, FLOOR_AREA_HA, skip_area)
    row["faostat_area_offset_pct_late"] = median_offset(ours_area, ref_area, LATE, FLOOR_AREA_HA, skip_area)
    row["faostat_prod_offset_pct"] = median_offset(ours_prod, ref_prod, FAOSTAT_YEARS, FLOOR_PROD_T, skip_prod)
    row["faostat_r"] = year_to_year_r(ours_prod, ref_prod, FAOSTAT_YEARS, FLOOR_PROD_T, skip_prod)
    row["faostat_r_area"] = year_to_year_r(ours_area, ref_area, FAOSTAT_YEARS, FLOOR_AREA_HA, skip_area)
    T = switch_year(crop) if crop in faostat_crops else None
    row["faostat_switch_year"] = T
    row["faostat_r_corrected"] = (year_to_year_r(ours_prod, composed(ref_prod, T), FAOSTAT_YEARS, FLOOR_PROD_T, skip_prod)
                                  if T is not None else np.nan)
    row["faostat_r_area_corrected"] = (year_to_year_r(ours_area, composed(ref_area, T), FAOSTAT_YEARS, FLOOR_AREA_HA, skip_area)
                                       if T is not None else np.nan)
    # --- yield (begin, 2026-11-22) --- national production over national area on both sides, in the
    # years where both area and production are compared (floors and flags as theirs), for the headline.
    yield_years = sorted(set(shared_years(ours_area, ref_area, FAOSTAT_YEARS, FLOOR_AREA_HA, skip_area).index)
                         & set(shared_years(ours_prod, ref_prod, FAOSTAT_YEARS, FLOOR_PROD_T, skip_prod).index))
    def _yield(prod, area):
        return (prod / area).reindex(yield_years).dropna()
    ours_yield, ref_yield = _yield(ours_prod, ours_area), _yield(ref_prod, ref_area)
    row["faostat_yield_offset_pct"] = median_offset(ours_yield, ref_yield, FAOSTAT_YEARS, 0)
    row["faostat_r_yield"] = year_to_year_r(ours_yield, ref_yield, FAOSTAT_YEARS, 0)
    row["faostat_r_yield_corrected"] = (year_to_year_r(ours_yield, _yield(composed(ref_prod, T), composed(ref_area, T)), FAOSTAT_YEARS, 0)
                                        if T is not None else np.nan)
    # --- yield (end) ---
    row["faostat_next_label_join"] = crop in faostat_next_label_crops
    row["faostat_area_letter"] = letter("FAOSTAT", crop, "area")
    row["faostat_prod_letter"] = letter("FAOSTAT", crop, "prod")
    row["faostat_r_letter"] = letter("FAOSTAT", crop, "r")

    # --- The years the flags left out, for the record ------------------------------
    row["excluded_years"] = "; ".join(
        f"{axis} {measure} {sorted(ys)}" for axis in ("agricultural", "faostat") for measure in ("area", "prod")
        if (ys := excluded_years(crop, axis, measure)))
    rows.append(row)

table = pd.DataFrame(rows)
# Blank the FAOSTAT columns of crops FAOSTAT does not carry, and vice versa, so a
# dash in the table means "no series" and never "no shared years".
no_fao = ~table["crop"].isin(faostat_crops)
table.loc[no_fao, "faostat_next_label_join"] = False
table.loc[no_fao, ["faostat_n_years", "faostat_n_years_prod"]] = 0
table.loc[~table["crop"].isin(icrisat_crops), ["icrisat_n_years", "icrisat_n_years_prod"]] = 0
print(table[["name", "faostat_area_offset_pct", "faostat_prod_offset_pct", "faostat_r_area", "faostat_r",
             "faostat_switch_year", "faostat_r_corrected", "faostat_next_label_join"]].to_string(index=False))

# %% [markdown]
# ## 8. The verdicts and the groups the text names
#
# A crop *agrees* with FAOSTAT when the median offset of its national planted area
# is within `AGREE_PCT` over the shared years, on the series as published. Area
# decides, not production, because two production offsets are unit conventions
# (letters a, b). A crop FAOSTAT carries but with too few shared years is "not
# testable" (gram: our tables carry it only from 2021). Crops no reference carries
# are listed from the district-level cross-validation's summary.
#
# The older groups that pair ICRISAT's national totals with FAOSTAT's (agree with
# both, and so on) are kept, unchanged, for analysis/paper_macros.py until its
# national block is rewritten.

# %%
table["agrees_icrisat"] = table["icrisat_area_offset_pct"].abs().le(AGREE_PCT).where(table["icrisat_area_offset_pct"].notna())
table["agrees_faostat"] = table["faostat_area_offset_pct"].abs().le(AGREE_PCT).where(table["faostat_area_offset_pct"].notna())

# Each crop's share of the record's planted area over the window: the row order within a group.
area_share = product[in_window & (product["measure"] == "area")].groupby("crop")["value"].sum()
table["area_share_pct"] = table["crop"].map(100 * area_share / area_share.sum()).fillna(0).round(1)


def group_of(row):
    icr, fao = row["agrees_icrisat"], row["agrees_faostat"]
    if pd.isna(icr) and pd.isna(fao):
        return "untestable"
    if pd.isna(fao):
        return "icrisat_only_agree" if icr else "icrisat_only_disagree"
    if pd.isna(icr):
        return "fao_only_agree" if fao else "fao_only_disagree"
    return {(True, True): "agree_both", (True, False): "icrisat_not_fao",
            (False, True): "fao_not_icrisat", (False, False): "disagree_both"}[(bool(icr), bool(fao))]


table["group"] = table.apply(group_of, axis=1)
rank = {g: i for i, g in enumerate(GROUP_ORDER)}
table = (table.assign(_rank=table["group"].map(rank))
              .sort_values(["_rank", "area_share_pct"], ascending=[True, False])
              .drop(columns="_rank").reset_index(drop=True))

all_product_crops = set(ours_harvest.index.get_level_values("crop"))
# --- crops no reference carries, computed here (begin, 2026-12-16) --- the archived CLI's rule:
# our crops minus those the ICRISAT key maps, FAOSTAT's crop key names, and ICRISAT's grouped crops.
# The millets are compared with FAOSTAT as one pooled row, so none of them is "without a reference" (2026-11-22).
_referenced = {SOURCE_TO_SLUG.get(c, c) for c in
               set(icrisat_names) | set(X.FAOSTAT_CROPKEY.values())
               | {m for members in X.ICRISAT_GROUPS.values() for m in members}}
unvalidated = sorted(all_product_crops - _referenced - set(MILLETS), key=display)
unvalidated_names = [display(c) for c in unvalidated]
# --- crops no reference carries (end) ---
# Crops in the product that neither list covers: FAOSTAT carries them only inside a pooled
# item (dry beans, dry peas, other pulses), so no one-to-one comparison is possible.
not_compared = sorted(all_product_crops - set(table["crop"]) - set(unvalidated) - set(MILLETS))
not_compared_names = [display(c) for c in not_compared]
groups = {g: table.loc[table["group"] == g, "name"].tolist() for g in GROUP_ORDER}
# The hand-set switch crops, under the old group names 07 reads (FaoLabelShifted ...).
switched = table["faostat_switch_year"].notna()
groups["fao_label_later"] = table.loc[switched, "name"].tolist()
groups["fao_label_later_throughout"] = table.loc[switched & table["faostat_switch_year"].eq(FAOSTAT_YEARS[0]), "name"].tolist()
groups["fao_label_later_recent"] = table.loc[switched & table["faostat_switch_year"].gt(FAOSTAT_YEARS[0]), "name"].tolist()


# The FAOSTAT verdict, the one the paper's FAOSTAT section uses.
def verdict(row):
    if row["crop"] not in faostat_crops:
        return "no_faostat"
    if pd.isna(row["agrees_faostat"]):
        return "untestable"
    return "agree" if row["agrees_faostat"] else "disagree"


table["faostat_verdict"] = table.apply(verdict, axis=1)

# --- one millet row (begin) --- why: FAOSTAT has one millet item, so the FAOSTAT comparison reports our
# three millets summed as a single row, named as such and weighted by their summed planted area; ragi
# and small millets are not counted again (decision 2026-11-22). ICRISAT's columns keep bajra alone.
MILLET_NAME = "Millets (pearl, finger, small; summed)"
table["faostat_name"] = table["name"]
table["faostat_area_share_pct"] = table["area_share_pct"]
is_millet_row = table["crop"] == MILLET_ROW
table.loc[is_millet_row, "faostat_name"] = MILLET_NAME
table.loc[is_millet_row, "faostat_area_share_pct"] = round(float(100 * area_share.reindex(MILLETS).fillna(0).sum() / area_share.sum()), 1)
table.loc[table["crop"].isin(set(MILLETS) - {MILLET_ROW}), "faostat_verdict"] = "pooled"
print("millet row:", table.loc[is_millet_row, ["faostat_name", "area_share_pct", "faostat_area_share_pct"]].to_dict("records"))
# --- one millet row (end) ---
FAO_VERDICTS = ["agree", "disagree", "untestable"]
for v in FAO_VERDICTS:
    groups[f"faostat_{v}"] = (table[table["faostat_verdict"] == v]
                              .sort_values("faostat_area_share_pct", ascending=False)["faostat_name"].tolist())
group_area_share = {g: round(float(table.loc[table["name"].isin(names), "area_share_pct"].sum()), 1)
                    for g, names in groups.items() if not g.startswith("faostat_")}
group_area_share |= {f"faostat_{v}": round(float(table.loc[table["faostat_verdict"] == v, "faostat_area_share_pct"].sum()), 1)
                     for v in FAO_VERDICTS}
for g, names in groups.items():
    print(f"{g:28s} ({len(names):2d}, {group_area_share[g]:5.1f}% of area): {', '.join(names)}")
print(f"{'no reference':28s} ({len(unvalidated_names):2d}): {', '.join(unvalidated_names)}")
print(f"{'not compared (pooled item)':28s} ({len(not_compared_names):2d}): {', '.join(not_compared_names)}")

# %% [markdown]
# ## 9. Outputs: CSV, JSON, the FAOSTAT table body
#
# `national_comparison.csv` has one row per crop with every number;
# `national_comparison.json` carries the scalars the paper's macros quote
# (`analysis/paper_macros.py`), with the FAOSTAT headline under `faostat_headline`.
# `faostat_table.tex` is the FAOSTAT table's body; its cells carry the values in
# macros whose colour thresholds live in the paper's preamble (analysis/_table_macros.py).
# The year-label and district-level Supplement tables are retired (Stage B).

# %%
table.to_csv(TABLE_CSV, index=False)

# The millet check behind letter c, and pearl millet alone for comparison.
millet_check = {}
for measure, floor in (("area", FLOOR_AREA_HA), ("prod", FLOOR_PROD_T)):
    ref = reference_series("FAOSTAT", MILLET_ROW, measure)
    skip = excluded_years(MILLET_ROW, "faostat", measure)
    millet_check[measure] = median_offset(our_series_for("FAOSTAT", MILLET_ROW, measure), ref, FAOSTAT_YEARS, floor, skip)
    millet_check[f"{measure}_bajra_alone"] = median_offset(our_series(MILLET_ROW, "faostat", measure), ref,
                                                           FAOSTAT_YEARS, floor, skip)

# FAOSTAT's coconut series changes basis in 2018 (it adopts the Ministry's tonnage): the step, for the text.
_cc = reference_series("FAOSTAT", "coconut", "prod")
coconut_step_2018 = round(float(100 * (_cc.get(2018, np.nan) / _cc.get(2017, np.nan) - 1)), 1) if len(_cc) else np.nan
print(f"FAOSTAT coconut production 2017 -> 2018: {coconut_step_2018:+.1f}% (the Ministry's tonnage adopted)")

excluded_by_crop = {}
for crop in table["crop"]:
    per_axis = {f"{axis}_{measure}": sorted(ys) for axis in ("agricultural", "faostat") for measure in ("area", "prod")
                if (ys := excluded_years(crop, axis, measure))}
    if per_axis:
        excluded_by_crop[crop] = per_axis


# The FAOSTAT headline: the few numbers the section leads with. Shares are of the record's planted
# area over the window (faostat_area_share_pct: the millet row carries the three millets); "compared"
# means a FAOSTAT verdict of agree or disagree.
def weighted_median(values, weights):
    frame = pd.DataFrame({"v": values, "w": weights}).dropna().sort_values("v")
    if frame.empty:
        return np.nan
    cumulative = frame["w"].cumsum() / frame["w"].sum()
    return round(float(frame.loc[cumulative >= 0.5, "v"].iloc[0]), 1)


compared = table[table["faostat_verdict"].isin(["agree", "disagree"])]
w = compared["faostat_area_share_pct"]
r_corrected = compared["faostat_r_corrected"].fillna(compared["faostat_r"])
faostat_headline = {
    "n_crops_compared": int(len(compared)),
    "compared_area_share_pct": round(float(w.sum()), 1),
    "n_crops_untestable": int((table["faostat_verdict"] == "untestable").sum()),
    "weighted_median_abs_area_offset_pct": weighted_median(compared["faostat_area_offset_pct"].abs(), w),
    "weighted_median_abs_prod_offset_pct": weighted_median(compared["faostat_prod_offset_pct"].abs(), w),
    "agree_area_share_pct_of_record": round(float(w[compared["faostat_verdict"] == "agree"].sum()), 1),
    "agree_area_share_pct_of_compared": round(float(100 * w[compared["faostat_verdict"] == "agree"].sum() / w.sum()), 1),
    "n_crops_agree": int((compared["faostat_verdict"] == "agree").sum()),
    "prod_r_at_least_headline_share_pct_of_compared": round(float(100 * w[compared["faostat_r"] >= HEADLINE_R].sum() / w.sum()), 1),
    "prod_r_at_least_headline_share_pct_of_compared_corrected": round(float(100 * w[r_corrected >= HEADLINE_R].sum() / w.sum()), 1),
    "headline_r": HEADLINE_R,
    "n_crops_switch": int(table["faostat_switch_year"].notna().sum()),
}
print("FAOSTAT headline:", faostat_headline)

# The headline by variable (2026-11-22): the same three numbers for planted area, production and
# yield, over the crops compared (verdict by area). Weights are each crop's share of planted area.
HEADLINE_COLUMNS = {"area": ("faostat_area_offset_pct", "faostat_r_area", "faostat_r_area_corrected"),
                    "production": ("faostat_prod_offset_pct", "faostat_r", "faostat_r_corrected"),
                    "yield": ("faostat_yield_offset_pct", "faostat_r_yield", "faostat_r_yield_corrected")}
faostat_headline_by_variable = {}
# --- unrounded headline values (begin, 2026-12-17) --- why: the paper's headline table becomes macros,
# printed as whole percents; rounding the one-decimal values above a second time can land on the
# wrong side. A new key; the keys above are unchanged.
faostat_headline_unrounded = {"compared_area_share_pct": float(w.sum()), "by_variable": {}}
# --- unrounded headline values (end) ---
for variable, (off, r_col, rc_col) in HEADLINE_COLUMNS.items():
    c = compared[compared[off].notna()]
    wv = c["faostat_area_share_pct"]
    agree = c[off].abs() <= AGREE_PCT
    r_corr = c[rc_col].fillna(c[r_col])
    faostat_headline_by_variable[variable] = {
        "n_crops": int(len(c)), "n_agree": int(agree.sum()),
        "agree_area_share_pct_of_record": round(float(wv[agree].sum()), 1),
        "agree_area_share_pct_of_compared": round(float(100 * wv[agree].sum() / wv.sum()), 1),
        "weighted_median_abs_offset_pct": weighted_median(c[off].abs(), wv),
        "r_good_area_share_pct_of_compared": round(float(100 * wv[c[r_col] >= HEADLINE_R].sum() / wv.sum()), 1),
        "r_good_area_share_pct_of_compared_corrected": round(float(100 * wv[r_corr >= HEADLINE_R].sum() / wv.sum()), 1),
    }
    faostat_headline_unrounded["by_variable"][variable] = {   # 2026-12-17, as above
        "agree_area_share_pct_of_record": float(wv[agree].sum()),
        "r_good_area_share_pct_of_compared": float(100 * wv[c[r_col] >= HEADLINE_R].sum() / wv.sum())}
print(pd.DataFrame(faostat_headline_by_variable).to_string())

summary = {
    "conventions": {"ours": "harvest year: Kharif, Autumn, Winter at the first calendar year of the "
                            "agricultural year; Rabi and Summer at the second; Whole Year at the first, except "
                            "the rows marked whole_year_dated_as_rabi (a crop its state files only as Rabi or "
                            "Summer), at the second",
                    "ICRISAT": "agricultural year as published; our seasons summed to it",
                    "FAOSTAT": "year as published, which FAOSTAT documents as the year most of the harvest occurred; "
                               "joined on our harvest year, except that the crops in faostat_next_label_crops are "
                               "joined to FAOSTAT's next label as a whole series (most of their Whole Year rows "
                               "carry a sowing-year label; their rows already at the harvest year move with it)"},
    "faostat_next_label_crops": faostat_next_label_reason,
    "faostat_next_label_names": [display(c) for c in faostat_next_label_crops if c in faostat_crops],
    "whole_year_share_min": WHOLE_YEAR_SHARE_MIN,
    "r_measure": "production and area",
    "windows": {"analysis": YEARS, "icrisat": ICRISAT_YEARS, "faostat": FAOSTAT_YEARS, "early": EARLY, "late": LATE},
    "faostat_switch": FAOSTAT_SWITCH,
    "faostat_headline": faostat_headline,
    "faostat_headline_by_variable": faostat_headline_by_variable,
    "faostat_headline_unrounded": faostat_headline_unrounded,   # 2026-12-17
    "floors": {"area_ha": FLOOR_AREA_HA, "prod_t": FLOOR_PROD_T, "min_years_offset": MIN_YEARS_OFFSET,
               "min_changes_r": MIN_CHANGES_R},
    "agree_pct": AGREE_PCT,
    "letters": LETTER_TEXT,
    "faostat_unit_factors": {"rice_milling_rate": RICE_MILLING_RATE_TEXT, "cotton_lint_rate": COTTON_LINT_RATE_TEXT,
                             "rate_source": "Ministry of Agriculture and Farmers Welfare, Agricultural Statistics at a Glance, Table 21 "
                                            "(2018 edition p. 428): cleaned rice 2/3 of paddy; cotton lint 1/3 of kapas",
                             "coconut_nuts_per_t_record": COCONUT_NUTS_PER_T,
                             "coconut_source": "Coconut Development Board, 1563 nuts = 1 metric ton (see pipeline/_standardize.py); "
                                               "compared as released, no reconversion"},
    "faostat_coconut_step_2018_pct": coconut_step_2018,
    "suspected_defects": DEFECT_CLASS.to_dict(),
    "season_label_materiality": SEASON_LABEL_MATERIALITY,
    "excluded_years": excluded_by_crop,
    "millet_sum_vs_faostat_pct": millet_check,
    "sugarcane_gur": {"factor": GUR_FACTOR, "ratio_min": round(float(gur_ratio.min()), 1),
                      "ratio_max": round(float(gur_ratio.max()), 1), "ratio_median": round(float(gur_ratio.median()), 1)},
    "groups": groups,
    "counts": {g: len(names) for g, names in groups.items()},
    "area_share_pct": group_area_share,
    "validated_area_share_pct": round(float(table.loc[table["group"] != "untestable", "area_share_pct"].sum()), 1),
    "unvalidated": unvalidated_names,
    "n_unvalidated": len(unvalidated_names),
    "not_compared": not_compared_names,
    "n_not_compared": len(not_compared_names),
    "n_crops": int(len(table)),
    "n_with_icrisat": int(table["icrisat_n_years"].gt(0).sum()),
    "n_with_faostat": int(table["faostat_n_years"].gt(0).sum()),
}
TABLE_JSON.write_text(json.dumps(summary, indent=2, default=float) + "\n")
print(f"wrote {TABLE_CSV}\n      {TABLE_JSON}")


# --- The FAOSTAT table body ------------------------------------------------------------
VERDICT_LABEL = {"agree": f"Agree with FAOSTAT (planted area within {AGREE_PCT}\\%)",
                 "disagree": "Differ from FAOSTAT", "untestable": "Not testable"}
SHOW_CORRECTED = bool(FAOSTAT_SWITCH)          # the corrected-r columns appear once the switch table is filled
PER_VAR = 3 if SHOW_CORRECTED else 2             # columns per variable: median offset, r [, r with FAOSTAT moved]
n_columns = 1 + 2 * PER_VAR


def fao_row(r):
    """Crop; for planted area, then production: median offset, year-to-year r [, r with FAOSTAT moved
    from the switch year]. Grouped by variable, as the ICRISAT table is (2026-11-22)."""
    name = M.tex_escape(r["faostat_name"]) + ("$^{\\ddagger}$" if r["faostat_next_label_join"] else "")
    cells = [name]
    for v, rv, letter_off, letter_r in (("area", "faostat_r_area", r["faostat_area_letter"], r["faostat_area_letter"]),
                                        ("prod", "faostat_r", r["faostat_prod_letter"], r["faostat_r_letter"])):
        letter_off = letter_r = ""   # --- Overleaf edits (2026-12-09) --- no letters in the cells; they stay in the CSV
        cells += [M.offset(r[f"faostat_{v}_offset_pct"], letter_off), M.corr(r[rv], letter_r)]
        if SHOW_CORRECTED:
            cells.append(M.corr(r[f"{rv}_corrected"], letter_r))
    return " & ".join(cells) + r" \\"


joined_names = [display(c) for c in faostat_next_label_crops if c in faostat_crops]
lines = [
    "% Generated by analysis/national_comparison.py -- do not edit by hand.",
    f"% StableBound-India's national totals against FAOSTAT, {FAOSTAT_YEARS[0]}-{FAOSTAT_YEARS[1]}, on the year FAOSTAT publishes.",
    "% Columns, for planted area then production: median offset of ours from FAOSTAT (%, over the shared years);",
    "% year-to-year r of log values" + ("; r with FAOSTAT moved one year earlier from the hand-set switch year." if SHOW_CORRECTED else "."),
    f"% Column spec: l{'r' * (n_columns - 1)}. Rows grouped by the verdict (|median area offset| <= {AGREE_PCT}%), by planted area.",
    "% Double dagger: joined to FAOSTAT's next label (Whole Year crops and sugarcane): " + ", ".join(joined_names) + ".",
    "% Letters: " + "; ".join(f"{k}: {v}" for k, v in LETTER_TEXT.items()),
    "% Every statistic leaves out the years the suspected-defect flags name: " + "; ".join(
        f"{c}: " + ", ".join(f"{k} {v}" for k, v in pa.items() if k.startswith("faostat")) for c, pa in excluded_by_crop.items()
        if any(k.startswith("faostat") for k in pa)) + ".",
    "% '--' = no series, or too few shared years.",
    "% The file is a complete tabular (2026-11-22): the paper wraps it in table/caption/label and \\input's it.",
] + M.header_lines() + [
    rf"\begin{{tabular}}{{l{'r' * (n_columns - 1)}}}",
    r"\toprule",
    rf" & \multicolumn{{{PER_VAR}}}{{c}}{{Planted area}} & \multicolumn{{{PER_VAR}}}{{c}}{{Production}}\\",
    rf"\cmidrule(lr){{2-{1 + PER_VAR}}}\cmidrule(lr){{{2 + PER_VAR}-{1 + 2 * PER_VAR}}}",
    "Crop" + (r" & Median offset & $r$" + (r" & $r$, moved$^{\dagger}$" if SHOW_CORRECTED else "")) * 2 + r"\\",
    r"\midrule",
]
for v in FAO_VERDICTS:
    if v == "untestable":   # --- Overleaf edits (2026-12-09) --- the "Not testable" group is left out of the table
        continue
    part = table[table["faostat_verdict"] == v].sort_values("faostat_area_share_pct", ascending=False)
    if part.empty:
        continue
    lines.append(f"\\addlinespace[2pt]\\multicolumn{{{n_columns}}}{{@{{}}l}}{{\\textit{{{VERDICT_LABEL[v]}}}}} \\\\")
    lines += [fao_row(r) for _, r in part.iterrows()]
lines += [r"\bottomrule", r"\end{tabular}"]
TABLE_TEX.write_text("\n".join(lines) + "\n")
print(f"wrote {TABLE_TEX} ({int(table['faostat_verdict'].isin(FAO_VERDICTS).sum())} crops)")

for path in (TABLE_CSV, TABLE_JSON, TABLE_TEX):
    record(path, MANIFEST, stage="national_comparison")

# %% [markdown]
# ## 10. The appendix grids and the year tiles
#
# **The grids**, one per variable (planted area, production): one panel per crop,
# this record (black) with ICRISAT (blue) and FAOSTAT (green), all on this
# record's harvest year and in this record's units.
# - **FAOSTAT** is drawn as compared: at the year it publishes, except that the
#   crops joined to its next label (double dagger) show FAOSTAT's Y+1 at Y; rice
#   and cotton production are converted back to this record's units (milled
#   rice; lint). FAOSTAT's pooled millet item has its own panel,
#   against our three millets summed; the pearl and finger millet panels carry
#   ICRISAT only.
# - **ICRISAT** publishes the agricultural year and has no seasons, so it cannot
#   be placed exactly on a harvest-year axis for a crop grown in both seasons. It
#   is drawn at the year of the crop's larger season: at Y + 1 when Rabi and
#   Summer hold at least half the crop's planted area, else at Y. The numbers in
#   analysis/icrisat_comparison.py are exact (agricultural years, district by
#   district); these panels are for looking.
# - **Crops in `FAOSTAT_SWITCH`** (dagger and year) also show FAOSTAT moved one
#   year earlier from the switch year (dashed amber).
# - A year the statistics leave out (a suspected defect) is an open circle off the
#   line; the grey bar right of the data is 10% of our national mean over 1998-2017.
#
# **The year tiles** are the by-eye evidence for `FAOSTAT_SWITCH`. For each FAOSTAT
# crop and year Y, on the series as joined: e_pub = |our change of log production
# from Y-1 to Y minus FAOSTAT's|, and e_next = the same against FAOSTAT one label
# later. The tile shows (e_pub - e_next) / (e_pub + e_next + TILE_EPS): orange where
# FAOSTAT's next label fits our change better, green where its published label
# does, pale where neither changes much. A run of orange from some year on is what
# a switch looks like.

# %%
JOINED_MARK = "‡"                                # panel-title mark for the crops joined to FAOSTAT's next label
MILLET_PANEL = "millets_pooled"                  # the pooled-millet panel's key

_seasons = product[in_window & (product["measure"] == "area")]
_second = _seasons[_seasons["season"].isin(SECOND_YEAR_SEASONS)].groupby("crop")["value"].sum()
SECOND_SEASON_SHARE = (_second.reindex(_seasons["crop"].unique()).fillna(0.0)
                       / _seasons.groupby("crop")["value"].sum()).to_dict()
print("ICRISAT drawn at Y + 1 (Rabi and Summer at least half the planted area):",
      sorted(c for c in icrisat_crops if SECOND_SEASON_SHARE.get(c, 0) >= 0.5))
print("mixed crops (Rabi and Summer 20-80% of planted area), where the ICRISAT placement is approximate:",
      {c: round(SECOND_SEASON_SHARE[c], 2) for c in icrisat_crops if 0.2 <= SECOND_SEASON_SHARE.get(c, 0) <= 0.8})


def icrisat_on_harvest_axis(crop, measure):
    ref = reference_series("ICRISAT", crop, measure)
    if len(ref) and SECOND_SEASON_SHARE.get(crop, 0) >= 0.5:
        ref = ref.copy()
        ref.index = ref.index + 1
    return ref


def faostat_on_harvest_axis(crop, measure, T=None):
    """FAOSTAT as compared (or composed from T), in this record's units, on this record's harvest year."""
    ref = composed(reference_series("FAOSTAT", crop, measure), T)
    if measure == "prod" and crop in FAOSTAT_UNIT_FACTORS:
        ref = ref / FAOSTAT_UNIT_FACTORS[crop]
    if crop in faostat_next_label_crops and len(ref):
        ref = ref.copy()
        ref.index = ref.index - 1                               # our Whole Year Y meets FAOSTAT's Y+1
    return ref


def ours_on_harvest_axis(crop, measure):
    """Our harvest-year series and the years the flags leave out on it."""
    if crop == MILLET_PANEL:
        series = pd.concat([our_series(m, "harvest", measure) for m in MILLETS], axis=1).sum(axis=1, min_count=1)
        left_out = excluded_years(MILLET_ROW, "faostat", measure)
    else:
        series = our_series(crop, "harvest", measure)
        left_out = excluded_years(crop, "faostat", measure, pooled=False)   # bajra's panel draws bajra alone (2026-11-22)
        if crop in faostat_next_label_crops:
            left_out = {y - 1 for y in left_out}
    return series, left_out


def plot_overlay_grid(measure, name, ylabel, scale=1e6):
    """One appendix grid: `measure` 'area' or 'prod'; values divided by `scale` (ha -> Mha, MT -> million MT)."""
    # --- one millet panel (2026-11-23, Michael) ---
    # The millets are drawn only as FAOSTAT pools them: no separate pearl or finger millet panels.
    # Ours sums pearl, finger and small millets; ICRISAT carries no small millets, so its line
    # sums pearl and finger millet only (each on its own harvest axis, then added).
    # Chickpea (gram) is dropped too: this record carries it only from 2021-22, so it is not compared.
    crops = comparison_grid_order((set(icrisat_crops) | set(faostat_crops)) - set(MILLETS) - {"gram"})
    # Panel order (2026-11-23, Michael): the millet panel sits with the cereals, after sorghum, and
    # the horticultural crops come last. Done here, not in figures/_crops.py, which fig06 shares.
    crops.insert(crops.index("jowar") + 1, MILLET_PANEL)
    crops = [c for c in crops if c not in GRID_HORTICULTURE] + [c for c in GRID_HORTICULTURE if c in crops]
    # --- end one millet panel ---
    switch = {c: switch_year(c) for c in faostat_crops if switch_year(c) is not None}

    def title(crop):
        if crop == MILLET_PANEL:
            return "Millets (summed)"                         # short: the long title widened the figure
        text = display(crop) + (JOINED_MARK if crop in faostat_next_label_crops and crop in faostat_crops else "")
        if crop in switch:
            text += f" {DAGGER}" + ("" if switch[crop] == FAOSTAT_YEARS[0] else str(switch[crop]))
        return text

    fig, axes = pc.crop_grid(crops, ncol=GRID_NCOL, width=pc.W_FULL, panel_h=GRID_PANEL_H, ylabel=ylabel,
                             title_fn=title)
    for crop, ax in axes.items():
        drawn = []
        icr = None
        if crop == MILLET_PANEL:                                  # --- one millet panel: ICRISAT pearl + finger ---
            members = [m for m in MILLETS if m in icrisat_crops]
            icr = pd.concat([icrisat_on_harvest_axis(m, measure) for m in members], axis=1).sum(axis=1, min_count=len(members))
            icr = icr.dropna()
        elif crop in icrisat_crops:
            icr = icrisat_on_harvest_axis(crop, measure)
        if icr is not None:
            icr = icr[icr.index.to_series().between(*YEARS)]
            if len(icr):
                drawn.append(LINES["icrisat"].plot(ax, icr.index, icr.values / scale))
        fao_crop = MILLET_ROW if crop == MILLET_PANEL else (crop if crop in faostat_crops and crop not in MILLETS else None)
        if fao_crop is not None:
            fao = faostat_on_harvest_axis(fao_crop, measure)
            fao = fao[fao.index.to_series().between(*YEARS)]
            if len(fao):
                drawn.append(LINES["faostat"].plot(ax, fao.index, fao.values / scale))
            if fao_crop in switch:
                T = switch[fao_crop]
                moved = faostat_on_harvest_axis(fao_crop, measure, T)
                moved = moved[moved.index.to_series().between(T - 1, YEARS[1])]
                LINES["faostat_moved"].plot(ax, moved.index, moved.values / scale)
        ours, left_out = ours_on_harvest_axis(crop, measure)
        ours = ours[ours.index.to_series().between(*YEARS)]
        if len(ours):
            left_out = sorted(set(left_out) & set(ours.index))
            line = ours.copy()
            line[left_out] = np.nan
            drawn.append(LINES["ours"].plot(ax, line.index, line.values / scale))
            if left_out:
                drawn.append(LINES["excluded"].plot(ax, left_out, ours[left_out].values / scale))
            reference_level = ours[ours.index.to_series().between(*ICRISAT_YEARS)]
            level = (reference_level.mean() if len(reference_level) else ours.mean()) / scale
        else:
            level = 1.0
        pc.comparison_ylim(ax, *drawn)
        ax.set_xlim(YEARS[0] - 0.5, YEARS[1] + 0.5 + STRIP_YEARS)
        pc.discrepancy_scale_bar(ax, level, line=LINES["scale"], **SCALE_BAR)
        ax.xaxis.set_major_locator(MultipleLocator(10))   # 2000, 2010, 2020: four labels collide at 5 panels per row (2026-11-23)
    pc.figure_legend(fig, axes.values(), LINES, loc=LEGEND_LOC, ncol=3)
    pc.save_figure(fig, name, fig_dir=OUT_DIR, lines=LINES)
    plt.show()


plot_overlay_grid("area", "national_comparison_area", "Planted area (Mha)")
# "million MT", not "Mt" (2026-12-22, Michael): the data files and the paper write tonnes as MT,
# so "Mt" read as a one-letter-case variant of the same unit, not as a million.
plot_overlay_grid("prod", "national_comparison_production", "Production (million MT)")


# --- The year tiles ----------------------------------------------------------------
def tile_scores(crop):
    """(e_pub - e_next) / (e_pub + e_next + TILE_EPS) by year, on the series as joined (production)."""
    ours = our_series_for("FAOSTAT", crop, "prod")
    ref = reference_series("FAOSTAT", crop, "prod")
    both = pd.DataFrame({"ours": ours, "ref": ref, "next": one_year_earlier(ref)}).dropna()
    keep = both.index.to_series().between(*FAOSTAT_YEARS) & (both > FLOOR_PROD_T).all(axis=1)
    changes = year_to_year_changes(both[keep].sort_index(), excluded_years(crop, "faostat", "prod"))
    e_pub = (changes["ours"] - changes["ref"]).abs()
    e_next = (changes["ours"] - changes["next"]).abs()
    return (e_pub - e_next) / (e_pub + e_next + TILE_EPS)


from matplotlib.colors import LinearSegmentedColormap   # noqa: E402

tile_crops = [c for c in comparison_grid_order(faostat_crops) if c not in set(MILLETS) - {MILLET_ROW}]
tile_years = list(range(FAOSTAT_YEARS[0] + 1, FAOSTAT_YEARS[1] + 1))
TILES = pd.DataFrame({c: tile_scores(c) for c in tile_crops}).T.reindex(index=tile_crops, columns=tile_years)
tile_cmap = LinearSegmentedColormap.from_list("pub_next", [pc.C_REF2, "#f7f7f7", C_MOVED])
tile_cmap.set_bad("#e0e0e0")
fig, ax = plt.subplots(figsize=(pc.W_FULL, 0.16 * len(tile_crops) + 0.9), layout="constrained")
image = ax.imshow(TILES.to_numpy(dtype=float), cmap=tile_cmap, vmin=-1, vmax=1, aspect="auto", interpolation="nearest")
ax.set_yticks(range(len(tile_crops)))
ax.set_yticklabels([("Millets, pooled" if c == MILLET_ROW else display(c))
                    + (JOINED_MARK if c in faostat_next_label_crops else "") for c in tile_crops])
ax.set_xticks(range(0, len(tile_years), 2))
ax.set_xticklabels(tile_years[::2])
ax.tick_params(length=0)
bar = fig.colorbar(image, ax=ax, shrink=0.6, ticks=[-1, 0, 1], pad=0.01)
bar.ax.set_yticklabels(["published\nlabel fits", "no\nevidence", "next label\nfits"])
ax.set_xlabel("Year of the change (from the year before), on the year FAOSTAT publishes")
pc.save_figure(fig, "faostat_year_tiles", fig_dir=OUT_DIR)
plt.show()
TILES.round(2).to_csv(OUT_DIR / "faostat_year_tiles.csv")
print(f"wrote {OUT_DIR / 'faostat_year_tiles.csv'}")

# %% [markdown]
# ## 11. What can and cannot be said
#
# **Can be said.**
#
# * On the year FAOSTAT documents, which crops agree with FAOSTAT within 5% of
#   planted area, and how closely the year-to-year changes of area and production
#   track (section 8 and the table).
# * For the crops joined to FAOSTAT's next label, the join is a documented
#   convention (FAOSTAT dates at harvest; this record dates most Whole Year rows
#   at sowing), not an inference from the fit. A user joining a Whole Year row of
#   a mixed-season crop to FAOSTAT should expect the same one-year difference,
#   unless the row carries `whole_year_dated_as_rabi` (then it is at harvest).
# * For the crops in `FAOSTAT_SWITCH`, FAOSTAT's label reads one year later than
#   this record's from the switch year: an observation, drawn in the grids and the
#   tiles and shown in the table as a second r. FAOSTAT's documentation does not
#   predict it; the verdicts do not depend on it.
# * The suspected defects are left out by rule, from the release's own flag
#   column, so the statistics can be reproduced by anyone with the file.
#
# **Cannot be said, and is not claimed.**
#
# * A switch year to better than the eye can place it: the tiles are noisy year by
#   year, and the switch years are judged, not estimated.
# * Any mechanism. FAOSTAT's flags stay "official" across the record and its item
#   codes are stable; we have not checked its reference-period metadata.
# * That the flagged cells are the only defects in the source tables: they are the
#   ones large enough to show in a national series or a district comparison.
# * Anything about agreement with ICRISAT: that is analysis/icrisat_comparison.py.
