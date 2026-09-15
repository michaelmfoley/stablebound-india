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
# # The national comparison: this record against ICRISAT and FAOSTAT
#
# One notebook computes every number of the paper's national comparison (the
# table of the *National, ICRISAT and FAOSTAT comparison* section, the groups the
# text names, the FAOSTAT year-label result) and draws the FAOSTAT grids of the
# Supplement. Nothing about the comparison lives anywhere else: every window,
# floor, threshold, letter and label is in the "Parameters" cell below, and each
# statistic is a short function defined right above the cell that uses it.
#
# ## The year conventions, stated once
#
# **Our record carries the harvest year.** Kharif, Autumn, Winter and Whole Year
# rows sit at the first calendar year of the agricultural year (July–June);
# Rabi and Summer rows sit at the second. So agricultural year 2012-13 puts its
# Kharif harvest at 2012 and its Rabi harvest at 2013.
#
# **Each reference is compared on the year it documents.** A reference's values
# are never changed; what is chosen is which of our years meets which of its
# labels:
#
# | reference | publishes | how our record is summed to it |
# |---|---|---|
# | ICRISAT | the **agricultural year**, named by its first calendar year (2012 = 2012-13) | Rabi and Summer rows moved back one year, then summed: exact, because our rows carry the season |
# | FAOSTAT | one year per crop, which its methodology defines as the year in which most of the **harvest** occurred | summed by our harvest year and joined on the year as published, except for the crops below |
#
# **The Whole Year crops.** The source tables file some crops without a season,
# as "Whole Year", and this record dates those rows at the first calendar year
# of the agricultural year: a sowing-year label, not a harvest-year one. For a
# crop the tables file that way throughout (Whole Year share of planted area at
# least `WHOLE_YEAR_SHARE_MIN` over the window: coconut, black pepper, cassava,
# banana, arecanut, cashew, garlic), and for sugarcane, whose harvest is the
# November-to-April crushing season whatever season label a state uses, FAOSTAT's
# documented convention puts the harvest in the following calendar year. Those
# crops' national series are therefore joined to FAOSTAT's **next** label. The
# join is applied per crop to the whole series, never per row: a per-row rule
# would double-count or hollow out a year every time a state switched between
# Whole Year and Kharif filing (measured: sugarcane 2004 +62%, garlic 2014
# +101%). Mixed-season crops (onion, potato, ginger, chillies, tobacco, sweet
# potato, sesame) are joined as published, and a user should expect the
# one-year difference for their Whole Year rows.
#
# **The label test.** After that join, one test asks, for every crop, whether
# FAOSTAT's label is one year later than this record's, and from when. FAOSTAT
# is composed as published before a change year and with its next value moved
# one year earlier from that year on; the change year is the one that maximises
# the correlation of the year-to-year changes of log production, tried from
# "throughout" to the last year. The finding stands where that correlation reaches
# `LABEL_MIN_R` and a paired bootstrap puts its gain over the published series
# above zero. FAOSTAT's values are never changed; the composed series is drawn
# in the grids as a dashed line in FAOSTAT's colour, from the change year, so a
# reader sees where the two records differ only in the year. The finding is
# reported, not corrected, because it is inferred from the alignment, not
# documented.
#
# ## The suspected defects
#
# The release carries a `suspected_defect` column (stage 06b; the closed list is
# `pipeline/suspected_defects.csv`). Every statistic here leaves out the national
# totals those cells enter, by rule rather than by name:
#
# * a **value** defect (Odisha's Summer rice area of 2012-13, about 32 times its
#   true size; Maharashtra's 2010-11 Rabi small-millets total row) excludes that
#   crop's total for the measure and year it touches, on both axes, and the
#   millet sum that meets FAOSTAT's pooled millet item inherits the exclusion;
# * a **season-label** defect (Madhya Pradesh's 2009-10 tables filed as Whole
#   Year, for the crops it files seasonally) leaves the agricultural-year axis
#   alone, because every row still lands in its own agricultural year, and on the
#   harvest-year axis excludes the year and the year after (the displaced Rabi
#   harvests leave it too low) for the crops where the flagged rows are at least
#   `SEASON_LABEL_MATERIALITY` of the national total.
#
# The excluded years are written to the JSON so the caption can list them.
#
# ## Sections
# 1. Setup
# 2. Parameters
# 3. Our record on both year axes
# 4. The references, as published
# 5. The three statistics
# 6. The FAOSTAT label test
# 7. One row per crop
# 8. The groups the text names
# 9. Outputs: CSV, JSON, the two LaTeX table bodies
# 10. The FAOSTAT grids (Supplement figures)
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
from matplotlib.ticker import MaxNLocator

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

pd.set_option("display.width", 200)
pd.set_option("display.max_rows", 200)

# Inputs. The product is the released tidy file (it carries `suspected_defect`); the
# district-level correlations come from the ICRISAT figure notebook; the list of
# crops no reference carries comes from the district-level cross-validation CLI.
# The two reference files are found through pipeline/_paths.py like every other input.
PRODUCT = REPO / "out" / "06_stabilized" / "crop_stats_stabilized.csv"
DEFECT_LIST = REPO / "pipeline" / "suspected_defects.csv"
DISTRICT_R = REPO / "out" / "figures" / "fig06_icrisat" / "district_change_r_by_crop.csv"
UNVALIDATED_JSON = REPO / "out" / "cross_validation" / "summary.json"
DATA_ROOT, LAYOUT = resolve_root(os.environ.get("SBI_DATA_ROOT"))
ICRISAT_CSV = require("icrisat_stats", DATA_ROOT, LAYOUT, what="ICRISAT apportioned statistics")
ICRISAT_KEY = require("icrisat_cropkey", DATA_ROOT, LAYOUT, what="ICRISAT crop key")
FAOSTAT_CSV = require("faostat_qcl", DATA_ROOT, LAYOUT, what="FAOSTAT QCL export for India")

# Outputs.
OUT_XV = REPO / "out" / "cross_validation"
OUT_FIG = REPO / "out" / "figures" / "national_comparison"
TABLE_CSV = OUT_XV / "national_comparison.csv"          # one row per crop, every number and mark
TABLE_JSON = OUT_XV / "national_comparison.json"        # the scalars the paper's macros quote
TABLE_TEX = REPO / "out" / "national_table.tex"         # the main table's body
SHIFT_TABLE_TEX = REPO / "out" / "year_offset_table.tex"   # the Supplement's year-label table body
DISTRICT_TABLE_TEX = REPO / "out" / "district_agreement_table.tex"   # the Supplement's district-level table body
MANIFEST = REPO / "out" / "manifest.json"
for folder in (OUT_XV, OUT_FIG):
    folder.mkdir(parents=True, exist_ok=True)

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
SEASON_LABEL_MATERIALITY = 0.05   # a season-label defect excludes a crop's harvest year only where the flagged rows are this share of it

# --- The FAOSTAT label test (section 6) ------------------------------------------
BOOT_N = 4000               # bootstrap draws
SEED = 20260831
LABEL_MIN_R = 0.5           # the correlation with FAOSTAT moved must reach this for a finding: a gain between two bad fits says nothing
LABEL_TIE = 0.10            # change years whose reduction is within this fraction of the best are reported as the finding's span

# --- Agreement --------------------------------------------------------------------
AGREE_PCT = 5               # |median area offset| within this: the crop agrees with the reference (the groups)
BINS = {                    # the table's cell colours: (agree, partial) edges; beyond the second is "disagree"
    "offset": (5, 15),      # |median offset|, percent
    "r": (0.8, 0.5),        # a correlation (year-to-year, or the district mean), higher is better
}
COLOUR_HEX = {"agree": "DDEFD9", "partial": "F7DFA4", "disagree": "F2A99F"}   # the LaTeX \definecolor tints

# --- Adjusted and convention cells -----------------------------------------------
RICE_MILLING_RATE = 0.67        # FAO's paddy-to-milled rice extraction rate (about 66.6%); DES reports milled rice, FAOSTAT paddy
COCONUT_NUTS_PER_T = 5000       # the record's own conversion of nut counts to tonnes (pipeline/_standardize.py)
COCONUT_NUTS_PER_T_FAO = 1450   # the Ministry of Agriculture's nut-to-tonne factor. FAO defines the coconut item as the weight of the
                                #   husked nut (FAO 1994, Definition and Classification of Commodities, code 0249). The Ministry's tonnage
                                #   (Horticultural Statistics at a Glance 2018, table 7.1.11, '000 MT) against the Coconut Development Board's
                                #   counts (NHB Detailed Project Report: Coconut, section 5.2.3, million nuts) is 1,453 nuts/t for 2012-13 to
                                #   2015-16 and 1,450 from 2016-17 (2017-18 checked against the Board's 23,798 million). FAOSTAT carries the
                                #   Ministry's tonnage from 2018 (its 2018 value is the Ministry's 2017-18 to the tonne); its basis before
                                #   2018 cannot be reproduced from either count with one factor, and its series steps up 47% in 2018.
FAOSTAT_UNIT_FACTORS = {        # crop -> our production multiplied by this before it meets FAOSTAT (production only)
    "rice": 1 / RICE_MILLING_RATE,                         # milled rice -> paddy
    "coconut": COCONUT_NUTS_PER_T / COCONUT_NUTS_PER_T_FAO,   # tonnes at 5000 nuts/t -> tonnes at 1400 nuts/t
}
MILLETS = ["bajra", "ragi", "small_millets"]   # FAOSTAT's single "Millet" item pools these; compared with their sum
MILLET_ROW = "bajra"                            # the table row whose FAOSTAT cells carry the summed comparison
GUR_FACTOR = 10                                 # ICRISAT reports sugarcane production as gur (jaggery), about a tenth of cane
LETTERS = {                                     # (reference, crop, measure) -> letter; the caption spells them out
    ("FAOSTAT", "rice", "prod"): "a",           # milled rice converted to paddy at FAO's rate (adjustment: colour kept)
    ("FAOSTAT", "coconut", "prod"): "b",        # nut counts reconverted at the factor FAOSTAT implies (matched by construction: no colour)
    ("FAOSTAT", "bajra", "area"): "c",          # our three millets summed against FAOSTAT's millet item (adjustment: colour kept)
    ("FAOSTAT", "bajra", "prod"): "c",
    ("FAOSTAT", "bajra", "r"): "c",             # the year-to-year r of production is of the summed millets too
    ("ICRISAT", "sugarcane", "prod"): "d",      # ICRISAT's gur multiplied by GUR_FACTOR (adjustment: colour kept)
    ("ICRISAT", "sugarcane", "r"): "d",         # a constant factor cancels in r, but the cane-to-gur ratio is not constant
    ("ICRISAT", "potato", "prod"): "e",         # ICRISAT publishes no production for these (a letter on the dash)
    ("ICRISAT", "onion", "prod"): "e",
    ("ICRISAT", "potato", "r"): "e",            # so the production correlation has nothing to meet either
    ("ICRISAT", "onion", "r"): "e",
}
LETTERS_KEEP_COLOUR = {"a", "b", "c", "d"}      # documented adjustments keep their colour (e sits on a dash)
LETTER_TEXT = {
    "a": f"DES reports milled rice, FAOSTAT paddy; our production is divided by FAO's milling rate of {RICE_MILLING_RATE}",
    "b": f"coconut is counted in nuts here (converted at {COCONUT_NUTS_PER_T} per tonne in the record) and reported by FAOSTAT as "
         f"husked-nut weight; this cell reconverts our count at the Ministry of Agriculture's {COCONUT_NUTS_PER_T_FAO:,} nuts per "
         "tonne, the factor its Horticultural Statistics tonnage implies against the Coconut Development Board's counts (1,453 to "
         "2015-16, 1,450 from 2016-17); FAOSTAT carries the Ministry's tonnage from 2018 and a basis we could not reproduce before it",
    "c": "FAOSTAT's single millet item pools pearl, finger and small millets; these cells compare our three summed",
    "d": f"ICRISAT reports sugarcane as gur (jaggery); this cell compares its production multiplied by {GUR_FACTOR}; "
         "the cane-to-gur ratio the two records imply varies by year, so the correlation carries that noise",
    "e": "ICRISAT publishes no production for potato and onion",
}

# --- The groups the text names, in table order -----------------------------------
GROUP_ORDER = ["agree_both", "icrisat_not_fao", "fao_not_icrisat", "disagree_both",
               "icrisat_only_agree", "icrisat_only_disagree", "fao_only_agree", "fao_only_disagree", "untestable"]
GROUP_LABEL = {"agree_both": "Agree with both", "icrisat_not_fao": "Agree with ICRISAT, not FAOSTAT",
               "fao_not_icrisat": "Agree with FAOSTAT, not ICRISAT", "disagree_both": "Agree with neither",
               "icrisat_only_agree": "ICRISAT only", "icrisat_only_disagree": "ICRISAT only",
               "fao_only_agree": "FAOSTAT only", "fao_only_disagree": "FAOSTAT only", "untestable": "Not testable"}

# --- The FAOSTAT grids (section 10) ------------------------------------------------
GRID_NCOL = 4                                   # panels per row                                   # EDIT
GRID_PANEL_H = 1.15                             # inches per row of panels                          # EDIT
SCALE_BAR = dict(frac=0.10, loc="right strip")  # the grey bar: 10% of our national mean over ICRISAT_YEARS, in an empty strip right of the data
STRIP_YEARS = 4                                 # the empty years added right of the data for the bar
LEGEND_LOC = "outside upper center"             # one legend above the grid
DAGGER = "†"                               # panel-title mark: FAOSTAT's label a year later than ours, from the year after the mark
C_MOVED = "#E69F00"                        # amber (Okabe-Ito): FAOSTAT on this record's year; not a role colour of the other figures
LINES = {                                       # one switch per drawn series: LINES['faostat_moved'].show = False hides it everywhere
    "ours":            pc.Line("this record", color=pc.C_OURS, lw=pc.LINE_OURS, zorder=5),
    "excluded":        pc.Line("left out (suspected defect)", color=pc.C_OURS, marker="o",
                               ms=pc.MARKER_REF, lw=0, zorder=6,
                               extra={"markerfacecolor": "white", "markeredgewidth": 0.8}),
    "faostat":         pc.Line("FAOSTAT, year as published", color=pc.C_REF2, marker="s", ms=pc.MARKER_REF - 0.5,
                               lw=pc.LINE_REF, zorder=3),
    "faostat_moved":   pc.Line("FAOSTAT on this record's year († crops)", color=C_MOVED,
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
product = pd.read_csv(PRODUCT, usecols=["year", "season", "variable", "value", "suspected_defect"], low_memory=False)
parts = product["variable"].str.extract(r"^(?P<crop>.+)_(?P<measure>area_ha|production_mt)$")
product["crop"] = parts["crop"]
product["measure"] = parts["measure"].map({"area_ha": "area", "production_mt": "prod"})
product = product[product["measure"].notna()]                      # yield rows are not summable
product["harvest_year"] = product["year"].astype(int)
product["agricultural_year"] = (product["harvest_year"]
                                - product["season"].isin(SECOND_YEAR_SEASONS).astype(int))
codes = product["suspected_defect"].fillna("").astype(str)
product["value_defect"] = codes.map(lambda c: any(DEFECT_CLASS.get(k) == "value" for k in c.split(";") if k))
product["label_defect"] = codes.map(lambda c: any(DEFECT_CLASS.get(k) == "season_label" for k in c.split(";") if k))
print(f"suspected defects in the release: {product['suspected_defect'].dropna().value_counts().to_dict()}")


def totals_on(year_column, mask):
    """National totals by (crop, year, measure) on one year axis, with two companions:
    whether a value defect entered each total, and the share of it filed under a
    season-label defect."""
    rows = product[mask]
    keys = ["crop", year_column, "measure"]
    total = rows.groupby(keys)["value"].sum(min_count=1).unstack("measure")
    flagged = rows.groupby(keys)["value_defect"].any().unstack("measure").fillna(False)
    labelled = (rows.assign(_lv=rows["value"].where(rows["label_defect"], 0.0))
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


def excluded_years(crop, axis, measure):
    """The years a crop's statistics leave out on one axis, from the suspected-defect
    flags: a value defect excludes the year it entered; a season-label defect, on the
    FAOSTAT axis only, excludes the year and the next where the flagged rows are
    SEASON_LABEL_MATERIALITY of the total. The millet row's FAOSTAT years pool the
    three millets; a crop joined to the next label moves its years with it."""
    if measure == "yield":                                          # a yield inherits its area's and production's
        return excluded_years(crop, axis, "area") | excluded_years(crop, axis, "prod")
    members = MILLETS if (axis == "faostat" and crop == MILLET_ROW) else [crop]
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
      "series is the agricultural-year series one year later; the 2009/2010 step on the harvest "
      "axis is Madhya Pradesh's 2009-10 'Whole Year' filing:")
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
faostat_raw = faostat_raw.assign(crop=faostat_raw["crop"].map(SOURCE_TO_SLUG)).dropna(subset=["crop"])
faostat = faostat_raw.set_index(["crop", "year"]).sort_index()[["area", "prod"]]
print("\nFAOSTAT items used, FAOSTAT item -> our crop:")
print(pd.Series({item: SOURCE_TO_SLUG.get(ours, ours) for item, ours in X.FAOSTAT_CROPKEY.items()}).to_string())
print(f"\n(cotton: FAOSTAT reports unginned seed cotton, we report lint, so it is not compared)")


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
    FAOSTAT's millet item is met with our three millets summed; rice and coconut
    production are converted to FAOSTAT's units (FAOSTAT_UNIT_FACTORS)."""
    axis = "agricultural" if reference == "ICRISAT" else "faostat"
    if measure == "yield":
        return (our_series_for(reference, crop, "prod") / our_series_for(reference, crop, "area")).dropna()
    if reference == "FAOSTAT" and crop == MILLET_ROW:
        return pd.concat([our_series(m, axis, measure) for m in MILLETS], axis=1).sum(axis=1, min_count=1)
    series = our_series(crop, axis, measure)
    if reference == "FAOSTAT" and measure == "prod" and crop in FAOSTAT_UNIT_FACTORS:
        series = series * FAOSTAT_UNIT_FACTORS[crop]                # rice to paddy, coconut to FAOSTAT's nut weight
    return series


def axis_of(reference):
    return "agricultural" if reference == "ICRISAT" else "faostat"


icrisat_crops = sorted(set(icrisat.index.get_level_values("crop")) & set(ours_harvest.index.get_level_values("crop")))
faostat_crops = sorted(set(faostat.index.get_level_values("crop")) & set(ours_harvest.index.get_level_values("crop")))
print(f"\n{len(icrisat_crops)} crops shared with ICRISAT, {len(faostat_crops)} with FAOSTAT")
print(f"of the crops joined to FAOSTAT's next label, FAOSTAT carries: "
      f"{sorted(set(faostat_next_label_crops) & set(faostat_crops))}")

# %% [markdown]
# ## 5. The three statistics
#
# * **median offset**: the median over the shared years of $100\,(\text{ours}/\text{reference} - 1)$,
#   negative when our total is below the reference, of area and of production;
# * **year-to-year $r$**: the Pearson correlation between the year-to-year changes of
#   $\log$ ours and $\log$ reference over consecutive shared years, of **production**,
#   which carries the weather-driven variation both records should share (area moves
#   little from year to year for the large crops). Near 1 the two records rise and
#   fall together whatever their levels; a constant offset or a shared trend does not
#   affect it; a one-year misalignment destroys it;
# * **district $r$**: the mean over ICRISAT's districts of the same correlation for
#   log **yield** within each district over the overlap years, read from the ICRISAT
#   figure notebook (`district_change_r_by_crop.csv`, which also carries area and
#   production, the median and the quartiles).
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


# The district-level correlations, one row per (crop, variable) from the ICRISAT
# figure notebook; `make paper-stats` does not run that notebook, so say so if
# the file is missing rather than silently dropping the column.
if not DISTRICT_R.exists():
    raise SystemExit(f"{DISTRICT_R} is missing: run figures/fig06_icrisat_comparison.py "
                     "(`make notebooks`) before this notebook")
district_stats = pd.read_csv(DISTRICT_R)
district_r = {(r["crop"], r["var_type"]): r for r in district_stats.to_dict("records")}


def district_mean_r(crop, var_type="yield"):
    row = district_r.get((crop, var_type))
    return round(float(row["mean_r"]), 2) if row is not None and pd.notna(row["mean_r"]) else np.nan


# A worked example: wheat against FAOSTAT, on the harvest year as published.
wheat, wheat_fao = our_series_for("FAOSTAT", "wheat", "prod"), reference_series("FAOSTAT", "wheat", "prod")
wheat_skip = excluded_years("wheat", "faostat", "prod")
print(f"wheat vs FAOSTAT, production, {FAOSTAT_YEARS[0]}-{FAOSTAT_YEARS[1]}: median offset "
      f"{median_offset(wheat, wheat_fao, FAOSTAT_YEARS, FLOOR_PROD_T, wheat_skip):+.1f}%; year-to-year r "
      f"{year_to_year_r(wheat, wheat_fao, FAOSTAT_YEARS, FLOOR_PROD_T):.2f} with every year, "
      f"{year_to_year_r(wheat, wheat_fao, FAOSTAT_YEARS, FLOOR_PROD_T, wheat_skip):.2f} "
      f"leaving out {sorted(wheat_skip)} (the Madhya Pradesh season-label defect)")

# %% [markdown]
# ## 6. The FAOSTAT label test
#
# For each crop, on the series as the table joins it: is FAOSTAT's label one year
# later than this record's, and from when? FAOSTAT is *composed* as published for
# the years before a change year $T$ and with its value for $Y+1$ placed at $Y$
# from $T$ on; $T$ runs from the first year (the whole series moved) to the last.
# The test works on the year-to-year changes of log production, which a level
# offset leaves alone and a one-year misalignment destroys. The change year is
# the $T$ whose composed series most reduces the sum of squared differences
# between the two records' changes (a least-squares change point; the year
# $T$ itself carries the seam change, from FAOSTAT's $T-1$ to its $T+1$). The
# finding stands when at least `MIN_CHANGES_R` changes follow $T$, the composed
# series' correlation with ours reaches `LABEL_MIN_R`, and a paired bootstrap
# over the changes puts the reduction above zero at 95%. The correlation as
# published and composed are both reported; the table's star and the grids'
# dagger mark the same finding.

# %%
rng = np.random.default_rng(SEED)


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


def label_test(ours, ref, years, floor, skip_years=()):
    """The label test for one crop. Returns a dict: r_face (r as published), change_year
    (int; None when no finding), change_year_span ('2013-2016': the change years whose
    reduction is within LABEL_TIE of the best), r_moved (r with FAOSTAT composed at the
    best change year), sse_reduction (the reduction of the summed squared difference of
    changes), reduction_ci_lo (its lower 95% bound over a paired bootstrap of the changes),
    n_changes_after (changes from the change year on), later (the finding) and label
    ('' / 'throughout' / 'from 2016')."""
    out = {"r_face": np.nan, "change_year": None, "change_year_span": "", "r_moved": np.nan, "sse_reduction": np.nan,
           "reduction_ci_lo": np.nan, "n_changes_after": 0, "later": False, "label": ""}
    out["r_face"] = year_to_year_r(ours, ref, years, floor, skip_years)
    both = pd.DataFrame({"ours": ours, "ref": ref, "moved": one_year_earlier(ref)}).dropna()
    keep = both.index.to_series().between(*years) & (both > floor).all(axis=1)
    both = both[keep].sort_index()
    changes = year_to_year_changes(both, skip_years)                  # indexed by the later year of each change
    if len(changes) < MIN_CHANGES_R or np.isnan(out["r_face"]):
        return out
    seam = (np.log(both["moved"]) - np.log(both["ref"]).shift(1)).reindex(changes.index)   # FAOSTAT T-1 to T+1
    err_pub = (changes["ours"] - changes["ref"]) ** 2
    err_mov = (changes["ours"] - changes["moved"]) ** 2
    err_seam = (changes["ours"] - seam) ** 2
    def contributions(change_year):
        """Per change, the squared error as published minus that of the series composed at `change_year`."""
        composed_err = err_pub.where(changes.index < change_year, err_mov)
        if change_year in composed_err.index:
            composed_err[change_year] = err_seam[change_year]
        return err_pub - composed_err
    candidates = [years[0]] + [int(y) for y in changes.index]        # years[0]: the whole series moved
    reduction = pd.Series({T: float(contributions(T).sum()) for T in candidates})
    best = int(reduction.idxmax())
    near = reduction[reduction >= (1 - LABEL_TIE) * reduction.max()].index if reduction.max() > 0 else [best]
    out.update(change_year=best, change_year_span=f"{min(near)}-{max(near)}", sse_reduction=round(float(reduction.max()), 3),
               n_changes_after=int((changes.index >= best).sum()),
               r_moved=year_to_year_r(ours, composed(ref, best), years, floor, skip_years))
    gains = contributions(best).values
    draws = rng.integers(0, len(gains), size=(BOOT_N, len(gains)))
    out["reduction_ci_lo"] = round(float(np.percentile(gains[draws].sum(axis=1), 2.5)), 3)
    out["later"] = bool(out["n_changes_after"] >= MIN_CHANGES_R and out["r_moved"] >= LABEL_MIN_R
                        and out["reduction_ci_lo"] > 0)
    if out["later"]:
        out["label"] = "throughout" if best == years[0] else f"from {best}"
    else:
        out["change_year"] = None
    return out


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

    # --- ICRISAT, on the agricultural year --------------------------------------
    ours_area, ref_area = our_series_for("ICRISAT", crop, "area"), reference_series("ICRISAT", crop, "area")
    ours_prod, ref_prod = our_series_for("ICRISAT", crop, "prod"), reference_series("ICRISAT", crop, "prod")
    skip_area, skip_prod = excluded_years(crop, "agricultural", "area"), excluded_years(crop, "agricultural", "prod")
    row["icrisat_n_years"] = len(shared_years(ours_area, ref_area, ICRISAT_YEARS, FLOOR_AREA_HA, skip_area))
    row["icrisat_n_years_prod"] = len(shared_years(ours_prod, ref_prod, ICRISAT_YEARS, FLOOR_PROD_T, skip_prod))
    row["icrisat_area_offset_pct"] = median_offset(ours_area, ref_area, ICRISAT_YEARS, FLOOR_AREA_HA, skip_area)
    row["icrisat_prod_offset_pct"] = median_offset(ours_prod, ref_prod, ICRISAT_YEARS, FLOOR_PROD_T, skip_prod)
    row["icrisat_r"] = year_to_year_r(ours_prod, ref_prod, ICRISAT_YEARS, FLOOR_PROD_T, skip_prod)
    row["icrisat_r_area"] = year_to_year_r(ours_area, ref_area, ICRISAT_YEARS, FLOOR_AREA_HA, skip_area)
    row["icrisat_district_r"] = district_mean_r(crop, "yield") if crop in icrisat_crops else np.nan
    row["icrisat_district_r_area"] = district_mean_r(crop, "area") if crop in icrisat_crops else np.nan
    row["icrisat_district_r_prod"] = district_mean_r(crop, "production") if crop in icrisat_crops else np.nan
    row["icrisat_prod_letter"] = letter("ICRISAT", crop, "prod")
    row["icrisat_r_letter"] = letter("ICRISAT", crop, "r")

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
    test = label_test(ours_prod, ref_prod, FAOSTAT_YEARS, FLOOR_PROD_T, skip_prod)
    row["faostat_r_shifted"] = test["r_moved"]                    # r with FAOSTAT composed at the change year
    row["faostat_change_year"] = test["change_year"]
    row["faostat_change_year_span"] = test["change_year_span"]
    row["faostat_sse_reduction"] = test["sse_reduction"]
    row["faostat_reduction_ci_lo"] = test["reduction_ci_lo"]
    row["faostat_n_changes_after"] = test["n_changes_after"]
    row["faostat_shift_helps"] = test["later"]                    # the table's star and the grids' dagger are one finding
    row["faostat_dagger"] = test["later"]
    row["faostat_label"] = test["label"]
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
table.loc[no_fao, ["faostat_label", "faostat_change_year_span"]] = ""
table.loc[no_fao, ["faostat_dagger", "faostat_shift_helps", "faostat_next_label_join"]] = False
table.loc[no_fao, ["faostat_n_years", "faostat_n_years_prod"]] = 0
table.loc[~table["crop"].isin(icrisat_crops), ["icrisat_n_years", "icrisat_n_years_prod"]] = 0
# The test runs on every crop on the series as joined, the joined crops included: a
# finding there would mean FAOSTAT two labels later than our Whole Year rows, and is
# printed so it is seen rather than suppressed by rule.
joined = table["crop"].isin(faostat_next_label_crops)
print("label test on the joined crops (a finding here would mean two labels later):")
print(table.loc[joined, ["name", "faostat_r", "faostat_r_shifted", "faostat_change_year_span",
                         "faostat_reduction_ci_lo", "faostat_label"]].to_string(index=False))

print(table[["name", "icrisat_area_offset_pct", "icrisat_r", "icrisat_district_r", "faostat_area_offset_pct",
             "faostat_r", "faostat_r_shifted", "faostat_change_year_span", "faostat_n_changes_after",
             "faostat_reduction_ci_lo", "faostat_label", "faostat_next_label_join"]].to_string(index=False))

# %% [markdown]
# ## 8. The groups the text names
#
# A crop *agrees* with a reference when the median offset of its national planted
# area is within `AGREE_PCT` over the shared years. Area decides, not production,
# because three production offsets are unit conventions (letters a, b, d). A crop
# with a reference but too few shared years is "not testable" (gram: our tables
# carry it only from 2021). Crops no reference carries are listed from the
# district-level cross-validation's summary.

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

unvalidated = (json.loads(UNVALIDATED_JSON.read_text()).get("crops_unvalidated_by_A", [])
               if UNVALIDATED_JSON.exists() else [])
unvalidated_names = [display(SOURCE_TO_SLUG.get(c, c)) for c in unvalidated]
# Crops in the product that neither list covers: FAOSTAT carries them only inside a pooled
# item (dry beans, dry peas, other pulses), so no one-to-one comparison is possible.
all_product_crops = set(ours_harvest.index.get_level_values("crop"))
not_compared = sorted(all_product_crops - set(table["crop"]) - {SOURCE_TO_SLUG.get(c, c) for c in unvalidated})
not_compared_names = [display(c) for c in not_compared]
groups = {g: table.loc[table["group"] == g, "name"].tolist() for g in GROUP_ORDER}
groups["fao_label_later"] = table.loc[table["faostat_dagger"], "name"].tolist()
groups["fao_label_later_throughout"] = table.loc[table["faostat_label"] == "throughout", "name"].tolist()
groups["fao_label_later_recent"] = table.loc[table["faostat_label"].str.startswith("from", na=False), "name"].tolist()
group_area_share = {g: round(float(table.loc[table["name"].isin(names), "area_share_pct"].sum()), 1)
                    for g, names in groups.items()}
for g, names in groups.items():
    print(f"{g:28s} ({len(names):2d}, {group_area_share[g]:5.1f}% of area): {', '.join(names)}")
print(f"{'no reference':28s} ({len(unvalidated_names):2d}): {', '.join(unvalidated_names)}")
print(f"{'not compared (pooled item)':28s} ({len(not_compared_names):2d}): {', '.join(not_compared_names)}")

# %% [markdown]
# ## 9. Outputs: CSV, JSON, the two LaTeX table bodies
#
# `national_comparison.csv` is the one file the table figure
# (`figures/fig10_national_table.py`) reads; `national_comparison.json` carries the
# scalars the paper's macros quote (`pipeline/07_paper_stats.py`). The two LaTeX
# bodies are the typeset versions of the main table and of the Supplement's
# year-label table.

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

shift_helps = {r["crop"]: {"name": r["name"], "r_face": r["faostat_r"], "r_shifted": r["faostat_r_shifted"],
                           "reduction_ci_lo": r["faostat_reduction_ci_lo"], "change_year": r["faostat_change_year"],
                           "change_year_span": r["faostat_change_year_span"], "label": r["faostat_label"]}
               for _, r in table.iterrows() if r["faostat_shift_helps"]}
change_years = sorted(int(v["change_year"]) for v in shift_helps.values() if v["label"].startswith("from"))
excluded_by_crop = {}
for crop in table["crop"]:
    per_axis = {f"{axis}_{measure}": sorted(ys) for axis in ("agricultural", "faostat") for measure in ("area", "prod")
                if (ys := excluded_years(crop, axis, measure))}
    if per_axis:
        excluded_by_crop[crop] = per_axis
district_summary = {
    "median_over_crops": {vt: round(float(table[f"icrisat_district_r{suffix}"].median()), 2)
                          for vt, suffix in (("yield", ""), ("area", "_area"), ("production", "_prod"))},
    "n_crops_yield_r_at_least_agree_bin": int(table["icrisat_district_r"].ge(BINS["r"][0]).sum()),
    "n_crops_with_yield_r": int(table["icrisat_district_r"].notna().sum()),
    "by_crop": {r["crop"]: {"yield": r["icrisat_district_r"], "area": r["icrisat_district_r_area"],
                            "production": r["icrisat_district_r_prod"]}
                for _, r in table.iterrows() if pd.notna(r["icrisat_district_r"]) or pd.notna(r["icrisat_district_r_area"])},
}
summary = {
    "conventions": {"ours": "harvest year: Kharif, Autumn, Winter, Whole Year at the first calendar year of the "
                            "agricultural year; Rabi and Summer at the second",
                    "ICRISAT": "agricultural year as published; our seasons summed to it",
                    "FAOSTAT": "year as published, which FAOSTAT documents as the year most of the harvest occurred; "
                               "joined on our harvest year, except that the crops in faostat_next_label_crops are "
                               "joined to FAOSTAT's next label (their Whole Year rows carry a sowing-year label)"},
    "faostat_next_label_crops": faostat_next_label_reason,
    "faostat_next_label_names": [display(c) for c in faostat_next_label_crops if c in faostat_crops],
    "whole_year_share_min": WHOLE_YEAR_SHARE_MIN,
    "r_measure": "production",
    "district_r_measure": "yield (year-to-year changes of log yield within each ICRISAT district, mean over districts)",
    "windows": {"analysis": YEARS, "icrisat": ICRISAT_YEARS, "faostat": FAOSTAT_YEARS, "early": EARLY, "late": LATE},
    "label_test": {"min_r": LABEL_MIN_R, "tie": LABEL_TIE, "boot_n": BOOT_N, "min_changes_after": MIN_CHANGES_R,
                   "change_years_first": change_years[0] if change_years else None,
                   "change_years_last": change_years[-1] if change_years else None},
    "floors": {"area_ha": FLOOR_AREA_HA, "prod_t": FLOOR_PROD_T, "min_years_offset": MIN_YEARS_OFFSET,
               "min_changes_r": MIN_CHANGES_R},
    "agree_pct": AGREE_PCT,
    "bins": BINS,
    "colour_hex": COLOUR_HEX,
    "letters": LETTER_TEXT,
    "letters_keep_colour": sorted(LETTERS_KEEP_COLOUR),
    "faostat_unit_factors": {"rice_milling_rate": RICE_MILLING_RATE, "coconut_nuts_per_t_record": COCONUT_NUTS_PER_T,
                             "coconut_nuts_per_t_faostat": COCONUT_NUTS_PER_T_FAO,
                             "coconut_sources": ["FAO (1994) Definition and Classification of Commodities, code 0249: husked-nut weight",
                                                 "Ministry of Agriculture (2018) Horticultural Statistics at a Glance, table 7.1.11",
                                                 "NHB Detailed Project Report: Coconut, section 5.2.3 (Coconut Development Board counts)"]},
    "faostat_coconut_step_2018_pct": coconut_step_2018,
    "suspected_defects": DEFECT_CLASS.to_dict(),
    "season_label_materiality": SEASON_LABEL_MATERIALITY,
    "excluded_years": excluded_by_crop,
    "district_r": district_summary,
    "millet_sum_vs_faostat_pct": millet_check,
    "sugarcane_gur": {"factor": GUR_FACTOR, "ratio_min": round(float(gur_ratio.min()), 1),
                      "ratio_max": round(float(gur_ratio.max()), 1), "ratio_median": round(float(gur_ratio.median()), 1)},
    "fao_shift_helps": shift_helps,
    "fao_label": {r["name"]: r["faostat_label"] for _, r in table.iterrows() if r["faostat_label"]},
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


# --- The main table body ------------------------------------------------------------
def tex_escape(text):
    return str(text).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")


def is_missing(value):
    return value is None or value == "" or (isinstance(value, float) and np.isnan(value))


def agreement(value, kind):
    """'agree', 'partial' or 'disagree' for a value of the given kind ('offset' or 'r'); None if missing."""
    if is_missing(value):
        return None
    agree_edge, partial_edge = BINS[kind]
    if kind == "offset":
        return "agree" if abs(value) <= agree_edge else ("partial" if abs(value) <= partial_edge else "disagree")
    return "agree" if value >= agree_edge else ("partial" if value >= partial_edge else "disagree")


def tex_cell(value, kind, mark="", starred=False):
    """One cell: the number (whole percent for offsets, two decimals otherwise) with its
    superscript letter and asterisk, coloured by its agreement bin unless the letter is a
    unit convention. A missing value is a dash, carrying the letter if it has one."""
    if is_missing(value):
        return "--" + (f"$^{{{mark}}}$" if mark else "")
    if kind == "offset":
        whole = int(round(value))
        text = "0\\%" if whole == 0 else f"{whole:+d}\\%"
    else:
        text = f"{value:.2f}"
    text += f"$^{{{mark}}}$" if mark else ""
    text += "$^{*}$" if starred else ""
    coloured = not mark or mark in LETTERS_KEEP_COLOUR
    bin_name = agreement(value, kind) if coloured else None
    return f"\\cellcolor{{cv{bin_name.capitalize()}}}{text}" if bin_name else text


def tex_row(name, r, starred):
    """One table row: crop; ICRISAT area, production, r, district r; FAOSTAT area, production, r."""
    cells = [tex_escape(name),
             tex_cell(r["icrisat_area_offset_pct"], "offset"),
             tex_cell(r["icrisat_prod_offset_pct"], "offset", r["icrisat_prod_letter"]),
             tex_cell(r["icrisat_r"], "r", r["icrisat_r_letter"]),
             tex_cell(r["icrisat_district_r"], "r"),
             tex_cell(r["faostat_area_offset_pct"], "offset", r["faostat_area_letter"]),
             tex_cell(r["faostat_prod_offset_pct"], "offset", r["faostat_prod_letter"]),
             tex_cell(r["faostat_r"], "r", r["faostat_r_letter"], starred=starred)]
    return " & ".join(cells) + r" \\"


def excluded_note():
    return "; ".join(f"{c}: " + ", ".join(f"{k} {v}" for k, v in per_axis.items()) for c, per_axis in excluded_by_crop.items())


lines = [
    "% Generated by analysis/national_comparison.py -- do not edit by hand.",
    "% Columns: crop; ICRISAT median offset of our national area and production (%,",
    f"% agricultural year, {ICRISAT_YEARS[0]}-{ICRISAT_YEARS[1]}), year-to-year r of log production, mean over ICRISAT",
    "% districts of the year-to-year r of log yield; FAOSTAT median offset of area and production",
    f"% (%, the year FAOSTAT publishes, {FAOSTAT_YEARS[0]}-{FAOSTAT_YEARS[1]}; the crops below joined to its next label)",
    "% and the year-to-year r of log production, starred where the label test finds FAOSTAT's label one year",
    "% later than ours (from the change year in the year_offset table; the raised values are the \\FaoShiftHelps macro).",
    "% Joined to FAOSTAT's next label: " + ", ".join(display(c) for c in faostat_next_label_crops if c in faostat_crops) + ".",
    f"% Cell colour = agreement bin: |offset| <= {BINS['offset'][0]} / {BINS['offset'][1]}%; r >= {BINS['r'][0]} / {BINS['r'][1]}.",
    "% Letters: " + "; ".join(f"{k}: {v}" for k, v in LETTER_TEXT.items()),
    "% Every statistic leaves out the years the suspected-defect flags name (suspected_defect column of the release):",
    "% " + excluded_note() + ".",
    "% '--' = no series, or too few shared years. Column spec: l rrrr|rrr. Preamble needs",
    "% \\usepackage[table]{xcolor} and:",
] + [f"%   \\definecolor{{cv{name.capitalize()}}}{{HTML}}{{{hexv}}}" for name, hexv in COLOUR_HEX.items()]
last_label = None
for _, r in table.iterrows():
    label = GROUP_LABEL[r["group"]]
    if label != last_label:
        lines.append(f"\\addlinespace[2pt]\\multicolumn{{8}}{{@{{}}l}}{{\\textit{{{tex_escape(label)}}}}} \\\\")
        last_label = label
    lines.append(tex_row(r["name"], r, bool(r["faostat_shift_helps"])))
TABLE_TEX.write_text("\n".join(lines) + "\n")
print(f"wrote {TABLE_TEX} ({len(table)} crops)")

# --- The Supplement's year-label table body -------------------------------------------
lines = [
    "% Generated by analysis/national_comparison.py -- do not edit by hand.",
    "% Columns: crop; ICRISAT median area offset (%, agricultural year, "
    f"{ICRISAT_YEARS[0]}-{ICRISAT_YEARS[1]}); FAOSTAT median area offset at the year as compared,",
    f"% early ({EARLY[0]}-{EARLY[1]}) and late ({LATE[0]}-{LATE[1]}); FAOSTAT production offset ({FAOSTAT_YEARS[0]}-{FAOSTAT_YEARS[1]});",
    "% year-to-year r of log production with FAOSTAT as published and composed at the change year;",
    "% the finding ('throughout', 'from YYYY', or '--': FAOSTAT's label is not one year later than ours);",
    "% whether the crop is joined to FAOSTAT's next label by convention ('joined'). '--' = no series",
    "% or fewer than four shared years / changes. Column spec: l r rr r rr l l.",
]


def tex_signed(value):
    return "--" if is_missing(value) else f"{value:+.1f}"


for _, r in table.iterrows():
    if r["faostat_n_years"] == 0:
        continue                                       # the Supplement table is about FAOSTAT's label
    lines.append(" & ".join([
        tex_escape(r["name"]),
        tex_signed(r["icrisat_area_offset_pct"]),
        tex_signed(r["faostat_area_offset_pct_early"]),
        tex_signed(r["faostat_area_offset_pct_late"]),
        tex_signed(r["faostat_prod_offset_pct"]),
        "--" if is_missing(r["faostat_r"]) else f"{r['faostat_r']:.2f}",
        "--" if is_missing(r["faostat_r_shifted"]) else f"{r['faostat_r_shifted']:.2f}",
        r["faostat_label"] or "--",
        "joined" if r["faostat_next_label_join"] else "",
    ]) + r" \\")
SHIFT_TABLE_TEX.write_text("\n".join(lines) + "\n")
print(f"wrote {SHIFT_TABLE_TEX}")

# --- The Supplement's district-level agreement table body ------------------------------
lines = [
    "% Generated by analysis/national_comparison.py -- do not edit by hand.",
    "% One row per crop ICRISAT carries. For each of area, production and yield: the mean over",
    "% ICRISAT's 1966-frame districts of the Pearson r between the year-to-year changes of log",
    f"% value in this record (area-weighted onto that frame) and in ICRISAT, {ICRISAT_YEARS[0]}-{ICRISAT_YEARS[1]},",
    "% districts with at least eight changes and both records above the floors, suspected-defect",
    "% cells left out; n = districts. The last two columns are the median and interquartile",
    "% range of the yield r over districts. '--' = ICRISAT publishes no production (so no yield).",
    "% Column spec: l rr rr rr r r.",
]


def tex_r(value):
    return "--" if is_missing(value) else f"{value:.2f}"


for _, r in table[table["crop"].isin(icrisat_crops)].iterrows():
    if not any((r["crop"], vt) in district_r for vt in ("area", "production", "yield")):
        continue                                       # ICRISAT carries the crop but no district scored (gram: one shared year)
    cells = [tex_escape(r["name"])]
    for var_type in ("area", "production", "yield"):
        stat = district_r.get((r["crop"], var_type))
        cells += [tex_r(stat["mean_r"] if stat else np.nan), str(int(stat["n_districts"])) if stat else "--"]
    stat = district_r.get((r["crop"], "yield"))
    cells += [tex_r(stat["median_r"] if stat else np.nan),
              f"{stat['q25_r']:.2f}--{stat['q75_r']:.2f}" if stat and pd.notna(stat["q25_r"]) else "--"]
    lines.append(" & ".join(cells) + r" \\")
DISTRICT_TABLE_TEX.write_text("\n".join(lines) + "\n")
print(f"wrote {DISTRICT_TABLE_TEX}")

for path in (TABLE_CSV, TABLE_JSON, TABLE_TEX, SHIFT_TABLE_TEX, DISTRICT_TABLE_TEX):
    record(path, MANIFEST, stage="national_comparison")

# %% [markdown]
# ## 10. The FAOSTAT grids (Supplement figures)
#
# One panel per FAOSTAT crop: this record (black) against FAOSTAT at the year it
# publishes (green squares), joined as the table joins them (the crops in
# `faostat_next_label_crops` one label later, marked ‡ in the title). On the
# daggered crops, a dashed amber line draws FAOSTAT on this record's year from
# the change year T the label test found (the year after the dagger; a dagger
# alone means throughout): where it sits on the black line, the two records
# differ only in the year. **How that line starts.** Its first point is
# FAOSTAT's published value at T-1, the last year on which the two labellings
# agree, and every point from T on is FAOSTAT's value for the following year
# (FAOSTAT's Y+1 drawn at Y). The first segment, from FAOSTAT's T-1 to its T+1,
# is therefore the seam between the two labellings: it spans two FAOSTAT years,
# and it is the same seam change the label test scores at T. So the amber line
# always begins on a green square, by construction, and is a moved series only
# from its second point. A year the statistics leave out (a suspected
# defect) is drawn as an open circle off the line; a yield leaves out the years
# its area or its production leaves out. The pearl millet panel draws our three
# millets summed, as the table does; the yield grid divides national production
# by national area on both sides, so rice is paddy and coconut FAOSTAT's nut
# weight there too. Panels are in the order of the
# ICRISAT grids, so a crop sits in the same place in every comparison figure; the
# axis fits the data with a small margin, and the grey bar in the empty strip
# right of the data is 10% of our national mean over the ICRISAT years.

# %%
JOINED_MARK = "‡"                                # panel-title mark for the crops joined to FAOSTAT's next label


def plot_faostat_grid(measure, name, ylabel, scale=1e6):
    """One grid: `measure` is 'area', 'prod' or 'yield' (national production over national
    area, t/ha, on both sides); `name` the file stem (PAPER_FIGURES maps it to the
    manuscript's file name); values are divided by `scale` (1e6: ha -> Mha, t -> Mt)."""
    change_year = {r["crop"]: int(r["faostat_change_year"])
                   for _, r in table.iterrows() if r["faostat_dagger"] and pd.notna(r["faostat_change_year"])}
    joined_crops = set(faostat_next_label_crops)
    mark = LINES["faostat"].show and LINES["faostat_moved"].show   # the daggers belong to the dashed line

    def title(crop):
        text = display(crop) + (JOINED_MARK if crop in joined_crops else "")
        if mark and crop in change_year:
            text += f" {DAGGER}" + ("" if change_year[crop] == FAOSTAT_YEARS[0] else str(change_year[crop]))
        return text

    crops = comparison_grid_order(faostat_crops)
    fig, axes = pc.crop_grid(crops, ncol=GRID_NCOL, width=pc.W_FULL, panel_h=GRID_PANEL_H, ylabel=ylabel,
                             title_fn=title)
    for crop, ax in axes.items():
        drawn = []                                                  # what is on the axes, for the y-limit
        ref = reference_series("FAOSTAT", crop, measure)
        ref = ref[ref.index.to_series().between(*FAOSTAT_YEARS)]
        if len(ref):
            drawn.append(LINES["faostat"].plot(ax, ref.index, ref.values / scale))
        if crop in change_year and len(ref):                        # only where the finding stands
            # The composed series from T-1: its first point is FAOSTAT's published value
            # at T-1 (a green square), the rest FAOSTAT's Y+1 at Y. The first segment is
            # the seam between the labellings (see the markdown above): documented, deliberate.
            moved = composed(reference_series("FAOSTAT", crop, measure), change_year[crop])
            moved = moved[moved.index.to_series().between(change_year[crop] - 1, FAOSTAT_YEARS[1])]
            LINES["faostat_moved"].plot(ax, moved.index, moved.values / scale)   # not in `drawn`: the axis fits the published series
        ours = our_series_for("FAOSTAT", crop, measure)
        ours = ours[ours.index.to_series().between(*FAOSTAT_YEARS)]
        if len(ours):
            left_out = sorted(excluded_years(crop, "faostat", measure) & set(ours.index))
            line = ours.copy()
            line[left_out] = np.nan                                 # the line breaks at an excluded year
            drawn.append(LINES["ours"].plot(ax, line.index, line.values / scale))
            if left_out:
                drawn.append(LINES["excluded"].plot(ax, left_out, ours[left_out].values / scale))
            reference_level = ours[ours.index.to_series().between(*ICRISAT_YEARS)]
            level = (reference_level.mean() if len(reference_level) else ours.mean()) / scale
        else:
            level = ref.mean() / scale if len(ref) else 1.0
        pc.comparison_ylim(ax, *drawn)                              # fits the data; hidden lines (None) are skipped
        ax.set_xlim(FAOSTAT_YEARS[0] - 0.5, FAOSTAT_YEARS[1] + 0.5 + STRIP_YEARS)   # the strip holds the bar
        pc.discrepancy_scale_bar(ax, level, line=LINES["scale"], **SCALE_BAR)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=4))
    # The drawn series in one row above the grid. The panel-title marks (the dagger
    # with its change year, the double dagger, the millet sum) are explained in the
    # caption, not in the figure.
    pc.figure_legend(fig, axes.values(), LINES, loc=LEGEND_LOC, ncol=4)
    pc.save_figure(fig, name, fig_dir=OUT_FIG, lines=LINES)          # PDF + PNG, plus the manuscript copy
    plt.show()


plot_faostat_grid("area", "fig_faostat_area", "Area (Mha)")
plot_faostat_grid("prod", "fig_faostat_production", "Production (Mt)")
plot_faostat_grid("yield", "fig_faostat_yield", "Yield (t/ha)", scale=1)

# %% [markdown]
# ## 11. What can and cannot be said
#
# **Can be said.**
#
# * On the year each reference documents, which crops agree with which reference,
#   within 5% of planted area, and how closely the year-to-year changes of
#   production track (section 8 and the table); and, district by district on
#   ICRISAT's frame, how closely the year-to-year changes of yield track.
# * For the crops joined to FAOSTAT's next label, the join is a documented
#   convention (FAOSTAT dates at harvest; this record dates Whole Year rows at
#   sowing), not an inference from the fit. A user joining any Whole Year row of
#   a mixed-season crop to FAOSTAT should expect the same one-year difference.
# * For the daggered crops, FAOSTAT's label is one year later than the year this
#   record dates, throughout or from the change year the test names. That is an
#   observation about FAOSTAT's labels, which its documentation does not predict,
#   and is reported, not corrected; the dashed line in the grids draws it.
# * The suspected defects are left out by rule, from the release's own flag
#   column, so the statistics can be reproduced by anyone with the file.
#
# **Cannot be said, and is not claimed.**
#
# * A change year to better than its span: the change years whose reduction is
#   within `LABEL_TIE` of the best are in the CSV, and for some crops they cover
#   several years.
# * Any mechanism. FAOSTAT's flags stay "official" across the record and its item
#   codes are stable; we have not checked its reference-period metadata.
# * Anything about the crops marked "cannot tell".
# * That the three flagged cells are the only defects in the source tables: they
#   are the ones large enough to show in a national series.
