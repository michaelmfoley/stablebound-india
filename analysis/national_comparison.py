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
# **A reference's year is never changed.** Each reference is compared on the
# year axis it publishes, as a user of the two files would:
#
# | reference | publishes | how our record is summed to it |
# |---|---|---|
# | ICRISAT | the **agricultural year**, named by its first calendar year (2012 = 2012-13) | Rabi and Summer rows moved back one year, then summed: exact, because our rows carry the season |
# | FAOSTAT | one year per crop, which its methodology calls the **harvest year** | summed by our own year, and joined on the year as published |
#
# Where FAOSTAT's label and our harvest year turn out to disagree, that is
# reported as a finding (the shift test below), not moved.
#
# ## Two years left out of one statistic
#
# The medians and offsets use every year. The year-to-year correlation, which a
# single defective year can zero, leaves out:
#
# * **rice, agricultural 2012 / harvest 2013**: Odisha's Summer rice of 2012-13,
#   about thirty times its true size in the source tables (Usage Notes);
# * **every crop, harvest 2009 and 2010, FAOSTAT axis only**: Madhya Pradesh filed
#   all its 2009-10 tables as "Whole Year", so its Rabi harvests of 2010 sit at 2009
#   on the harvest-year axis: 2009 is too high and 2010 too low (wheat: 32.3 and
#   24.0 Mha around a record of about 28). On the agricultural-year axis the same
#   rows land in the right year, so ICRISAT's column is not affected.
#
# A crop with a crop-specific exclusion (rice) gets a second table row, *as
# published*, with every year in.
#
# ## Sections
# 1. Setup
# 2. Parameters
# 3. Our record on both year axes
# 4. The references, as published
# 5. The three statistics
# 6. The FAOSTAT shift test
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

# Inputs. The product is the released long form; the district-level R^2 comes from
# the ICRISAT figure notebook; the list of crops no reference carries comes from the
# district-level cross-validation CLI. The two reference files are found through
# pipeline/_paths.py like every other input.
PRODUCT = REPO / "out" / "06_stabilized" / "stats_aggregated.csv"
DISTRICT_METRICS = REPO / "out" / "figures" / "fig06_icrisat" / "metrics_by_crop.csv"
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
EARLY, LATE = (1998, 2010), (2018, 2022)   # the two windows of the shift test: before and after any plausible change
SHIFT_FROM = 2017                          # harvest year from which the correlation is also tried with FAOSTAT joined one year later
                                           #   (the year-by-year scan at the end of section 7 shows why: from 2017 most crops fit the next label)
SECOND_YEAR_SEASONS = ("Rabi", "Summer")   # our seasons harvested in the second calendar year of the agricultural year

# --- Floors and minimum counts ---------------------------------------------------
FLOOR_AREA_HA = 50_000      # a year below this on either side is too small for a percentage comparison
FLOOR_PROD_T = 50_000
MIN_YEARS_OFFSET = 4        # fewer shared years than this: no offset, no shift test
MIN_CHANGES_R = 4           # fewer year-to-year changes than this: no correlation

# --- The shift test ---------------------------------------------------------------
BOOT_N = 4000               # bootstrap draws
SEED = 20260831

# --- Agreement --------------------------------------------------------------------
AGREE_PCT = 5               # |median area offset| within this: the crop agrees with the reference (the groups)
BINS = {                    # the table's cell colours: (agree, partial) edges; beyond the second is "disagree"
    "offset": (5, 15),      # |median offset|, percent
    "r": (0.8, 0.5),        # year-to-year correlation, higher is better
    "r2": (0.9, 0.7),       # district-level R^2 against ICRISAT, higher is better
}
COLOUR_HEX = {"agree": "DDEFD9", "partial": "F7DFA4", "disagree": "F2A99F"}   # the LaTeX \definecolor tints

# --- Years the correlation leaves out (levels keep every year) --------------------
EXCLUDED_YEARS = {          # crop -> years on each axis; such a crop gets an "as published" row too
    "rice": {"harvest": {2013}, "agricultural": {2012}},   # Odisha Summer rice 2012-13
}
EXCLUDED_HARVEST_YEARS_ALL_CROPS = {2009, 2010}   # Madhya Pradesh's 2009-10 "Whole Year" filing puts its 2010 Rabi
                                                  #   harvests at 2009: both years are wrong on this axis (FAOSTAT only)

# --- Adjusted and convention cells -----------------------------------------------
MILLETS = ["bajra", "ragi", "small_millets"]   # FAOSTAT's single "Millet" item pools these; compared with their sum
MILLET_ROW = "bajra"                            # the table row whose FAOSTAT cells carry the summed comparison
GUR_FACTOR = 10                                 # ICRISAT reports sugarcane production as gur (jaggery), about a tenth of cane
LETTERS = {                                     # (reference, crop, measure) -> letter; the caption spells them out
    ("FAOSTAT", "rice", "prod"): "a",           # DES reports milled rice, FAOSTAT paddy (unit convention: no colour)
    ("FAOSTAT", "coconut", "prod"): "b",        # nut counts at 5000 per tonne here, fresh weight in FAOSTAT (no colour)
    ("FAOSTAT", "bajra", "area"): "c",          # our three millets summed against FAOSTAT's millet item (adjustment: colour kept)
    ("FAOSTAT", "bajra", "prod"): "c",
    ("ICRISAT", "sugarcane", "prod"): "d",      # ICRISAT's gur multiplied by GUR_FACTOR (adjustment: colour kept)
    ("ICRISAT", "potato", "prod"): "f",         # ICRISAT publishes no production for these (a letter on the dash)
    ("ICRISAT", "onion", "prod"): "f",
}
LETTERS_KEEP_COLOUR = {"c", "d"}                # adjustments keep their colour; unit conventions (a, b) do not
LETTER_TEXT = {
    "a": "DES reports milled rice, FAOSTAT paddy",
    "b": "nut counts converted at 5000 nuts per tonne here, fresh weight in FAOSTAT",
    "c": "FAOSTAT's single millet item pools pearl, finger and small millets; these cells compare our three summed "
         "(Maharashtra's 2010-11 total row filed as small millets is in the sum)",
    "d": f"ICRISAT reports sugarcane as gur (jaggery); this cell compares its production multiplied by {GUR_FACTOR}",
    "f": "ICRISAT publishes no production for potato and onion",
}
AS_PUBLISHED = "as published"                   # suffix of the second row of a crop in EXCLUDED_YEARS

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
SCALE_BAR = dict(frac=0.10, loc="lower left")   # the grey bar: 10% of our national mean over ICRISAT_YEARS
LEGEND_LOC = "outside upper center"             # one legend above the grid
DAGGER = "†"                               # panel-title mark: FAOSTAT's label a year later than our harvest year in LATE
LINES = {                                       # one switch per drawn series: LINES['faostat_earlier'].show = False hides it everywhere
    "ours":            pc.Line("this record (harvest year)", color=pc.C_OURS, lw=pc.LINE_OURS, zorder=5),
    "faostat":         pc.Line("FAOSTAT, year as published", color=pc.C_REF2, marker="s", ms=pc.MARKER_REF - 0.5,
                               lw=pc.LINE_REF, zorder=3),
    "faostat_earlier": pc.Line("FAOSTAT moved one year earlier (marked crops only)", color="#004D3A",
                               ls=(0, (2, 1.2)), lw=pc.LINE_REF + 0.2, zorder=4),
    "scale":           pc.Line(None, color=pc.C_SEAM),                                   # the 10% bar; frac/loc in SCALE_BAR
}
pc.lines_table(LINES)

# %% [markdown]
# ## 3. Our record on both year axes
#
# The product's long form carries one row per (stable unit, harvest year, season,
# variable). Summed nationally by its own year it is the harvest-year series;
# summed with Rabi and Summer moved back one year it is the agricultural-year
# series. Both are built here, in the open, and shown side by side for wheat.

# %%
product = pd.read_csv(PRODUCT, usecols=["year", "season", "variable", "value"])
parts = product["variable"].str.extract(r"^(?P<crop>.+)_(?P<measure>area_ha|production_mt)$")
product["crop"] = parts["crop"]
product["measure"] = parts["measure"].map({"area_ha": "area", "production_mt": "prod"})
product = product[product["measure"].notna()]                      # yield rows are not summable
product["harvest_year"] = product["year"].astype(int)
product["agricultural_year"] = (product["harvest_year"]
                                - product["season"].isin(SECOND_YEAR_SEASONS).astype(int))

# Harvest-year totals: the product's own year, within the analysis window.
in_window = product["harvest_year"].between(*YEARS)
ours_harvest = (product[in_window].groupby(["crop", "harvest_year", "measure"])["value"]
                .sum(min_count=1).unstack("measure"))
# Agricultural-year totals. The last agricultural year needs the next harvest
# year's Rabi rows, which the product does not carry, so it stops one year early.
complete = product["agricultural_year"].between(YEARS[0], YEARS[1] - 1)
ours_agricultural = (product[complete].groupby(["crop", "agricultural_year", "measure"])["value"]
                     .sum(min_count=1).unstack("measure"))
ours_harvest.index.names = ours_agricultural.index.names = ["crop", "year"]


def our_series(crop, axis, measure):
    """Our national series for one crop on one axis ('harvest' or 'agricultural'),
    indexed by year; empty if the product has no such crop."""
    totals = ours_harvest if axis == "harvest" else ours_agricultural
    if crop not in totals.index.get_level_values("crop"):
        return pd.Series(dtype=float)
    return totals.loc[crop][measure].dropna()


print(f"{ours_harvest.index.get_level_values('crop').nunique()} crops; harvest years "
      f"{ours_harvest.index.get_level_values('year').min()}-{ours_harvest.index.get_level_values('year').max()}, "
      f"agricultural years {ours_agricultural.index.get_level_values('year').min()}-"
      f"{ours_agricultural.index.get_level_values('year').max()}")
print("\nWheat area (Mha), the two axes side by side. Wheat is a Rabi crop, so the harvest-year "
      "series is the agricultural-year series one year later; the 2009/2010 step on the harvest "
      "axis is Madhya Pradesh's 2009-10 'Whole Year' filing:")
print(pd.DataFrame({"harvest year": our_series("wheat", "harvest", "area"),
                    "agricultural year": our_series("wheat", "agricultural", "area")}).loc[2007:2012].div(1e6).round(2))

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
    return table.loc[crop][measure].dropna()


def our_series_for(reference, crop, measure):
    """Our series on the reference's axis: agricultural year for ICRISAT, harvest year
    for FAOSTAT. FAOSTAT's millet item is met with our three millets summed."""
    axis = "agricultural" if reference == "ICRISAT" else "harvest"
    if reference == "FAOSTAT" and crop == MILLET_ROW:
        return pd.concat([our_series(m, axis, measure) for m in MILLETS], axis=1).sum(axis=1, min_count=1)
    return our_series(crop, axis, measure)


icrisat_crops = sorted(set(icrisat.index.get_level_values("crop")) & set(ours_harvest.index.get_level_values("crop")))
faostat_crops = sorted(set(faostat.index.get_level_values("crop")) & set(ours_harvest.index.get_level_values("crop")))
print(f"\n{len(icrisat_crops)} crops shared with ICRISAT, {len(faostat_crops)} with FAOSTAT")

# %% [markdown]
# ## 5. The three statistics
#
# * **median offset**: the median over the shared years of $100\,(\text{ours}/\text{reference} - 1)$,
#   negative when our total is below the reference;
# * **year-to-year $r$**: the Pearson correlation between the year-to-year changes of
#   $\log$ ours and $\log$ reference over consecutive shared years. Near 1 the two
#   records rise and fall together whatever their levels; a constant offset or a
#   shared trend does not affect it; a one-year misalignment destroys it;
# * **district $R^2$**: the fit of our district-level area to ICRISAT's over all
#   district-years, read from the ICRISAT figure notebook's metrics file.

# %%
def shared_years(ours, ref, years, floor):
    """The years both series carry inside `years`, both above `floor`, as a sorted two-column frame."""
    both = pd.DataFrame({"ours": ours, "ref": ref}).dropna()
    keep = both.index.to_series().between(*years) & (both["ours"] > floor) & (both["ref"] > floor)
    return both[keep].sort_index()


def median_offset(ours, ref, years, floor):
    """Median % offset of ours from the reference over the shared years; NaN below MIN_YEARS_OFFSET."""
    both = shared_years(ours, ref, years, floor)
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
    changes = year_to_year_changes(shared_years(ours, ref, years, floor), skip_years)
    if len(changes) < MIN_CHANGES_R or changes["ours"].std() == 0 or changes["ref"].std() == 0:
        return np.nan
    return round(float(changes["ours"].corr(changes["ref"])), 2)


district_metrics = pd.read_csv(DISTRICT_METRICS)
district_metrics = district_metrics[(district_metrics["source"] == "stable") & (district_metrics["var_type"] == "area")]
district_r2 = dict(zip(district_metrics["crop"], district_metrics["R2"].round(2)))

# A worked example: wheat against FAOSTAT, on the harvest year as published.
wheat, wheat_fao = our_series_for("FAOSTAT", "wheat", "area"), reference_series("FAOSTAT", "wheat", "area")
print(f"wheat vs FAOSTAT, area, {FAOSTAT_YEARS[0]}-{FAOSTAT_YEARS[1]}: median offset "
      f"{median_offset(wheat, wheat_fao, FAOSTAT_YEARS, FLOOR_AREA_HA):+.1f}%; year-to-year r "
      f"{year_to_year_r(wheat, wheat_fao, FAOSTAT_YEARS, FLOOR_AREA_HA):.2f} with every year, "
      f"{year_to_year_r(wheat, wheat_fao, FAOSTAT_YEARS, FLOOR_AREA_HA, EXCLUDED_HARVEST_YEARS_ALL_CROPS):.2f} "
      f"leaving out the changes touching {sorted(EXCLUDED_HARVEST_YEARS_ALL_CROPS)}")

# %% [markdown]
# ## 6. The FAOSTAT shift test
#
# On the harvest-year axis, does FAOSTAT's **next** label fit our year better than
# its own? For each crop and window the paired bootstrap compares the median
# absolute % error of FAOSTAT(Y) against our Y with that of FAOSTAT(Y+1) against
# our Y. "later" means the 95% interval of the difference is above zero; "same"
# below; "cannot tell" spans it. The LATE result is the dagger the figures carry;
# EARLY and LATE together give the verdict.
#
# A second, stricter test asks whether joining FAOSTAT one year later from
# `SHIFT_FROM` raises the year-to-year correlation significantly: those crops are
# starred in the table. The year-by-year scan at the end of section 7 is what
# justifies `SHIFT_FROM`.

# %%
rng = np.random.default_rng(SEED)


def one_year_earlier(ref):
    """FAOSTAT's value for Y+1 placed at Y: the series as it would read with its label moved one year earlier."""
    moved = ref.copy()
    moved.index = moved.index - 1
    return moved


def next_label_fits_better(ours, ref, years, floor):
    """'later', 'same' or 'cannot tell': whether FAOSTAT(Y+1) fits our harvest year Y better than FAOSTAT(Y)."""
    ours = ours[ours.index.to_series().between(*years) & (ours > floor)]
    ref = ref[ref > floor]
    error_same = (100 * (ours / ref.reindex(ours.index) - 1)).dropna()
    error_later = (100 * (ours / one_year_earlier(ref).reindex(ours.index) - 1)).dropna()
    both = error_same.index.intersection(error_later.index)
    if len(both) < MIN_YEARS_OFFSET:
        return "cannot tell"
    same, later = np.abs(error_same[both].values), np.abs(error_later[both].values)
    draws = rng.integers(0, len(both), size=(BOOT_N, len(both)))
    gain = np.median(same[draws], axis=1) - np.median(later[draws], axis=1)   # positive: the next label fits better
    lo, hi = np.percentile(gain, [2.5, 97.5])
    return "later" if lo > 0 else ("same" if hi < 0 else "cannot tell")


def verdict(early, late):
    """The label's behaviour in words, from the two windows; '' when the late window does not say 'later'."""
    if late != "later":
        return ""
    if early == "later":
        return "later throughout"
    if early == "same":
        return "later in recent years"
    return f"later in {LATE[0]}-{LATE[1]}; earlier undetermined"


def r_face_value_and_shifted(ours, ref, years, floor, skip_years=()):
    """Year-to-year r at face value, and with FAOSTAT joined one year later from SHIFT_FROM;
    a paired bootstrap over the changes says whether the second is significantly higher.
    Returns (r_face, r_shifted, lower 95% bound of the gain, significant)."""
    moved = one_year_earlier(ref)
    shifted = pd.concat([ref[ref.index < SHIFT_FROM], moved[moved.index >= SHIFT_FROM]]).sort_index()
    both = pd.DataFrame({"ours": ours, "ref": ref, "shifted": shifted}).dropna()
    keep = (both.index.to_series().between(*years) & (both["ours"] > floor)
            & (both["ref"] > floor) & (both["shifted"] > floor))
    changes = year_to_year_changes(both[keep].sort_index(), skip_years)
    if len(changes) < MIN_CHANGES_R:
        return np.nan, np.nan, np.nan, False
    o, f, s = changes["ours"].values, changes["ref"].values, changes["shifted"].values

    def corr(a, b):
        return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else np.nan

    gains = []
    for draw in rng.integers(0, len(o), size=(BOOT_N, len(o))):
        if o[draw].std() > 0 and f[draw].std() > 0 and s[draw].std() > 0:
            gains.append(corr(o[draw], s[draw]) - corr(o[draw], f[draw]))
    lower = float(np.percentile(gains, 2.5)) if gains else np.nan
    return round(corr(o, f), 2), round(corr(o, s), 2), round(lower, 2), bool(np.isfinite(lower) and lower > 0)


# %% [markdown]
# ## 7. One row per crop
#
# The loop below is the whole comparison. Every column of the CSV is assigned
# here by name, so a column can be traced back to one line.

# %%
def r_skip(crop, axis):
    """The years a crop's correlation leaves out on one axis."""
    years = set(EXCLUDED_YEARS.get(crop, {}).get(axis, set()))
    if axis == "harvest":
        years |= EXCLUDED_HARVEST_YEARS_ALL_CROPS
    return years


def letter(reference, crop, measure):
    return LETTERS.get((reference, crop, measure), "")


rows = []
for crop in sorted(set(icrisat_crops) | set(faostat_crops)):
    row = {"crop": crop, "name": display(crop)}

    # --- ICRISAT, on the agricultural year --------------------------------------
    ours_area, ref_area = our_series_for("ICRISAT", crop, "area"), reference_series("ICRISAT", crop, "area")
    ours_prod, ref_prod = our_series_for("ICRISAT", crop, "prod"), reference_series("ICRISAT", crop, "prod")
    row["icrisat_n_years"] = len(shared_years(ours_area, ref_area, ICRISAT_YEARS, FLOOR_AREA_HA))
    row["icrisat_area_offset_pct"] = median_offset(ours_area, ref_area, ICRISAT_YEARS, FLOOR_AREA_HA)
    row["icrisat_prod_offset_pct"] = median_offset(ours_prod, ref_prod, ICRISAT_YEARS, FLOOR_PROD_T)
    row["icrisat_r"] = year_to_year_r(ours_area, ref_area, ICRISAT_YEARS, FLOOR_AREA_HA, r_skip(crop, "agricultural"))
    row["icrisat_r_all_years"] = year_to_year_r(ours_area, ref_area, ICRISAT_YEARS, FLOOR_AREA_HA)
    row["icrisat_district_r2"] = district_r2.get(crop, np.nan) if crop in icrisat_crops else np.nan
    row["icrisat_prod_letter"] = letter("ICRISAT", crop, "prod")

    # --- FAOSTAT, on the harvest year as published --------------------------------
    ours_area, ref_area = our_series_for("FAOSTAT", crop, "area"), reference_series("FAOSTAT", crop, "area")
    ours_prod, ref_prod = our_series_for("FAOSTAT", crop, "prod"), reference_series("FAOSTAT", crop, "prod")
    row["faostat_n_years"] = len(shared_years(ours_area, ref_area, FAOSTAT_YEARS, FLOOR_AREA_HA))
    row["faostat_area_offset_pct"] = median_offset(ours_area, ref_area, FAOSTAT_YEARS, FLOOR_AREA_HA)
    row["faostat_area_offset_pct_early"] = median_offset(ours_area, ref_area, EARLY, FLOOR_AREA_HA)
    row["faostat_area_offset_pct_late"] = median_offset(ours_area, ref_area, LATE, FLOOR_AREA_HA)
    row["faostat_prod_offset_pct"] = median_offset(ours_prod, ref_prod, FAOSTAT_YEARS, FLOOR_PROD_T)
    row["faostat_r"] = year_to_year_r(ours_area, ref_area, FAOSTAT_YEARS, FLOOR_AREA_HA, r_skip(crop, "harvest"))
    row["faostat_r_all_years"] = year_to_year_r(ours_area, ref_area, FAOSTAT_YEARS, FLOOR_AREA_HA)
    (row["faostat_r_face"], row["faostat_r_shifted"], row["faostat_r_shift_gain_ci_lo"],
     row["faostat_shift_helps"]) = r_face_value_and_shifted(ours_area, ref_area, FAOSTAT_YEARS, FLOOR_AREA_HA,
                                                             r_skip(crop, "harvest"))
    row["faostat_next_label_early"] = next_label_fits_better(ours_area, ref_area, EARLY, FLOOR_AREA_HA)
    row["faostat_next_label_late"] = next_label_fits_better(ours_area, ref_area, LATE, FLOOR_AREA_HA)
    row["faostat_label"] = verdict(row["faostat_next_label_early"], row["faostat_next_label_late"])
    row["faostat_dagger"] = row["faostat_next_label_late"] == "later"
    row["faostat_area_letter"] = letter("FAOSTAT", crop, "area")
    row["faostat_prod_letter"] = letter("FAOSTAT", crop, "prod")

    # --- The second row, for a crop whose correlation leaves out its own years ---
    row["as_published_row"] = crop in EXCLUDED_YEARS
    row["r_skips"] = "; ".join(f"{axis} {sorted(ys)}" for axis, ys in EXCLUDED_YEARS.get(crop, {}).items())
    rows.append(row)

table = pd.DataFrame(rows)
# Blank the FAOSTAT columns of crops FAOSTAT does not carry, and vice versa, so a
# dash in the table means "no series" and never "no shared years".
no_fao = ~table["crop"].isin(faostat_crops)
table.loc[no_fao, ["faostat_next_label_early", "faostat_next_label_late", "faostat_label"]] = ""
table.loc[no_fao, ["faostat_dagger", "faostat_shift_helps"]] = False
table.loc[no_fao, "faostat_n_years"] = 0
table.loc[~table["crop"].isin(icrisat_crops), "icrisat_n_years"] = 0

print(table[["name", "icrisat_area_offset_pct", "icrisat_r", "faostat_area_offset_pct", "faostat_r",
             "faostat_r_shifted", "faostat_shift_helps", "faostat_next_label_early", "faostat_next_label_late",
             "faostat_label"]].to_string(index=False))

# The scan behind SHIFT_FROM. Among the crops that fit their own label in the early
# window ("same" above), the share whose national area is closer to FAOSTAT's NEXT
# label than to its own, by harvest year. The step to three quarters in 2017 is why
# the shifted correlation joins FAOSTAT one year later from that year.
fit_own_label_early = table.loc[table["faostat_next_label_early"] == "same", "crop"].tolist()
scan = {}
for year in range(2006, FAOSTAT_YEARS[1]):
    fits_next = total = 0
    for crop in fit_own_label_early:
        ours, ref = our_series_for("FAOSTAT", crop, "area"), reference_series("FAOSTAT", crop, "area")
        if year in ours.index and year in ref.index and (year + 1) in ref.index and ours[year] > FLOOR_AREA_HA:
            total += 1
            fits_next += abs(ours[year] / ref[year + 1] - 1) < abs(ours[year] / ref[year] - 1)
    scan[year] = {"share_fitting_next_label": round(fits_next / total, 2) if total else np.nan, "n_crops": total}
print(f"\ncrops fitting their own label in {EARLY[0]}-{EARLY[1]}: {', '.join(fit_own_label_early)}")
print("share of them whose area is closer to the NEXT label than to its own, by harvest year:")
print(pd.DataFrame(scan).T.to_string())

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
groups["fao_label_later_throughout"] = table.loc[table["faostat_label"] == "later throughout", "name"].tolist()
groups["fao_label_later_recent"] = table.loc[table["faostat_label"] == "later in recent years", "name"].tolist()
groups["fao_label_later_undetermined"] = table.loc[table["faostat_label"].str.contains("earlier undetermined", na=False), "name"].tolist()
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
    millet_check[measure] = median_offset(our_series_for("FAOSTAT", MILLET_ROW, measure), ref, FAOSTAT_YEARS, floor)
    millet_check[f"{measure}_bajra_alone"] = median_offset(our_series(MILLET_ROW, "harvest", measure), ref, FAOSTAT_YEARS, floor)

shift_helps = {r["crop"]: {"name": r["name"], "r_face": r["faostat_r"], "r_shifted": r["faostat_r_shifted"],
                           "gain_ci_lo": r["faostat_r_shift_gain_ci_lo"]}
               for _, r in table.iterrows() if r["faostat_shift_helps"]}
summary = {
    "conventions": {"ours": "harvest year: Kharif, Autumn, Winter, Whole Year at the first calendar year of the "
                            "agricultural year; Rabi and Summer at the second",
                    "ICRISAT": "agricultural year as published; our seasons summed to it",
                    "FAOSTAT": "year as published, taken as the harvest year; joined on our harvest year"},
    "windows": {"analysis": YEARS, "icrisat": ICRISAT_YEARS, "faostat": FAOSTAT_YEARS, "early": EARLY, "late": LATE},
    "shift_from": SHIFT_FROM,
    "floors": {"area_ha": FLOOR_AREA_HA, "prod_t": FLOOR_PROD_T, "min_years_offset": MIN_YEARS_OFFSET,
               "min_changes_r": MIN_CHANGES_R},
    "agree_pct": AGREE_PCT,
    "bins": BINS,
    "colour_hex": COLOUR_HEX,
    "letters": LETTER_TEXT,
    "letters_keep_colour": sorted(LETTERS_KEEP_COLOUR),
    "excluded_years": {**{c: {axis: sorted(ys) for axis, ys in v.items()} for c, v in EXCLUDED_YEARS.items()},
                       "all_crops_harvest_axis": sorted(EXCLUDED_HARVEST_YEARS_ALL_CROPS)},
    "as_published_rows": sorted(EXCLUDED_YEARS),
    "millet_sum_vs_faostat_pct": millet_check,
    "sugarcane_gur": {"factor": GUR_FACTOR, "ratio_min": round(float(gur_ratio.min()), 1),
                      "ratio_max": round(float(gur_ratio.max()), 1), "ratio_median": round(float(gur_ratio.median()), 1)},
    "fao_shift_helps": shift_helps,
    "fao_label": {r["name"]: r["faostat_label"] for _, r in table.iterrows() if r["faostat_label"]},
    "next_label_scan": {str(y): v for y, v in scan.items()},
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
    """'agree', 'partial' or 'disagree' for a value of the given kind ('offset', 'r', 'r2'); None if missing."""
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


def tex_row(name, r, icrisat_r, faostat_r, starred):
    """One table row: crop; ICRISAT area, production, r, district R^2; FAOSTAT area, production, r."""
    cells = [tex_escape(name),
             tex_cell(r["icrisat_area_offset_pct"], "offset"),
             tex_cell(r["icrisat_prod_offset_pct"], "offset", r["icrisat_prod_letter"]),
             tex_cell(icrisat_r, "r"),
             tex_cell(r["icrisat_district_r2"], "r2"),
             tex_cell(r["faostat_area_offset_pct"], "offset", r["faostat_area_letter"]),
             tex_cell(r["faostat_prod_offset_pct"], "offset", r["faostat_prod_letter"]),
             tex_cell(faostat_r, "r", starred=starred)]
    return " & ".join(cells) + r" \\"


lines = [
    "% Generated by analysis/national_comparison.py -- do not edit by hand.",
    "% Columns: crop; ICRISAT median offset of our national area and production (%,",
    f"% agricultural year, {ICRISAT_YEARS[0]}-{ICRISAT_YEARS[1]}), year-to-year r of log area, district R^2 of area;",
    f"% FAOSTAT median offset of area and production (%, harvest year as published, {FAOSTAT_YEARS[0]}-{FAOSTAT_YEARS[1]})",
    f"% and the same r, starred where joining FAOSTAT one year later from {SHIFT_FROM} raises it",
    "% significantly (paired bootstrap; the raised values are the \\FaoShiftHelps macro).",
    f"% Cell colour = agreement bin: |offset| <= {BINS['offset'][0]} / {BINS['offset'][1]}%; r >= {BINS['r'][0]} / {BINS['r'][1]}; "
    f"R^2 >= {BINS['r2'][0]} / {BINS['r2'][1]}.",
    "% Letters: " + "; ".join(f"{k}: {v}" for k, v in LETTER_TEXT.items()),
    f"% The correlations leave out the changes touching harvest {sorted(EXCLUDED_HARVEST_YEARS_ALL_CROPS)} on the FAOSTAT axis",
    "% (Madhya Pradesh's 2009-10 Whole Year filing) and, per crop, " + "; ".join(
        f"{c}: {v}" for c, v in EXCLUDED_YEARS.items()) + f"; such a crop gets an italic '{AS_PUBLISHED}' row.",
    "% '--' = no series, or too few shared years. Column spec: l rrrr|rrr. Preamble needs",
    "% \\usepackage[table]{xcolor} and:",
] + [f"%   \\definecolor{{cv{name.capitalize()}}}{{HTML}}{{{hexv}}}" for name, hexv in COLOUR_HEX.items()]
last_label = None
for _, r in table.iterrows():
    label = GROUP_LABEL[r["group"]]
    if label != last_label:
        lines.append(f"\\addlinespace[2pt]\\multicolumn{{8}}{{@{{}}l}}{{\\textit{{{tex_escape(label)}}}}} \\\\")
        last_label = label
    lines.append(tex_row(r["name"], r, r["icrisat_r"], r["faostat_r"], bool(r["faostat_shift_helps"])))
    if r["as_published_row"]:
        # The same crop with every year in; the shift test is not re-run for it.
        lines.append(tex_row(f"\\textit{{{tex_escape(r['name'])}, {AS_PUBLISHED}}}", r,
                             r["icrisat_r_all_years"], r["faostat_r_all_years"], False))
TABLE_TEX.write_text("\n".join(lines) + "\n")
print(f"wrote {TABLE_TEX} ({len(table)} crops)")

# --- The Supplement's year-label table body -------------------------------------------
lines = [
    "% Generated by analysis/national_comparison.py -- do not edit by hand.",
    "% Columns: crop; ICRISAT median area offset (%, agricultural year, "
    f"{ICRISAT_YEARS[0]}-{ICRISAT_YEARS[1]}); FAOSTAT median area offset at the year as published,",
    f"% early ({EARLY[0]}-{EARLY[1]}) and late ({LATE[0]}-{LATE[1]}); FAOSTAT production offset ({FAOSTAT_YEARS[0]}-{FAOSTAT_YEARS[1]});",
    "% whether FAOSTAT's next label fits our harvest year better than its own, early and late",
    "% (paired bootstrap on |% error|: later / same / n.d.); the verdict. '--' = no series or",
    "% fewer than four shared years. Column spec: l r rr r rr l.",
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
        r["faostat_next_label_early"].replace("cannot tell", "n.d."),
        r["faostat_next_label_late"].replace("cannot tell", "n.d."),
        r["faostat_label"] or "--",
    ]) + r" \\")
SHIFT_TABLE_TEX.write_text("\n".join(lines) + "\n")
print(f"wrote {SHIFT_TABLE_TEX}")

for path in (TABLE_CSV, TABLE_JSON, TABLE_TEX, SHIFT_TABLE_TEX):
    record(path, MANIFEST, stage="national_comparison")

# %% [markdown]
# ## 10. The FAOSTAT grids (Supplement figures)
#
# One panel per FAOSTAT crop, on the harvest year: this record (black) against
# FAOSTAT at the year it publishes (green squares), joined with no shift. On the
# daggered crops only, a dark dotted copy of FAOSTAT moved one year earlier is
# added: where it sits on the black line, FAOSTAT's label is a year later than
# the harvest this record dates. The pearl millet panel draws our three millets
# summed, as the table does. Panels are in the order of the ICRISAT grids, so a
# crop sits in the same place in every comparison figure; the axis starts at
# zero and the grey bar is 10% of our national mean over the ICRISAT years.

# %%
def plot_faostat_grid(measure, name, ylabel, scale=1e6):
    """One grid: `measure` is 'area' or 'prod'; `name` the file stem (PAPER_FIGURES maps it
    to the manuscript's file name); values are divided by `scale` (1e6: ha -> Mha, t -> Mt)."""
    dagger_crops = set(table.loc[table["faostat_dagger"], "crop"])
    mark = LINES["faostat"].show                                    # the daggers belong to the FAOSTAT line
    crops = comparison_grid_order(faostat_crops)
    fig, axes = pc.crop_grid(crops, ncol=GRID_NCOL, width=pc.W_FULL, panel_h=GRID_PANEL_H, ylabel=ylabel,
                             title_fn=lambda c: display(c) + (DAGGER if mark and c in dagger_crops else ""))
    for crop, ax in axes.items():
        drawn = []                                                  # what is on the axes, for the y-limit
        ref = reference_series("FAOSTAT", crop, measure)
        ref = ref[ref.index.to_series().between(*FAOSTAT_YEARS)]
        if len(ref):
            drawn.append(LINES["faostat"].plot(ax, ref.index, ref.values / scale))
        if crop in dagger_crops and len(ref):                       # only where the shift is claimed
            moved = one_year_earlier(reference_series("FAOSTAT", crop, measure))
            moved = moved[moved.index.to_series().between(*FAOSTAT_YEARS)]
            LINES["faostat_earlier"].plot(ax, moved.index, moved.values / scale)   # not in `drawn`: the axis fits the published series
        ours = our_series_for("FAOSTAT", crop, measure)
        if len(ours):
            drawn.append(LINES["ours"].plot(ax, ours.index, ours.values / scale))
            reference_level = ours[ours.index.to_series().between(*ICRISAT_YEARS)]
            level = (reference_level.mean() if len(reference_level) else ours.mean()) / scale
        else:
            level = ref.mean() / scale if len(ref) else 1.0
        if crop == MILLET_ROW and LINES["ours"].show:
            ax.text(0.97, 0.05, "three millets summed", transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=pc.TICK_SIZE - 0.5, color=pc.C_SEAM)
        pc.comparison_ylim(ax, *drawn)                              # zero-based; hidden lines (None) are skipped
        pc.discrepancy_scale_bar(ax, level, line=LINES["scale"], **SCALE_BAR)
        ax.set_xlim(FAOSTAT_YEARS[0] - 0.5, FAOSTAT_YEARS[1] + 0.5)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=4))
    note = [(pc.Line(None).handle(ls="none"),
             f"{DAGGER} FAOSTAT's label is one year later than this record's harvest year in {LATE[0]}–{LATE[1]}")
            ] if mark else []
    pc.figure_legend(fig, axes.values(), LINES, extra=note, loc=LEGEND_LOC, ncol=2)
    pc.save_figure(fig, name, fig_dir=OUT_FIG, lines=LINES)          # PDF + PNG, plus the manuscript copy
    plt.show()


plot_faostat_grid("area", "fig_faostat_area", "Area (Mha)")
plot_faostat_grid("prod", "fig_faostat_production", "Production (Mt)")

# %% [markdown]
# ## 11. What can and cannot be said
#
# **Can be said.**
#
# * On the year each reference publishes, which crops agree with which reference,
#   within 5% of planted area, and how closely the year-to-year changes track
#   (section 8 and the table).
# * For the daggered crops, FAOSTAT's label is one year later than the harvest
#   year this record dates in 2018–2022; for the "throughout" crops it was always
#   so. The "throughout" set is dominated by long-duration crops filed as "Whole
#   Year" in the source tables (sugarcane, banana, coconut, cassava, ginger, sweet
#   potato), which our convention dates at the agricultural start year while
#   FAOSTAT dates them at harvest, mostly in the next calendar year. A user
#   joining those crops to FAOSTAT should add one year to our label.
# * Two defects of the source tables show only on one axis each: Odisha's Summer
#   rice of 2012-13 on both, Madhya Pradesh's 2009-10 "Whole Year" filing only on
#   the harvest-year axis.
#
# **Cannot be said, and is not claimed.**
#
# * Any single year at which FAOSTAT's practice changed, to better than a few
#   years; `SHIFT_FROM` is a working choice justified by the scan, not a finding.
# * Any mechanism. FAOSTAT's flags stay "official" across the record and its item
#   codes are stable; we have not checked its reference-period metadata.
# * Anything about the crops marked "cannot tell".
