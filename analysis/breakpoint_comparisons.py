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
# # Breakpoint comparisons: ICRISAT, the ICRISAT extension, and production
#
# This notebook adds four measurements to the paper's breakpoint analysis. Each one is made
# twice, once for planted area and once for production.
#
# 1. **Breakpoint rate against ICRISAT.** How many breakpoints per data point does ICRISAT's
#    District Level Database have compared with StableBound-India? ICRISAT is itself a
#    sort of stable-boundary record. It sums every district created after 1966 back into its 1966
#    parent, either through direct aggregation or by area weighting, so its 311 districts are larger than StableBound-India's 1997 stable groups. The
#    comparison runs in two steps:
#    1. StableBound-India statistics on its stable groups, against StableBound-India statistics area-weighted onto ICRISAT's 1966 districts. The crop production statistics are the same, so only the size of the units changes and area-weighting introduces some biases.
#    2. StableBound-India statistics on ICRISAT's districts, against ICRISAT statistics on ICRISAT districts. The districts, years and crops are the same and only the source of the statistics changes.
# 2. **ICRISAT's event-to-background ratio.** fig08 compares the breakpoint rate within one year
#    of a boundary-change event with the rate in all other years of the same series for StableBound-India and name-matched series. This notebook computes that ratio for ICRISAT, for StableBound-India on ICRISAT's districts, and for StableBound-India's stable groups on the same events from the relationship table that occuring during the years both records cover (1998 - 2017).
#    Section 2b (added 2026-11-22) scores name-matched series, StableBound-India's stable groups
#    and ICRISAT on one matched sample of events, crops and years.
# 3. **The extension seam.** The ICRISAT extension appends StableBound-India's 2018-2021 values
#    to ICRISAT's 1966-2017 record without adjustment. The same breakpoint ratio measured across the point of splicing shows whether the splice adds breakpoints.
#    Section 3b splits that ratio by how whole stable groups fill each ICRISAT district (identical,
#    folding back exactly, same name with a changed shape, apportioned by area), by district and
#    by state, and tests whether neighbouring districts have similar values.
# 4. **Production for the adaptive coarsening figure (fig09).** fig09 counts breakpoints in
#    planted area for polygons merged at each coarsening threshold q. This notebook counts them
#    in production for the same polygons.
#
# **Inputs.**
# - `out/06_stabilized/`: the stable product (`stats_aggregated.csv`), `remap.json` and the 1997
#   stable groups' geometry (`stable_1997.geojson`), from pipeline stage 06.
# - `out/05_model_inputs/lineage.csv`: the boundary-change events, from stage 05.
# - `out/05_model_inputs/crop_stats_long.csv`: the district statistics, for the name-matched
#   series of section 2b (added 2026-11-22).
# - ICRISAT's published district table and its 1966 district shapefile, found through
#   `pipeline/_paths.py` (`icrisat_stats`, `icrisat_shapefile`).
# - Three files written by `figures/fig06_icrisat_comparison.py` in `out/figures/fig06_icrisat/`:
#   StableBound-India on ICRISAT's districts for 1998-2017 and for 2018-2021, and the extension.
# - fig09's cache of adaptive polygons, `analysis/adaptive/breakpoint_counts_1997_2022.csv`,
#   which lists every polygon's member stable groups at each q.
# - For the district names of section 3b: `out/06_stabilized/name_history.csv`,
#   `out/05_model_inputs/baseline.csv`, the modern shapefile (`modern_shapefile`), and fig06's
#   `overlay_coverage_stable.csv`, which checks the overlay.
#
# **Output.** `out/09_breakpoint_comparisons/numbers.json`, read by
# `figures/fig09_breakpoint_rate.py` (the ICRISAT reference lines),
# `pipeline/07_paper_stats.py` (the paper's macros) and `figures/icrisat_seam_maps.py` (the
# district-type and seam maps). Nothing else is written, and nothing is cached: the BEAST runs
# take about 20 minutes.
#
# **Steps.** Parameters; load inputs; build every series as one long table; overlay the stable
# groups on ICRISAT's districts; choose the series each comparison uses; run BEAST; compute the
# four measurements; write the numbers.
#
# **Design choices.**
# - BEAST runs with the paper's settings (seed 1, gaps filled by interpolation), and a year is a
#   breakpoint when its posterior exceeds 0.9.
# - All comparisons with ICRISAT use agricultural years 1998-2017, the years both records cover.
# - Every comparison scores the same crops in the same places; the section "Choose the series"
#   explains how.
# - Crops are selected on area, and production is scored on the same series wherever production
#   was reported, so the two variables are compared like for like.

# %%
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Find the repository root from this file's location (or the working directory when run as a
# notebook), so the notebook runs from any directory.
try:
    _START = Path(__file__).resolve().parent
except NameError:                                  # notebook: no __file__
    _START = Path.cwd().resolve()
REPO = next(p for p in (_START, *_START.parents) if (p / "pipeline" / "_paths.py").exists())
sys.path.insert(0, str(REPO / "pipeline"))
from _paths import ensure_proj, require, resolve_root   # noqa: E402

# PROJ must point at this environment's database before geopandas loads (see pipeline/_paths.py).
ensure_proj()
import geopandas as gpd   # noqa: E402

import stablebound   # noqa: E402
from stablebound import analyze_breakpoints   # noqa: E402
from stablebound.breakpoint import DEFAULT_MCMC_SEED   # noqa: E402

ROOT, LAYOUT = resolve_root(os.environ.get("SBI_DATA_ROOT"))

# %% [markdown]
# ## Parameters
#
# Values tagged `# EDIT` can be changed; the rest repeat settings of other notebooks and should
# stay in step with them.

# %%
VARIABLES = ["area", "production"]        # every measurement is made for both
THRESHOLD = 0.9                           # a year is a breakpoint when its BEAST posterior exceeds this (paper: 0.9)
THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]   # fig08's sensitivity axis, for the event ratios
FIG09_CROPS = ["rice", "wheat", "sugarcane"]   # the crops of fig09
TOP_N = 3                                 # crops per district in the second crop set (paper: 3)
MIN_YEARS_FIG09 = 5                       # shortest series kept for the fig09 crops, as in fig09
MIN_YEARS_TOP = 8                         # shortest series kept elsewhere, as in the attribution and fig08
EVENT_WINDOW = 1                          # years on either side of an event that count as "at the event" (paper: 1)
OVERLAP = (1998, 2017)                    # agricultural years covered by both StableBound-India and ICRISAT
EXTENSION_END = 2021                      # last agricultural year of the ICRISAT extension
SEAM_YEAR = 2018                          # first agricultural year the extension takes from StableBound-India
STEP_YEARS = (2016, 2017)                 # ICRISAT's last years, used to measure the size of the step at the seam
NEST_SHARE = 0.9                          # a stable group nests in a 1966 district when this share of its area lies there   # EDIT
EVENT_SHARE = 0.1                         # a 1966 district takes a stable group's events when this share of the group lies there   # EDIT
COVERAGE_SHARE = 0.5                      # a stable group is inside ICRISAT's coverage when this share of it lies in ICRISAT's districts   # EDIT
GUR_FACTOR = 10                           # ICRISAT reports sugarcane production as gur, about a tenth of cane (fig06's ICR_SCALED)
EQUAL_AREA_CRS = "ESRI:102028"            # India Lambert azimuthal equal-area, as in fig06
N_BOOT, BOOT_SEED = 500, 0                # resamples of units for the 95% intervals, as in fig08
# Section 3b, the seam by district type.
SLIVER_SHARE = 0.02                       # a partial stable group supplying less than this share of a district's land is a digitizing sliver   # EDIT
SLIVER_SENSITIVITY = [0.01, 0.02, 0.05]   # the sliver shares whose type counts are also reported
IOU_SHARE = 0.9                           # an identical district and its stable group overlap at least this much (intersection over union)   # EDIT
CORE_SHARE = 0.5                          # a same-name district gets at least this share of its land from its matching stable group   # EDIT
PRIOR_POINTS = None                       # data points at the national rate added to each district's rate; None = the median district's   # EDIT
MIN_PAIRS_MAP = 5                         # a district needs this many series for a value on the maps   # EDIT
MIN_STATE_DISTRICTS = 3                   # a state needs this many districts for a pooled value
TOUCH_TOLERANCE = 100                     # metres; districts this close count as neighbours for Moran's I
N_PERMUTATIONS = 999                      # shuffles for the Moran's I p-value

FIG06 = REPO / "out" / "figures" / "fig06_icrisat"
STABLE_DIR = REPO / "out" / "06_stabilized"
OUT_DIR = REPO / "out" / "09_breakpoint_comparisons"

# %% [markdown]
# ## Load the inputs
#
# fig06 must have run first, because three inputs are its outputs. If they are missing the
# notebook stops and says so.

# %%
fig06_files = {
    "overlap": FIG06 / f"ours_overlap_{OVERLAP[0]}_{OVERLAP[1]}_long.csv",
    "apportioned": FIG06 / f"ours_apportioned_{OVERLAP[1] + 1}_{EXTENSION_END}_long.csv",
    "extension": FIG06 / f"icrisat_extended_1966_{EXTENSION_END}_raw.csv",
    "metrics": FIG06 / "metrics_by_crop.csv",
}
missing = [str(p) for p in fig06_files.values() if not p.exists()]
if missing:
    raise SystemExit("missing fig06 outputs: run figures/fig06_icrisat_comparison.py first.\n  "
                     + "\n  ".join(missing))

# The stable product, one row per (stable group, year, season, variable).
stable_stats = pd.read_csv(STABLE_DIR / "stats_aggregated.csv",
                           usecols=["year", "season", "variable", "stable_id", "value", "late_reporting"],
                           low_memory=False)
remap = json.loads((STABLE_DIR / "remap.json").read_text())          # district id -> stable group id
stable_geometry = gpd.read_file(STABLE_DIR / "stable_1997.geojson")[["stable_id", "geometry"]]
stable_ids_with_geometry = set(stable_geometry["stable_id"])

# ICRISAT's table (one wide row per district and year) and its 1966 districts. The shapefile
# carries the district code in `Code`.
icrisat_wide = pd.read_csv(require("icrisat_stats", ROOT, LAYOUT, what="ICRISAT apportioned statistics"))
icrisat_geometry = gpd.read_file(require("icrisat_shapefile", ROOT, LAYOUT, what="ICRISAT 1966 districts"))
icrisat_geometry = icrisat_geometry.assign(unit=icrisat_geometry["Code"].astype(int))[["unit", "geometry"]]

# fig06's outputs: the extension, and StableBound-India on ICRISAT's districts in two windows.
extension_wide = pd.read_csv(fig06_files["extension"])
ours_on_frame = pd.concat([pd.read_csv(fig06_files["overlap"]), pd.read_csv(fig06_files["apportioned"])],
                          ignore_index=True)
crop_agreement = pd.read_csv(fig06_files["metrics"])

lineage = pd.read_csv(REPO / "out" / "05_model_inputs" / "lineage.csv")
adaptive_cache = pd.read_csv(require("adaptive_out", ROOT, LAYOUT) / "breakpoint_counts_1997_2022.csv")

# fig06's long files pair each ICRISAT column prefix with a StableBound-India crop name. This
# pairing is the crop key for every comparison below. Jowar appears under SORGHUM and under its
# Kharif and Rabi parts; only the SORGHUM total is used, so jowar is counted once.
SORGHUM_PARTS = {"KHARIF SORGHUM", "RABI SORGHUM"}
ours_on_frame = ours_on_frame[~ours_on_frame["icr_prefix"].isin(SORGHUM_PARTS)]
PREFIX_TO_CROP = dict(ours_on_frame[["icr_prefix", "crop"]].drop_duplicates().itertuples(index=False))
SHARED_CROPS = set(PREFIX_TO_CROP.values())
print(f"{len(SHARED_CROPS)} crops carried by both StableBound-India and ICRISAT")

# %% [markdown]
# ## Build the series
#
# Every series is a long table of `unit`, `crop`, `year` and `value`, with area in 1000 ha and
# production in 1000 tonnes, ICRISAT's units. A unit is a stable group id for StableBound-India's
# stable groups and an ICRISAT district code for everything on ICRISAT's districts.
#
# ICRISAT labels years by agricultural year (July to June, named by its first calendar year).
# StableBound-India's Rabi and Summer harvests therefore move back one year before any comparison
# with ICRISAT. fig09 itself uses harvest years, so one stable-group series keeps them for the
# check against fig09.
#
# ICRISAT codes missing values as -1, and crops not grown in a particular district receive zeros
# for their area, production, and yield. Both -1 and 0 values are treated as missing so that
# ICRISAT's breakpoint rate is counted with the same base as StableBound-India, which has no rows
# for crops a unit does not grow.
#
# ICRISAT reports sugarcane production as gur. StableBound-India's sugarcane production on
# ICRISAT's districts is divided by `GUR_FACTOR` so that it is in ICRISAT's units, as fig06 does
# for the extension. A constant factor does not change a series' breakpoints, so this matters only
# for the size of the step at the seam and for checking the extension against the control.

# %%
VARIABLE_SUFFIX = {"area": "_area_ha", "production": "_production_mt"}            # stable product names
ICRISAT_SUFFIX = {"area": " AREA (1000 ha)", "production": " PRODUCTION (1000 tons)"}   # ICRISAT column names


def stable_series(variable, agricultural_year):
    """StableBound-India on its 1997 stable groups: one annual value per (stable group, crop, year).

    Late-reporting rows (a district that kept reporting after its lineage event) move into the
    stable group the district belongs to, and seasons are summed, as in the adaptive coarsening
    experiment behind fig09. With agricultural_year=True, Rabi and Summer harvests move back one
    year to ICRISAT's convention. Values are divided by 1000 into ICRISAT's units.
    """
    df = stable_stats[stable_stats["variable"].str.endswith(VARIABLE_SUFFIX[variable])].copy()
    late = df["late_reporting"].astype(str).str.lower().eq("true")
    df.loc[late, "stable_id"] = df.loc[late, "stable_id"].map(remap)
    df = df[df["stable_id"].isin(stable_ids_with_geometry)]      # fig09 keeps only groups with a polygon
    if agricultural_year:
        df["year"] -= df["season"].isin(["Rabi", "Summer"]).astype(int)
    df["crop"] = df["variable"].str.removesuffix(VARIABLE_SUFFIX[variable])
    annual = df.groupby(["stable_id", "crop", "year"], as_index=False)["value"].sum(min_count=1)
    annual["value"] /= 1000
    return annual.rename(columns={"stable_id": "unit"}).dropna(subset=["value"])


def icrisat_series(wide, variable):
    """An ICRISAT-style wide table (ICRISAT itself, or the extension) as a long table.

    Only the shared crops are kept, and only positive values, which drops ICRISAT's -1 and 0
    codes. Potato and onion have no production columns in ICRISAT and drop out of production.
    """
    columns = {f"{prefix}{ICRISAT_SUFFIX[variable]}": crop for prefix, crop in PREFIX_TO_CROP.items()
               if f"{prefix}{ICRISAT_SUFFIX[variable]}" in wide.columns}
    long = wide.melt(id_vars=["Dist Code", "Year"], value_vars=list(columns), value_name="value")
    long["crop"] = long["variable"].map(columns)
    long = long.rename(columns={"Dist Code": "unit", "Year": "year"})
    long = long.loc[long["value"] > 0, ["unit", "crop", "year", "value"]]
    return long.astype({"unit": int})


def frame_series(variable):
    """StableBound-India area-weighted onto ICRISAT's 1966 districts, from fig06's long files.

    Sugarcane production is converted to gur so it is in ICRISAT's units.
    """
    df = ours_on_frame[ours_on_frame["var_type"] == variable].rename(columns={"Dist Code": "unit"})
    df = df.loc[df["value"] > 0, ["unit", "crop", "year", "value"]].astype({"unit": int})
    if variable == "production":
        df.loc[df["crop"] == "sugarcane", "value"] /= GUR_FACTOR
    return df


def within(df, first, last):
    """Rows of a long table whose year lies in [first, last]."""
    return df[df["year"].between(first, last)]


# SERIES[variable][record] -> long table. The record names are used throughout the notebook.
SERIES = {}
for variable in VARIABLES:
    icrisat = icrisat_series(icrisat_wide, variable)
    frame = frame_series(variable)
    extension = icrisat_series(extension_wide, variable)
    SERIES[variable] = {
        "stable_harvest_year": within(stable_series(variable, False), 1997, 2022),   # fig09's convention
        "stable": within(stable_series(variable, True), *OVERLAP),
        "icrisat_frame": within(frame, *OVERLAP),        # StableBound-India on ICRISAT's districts
        "icrisat": within(icrisat, *OVERLAP),
        "icrisat_full": within(icrisat, 1966, OVERLAP[1]),
        "extension": within(extension, OVERLAP[0], EXTENSION_END),
        "control": within(frame, OVERLAP[0], EXTENSION_END),   # the extension's districts and years, one source
    }

    # Two checks on the extension. Up to 2017 it must carry ICRISAT's published values unchanged.
    # From 2018 it must carry StableBound-India's values on ICRISAT's districts, which the control
    # holds; the extension rounds them to two decimals. For production this also confirms that the
    # extension's sugarcane is in gur.
    s = SERIES[variable]
    before = within(s["extension"], *OVERLAP).merge(s["icrisat"], on=["unit", "crop", "year"], how="outer")
    assert np.allclose(before["value_x"], before["value_y"], equal_nan=True), \
        f"{variable}: the extension differs from ICRISAT before the seam"
    after = within(s["extension"], SEAM_YEAR, EXTENSION_END).merge(
        within(s["control"], SEAM_YEAR, EXTENSION_END), on=["unit", "crop", "year"], how="inner")
    assert np.allclose(after["value_x"], after["value_y"], atol=0.006), \
        f"{variable}: the extension's spliced years differ from StableBound-India's values"

for variable in VARIABLES:
    print(variable)
    for name, df in SERIES[variable].items():
        print(f"  {name:20s} {df['unit'].nunique():4d} units  {df['year'].min()}-{df['year'].max()}  {len(df):7,d} rows")

# %% [markdown]
# ## Overlay the stable groups on ICRISAT's districts
#
# The comparisons need to know where each 1997 stable group lies among the 1966 districts. Both
# layers are projected to an equal-area projection, intersected, and each piece's area is divided
# by its stable group's area. The result is the share of each stable group in each district, as
# fig06's `build_overlay_weights` computes it. Three facts come from these shares.
#
# - A stable group nests in a district when at least `NEST_SHARE` of its area lies there.
# - A stable group is inside ICRISAT's coverage when at least `COVERAGE_SHARE` of its area lies in
#   ICRISAT's districts. ICRISAT covers 20 states.
# - A stable group's boundary-change events are given to every district holding at least
#   `EVENT_SHARE` of the group. An event crosses 1966 district lines when two or more districts
#   pass that share. Those are the events where ICRISAT had to split a new district's statistics
#   among several 1966 districts by area.

# %%
stable_eq = stable_geometry.to_crs(EQUAL_AREA_CRS)
stable_eq["group_area"] = stable_eq.area
pieces = gpd.overlay(icrisat_geometry.to_crs(EQUAL_AREA_CRS), stable_eq, how="intersection", keep_geom_type=False)
pieces["piece_area"] = pieces.area
# One row per (stable group, district), with the share of the group lying in that district.
shares = (pieces.groupby(["stable_id", "unit"])
          .agg(piece_area=("piece_area", "sum"), group_area=("group_area", "first"))
          .assign(share=lambda d: d["piece_area"] / d["group_area"])["share"])

largest = shares.groupby(level="stable_id").agg(["max", "idxmax"])
NEST_DISTRICT = {sid: idx[1] for sid, (top, idx) in largest.iterrows() if top >= NEST_SHARE}
coverage = shares.groupby(level="stable_id").sum()
INSIDE_COVERAGE = set(coverage[coverage >= COVERAGE_SHARE].index)
print(f"stable groups: {len(stable_geometry)}; nest in one 1966 district: {len(NEST_DISTRICT)}; "
      f"inside ICRISAT's coverage: {len(INSIDE_COVERAGE)}")

# fig08's events: territorial events (split, merge, redistribute) whose child keeps the parent's
# name. Each child's stable group, through remap, is the stable group that absorbed the event.
territorial = lineage[lineage["event_type"].isin(["Split", "Merge", "Redistribute"])]
same_name = territorial["parent_name"].str.strip().str.lower() == territorial["child_name"].str.strip().str.lower()
events = territorial[same_name].assign(stable_id=lambda d: d["child_id"].map(remap)).dropna(subset=["stable_id"])
EVENT_YEARS_STABLE = events.groupby("stable_id")["event_year"].apply(lambda y: {int(v) for v in y}).to_dict()

# Give each event to the districts holding at least EVENT_SHARE of its stable group, and mark the
# stable groups whose events cross 1966 district lines.
event_shares = shares[shares.index.get_level_values("stable_id").isin(list(EVENT_YEARS_STABLE))]
event_shares = event_shares[event_shares >= EVENT_SHARE].reset_index()
CROSSING_GROUPS = set(event_shares.groupby("stable_id")["unit"].nunique().loc[lambda n: n >= 2].index)
DISTRICTS_OF_GROUP = event_shares.groupby("stable_id")["unit"].apply(set).to_dict()


def district_event_years(groups):
    """District code -> the set of event years it takes from the given stable groups."""
    years = {}
    for sid in groups:
        for unit in DISTRICTS_OF_GROUP.get(sid, ()):
            years.setdefault(unit, set()).update(EVENT_YEARS_STABLE[sid])
    return years


EVENT_YEARS = {
    "all_events": {"districts": district_event_years(EVENT_YEARS_STABLE),
                   "stable_groups": {sid: y for sid, y in EVENT_YEARS_STABLE.items() if sid in INSIDE_COVERAGE}},
    "crossing_events": {"districts": district_event_years(CROSSING_GROUPS),
                        "stable_groups": {sid: EVENT_YEARS_STABLE[sid] for sid in CROSSING_GROUPS
                                          if sid in INSIDE_COVERAGE}},
}
n_in_window = sum(1 for y in events["event_year"] if OVERLAP[0] - EVENT_WINDOW <= y <= OVERLAP[1] + EVENT_WINDOW)
print(f"events: {len(events)}, of which {n_in_window} have years at the event inside {OVERLAP[0]}-{OVERLAP[1]}")
print(f"stable groups with events: {len(EVENT_YEARS_STABLE)}; whose events cross 1966 lines: {len(CROSSING_GROUPS)}")

# %% [markdown]
# ## Choose the series to compare
#
# A series is one (unit, crop) pair. The three records hold the same statistics on different
# districts, so each comparison scores the same crops in the same places.
#
# - **On ICRISAT's districts**, ICRISAT and StableBound-India use exactly the same (district, crop)
#   pairs: a pair is kept only when both records have enough years.
# - **On the stable groups**, a group enters only if it nests in one 1966 district, and only for the
#   crops that district contributes. For the event ratio the nesting rule is replaced by the
#   coverage rule, because nesting would drop exactly the groups whose events cross 1966 lines.
#
# Three crop sets: rice, wheat and sugarcane (fig09's crops); the top three crops of each district
# by ICRISAT's area over 1998-2017 (the paper's attribution analysis uses top three); and every
# shared crop in districts that take an event (for the event ratio, as fig08 uses every crop).
# Each set is chosen on area. For production the same pairs are used where production has enough
# years too.

# %%
def pairs_with_years(df, min_years):
    """The (unit, crop) pairs of a long table with at least min_years years of data."""
    n = df.groupby(["unit", "crop"])["year"].nunique()
    return set(n[n >= min_years].index)


def on_frame(variable, min_years):
    """Pairs with enough years both in ICRISAT and in StableBound-India on ICRISAT's districts."""
    s = SERIES[variable]
    return pairs_with_years(s["icrisat_frame"], min_years) & pairs_with_years(s["icrisat"], min_years)


# Crop sets on ICRISAT's districts, chosen on area.
area_frame_5, area_frame_8 = on_frame("area", MIN_YEARS_FIG09), on_frame("area", MIN_YEARS_TOP)
icrisat_area_totals = SERIES["area"]["icrisat"].groupby(["unit", "crop"])["value"].sum()
top_by_district = set(icrisat_area_totals.sort_values(ascending=False).groupby(level="unit").head(TOP_N).index)
event_districts = set(EVENT_YEARS["all_events"]["districts"])
FRAME_PAIRS = {
    "fig09": {p for p in area_frame_5 if p[1] in FIG09_CROPS},
    "top3": top_by_district & area_frame_8,
    "events": {p for p in area_frame_8 if p[0] in event_districts},
}


def stable_pairs_for(frame_pairs, groups_to_districts):
    """Stable-group pairs that carry the same crops as the districts the groups map to.

    groups_to_districts gives each stable group's district(s). A (group, crop) pair is kept when
    the crop is in frame_pairs for one of the group's districts.
    """
    crops_of_district = {}
    for unit, crop in frame_pairs:
        crops_of_district.setdefault(unit, set()).add(crop)
    return {(sid, crop) for sid, units in groups_to_districts.items()
            for unit in units for crop in crops_of_district.get(unit, ())}


nested = {sid: {unit} for sid, unit in NEST_DISTRICT.items()}
event_groups = {sid: DISTRICTS_OF_GROUP.get(sid, set()) for sid in EVENT_YEARS["all_events"]["stable_groups"]}
area_stable_5 = pairs_with_years(SERIES["area"]["stable"], MIN_YEARS_FIG09)
area_stable_8 = pairs_with_years(SERIES["area"]["stable"], MIN_YEARS_TOP)
STABLE_PAIRS = {
    "fig09": stable_pairs_for(FRAME_PAIRS["fig09"], nested) & area_stable_5,
    "top3": stable_pairs_for(FRAME_PAIRS["top3"], nested) & area_stable_8,
    "events": stable_pairs_for(FRAME_PAIRS["events"], event_groups) & area_stable_8,
    # Every stable group, for comparing this notebook's stable-group rate with fig09's curves.
    "fig09_all_groups": {p for p in area_stable_5 if p[1] in FIG09_CROPS},
}
STABLE_HARVEST_PAIRS = {p for p in pairs_with_years(SERIES["area"]["stable_harvest_year"], MIN_YEARS_FIG09)
                        if p[1] in FIG09_CROPS}


def pairs_for(variable, crop_set, side):
    """The area-chosen pairs of one crop set, kept where `variable` has enough years.

    side is 'frame' (ICRISAT's districts) or 'stable' (the stable groups).
    """
    min_years = MIN_YEARS_FIG09 if crop_set.startswith("fig09") else MIN_YEARS_TOP
    if side == "frame":
        return FRAME_PAIRS[crop_set] & on_frame(variable, min_years)
    return STABLE_PAIRS[crop_set] & pairs_with_years(SERIES[variable]["stable"], min_years)


def all_crop_pairs(variable):
    """Every shared crop of every ICRISAT district, for the seam by district type (section 3b).

    A pair is kept when it has MIN_YEARS_TOP years of area in both records over 1998-2017, as the
    other crop sets are chosen on area, and as many years of `variable`.
    """
    return on_frame("area", MIN_YEARS_TOP) & on_frame(variable, MIN_YEARS_TOP)


for variable in VARIABLES:
    print(variable, {f"{side}:{cs}": len(pairs_for(variable, cs, side))
                     for side, sets in (("frame", FRAME_PAIRS), ("stable", STABLE_PAIRS)) for cs in sets})

# How well the two records agree crop by crop, district by district, from fig06 (R² of
# StableBound-India on ICRISAT's districts against ICRISAT over 1998-2017).
print(crop_agreement[(crop_agreement["source"] == "stable") & crop_agreement["var_type"].isin(VARIABLES)]
      .pivot(index="crop", columns="var_type", values="R2").round(2).to_string())

# %% [markdown]
# ## Run BEAST
#
# One BEAST run per variable and record, over every pair any comparison needs. A series shorter
# than `MIN_YEARS_FIG09` is skipped; comparisons that need eight years drop shorter series later.
# Each run returns a posterior for every year with data.

# %%
def as_frame(pairs):
    """A set of (unit, crop) pairs as a two-column table, for merging."""
    return pd.DataFrame(sorted(pairs), columns=["unit", "crop"])


def run_beast(variable, record, pairs):
    """BEAST posteriors (unit, crop, year, posterior) for the given pairs of one series table."""
    subset = SERIES[variable][record].merge(as_frame(pairs))
    result = analyze_breakpoints(subset, value_col="value", group_cols=("unit", "crop"),
                                 season_col=None, season_filter=None,
                                 min_years=MIN_YEARS_FIG09, mcmc_seed=DEFAULT_MCMC_SEED)
    return result.per_series


POSTERIORS = {}
for variable in VARIABLES:
    # Each record is run only on the pairs its comparisons use. The event ratio uses ICRISAT and
    # StableBound-India on ICRISAT's districts; the full ICRISAT record is used only with the fig09
    # and top-3 crop sets. The extension and the control also run on every shared crop, for the
    # seam by district type (section 3b). BEAST runs each series on its own with a fixed seed, so
    # adding series does not change the posteriors of the others.
    rate_pairs = pairs_for(variable, "fig09", "frame") | pairs_for(variable, "top3", "frame")
    event_pairs = pairs_for(variable, "events", "frame")
    stable_pairs = set().union(*(pairs_for(variable, cs, "stable") for cs in STABLE_PAIRS))
    POSTERIORS[variable] = {"stable": run_beast(variable, "stable", stable_pairs)}
    for record in ("icrisat_frame", "icrisat"):
        POSTERIORS[variable][record] = run_beast(variable, record, rate_pairs | event_pairs)
    POSTERIORS[variable]["icrisat_full"] = run_beast(variable, "icrisat_full", rate_pairs)
    for record in ("extension", "control"):
        POSTERIORS[variable][record] = run_beast(variable, record, rate_pairs | all_crop_pairs(variable))
POSTERIORS["area"]["stable_harvest_year"] = run_beast("area", "stable_harvest_year", STABLE_HARVEST_PAIRS)
print({v: {r: len(p) for r, p in posts.items()} for v, posts in POSTERIORS.items()})

# %% [markdown]
# ## Shared tools: rates, event ratios and intervals
#
# The breakpoint rate is the number of breakpoints divided by the number of data points, summed
# over units before dividing, as in fig09. The event ratio is the rate within `EVENT_WINDOW` years
# of an event divided by the rate in all other years of the same series, as in fig08. Intervals
# come from resampling units with replacement. Where two numbers share ICRISAT's districts, the
# districts are resampled together, so a ratio between them reflects the paired design.

# %%
def bootstrap_interval(units, statistic):
    """95% interval of statistic(sample) over N_BOOT resamples of the units with replacement.

    statistic takes an array of unit ids (with repeats) and returns a number.
    """
    rng = np.random.default_rng(BOOT_SEED)
    units = np.asarray(sorted(units))
    draws = [statistic(rng.choice(units, len(units))) for _ in range(N_BOOT)]
    return [round(float(v), 5) for v in np.nanpercentile(draws, [2.5, 97.5])]


def unit_counts(variable, record, pairs, event_years=None, threshold=THRESHOLD):
    """Per-unit counts of breakpoints and data points for the given pairs.

    Returns a table indexed by unit. Without event_years it has columns `flagged` and `n`. With
    event_years (unit -> set of event years) it splits each unit's years into those within
    EVENT_WINDOW of one of its events (`flagged_event`, `n_event`) and the rest
    (`flagged_background`, `n_background`).
    """
    p = POSTERIORS[variable][record].merge(as_frame(pairs))
    p = p.assign(flagged=p["posterior"] > threshold)
    if event_years is None:
        return p.groupby("unit").agg(flagged=("flagged", "sum"), n=("flagged", "size"))
    near = [any(abs(year - e) <= EVENT_WINDOW for e in event_years.get(unit, ()))
            for unit, year in zip(p["unit"], p["year"])]
    p = p.assign(at_event=near)
    p["flagged_event"] = p["flagged"] & p["at_event"]
    p["flagged_background"] = p["flagged"] & ~p["at_event"]
    p["n_background"] = ~p["at_event"]
    return p.groupby("unit").agg(flagged_event=("flagged_event", "sum"), n_event=("at_event", "sum"),
                                 flagged_background=("flagged_background", "sum"),
                                 n_background=("n_background", "sum"))


def pick(counts, sample):
    """The rows of a per-unit table for a resampled list of units (repeats kept, absent units zero)."""
    return counts if sample is None else counts.reindex(sample).fillna(0)


def rate(counts, sample=None):
    """Breakpoints per data point over the (resampled) units."""
    c = pick(counts, sample)
    return c["flagged"].sum() / c["n"].sum()


def event_ratio(counts, sample=None):
    """Rate within EVENT_WINDOW years of an event divided by the rate in the other years."""
    c = pick(counts, sample)
    at_event = c["flagged_event"].sum() / c["n_event"].sum() if c["n_event"].sum() else np.nan
    background = c["flagged_background"].sum() / c["n_background"].sum()
    return at_event / background if background else np.nan


def rate_summary(variable, record, pairs):
    """A breakpoint rate with its interval and the counts behind it."""
    counts = unit_counts(variable, record, pairs)
    return {"rate": round(float(rate(counts)), 5),
            "ci": bootstrap_interval(counts.index, lambda s: rate(counts, s)),
            "n_breakpoints": int(counts["flagged"].sum()), "n_data_points": int(counts["n"].sum()),
            "n_units": len(counts)}


def ratio_summary(variable, record, pairs, event_years):
    """An event ratio at THRESHOLD with its interval, the ratio at every threshold, and the counts."""
    counts = unit_counts(variable, record, pairs, event_years)
    by_threshold = [round(float(event_ratio(unit_counts(variable, record, pairs, event_years, t))), 3)
                    for t in THRESHOLDS]
    return {"ratio": round(float(event_ratio(counts)), 3),
            "ci": bootstrap_interval(counts.index, lambda s: event_ratio(counts, s)),
            "ratio_by_threshold": by_threshold,
            "n_event_points": int(counts["n_event"].sum()), "n_units": len(counts)}

# %% [markdown]
# ## 1. Breakpoint rate against ICRISAT
#
# For each crop set: StableBound-India on its stable groups, StableBound-India on ICRISAT's
# districts, ICRISAT over the same years, and ICRISAT over its whole record (1966-2017) for context
# on series length. The last entry is ICRISAT's rate divided by StableBound-India's on the same
# districts, with the districts resampled together.

# %%
def frame_ratio(variable, pairs):
    """ICRISAT's rate over StableBound-India's rate on the same districts, with an interval."""
    ours = unit_counts(variable, "icrisat_frame", pairs)
    theirs = unit_counts(variable, "icrisat", pairs)
    units = ours.index.union(theirs.index)
    statistic = lambda s: rate(theirs, s) / rate(ours, s)
    return {"ratio": round(float(statistic(units)), 3), "ci": bootstrap_interval(units, statistic)}


def rate_comparison(variable, crop_set, crop=None):
    """The two-step comparison for one variable and crop set, optionally for one crop."""
    keep = lambda pairs: {p for p in pairs if crop is None or p[1] == crop}
    stable = keep(pairs_for(variable, crop_set, "stable"))
    frame = keep(pairs_for(variable, crop_set, "frame"))
    return {"stable_boundary": rate_summary(variable, "stable", stable),
            "icrisat_frame": rate_summary(variable, "icrisat_frame", frame),
            "icrisat": rate_summary(variable, "icrisat", frame),
            "icrisat_full": rate_summary(variable, "icrisat_full", frame),
            "icrisat_over_icrisat_frame": frame_ratio(variable, frame)}


RATES = {}
for variable in VARIABLES:
    RATES[variable] = {"fig09_crops": {crop: rate_comparison(variable, "fig09", crop) for crop in FIG09_CROPS},
                       "top3": rate_comparison(variable, "top3")}
    RATES[variable]["fig09_crops"]["pooled"] = rate_comparison(variable, "fig09")
    table = pd.DataFrame({key: {name: v[name]["rate"] for name in ("stable_boundary", "icrisat_frame", "icrisat", "icrisat_full")}
                          for key, v in [*RATES[variable]["fig09_crops"].items(), ("top3", RATES[variable]["top3"])]}).T
    print(f"{variable}: breakpoints per data point")
    print(table.round(4).to_string())

# The stable-group rate over every stable group (the first version of this comparison) beside the
# rate over the groups that nest in ICRISAT's districts (this version), for the fig09 crops.
for crop in FIG09_CROPS:
    every = rate_summary("area", "stable", {p for p in STABLE_PAIRS["fig09_all_groups"] if p[1] == crop})["rate"]
    print(f"area, {crop}: every stable group {every:.5f}, nested stable groups "
          f"{RATES['area']['fig09_crops'][crop]['stable_boundary']['rate']:.5f}")

# %% [markdown]
# ## Can the ICRISAT reference lines sit on fig09?
#
# fig09's curves come from an unseeded cache over harvest years 1997-2022, while the rates above
# cover agricultural years 1998-2017. The seeded harvest-year run reproduces fig09's own convention
# over every stable group; the agricultural-year run over every stable group isolates the change
# of window. Wheat's rate changes by about a third between the two windows, so fig09 draws the
# ICRISAT lines against a matched diamond rather than against its curves.

# %%
OVERLAY_CHECK = {}
cache_q0 = adaptive_cache[adaptive_cache["q"] == 0].groupby("crop")[["n_breakpoints", "n_years"]].sum()
for crop in FIG09_CROPS:
    harvest = rate_summary("area", "stable_harvest_year", {p for p in STABLE_HARVEST_PAIRS if p[1] == crop})["rate"]
    agricultural = rate_summary("area", "stable", {p for p in STABLE_PAIRS["fig09_all_groups"] if p[1] == crop})["rate"]
    OVERLAY_CHECK[crop] = {
        "fig09_cache_q0": round(float(cache_q0.loc[crop, "n_breakpoints"] / cache_q0.loc[crop, "n_years"]), 5),
        "seeded_harvest_year_1997_2022": harvest,
        "agricultural_year_1998_2017": agricultural,
        "change_pct": round(100 * (agricultural / harvest - 1), 1),
    }
print(pd.DataFrame(OVERLAY_CHECK).T.to_string())

# %% [markdown]
# ## 2. ICRISAT's event-to-background ratio
#
# fig08's ratio for three records on the same events and years (agricultural years 1998-2017):
# ICRISAT on the districts that take an event, StableBound-India on the same districts, and
# StableBound-India's stable groups that absorbed the events. A ratio of 1 means the years at an
# event look like any other year.
#
# Two caveats belong with the result. Most events fall inside one 1966 district, where ICRISAT
# sums the new district into its parent exactly, so ICRISAT's ratio near 1 is expected for them.
# A 1966 district is also larger than the territory an event moves, which dilutes the event's
# effect. The events that cross 1966 district lines are the informative subset, because ICRISAT
# split those districts' statistics by area. Lineage events are dated by calendar year and ICRISAT
# by agricultural year; the one-year window on either side covers that difference.

# %%
EVENT_RATIOS = {}
for variable in VARIABLES:
    EVENT_RATIOS[variable] = {}
    for subset, years in EVENT_YEARS.items():
        frame = {p for p in pairs_for(variable, "events", "frame") if p[0] in years["districts"]}
        stable = {p for p in pairs_for(variable, "events", "stable") if p[0] in years["stable_groups"]}
        EVENT_RATIOS[variable][subset] = {
            "icrisat": ratio_summary(variable, "icrisat", frame, years["districts"]),
            "icrisat_frame": ratio_summary(variable, "icrisat_frame", frame, years["districts"]),
            "stable_boundary": ratio_summary(variable, "stable", stable, years["stable_groups"]),
        }
        print(variable, subset, {k: (v["ratio"], v["ci"], v["n_units"]) for k, v in EVENT_RATIOS[variable][subset].items()})

# %% [markdown]
# --- matched event ratio (begin) --- why: the paper's sentence setting name matching beside
# StableBound-India and ICRISAT needs the three records scored on one sample (2026-11-22).
#
# ## 2b. Name matching, StableBound-India and ICRISAT on the same events
#
# fig08 compares name-matched series with StableBound-India's stable groups over harvest years
# 1997-2022, and section 2 compares ICRISAT with StableBound-India over agricultural years
# 1998-2017. To set name matching beside ICRISAT, the three records are scored here on one sample,
# so that only the handling of boundary change differs between them.
# - Name-matched: the parent's and the same-named child's district statistics pooled into one
#   series per event, as `analysis/breakpoint_attribution.py` builds them (section 4 there).
# - StableBound-India: the stable group that absorbed the event.
# - ICRISAT: the 1966 districts holding at least `EVENT_SHARE` of that stable group.
#
# The events are the name-preserving events whose stable group lies inside ICRISAT's coverage and
# whose year falls in 1999-2017, so that each name-matched series has years before and after its
# event inside 1998-2017. An (event, crop) pair enters when all three records have at least
# `MIN_YEARS_TOP` years of it: the name-matched series, the stable group, and ICRISAT in at least one
# of the event's 1966 districts. A unit's years at an event are those within `EVENT_WINDOW` of the
# matched events assigned to it. Years are agricultural years, and the district statistics are
# summed over seasons as `stable_series` sums the stable product, so the name-matched and stable
# records differ only in their units. The sample is chosen on area; production keeps the same
# pairs where production has enough years.
#
# The threshold, window and intervals are those of section 2. A paired interval for the
# name-matched ratio over the stable groups' ratio comes from resampling stable groups, each taking
# the name-matched series of its events with it. A 1966 district is larger than the territory an
# event moves, so ICRISAT's ratio reflects unit size as well as ICRISAT's apportioning.

# %%
district_stats = pd.read_csv(REPO / "out" / "05_model_inputs" / "crop_stats_long.csv", low_memory=False)


def district_series(variable):
    """StableBound-India by district (unit_id), crop and agricultural year, in 1000 units.

    The same rule as `stable_series` on the districts themselves: Rabi and Summer move back one
    year and every season is summed.
    """
    df = district_stats[district_stats["variable"].str.endswith(VARIABLE_SUFFIX[variable])].copy()
    df["year"] -= df["season"].isin(["Rabi", "Summer"]).astype(int)
    df["crop"] = df["variable"].str.removesuffix(VARIABLE_SUFFIX[variable])
    df = df[df["crop"].isin(SHARED_CROPS)]
    annual = df.groupby(["unit_id", "crop", "year"], as_index=False)["value"].sum(min_count=1)
    annual["value"] /= 1000
    return annual.dropna(subset=["value"])


# The matched events, one name-matched series id per event as in breakpoint_attribution.
MATCHED_EVENTS = events[events["stable_id"].isin(INSIDE_COVERAGE)
                        & events["event_year"].between(OVERLAP[0] + 1, OVERLAP[1])].copy()
MATCHED_EVENTS["event_year"] = MATCHED_EVENTS["event_year"].astype(int)
MATCHED_EVENTS["event_id"] = (MATCHED_EVENTS["parent_id"] + "__" + MATCHED_EVENTS["child_id"] + "__"
                              + MATCHED_EVENTS["event_year"].astype(str))
assert MATCHED_EVENTS["event_id"].is_unique, "two lineage rows give the same name-matched series"


def name_matched_series(variable):
    """For each matched event, the parent's and the same-named child's rows pooled into one series
    (summed where a crop-year appears under both), unit = event id, agricultural years 1998-2017."""
    by_unit = dict(tuple(district_series(variable).groupby("unit_id")))
    pooled = []
    for e in MATCHED_EVENTS.itertuples(index=False):
        parts = [by_unit[u] for u in dict.fromkeys((e.parent_id, e.child_id)) if u in by_unit]
        if parts:
            combined = pd.concat(parts).groupby(["crop", "year"], as_index=False)["value"].sum(min_count=1)
            pooled.append(combined.assign(unit=e.event_id))
    return within(pd.concat(pooled, ignore_index=True)[["unit", "crop", "year", "value"]].dropna(), *OVERLAP)


for variable in VARIABLES:
    SERIES[variable]["name_matched"] = name_matched_series(variable)


def matched_sample(variable):
    """(event id, stable group, crop, event year, ICRISAT districts) for every pair all three
    records carry with at least MIN_YEARS_TOP years; the name-matched series must also have years
    on both sides of its event."""
    s = SERIES[variable]
    span = s["name_matched"].groupby(["unit", "crop"])["year"].agg(["nunique", "min", "max"])
    stable_ok = pairs_with_years(s["stable"], MIN_YEARS_TOP)
    icrisat_ok = pairs_with_years(s["icrisat"], MIN_YEARS_TOP)
    by_id = MATCHED_EVENTS.set_index("event_id")
    rows = []
    for (event_id, crop), (n, first, last) in span.iterrows():
        e = by_id.loc[event_id]
        if n < MIN_YEARS_TOP or first >= e.event_year or last < e.event_year or (e.stable_id, crop) not in stable_ok:
            continue
        districts = {d for d in DISTRICTS_OF_GROUP.get(e.stable_id, ()) if (d, crop) in icrisat_ok}
        if districts:
            rows.append((event_id, e.stable_id, crop, int(e.event_year), districts))
    return rows


area_sample = matched_sample("area")
area_keys = {(event_id, crop) for event_id, _, crop, _, _ in area_sample}
EVENT_RATIO_MATCHED = {}
for variable in VARIABLES:
    sample = [r for r in (area_sample if variable == "area" else matched_sample(variable)) if (r[0], r[2]) in area_keys]
    used = {r[0] for r in sample}
    events_used = MATCHED_EVENTS[MATCHED_EVENTS["event_id"].isin(used)]
    pairs = {"name_matched": {(r[0], r[2]) for r in sample},
             "stable": {(r[1], r[2]) for r in sample},
             "icrisat": {(d, r[2]) for r in sample for d in r[4]}}
    group_years = events_used.groupby("stable_id")["event_year"].apply(set).to_dict()
    district_years = {}
    for sid, years in group_years.items():
        for d in DISTRICTS_OF_GROUP.get(sid, ()):
            district_years.setdefault(d, set()).update(years)
    event_years = {"name_matched": dict(zip(events_used["event_id"], events_used["event_year"].map(lambda y: {y}))),
                   "stable": group_years, "icrisat": district_years}

    # BEAST on the matched pairs of each record. The name-matched series are new; the stable and
    # ICRISAT pairs are run again under new record names, and wherever section 2 ran the same
    # series the posteriors must agree exactly (BEAST runs each series alone with a fixed seed).
    for record, source in (("name_matched", "name_matched"), ("stable", "stable"), ("icrisat", "icrisat")):
        posteriors = run_beast(variable, source, pairs[record])
        if source in POSTERIORS[variable]:
            both = posteriors.merge(POSTERIORS[variable][source], on=["unit", "crop", "year"])
            assert len(both) and np.array_equal(both["posterior_x"].to_numpy(), both["posterior_y"].to_numpy()), \
                f"{variable} {record}: posteriors differ from section 2's for the same series"
        POSTERIORS[variable][f"matched_{record}"] = posteriors

    result = {name: ratio_summary(variable, f"matched_{record}", pairs[record], event_years[record])
              for name, record in (("name_matched", "name_matched"), ("stable_boundary", "stable"), ("icrisat", "icrisat"))}

    # Paired interval: resample stable groups; each drawn group brings its events' name-matched series.
    nm_counts = unit_counts(variable, "matched_name_matched", pairs["name_matched"], event_years["name_matched"])
    st_counts = unit_counts(variable, "matched_stable", pairs["stable"], event_years["stable"])
    events_of_group = events_used[events_used["event_id"].isin(nm_counts.index)].groupby("stable_id")["event_id"].apply(list).to_dict()

    def over_stable(groups):
        """Name-matched ratio over the stable groups' ratio for a resample of stable groups."""
        nm = [event_id for g in groups for event_id in events_of_group.get(g, [])]
        return event_ratio(nm_counts, nm) / event_ratio(st_counts, groups)

    result["name_matched_over_stable"] = {"ratio": round(float(event_ratio(nm_counts) / event_ratio(st_counts)), 3),
                                          "ci": bootstrap_interval(st_counts.index, lambda s: over_stable(list(s)))}
    result["n_events"] = int(len(events_used))
    result["n_crossing_events"] = int(events_used["stable_id"].isin(CROSSING_GROUPS).sum())
    result["n_event_crop_pairs"] = len(sample)
    EVENT_RATIO_MATCHED[variable] = result
    print(variable, {k: (v["ratio"], v["ci"], v.get("n_units")) if isinstance(v, dict) else v for k, v in result.items()})
# --- matched event ratio (end) ---

# %% [markdown]
# ## 3. The extension seam
#
# Two measures. The first is the event ratio with the seam as the event: the rate in 2017-2019
# divided by the rate in all other years, for the extension and for the control. The control has
# the same districts and years but no change of source, so real shocks around 2018 appear in both,
# and a seam artifact shows as a higher ratio in the extension. Only four years follow the seam,
# and BEAST has little power at the end of a series, so this measure can miss a step.
#
# The second measure does not use BEAST. The extension and the control share their 2018-2021
# values, so the step the extension has and the control lacks equals
# log(StableBound-India / ICRISAT) over ICRISAT's last two years. That step is set beside ICRISAT's
# typical change from one year to the next.

# %%
def seam_step(variable, pairs):
    """Size of the step at the seam for each pair, against ICRISAT's typical yearly change."""
    s = SERIES[variable]
    mean_of = lambda df: within(df, *STEP_YEARS).groupby(["unit", "crop"])["value"].mean()
    keys = pd.MultiIndex.from_tuples(sorted(pairs), names=["unit", "crop"])
    step = np.log(mean_of(s["icrisat_frame"]) / mean_of(s["icrisat"])).reindex(keys).dropna()
    # ICRISAT's own year-to-year change in log value, for the same pairs.
    icr = s["icrisat"].merge(as_frame(pairs)).sort_values("year")
    yearly = np.log(icr["value"]).groupby([icr["unit"], icr["crop"]]).diff().abs().dropna()
    pct = lambda log_change: round(float(100 * np.expm1(log_change)), 1)
    return {"median_step_pct": pct(step.abs().median()),
            "share_steps_over_10pct": round(float((np.expm1(step.abs()) > 0.10).mean()), 3),
            "median_yearly_change_pct": pct(yearly.median()),
            "n_pairs": int(len(step))}


SEAMS = {}
for variable in VARIABLES:
    SEAMS[variable] = {}
    for crop_set in ("fig09", "top3"):
        pairs = pairs_for(variable, crop_set, "frame")
        seam_years = {unit: {SEAM_YEAR} for unit, _ in pairs}    # every district has the seam as its one event
        extension = unit_counts(variable, "extension", pairs, seam_years)
        control = unit_counts(variable, "control", pairs, seam_years)
        units = extension.index.union(control.index)
        SEAMS[variable][crop_set] = {
            "extension": {"ratio": round(float(event_ratio(extension)), 3),
                          "ci": bootstrap_interval(units, lambda s: event_ratio(extension, s))},
            "control": {"ratio": round(float(event_ratio(control)), 3),
                        "ci": bootstrap_interval(units, lambda s: event_ratio(control, s))},
            "difference_ci": bootstrap_interval(units, lambda s: event_ratio(extension, s) - event_ratio(control, s)),
            **seam_step(variable, pairs),
        }
print(json.dumps(SEAMS, indent=1))

# %% [markdown]
# ## 3b. The seam by district type
#
# Section 3 shows that the extension has more breakpoints at the seam than the control. This
# section asks where. The extension fills each ICRISAT district from the 1997 stable groups through
# fig06's area weights: a stable group sends the share of its values that matches the share of its
# land lying in the district. Where whole stable groups fill a district, nothing is split, and a step
# at the seam can only come from a difference between the two sources. Where a stable group is
# split across districts by area, the split itself can make a step. Crop masks could fix the second
# cause but not the first.
#
# **Types.** A stable group's contribution to a district is whole when at least `NEST_SHARE` of the
# group lies in the district, and partial otherwise. A partial contribution that supplies less than
# `SLIVER_SHARE` of the district's land is a sliver, from the two shapefiles not lining up exactly,
# and does not count towards the type. Each district takes the first type that fits.
# 1. Identical: one whole group, no partial groups, and the two polygons overlap by at least
#    `IOU_SHARE` (intersection over union).
# 2. Folds back exactly: two or more whole groups and no partial groups. The extension adds them up.
# 3. Same name, changed shape: the whole group supplying most of the district carries the
#    district's name and at least `CORE_SHARE` of its land, but partial groups supply the rest, or
#    the polygons overlap by less than `IOU_SHARE`. Territory has moved between districts since 1966.
# 4. Apportioned: every other district. At least one stable group is split into it by area.
#
# The type is decided by geometry. Names are checked too: in type 1 a name that differs from
# ICRISAT's is listed so a renamed district can be read, and in type 3 the name is what separates a
# district that kept its identity from one built out of pieces. Names are compared after lowercasing
# and removing the word "district" and everything that is not a letter. A stable group's names are
# the names of every district in it, from `name_history.csv` (1997), `baseline.csv` (1991) and the
# modern shapefile. ICRISAT's names are the shapefile's name columns and alternates and the
# statistics' `Dist Name`, split where they list two names.
#
# A second, continuous measure is the apportioned share: the share of a district's 2018-2021 crop
# area, over every shared crop, that arrives through partial contributions (slivers included).
#
# **Measures.** For each type, the extension's and the control's enhancement factors at the seam
# (the event ratio of section 3, with the seam as every district's event), their intervals from
# resampling the type's districts, and the size of the step (`seam_step`). Then the same per
# district for the maps, per state, and a test of whether neighbouring districts have similar
# enhancement factors (Moran's I).
#
# **Per-district values are noisy.** A district has a median of about 17 series, so about 50 data
# points in the three seam years and a handful of breakpoints. Each district's two rates are
# therefore pulled towards the record's national rate: `PRIOR_POINTS` data points at the national
# rate are added to the district's own, and with the default (the median district's data points) a
# typical district moves halfway. The raw counts are kept in the output as well.

# %%
def finite(value, digits=3):
    """A number rounded for the JSON, or None when it is NaN or infinite."""
    value = float(value)
    return round(value, digits) if np.isfinite(value) else None


def name_key(name):
    """A district name reduced for comparison: lowercase, no 'district', letters only."""
    return re.sub(r"[^a-z]", "", str(name).lower().replace("district", ""))


# Each district's land area in the equal-area projection, and the share of that land each stable
# group supplies. `shares` (overlay section) holds the share of each stable group lying in each
# district; `district_share` is the same pieces divided by the district's area instead.
icrisat_eq = icrisat_geometry.to_crs(EQUAL_AREA_CRS).dissolve("unit")
district_area = icrisat_eq.area
group_area = stable_eq.groupby("stable_id")["group_area"].sum()
piece_area = pieces.groupby(["stable_id", "unit"])["piece_area"].sum()
contributions = pd.DataFrame({"group_share": shares, "piece_area": piece_area}).reset_index()
contributions["district_share"] = contributions["piece_area"] / contributions["unit"].map(district_area)
contributions["group_area"] = contributions["stable_id"].map(group_area)

# Check against fig06: the share of each stable group inside ICRISAT's coverage must equal the
# coverage fig06 computed for the extension (fig06 leaves it empty for groups outside coverage).
fig06_coverage = pd.read_csv(FIG06 / "overlay_coverage_stable.csv", index_col=0)["coverage"].dropna()
assert np.allclose(coverage.reindex(fig06_coverage.index), fig06_coverage, atol=1e-6), \
    "the overlay differs from fig06's"

# Every stable group's 2018-2021 area over the shared crops: the weights for the apportioned share.
group_crop_area = within(stable_series("area", True), SEAM_YEAR, EXTENSION_END)
group_crop_area = group_crop_area[group_crop_area["crop"].isin(SHARED_CROPS)].groupby("unit")["value"].sum()

# Names. ICRISAT's from its shapefile and its statistics; StableBound-India's from the three tables
# that name the unit whose id is the stable group's id.
icrisat_attributes = gpd.read_file(require("icrisat_shapefile", ROOT, LAYOUT), ignore_geometry=True)
ICRISAT_NAMES = {}
for row in icrisat_attributes.itertuples(index=False):
    names = {row.NAME_2, row.Dist_Name, row.JNAME_2, row.Name_12, row.VARNAME_2}
    ICRISAT_NAMES.setdefault(int(row.Code), set()).update(names)
district_meta = icrisat_wide[["Dist Code", "Dist Name", "State Name"]].drop_duplicates("Dist Code")
for unit, name in district_meta[["Dist Code", "Dist Name"]].itertuples(index=False):
    ICRISAT_NAMES.setdefault(int(unit), set()).add(name)
# Alternates and paired names ("Khargone / West Nimar") are separated by |, comma or slash.
ICRISAT_NAMES = {unit: {name_key(part) for n in names if isinstance(n, str) for part in re.split(r"[|,/]", n)} - {""}
                 for unit, names in ICRISAT_NAMES.items()}
STATE_OF = dict(zip(district_meta["Dist Code"].astype(int), district_meta["State Name"]))
DISTRICT_NAME = dict(zip(district_meta["Dist Code"].astype(int), district_meta["Dist Name"]))

name_history = pd.read_csv(STABLE_DIR / "name_history.csv")
baseline = pd.read_csv(REPO / "out" / "05_model_inputs" / "baseline.csv")
modern = gpd.read_file(require("modern_shapefile", ROOT, LAYOUT), ignore_geometry=True)
# A stable group carries the names of every district in it: each district's names are added to
# the group that `remap` assigns it to (a group's own id maps to itself).
GROUP_NAMES = {}
for unit_id, name in pd.concat([
        name_history.loc[name_history["year"] == 1997, ["unit_id", "name"]],
        baseline[["unit_id", "name"]], baseline[["unit_id", "Alias"]].rename(columns={"Alias": "name"}),
        modern[["unit_id", "name"]]]).dropna().itertuples(index=False):
    GROUP_NAMES.setdefault(remap.get(unit_id, unit_id), set()).add(name_key(name))


def type_districts(sliver_share):
    """One row per ICRISAT district with its type and the facts behind it.

    sliver_share is the share of a district's land below which a partial contribution is a sliver.
    """
    c = contributions.assign(kind=np.select(
        [contributions["group_share"] >= NEST_SHARE, contributions["district_share"] >= sliver_share],
        ["whole", "partial"], "sliver"))
    rows = []
    for unit, g in c.groupby("unit"):
        whole, partial = g[g["kind"] == "whole"], g[g["kind"] == "partial"]
        # The core group is the whole group supplying the largest share of the district.
        core = whole.loc[whole["district_share"].idxmax()] if len(whole) else None
        iou = (core["piece_area"] / (district_area[unit] + core["group_area"] - core["piece_area"])
               if core is not None else np.nan)
        name_match = core is not None and bool(GROUP_NAMES.get(core["stable_id"], set()) & ICRISAT_NAMES.get(unit, set()))
        if len(whole) == 1 and len(partial) == 0 and iou >= IOU_SHARE:
            district_type = "identical"
        elif len(whole) >= 2 and len(partial) == 0:
            district_type = "folds_back"
        elif name_match and core["district_share"] >= CORE_SHARE:
            district_type = "same_name_changed_shape"
        else:
            district_type = "apportioned"
        # The share of the district's 2018-2021 crop area that arrives through partial contributions.
        value = g["stable_id"].map(group_crop_area).fillna(0) * g["group_share"]
        total = value.sum()
        rows.append({"unit": int(unit), "district": DISTRICT_NAME.get(unit), "state": STATE_OF.get(unit),
                     "type": district_type, "n_whole": len(whole), "n_partial": len(partial),
                     "n_sliver": int((g["kind"] == "sliver").sum()), "iou": finite(iou),
                     "name_match": bool(name_match), "core_group": None if core is None else core["stable_id"],
                     "apportioned_share": finite(value[g["kind"] != "whole"].sum() / total) if total else None})
    return pd.DataFrame(rows)


TYPES = ["identical", "folds_back", "same_name_changed_shape", "apportioned"]
district_types = type_districts(SLIVER_SHARE)
TYPE_OF = dict(zip(district_types["unit"], district_types["type"]))
assert len(district_types) == district_area.size, "every ICRISAT district with a polygon must have a type"

# The count table: districts, stable groups and crop area by type. The crop area is ICRISAT's own
# area over every shared crop and 1998-2017.
icrisat_crop_area = SERIES["area"]["icrisat"].groupby("unit")["value"].sum()
whole_groups = contributions[contributions["group_share"] >= NEST_SHARE].groupby("unit")["stable_id"].apply(set)
area_pairs = all_crop_pairs("area")
TYPE_COUNTS = {}
for district_type in TYPES:
    units = set(district_types.loc[district_types["type"] == district_type, "unit"])
    TYPE_COUNTS[district_type] = {
        "n_districts": len(units),
        "n_whole_stable_groups": len(set().union(*(whole_groups.get(u, set()) for u in units))),
        "n_series_all_crops": sum(1 for u, _ in area_pairs if u in units),
        "share_of_crop_area": finite(icrisat_crop_area.reindex(sorted(units)).sum() / icrisat_crop_area.sum())}
SLIVER_COUNTS = {str(s): type_districts(s)["type"].value_counts().reindex(TYPES, fill_value=0).to_dict()
                 for s in SLIVER_SENSITIVITY}
identical = district_types[district_types["type"] == "identical"]
NAME_CHECK = {"n_identical": len(identical), "n_name_match": int(identical["name_match"].sum()),
              "mismatches": identical.loc[~identical["name_match"], ["unit", "district", "state", "core_group"]]
                                     .to_dict("records")}
print(pd.DataFrame(TYPE_COUNTS).T.to_string())
print("type counts at other sliver shares:", SLIVER_COUNTS)
print(f"identical districts whose names agree: {NAME_CHECK['n_name_match']} of {NAME_CHECK['n_identical']}")
for row in NAME_CHECK["mismatches"]:
    print(f"  {row['unit']:4d} {row['district']} ({row['state']}): stable group {row['core_group']}, "
          f"names {sorted(GROUP_NAMES.get(row['core_group'], set()))}")
n_odd = int(((district_types["type"] == "apportioned") & (district_types["n_partial"] == 0)).sum())
print(f"apportioned districts with no partial group (whole groups that cover the district poorly): {n_odd}")

# Bins of apportioned share. Slivers count as partial, so almost no district has a share of zero;
# under 2% is the level of slivers alone.
APPORTIONED_BINS = {"under_2pct": (0, 0.02), "2_to_10pct": (0.02, 0.1), "10_to_50pct": (0.1, 0.5),
                    "50pct_and_up": (0.5, 1.01)}
SHARE_OF = dict(zip(district_types["unit"], district_types["apportioned_share"]))


def bin_of(share):
    """The apportioned-share bin a district falls in."""
    share = share or 0
    return next(name for name, (lo, hi) in APPORTIONED_BINS.items() if lo <= share <= hi)


# %%
def seam_summary(variable, pairs):
    """Enhancement factors at the seam for the extension and the control on the given pairs.

    Mirrors section 3: the seam is every district's one event, intervals come from resampling the
    districts, and the step size comes from `seam_step`. Returns None when there are no pairs.
    """
    if not pairs:
        return None
    seam_years = {unit: {SEAM_YEAR} for unit, _ in pairs}
    extension = unit_counts(variable, "extension", pairs, seam_years)
    control = unit_counts(variable, "control", pairs, seam_years)
    units = extension.index.union(control.index)
    return {"n_districts": len(units),
            "extension": {"ratio": finite(event_ratio(extension)),
                          "ci": bootstrap_interval(units, lambda s: event_ratio(extension, s))},
            "control": {"ratio": finite(event_ratio(control)),
                        "ci": bootstrap_interval(units, lambda s: event_ratio(control, s))},
            "difference_ci": bootstrap_interval(units, lambda s: event_ratio(extension, s) - event_ratio(control, s)),
            **seam_step(variable, pairs)}


def district_seam(variable, pairs):
    """Per-district seam counts and enhancement factors, raw and pulled towards the national value.

    For each record, a district's rate in the seam window and its rate in the other years each get
    PRIOR_POINTS extra data points at the record's national rate (the median district's data points
    when PRIOR_POINTS is None). The enhancement factor is the ratio of the two. Districts with fewer
    than MIN_PAIRS_MAP series get counts but no factor.
    """
    seam_years = {unit: {SEAM_YEAR} for unit, _ in pairs}
    n_series = pd.Series([u for u, _ in pairs]).value_counts()
    records = {}
    for record in ("extension", "control"):
        c = unit_counts(variable, record, pairs, seam_years)
        national_event = c["flagged_event"].sum() / c["n_event"].sum()
        national_background = c["flagged_background"].sum() / c["n_background"].sum()
        prior_event = PRIOR_POINTS or float(c["n_event"].median())
        prior_background = PRIOR_POINTS or float(c["n_background"].median())
        c["ratio_raw"] = (c["flagged_event"] / c["n_event"]) / (c["flagged_background"] / c["n_background"])
        c["ratio_shrunk"] = (((c["flagged_event"] + prior_event * national_event) / (c["n_event"] + prior_event))
                             / ((c["flagged_background"] + prior_background * national_background)
                                / (c["n_background"] + prior_background)))
        records[record] = c
    rows = []
    # Districts with posteriors in both records (every pair has at least MIN_YEARS_TOP years).
    for unit in sorted(set(n_series.index) & set(records["extension"].index) & set(records["control"].index)):
        row = {"unit": int(unit), "type": TYPE_OF.get(unit), "state": STATE_OF.get(unit),
               "apportioned_share": SHARE_OF.get(unit), "n_series": int(n_series[unit])}
        for record, c in records.items():
            r = c.loc[unit]
            mapped = n_series[unit] >= MIN_PAIRS_MAP
            row[record] = {"flagged_event": int(r["flagged_event"]), "n_event": int(r["n_event"]),
                           "flagged_background": int(r["flagged_background"]),
                           "n_background": int(r["n_background"]),
                           "ratio_raw": finite(r["ratio_raw"]) if mapped else None,
                           "ratio_shrunk": finite(r["ratio_shrunk"]) if mapped else None}
        rows.append(row)
    return rows


# Neighbours for Moran's I: districts whose polygons, grown by TOUCH_TOLERANCE, intersect.
grown = icrisat_eq.reset_index()[["unit", "geometry"]]
touching = gpd.sjoin(grown.assign(geometry=grown.buffer(TOUCH_TOLERANCE)), grown, predicate="intersects")
NEIGHBOURS = (touching[touching["unit_left"] != touching["unit_right"]]
              .groupby("unit_left")["unit_right"].apply(set).to_dict())


def morans_i(values):
    """Moran's I of a district value with row-standardised neighbour weights, and its p-value.

    values maps district code to a finite number. Districts with no neighbour that has a value are
    left out. The p-value is the share of N_PERMUTATIONS random reassignments of the values to
    districts whose I is at least the observed one (one-sided: clustering of similar values).
    """
    values = pd.Series(values).dropna()
    units = [u for u in values.index if NEIGHBOURS.get(u, set()) & set(values.index)]
    index = {u: i for i, u in enumerate(units)}
    weights = np.zeros((len(units), len(units)))
    for u in units:
        for v in NEIGHBOURS[u]:
            if v in index:
                weights[index[u], index[v]] = 1.0
    weights /= weights.sum(axis=1, keepdims=True)
    z = values.loc[units].to_numpy() - values.loc[units].mean()
    statistic = lambda x: (x @ weights @ x) / (x @ x)     # with row-standardised weights, n / S0 = 1
    # macOS's Accelerate BLAS raises spurious divide and overflow warnings in matmul; its result
    # was checked against an explicit loop (equal to 1e-15), so the warnings are silenced here.
    with np.errstate(all="ignore"):
        observed = statistic(z)
        rng = np.random.default_rng(BOOT_SEED)
        shuffled = np.array([statistic(rng.permutation(z)) for _ in range(N_PERMUTATIONS)])
    return {"morans_i": finite(observed), "p_value": finite((np.sum(shuffled >= observed) + 1) / (N_PERMUTATIONS + 1), 4),
            "expected_without_clustering": finite(-1 / (len(units) - 1), 4), "n_districts": len(units)}


SEAM_BY_TYPE, SEAM_BY_SHARE, SEAM_BY_DISTRICT, SEAM_BY_STATE, SEAM_CLUSTERING = {}, {}, {}, {}, {}
for variable in VARIABLES:
    crop_sets = {"top3": pairs_for(variable, "top3", "frame"), "all_crops": all_crop_pairs(variable)}
    SEAM_BY_TYPE[variable] = {
        name: {"all_types": seam_summary(variable, pairs),
               **{t: seam_summary(variable, {p for p in pairs if TYPE_OF.get(p[0]) == t}) for t in TYPES}}
        for name, pairs in crop_sets.items()}
    all_pairs = crop_sets["all_crops"]
    SEAM_BY_SHARE[variable] = {b: seam_summary(variable, {p for p in all_pairs if bin_of(SHARE_OF.get(p[0])) == b})
                               for b in APPORTIONED_BINS}
    SEAM_BY_DISTRICT[variable] = district_seam(variable, all_pairs)
    districts_per_state = pd.Series({u: STATE_OF.get(u) for u, _ in all_pairs}).value_counts()
    SEAM_BY_STATE[variable] = {
        state: seam_summary(variable, {p for p in all_pairs if STATE_OF.get(p[0]) == state})
        for state, n in sorted(districts_per_state.items()) if n >= MIN_STATE_DISTRICTS}
    log_factor = {record: {d["unit"]: np.log(d[record]["ratio_shrunk"]) for d in SEAM_BY_DISTRICT[variable]
                           if d[record]["ratio_shrunk"]} for record in ("extension", "control")}
    SEAM_CLUSTERING[variable] = {
        "extension": morans_i(log_factor["extension"]), "control": morans_i(log_factor["control"]),
        "extension_over_control": morans_i({u: log_factor["extension"][u] - log_factor["control"][u]
                                            for u in log_factor["extension"] if u in log_factor["control"]})}

    print(f"\n{variable}: enhancement factor at the seam by district type")
    for name in crop_sets:
        table = {t: {"districts": s["n_districts"], "extension": s["extension"]["ratio"],
                     "control": s["control"]["ratio"], "difference_ci": s["difference_ci"],
                     "median_step_pct": s["median_step_pct"], "steps_over_10pct": s["share_steps_over_10pct"]}
                 for t, s in SEAM_BY_TYPE[variable][name].items() if s}
        print(f"  {name}\n" + pd.DataFrame(table).T.to_string())
    print("  by apportioned share (all crops)\n" + pd.DataFrame(
        {b: {"districts": s["n_districts"], "extension": s["extension"]["ratio"], "control": s["control"]["ratio"]}
         for b, s in SEAM_BY_SHARE[variable].items() if s}).T.to_string())
    print("  Moran's I of log enhancement factor:", SEAM_CLUSTERING[variable])

DISTRICT_TYPES = {"settings": {"sliver_share": SLIVER_SHARE, "iou_share": IOU_SHARE, "core_share": CORE_SHARE,
                               "nest_share": NEST_SHARE, "prior_points": PRIOR_POINTS,
                               "min_pairs_map": MIN_PAIRS_MAP, "touch_tolerance_m": TOUCH_TOLERANCE,
                               "n_permutations": N_PERMUTATIONS, "apportioned_bins": APPORTIONED_BINS},
                  "counts": TYPE_COUNTS, "counts_by_sliver_share": SLIVER_COUNTS, "name_check": NAME_CHECK,
                  "districts": district_types.to_dict("records")}

# %% [markdown]
# ## 4. Production for fig09's adaptive polygons
#
# fig09's cache lists, for each crop and threshold q, every adaptive polygon and its member stable
# groups (`members_key`). The polygons were built from production, so the same polygons serve for
# area and production and no mesh is rebuilt. Each polygon's series is the year-by-year sum of its
# members' series, as `combine_for_merged` in `analysis/adaptive/_build_adaptive_notebook.py` does,
# in harvest years like fig09.
#
# Breakpoints are counted the way fig09's cache counted them: years with posterior above 0.9 in a
# polygon with at least five years of data. A polygon with fewer years adds its years to the rate's
# denominator and no breakpoints.
#
# fig09's cache was built from an earlier version of the stable product. Its rice and wheat series
# reach 27 years, so that version still included 2023, while today's product stops at 2022; some
# district values have also been corrected since. The polygons in the cache are still valid, but
# their series cannot be rebuilt exactly. Area is therefore recounted on today's product with the
# same seeded BEAST as production, and production is compared with that recount, not with the
# cache. How closely the recount's data points match the cache's is recorded in the output.

# %%
def adaptive_counts(variable):
    """Breakpoints and data points for every (crop, members_key) polygon in fig09's cache."""
    series = {key: g.set_index("year")["value"]
              for key, g in SERIES[variable]["stable_harvest_year"].groupby(["unit", "crop"])}
    rows, n_years = [], {}
    for crop, members in adaptive_cache[["crop", "members_key"]].drop_duplicates().itertuples(index=False):
        parts = [series[(sid, crop)] for sid in members.split(",") if (sid, crop) in series]
        if not parts:
            n_years[(crop, members)] = 0
            continue
        combined = pd.concat(parts, axis=1).sum(axis=1, min_count=1).dropna()
        n_years[(crop, members)] = len(combined)
        rows.append(pd.DataFrame({"crop": crop, "members_key": members,
                                  "year": combined.index, "value": combined.values}))
    long = pd.concat(rows, ignore_index=True)
    posteriors = analyze_breakpoints(long, value_col="value", group_cols=("crop", "members_key"),
                                     season_col=None, season_filter=None, min_years=MIN_YEARS_FIG09,
                                     mcmc_seed=DEFAULT_MCMC_SEED).per_series
    flagged = (posteriors.assign(flagged=posteriors["posterior"] > THRESHOLD)
               .groupby(["crop", "members_key"])["flagged"].sum())
    counts = pd.DataFrame({"n_years": pd.Series(n_years)})
    counts.index.names = ["crop", "members_key"]
    counts["n_breakpoints"] = flagged.reindex(counts.index).fillna(0).astype(int)
    # Attach the counts to the cache's rows (one per crop, q and polygon).
    return adaptive_cache[["crop", "q", "adaptive_id", "members_key", "n_members"]].merge(
        counts.reset_index(), on=["crop", "members_key"], how="left")


def adaptive_summary(counts):
    """Rates by crop and q, the decline from the smallest to the largest q, and fig09's paired test.

    The paired test sets each merged polygon against the pooled counts of its own member stable
    groups at q = 0, for q = 0.3 and 0.7, as fig09's section 5b does.
    """
    by_q = counts.groupby(["crop", "q"])[["n_breakpoints", "n_years"]].sum()
    rates = (by_q["n_breakpoints"] / by_q["n_years"]).unstack("q")
    base = counts[counts["q"] == 0].set_index(["crop", "adaptive_id"])
    paired = {}
    for crop in FIG09_CROPS:
        paired[crop] = {}
        for q in (0.3, 0.7):
            merged = counts[(counts["crop"] == crop) & (counts["q"] == q) & (counts["n_members"] > 1)]
            members = merged["members_key"].str.split(",").explode()
            constituents = base.loc[crop].reindex(members.unique()).dropna()
            r_merged = merged["n_breakpoints"].sum() / merged["n_years"].sum()
            r_members = constituents["n_breakpoints"].sum() / constituents["n_years"].sum()
            paired[crop][str(q)] = round(float(100 * (r_merged / r_members - 1)), 1)
    return {"rate_by_crop_and_q": {crop: {str(q): round(float(v), 6) for q, v in rates.loc[crop].items()}
                                   for crop in FIG09_CROPS},
            "decline_pct": {crop: round(float(100 * (1 - rates.loc[crop].iloc[-1] / rates.loc[crop].iloc[0])), 1)
                            for crop in FIG09_CROPS},
            "paired_change_pct": paired}


area_recount = adaptive_counts("area")
# How closely today's area series reproduce the cache's, polygon by polygon and in total.
same_years = area_recount["n_years"].to_numpy() == adaptive_cache["n_years"].to_numpy()
cache_match = {crop: {"share_of_polygons_with_same_years": round(float(same_years[adaptive_cache["crop"] == crop].mean()), 3),
                      "data_points_cache": int(adaptive_cache.loc[adaptive_cache["crop"] == crop, "n_years"].sum()),
                      "data_points_today": int(area_recount.loc[area_recount["crop"] == crop, "n_years"].sum()),
                      "max_years_cache": int(adaptive_cache.loc[adaptive_cache["crop"] == crop, "n_years"].max())}
               for crop in FIG09_CROPS}
print("fig09 cache against today's product:", cache_match)
ADAPTIVE = {"cache_match": cache_match,
            "area_seeded": adaptive_summary(area_recount),
            "production": adaptive_summary(adaptive_counts("production"))}
for name in ("area_seeded", "production"):
    summary = ADAPTIVE[name]
    print(name, pd.DataFrame(summary["rate_by_crop_and_q"]).T.round(4).to_string(), summary["paired_change_pct"], sep="\n")

# %% [markdown]
# ## Write the numbers

# %%
numbers = {
    "settings": {"variables": VARIABLES, "threshold": THRESHOLD, "thresholds": THRESHOLDS,
                 "fig09_crops": FIG09_CROPS, "top_n": TOP_N, "min_years_fig09": MIN_YEARS_FIG09,
                 "min_years_top": MIN_YEARS_TOP, "event_window": EVENT_WINDOW, "overlap": list(OVERLAP),
                 "extension_end": EXTENSION_END, "seam_year": SEAM_YEAR, "step_years": list(STEP_YEARS),
                 "nest_share": NEST_SHARE, "event_share": EVENT_SHARE, "coverage_share": COVERAGE_SHARE,
                 "gur_factor": GUR_FACTOR, "n_boot": N_BOOT, "boot_seed": BOOT_SEED,
                 "mcmc_seed": DEFAULT_MCMC_SEED, "missing": "interpolate",
                 "stablebound_version": stablebound.__version__},
    "overlay": {"n_stable_groups": len(stable_geometry), "n_nested": len(NEST_DISTRICT),
                "n_inside_coverage": len(INSIDE_COVERAGE), "n_event_groups": len(EVENT_YEARS_STABLE),
                "n_crossing_groups": len(CROSSING_GROUPS)},
    "overlay_check": OVERLAY_CHECK,
    "adaptive": ADAPTIVE,
    "district_types": DISTRICT_TYPES,
    **{variable: {"rates": RATES[variable], "event_ratio": EVENT_RATIOS[variable],
                  "event_ratio_matched": EVENT_RATIO_MATCHED[variable],   # section 2b, 2026-11-22
                  "seam": SEAMS[variable],
                  "seam_by_type": SEAM_BY_TYPE[variable], "seam_by_apportioned_share": SEAM_BY_SHARE[variable],
                  "seam_by_district": SEAM_BY_DISTRICT[variable], "seam_by_state": SEAM_BY_STATE[variable],
                  "seam_clustering": SEAM_CLUSTERING[variable]}
       for variable in VARIABLES},
}
OUT_DIR.mkdir(parents=True, exist_ok=True)
(OUT_DIR / "numbers.json").write_text(json.dumps(numbers, indent=2) + "\n")
print(f"wrote {OUT_DIR / 'numbers.json'}")
