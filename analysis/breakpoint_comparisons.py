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
#    District Level Database have, compared with StableBound-India? ICRISAT is itself a
#    stable-boundary record: it sums every district created after 1966 back into its 1966
#    parent, so its 311 districts are larger than StableBound-India's 1997 stable groups. The
#    comparison runs in two steps, and each step changes one thing.
#    - StableBound-India on its stable groups, against StableBound-India area-weighted onto
#      ICRISAT's 1966 districts. The statistics are the same and only the size of the units changes.
#    - StableBound-India on ICRISAT's districts, against ICRISAT. The districts, years and crops
#      are the same and only the source of the statistics changes.
# 2. **ICRISAT's event-to-background ratio.** fig08 compares the breakpoint rate within one year
#    of a boundary-change event with the rate in all other years of the same series. This
#    notebook computes that ratio for ICRISAT, for StableBound-India on ICRISAT's districts, and
#    for StableBound-India's stable groups, on the same events over the years both records cover.
# 3. **The extension seam.** The ICRISAT extension appends StableBound-India's 2018-2021 values
#    to ICRISAT's 1966-2017 record without adjustment. The same ratio, with the seam as the
#    event, shows whether the splice adds breakpoints.
# 4. **Production for the adaptive coarsening figure (fig09).** fig09 counts breakpoints in
#    planted area for polygons merged at each coarsening threshold q. This notebook counts them
#    in production for the same polygons.
#
# **Inputs.**
# - `out/06_stabilized/`: the stable product (`stats_aggregated.csv`), `remap.json` and the 1997
#   stable groups' geometry (`stable_1997.geojson`), from pipeline stage 06.
# - `out/05_model_inputs/lineage.csv`: the boundary-change events, from stage 05.
# - ICRISAT's published district table and its 1966 district shapefile, found through
#   `pipeline/_paths.py` (`icrisat_stats`, `icrisat_shapefile`).
# - Three files written by `figures/fig06_icrisat_comparison.py` in `out/figures/fig06_icrisat/`:
#   StableBound-India on ICRISAT's districts for 1998-2017 and for 2018-2021, and the extension.
# - fig09's cache of adaptive polygons, `analysis/adaptive/breakpoint_counts_1997_2022.csv`,
#   which lists every polygon's member stable groups at each q.
#
# **Output.** `out/09_breakpoint_comparisons/numbers.json`, read by
# `figures/fig09_breakpoint_rate.py` (the ICRISAT reference lines) and
# `pipeline/07_paper_stats.py` (the paper's macros). Nothing else is written, and nothing is
# cached: the BEAST runs take several minutes.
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
    # StableBound-India on ICRISAT's districts; the full ICRISAT record, the extension and the
    # control are used only with the fig09 and top-3 crop sets.
    rate_pairs = pairs_for(variable, "fig09", "frame") | pairs_for(variable, "top3", "frame")
    event_pairs = pairs_for(variable, "events", "frame")
    stable_pairs = set().union(*(pairs_for(variable, cs, "stable") for cs in STABLE_PAIRS))
    POSTERIORS[variable] = {"stable": run_beast(variable, "stable", stable_pairs)}
    for record in ("icrisat_frame", "icrisat"):
        POSTERIORS[variable][record] = run_beast(variable, record, rate_pairs | event_pairs)
    for record in ("icrisat_full", "extension", "control"):
        POSTERIORS[variable][record] = run_beast(variable, record, rate_pairs)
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
    **{variable: {"rates": RATES[variable], "event_ratio": EVENT_RATIOS[variable], "seam": SEAMS[variable]}
       for variable in VARIABLES},
}
OUT_DIR.mkdir(parents=True, exist_ok=True)
(OUT_DIR / "numbers.json").write_text(json.dumps(numbers, indent=2) + "\n")
print(f"wrote {OUT_DIR / 'numbers.json'}")
