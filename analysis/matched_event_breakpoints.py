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
# # Breakpoint comparisons: name matching, StableBound-India and ICRISAT on the same events
#
# This notebook computes one measurement for the paper, for planted area and for production:
# breakpoint_enrichment's event-to-background ratio for three records scored on one matched sample of events,
# crops and agricultural years (1998-2017). The records are name-matched series,
# StableBound-India's base-year stable groups (1998 since 2026-12-17), and ICRISAT's 1966 districts. Only the handling of
# boundary change differs between them. The method is described in section 2b below.
#
# 2026-12-16: sections 1 (breakpoint rate against ICRISAT), "Can the ICRISAT reference lines sit
# on adaptive_coarsening_rate?", 2 (ICRISAT's event-to-background ratio), 3 and 3b (the extension seam) and 4
# (production for adaptive_coarsening_rate's adaptive polygons) were removed, with everything only they used: the
# reads of fig06's outputs, StableBound-India area-weighted onto ICRISAT's districts, the
# extension, the adaptive cache, and the BEAST runs behind those sections. They were archived with
# the ICRISAT extension; see archive/README.md. Section 2b is unchanged. The last version with
# every section is in the git history, at commit 7d8fc61 and earlier.
#
# **Inputs.**
# - `out/06_stabilized/`: the stable product (`stats_aggregated.csv`), `remap.json` and the base-year
#   stable groups' geometry (`stable_<BASE_YEAR>.geojson`), from pipeline stage 06.
# - `out/05_model_inputs/lineage.csv`: the boundary-change events, from stage 05.
# - `out/05_model_inputs/crop_stats_long.csv`: the district statistics, for the name-matched
#   series.
# - ICRISAT's published district table and its 1966 district shapefile, found through
#   `pipeline/_paths.py` (`icrisat_stats`, `icrisat_shapefile`).
# - The crop key (ICRISAT column prefix to our crop name), `PREFIX_TO_CROP` in
#   `analysis/_icrisat_rule.py`.
#
# **Output.** `out/analysis/matched_event_breakpoints/numbers.json`, read by `analysis/paper_macros.py`
# (the paper's macros). Nothing else is written, and nothing is cached.
#
# **Steps.** Parameters; load inputs; build the series; overlay the stable groups on ICRISAT's
# districts; shared tools; section 2b (which runs BEAST); write the numbers.
#
# **Design choices.**
# - BEAST runs with the paper's settings (seed 1, gaps filled by interpolation), and a year is a
#   breakpoint when its posterior exceeds 0.9.
# - All comparisons with ICRISAT use agricultural years 1998-2017, the years both records cover.
# - The sample is chosen on area, and production is scored on the same pairs wherever production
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
sys.path.insert(0, str(REPO / "analysis"))
from _paths import ensure_proj, require, resolve_root   # noqa: E402

# PROJ must point at this environment's database before geopandas loads (see pipeline/_paths.py).
ensure_proj()
import geopandas as gpd   # noqa: E402

import stablebound   # noqa: E402
from stablebound import analyze_breakpoints   # noqa: E402
from stablebound.breakpoint import DEFAULT_MCMC_SEED   # noqa: E402
# 2026-12-16: the crop key comes from _icrisat_rule instead of fig06's long files (archived with
# the ICRISAT extension; see archive/README.md). It is the same 19-crop map.
from _icrisat_rule import PREFIX_TO_CROP   # noqa: E402

ROOT, LAYOUT = resolve_root(os.environ.get("SBI_DATA_ROOT"))

# %% [markdown]
# ## Parameters
#
# Values tagged `# EDIT` can be changed; the rest repeat settings of other notebooks and should
# stay in step with them.

# %%
VARIABLES = ["area", "production"]        # every measurement is made for both
THRESHOLD = 0.9                           # a year is a breakpoint when its BEAST posterior exceeds this (paper: 0.9)
THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]   # breakpoint_enrichment's sensitivity axis, for the event ratios
MIN_YEARS_FIG09 = 5                       # shortest series BEAST is run on, as in adaptive_coarsening_rate (every matched series has at least MIN_YEARS_TOP)
MIN_YEARS_TOP = 8                         # shortest series kept, as in the attribution and breakpoint_enrichment
EVENT_WINDOW = 1                          # years on either side of an event that count as "at the event" (paper: 1)
OVERLAP = (1998, 2017)                    # agricultural years covered by both StableBound-India and ICRISAT
EVENT_SHARE = 0.1                         # a 1966 district takes a stable group's events when this share of the group lies there   # EDIT
COVERAGE_SHARE = 0.5                      # a stable group is inside ICRISAT's coverage when this share of it lies in ICRISAT's districts   # EDIT
EQUAL_AREA_CRS = "ESRI:102028"            # India Lambert azimuthal equal-area, as in fig06
N_BOOT, BOOT_SEED = 500, 0                # resamples of units for the 95% intervals, as in breakpoint_enrichment

STABLE_DIR = REPO / "out" / "06_stabilized"
OUT_DIR = REPO / "out" / "analysis" / "matched_event_breakpoints"   # this script's own folder

# %% [markdown]
# ## Load the inputs

# %%
# The stable product, one row per (stable group, year, season, variable).
stable_stats = pd.read_csv(STABLE_DIR / "stats_aggregated.csv",
                           usecols=["year", "season", "variable", "stable_id", "value", "late_reporting",
                                    "constituent_ids"],   # constituent_ids: 2026-12-23, for stable_dated_as_rabi
                           low_memory=False)
remap = json.loads((STABLE_DIR / "remap.json").read_text())          # district id -> stable group id
from _window import BASE_YEAR   # noqa: E402  2026-12-17, base-1998 branch
stable_geometry = gpd.read_file(STABLE_DIR / f"stable_{BASE_YEAR}.geojson")[["stable_id", "geometry"]]   # was stable_1997
stable_ids_with_geometry = set(stable_geometry["stable_id"])

# ICRISAT's table (one wide row per district and year) and its 1966 districts. The shapefile
# carries the district code in `Code`.
icrisat_wide = pd.read_csv(require("icrisat_stats", ROOT, LAYOUT, what="ICRISAT apportioned statistics"))
icrisat_geometry = gpd.read_file(require("icrisat_shapefile", ROOT, LAYOUT, what="ICRISAT 1966 districts"))
icrisat_geometry = icrisat_geometry.assign(unit=icrisat_geometry["Code"].astype(int))[["unit", "geometry"]]

lineage = pd.read_csv(REPO / "out" / "05_model_inputs" / "lineage.csv")

# The crop key pairs each ICRISAT column prefix with a StableBound-India crop name. Jowar is
# ICRISAT's SORGHUM total; its Kharif and Rabi parts are not in the key, so jowar is counted once.
SHARED_CROPS = set(PREFIX_TO_CROP.values())
print(f"{len(SHARED_CROPS)} crops carried by both StableBound-India and ICRISAT")

# %% [markdown]
# ## Build the series
#
# Every series is a long table of `unit`, `crop`, `year` and `value`, with area in 1000 ha and
# production in 1000 tonnes, ICRISAT's units. A unit is a stable group id for StableBound-India's
# stable groups and an ICRISAT district code for ICRISAT.
#
# ICRISAT labels years by agricultural year (July to June, named by its first calendar year).
# StableBound-India's Rabi and Summer harvests therefore move back one year before any comparison
# with ICRISAT, and so do the Whole Year rows dated at their second year (2026-12-23; see
# pipeline/_whole_year_rule.py).
#
# ICRISAT codes missing values as -1, and crops not grown in a particular district receive zeros
# for their area, production, and yield. Both -1 and 0 values are treated as missing so that
# ICRISAT's breakpoint rate is counted with the same base as StableBound-India, which has no rows
# for crops a unit does not grow.

# %%
VARIABLE_SUFFIX = {"area": "_area_ha", "production": "_production_mt"}            # stable product names
ICRISAT_SUFFIX = {"area": " AREA (1000 ha)", "production": " PRODUCTION (1000 tons)"}   # ICRISAT column names


_MOVED_KEYS = None


def moved_keys():
    """(unit_id, year, variable) of every Whole Year row stage 02 dated at the second year of its
    agricultural year (pipeline/_whole_year_rule.py, 2026-12-23), from stage 05's list; read once,
    on first use, so the harvest-year runs of this script do not need the file."""
    global _MOVED_KEYS
    if _MOVED_KEYS is None:
        from _whole_year_rule import read_moved_rows
        moved = read_moved_rows(REPO / "out")
        _MOVED_KEYS = set(zip(moved["unit_id"], moved["year"], moved["variable"]))
    return _MOVED_KEYS


def stable_dated_as_rabi(df):
    """True for a Whole Year stable cell any of whose constituent districts holds a row stage 02
    dated at the second year (2026-12-23). Prints how many cells mix moved and unmoved districts:
    such a cell would move back as a whole, so the count should be 0."""
    keys = moved_keys()
    wy = df["season"].eq("Whole Year")
    flags, mixed = [], 0
    for is_wy, ids, y, v in zip(wy, df["constituent_ids"].astype(str), df["year"], df["variable"]):
        if not is_wy:
            flags.append(False); continue
        hits = [(u.strip(), y, v) in keys for u in ids.split(",") if u.strip()]
        mixed += int(any(hits) and not all(hits))
        flags.append(any(hits))
    print(f"  dated-as-Rabi Whole Year stable cells: {sum(flags):,}; mixing moved and unmoved districts: {mixed}")
    return pd.Series(flags, index=df.index)


def stable_series(variable, agricultural_year):
    """StableBound-India on its base-year stable groups: one annual value per (stable group, crop, year).

    Late-reporting rows (a district that kept reporting after its lineage event) move into the
    stable group the district belongs to, and seasons are summed, as in the adaptive coarsening
    experiment behind adaptive_coarsening_rate. With agricultural_year=True, Rabi and Summer harvests move back one
    year to ICRISAT's convention. Values are divided by 1000 into ICRISAT's units.
    """
    df = stable_stats[stable_stats["variable"].str.endswith(VARIABLE_SUFFIX[variable])].copy()
    late = df["late_reporting"].astype(str).str.lower().eq("true")
    df.loc[late, "stable_id"] = df.loc[late, "stable_id"].map(remap)
    df = df[df["stable_id"].isin(stable_ids_with_geometry)]      # adaptive_coarsening_rate keeps only groups with a polygon
    if agricultural_year:
        df["year"] -= (df["season"].isin(["Rabi", "Summer"]) | stable_dated_as_rabi(df)).astype(int)
    df["crop"] = df["variable"].str.removesuffix(VARIABLE_SUFFIX[variable])
    annual = df.groupby(["stable_id", "crop", "year"], as_index=False)["value"].sum(min_count=1)
    annual["value"] /= 1000
    return annual.rename(columns={"stable_id": "unit"}).dropna(subset=["value"])


def icrisat_series(wide, variable):
    """ICRISAT's wide table as a long table.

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


def within(df, first, last):
    """Rows of a long table whose year lies in [first, last]."""
    return df[df["year"].between(first, last)]


# SERIES[variable][record] -> long table. The record names are used throughout the notebook;
# section 2b adds "name_matched".
SERIES = {}
for variable in VARIABLES:
    SERIES[variable] = {
        "stable": within(stable_series(variable, True), *OVERLAP),
        "icrisat": within(icrisat_series(icrisat_wide, variable), *OVERLAP),
    }

for variable in VARIABLES:
    print(variable)
    for name, df in SERIES[variable].items():
        print(f"  {name:20s} {df['unit'].nunique():4d} units  {df['year'].min()}-{df['year'].max()}  {len(df):7,d} rows")

# %% [markdown]
# ## Overlay the stable groups on ICRISAT's districts
#
# Section 2b needs to know where each base-year stable group lies among the 1966 districts. Both
# layers are projected to an equal-area projection, intersected, and each piece's area is divided
# by its stable group's area. The result is the share of each stable group in each district.
# Two facts come from these shares.
#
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

coverage = shares.groupby(level="stable_id").sum()
INSIDE_COVERAGE = set(coverage[coverage >= COVERAGE_SHARE].index)
print(f"stable groups: {len(stable_geometry)}; inside ICRISAT's coverage: {len(INSIDE_COVERAGE)}")

# breakpoint_enrichment's events: territorial events (split, merge, redistribute) whose child keeps the parent's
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

n_in_window = sum(1 for y in events["event_year"] if OVERLAP[0] - EVENT_WINDOW <= y <= OVERLAP[1] + EVENT_WINDOW)
print(f"events: {len(events)}, of which {n_in_window} have years at the event inside {OVERLAP[0]}-{OVERLAP[1]}")
print(f"stable groups with events: {len(EVENT_YEARS_STABLE)}; whose events cross 1966 lines: {len(CROSSING_GROUPS)}")

# %% [markdown]
# ## Shared tools: series selection, BEAST, event ratios and intervals
#
# A series is one (unit, crop) pair. BEAST runs each series on its own and returns a posterior
# for every year with data. The breakpoint rate is the number of breakpoints divided by the
# number of data points, summed over units before dividing, as in adaptive_coarsening_rate. The event ratio is the
# rate within `EVENT_WINDOW` years of an event divided by the rate in all other years of the same
# series, as in breakpoint_enrichment. Intervals come from resampling units with replacement.

# %%
def pairs_with_years(df, min_years):
    """The (unit, crop) pairs of a long table with at least min_years years of data."""
    n = df.groupby(["unit", "crop"])["year"].nunique()
    return set(n[n >= min_years].index)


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


# POSTERIORS[variable][record] -> posteriors, filled by section 2b.
POSTERIORS = {variable: {} for variable in VARIABLES}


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


def event_ratio(counts, sample=None):
    """Rate within EVENT_WINDOW years of an event divided by the rate in the other years."""
    c = pick(counts, sample)
    at_event = c["flagged_event"].sum() / c["n_event"].sum() if c["n_event"].sum() else np.nan
    background = c["flagged_background"].sum() / c["n_background"].sum()
    return at_event / background if background else np.nan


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
# --- matched event ratio (begin) --- why: the paper's sentence setting name matching beside
# StableBound-India and ICRISAT needs the three records scored on one sample (2026-11-22).
#
# ## 2b. Name matching, StableBound-India and ICRISAT on the same events
#
# breakpoint_enrichment compares name-matched series with StableBound-India's stable groups over harvest years
# 1998-2022 (the release window). To set name matching beside ICRISAT, the three records are scored here on one sample
# of agricultural years 1998-2017, so that only the handling of boundary change differs between
# them.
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
# The threshold, window and intervals are those of the shared tools above. A paired interval for
# the name-matched ratio over the stable groups' ratio comes from resampling stable groups, each
# taking the name-matched series of its events with it. A 1966 district is larger than the
# territory an event moves, so ICRISAT's ratio reflects unit size as well as ICRISAT's
# apportioning.

# %%
district_stats = pd.read_csv(REPO / "out" / "05_model_inputs" / "crop_stats_long.csv", low_memory=False)


def district_series(variable):
    """StableBound-India by district (unit_id), crop and agricultural year, in 1000 units.

    The same rule as `stable_series` on the districts themselves: Rabi and Summer move back one
    year and every season is summed.
    """
    df = district_stats[district_stats["variable"].str.endswith(VARIABLE_SUFFIX[variable])].copy()
    keys = moved_keys()   # the Whole Year rows dated at their second year go back a year too (2026-12-23)
    _m = pd.Series([k in keys for k in zip(df["unit_id"], df["year"], df["variable"])], index=df.index)
    df["year"] -= (df["season"].isin(["Rabi", "Summer"]) | (df["season"].eq("Whole Year") & _m)).astype(int)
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

    # BEAST on the matched pairs of each record.
    # 2026-12-16: the check that the stable and ICRISAT posteriors here equal section 2's for the
    # same series was removed with section 2 (archived with the ICRISAT extension; see
    # archive/README.md). BEAST seeds each series on its own, so those posteriors never depended
    # on section 2's runs.
    for record, source in (("name_matched", "name_matched"), ("stable", "stable"), ("icrisat", "icrisat")):
        POSTERIORS[variable][f"matched_{record}"] = run_beast(variable, source, pairs[record])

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
# ## Write the numbers
#
# 2026-12-16: only section 2b's numbers and the settings and overlay counts behind them are
# written. The keys of the removed sections (rates, event_ratio, seam, seam_by_*, overlay_check,
# adaptive, district_types, overlay n_nested and the extension's settings) were archived with the
# ICRISAT extension; see archive/README.md.

# %%
numbers = {
    "settings": {"variables": VARIABLES, "threshold": THRESHOLD, "thresholds": THRESHOLDS,
                 "min_years_fig09": MIN_YEARS_FIG09, "min_years_top": MIN_YEARS_TOP,
                 "event_window": EVENT_WINDOW, "overlap": list(OVERLAP),
                 "event_share": EVENT_SHARE, "coverage_share": COVERAGE_SHARE,
                 "n_boot": N_BOOT, "boot_seed": BOOT_SEED,
                 "mcmc_seed": DEFAULT_MCMC_SEED, "missing": "interpolate",
                 "stablebound_version": stablebound.__version__},
    "overlay": {"n_stable_groups": len(stable_geometry),
                "n_inside_coverage": len(INSIDE_COVERAGE), "n_event_groups": len(EVENT_YEARS_STABLE),
                "n_crossing_groups": len(CROSSING_GROUPS)},
    **{variable: {"event_ratio_matched": EVENT_RATIO_MATCHED[variable]}   # section 2b, 2026-11-22
       for variable in VARIABLES},
}
OUT_DIR.mkdir(parents=True, exist_ok=True)
(OUT_DIR / "numbers.json").write_text(json.dumps(numbers, indent=2) + "\n")
print(f"wrote {OUT_DIR / 'numbers.json'}")
