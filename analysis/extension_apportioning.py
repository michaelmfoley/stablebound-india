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
# # How to apportion the ICRISAT extension
#
# The ICRISAT extension continues ICRISAT's District Level Database (1966 districts, agricultural
# years 1966-2017) with StableBound-India's statistics for 2018-2021. The released extension
# (`figures/fig06_icrisat_comparison.py`) spreads each 1997 stable group over ICRISAT's districts by
# the share of its land in each. `analysis/breakpoint_comparisons.py` (section 3b) found that this
# adds breakpoints at the seam, and a scratch run with whole stable groups showed why: the two
# shapefiles do not line up, so a stable group that is the whole district shows only about 98% of
# its land inside it, and the extension loses about 2% every year. This notebook tests better ways
# to apportion, with the aim of continuing ICRISAT as ICRISAT itself is built.
#
# **ICRISAT's own rule.** ICRISAT's documentation (Appendix 1 and 3 of
# `DLD-Apportioned-Data-Documentation.pdf`) states it: every district formed after 1966 goes back to
# its 1966 parent; a district formed from one parent goes back whole, and one formed from several
# parents is split by the share of geographical area each parent transferred, at percentages listed
# in Appendix 3 (for example Prakasam: 46% Guntur, 38% Nellore, 16% Kurnool). ICRISAT's published
# percentages are used as they are, and as ICRISAT's statistics apply them where the two differ:
# Periyar's and Pudukkottai's rows are printed with each other's parents and applied that way, and
# three of Gujarat's 2013 districts take another district's row (section 2, `AS_PRINTED` and
# `AS_APPLIED`). Our own weighting is used only where ICRISAT gives none.
#
# **CROPGRIDS.** Land share puts crops on forest, desert and towns. CROPGRIDS (Tang et al. 2024,
# 0.05-degree crop maps for about 2020) puts them where crops grow. It is tested only as a way to
# weight our own districts: first against our own district splits, where the children report their
# own statistics after the split, then as a crop-area version of the overlay.
#
# **Measurements.**
# 1. ICRISAT's parent table, read from the documentation.
# 2. The weights that send each of our districts to ICRISAT's 1966 districts under ICRISAT's rule.
# 3. Test A. Agreement with ICRISAT over 1998-2017 for each way of apportioning (candidates below).
#    This is calibration, not a test of ICRISAT: the extension should continue ICRISAT's numbers.
#    Section 3b (added 2026-11-22) is the comparison the paper uses: ICRISAT's rule with only the
#    rows ICRISAT publishes (the fitted Gujarat rows held out), by crop, with ICRISAT's departures
#    from its table measured and reported as findings.
# 4. Test B. CROPGRIDS against land share at predicting how a split district's crop area divides
#    among its children. No ICRISAT data is used.
# 5. Test C. The seam: breakpoints at 2017-2019 in the extension built with each candidate, against
#    a control with no change of source, as in section 3b of `breakpoint_comparisons.py`.
#
# **Candidates.**
# - `released`: the extension as released (stable groups by land share; fig06's files).
# - `whole_groups`: each stable group whole to the ICRISAT district holding most of its land.
# - `cropgrids_overlay`: the released overlay with CROPGRIDS crop area in place of land area.
# - `icrisat_rule`: our districts sent to 1966 districts by ICRISAT's rule.
#
# **Inputs.** `out/06_stabilized/` (stable product, `remap.json`, `stable_1997.geojson`);
# `out/05_model_inputs/crop_stats_long.csv` (statistics by district, season and harvest year) and
# `lineage.csv`; `out/03_admin_snapshots.csv` (district names by year); the modern shapefile;
# ICRISAT's statistics, shapefile and documentation (`icrisat_stats`, `icrisat_shapefile`, the PDF
# beside the shapefile); fig06's files in `out/figures/fig06_icrisat/`; the district types in
# `out/09_breakpoint_comparisons/numbers.json`; CROPGRIDS in `data/cropgrids/` (`cropgrids`).
#
# **Output.** `out/09_extension_apportioning/numbers.json`, read by `figures/icrisat_seam_maps.py` for the
# per-district maps. Nothing else is written. About 20 minutes,
# most of it BEAST.
#
# **Design choices.**
# - Agricultural years throughout: Rabi and Summer harvests move back one year, the rule fig06 uses
#   and the one that matched ICRISAT best among every season assignment tried (scratch check, 11-19).
# - The 19 crops ICRISAT and StableBound-India share, area in 1000 ha and production in 1000 tonnes,
#   sugarcane production converted to gur (divided by 10) as ICRISAT reports it.
# - BEAST and the seam measure exactly as in `breakpoint_comparisons.py`; the released candidate
#   must reproduce that notebook's numbers and `whole_groups` the scratch checkpoint's.

# %%
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    _START = Path(__file__).resolve().parent
except NameError:                                  # notebook: no __file__
    _START = Path.cwd().resolve()
REPO = next(p for p in (_START, *_START.parents) if (p / "pipeline" / "_paths.py").exists())
sys.path.insert(0, str(REPO / "pipeline"))
from _paths import ensure_proj, require, resolve_root   # noqa: E402

ensure_proj()                                      # PROJ must point at this environment before geopandas loads
import fitz                                        # noqa: E402  PyMuPDF, reads ICRISAT's documentation
import geopandas as gpd                            # noqa: E402
import netCDF4                                     # noqa: E402  reads the CROPGRIDS maps
import shapely                                     # noqa: E402

# --- shared ICRISAT rule (begin) --- why: the rule moved to analysis/_icrisat_rule.py on 2026-11-22
# so analysis/icrisat_comparison.py (the paper's comparison) uses the same copy.
sys.path.insert(0, str(REPO / "analysis"))
import _icrisat_rule as R                          # noqa: E402  ICRISAT's Appendix 3 rule, shared
# --- shared ICRISAT rule (end) ---
import stablebound                                 # noqa: E402
from stablebound import analyze_breakpoints        # noqa: E402
from stablebound.breakpoint import DEFAULT_MCMC_SEED   # noqa: E402

ROOT, LAYOUT = resolve_root(os.environ.get("SBI_DATA_ROOT"))

# %% [markdown]
# ## Parameters

# %%
THRESHOLD = 0.9                    # a year is a breakpoint when its BEAST posterior exceeds this (paper: 0.9)
OVERLAP = (1998, 2017)             # agricultural years both StableBound-India and ICRISAT cover
EXTENSION_END = 2021               # last agricultural year of the extension
SEAM_YEAR = 2018                   # first agricultural year taken from StableBound-India
STEP_YEARS = (2016, 2017)          # ICRISAT's last years, for the size of the step at the seam
EVENT_WINDOW = 1                   # years on either side of the seam that count as "at the seam"
MIN_YEARS = 8                      # shortest series scored, as in the attribution and fig08
TOP_N = 3                          # crops per district in the top-3 set
# --- shared ICRISAT rule (begin) --- the rule's parameters now live in analysis/_icrisat_rule.py
# (edit them there): NEST_SHARE, COVERAGE_SHARE, SLIVER_SHARE, GUR_FACTOR, EQUAL_AREA_CRS, SEASON_SHIFT.
from _icrisat_rule import NEST_SHARE, COVERAGE_SHARE, SLIVER_SHARE, GUR_FACTOR, EQUAL_AREA_CRS, SEASON_SHIFT  # noqa: E402
# --- shared ICRISAT rule (end) ---
SPLIT_YEARS_AFTER = 3              # Test B: harvest years after a split averaged for the children's shares   # EDIT
MIN_SPLIT_AREA = 1.0               # Test B: a crop is scored for a split when its children hold at least this much (1000 ha)   # EDIT
N_BOOT, BOOT_SEED = 500, 0         # resamples for the 95% intervals, as in fig08

# CROPGRIDS layers for each shared crop. Bajra and ragi share the millet layer; rapeseed and
# mustard are summed.
CROPGRIDS_LAYERS = {
    "rice": ["rice"], "wheat": ["wheat"], "jowar": ["sorghum"], "bajra": ["millet"], "ragi": ["millet"],
    "maize": ["maize"], "barley": ["barley"], "arhartur": ["pigeonpea"], "groundnut": ["groundnut"],
    "sesamum": ["sesame"], "rapeseed_mustard": ["rapeseed", "mustard"], "safflower": ["safflower"],
    "castor_seed": ["castor"], "linseed": ["linseed"], "soyabean": ["soybean"], "sugarcane": ["sugarcane"],
    "cottonlint": ["cotton"], "potato": ["potato"], "onion": ["onion"]}

# The scratch checkpoint of 11-19 (memory `extension-seam-unweighted-checkpoint`): area, all crops,
# extension and control enhancement factors with whole stable groups. `whole_groups` must match.
CHECKPOINT = {"identical": (3.807, 3.21), "folds_back": (5.461, 2.048),
              "same_name_changed_shape": (3.9, 1.546), "apportioned": (20.394, 0.789)}

FIG06 = REPO / "out" / "figures" / "fig06_icrisat"
STABLE_DIR = REPO / "out" / "06_stabilized"
COMPARISONS_JSON = REPO / "out" / "09_breakpoint_comparisons" / "numbers.json"
OUT_DIR = REPO / "out" / "09_extension_apportioning"

# %% [markdown]
# ## Load the inputs

# %%
icrisat_shp_path = require("icrisat_shapefile", ROOT, LAYOUT, what="ICRISAT 1966 districts")
icrisat_doc_path = icrisat_shp_path.parent / "DLD-Apportioned-Data-Documentation.pdf"
cropgrids_dir = require("cropgrids", ROOT, LAYOUT, what="CROPGRIDS maps (doi 10.6084/m9.figshare.22491997)")

icrisat_wide = pd.read_csv(require("icrisat_stats", ROOT, LAYOUT), low_memory=False)
icrisat_geo = gpd.read_file(icrisat_shp_path)
icrisat_geo = (icrisat_geo.assign(code=icrisat_geo["Code"].astype(int))[["code", "geometry"]]
               .dissolve("code").reset_index())
modern_geo = gpd.read_file(require("modern_shapefile", ROOT, LAYOUT))[["unit_id", "geometry"]]
modern_geo["geometry"] = modern_geo.buffer(0)      # repairs the few self-intersecting polygons (islands) before unions
stable_geo = gpd.read_file(STABLE_DIR / "stable_1997.geojson")[["stable_id", "geometry"]]
stable_stats = pd.read_csv(STABLE_DIR / "stats_aggregated.csv",
                           usecols=["year", "season", "variable", "stable_id", "value", "late_reporting"],
                           low_memory=False)
remap = json.loads((STABLE_DIR / "remap.json").read_text())
unit_stats = pd.read_csv(REPO / "out" / "05_model_inputs" / "crop_stats_long.csv")
lineage = pd.read_csv(REPO / "out" / "05_model_inputs" / "lineage.csv")
snapshots = pd.read_csv(REPO / "out" / "03_admin_snapshots.csv")
comparisons = json.loads(COMPARISONS_JSON.read_text())
if "district_types" not in comparisons:
    raise SystemExit(f"{COMPARISONS_JSON} has no district types: run analysis/breakpoint_comparisons.py first")
TYPES = ["identical", "folds_back", "same_name_changed_shape", "apportioned"]
TYPE_OF = {d["unit"]: d["type"] for d in comparisons["district_types"]["districts"]}
STATE_OF = {d["unit"]: d["state"] for d in comparisons["district_types"]["districts"]}

# fig06's long files: StableBound-India on ICRISAT's districts as released, and the crop key
# (ICRISAT column prefix to our crop name). Jowar's Kharif and Rabi parts are dropped; only the
# SORGHUM total is used, so jowar is counted once.
fig06_long = pd.concat([pd.read_csv(FIG06 / f"ours_overlap_{OVERLAP[0]}_{OVERLAP[1]}_long.csv", low_memory=False),
                        pd.read_csv(FIG06 / f"ours_apportioned_{OVERLAP[1] + 1}_{EXTENSION_END}_long.csv", low_memory=False)])
fig06_long = fig06_long[~fig06_long["icr_prefix"].isin({"KHARIF SORGHUM", "RABI SORGHUM"})]
PREFIX_TO_CROP = dict(fig06_long[["icr_prefix", "crop"]].drop_duplicates().itertuples(index=False))
SHARED_CROPS = sorted(set(PREFIX_TO_CROP.values()))
# --- shared ICRISAT rule (begin) --- the module carries the same crop key; check they agree.
assert PREFIX_TO_CROP == R.PREFIX_TO_CROP, "fig06's crop key differs from analysis/_icrisat_rule.py's"
VARIABLES, VARIABLE_SUFFIX, ICRISAT_SUFFIX = R.VARIABLES, R.VARIABLE_SUFFIX, R.ICRISAT_SUFFIX
# --- shared ICRISAT rule (end) ---
print(f"{len(SHARED_CROPS)} shared crops; {len(icrisat_geo)} ICRISAT districts with polygons")


def within(df, first, last):
    """Rows of a long table whose year lies in [first, last]."""
    return df[df["year"].between(first, last)]


def finite(value, digits=3):
    """A number rounded for the JSON, or None when it is NaN or infinite."""
    value = float(value)
    return round(value, digits) if np.isfinite(value) else None


# --- shared ICRISAT rule (begin) --- name_keys and icrisat_series moved to analysis/_icrisat_rule.py.
# ICRISAT itself, as one long table per variable: positive values only, which drops its -1 (missing)
# and 0 (data for crops a district does not grow) codes.
name_keys = R.name_keys
ICRISAT = {v: within(R.icrisat_series(icrisat_wide, v, PREFIX_TO_CROP), *OVERLAP) for v in VARIABLES}
# --- shared ICRISAT rule (end) ---

# %% [markdown]
# ## 1. ICRISAT's parent table
#
# Appendix 3 of ICRISAT's documentation lists every district formed after 1966 with its parent
# districts and the percentage of geographical area each parent transferred. The table is read from
# the PDF at run time. PyMuPDF returns one cell per line; a row is recognised by its shape (district
# code, year of formation, parent name, parent code, percentage), the state is carried down from the
# row that names it, and a name broken over two lines is joined. A parent may itself be a district
# formed after 1966 (Baksa's parents include Barapet, formed 1981 from Kamrup), so each district's
# percentages are followed down to 1966 districts.
#
# Checks: every district's percentages add up to 100, every parent code is a 1966 district or a
# district in the table, and two rows read as printed (Prakasam 46/38/16, Baksa 33/33/34). The
# documentation's text gives two different counts of new districts (277 and 258), so the count is
# reported, not asserted.

# %%
# --- shared ICRISAT rule (begin) --- sections 1, 2 and 3b's rule code moved to analysis/_icrisat_rule.py
# (R.IcrisatRule, built here once); the names bound below are the ones this notebook used before the move.
icrisat_attributes = gpd.read_file(icrisat_shp_path, ignore_geometry=True)
RULE = R.IcrisatRule(icrisat_wide, icrisat_attributes, icrisat_doc_path, icrisat_geo, modern_geo, lineage,
                     snapshots, unit_stats["unit_id"].unique(),
                     own_weighting=True)   # this notebook's results were built with the land-share step (off by default since 2026-12-15)
parent_table, BASE_CODES, MULTI_PARENT, to_base = RULE.parent_table, RULE.base_codes, RULE.multi_parent, RULE.to_base
ICRISAT_TABLE = RULE.table_summary
# --- shared ICRISAT rule (end) ---
print(ICRISAT_TABLE)
print(parent_table[parent_table["code"].isin(MULTI_PARENT)].head(12).to_string(index=False))

# %% [markdown]
# ## 2. Our districts under ICRISAT's rule
#
# ICRISAT keeps a 1966 district's own data with it, whatever territory it has lost, and sends each
# district formed later back to its parents by the percentages in Appendix 3. Our districts follow
# the same procedure, in this order:
# 1. A district whose name (any name or alias it had) is a 1966 district's name goes to that
#    district whole.
# 2. Otherwise, a district whose name is in Appendix 3 goes back by ICRISAT's percentages.
# 3. Otherwise, a district lying at least `NEST_SHARE` inside one 1966 district goes to it whole
#    (ICRISAT's single-parent case, placed by geometry).
# 4. Otherwise our own weighting: land share, slivers under `SLIVER_SHARE` dropped and the rest
#    renormalized, or CROPGRIDS crop share if Test B favours it.
#
# A name counts only when the ICRISAT district it names overlaps the district's polygon, which
# settles names used in two states (Bilaspur, Hamirpur). Each district's polygon is its modern
# polygon or, for a district that no longer exists, the union of the modern districts it split into
# through the lineage. A district with less than `COVERAGE_SHARE` of its polygon in ICRISAT's
# districts is outside ICRISAT's 20 states and is left out.

# %%
# --- shared ICRISAT rule (begin) --- the polygons, land shares, names and routing are built by R.IcrisatRule (section 1 cell).
units_geo, icrisat_eq, unit_land_share = RULE.units_geo, RULE.icrisat_eq, RULE.unit_land_share
UNIT_NAMES, NAME_ALIASES, AS_PRINTED, AS_APPLIED = RULE.unit_names, R.NAME_ALIASES, R.AS_PRINTED, R.AS_APPLIED
ROUTE, RULE_WEIGHTS, OWN_WEIGHTED, land_weights = RULE.route, RULE.weights, RULE.own_weighted, R.land_weights
print(f"districts with statistics: {RULE.n_units}; with a polygon: {len(units_geo)} "
      f"({RULE.n_modern} modern, the rest from descendants)")
# --- shared ICRISAT rule (end) ---

# How much crop area takes each route, 1998-2021.
crop_area = (unit_stats[unit_stats["variable"].str.endswith("_area_ha") & unit_stats["year"].between(1998, 2022)]
             .groupby("unit_id")["value"].sum())
route_share = crop_area.groupby(crop_area.index.map(lambda u: ROUTE.get(u, "no_polygon"))).sum()
MATCHING = {"districts_by_route": pd.Series(ROUTE).value_counts().to_dict(),
            "crop_area_share_by_route": (route_share / route_share.sum()).round(4).to_dict(),
            "own_weighted_districts": sorted(OWN_WEIGHTED),
            "name_aliases": NAME_ALIASES, "appendix_rows_as_printed": sorted(AS_PRINTED),
            "appendix_rows_as_applied": AS_APPLIED}
print(MATCHING["districts_by_route"], MATCHING["crop_area_share_by_route"])
print("districts left to our own weighting:",
      sorted((sorted(UNIT_NAMES.get(u, []))[:1], round(float(unit_land_share.loc[u].max()), 2)) for u in OWN_WEIGHTED))

# %% [markdown]
# ## CROPGRIDS crop area inside a polygon
#
# A CROPGRIDS layer gives harvested area (ha) in each 0.05-degree cell. The crop area inside a
# polygon is the sum over cells of the cell's value times the share of the cell inside the polygon,
# computed exactly with shapely on cell boxes in longitude and latitude. Only India's window of the
# grid is read. The check: the sum over all modern districts equals CROPGRIDS's own India total in
# its country table, to within the area lost along the coast and borders.

# %%
with netCDF4.Dataset(cropgrids_dir / "CROPGRIDSv1.08_rice.nc") as grid:
    LAT_ALL, LON_ALL = np.asarray(grid["lat"][:]), np.asarray(grid["lon"][:])
ROWS = np.where((LAT_ALL > 5) & (LAT_ALL < 38))[0]       # India's window
COLS = np.where((LON_ALL > 67) & (LON_ALL < 98))[0]
LAT, LON = LAT_ALL[ROWS], LON_ALL[COLS]
HALF = 0.025                                             # half a cell, in degrees
LAYERS = {}
for layer in sorted({l for ls in CROPGRIDS_LAYERS.values() for l in ls}):
    with netCDF4.Dataset(cropgrids_dir / f"CROPGRIDSv1.08_{layer}.nc") as grid:
        values = np.ma.filled(grid["harvarea"][ROWS[0]:ROWS[-1] + 1, COLS[0]:COLS[-1] + 1], 0)
        LAYERS[layer] = np.clip(values, 0, None) / 1000  # ha -> 1000 ha; ocean (-1) -> 0


def cell_overlap(geometry):
    """(rows, cols, fraction) of the grid cells a polygon (longitude, latitude) covers."""
    minx, miny, maxx, maxy = geometry.bounds
    cols = np.where((LON + HALF > minx) & (LON - HALF < maxx))[0]
    rows = np.where((LAT + HALF > miny) & (LAT - HALF < maxy))[0]
    c, r = (a.ravel() for a in np.meshgrid(cols, rows))
    boxes = shapely.box(LON[c] - HALF, LAT[r] - HALF, LON[c] + HALF, LAT[r] + HALF)
    fraction = shapely.area(shapely.intersection(boxes, geometry)) / (2 * HALF) ** 2
    keep = fraction > 0
    return r[keep], c[keep], fraction[keep]


def crop_area_in(overlap, crop):
    """CROPGRIDS crop area (1000 ha) inside a polygon, from its cell overlap."""
    rows, cols, fraction = overlap
    return float(sum((LAYERS[layer][rows, cols] * fraction).sum() for layer in CROPGRIDS_LAYERS[crop]))


modern_wgs = modern_geo.to_crs("EPSG:4326")
MODERN_OVERLAP = {u: cell_overlap(g) for u, g in zip(modern_wgs["unit_id"], modern_wgs.geometry)}
rice_in_districts = sum(crop_area_in(o, "rice") for o in MODERN_OVERLAP.values())
CROPGRIDS_CHECK = {"rice_in_modern_districts_1000ha": round(rice_in_districts),
                   "rice_india_cropgrids_table_1000ha": 43760}   # India's row of Table_CROPGRIDSv1.08_COU.xlsx
print("CROPGRIDS check:", CROPGRIDS_CHECK)
assert abs(rice_in_districts / 43760 - 1) < 0.03, "CROPGRIDS India rice differs from its country table by 3% or more"

# %% [markdown]
# ## Series on ICRISAT's districts, one per candidate
#
# Each candidate is a long table of StableBound-India on ICRISAT's 1966 districts (`unit` = 1966
# code), crop, agricultural year and value, for 1998-2021.

# %%
def stable_series(variable):
    """StableBound-India on its 1997 stable groups, by agricultural year (as breakpoint_comparisons).

    Late-reporting rows move into the stable group the district belongs to; seasons are summed with
    Rabi and Summer moved back one year; values in 1000 units.
    """
    df = stable_stats[stable_stats["variable"].str.endswith(VARIABLE_SUFFIX[variable])].copy()
    late = df["late_reporting"].astype(str).str.lower().eq("true")
    df.loc[late, "stable_id"] = df.loc[late, "stable_id"].map(remap)
    df = df[df["stable_id"].isin(set(stable_geo["stable_id"]))]
    df["year"] -= df["season"].isin(["Rabi", "Summer"]).astype(int)
    df["crop"] = df["variable"].str.removesuffix(VARIABLE_SUFFIX[variable])
    annual = df.groupby(["stable_id", "crop", "year"], as_index=False)["value"].sum(min_count=1)
    annual["value"] /= 1000
    return annual.dropna(subset=["value"])


# --- shared ICRISAT rule (begin) --- unit_series, finish and apply_weights moved to analysis/_icrisat_rule.py.
def unit_series(variable):
    """StableBound-India by district (unit_id), crop and agricultural year, in 1000 units."""
    return R.unit_series(unit_stats, variable, SHARED_CROPS)


def finish(df, variable):
    """Shared crops, positive values, 1998-2021, sugarcane production in gur, integer codes."""
    return R.finish(df, variable, OVERLAP[0], EXTENSION_END, SHARED_CROPS)


apply_weights = R.apply_weights
# --- shared ICRISAT rule (end) ---


# Stable groups against ICRISAT's districts: the share of each group's land in each district (as fig06).
stable_eq = stable_geo.to_crs(EQUAL_AREA_CRS)
stable_eq["group_area"] = stable_eq.area
group_pieces = gpd.overlay(stable_eq, icrisat_eq, how="intersection", keep_geom_type=False)
group_pieces["share"] = group_pieces.area / group_pieces["group_area"]
group_share = group_pieces.groupby(["stable_id", "code"])["share"].sum()
group_coverage = group_share.groupby(level="stable_id").sum()
inside = group_coverage[group_coverage >= COVERAGE_SHARE].index
whole_to = group_share.groupby(level="stable_id").idxmax().map(lambda ix: ix[1]).loc[inside]

# CROPGRIDS version of the overlay: each piece's share of its group's CROPGRIDS crop area, per crop.
# A group with no CROPGRIDS area for a crop keeps its land shares for that crop.
pieces_wgs = group_pieces.to_crs("EPSG:4326")
groups_wgs = stable_geo.to_crs("EPSG:4326").set_index("stable_id")["geometry"]
GROUP_OVERLAP = {sid: cell_overlap(g) for sid, g in groups_wgs.items()}
cropgrids_rows = []
for piece in pieces_wgs.itertuples(index=False):
    overlap = cell_overlap(piece.geometry)
    for crop in SHARED_CROPS:
        cropgrids_rows.append((piece.stable_id, piece.code, crop, crop_area_in(overlap, crop), piece.share))
cg = pd.DataFrame(cropgrids_rows, columns=["stable_id", "unit", "crop", "piece_crop", "land_share"])
group_crop = {(sid, crop): crop_area_in(GROUP_OVERLAP[sid], crop) for sid in cg["stable_id"].unique() for crop in SHARED_CROPS}
cg["group_crop"] = [group_crop[(s, c)] for s, c in zip(cg["stable_id"], cg["crop"])]
cg["weight"] = np.where(cg["group_crop"] > 0, cg["piece_crop"] / cg["group_crop"].where(cg["group_crop"] > 0), cg["land_share"])
cg = cg.groupby(["stable_id", "unit", "crop"], as_index=False)["weight"].sum()

rule_weights = pd.DataFrame([(u, code, None, w) for u, ws in RULE_WEIGHTS.items() for code, w in ws.items()],
                            columns=["unit_id", "unit", "crop", "weight"])


def released(variable):
    """The released extension's StableBound-India values, from fig06's files."""
    df = fig06_long[fig06_long["var_type"] == variable].rename(columns={"Dist Code": "unit"})
    return finish(df, variable)


CANDIDATE_BUILDERS = {
    "released": released,
    "whole_groups": lambda v: finish(
        stable_series(v).assign(unit=lambda d: d["stable_id"].map(whole_to)).dropna(subset=["unit"])
        .groupby(["unit", "crop", "year"], as_index=False)["value"].sum(), v),
    "cropgrids_overlay": lambda v: finish(apply_weights(stable_series(v), "stable_id", cg), v),
    "icrisat_rule": lambda v: finish(apply_weights(unit_series(v), "unit_id", rule_weights), v),
}
FRAMES = {name: {v: build(v) for v in VARIABLES} for name, build in CANDIDATE_BUILDERS.items()}
for name, frames in FRAMES.items():
    print(f"{name:18s}", {v: f"{df['unit'].nunique()} districts, {len(df):,} rows" for v, df in frames.items()})

# %% [markdown]
# ## 3. Test A. Agreement with ICRISAT, 1998-2017
#
# For each candidate, every district, crop and year present in both records: the share within 0.5%
# of ICRISAT, the share within 10%, and the median gap, overall, by district type, by state and by
# year. Area only; production follows area in these records.

# %%
def agreement(frame, groups=None):
    """Agreement of a candidate with ICRISAT's area over 1998-2017."""
    both = within(frame, *OVERLAP).merge(ICRISAT["area"], on=["unit", "crop", "year"], suffixes=("", "_icrisat"))
    gap = np.abs(np.log(both["value"] / both["value_icrisat"]))
    summary = lambda g: {"n": int(len(g)), "within_0_5pct": finite((g <= np.log(1.005)).mean()),
                         "within_10pct": finite((g <= np.log(1.1)).mean()),
                         "median_gap_pct": finite(100 * np.expm1(g.median()), 2)}
    out = {"all": summary(gap)}
    for label, key in (("by_type", both["unit"].map(TYPE_OF)), ("by_state", both["unit"].map(STATE_OF)),
                       ("by_year", both["year"])):
        out[label] = {str(k): summary(g) for k, g in gap.groupby(key.values)}
    return out


TEST_A = {name: agreement(frames["area"]) for name, frames in FRAMES.items()}
print(pd.DataFrame({name: {t: a["by_type"].get(t, {}).get("within_0_5pct") for t in TYPES} | {"all": a["all"]["within_0_5pct"]}
                    for name, a in TEST_A.items()}).to_string())
print(pd.DataFrame({name: {t: a["by_type"].get(t, {}).get("within_10pct") for t in TYPES} | {"all": a["all"]["within_10pct"]}
                    for name, a in TEST_A.items()}).to_string())

# %% [markdown]
# --- published-table comparison (begin) --- why: the paper's comparison with ICRISAT (Sect. 4.4)
# needs ICRISAT's rule without weights fitted to ICRISAT's own values (decision 2026-11-22).
#
# ## 3b. The comparison for the paper: ICRISAT's table as published
#
# The paper does not release the extension. It compares StableBound-India with ICRISAT over
# 1998-2017 on ICRISAT's 1966 districts, as a check that the same Ministry statistics give the same
# numbers on another reference frame. A validation cannot use weights fitted to the record it is
# scored against, so this version holds out `AS_APPLIED`, the Gujarat rows recovered from ICRISAT's
# 2014-2017 values. Everything else is what ICRISAT publishes: the Appendix 3 percentages as
# printed, including the misprinted Periyar and Pudukkottai rows (`AS_PRINTED`), and the spelling
# aliases, which change no weight.
#
# Where ICRISAT's statistics depart from ICRISAT's published table, or where the Ministry's
# statistics have a gap, the difference is measured here and reported as a finding. None of them is
# corrected.
# - Gujarat: three districts formed in 2013 that ICRISAT's statistics split by another district's
#   Appendix 3 row, measured in their parent districts with the printed rows and with the fitted rows.
# - Tamil Nadu: Appendix 3 prints Periyar's and Pudukkottai's parents swapped. Agreement in the
#   parent districts is measured with the rows as printed and with the parents swapped back.
# - Assam: ICRISAT's Goalpara falls short of StableBound-India from agricultural year 2005. The
#   shortfall is measured as a share of Chirang's own values.
# - West Bengal: ICRISAT's Darjeeling, Midnapur and Burdwan, the three districts split in 2017, and
#   ICRISAT's state total fall short of StableBound-India in agricultural years 2016 and 2017.
# - Odisha: the Ministry's district statistics carry no Rabi season for Odisha after 1999-2000, so
#   StableBound-India's non-rice crops fall short of ICRISAT's while rice agrees.
# - Coverage: StableBound-India's districts outside ICRISAT's 20 states have no ICRISAT district
#   and are left out of the comparison.
#
# Agreement is reported overall, by crop (with fig06's metrics: R2 against the 1:1 line, Pearson r,
# relative bias), by district type and by state, for area and production.

# %%
# --- shared ICRISAT rule (begin) --- table_hits and rule_frame moved to analysis/_icrisat_rule.py.
table_hits = RULE.table_hits


def rule_frame(weights, variable):
    """StableBound-India on ICRISAT's 1966 districts with a given set of district weights."""
    return R.rule_frame(unit_stats, weights, variable, OVERLAP[0], EXTENSION_END, SHARED_CROPS)
# --- shared ICRISAT rule (end) ---


def base_code(name):
    """The 1966 code of an ICRISAT district, by the name in ICRISAT's statistics."""
    codes = set(icrisat_wide.loc[icrisat_wide["Dist Name"] == name, "Dist Code"].astype(int))
    assert len(codes) == 1, f"{name}: {codes}"
    return codes.pop()


# --- shared ICRISAT rule (begin) --- the check that table_hits reproduces section 2, and the published weights (the printed
# rows only, AS_APPLIED held out), are now in R.IcrisatRule.__init__.
table_units = RULE.table_units
PUBLISHED_WEIGHTS, HELD_OUT = RULE.published_weights, RULE.held_out
# --- shared ICRISAT rule (end) ---
PUBLISHED = {v: rule_frame(PUBLISHED_WEIGHTS, v) for v in VARIABLES}

# Check: the published frame differs from section 2's only in the 1966 districts the held-out
# districts send values to.
touched_by_held_out = {c for w in HELD_OUT.values() for ws in w.values() for c in ws}
for v in VARIABLES:
    a = FRAMES["icrisat_rule"][v][~FRAMES["icrisat_rule"][v]["unit"].isin(touched_by_held_out)]
    b = PUBLISHED[v][~PUBLISHED[v]["unit"].isin(touched_by_held_out)]
    key = ["unit", "crop", "year"]
    a, b = a.sort_values(key).reset_index(drop=True), b.sort_values(key).reset_index(drop=True)
    assert a[key].equals(b[key]) and np.allclose(a["value"], b["value"], rtol=1e-12), \
        f"{v}: the published frame changed outside the held-out districts"
print("held out (AS_APPLIED):", {u: w for u, w in HELD_OUT.items()})


# --- shared ICRISAT rule (begin) --- paired moved to analysis/_icrisat_rule.py.
def paired(frame, variable, years=OVERLAP):
    """A candidate joined to ICRISAT on (1966 code, crop, year), with the absolute log gap."""
    return R.paired(frame, ICRISAT[variable], years)
# --- shared ICRISAT rule (end) ---


def metrics(both):
    """Agreement of paired values: shares within 0.5%, 1% and 10%, median gap, and fig06's
    metrics (R2 against the 1:1 line, Pearson r, relative bias = sum of errors / ICRISAT's sum)."""
    x, y = both["value_icrisat"].to_numpy(), both["value"].to_numpy()
    err, ss_tot = y - x, np.sum((x - x.mean()) ** 2)
    return {"n": int(len(x)),
            "within_0_5pct": finite((both["gap"] <= np.log(1.005)).mean()),
            "within_1pct": finite((both["gap"] <= np.log(1.01)).mean()),
            "within_10pct": finite((both["gap"] <= np.log(1.1)).mean()),
            "median_gap_pct": finite(100 * np.expm1(both["gap"].median()), 2),
            "r2_1to1": finite(1 - np.sum(err ** 2) / ss_tot) if ss_tot > 0 else None,
            "pearson_r": finite(np.corrcoef(x, y)[0, 1]) if len(x) > 2 else None,
            "rel_bias": finite(err.sum() / x.sum(), 4)}


def breakdown(both):
    """metrics() overall, by crop, by district type, by state and by year."""
    out = {"all": metrics(both)}
    for label, key in (("by_crop", both["crop"]), ("by_type", both["unit"].map(TYPE_OF)),
                       ("by_state", both["unit"].map(STATE_OF)), ("by_year", both["year"])):
        out[label] = {str(k): metrics(g) for k, g in both.groupby(key.values)}
    return out


COMPARISON = {v: breakdown(paired(PUBLISHED[v], v)) for v in VARIABLES}
COMPARISON["as_applied_for_reference"] = {v: metrics(paired(FRAMES["icrisat_rule"][v], v)) for v in VARIABLES}
COMPARISON["held_out_districts"] = {u: {k: {str(c): round(s, 4) for c, s in ws.items()} for k, ws in w.items()}
                                    for u, w in HELD_OUT.items()}
for v in VARIABLES:
    print(f"{v}: published {COMPARISON[v]['all']}\n      as applied {COMPARISON['as_applied_for_reference'][v]}")
print(pd.DataFrame({c: {k: m[k] for k in ("n", "within_0_5pct", "within_10pct", "r2_1to1", "rel_bias")}
                    for c, m in COMPARISON["area"]["by_crop"].items()}).T.to_string())

# %%
# The findings, each measured on the published comparison.
STATE_BY_CODE = icrisat_wide.drop_duplicates("Dist Code").set_index("Dist Code")["State Name"].astype(str)
STATE_BY_CODE.index = STATE_BY_CODE.index.astype(int)


def subset(both, units=None, years=None):
    """Rows of a paired table for some 1966 districts and some years."""
    keep = both["unit"].isin(units) if units is not None else pd.Series(True, index=both.index)
    if years is not None:
        keep &= both["year"].between(*years)
    return both[keep]


area_published = paired(PUBLISHED["area"], "area")

# Gujarat: agreement in the parents of the three rotated rows, printed rows against fitted rows.
gujarat_parents = sorted(set().union(*(to_base(c) for c in AS_APPLIED.values())))
gujarat = {"rows_fitted": AS_APPLIED, "parent_codes": gujarat_parents,
           "through_2013_as_published": metrics(subset(area_published, gujarat_parents, (OVERLAP[0], 2013))),
           "2014_2017_as_published": metrics(subset(area_published, gujarat_parents, (2014, OVERLAP[1]))),
           "2014_2017_as_fitted": metrics(subset(paired(FRAMES["icrisat_rule"]["area"], "area"), gujarat_parents, (2014, OVERLAP[1])))}

# Tamil Nadu: rows 507 (Periyar) and 508 (Pudukkottai) as printed, and with the parents swapped back.
SWAP_BACK = {min(AS_PRINTED): max(AS_PRINTED), max(AS_PRINTED): min(AS_PRINTED)}
corrected_weights = dict(PUBLISHED_WEIGHTS)
for unit in table_units:
    hits = table_hits(unit, False)
    if len(hits) == 1 and (code := next(iter(hits))) in SWAP_BACK:
        corrected_weights[unit] = to_base(SWAP_BACK[code])
tn_parents = sorted(set().union(*(to_base(c) for c in AS_PRINTED)))
tamil_nadu = {"rows": sorted(AS_PRINTED), "parent_codes": tn_parents,
              "as_printed": metrics(subset(area_published, tn_parents)),
              "parents_swapped_back": metrics(subset(paired(rule_frame(corrected_weights, "area"), "area"), tn_parents))}

# Assam: ICRISAT's Goalpara shortfall (StableBound-India minus ICRISAT) as a share of Chirang's own
# value, crop-years where Chirang has at least 1000 ha.
goalpara = base_code("Goalpara")
chirang_units = [u for u, keys in UNIT_NAMES.items() if keys & {"chirang", "cirang"}]
chirang = (unit_series("area").loc[lambda d: d["unit_id"].isin(chirang_units)]
           .groupby(["crop", "year"])["value"].sum().rename("chirang"))
goal = subset(area_published, [goalpara]).set_index(["crop", "year"]).join(chirang, how="left")
goal["shortfall_share_of_chirang"] = (goal["value"] - goal["value_icrisat"]) / goal["chirang"]
assam = {"goalpara_code": goalpara, "chirang_units": chirang_units,
         "chirang_weights": {u: {str(c): round(s, 4) for c, s in PUBLISHED_WEIGHTS.get(u, {}).items()} for u in chirang_units},
         "before_2005": metrics(goal[goal.index.get_level_values("year") < 2005].reset_index()),
         "from_2005": metrics(goal[goal.index.get_level_values("year") >= 2005].reset_index()),
         "median_shortfall_share_of_chirang_from_2005":
             finite(goal.loc[(goal.index.get_level_values("year") >= 2005) & (goal["chirang"] >= 1),
                             "shortfall_share_of_chirang"].median())}

# West Bengal: the three 2017-split districts and the state total, ratio StableBound-India / ICRISAT.
wb_codes = [base_code(n) for n in ("Darjeeling", "Midnapur", "Burdwan")]
wb_state = area_published[area_published["unit"].map(STATE_BY_CODE) == "West Bengal"]
wb_totals = wb_state.groupby(["crop", "year"])[["value", "value_icrisat"]].sum()
west_bengal = {"district_codes": wb_codes,
               "districts_2010_2015": metrics(subset(area_published, wb_codes, (2010, 2015))),
               "districts_2016_2017": metrics(subset(area_published, wb_codes, (2016, OVERLAP[1]))),
               "state_ratio_by_year": {crop: {str(y): finite(r["value"] / r["value_icrisat"])
                                              for y, r in wb_totals.loc[crop].loc[2012:].iterrows()}
                                       for crop in ("rice", "maize") if crop in wb_totals.index.get_level_values("crop")}}

# Odisha: state totals, ratio StableBound-India / ICRISAT by year, rice against the other crops.
od = area_published[area_published["unit"].map(STATE_BY_CODE) == "Orissa"]
od_totals = od.assign(group=np.where(od["crop"] == "rice", "rice", "other_crops")).groupby(["group", "year"])[["value", "value_icrisat"]].sum()
odisha = {"state_ratio_by_year": {g: {str(y): finite(r["value"] / r["value_icrisat"]) for y, r in od_totals.loc[g].iterrows()}
                                  for g in ("rice", "other_crops")},
          "districts": metrics(od), "districts_rice": metrics(od[od["crop"] == "rice"]),
          "districts_other_crops": metrics(od[od["crop"] != "rice"])}

# Coverage: the share of StableBound-India's shared-crop values, 1998-2017, in districts with no
# ICRISAT weights (outside ICRISAT's 20 states, or no polygon). Production with and without
# sugarcane, whose cane tonnage would dominate the total.
last_names = snapshots.sort_values("YEAR").groupby("ADM2_ID")[["ADM2_NAME", "ADM1_NAME"]].last()
coverage = {}
for v in VARIABLES:
    s = within(unit_series(v), *OVERLAP)
    left = ~s["unit_id"].isin(PUBLISHED_WEIGHTS.keys())
    no_cane = s["crop"] != "sugarcane"
    coverage[v] = {"share_left_out": finite(s.loc[left, "value"].sum() / s["value"].sum(), 4),
                   "share_left_out_without_sugarcane": finite(s.loc[left & no_cane, "value"].sum() / s.loc[no_cane, "value"].sum(), 4)}
    if v == "area":
        by_unit = s[left].groupby("unit_id")["value"].sum()
        coverage[v]["by_state"] = {k: finite(x / s["value"].sum(), 4) for k, x in
                                   by_unit.groupby(by_unit.index.map(last_names["ADM1_NAME"])).sum().sort_values(ascending=False).items()}
        coverage[v]["largest_districts"] = [{"unit_id": u, "name": last_names.at[u, "ADM2_NAME"], "state": last_names.at[u, "ADM1_NAME"],
                                             "share": finite(x / s["value"].sum(), 4)}
                                            for u, x in by_unit.sort_values(ascending=False).head(15).items()]

FINDINGS = {"gujarat_rotated_rows": gujarat, "tamil_nadu_misprinted_rows": tamil_nadu,
            "assam_chirang_shortfall": assam, "west_bengal_2016_2017": west_bengal,
            "odisha_missing_rabi": odisha, "coverage": coverage}
for k, f in FINDINGS.items():
    print(k, json.dumps(f, default=str)[:600])
# --- published-table comparison (end) ---

# %% [markdown]
# ## 4. Test B. CROPGRIDS against land share, on our own splits
#
# When a district split after 1997, its children reported their own statistics. For each split
# whose children all still exist unchanged (each child has a modern polygon and never split again),
# each child's share of the children's combined crop area, averaged over the first
# `SPLIT_YEARS_AFTER` harvest years in which every child reports the crop, is the observed share.
# Two predictions: the child's share of the children's land, and its share of their CROPGRIDS crop
# area. The error of a split and crop is the share of crop area put in the wrong child, half the sum
# of absolute differences. Intervals come from resampling splits. No ICRISAT data is used.

# %%
annual_area = unit_stats[unit_stats["variable"].str.endswith("_area_ha")].assign(
    crop=lambda d: d["variable"].str.removesuffix("_area_ha"))
annual_area = annual_area[annual_area["crop"].isin(SHARED_CROPS)].groupby(["unit_id", "crop", "year"])["value"].sum() / 1000
later_parents = set(lineage["parent_id"])
modern_area = modern_geo.to_crs(EQUAL_AREA_CRS).set_index("unit_id").area

split_rows = []
for (parent, year), event in lineage[(lineage["event_type"] == "Split") & (lineage["event_year"] >= 1998)].groupby(["parent_id", "event_year"]):
    children = sorted(event["child_id"])
    if len(children) < 2 or any(c not in MODERN_OVERLAP or c in later_parents for c in children):
        continue
    land = modern_area.loc[children] / modern_area.loc[children].sum()
    for crop in SHARED_CROPS:
        # The first SPLIT_YEARS_AFTER years, within six of the split, in which every child reports the crop.
        complete = []
        for y in range(int(year), int(year) + 6):
            values = np.array([annual_area.get((c, crop, y), np.nan) for c in children])
            if np.all(values > 0):
                complete.append(values)
            if len(complete) == SPLIT_YEARS_AFTER:
                break
        if not complete:
            continue
        observed = np.mean([v / v.sum() for v in complete], axis=0)
        crop_cg = np.array([crop_area_in(MODERN_OVERLAP[c], crop) for c in children])
        if np.mean([v.sum() for v in complete]) < MIN_SPLIT_AREA or crop_cg.sum() <= 0:
            continue
        split_rows.append({"split": f"{parent}:{year}", "crop": crop, "n_children": len(children),
                           "error_land": 0.5 * np.abs(land.to_numpy() - observed).sum(),
                           "error_cropgrids": 0.5 * np.abs(crop_cg / crop_cg.sum() - observed).sum()})
splits = pd.DataFrame(split_rows)


def split_interval(df, column):
    """95% interval of the mean error over resampled splits."""
    rng = np.random.default_rng(BOOT_SEED)
    ids = df["split"].unique()
    by_split = {s: g[column].to_numpy() for s, g in df.groupby("split")}
    draws = [np.concatenate([by_split[s] for s in rng.choice(ids, len(ids))]).mean() for _ in range(N_BOOT)]
    return [finite(v, 4) for v in np.percentile(draws, [2.5, 97.5])]


TEST_B = {"n_splits": int(splits["split"].nunique()), "n_split_crops": len(splits),
          "pooled": {"error_land": finite(splits["error_land"].mean(), 4), "error_land_ci": split_interval(splits, "error_land"),
                     "error_cropgrids": finite(splits["error_cropgrids"].mean(), 4),
                     "error_cropgrids_ci": split_interval(splits, "error_cropgrids"),
                     "skill": finite(1 - splits["error_cropgrids"].mean() / splits["error_land"].mean())},
          "by_crop": {crop: {"n": len(g), "error_land": finite(g["error_land"].mean(), 4),
                             "error_cropgrids": finite(g["error_cropgrids"].mean(), 4),
                             "share_cropgrids_better": finite((g["error_cropgrids"] < g["error_land"]).mean())}
                      for crop, g in splits.groupby("crop")}}
CROPGRIDS_BETTER = TEST_B["pooled"]["error_cropgrids_ci"][1] < TEST_B["pooled"]["error_land"]
print({k: v for k, v in TEST_B.items() if k != "by_crop"})
print(pd.DataFrame(TEST_B["by_crop"]).T.to_string())

# Where ICRISAT gives no percentages, the ICRISAT-rule candidate uses our own weighting: CROPGRIDS
# crop shares if Test B shows CROPGRIDS beating land share, otherwise the land shares already set.
if CROPGRIDS_BETTER:
    own = units_geo.set_index("unit_id").loc[sorted(OWN_WEIGHTED)].to_crs(EQUAL_AREA_CRS)
    own_pieces = gpd.overlay(own.reset_index(), icrisat_eq, how="intersection", keep_geom_type=False).to_crs("EPSG:4326")
    rows = []
    for piece in own_pieces.itertuples(index=False):
        if unit_land_share.get((piece.unit_id, piece.code), 0) < SLIVER_SHARE:
            continue
        overlap = cell_overlap(piece.geometry)
        rows += [(piece.unit_id, piece.code, crop, crop_area_in(overlap, crop)) for crop in SHARED_CROPS]
    own_cg = pd.DataFrame(rows, columns=["unit_id", "unit", "crop", "crop_area"])
    own_cg["weight"] = own_cg["crop_area"] / own_cg.groupby(["unit_id", "crop"])["crop_area"].transform("sum")
    kept = rule_weights[~rule_weights["unit_id"].isin(OWN_WEIGHTED)]
    crop_rows = kept.drop(columns="crop").merge(pd.DataFrame({"crop": SHARED_CROPS}), how="cross")
    rule_weights = pd.concat([crop_rows, own_cg.dropna(subset=["weight"])[["unit_id", "unit", "crop", "weight"]]])
    FRAMES["icrisat_rule"] = {v: finish(apply_weights(unit_series(v), "unit_id", rule_weights), v) for v in VARIABLES}
    TEST_A["icrisat_rule"] = agreement(FRAMES["icrisat_rule"]["area"])
print("ICRISAT-rule candidate, own weighting by", "CROPGRIDS" if CROPGRIDS_BETTER else "land share")

# %% [markdown]
# ## 5. Test C. The seam for each candidate
#
# For each candidate, the extension is ICRISAT up to 2017 and the candidate from 2018; the control
# is the candidate for 1998-2021, the same districts and years with no change of source. The
# enhancement factor is the breakpoint rate within `EVENT_WINDOW` years of the seam divided by the
# rate in other years, by district type, as in section 3b of `breakpoint_comparisons.py`. The
# series scored are every shared crop with `MIN_YEARS` years of area in both ICRISAT and the
# candidate over 1998-2017, and the top three crops of each district by ICRISAT's area. Area for
# every candidate; production for the candidate with the smallest excess.

# %%
def pairs_with_years(df, min_years=MIN_YEARS):
    """(unit, crop) pairs with at least min_years years of data."""
    n = df.groupby(["unit", "crop"])["year"].nunique()
    return set(n[n >= min_years].index)


icrisat_area_totals = ICRISAT["area"].groupby(["unit", "crop"])["value"].sum()
TOP_BY_DISTRICT = set(icrisat_area_totals.sort_values(ascending=False).groupby(level="unit").head(TOP_N).index)


def crop_sets(name, variable):
    """The two crop sets for a candidate, chosen on area, kept where `variable` has enough years."""
    on_frame = lambda v: pairs_with_years(within(FRAMES[name][v], *OVERLAP)) & pairs_with_years(ICRISAT[v])
    all_crops = on_frame("area") & on_frame(variable)
    return {"all_crops": all_crops, "top3": TOP_BY_DISTRICT & all_crops}


def as_frame(pairs):
    """A set of (unit, crop) pairs as a two-column table, for merging."""
    return pd.DataFrame(sorted(pairs), columns=["unit", "crop"])


def run_beast(series, pairs):
    """BEAST posteriors (unit, crop, year, posterior) with the paper's settings."""
    subset = series.merge(as_frame(pairs))
    return analyze_breakpoints(subset, value_col="value", group_cols=("unit", "crop"), season_col=None,
                               season_filter=None, min_years=5, mcmc_seed=DEFAULT_MCMC_SEED).per_series


def unit_counts(posteriors, pairs):
    """Per-district breakpoints and data points at the seam and in the other years."""
    p = posteriors.merge(as_frame(pairs))
    flagged = p["posterior"] > THRESHOLD
    at_seam = (p["year"] - SEAM_YEAR).abs() <= EVENT_WINDOW
    p = p.assign(flagged_event=flagged & at_seam, n_event=at_seam,
                 flagged_background=flagged & ~at_seam, n_background=~at_seam)
    return p.groupby("unit")[["flagged_event", "n_event", "flagged_background", "n_background"]].sum()


def event_ratio(counts, sample=None):
    """Rate at the seam over the rate in the other years, for the (resampled) districts."""
    c = counts if sample is None else counts.reindex(sample).fillna(0)
    at_event = c["flagged_event"].sum() / c["n_event"].sum() if c["n_event"].sum() else np.nan
    background = c["flagged_background"].sum() / c["n_background"].sum()
    return at_event / background if background else np.nan


def bootstrap_interval(units, statistic):
    """95% interval of statistic(sample) over N_BOOT resamples of the districts."""
    rng = np.random.default_rng(BOOT_SEED)
    units = np.asarray(sorted(units))
    draws = [statistic(rng.choice(units, len(units))) for _ in range(N_BOOT)]
    return [round(float(v), 5) for v in np.nanpercentile(draws, [2.5, 97.5])]


def seam_step(frame, variable, pairs):
    """The step the extension has and the control lacks, |log(candidate / ICRISAT)| over STEP_YEARS."""
    mean_of = lambda df: within(df, *STEP_YEARS).merge(as_frame(pairs)).groupby(["unit", "crop"])["value"].mean()
    step = np.log(mean_of(frame) / mean_of(ICRISAT[variable])).dropna().abs()
    return {"median_step_pct": finite(100 * np.expm1(step.median()), 1),
            "share_steps_over_10pct": finite((np.expm1(step) > 0.10).mean())}


def seam_summary(posteriors, frame, variable, pairs):
    """Enhancement factors of extension and control on the given pairs, with intervals and step."""
    if not pairs:
        return None
    extension, control = unit_counts(posteriors["extension"], pairs), unit_counts(posteriors["control"], pairs)
    units = extension.index.union(control.index)
    return {"n_districts": len(units), "n_series": len(pairs),
            "extension": {"ratio": finite(event_ratio(extension)), "ci": bootstrap_interval(units, lambda s: event_ratio(extension, s))},
            "control": {"ratio": finite(event_ratio(control)), "ci": bootstrap_interval(units, lambda s: event_ratio(control, s))},
            "difference_ci": bootstrap_interval(units, lambda s: event_ratio(extension, s) - event_ratio(control, s)),
            "excess_breakpoints": int(extension["flagged_event"].sum() - control["flagged_event"].sum()),
            **seam_step(frame, variable, pairs)}


def released_extension(variable):
    """The released extension file itself (fig06), which rounds the spliced values to two decimals."""
    wide = pd.read_csv(FIG06 / f"icrisat_extended_1966_{EXTENSION_END}_raw.csv")
    columns = {f"{p}{ICRISAT_SUFFIX[variable]}": c for p, c in PREFIX_TO_CROP.items()
               if f"{p}{ICRISAT_SUFFIX[variable]}" in wide.columns}
    long = wide.melt(id_vars=["Dist Code", "Year"], value_vars=list(columns), value_name="value")
    long = long.assign(crop=long["variable"].map(columns)).rename(columns={"Dist Code": "unit", "Year": "year"})
    return within(long.loc[long["value"] > 0, ["unit", "crop", "year", "value"]].astype({"unit": int}), OVERLAP[0], EXTENSION_END)


MIN_PAIRS_MAP = 5                  # a district needs this many series for a value on the maps (as section 3b)
N_PERMUTATIONS = 999               # shuffles for the Moran's I p-value (as section 3b)
TOUCH_TOLERANCE = 100              # metres; districts this close count as neighbours (as section 3b)

# Neighbours for Moran's I: districts whose polygons, grown by TOUCH_TOLERANCE, intersect.
_grown = icrisat_eq[["code", "geometry"]]
_touching = gpd.sjoin(_grown.assign(geometry=_grown.buffer(TOUCH_TOLERANCE)), _grown, predicate="intersects")
NEIGHBOURS = _touching[_touching["code_left"] != _touching["code_right"]].groupby("code_left")["code_right"].apply(set).to_dict()


def morans_i(values):
    """Moran's I of a district value with row-standardised neighbour weights, and a one-sided
    permutation p-value (as section 3b of breakpoint_comparisons.py)."""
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
    statistic = lambda x: (x @ weights @ x) / (x @ x)
    with np.errstate(all="ignore"):                       # spurious Accelerate BLAS warnings, see section 3b
        observed = statistic(z)
        rng = np.random.default_rng(BOOT_SEED)
        shuffled = np.array([statistic(rng.permutation(z)) for _ in range(N_PERMUTATIONS)])
    return {"morans_i": finite(observed), "p_value": finite((np.sum(shuffled >= observed) + 1) / (N_PERMUTATIONS + 1), 4),
            "n_districts": len(units)}


def district_rows(posteriors, frame, variable, pairs):
    """Per-district seam counts, enhancement factors (raw and pulled towards the national value) and
    median step, for the maps. Shrinkage as section 3b: each rate gets the median district's data
    points at the record's national rate. Districts with fewer than MIN_PAIRS_MAP series get counts
    but no factor."""
    n_series = pd.Series([u for u, _ in pairs]).value_counts()
    mean_of = lambda df: within(df, *STEP_YEARS).merge(as_frame(pairs)).groupby(["unit", "crop"])["value"].mean()
    step = np.log(mean_of(frame) / mean_of(ICRISAT[variable])).dropna().abs()
    median_step = step.groupby(level="unit").median()
    records = {}
    for record in ("extension", "control"):
        c = unit_counts(posteriors[record], pairs)
        national_event = c["flagged_event"].sum() / c["n_event"].sum()
        national_background = c["flagged_background"].sum() / c["n_background"].sum()
        prior_event, prior_background = float(c["n_event"].median()), float(c["n_background"].median())
        c["ratio_shrunk"] = (((c["flagged_event"] + prior_event * national_event) / (c["n_event"] + prior_event))
                             / ((c["flagged_background"] + prior_background * national_background)
                                / (c["n_background"] + prior_background)))
        records[record] = c
    rows = []
    for unit in sorted(set(n_series.index) & set(records["extension"].index) & set(records["control"].index)):
        mapped = n_series[unit] >= MIN_PAIRS_MAP
        row = {"unit": int(unit), "type": TYPE_OF.get(unit), "state": STATE_OF.get(unit), "n_series": int(n_series[unit]),
               "median_step_pct": finite(100 * np.expm1(median_step.get(unit, np.nan)), 1)}
        for record, c in records.items():
            r = c.loc[unit]
            row[record] = {"flagged_event": int(r["flagged_event"]), "n_event": int(r["n_event"]),
                           "flagged_background": int(r["flagged_background"]), "n_background": int(r["n_background"]),
                           "ratio_shrunk": finite(r["ratio_shrunk"]) if mapped else None}
        rows.append(row)
    log_factor = {rec: {r["unit"]: np.log(r[rec]["ratio_shrunk"]) for r in rows if r[rec]["ratio_shrunk"]}
                  for rec in ("extension", "control")}
    clustering = {rec: morans_i(log_factor[rec]) for rec in log_factor}
    return rows, clustering


def score_candidate(name, variable):
    """Test C for one candidate and variable: the seam by district type for both crop sets, plus the
    per-district values and Moran's I for the maps (all crops)."""
    frame = FRAMES[name][variable]
    sets = crop_sets(name, variable)
    # The extension: the released file for the released candidate, otherwise ICRISAT to 2017 and the
    # candidate from 2018.
    extension = (released_extension(variable) if name == "released" else
                 pd.concat([ICRISAT[variable], within(frame, SEAM_YEAR, EXTENSION_END)], ignore_index=True))
    posteriors = {"extension": run_beast(extension, sets["all_crops"]), "control": run_beast(frame, sets["all_crops"])}
    result = {set_name: {"all_types": seam_summary(posteriors, frame, variable, pairs),
                         **{t: seam_summary(posteriors, frame, variable, {p for p in pairs if TYPE_OF.get(p[0]) == t}) for t in TYPES}}
              for set_name, pairs in sets.items()}
    result["by_district"], result["clustering"] = district_rows(posteriors, frame, variable, sets["all_crops"])
    return result


TEST_C = {name: {"area": score_candidate(name, "area")} for name in FRAMES}
total_excess = {name: r["area"]["all_crops"]["all_types"]["excess_breakpoints"] for name, r in TEST_C.items()}
BEST = min(total_excess, key=total_excess.get)
TEST_C[BEST]["production"] = score_candidate(BEST, "production")

for name, result in TEST_C.items():
    table = {t: {"districts": s["n_districts"], "extension": s["extension"]["ratio"], "control": s["control"]["ratio"],
                 "difference_ci": s["difference_ci"], "excess": s["excess_breakpoints"],
                 "median_step_pct": s["median_step_pct"], "steps_over_10pct": s["share_steps_over_10pct"]}
             for t, s in result["area"]["all_crops"].items() if s}
    print(f"\n{name} (area, all crops)\n" + pd.DataFrame(table).T.to_string())
print("excess breakpoints at the seam, area, all crops:", total_excess, "-> production scored for", BEST)

# The two reproduction checks: the released candidate against breakpoint_comparisons, and
# whole_groups against the scratch checkpoint.
REPRODUCTION = {}
for set_name in ("all_crops", "top3"):
    for t in ["all_types"] + TYPES:
        ours, theirs = TEST_C["released"]["area"][set_name][t], comparisons["area"]["seam_by_type"][set_name][t]
        REPRODUCTION[f"released:{set_name}:{t}"] = (ours["extension"]["ratio"], theirs["extension"]["ratio"],
                                                     ours["control"]["ratio"], theirs["control"]["ratio"])
for t, (ext, ctl) in CHECKPOINT.items():
    s = TEST_C["whole_groups"]["area"]["all_crops"][t]
    REPRODUCTION[f"whole_groups:all_crops:{t}"] = (s["extension"]["ratio"], ext, s["control"]["ratio"], ctl)
mismatch = {k: v for k, v in REPRODUCTION.items() if abs(v[0] - v[1]) > 0.002 or abs(v[2] - v[3]) > 0.002}
print("reproduction mismatches:", mismatch or "none")
assert not mismatch, "the seam code here does not reproduce breakpoint_comparisons or the checkpoint"

# %% [markdown]
# ## Write the numbers

# %%
numbers = {
    "settings": {"threshold": THRESHOLD, "overlap": list(OVERLAP), "extension_end": EXTENSION_END,
                 "seam_year": SEAM_YEAR, "step_years": list(STEP_YEARS), "event_window": EVENT_WINDOW,
                 "min_years": MIN_YEARS, "top_n": TOP_N, "nest_share": NEST_SHARE, "coverage_share": COVERAGE_SHARE,
                 "sliver_share": SLIVER_SHARE, "gur_factor": GUR_FACTOR, "split_years_after": SPLIT_YEARS_AFTER,
                 "min_split_area_1000ha": MIN_SPLIT_AREA, "n_boot": N_BOOT, "boot_seed": BOOT_SEED,
                 "mcmc_seed": DEFAULT_MCMC_SEED, "cropgrids_version": "1.08", "season_shift": SEASON_SHIFT,
                 "stablebound_version": stablebound.__version__},
    "icrisat_table": ICRISAT_TABLE,
    "matching": MATCHING | {"own_weighting_by": "cropgrids" if CROPGRIDS_BETTER else "land_share"},
    "cropgrids_check": CROPGRIDS_CHECK,
    "test_a": TEST_A,
    "comparison_published": COMPARISON,    # published-table comparison (section 3b), 2026-11-22
    "findings": FINDINGS,                  # published-table comparison (section 3b), 2026-11-22
    "test_b": TEST_B,
    "test_c": TEST_C | {"best_candidate": BEST, "excess_by_candidate": total_excess},
    "reproduction": {k: list(v) for k, v in REPRODUCTION.items()},
}
OUT_DIR.mkdir(parents=True, exist_ok=True)
(OUT_DIR / "numbers.json").write_text(json.dumps(numbers, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x)) + "\n")
print(f"wrote {OUT_DIR / 'numbers.json'}")
