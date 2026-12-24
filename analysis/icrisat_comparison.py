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
# # StableBound-India against ICRISAT, district by district (paper Sect. 4.4, test 1)
#
# **Question.** ICRISAT's District Level Database and StableBound-India both start from the
# Ministry of Agriculture's district statistics. Placed on the same districts, do they give the same
# numbers? Agreement here shows fidelity to the shared source; it does not test stabilization
# (Sect. 4.1 does that).
#
# **Design.** Our district statistics are sent to ICRISAT's 1966 districts by ICRISAT's own rule,
# as ICRISAT publishes it (Appendix 3 of its documentation, read from the PDF; the fitted Gujarat
# rows held out), in `analysis/_icrisat_rule.py`. A *cell* is one 1966 district, crop and
# agricultural year, 1998-2017, for area (1000 ha) and production (1000 t, sugarcane as gur). The
# gap of a cell is g = |log(ours / ICRISAT)|.
# - **Suspected defects.** A cell that takes any weight from a district-crop-year flagged in
#   `pipeline/suspected_defects.csv` is dropped on both sides, as a user of the record would drop it.
# - **Floor.** A cell is scored only when ICRISAT's value is at least `FLOOR` (1,000 ha or 1,000 t):
#   ICRISAT publishes two decimals of 1000 units, so below 500 ha its rounding alone exceeds 1%.
# - **One-sided cells.** Cells only one record reports (ours > 0 where ICRISAT's is 0; ICRISAT > 0
#   where we have no value) are counted in each direction, not scored.
#
# **Metrics**, per crop and over all crops, for area and production:
# 1. share of scored cells within 1% (g <= log 1.01), unweighted;
# 2. share within 10%;
# 3. relative bias, sum(ours - ICRISAT) / sum(ICRISAT), signed;
# 4. change r: for each district-crop series with at least `MIN_CHANGES` year-to-year changes, the
#    Pearson r of the two records' changes of log value between consecutive scored years (gaps are
#    not bridged); the crop's value is the median over its series, each series counting once. A
#    constant offset gives r = 1; r measures whether the two records move together. The median is
#    used because one bad cell ruins its own series' r but should not move the crop's summary;
#    the mean, the pooled r and the share of series below 0.5 are kept in the JSON.
#
# Agreement over all crops is also reported without Orissa, whose district files lack the Rabi
# season after 1999-2000 (non-rice crops), so the cause of the largest departure is visible.
#
# **Inputs.** `out/05_model_inputs/crop_stats_long.csv`, `lineage.csv`, `crop_lookup.csv`;
# `out/03_admin_snapshots.csv`; `out/04_crop_stats_with_ids.csv` (to place the defect flags); the
# modern shapefile; ICRISAT's statistics, shapefile and documentation PDF.
#
# **Outputs**, all in this script's own folder `out/analysis/icrisat_comparison/`: `numbers.json`
# (everything the paper quotes and the checks), `icrisat_table.tex` (the table body) and the
# paper figure `icrisat_ecdf.{pdf,png}`. A few minutes; no BEAST.

# %%
# %matplotlib inline
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    _START = Path(__file__).resolve().parent
except NameError:                                  # notebook: no __file__
    _START = Path.cwd().resolve()
REPO = next(p for p in (_START, *_START.parents) if (p / "pipeline" / "_paths.py").exists())
for sub in ("analysis", "pipeline", "figures"):
    sys.path.insert(0, str(REPO / sub))
from _paths import ensure_proj, require, resolve_root   # noqa: E402

ensure_proj()                                      # PROJ must point at this environment before geopandas loads
import geopandas as gpd                            # noqa: E402

import _icrisat_rule as R                          # noqa: E402  ICRISAT's Appendix 3 rule
import _plot_config as pc                          # noqa: E402  the shared figure style; importing it applies the style
import _table_macros as M                          # noqa: E402  the LaTeX cell macros shared with the FAOSTAT table
from _crops import display                         # noqa: E402  printed crop names

ROOT, LAYOUT = resolve_root(os.environ.get("SBI_DATA_ROOT"))
pd.set_option("display.width", 200)

# %% [markdown]
# ## Parameters

# %%
OVERLAP = (1998, 2017)             # agricultural years both records cover
FLOOR = 1.0                        # a cell is scored when ICRISAT's value is at least this (1000 ha or 1000 t)   # EDIT
WITHIN = {"within_0_5pct": 1.005, "within_1pct": 1.01, "within_10pct": 1.10}   # ratio thresholds for the shares
MIN_CHANGES = 8                    # a series enters the change r with at least this many year-to-year changes (as fig06, breakpoints)   # EDIT
# The table's colour thresholds are NOT set here: the table body carries the values in macros
# (\binOne, \binTen, \binBias) and the paper's preamble sets the thresholds and colours
# (`analysis/_table_macros.py`, printed into the table's header comment), so they can be changed on
# Overleaf without rerunning anything.
OUT_DIR = REPO / "out" / "analysis" / "icrisat_comparison"   # this script's own folder
TABLE_TEX = OUT_DIR / "icrisat_table.tex"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## Load the inputs

# %%
icrisat_shp_path = require("icrisat_shapefile", ROOT, LAYOUT, what="ICRISAT 1966 districts")
icrisat_doc_path = icrisat_shp_path.parent / "DLD-Apportioned-Data-Documentation.pdf"
icrisat_wide = pd.read_csv(require("icrisat_stats", ROOT, LAYOUT), low_memory=False)
icrisat_geo = gpd.read_file(icrisat_shp_path)
icrisat_attributes = icrisat_geo.drop(columns="geometry")
icrisat_geo = (icrisat_geo.assign(code=icrisat_geo["Code"].astype(int))[["code", "geometry"]]
               .dissolve("code").reset_index())
modern_geo = gpd.read_file(require("modern_shapefile", ROOT, LAYOUT))[["unit_id", "geometry"]]
modern_geo["geometry"] = modern_geo.buffer(0)      # repairs the few self-intersecting polygons (islands) before unions
unit_stats = pd.read_csv(REPO / "out" / "05_model_inputs" / "crop_stats_long.csv")
lineage = pd.read_csv(REPO / "out" / "05_model_inputs" / "lineage.csv")
crop_lookup = pd.read_csv(REPO / "out" / "05_model_inputs" / "crop_lookup.csv", dtype=str)
snapshots = pd.read_csv(REPO / "out" / "03_admin_snapshots.csv")
STATE_OF = (icrisat_wide.drop_duplicates("Dist Code").set_index("Dist Code")["State Name"].astype(str))
STATE_OF.index = STATE_OF.index.astype(int)
print(f"{len(R.SHARED_CROPS)} shared crops; {len(icrisat_geo)} ICRISAT districts with polygons")

# %% [markdown]
# ## ICRISAT's rule, as published
#
# `published_weights` sends each of our districts to the 1966 districts: by 1966 name, by
# Appendix 3 percentages as printed, or whole by geometry. A district none of these places is left
# out (land-share weighting is off; see `_icrisat_rule.py`, step 4).

# %%
RULE = R.IcrisatRule(icrisat_wide, icrisat_attributes, icrisat_doc_path, icrisat_geo, modern_geo, lineage,
                     snapshots, unit_stats["unit_id"].unique())
WEIGHTS = RULE.published_weights
print(RULE.table_summary)
print("districts by route:", pd.Series(RULE.route).value_counts().to_dict())
print("held out (AS_APPLIED):", RULE.held_out)

VARIABLES = R.VARIABLES
OURS = {v: R.rule_frame(unit_stats, WEIGHTS, v, *OVERLAP) for v in VARIABLES}
ICRISAT = {v: R.within(R.icrisat_series(icrisat_wide, v), *OVERLAP) for v in VARIABLES}
# The crops ICRISAT publishes for each variable (no production for potato and onion).
ICRISAT_CROPS = {v: {c for p, c in R.PREFIX_TO_CROP.items() if f"{p}{R.ICRISAT_SUFFIX[v]}" in icrisat_wide.columns}
                 for v in VARIABLES}
KEY = ["unit", "crop", "year"]
for v in VARIABLES:
    print(f"{v}: ours {len(OURS[v]):,} cells, ICRISAT {len(ICRISAT[v]):,} cells; ICRISAT crops {len(ICRISAT_CROPS[v])}")

# %% [markdown]
# ## Paired cells
#
# Every (district, crop, year) both records report, before the floor and the defect drop.
# Until 2026-12-15 this section also asserted that these cells equal section 3b of
# `analysis/extension_apportioning.py` (archived 2026-12-16), which proved the rule moved to `_icrisat_rule.py`
# unchanged. That check ended when the land-share step became opt-in (off here, on there),
# because the two notebooks no longer apply the same rule.

# %%
def share_within(gap, ratio):
    return float((gap <= np.log(ratio)).mean()) if len(gap) else np.nan


PAIRED_ALL = {v: R.paired(OURS[v], ICRISAT[v], OVERLAP) for v in VARIABLES}
PAIRED_COUNTS = {v: {"n": len(PAIRED_ALL[v])} for v in VARIABLES}
print("paired cells before the floor and the defect drop:", PAIRED_COUNTS)

# %% [markdown]
# ## Suspected defects
#
# `resolve_defects` (stage 06b) turns each flag (state, DES source year, season, crop) into the
# districts and harvest years it covers. Each flagged row moves to the agricultural year like any
# other (Rabi, Summer and the Whole Year rows dated at their second year go back one year), and
# every 1966 cell it sends weight to is dropped.

# %%
_spec = importlib.util.spec_from_file_location("release_format", REPO / "pipeline" / "06b_release_format.py")
release_format = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(release_format)
defects = pd.read_csv(REPO / "pipeline" / "suspected_defects.csv", dtype=str)
with_ids = (pd.read_csv(REPO / "out" / "04_crop_stats_with_ids.csv", low_memory=False,
                        usecols=list(release_format.WITH_IDS_COLUMNS))
              .rename(columns=release_format.WITH_IDS_COLUMNS))
with_ids["year"] = with_ids["year"].astype(int)
resolved = release_format.resolve_defects(defects, with_ids)
slug_of = crop_lookup.drop_duplicates("crop").set_index("crop")["slug"].to_dict()
resolved["crop"] = resolved["crop"].map(slug_of)
# A flagged Whole Year row that stage 02 dated at its second year goes back a year too
# (pipeline/_whole_year_rule.py, 2026-12-23), found in stage 05's list of the moved rows.
from _whole_year_rule import read_moved_rows   # noqa: E402
_moved = read_moved_rows(REPO / "out")
_moved = set(zip(_moved["unit_id"], _moved["year"], _moved["variable"].str.replace(r"_(area_ha|production_mt)$", "", regex=True)))
_back = [int(s == "Whole Year" and (u, y, c) in _moved) for u, y, s, c in
         zip(resolved["unit_id"], resolved["year"], resolved["season"], resolved["crop"])]
resolved["year"] = (resolved["year"] + resolved["season"].map(R.SEASON_SHIFT).fillna(0).astype(int)
                    + R.WHOLE_YEAR_DATED_AS_RABI_SHIFT * pd.Series(_back, index=resolved.index))
weights_rows = R.weights_frame(WEIGHTS)[["unit_id", "unit"]]
flagged_cells = (resolved[resolved["crop"].isin(R.SHARED_CROPS)]
                 .merge(weights_rows, on="unit_id")[["unit", "crop", "year", "indicator", "code"]].drop_duplicates())
DROPPED = {v: set(map(tuple, flagged_cells.loc[flagged_cells["indicator"] == v, KEY].to_numpy())) for v in VARIABLES}
DEFECTS = {v: {code: int(len(g[KEY].drop_duplicates())) for code, g in flagged_cells[flagged_cells["indicator"] == v].groupby("code")}
           for v in VARIABLES}
print("1966 cells dropped for suspected defects:", DEFECTS)


def drop_defects(df, variable):
    keys = pd.MultiIndex.from_frame(df[KEY])
    return df[~keys.isin(list(DROPPED[variable]))] if DROPPED[variable] else df


# %% [markdown]
# ## Scored cells and the four metrics

# %%
def changes(both):
    """Year-to-year changes of log values within each district-crop series, consecutive years only."""
    b = both.sort_values(KEY)
    group = [b["unit"], b["crop"]]
    consecutive = b.groupby(group)["year"].diff().eq(1)
    out = pd.DataFrame({"unit": b["unit"], "crop": b["crop"],
                        "ours": np.log(b["value"]).groupby(group).diff(),
                        "ref": np.log(b["value_icrisat"]).groupby(group).diff()})
    return out[consecutive]


def series_r(d):
    """Pearson r of the two records' changes, one per district-crop series with at least
    MIN_CHANGES changes and some variation on both sides."""
    def one(x):
        if len(x) < MIN_CHANGES or x["ours"].std() == 0 or x["ref"].std() == 0:
            return np.nan
        return x["ours"].corr(x["ref"])
    return d.groupby(["unit", "crop"])[["ours", "ref"]].apply(one).dropna()


def metrics(both):
    """The four metrics, plus within 0.5%, the median gap, other forms of the change r and fig06's
    level metrics (JSON only)."""
    if both.empty:
        return {"n": 0}
    x, y = both["value_icrisat"].to_numpy(), both["value"].to_numpy()
    err, ss_tot = y - x, np.sum((x - x.mean()) ** 2)
    d = changes(both)
    r = series_r(d)
    out = {"n": int(len(both))}
    out |= {name: round(share_within(both["gap"], ratio), 3) for name, ratio in WITHIN.items()}
    out |= {"rel_bias": round(float(err.sum() / x.sum()), 4),
            "change_r": round(float(r.median()), 3) if len(r) else None,          # the table's column
            "change_r_mean": round(float(r.mean()), 3) if len(r) else None,
            "change_r_share_below_0_5": round(float((r < 0.5).mean()), 3) if len(r) else None,
            "n_series_scored": int(len(r)),
            "n_series": int(both.groupby(["unit", "crop"]).ngroups),
            "change_r_pooled": round(float(d["ours"].corr(d["ref"])), 3) if len(d) > 2 else None,
            "n_changes": int(len(d)),
            "median_gap_pct": round(float(100 * np.expm1(both["gap"].median())), 2),
            "level_pearson_r": round(float(np.corrcoef(x, y)[0, 1]), 3) if len(x) > 2 else None,
            "level_r2_1to1": round(float(1 - np.sum(err ** 2) / ss_tot), 3) if ss_tot > 0 else None}
    return out


# --- unrounded values for the paper's macros (begin, 2026-12-09) --- why: analysis/paper_macros.py
# writes the \Icr... macros from numbers.json; formatting an already-rounded value rounds twice (0.2005
# -> 20.1 where the value is 20.045%). The same formulas as metrics(), unrounded, under "unrounded".
def raw_metrics(both):
    x, y = both["value_icrisat"].to_numpy(), both["value"].to_numpy()
    r = series_r(changes(both))
    return {"within_1pct": float(share_within(both["gap"], WITHIN["within_1pct"])),
            "within_10pct": float(share_within(both["gap"], WITHIN["within_10pct"])),
            "rel_bias": float((y - x).sum() / x.sum()),
            "change_r": float(r.median()) if len(r) else None,
            "change_r_share_below_0_5": float((r < 0.5).mean()) if len(r) else None}


UNROUNDED = {"floor": {}, "one_sided": {}, "coverage": {}}
# --- unrounded values for the paper's macros (end) ---


SCORED, FLOOR_COUNTS = {}, {}
for v in VARIABLES:
    both = drop_defects(PAIRED_ALL[v], v)
    below = both["value_icrisat"] < FLOOR
    FLOOR_COUNTS[v] = {"cells_below_floor": int(below.sum()),
                       "share_of_paired_cells": round(float(below.mean()), 3),
                       "share_of_icrisat_total": round(float(both.loc[below, "value_icrisat"].sum() / both["value_icrisat"].sum()), 4)}
    UNROUNDED["floor"][v] = {"share_of_paired_cells": float(below.mean()),   # --- unrounded (2026-12-09) ---
                             "share_of_icrisat_total": float(both.loc[below, "value_icrisat"].sum() / both["value_icrisat"].sum())}
    SCORED[v] = both[~below]
print("below the floor:", FLOOR_COUNTS)

HEADLINE = {v: metrics(SCORED[v]) for v in VARIABLES}
BY_CROP = {v: {crop: metrics(g) for crop, g in SCORED[v].groupby("crop")} for v in VARIABLES}

# Yield, for one sentence in the text (decision 2026-11-22): production over area in the cells where
# both are scored, on both sides (sugarcane in gur on both, so the ratio is like for like).
_yield = SCORED["area"].merge(SCORED["production"], on=KEY, suffixes=("_a", "_p"))
SCORED_YIELD = pd.DataFrame({"unit": _yield["unit"], "crop": _yield["crop"], "year": _yield["year"],
                             "value": _yield["value_p"] / _yield["value_a"],
                             "value_icrisat": _yield["value_icrisat_p"] / _yield["value_icrisat_a"]})
SCORED_YIELD["gap"] = np.abs(np.log(SCORED_YIELD["value"] / SCORED_YIELD["value_icrisat"]))
HEADLINE["yield"] = metrics(SCORED_YIELD)
BY_CROP["yield"] = {crop: metrics(g) for crop, g in SCORED_YIELD.groupby("crop")}
print("\nyield, all crops:", HEADLINE["yield"])
print(pd.DataFrame(BY_CROP["yield"]).T[["n", "within_1pct", "within_10pct", "change_r", "change_r_mean", "change_r_share_below_0_5"]].to_string())
for v in VARIABLES:
    print(f"\n{v}, all crops:", HEADLINE[v])
    print(pd.DataFrame(BY_CROP[v]).T[["n", "within_1pct", "within_10pct", "rel_bias", "change_r"]].to_string())

# %% [markdown]
# ## All crops without Orissa, and the worst cells
#
# Orissa's district files lack the Rabi season after 1999-2000, so its non-rice crops fall short of
# ICRISAT; agreement over all crops is repeated without it. The worst-gap cells are printed to see
# what drives the tail.

# %%
# All crops without Orissa: the table's last row and a JSON entry (decision 2026-11-22).
HEADLINE_EXCL_ORISSA = {v: metrics(SCORED[v][SCORED[v]["unit"].map(STATE_OF) != "Orissa"]) for v in VARIABLES}
# --- yield without Odisha (begin, 2026-12-17) --- why: the paper's headline table prints it in brackets;
# until now it came from a one-off command run on 2026-11-23 and was typed by hand. Same rule as above.
HEADLINE_EXCL_ORISSA["yield"] = metrics(SCORED_YIELD[SCORED_YIELD["unit"].map(STATE_OF) != "Orissa"])
# --- yield without Odisha (end) ---
print("all crops, excluding Orissa:", HEADLINE_EXCL_ORISSA)
for v in VARIABLES:
    worst = SCORED[v].assign(state=SCORED[v]["unit"].map(STATE_OF), ratio=SCORED[v]["value"] / SCORED[v]["value_icrisat"])
    print(f"\n{v}: worst 12 cells")
    print(worst.sort_values("gap", ascending=False).head(12)[["state", "unit", "crop", "year", "value", "value_icrisat", "ratio"]].to_string(index=False))
    print(f"{v}: worst-decile cells by state:",
          worst[worst["gap"] >= worst["gap"].quantile(0.9)]["state"].value_counts().head(8).to_dict())

# %% [markdown]
# ## One-sided cells and coverage
#
# Counted above the floor on the side that reports, defect cells left out, for the crops ICRISAT
# publishes for that variable. A share is of that record's own total over 1998-2017.

# %%
ONE_SIDED, ONE_SIDED_BY_STATE = {}, {}
for v in VARIABLES:
    crops = ICRISAT_CROPS[v]
    ours = drop_defects(OURS[v][OURS[v]["crop"].isin(crops)], v)
    icr = drop_defects(ICRISAT[v][ICRISAT[v]["unit"].isin(set(R.weights_frame(WEIGHTS)["unit"]))], v)
    ours_keys, icr_keys = pd.MultiIndex.from_frame(ours[KEY]), pd.MultiIndex.from_frame(icr[KEY])
    sides = {"ours_only": (ours[~ours_keys.isin(icr_keys) & (ours["value"] >= FLOOR).to_numpy()], ours),
             "icrisat_only": (icr[~icr_keys.isin(ours_keys) & (icr["value"] >= FLOOR).to_numpy()], icr)}
    ONE_SIDED[v], ONE_SIDED_BY_STATE[v] = {}, {}
    for direction, (cells, total) in sides.items():
        ONE_SIDED[v][direction] = {"cells": int(len(cells)),
                                   "share_of_total": round(float(cells["value"].sum() / total["value"].sum()), 4)}
        UNROUNDED["one_sided"].setdefault(v, {})[direction] = float(cells["value"].sum() / total["value"].sum())   # --- unrounded (2026-12-09) ---
        by_state = cells.assign(state=cells["unit"].map(STATE_OF)).groupby("state")["value"].agg(["size", "sum"])
        ONE_SIDED_BY_STATE[v][direction] = {s: {"cells": int(r["size"]), "share_of_total": round(float(r["sum"] / total["value"].sum()), 4)}
                                            for s, r in by_state.sort_values("sum", ascending=False).iterrows()}
    print(f"{v}: one-sided {ONE_SIDED[v]}")
    for direction in sides:
        print(f"   {direction} by state (top 6):", dict(list(ONE_SIDED_BY_STATE[v][direction].items())[:6]))

# Our area and production in districts ICRISAT does not cover (outside its 20 states, or no polygon).
COVERAGE = {}
for v in VARIABLES:
    series = R.unit_series(unit_stats, v)
    series = series[series["year"].between(*OVERLAP)]
    route = series["unit_id"].map(RULE.route).fillna("no_polygon")
    left_out = route.isin(["outside", "no_polygon"])
    COVERAGE[v] = {"share_left_out": round(float(series.loc[left_out, "value"].sum() / series["value"].sum()), 4),
                   "by_route": (series.groupby(route)["value"].sum() / series["value"].sum()).round(4).to_dict()}
    UNROUNDED["coverage"][v] = {"share_left_out": float(series.loc[left_out, "value"].sum() / series["value"].sum()),   # --- unrounded (2026-12-09) ---
                                "by_route": (series.groupby(route)["value"].sum() / series["value"].sum()).astype(float).to_dict()}
print("coverage:", COVERAGE)

# %% [markdown]
# ## Where ICRISAT's figures depart from its own table
#
# Appendix 3 of ICRISAT's documentation lists the parents of every district formed after 1966. In
# three places the paper reports that ICRISAT's own figures do not follow that list, measured on
# planted area with the rule as published (`WEIGHTS`), before the floor and the defect drop:
# - Tamil Nadu: Appendix 3 prints the parents of Periyar and Pudukkottai swapped (`R.AS_PRINTED`).
#   The share of cells in their parent districts within 0.5% of ICRISAT, with the rows as printed
#   and with the parents swapped back.
# - Gujarat: ICRISAT splits three districts formed in 2013 by shares other than the printed ones
#   (`R.AS_APPLIED`, recovered from ICRISAT's 2014-17 values). The share of cells in their parent
#   districts within 1% in 2014-17, with the printed rows and with the recovered ones.
# - Assam: from 2005 ICRISAT's Goalpara falls short of ours; the median shortfall as a share of
#   Chirang's own area, over crop-years in which Chirang has at least 1000 ha.
#
# Moved here on 2026-12-16 from section 3b of `analysis/extension_apportioning.py` (archived), which
# was their only source; the paper typed them by hand (appendix_comparisons.tex:23).

# %%
# --- findings moved from extension_apportioning section 3b (begin, 2026-12-16) --- why: the paper
# quotes these numbers and the notebook that computed them is archived. The computation is the
# notebook's, on this notebook's rule (the land-share step off, as in every number here).
TAMIL_NADU_WITHIN = 1.005          # ratio for the Tamil Nadu share (within 0.5%)
GUJARAT_WITHIN = 1.01              # ratio for the Gujarat share (within 1%)
GUJARAT_YEARS = (2014, OVERLAP[1])  # the years ICRISAT applies its recovered shares
ASSAM_FROM = 2005                  # the year ICRISAT's Goalpara starts to fall short
ASSAM_MIN_CHIRANG = 1.0            # 1000 ha: crop-years in which Chirang is smaller are left out


def findings_share(both, units, ratio, years=None):
    keep = both["unit"].isin(units)
    if years is not None:
        keep &= both["year"].between(*years)
    return share_within(both.loc[keep, "gap"], ratio), int(keep.sum())


area_published = PAIRED_ALL["area"]

# Tamil Nadu: the printed rows against the parents swapped back.
swap_back = {min(R.AS_PRINTED): max(R.AS_PRINTED), max(R.AS_PRINTED): min(R.AS_PRINTED)}
corrected_weights = dict(WEIGHTS)
for unit in RULE.table_units:
    hits = RULE.table_hits(unit, False)
    if len(hits) == 1 and (code := next(iter(hits))) in swap_back:
        corrected_weights[unit] = RULE.to_base(swap_back[code])
tn_parents = sorted(set().union(*(RULE.to_base(c) for c in R.AS_PRINTED)))
tn_printed, tn_n = findings_share(area_published, tn_parents, TAMIL_NADU_WITHIN)
tn_swapped, _ = findings_share(R.paired(R.rule_frame(unit_stats, corrected_weights, "area", *OVERLAP),
                                        ICRISAT["area"], OVERLAP), tn_parents, TAMIL_NADU_WITHIN)

# Gujarat: the printed rows against the recovered ones (RULE.weights applies AS_APPLIED).
gj_parents = sorted(set().union(*(RULE.to_base(c) for c in R.AS_APPLIED.values())))
gj_printed, gj_n = findings_share(area_published, gj_parents, GUJARAT_WITHIN, GUJARAT_YEARS)
gj_fitted, _ = findings_share(R.paired(R.rule_frame(unit_stats, RULE.weights, "area", *OVERLAP),
                                       ICRISAT["area"], OVERLAP), gj_parents, GUJARAT_WITHIN, GUJARAT_YEARS)

# Assam: Goalpara's shortfall as a share of Chirang's own area.
goalpara_codes = set(icrisat_wide.loc[icrisat_wide["Dist Name"] == "Goalpara", "Dist Code"].astype(int))
assert len(goalpara_codes) == 1, goalpara_codes
goalpara = goalpara_codes.pop()
chirang_units = [u for u, keys in RULE.unit_names.items() if keys & {"chirang", "cirang"}]
chirang = (R.unit_series(unit_stats, "area").loc[lambda d: d["unit_id"].isin(chirang_units)]
           .groupby(["crop", "year"])["value"].sum().rename("chirang"))
goal = area_published[area_published["unit"] == goalpara].set_index(["crop", "year"]).join(chirang, how="left")
goal_late = goal[(goal.index.get_level_values("year") >= ASSAM_FROM) & (goal["chirang"] >= ASSAM_MIN_CHIRANG)]
assam_share = float(((goal_late["value"] - goal_late["value_icrisat"]) / goal_late["chirang"]).median())

FINDINGS = {"tamil_nadu": {"rows": sorted(R.AS_PRINTED), "parent_codes": tn_parents, "cells": tn_n,
                           "within_0_5pct_as_printed": tn_printed, "within_0_5pct_swapped_back": tn_swapped},
            "gujarat": {"rows_recovered": R.AS_APPLIED, "parent_codes": gj_parents, "cells_2014_2017": gj_n,
                        "within_1pct_as_printed": gj_printed, "within_1pct_recovered": gj_fitted},
            "assam": {"goalpara_code": goalpara, "chirang_units": chirang_units, "crop_years": len(goal_late),
                      "median_shortfall_share_of_chirang": assam_share}}
print(json.dumps(FINDINGS, indent=1, default=str))
# --- findings moved from extension_apportioning section 3b (end) ---

# %% [markdown]
# ## The table body
#
# Rows: crops by their share of our planted area in the scored cells; then all crops. Columns: for
# area, then production, the share within 1%, the share within 10%, the relative bias and change r.
# Cell colour is set by the paper's preamble (`analysis/_table_macros.py`).

# %%
# --- shared table macros (begin) --- the preamble block and the cell formatters moved to
# analysis/_table_macros.py (2026-11-22) so the FAOSTAT table uses the same block.
tex_escape = M.tex_escape
CELL = {"within_1pct": M.share_one, "within_10pct": M.share_ten, "rel_bias": M.bias, "change_r": M.corr}


def tex_cell(m, kind, mark=""):
    """One cell as a macro call: the value is printed and coloured by the preamble's thresholds."""
    return CELL[kind](m.get(kind) if m else None, mark)
# --- shared table macros (end) ---


# change r is a column again (decision 2026-11-22, later): next to the level columns, as in the FAOSTAT table.
COLUMNS = ["within_1pct", "within_10pct", "rel_bias", "change_r"]
area_share = SCORED["area"].groupby("crop")["value"].sum()
order = area_share.sort_values(ascending=False).index.tolist()
lines = [
    "% Generated by analysis/icrisat_comparison.py -- do not edit by hand.",
    "% StableBound-India against ICRISAT on ICRISAT's 1966 districts (ICRISAT's published apportioning rule),",
    f"% agricultural years {OVERLAP[0]}-{OVERLAP[1]}. A cell is a district, crop and year; scored when ICRISAT's value",
    f"% is at least {FLOOR:g} thousand ha (area) or t (production), suspected-defect cells dropped.",
    "% Columns, for area then production: share of cells within 1% and within 10%; relative bias",
    "% sum(ours - ICRISAT)/sum(ICRISAT); r: median over district-crop series of the Pearson r of year-to-year",
    f"% changes of log values (series with at least {MIN_CHANGES} changes; gaps not bridged).",
    "% a: ICRISAT publishes no production for potato and onion.",
    "% The file is a complete tabular (2026-11-22): the paper wraps it in table/caption/label and \\input's it.",
] + M.header_lines() + [
    r"\begin{tabular}{lrrrrrrrr}",
    r"\toprule",
    r" & \multicolumn{4}{c}{Planted area} & \multicolumn{4}{c}{Production}\\",
    r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
    # --- Overleaf edits (2026-12-09) --- column names as Michael set them on Overleaf (was "Bias", "$r$")
    r"Crop & $\le$1\,\% & $\le$10\,\% & Relative Shift & Year-to-year $r$ & $\le$1\,\% & $\le$10\,\% & Relative Shift & Year-to-year $r$\\",
    r"\midrule",
]
for crop in order:
    mark = ""   # --- Overleaf edits (2026-12-09) --- no letter on potato/onion's production dashes (was "a")
    cells = [tex_cell(BY_CROP["area"].get(crop), k) for k in COLUMNS]
    cells += [tex_cell(BY_CROP["production"].get(crop), k, mark) for k in COLUMNS]
    lines.append(f"{tex_escape(display(crop))} & " + " & ".join(cells) + r" \\")
lines.append(r"\midrule")
for label, summary in (("All crops", HEADLINE), ("All crops, excluding Odisha", HEADLINE_EXCL_ORISSA)):
    lines.append(f"{label} & " + " & ".join([tex_cell(summary["area"], k) for k in COLUMNS]
                                           + [tex_cell(summary["production"], k) for k in COLUMNS]) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
TABLE_TEX.write_text("\n".join(lines) + "\n")
print(f"wrote {TABLE_TEX}")
print("\n".join(lines[-6:]))

# %% [markdown]
# ## The ECDF figure
#
# One line per variable: the share of scored cells whose gap is at most x. The gap is plotted as
# a percentage, 100 (e^g - 1), on a log axis from 0.01%; cells closer than that sit at the left edge
# and their share is printed. Guides at 1% and 10%.

# %%
X_MIN = 0.01                       # % ; gaps below this are drawn at the left edge   # EDIT
X_MAX = 1000                       # % ; gaps above this are beyond the right edge (their share is printed)   # EDIT
STYLE = {"area": dict(color=pc.C_OURS, ls="-", label="Area"),
         "production": dict(color=pc.C_OURS, ls="--", label="Production")}
fig, ax = plt.subplots(figsize=(pc.W_SINGLE, 0.85 * pc.W_SINGLE))   # --- paper wording (2026-12-11) --- 0.85, as the paper's figure (was 0.75)
identical, beyond = {}, {}
for v in VARIABLES:
    pct = np.sort(np.clip(100 * np.expm1(SCORED[v]["gap"].to_numpy()), X_MIN, None))
    ecdf = np.arange(1, len(pct) + 1) / len(pct)
    identical[v], beyond[v] = float((pct <= X_MIN).mean()), float((pct > X_MAX).mean())
    ax.step(np.r_[X_MIN, pct], np.r_[identical[v], ecdf], where="post", lw=1.0, **STYLE[v])
# --- paper wording (2026-12-11) --- the manuscript's figure (Overleaf, 2026-11-22) carries Michael's
# labels, which existed only in the Jupyter twin and were lost; restored here so the paper figure is
# reproducible. The guides carry one legend entry and the two edge notes are not drawn (PAPER_WORDING
# = False gives the previous labels and notes back).
PAPER_WORDING = True               # EDIT
for i, guide in enumerate((1, 10)):
    ax.axvline(guide, color=pc.C_SEAM, lw=0.6, ls=":", zorder=0,
               label="Quoted\nNumbers" if PAPER_WORDING and i == 0 else None)
ax.set_xscale("log")
ax.set_xlim(X_MIN, X_MAX)
ax.set_ylim(0, 1)
if PAPER_WORDING:
    ax.set_xlabel("Difference between\nStableBound-India and ICRISAT (%)")
    ax.set_ylabel("Fraction of All Records\n(District-crop-year combinations)")   # 2026-12-23, Michael: "fraction", not "share"
else:
    ax.set_xlabel("Gap between StableBound-India and ICRISAT (%)")
    ax.set_ylabel("Share of district-crop-years")
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}"))
labels = lambda shares: ", ".join(f"{STYLE[v]['label'].lower()} {100 * shares[v]:.0f}%" for v in VARIABLES)
if not PAPER_WORDING:
    ax.text(X_MIN * 1.3, 0.22, f"at left edge (< {X_MIN:g}%):\n{labels(identical)}", fontsize=6, color="0.3")
    ax.text(X_MAX / 1.3, 0.03, f"beyond {X_MAX:g}%:\n{labels(beyond)}", fontsize=6, color="0.3", ha="right")
# --- end paper wording ---
ax.legend(loc="center right", frameon=False)
pc.save_figure(fig, "icrisat_ecdf", fig_dir=OUT_DIR)
plt.show()

# %% [markdown]
# ## Write the numbers

# %%
numbers = {
    "settings": {"overlap": list(OVERLAP), "floor_1000_units": FLOOR, "within": WITHIN, "min_changes": MIN_CHANGES,
                 "season_shift": R.SEASON_SHIFT,
                 "whole_year_dated_as_rabi_shift": R.WHOLE_YEAR_DATED_AS_RABI_SHIFT, "gur_factor": R.GUR_FACTOR, "nest_share": R.NEST_SHARE,
                 "sliver_share": R.SLIVER_SHARE, "coverage_share": R.COVERAGE_SHARE, "x_min_pct": X_MIN,
                 "x_max_pct": X_MAX},
    "rule": {"icrisat_table": RULE.table_summary, "districts_by_route": pd.Series(RULE.route).value_counts().to_dict(),
             "held_out_districts": {u: {k: {str(c): round(s, 4) for c, s in ws.items()} for k, ws in w.items()}
                                    for u, w in RULE.held_out.items()}},
    "paired_all": PAIRED_COUNTS,
    "defects_dropped_cells": DEFECTS,
    "floor": FLOOR_COUNTS,
    "coverage": COVERAGE,
    "headline": HEADLINE,
    "headline_excluding_orissa": HEADLINE_EXCL_ORISSA,
    "by_crop": BY_CROP,
    "one_sided": ONE_SIDED,
    "one_sided_by_state": ONE_SIDED_BY_STATE,      # computed for the record; not quoted in the paper (11-22)
    "ecdf_share_below_x_min": {v: round(s, 3) for v, s in identical.items()},
    "ecdf_share_above_x_max": {v: round(s, 4) for v, s in beyond.items()},
}
# --- unrounded values for the paper's macros (begin, 2026-12-09) --- a new key; the keys above are unchanged.
UNROUNDED["headline"] = {v: raw_metrics(SCORED[v]) for v in VARIABLES}
UNROUNDED["headline"]["yield"] = raw_metrics(SCORED_YIELD)
UNROUNDED["headline_excluding_orissa"] = {v: raw_metrics(SCORED[v][SCORED[v]["unit"].map(STATE_OF) != "Orissa"]) for v in VARIABLES}
UNROUNDED["headline_excluding_orissa"]["yield"] = raw_metrics(SCORED_YIELD[SCORED_YIELD["unit"].map(STATE_OF) != "Orissa"])   # 2026-12-17, as above
UNROUNDED["sugarcane_yield"] = raw_metrics(SCORED_YIELD[SCORED_YIELD["crop"] == "sugarcane"])
numbers["unrounded"] = UNROUNDED
numbers["findings"] = FINDINGS                      # --- unrounded; moved from extension_apportioning (2026-12-16) ---
# --- unrounded values for the paper's macros (end) ---
OUT_DIR.mkdir(parents=True, exist_ok=True)
(OUT_DIR / "numbers.json").write_text(json.dumps(numbers, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x)) + "\n")
print(f"wrote {OUT_DIR / 'numbers.json'}")
