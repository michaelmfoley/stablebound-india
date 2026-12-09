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
# # The ICRISAT extension seam on the map
#
# **What this makes.** Two diagnostic maps of ICRISAT's 1966 districts, for reading where the
# ICRISAT extension adds breakpoints at its seam (agricultural year 2018, where StableBound-India's
# values start). They are not paper figures.
# - `icrisat_district_types.{png,pdf}`: each district coloured by how the 1997 stable groups fill
#   it in the extension (identical, folds back exactly, same name with a changed shape,
#   apportioned by area), with a table of how many districts, series and how much crop area each
#   type holds.
# - `icrisat_seam_enhancement.{png,pdf}`: each district's enhancement factor at the seam, the
#   breakpoint rate in 2017-2019 divided by the rate in the other years, for the extension and
#   for the control (StableBound-India alone on the same districts and years) side by side on one
#   colour scale. Where the extension is high and the control is not, the splice adds breakpoints.
#   This is the extension as released (stable groups spread by land share).
# - `icrisat_seam_enhancement_<candidate>.{png,pdf}`: the same map for the extension rebuilt another
#   way, by default `icrisat_rule` (our districts sent to ICRISAT's 1966 districts by ICRISAT's own
#   rule, Appendix 3 of its documentation).
# - `icrisat_seam_step.{png,pdf}`: each district's median step at the seam, |StableBound-India /
#   ICRISAT - 1| over 2016-2017 (the years both exist), for the released extension and the
#   candidate side by side. This is the jump a splice creates, measured without BEAST.
#
# **Where the numbers come from.** Everything drawn is read from two analysis outputs.
# `out/09_breakpoint_comparisons/numbers.json` (`analysis/breakpoint_comparisons.py`, section 3b)
# gives the district types and the released extension's per-district seam values and Moran's I.
# `out/09_extension_apportioning/numbers.json` (`analysis/extension_apportioning.py`, Test C) gives
# the same values for every candidate and the median steps. This notebook computes nothing but joins
# and colours, so it runs in seconds. The district polygons are ICRISAT's shapefile
# (`icrisat_shapefile` in `pipeline/_paths.py`).
#
# **Reading the enhancement factors.** Each district's factor is pulled towards the national value
# (see section 3b of the analysis), because a district has only a handful of breakpoints in three
# seam years. Districts with too few series are hatched as no data.
#
# ## Sections
# 1. Setup
# 2. Parameters you may want to change
# 3. Load the numbers and the districts
# 4. Map of district types; save
# 5. Maps of enhancement factors, released and candidate; save
# 6. Map of the step at the seam, released and candidate; save

# %% [markdown]
# ## 1. Setup

# %%
# %matplotlib inline
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors
from matplotlib.patches import Patch

# Find the repo without depending on the working directory: `__file__` exists when this runs as
# a script, a notebook cell has none, so fall back to the cwd and walk up until the pipeline is found.
try:
    _START = Path(__file__).resolve().parent
except NameError:                                  # notebook: no __file__
    _START = Path.cwd().resolve()
REPO = next(p for p in (_START, *_START.parents) if (p / "pipeline" / "_paths.py").exists())
for sub in ("pipeline", "figures"):
    sys.path.insert(0, str(REPO / sub))

from _paths import ensure_proj, require, resolve_root   # noqa: E402  where ICRISAT's shapefile is
ensure_proj()                                           # PROJ must point at this environment before geopandas loads
import geopandas as gpd                                 # noqa: E402
import _plot_config as pc                               # noqa: E402  the shared figure style; importing it applies the style

ROOT, LAYOUT = resolve_root(os.environ.get("SBI_DATA_ROOT"))
NUMBERS_JSON = REPO / "out" / "09_breakpoint_comparisons" / "numbers.json"
APPORTIONING_JSON = REPO / "out" / "09_extension_apportioning" / "numbers.json"
OUT_DIR = REPO / "out" / "figures" / "icrisat_seam_maps"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 2. Parameters you may want to change

# %%
VARIABLE = "area"                 # 'area' or 'production': which variable's enhancement factors to map   # EDIT
DISPLAY_CRS = "EPSG:7755"         # India NSF Lambert Conformal Conic, as fig11: shapes as on a map
PANEL_H = 3.3                     # inches per map row   # EDIT
FACTOR_LIMIT = 30                 # the colour scale runs from 1/FACTOR_LIMIT to FACTOR_LIMIT, centred on 1   # EDIT
FACTOR_CMAP = "RdBu_r"            # diverging: red above 1 (more breakpoints at the seam), blue below   # EDIT
NODATA_FACE, NODATA_HATCH_EDGE = "#e8e8e8", "0.45"   # no-data districts, as fig06's discrepancy map
CANDIDATE = "icrisat_rule"        # the rebuilt extension drawn beside the released one: 'icrisat_rule', 'whole_groups' or 'cropgrids_overlay'   # EDIT
CANDIDATE_TITLE = {"icrisat_rule": "by ICRISAT's rule", "whole_groups": "with whole stable groups",
                   "cropgrids_overlay": "with the CROPGRIDS overlay", "released": "as released (land share)"}
STEP_BINS = [0, 1, 5, 10, 25, 50, 1000]   # median step classes, percent   # EDIT
STEP_CMAP = "YlOrRd"              # sequential: darker = larger step   # EDIT

# One entry per district type, in the order of the analysis. Grey is "nothing changed", as in the
# paper's split maps; the other three get stronger colours the more apportioning they involve.
LINES = {
    "identical":               pc.Line("identical (one whole stable group)", color=pc.C_GREY),
    "folds_back":              pc.Line("folds back exactly (several whole groups)", color="#9ecae1"),
    "same_name_changed_shape": pc.Line("same name, changed shape", color=pc.C_NEWCHILD),
    "apportioned":             pc.Line("apportioned by area", color="#d6604d"),
    "state_edge":              pc.Line("state boundaries", color=pc.C_OURS, lw=0.5),
    "district_edge":           pc.Line(None, color="white", lw=0.2),
}
pc.lines_table(LINES)

# %% [markdown]
# ## 3. Load the numbers and the districts
#
# The JSON holds one row per district for the types (`district_types.districts`) and one per
# district for the seam (`<variable>.seam_by_district`). Both are joined to ICRISAT's polygons by
# district code. State outlines come from dissolving the districts by their state.

# %%
numbers = json.loads(NUMBERS_JSON.read_text())
if "district_types" not in numbers:
    raise SystemExit(f"{NUMBERS_JSON} has no district types: run analysis/breakpoint_comparisons.py first")
types = pd.DataFrame(numbers["district_types"]["districts"])
seam = pd.DataFrame([{"unit": d["unit"], "n_series": d["n_series"],
                      "extension": d["extension"]["ratio_shrunk"], "control": d["control"]["ratio_shrunk"]}
                     for d in numbers[VARIABLE]["seam_by_district"]])
clustering = numbers[VARIABLE]["seam_clustering"]

districts = gpd.read_file(require("icrisat_shapefile", ROOT, LAYOUT, what="ICRISAT 1966 districts"))
districts = (districts.assign(unit=districts["Code"].astype(int))[["unit", "NAME_1", "geometry"]]
             .dissolve("unit", aggfunc="first").reset_index().to_crs(DISPLAY_CRS))
districts = districts.merge(types[["unit", "type"]], on="unit", how="left").merge(seam, on="unit", how="left")
states = districts.dissolve("NAME_1")

# The rebuilt extensions (extension_apportioning, Test C): per-district enhancement factors and median
# steps for every candidate, area and all crops. Production is scored only for the best candidate.
apportioning = json.loads(APPORTIONING_JSON.read_text())
candidate_rows = {name: pd.DataFrame([{"unit": d["unit"], "extension": d["extension"]["ratio_shrunk"],
                                       "control": d["control"]["ratio_shrunk"], "median_step_pct": d["median_step_pct"]}
                                      for d in result[VARIABLE]["by_district"]])
                  for name, result in apportioning["test_c"].items()
                  if isinstance(result, dict) and VARIABLE in result and "by_district" in result[VARIABLE]}
candidate_clustering = {name: apportioning["test_c"][name][VARIABLE]["clustering"] for name in candidate_rows}
if CANDIDATE not in candidate_rows:
    raise SystemExit(f"{APPORTIONING_JSON} has no per-district values for {CANDIDATE}: rerun analysis/extension_apportioning.py")

# The count table, printed and drawn beside the type map.
counts = pd.DataFrame(numbers["district_types"]["counts"]).T
counts["share_of_crop_area"] = (100 * counts["share_of_crop_area"]).round().astype(int).astype(str) + "%"
for column in ("n_districts", "n_whole_stable_groups", "n_series_all_crops"):
    counts[column] = counts[column].astype(int)          # counts, not decimals
counts = counts.rename(columns={"n_districts": "districts", "n_whole_stable_groups": "whole\ngroups",
                                "n_series_all_crops": "series\n(all crops)", "share_of_crop_area": "crop\narea"})
print(counts.to_string())
print("seam by type (all crops):")
print(pd.DataFrame({t: {"extension": s["extension"]["ratio"], "control": s["control"]["ratio"],
                        "median step %": s["median_step_pct"], "steps over 10%": s["share_steps_over_10pct"]}
                    for t, s in numbers[VARIABLE]["seam_by_type"]["all_crops"].items() if s}).T.to_string())


def draw_outlines(ax):
    """District edges in white and state edges in black over whatever is already on the axes."""
    if LINES["district_edge"].show:
        districts.boundary.plot(ax=ax, color=LINES["district_edge"].color, linewidth=LINES["district_edge"].lw)
    if LINES["state_edge"].show:
        states.boundary.plot(ax=ax, color=LINES["state_edge"].color, linewidth=LINES["state_edge"].lw)
    ax.set_axis_off()


# %% [markdown]
# ## 4. Map of district types; save
#
# Each district is filled with its type's colour. The table beside the map gives, for each type,
# the number of districts, the number of whole stable groups inside them, the number of series the
# seam measures use, and the share of ICRISAT's 1998-2017 crop area.

# %%
fig, (ax, ax_table) = plt.subplots(1, 2, figsize=(pc.W_FULL, PANEL_H), layout="constrained",
                                   gridspec_kw={"width_ratios": [1.3, 1]})
for key in ("identical", "folds_back", "same_name_changed_shape", "apportioned"):
    subset = districts[districts["type"] == key]
    if LINES[key].show and len(subset):
        subset.plot(ax=ax, color=LINES[key].color, edgecolor="none")
draw_outlines(ax)

# The legend doubles as the table's row labels: it sits above the table, in the same order, and
# the table rows carry short names.
handles = [Patch(facecolor=LINES[k].color, label=LINES[k].label)
           for k in ("identical", "folds_back", "same_name_changed_shape", "apportioned") if LINES[k].show]
ax_table.legend(handles=handles, loc="upper left", frameon=False)

ax_table.set_axis_off()
short_names = {"identical": "identical", "folds_back": "folds back", "same_name_changed_shape": "same name",
               "apportioned": "apportioned"}
table = ax_table.table(cellText=counts.values, rowLabels=[short_names[k] for k in counts.index],
                       colLabels=list(counts.columns), bbox=[0.25, 0.05, 0.75, 0.5], cellLoc="center")
table.auto_set_font_size(False)
table.set_fontsize(pc.TICK_SIZE)
for (row, _), cell in table.get_celld().items():
    if row == 0:
        cell.set_height(cell.get_height() * 1.6)          # room for the two-line headers
pc.save_figure(fig, "icrisat_district_types", fig_dir=OUT_DIR, lines=LINES)
plt.show()

# %% [markdown]
# ## 5. Maps of enhancement factors, released and candidate; save
#
# One figure per extension: the released one (from `breakpoint_comparisons`) and `CANDIDATE`
# (from `extension_apportioning`). In each, the two panels share one colour scale: log-spaced from
# `1/FACTOR_LIMIT` to `FACTOR_LIMIT`, white at 1 (no more breakpoints at the seam than elsewhere).
# Moran's I in each panel's corner says whether neighbouring districts have similar factors; values
# near zero with large p-values mean no regional pattern. The control differs between the two
# figures because each extension's control is StableBound-India assembled the same way as that
# extension.

# %%
norm = colors.LogNorm(vmin=1 / FACTOR_LIMIT, vmax=FACTOR_LIMIT)    # symmetric in log space, so 1 sits in the middle
ticks = [t for t in (1 / 30, 1 / 10, 1 / 3, 1, 3, 10, 30) if 1 / FACTOR_LIMIT <= t <= FACTOR_LIMIT]


def draw_enhancement(values, stats, label, filename):
    """Two panels (extension, control) of per-district enhancement factors; saves under filename.

    values: a frame with unit, extension, control. stats: Moran's I for each record.
    """
    shown = districts[["unit", "geometry"]].merge(values, on="unit", how="left")
    fig, axes = plt.subplots(1, 2, figsize=(pc.W_FULL, PANEL_H), layout="constrained")
    for ax, record, title in zip(axes, ("extension", "control"),
                                 (f"ICRISAT extension {label}", "Control: StableBound-India alone")):
        has_value = shown[record].notna()
        shown[has_value].plot(ax=ax, column=shown.loc[has_value, record].clip(1 / FACTOR_LIMIT, FACTOR_LIMIT),
                              cmap=FACTOR_CMAP, norm=norm, edgecolor="none")
        shown[~has_value].plot(ax=ax, facecolor=NODATA_FACE, hatch="////", edgecolor=NODATA_HATCH_EDGE, linewidth=0.3)
        draw_outlines(ax)
        ax.set_title(title, fontsize=pc.TITLE_SIZE)
        ax.text(0.02, 0.02, f"Moran's I {stats[record]['morans_i']:.2f} (p = {stats[record]['p_value']:.3f})",
                transform=ax.transAxes, fontsize=pc.TICK_SIZE)   # raw-draw: a note, not data
    colourbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=FACTOR_CMAP), ax=axes, shrink=0.7,
                             label=f"enhancement factor at the seam ({VARIABLE})")
    colourbar.set_ticks(ticks, labels=[f"{t:g}x" if t >= 1 else f"1/{1 / t:g}x" for t in ticks])
    pc.save_figure(fig, filename, fig_dir=OUT_DIR, lines=LINES)
    plt.show()


draw_enhancement(seam, clustering, CANDIDATE_TITLE["released"], "icrisat_seam_enhancement")
print("Moran's I, released, extension over control:", clustering["extension_over_control"])
draw_enhancement(candidate_rows[CANDIDATE], candidate_clustering[CANDIDATE], CANDIDATE_TITLE[CANDIDATE],
                 f"icrisat_seam_enhancement_{CANDIDATE}")

# %% [markdown]
# ## 6. Map of the step at the seam, released and candidate; save
#
# Each district's median step over its crops: |StableBound-India / ICRISAT - 1| averaged over
# 2016-2017, the jump the splice creates where the two records differ. Both panels come from
# `extension_apportioning` and use the same classes (`STEP_BINS`).

# %%
step_norm = colors.BoundaryNorm(STEP_BINS, plt.get_cmap(STEP_CMAP).N)
fig, axes = plt.subplots(1, 2, figsize=(pc.W_FULL, PANEL_H), layout="constrained")
for ax, name in zip(axes, ("released", CANDIDATE)):
    shown = districts[["unit", "geometry"]].merge(candidate_rows[name][["unit", "median_step_pct"]], on="unit", how="left")
    has_value = shown["median_step_pct"].notna()
    shown[has_value].plot(ax=ax, column="median_step_pct", cmap=STEP_CMAP, norm=step_norm, edgecolor="none")
    shown[~has_value].plot(ax=ax, facecolor=NODATA_FACE, hatch="////", edgecolor=NODATA_HATCH_EDGE, linewidth=0.3)
    draw_outlines(ax)
    ax.set_title(f"Extension {CANDIDATE_TITLE[name]}", fontsize=pc.TITLE_SIZE)
    print(f"{name}: districts by median step class (%):",
          pd.cut(shown.loc[has_value, "median_step_pct"], STEP_BINS, right=False).value_counts().sort_index().to_dict())
colourbar = fig.colorbar(plt.cm.ScalarMappable(norm=step_norm, cmap=STEP_CMAP), ax=axes, shrink=0.7,
                         label=f"median step at the seam, % ({VARIABLE})")
# Class edges as ticks; the open top class is labelled at its middle (the colour bar spaces classes evenly).
colourbar.set_ticks(STEP_BINS[:-1] + [(STEP_BINS[-2] + STEP_BINS[-1]) / 2],
                    labels=[f"{b}" for b in STEP_BINS[:-1]] + [f"{STEP_BINS[-2]}+"])
pc.save_figure(fig, "icrisat_seam_step", fig_dir=OUT_DIR, lines=LINES)
plt.show()
