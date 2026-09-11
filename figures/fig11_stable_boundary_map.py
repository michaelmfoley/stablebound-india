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
# # The stable boundary product on the map
#
# **What this makes.** `StableBoundaryMap.{png,pdf}`: the present-day districts at
# the resolution of the reference shapefile (left) and the stable boundary of the
# base year the released statistics use (right), so a reader sees what the product
# looks like and where it is coarse.
#
# **What is drawn.** Left: every present-day district (Geolocet, 2024) in the split
# map's grey, its edges as faint dashed black lines, the districts that the base
# year's grouping unites with a neighbour in the split map's highlight colour, and
# the base year's stable boundary overdrawn in solid black for comparison. Right: the stable polygons of the base
# year, the merged ones (two or more present-day districts) in the same highlight,
# every polygon outlined in black. Black is this record's colour throughout the
# paper; the counts go to `fig11_numbers.json`, which `make paper-stats` turns into
# macros for the caption, so no number is typed in the figure.
#
# **Where the inputs come from.** `out/06_stabilized/stable_<year>.geojson` (stage
# 06; every polygon carries `n_modern` and `source_ids`, the present-day districts
# it unites) and the 2024 district layer the pipeline ships with
# (`data/India_modern_with_ids.geojson`, one row per district with `unit_id`).
#
# ## Sections
# 1. Setup
# 2. Parameters you may want to change
# 3. Load the districts and the stable boundary
# 4. Draw the two panels; save

# %% [markdown]
# ## 1. Setup

# %%
# %matplotlib inline
import json
import os
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# Find the repo without depending on the working directory: `__file__` exists
# when this runs as a script, a notebook cell has none, so fall back to the cwd
# and walk up until the pipeline is found.
try:
    _START = Path(__file__).resolve().parent
except NameError:                                  # notebook: no __file__
    _START = Path.cwd().resolve()
REPO = next(p for p in (_START, *_START.parents)
                  if (p / "pipeline" / "_paths.py").exists())
for sub in ("pipeline", "figures"):
    sys.path.insert(0, str(REPO / sub))

from _paths import path_for, resolve_root   # noqa: E402  where the district layer is
import _plot_config as pc                   # noqa: E402  the shared figure style; importing it applies the style

_ROOT0, _LAYOUT0 = resolve_root(os.environ.get("SBI_DATA_ROOT"))
DISTRICTS_GEOJSON = Path(os.environ.get("SBI_MODERN_SHP", path_for("modern_shapefile", _ROOT0, _LAYOUT0)))
STABLE_DIR = REPO / "out" / "06_stabilized"
OUT_DIR = REPO / "out" / "figures" / "fig11_stable_boundary_map"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 2. Parameters you may want to change

# %%
BASE_YEAR = 1997                   # the base year of the released statistics                # EDIT
DISPLAY_CRS = "EPSG:7755"          # India NSF Lambert Conformal Conic: shapes as on a map. (fig06's equal-area
                                   # Albers is for measuring area; centred on 125E it stretches India on a page.)
PANEL_H = 3.9                      # inches; the two panels share the full text width (17 cm)   # EDIT
LEGEND_LOC = "outside upper center"   # one legend above both panels, as the comparison grids place theirs   # EDIT
PANEL_LABEL_X, PANEL_LABEL_Y = 0.0, 0.0   # a) and b) at the bottom left of each panel (axes fraction)         # EDIT

# One switch per drawn layer. show=False removes the layer from both panels and from the legend.
# Colours are the split map's (fig04): grey for a district, its highlight for one the
# grouping touches; the stable boundary is black, this record's colour everywhere.
LINES = {
    "district":      pc.Line("present-day district (Geolocet, 2024)", color=pc.C_GREY),          # the fill
    "merged":        pc.Line(f"united with a neighbour in the {BASE_YEAR} stable boundary", color=pc.C_NEWCHILD),
    "district_edge": pc.Line(None, color=pc.C_OURS, lw=0.3, ls=(0, (1.5, 1.2)), alpha=0.5),   # present-day boundaries, dashed
    "stable_edge":   pc.Line(f"stable boundary, base year {BASE_YEAR}", color=pc.C_OURS, lw=0.5),
}
pc.lines_table(LINES)

# %% [markdown]
# ## 3. Load the districts and the stable boundary
#
# A present-day district is "merged" when the stable polygon whose `source_ids`
# name it unites two or more districts.

# %%
districts = gpd.read_file(DISTRICTS_GEOJSON).to_crs(DISPLAY_CRS)
stable = gpd.read_file(STABLE_DIR / f"stable_{BASE_YEAR}.geojson").to_crs(DISPLAY_CRS)
merged_polygons = stable[stable["n_modern"] >= 2]
merged_district_ids = {u for ids in merged_polygons["source_ids"].fillna("") for u in ids.split(",") if u}
districts["merged"] = districts["unit_id"].isin(merged_district_ids)
numbers = {"base_year": BASE_YEAR, "n_districts": int(len(districts)), "n_districts_merged": int(districts["merged"].sum()),
           "n_polygons": int(len(stable)), "n_merged_polygons": int(len(merged_polygons)),
           "largest_group": int(stable["n_modern"].max())}
print(f"present-day districts: {numbers['n_districts']}, of which {numbers['n_districts_merged']} sit in a merged {BASE_YEAR} polygon")
print(f"base year {BASE_YEAR}: {numbers['n_polygons']} stable polygons, {numbers['n_merged_polygons']} merged; largest unites {numbers['largest_group']}")
(OUT_DIR / "fig11_numbers.json").write_text(json.dumps(numbers, indent=2) + "\n")

# %% [markdown]
# ## 4. Draw the two panels; save
#
# The district layer is a map, drawn with GeoDataFrame.plot; its colours come
# from the LINES entries so the switches still apply.

# %%
fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(pc.W_FULL, PANEL_H), layout="constrained")

# Left: the reference shapefile, the districts the grouping unites highlighted, and the
# stable boundary overdrawn so the two resolutions can be compared in one panel.
if LINES["district"].show:
    districts.plot(ax=ax_left, color=LINES["district"].color, edgecolor="none")
if LINES["merged"].show:
    districts[districts["merged"]].plot(ax=ax_left, color=LINES["merged"].color, edgecolor="none")
if LINES["district_edge"].show:
    districts.boundary.plot(ax=ax_left, color=LINES["district_edge"].color, linewidth=LINES["district_edge"].lw,
                            linestyle=LINES["district_edge"].ls, alpha=LINES["district_edge"].alpha)
if LINES["stable_edge"].show:
    stable.boundary.plot(ax=ax_left, color=LINES["stable_edge"].color, linewidth=LINES["stable_edge"].lw)

# Right: the stable boundary itself, merged polygons highlighted, every polygon outlined.
if LINES["district"].show:
    stable.plot(ax=ax_right, color=LINES["district"].color, edgecolor="none")
if LINES["merged"].show:
    merged_polygons.plot(ax=ax_right, color=LINES["merged"].color, edgecolor="none")
if LINES["stable_edge"].show:
    stable.boundary.plot(ax=ax_right, color=LINES["stable_edge"].color, linewidth=LINES["stable_edge"].lw)

# No titles (the caption says what each panel is); a panel letter at the bottom left,
# in the paper's panel-label style, so the caption can point at a) and b).
for ax, letter in ((ax_left, "a"), (ax_right, "b")):
    ax.set_axis_off()
    pc.panel_label(ax, letter, x=PANEL_LABEL_X, y=PANEL_LABEL_Y)

# One legend, built by hand from the LINES styles (a map has no line artists to collect).
handles = [(Patch(facecolor=LINES["district"].color, edgecolor=LINES["district_edge"].color, alpha=None,
                  linestyle=LINES["district_edge"].ls, linewidth=0.6), LINES["district"].label),
           (Patch(facecolor=LINES["merged"].color, edgecolor=LINES["district_edge"].color,
                  linestyle=LINES["district_edge"].ls, linewidth=0.6), LINES["merged"].label),
           (LINES["stable_edge"].handle(), LINES["stable_edge"].label)]
handles = [(h, l) for (h, l), key in zip(handles, ("district", "merged", "stable_edge")) if LINES[key].show]
fig.legend([h for h, _ in handles], [l for _, l in handles], loc=LEGEND_LOC, ncol=3)

pc.save_figure(fig, "fig11_stable_boundary_map", fig_dir=OUT_DIR, lines=LINES)   # + the manuscript copy
plt.show()
