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
# **What is drawn.** Left: every present-day district (Geolocet, 2024), white edges;
# the districts that the base year's grouping unites with a neighbour are filled in
# a tint. Right: the stable polygons of the base year outlined in black, the merged
# ones (two or more present-day districts) filled in the same tint. Each panel's
# title carries the counts, so the caption never types them.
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
LEGEND_LOC = "outside lower center"   # one legend below both panels (a corner would sit on the coast)   # EDIT
DISTRICT_EDGE = "0.45"             # edge grey of the present-day districts, dark enough to show their resolution   # EDIT

# One switch per drawn layer. show=False removes the layer from both panels and from the legend.
LINES = {
    "district":     pc.Line("present-day district (Geolocet, 2024)", color="0.90", lw=0.2),    # fill grey; edges DISTRICT_EDGE
    "merged":       pc.Line(f"united with a neighbour in the {BASE_YEAR} stable boundary", color=pc.C_NAIVE, alpha=0.28),
    "stable_edge":  pc.Line(f"stable polygon, base year {BASE_YEAR}", color="black", lw=0.45),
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

# Left: the reference shapefile, with the districts the grouping unites tinted.
if LINES["district"].show:
    districts.plot(ax=ax_left, color=LINES["district"].color, edgecolor=DISTRICT_EDGE, linewidth=LINES["district"].lw)
if LINES["merged"].show:
    districts[districts["merged"]].plot(ax=ax_left, color=LINES["merged"].color, alpha=LINES["merged"].alpha,
                                        edgecolor=DISTRICT_EDGE, linewidth=LINES["district"].lw)
ax_left.set_title(f"Present-day districts: {numbers['n_districts']}, of which {numbers['n_districts_merged']} are united in {BASE_YEAR}",
                  loc="left", fontsize=pc.FONT_SIZE)

# Right: the stable boundary, merged polygons tinted, every polygon outlined.
if LINES["district"].show:
    stable.plot(ax=ax_right, color=LINES["district"].color, edgecolor="none")
if LINES["merged"].show:
    merged_polygons.plot(ax=ax_right, color=LINES["merged"].color, alpha=LINES["merged"].alpha, edgecolor="none")
if LINES["stable_edge"].show:
    stable.boundary.plot(ax=ax_right, color=LINES["stable_edge"].color, linewidth=LINES["stable_edge"].lw)
ax_right.set_title(f"Stable boundary, base year {BASE_YEAR}: {numbers['n_polygons']} polygons, {numbers['n_merged_polygons']} of them merged",
                   loc="left", fontsize=pc.FONT_SIZE)

for ax in (ax_left, ax_right):
    ax.set_axis_off()

# One legend, built by hand from the LINES styles (a map has no line artists to collect).
handles = [(Patch(facecolor=LINES["district"].color, edgecolor=DISTRICT_EDGE, linewidth=0.5), LINES["district"].label),
           (Patch(facecolor=LINES["merged"].color, alpha=LINES["merged"].alpha, edgecolor="none"), LINES["merged"].label),
           (LINES["stable_edge"].handle(), LINES["stable_edge"].label)]
handles = [(h, l) for (h, l), key in zip(handles, ("district", "merged", "stable_edge")) if LINES[key].show]
fig.legend([h for h, _ in handles], [l for _, l in handles], loc=LEGEND_LOC, ncol=3, fontsize=pc.TICK_SIZE, frameon=False)

pc.save_figure(fig, "fig11_stable_boundary_map", fig_dir=OUT_DIR, lines=LINES)   # + the manuscript copy
plt.show()
