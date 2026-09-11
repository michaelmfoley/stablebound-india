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
# **What this makes.** `StableBoundaryMap.{png,pdf}`: the stable boundary for two
# base years drawn over the present-day districts, so a reader sees what the
# released product looks like and where it is coarse. The 1997 base year (the
# released statistics) is on the left; a later base year on the right shows how
# much resolution a shorter record buys back.
#
# **What is drawn.** Every present-day district in light grey with white edges.
# On top, the stable polygons of the base year: a polygon that unites two or
# more present-day districts (a merged group) is filled in a tint and outlined
# in black; a polygon that is a single present-day district is outlined only.
# Each panel's title carries the counts, so the caption never types them.
#
# **Where the inputs come from.** `out/06_stabilized/stable_<year>.geojson`
# (stage 06, one file per base year, with `n_modern` on every polygon) and the
# 2024 district layer the pipeline ships with (`data/India_modern_with_ids.geojson`).
#
# ## Sections
# 1. Setup
# 2. Parameters you may want to change
# 3. Load the two boundary sets and the districts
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
BASE_YEARS = (1997, 2015)          # left and right panel                                   # EDIT
EQUAL_AREA_CRS = "ESRI:102028"     # India Lambert Azimuthal Equal Area, as fig06 uses
PANEL_H = 3.4                      # inches; the two panels share the full text width (17 cm)   # EDIT
LEGEND_LOC = "outside lower center"   # one legend below both panels (a corner would sit on the coast)   # EDIT

# One switch per drawn layer. show=False removes the layer from both panels and from the legend.
LINES = {
    "district":     pc.Line("present-day district (2024)", color="0.88", lw=0.15),            # fill grey; edges white
    "merged":       pc.Line("stable polygon uniting two or more districts", color=pc.C_NAIVE, alpha=0.28),
    "stable_edge":  pc.Line("stable polygon boundary", color="black", lw=0.45),
}
pc.lines_table(LINES)

# %% [markdown]
# ## 3. Load the two boundary sets and the districts

# %%
districts = gpd.read_file(DISTRICTS_GEOJSON).to_crs(EQUAL_AREA_CRS)
stable = {year: gpd.read_file(STABLE_DIR / f"stable_{year}.geojson").to_crs(EQUAL_AREA_CRS) for year in BASE_YEARS}
numbers = {}
for year, g in stable.items():
    merged = g[g["n_modern"] >= 2]
    numbers[year] = {"n_polygons": int(len(g)), "n_merged": int(len(merged)),
                     "n_districts_in_merged": int(merged["n_modern"].sum()),
                     "largest_group": int(g["n_modern"].max())}
    print(f"base year {year}: {numbers[year]['n_polygons']} stable polygons, {numbers[year]['n_merged']} merged "
          f"(uniting {numbers[year]['n_districts_in_merged']} present-day districts; largest {numbers[year]['largest_group']})")
print(f"present-day districts: {len(districts)}")
(OUT_DIR / "fig11_numbers.json").write_text(json.dumps({str(k): v for k, v in numbers.items()}, indent=2) + "\n")

# %% [markdown]
# ## 4. Draw the two panels; save
#
# The district layer is a map, drawn with GeoDataFrame.plot; its colours come
# from the LINES entries so the switches still apply.

# %%
fig, axes = plt.subplots(1, len(BASE_YEARS), figsize=(pc.W_FULL, PANEL_H), layout="constrained")
for ax, year in zip(axes, BASE_YEARS):
    g = stable[year]
    if LINES["district"].show:
        districts.plot(ax=ax, color=LINES["district"].color, edgecolor="white", linewidth=LINES["district"].lw)
    if LINES["merged"].show:
        g[g["n_modern"] >= 2].plot(ax=ax, color=LINES["merged"].color, alpha=LINES["merged"].alpha, edgecolor="none")
    if LINES["stable_edge"].show:
        g.boundary.plot(ax=ax, color=LINES["stable_edge"].color, linewidth=LINES["stable_edge"].lw)
    n = numbers[year]
    ax.set_title(f"Base year {year}: {n['n_polygons']} stable polygons, {n['n_merged']} of them merged",
                 loc="left", fontsize=pc.FONT_SIZE)
    ax.set_axis_off()

# One legend, built by hand from the LINES styles (a map has no line artists to collect).
handles = [(Patch(facecolor=LINES["district"].color, edgecolor="white", linewidth=0.5), LINES["district"].label),
           (Patch(facecolor=LINES["merged"].color, alpha=LINES["merged"].alpha, edgecolor="none"), LINES["merged"].label),
           (LINES["stable_edge"].handle(), LINES["stable_edge"].label)]
handles = [(h, l) for (h, l), key in zip(handles, ("district", "merged", "stable_edge")) if LINES[key].show]
fig.legend([h for h, _ in handles], [l for _, l in handles], loc=LEGEND_LOC, ncol=3, fontsize=pc.TICK_SIZE, frameon=False)

pc.save_figure(fig, "fig11_stable_boundary_map", fig_dir=OUT_DIR, lines=LINES)   # + the manuscript copy
plt.show()
