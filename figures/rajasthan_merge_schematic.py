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
# # How the stable boundary unites districts: one state, close up
#
# **What this makes.** `rajasthan_merge_schematic.{png,pdf}`: two panels of one state.
# a) its present-day districts (Geolocet, 2024); b) the stable boundary of the base
# year the released statistics use. A few groups are filled in the national map's
# tan on both panels, so a reader sees which present-day districts the stable
# boundary unites, and into what; the legend and the arrows pairing the groups are
# added in Keynote. It is the computed counterpart of the hand-drawn Andhra Pradesh
# schematic (`archive/figures/static/HybridBoundaryBackwards.png`, no longer in the paper).
#
# **What is drawn.** Left: every present-day district of the state in the split
# map's grey with faint dashed black edges, the districts of each highlighted group
# in tan. Right: the stable polygons of the base year in the same grey, each
# outlined in solid black (this record's colour throughout the paper), the
# highlighted groups' polygons in tan. `SHOW_LEGEND` adds a legend naming, for each
# group, the base-year districts and the present-day districts the stable boundary
# unites; `LABEL_GROUPS_ON_MAP` writes the base-year names on panel b. Counts go to
# `numbers.json`, so no number is typed in the caption.
#
# **Why these groups.** Two mechanisms produce a merged polygon, and the defaults
# show both: a base-year district later split into pieces (Jodhpur, one district
# in the base year 1998, three today), and two base-year districts united because a later
# district was carved out of both (Alwar and Jaipur, joined by Kotputli-Behror;
# Banswara, Chittaurgarh and Udaipur, joined by Pratapgarh and then Salumbar). The
# three groups share no border, so each reads as one on both panels. Change
# `HIGHLIGHT` to show others.
#
# **Where the inputs come from.** `out/06_stabilized/stable_<year>.geojson` (stage
# 06; every polygon carries `n_modern` and `source_ids`, the present-day districts
# it unites), `out/06_stabilized/name_history.csv` (the district names a polygon
# carried in each year), `out/03_admin_snapshots.csv` (which state a district is
# in) and the 2024 district layer the pipeline ships with
# (`data/India_modern_with_ids.geojson`, one row per district with `unit_id`).
#
# ## Sections
# 1. Setup
# 2. Parameters you may want to change
# 3. Load the state's districts and stable polygons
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
import pandas as pd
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
SNAPSHOTS_CSV = REPO / "out" / "03_admin_snapshots.csv"
OUT_DIR = REPO / "out" / "figures" / "rajasthan_merge_schematic"   # this script's own folder
OUT_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 2. Parameters you may want to change

# %%
from _window import BASE_YEAR      # the base year of the released statistics (was typed 1997 until 2026-12-17)
STATE = "Rajasthan"                # the state shown, as the admin snapshots name it         # EDIT
MODERN_YEAR = 2024                 # the vintage of the shipped district layer (Geolocet)
DISPLAY_CRS = "EPSG:7755"          # India NSF Lambert Conformal Conic, as the national map (stable_boundary_map)
FIG_W = pc.W_MID                   # the two panels share the width most figures are placed at   # EDIT
FIG_H = 3.4                        # inches, maps and legend together (constrained layout shares it)   # EDIT
LEGEND_LOC = "outside lower center"   # one entry per row, under both panels (if SHOW_LEGEND)   # EDIT
PANEL_LABEL_X, PANEL_LABEL_Y = 0.0, 0.0   # a) and b) at the bottom left of each panel (axes fraction), as stable_boundary_map had them

# The groups filled on both panels, keyed by the stable polygon's id (the id of the
# base-year district the polygon is named after). All take the national map's (stable_boundary_map)
# tan for a district the grouping touches; the arrows that pair them are added in
# Keynote. Set a group's colour to None to drop it; add a stable_id to show another.
HIGHLIGHT = {
    "IN.ADM2.00351": pc.C_NEWCHILD,   # Jodhpur: one base-year (1998) district, three today (Jodhpur, Jodhpur Rural, Phalodi)
    "IN.ADM2.00334": pc.C_NEWCHILD,   # Alwar + Jaipur: united by Kotputli-Behror (2023), carved out of both
    "IN.ADM2.00335": pc.C_NEWCHILD,   # Banswara + Chittaurgarh + Udaipur: three base-year (1998) districts, now five, united by
                                      # Pratapgarh (2008) and Salumbar (2023), each carved out of more than one
# The three were chosen not to share a border (in panel a two adjacent tan groups would read
# as one): of the 11 merged polygons, Ajmer's touches eight of the others, so it is left out.
}
HIGHLIGHT = {sid: c for sid, c in HIGHLIGHT.items() if c is not None}
SHOW_LEGEND = False                # off: the legend and the arrows are added in Keynote; the   # EDIT
                                   # groups are still named in the printout and numbers.json
LABEL_GROUPS_ON_MAP = False        # also write each group's base-year name(s) on its polygon in panel b;   # EDIT
                                   # off by default: the legend names them, and the names outgrow small polygons

# One switch per drawn layer. show=False removes the layer from the map and from the legend.
# Colours are the national map's (stable_boundary_map): grey for a district, black for the stable boundary.
LINES = {
    "district":      pc.Line(f"present-day district (Geolocet, {MODERN_YEAR}), panel a", color=pc.C_GREY),  # the fill
    "district_edge": pc.Line(None, color=pc.C_OURS, lw=0.3, ls=(0, (1.5, 1.2)), alpha=0.5),   # present-day boundaries, dashed
    "stable":        pc.Line(f"stable polygon, base year {BASE_YEAR}, panel b", color=pc.C_GREY),            # the fill
    "stable_edge":   pc.Line(None, color=pc.C_OURS, lw=0.5),                                   # stable boundary, solid
}
pc.lines_table(LINES)

# %% [markdown]
# ## 3. Load the state's districts and stable polygons
#
# A district's state is the one the latest admin snapshot that mentions it gives
# (the split map, split_overview_map, does the same). A stable polygon belongs to the state when
# every present-day district it unites does; the stable boundary never crosses a
# state line, so this is a check, not a filter.

# %%
districts = gpd.read_file(DISTRICTS_GEOJSON).to_crs(DISPLAY_CRS)
districts["name"] = districts["name"].str.replace(r"\s*District$", "", regex=True).str.replace("(", " (", regex=False)
snapshots = pd.read_csv(SNAPSHOTS_CSV, dtype=str)
snapshots["YEAR"] = snapshots["YEAR"].astype(int)
latest = snapshots.sort_values("YEAR").groupby("ADM2_ID").last()
districts["state"] = districts["unit_id"].map(latest["ADM1_NAME"])
state_districts = districts[districts["state"] == STATE].copy()
if state_districts.empty:
    raise SystemExit(f"no district of {STATE!r} in the snapshots; states are spelt like {sorted(latest['ADM1_NAME'].unique())[:5]}")
state_ids = set(state_districts["unit_id"])

stable = gpd.read_file(STABLE_DIR / f"stable_{BASE_YEAR}.geojson").to_crs(DISPLAY_CRS)
stable["ids"] = stable["source_ids"].fillna("").str.split(",")
in_state = stable["ids"].apply(lambda ids: sum(u in state_ids for u in ids))
state_stable = stable[in_state > 0].copy()
straddling = state_stable[in_state[in_state > 0] != state_stable["n_modern"]]
if len(straddling):
    print(f"WARNING: {len(straddling)} stable polygon(s) cross the state line: {straddling['stable_id'].tolist()}")

# The base-year names a polygon carried: one per base-year district it unites.
names = pd.read_csv(STABLE_DIR / "name_history.csv", dtype=str)
names = names[names["year"] == str(BASE_YEAR)]
base_names = names.groupby("stable_id")["name"].apply(lambda s: " + ".join(sorted(set(s))))
modern_name = state_districts.set_index("unit_id")["name"]

groups = {}
for sid, color in HIGHLIGHT.items():
    row = state_stable[state_stable["stable_id"] == sid]
    if row.empty:
        raise SystemExit(f"HIGHLIGHT {sid} is not a stable polygon of {STATE}; its ids are {sorted(state_stable['stable_id'])}")
    members = sorted(modern_name.get(u, u) for u in row.iloc[0]["ids"])
    groups[sid] = {"color": color, "base_name": base_names.get(sid, members[0]), "members": members}

numbers = {"state": STATE, "base_year": BASE_YEAR, "modern_year": MODERN_YEAR,
           "n_districts": int(len(state_districts)), "n_polygons": int(len(state_stable)),
           "n_merged_polygons": int((state_stable["n_modern"] >= 2).sum()),
           "n_districts_merged": int(state_stable.loc[state_stable["n_modern"] >= 2, "n_modern"].sum()),
           "largest_group": int(state_stable["n_modern"].max()),
           "highlighted": {g["base_name"]: g["members"] for g in groups.values()}}
print(f"{STATE}: {numbers['n_districts']} present-day districts, {numbers['n_polygons']} stable polygons at base year {BASE_YEAR}; "
      f"{numbers['n_merged_polygons']} polygons unite {numbers['n_districts_merged']} districts, the largest {numbers['largest_group']}")
for g in groups.values():
    print(f"  {g['base_name']} ({BASE_YEAR}) <- {', '.join(g['members'])}")
(OUT_DIR / "numbers.json").write_text(json.dumps(numbers, indent=2) + "\n")

# %% [markdown]
# ## 4. Draw the two panels; save
#
# Both panels share one extent (the state's), so a group sits at the same place
# on each; its colour is what links the two.

# %%
fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(FIG_W, FIG_H), layout="constrained")

# Left: the present-day districts, each highlighted group's members in its colour.
if LINES["district"].show:
    state_districts.plot(ax=ax_left, color=LINES["district"].color, edgecolor="none")
for sid, g in groups.items():
    members = state_districts[state_districts["unit_id"].isin(state_stable.set_index("stable_id").loc[sid, "ids"])]
    members.plot(ax=ax_left, color=g["color"], edgecolor="none")
if LINES["district_edge"].show:
    state_districts.boundary.plot(ax=ax_left, color=LINES["district_edge"].color, linewidth=LINES["district_edge"].lw,
                                  linestyle=LINES["district_edge"].ls, alpha=LINES["district_edge"].alpha)

# Right: the stable polygons, the highlighted ones in their colour, every polygon outlined.
if LINES["stable"].show:
    state_stable.plot(ax=ax_right, color=LINES["stable"].color, edgecolor="none")
for sid, g in groups.items():
    poly = state_stable[state_stable["stable_id"] == sid]
    poly.plot(ax=ax_right, color=g["color"], edgecolor="none")
    if LABEL_GROUPS_ON_MAP:
        pt = poly.geometry.iloc[0].representative_point()
        ax_right.text(pt.x, pt.y, g["base_name"].replace(" + ", " +\n"), fontsize=pc.TICK_SIZE - 1,
                      ha="center", va="center", color="black")
if LINES["stable_edge"].show:
    state_stable.boundary.plot(ax=ax_right, color=LINES["stable_edge"].color, linewidth=LINES["stable_edge"].lw)

# One extent for both panels; no axes (a map); a panel letter at the bottom left, as stable_boundary_map had.
minx, miny, maxx, maxy = state_stable.total_bounds
pad = 0.02 * max(maxx - minx, maxy - miny)
for ax, letter in ((ax_left, "a"), (ax_right, "b")):
    ax.set_xlim(minx - pad, maxx + pad)
    ax.set_ylim(miny - pad, maxy + pad)
    ax.set_axis_off()
    pc.panel_label(ax, letter, x=PANEL_LABEL_X, y=PANEL_LABEL_Y)

# One legend, built by hand from the LINES styles (a map has no line artists to collect):
# the two fills, then one row per highlighted group naming what it was and what it unites.
# Off by default (SHOW_LEGEND): the manuscript's copy gets its legend and arrows in Keynote.
if SHOW_LEGEND:
    edge = LINES["district_edge"]
    handles = []
    if LINES["district"].show:
        handles.append((Patch(facecolor=LINES["district"].color, edgecolor=edge.color, linestyle=edge.ls, linewidth=0.6),
                        LINES["district"].label))
    if LINES["stable"].show:
        handles.append((Patch(facecolor=LINES["stable"].color, edgecolor=LINES["stable_edge"].color, linewidth=0.6),
                        LINES["stable"].label))
    for g in groups.values():
        handles.append((Patch(facecolor=g["color"], edgecolor=LINES["stable_edge"].color, linewidth=0.6),
                        f"{g['base_name']} in {BASE_YEAR}: now {', '.join(g['members'])}"))
    fig.legend([h for h, _ in handles], [l for _, l in handles], loc=LEGEND_LOC, ncol=1)

pc.save_figure(fig, "rajasthan_merge_schematic", fig_dir=OUT_DIR, lines=LINES)   # panel b of the Keynote composite
plt.show()
