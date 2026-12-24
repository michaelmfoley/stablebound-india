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
# # Figure 4 — split overview map
#
# Context-setting figure showing how many Indian districts have undergone
# splits and how many kept the parent name (making them vulnerable to
# naive name-matching artifacts).
#
# Produces a map of modern (2023) districts color-coded by split history:
#   - Grey:        No split history — naive matching is safe
#   - Light orange: New child district (got a new name at split)
#   - Red gradient: Kept parent name — naive matching would create artifacts
#                   (shade indicates 1 / 2 / 3+ splits)
#
# Also includes an inset bar chart showing split counts by year.
#
# Reproduces `fig:split_overview` and the count the manuscript quotes beside it.
#
# **Window is BASE_YEAR-2023, not BASE_YEAR-2022** (the start was a typed 1997 until 2026-12-17).
# The original hardcoded 2022 in three places
# while the caption and the text both say 2023. The map shows *modern* districts from a
# 2023/24 boundary vintage, so truncating at 2022 paints the 41 districts created by
# 2023 splits as "no split history" -- a misclassification rather than a style choice.

# %% [markdown]
# ## 1. Setup

# %%
import sys
import os
import json
from pathlib import Path

# ensure_proj() MUST precede the geopandas import: pyproj resolves its database
# at import time, so configuring PROJ afterwards fails with
# "Invalid projection: EPSG:4326".
# Find the repo without depending on the working directory. `__file__` exists
# when this file runs as a script; a notebook cell has none, so fall back to the
# cwd and walk up until the marker is found. That makes this work run as
# `python figures/split_overview_map.py` from the repo root, as a notebook executed in
# place, or from any other directory.
try:
    _START = Path(__file__).resolve().parent
except NameError:                                  # notebook: no __file__
    _START = Path.cwd().resolve()
REPO = next(p for p in (_START, *_START.parents)
                  if (p / "pipeline" / "_paths.py").exists())
sys.path.insert(0, str(REPO / "pipeline"))
from _paths import ensure_proj, repo_path
ensure_proj()

import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from collections import defaultdict

# REPO, not __file__: this cell also runs as a notebook, where __file__ does
# not exist. See the bootstrap at the top of the file.
sys.path.insert(0, str(REPO / "figures"))
import _plot_config as pc   # applies the shared figure style on import

# %% [markdown]
# ## Parameters you may want to change
#
# Style (font, sizes, colours, widths) comes from `figures/_plot_config.py`; the
# five category colours are its C_GREY / C_NEWCHILD / C_NAMEKEEP1-3 ramp. Lines
# elsewhere meant to be edited by hand carry an `# EDIT:` tag.

# %%
# --- Analysis window ----------------------------------------------------------
# The window starts at the base year: an event dated Y first appears in the snapshot of
# Y+1, so a split dated before the base year is already inside the base-year boundary and
# cannot misattribute a released statistic (checked 2026-12-17: the 1997 Agra split is in
# the 1998 snapshot, the 1998 Mysore split only in 1999). The map shows MODERN districts
# from a 2023/24 boundary vintage, so truncating events at 2022 would paint the
# 41 districts created by 2023 splits as "no split history".
from _window import BASE_YEAR   # noqa: E402
WINDOW_START = BASE_YEAR        # was a typed 1997 until 2026-12-17          # EDIT
WINDOW_END = 2023                                                # EDIT
# --- The figure ---------------------------------------------------------------
FIG_WIDTH = pc.W_MID   # placed at 12 cm in the manuscript
FIG_HEIGHT = pc.W_MID * 1.12   # the map's own aspect (30 deg wide, 32 deg tall)   # EDIT
MAP_EXTENT = (68, 98, 6, 38)    # lon min, lon max, lat min, lat max
LEGEND_LOC = 'upper right'                                       # EDIT
INSET_RECT = [0.66, 0.12, 0.27, 0.22]   # [left, bottom, width, height] of the bar chart, figure fraction  # EDIT
SHOW_INSET = True               # the 'splits by year' bar chart (an inset axes, not a Line)   # EDIT
# --- Colours of the split-history classes: _plot_config's ramp, in one place so the
#     map and its legend cannot drift apart. NAMEKEEP_RAMP is keyed by how many splits
#     a name-keeping district has been through (3 = three or more).
CLASS_COLORS = {'no_split': pc.C_GREY, 'new_child': pc.C_NEWCHILD}
NAMEKEEP_RAMP = {1: pc.C_NAMEKEEP1, 2: pc.C_NAMEKEEP2, 3: pc.C_NAMEKEEP3}
# --- Lines: the inset's bars (the choropleth is a map layer, not a Line).
#     show=False hides the bars; SHOW_INSET removes the whole inset.
LINES = {
    'splits_by_year': pc.Line(None, color=pc.C_NAMEKEEP1, lw=0.3, extra={'edgecolor': 'white', 'width': 0.8}),
}
pc.lines_table(LINES)

# %% [markdown]
# ## 2. Inputs
#
# All inputs come from this pipeline, so the lineage corrections reach this figure.

# %%
# ── Paths ──
# --- Inputs, from THIS pipeline ----------------------------------------------
# REPO was resolved at the top of this file, before the _paths import.
LINEAGE_PATH = REPO / "out" / "05_model_inputs" / "lineage.csv"
# The original read admin_snapshot_2025_test.csv, one of the stale Feb-2026
# cumulative files. Stage 03 regenerates the whole series, so the lineage
# corrections reach this figure.
SNAPSHOT_PATH = REPO / "out" / "03_admin_snapshots.csv"
FIG_OUT = REPO / "out" / "figures" / "split_overview_map"   # this script's own folder

# Geometry only -- used for drawing, not for classification. It ships in the repo
# (pipeline/_paths.py _IN_REPO), so this figure needs NO data root and NO
# environment variable: clone, run the pipeline once, redraw the map.
MODERN_GEOJSON = Path(os.environ.get("SBI_MODERN_SHP", repo_path("modern_shapefile")))

# %% [markdown]
# ## 3. Classify every modern district by its split history
#
# Serial splits are followed through name-keeper chains, so a district that kept its
# parent's name across two successive splits is counted once, with its depth recorded.

# %%
def analyze_splits():
    """Analyze the lineage to categorize every modern district by its split history.

    Serial splits are tracked by following name-keeper chains: if Bilaspur (ID 00210)
    splits in 1998 and child Bilaspur (ID 00670) keeps the name, then 00670 splits
    in 2012 and child Bilaspur (ID 00833) keeps the name again, the modern leaf
    Bilaspur is counted as having 3 splits (1998, 2012, 2020).
    """

    # Load data
    # Stage 05 emits the package's lowercase schema; this script was written
    # against the canonical UPPERCASE workbook. Normalise rather than rewrite.
    lineage = pd.read_csv(LINEAGE_PATH, dtype=str)
    lineage.columns = [c.upper() for c in lineage.columns]
    lineage['EVENT_YEAR'] = lineage['EVENT_YEAR'].astype(int)
    snapshots = pd.read_csv(SNAPSHOT_PATH, dtype={'ADM2_ID': str, 'ADM1_ID': str})

    # Build name lookups from latest snapshot year for each ID
    id_to_name = {}
    id_to_state = {}
    id_to_year = {}
    # Keep the LATEST name and state seen for each id. A district can be renamed
    # or moved between states, so the last snapshot that mentions it is the one
    # whose labels the map should carry.
    for _, snapshot_row in snapshots.iterrows():
        unit_id = snapshot_row['ADM2_ID']
        year = int(snapshot_row['YEAR'])
        if unit_id not in id_to_year or year > id_to_year[unit_id]:
            id_to_name[unit_id] = snapshot_row['ADM2_NAME']
            id_to_state[unit_id] = snapshot_row['ADM1_NAME']
            id_to_year[unit_id] = year

    # Modern IDs come from the SHIPPED SHAPEFILE, not the snapshot's last year.
    #
    # These are two different vintages of India, not two readings of one. The
    # shapefile is a 2024 Geolocet vintage; the snapshot's last year is 2025.
    # Rajasthan created nine districts by Split in 2023 and merged them away in
    # 2024 (Jaipur -> Jaipur + Jaipur Rural, then Jaipur Rural -> Jaipur), so
    # the two id sets differ on 37 ids.
    #
    # Taking them from the snapshot made the map disagree with itself. This
    # figure PLOTS the shapefile and looks each polygon up in district_info, so
    # a polygon absent from modern_ids falls to the `no_split` branch below --
    # ten Rajasthan districts, Jaipur and Jodhpur among them, were drawn in the
    # "no split history" colour despite splitting in 2023. Two others (Lower
    # Subansiri, East Kameng) were counted while having no polygon to draw.
    #
    # Keying on the shapefile makes the count describe the picture: every
    # counted district is one a reader can find on the map, and every polygon
    # is classified on its own history.
    modern_gdf_ids = gpd.read_file(MODERN_GEOJSON)
    modern_ids = {
        str(u) for u in modern_gdf_ids['unit_id'].dropna()
        if str(u) not in ('None', 'nan', '')
    }

    # All splits (include pre-1997 so we can trace full chains)
    splits = lineage[lineage['EVENT_TYPE'] == 'Split']

    # part0's chain walk takes events[0]['parent_name'] and events[0]['year'] as
    # representative of a parent's WHOLE event group. That holds today -- 0 of
    # 311 parents split in more than one year -- but nothing enforced it, and a
    # future lineage extension would break it silently.
    _multi = splits.groupby('PARENT_ID')['EVENT_YEAR'].nunique()
    _bad = sorted(_multi[_multi > 1].index)
    assert not _bad, (
        "these parents split in more than one year, so events[0] is not "
        f"representative and children would be misattributed: {_bad}")

    # Build parent->children map
    parent_to_events = defaultdict(list)
    for _, r in splits.iterrows():
        parent_to_events[r['PARENT_ID']].append({
            'child_id': r['CHILD_ID'],
            'child_name': r['CHILD_NAME'],
            'parent_name': r['PARENT_NAME'],
            'year': int(r['EVENT_YEAR']),
        })

    # (follow_name_chain, the walk to the chain's last name-keeper, was replaced by
    # deepest_on_map below on 2026-12-17; see the note there.)

    # ── Classify every modern district ──
    district_info = {}

    # Identify which IDs are name-keeper children (so we know which parents are roots)
    name_keeper_children = set()
    for pid, events in parent_to_events.items():
        pname = events[0]['parent_name'].strip().lower()
        for e in events:
            if e['child_name'].strip().lower() == pname:
                name_keeper_children.add(e['child_id'])

    # A "root" parent is one that is NOT itself a name-keeper child of another split.
    # We only start chains from roots to avoid overwriting with shorter sub-chains.
    root_parents = [pid for pid in parent_to_events if pid not in name_keeper_children]

    # --- classify the last district of the chain that is on the map (begin, 2026-12-17) ---
    # Why: this took the chain's last name-keeper. When a district on the map kept its
    # parent's name and then split again after the shapefile's vintage, that last keeper is
    # not on the map, and the district on the map fell through to "no split history":
    # Lower Subansiri (00956, kept the name in 2017, split again 2024) and East Kameng (00967,
    # 2018, split again 2024). Found by a backward recount from each modern district, which
    # gave 208 against this walk's 206 (window from 1997). Now the walk stops at the deepest
    # district on the map and counts only the splits that led to it.
    def deepest_on_map(pid):
        """(district id, split years leading to it) for the last chain member on the map."""
        path, years = [pid], []
        while path[-1] in parent_to_events:
            events = parent_to_events[path[-1]]
            pname = events[0]['parent_name'].strip().lower()
            keeper = next((e['child_id'] for e in events if e['child_name'].strip().lower() == pname), None)
            if keeper is None:
                break
            path.append(keeper)
            years.append(events[0]['year'])
        on_map = [i for i, district in enumerate(path) if district in modern_ids]
        if not on_map:
            return None, []
        return path[on_map[-1]], years[:on_map[-1]]
    # --- classify the last district of the chain that is on the map (end) ---

    # Follow chains from each root
    for pid in root_parents:
        leaf_id, chain_years = deepest_on_map(pid)
        chain_years_in_window = [y for y in chain_years if WINDOW_START <= y <= WINDOW_END]

        if chain_years_in_window and leaf_id in modern_ids:
            district_info[leaf_id] = {
                'category': 'name_keeper',
                'n_splits': len(chain_years_in_window),
                'split_years': chain_years_in_window,
                'parent_id': pid,
            }

    # Now classify new children (non-name-keepers created by splits)
    for pid, events in parent_to_events.items():
        pname = events[0]['parent_name'].strip().lower()
        split_year = events[0]['year']

        for e in events:
            cid = e['child_id']
            cname = e['child_name'].strip().lower()

            if cname != pname and cid not in district_info and WINDOW_START <= split_year <= WINDOW_END:
                district_info[cid] = {
                    'category': 'new_child',
                    'n_splits': 0,
                    'split_years': [split_year],
                    'parent_id': pid,
                }

    # Fill in districts with no split history
    for mid in modern_ids:
        if mid not in district_info:
            district_info[mid] = {
                'category': 'no_split',
                'n_splits': 0,
                'split_years': [],
                'parent_id': None,
            }

    # Summary statistics, over MODERN districts only.
    #
    # district_info is deliberately wider than that: the new_child pass above
    # records every split child with a new name in the window, whether or not
    # it still exists, and those extra entries are harmless because the map
    # looks up polygons rather than iterating this dict. They are not harmless
    # in a summary line -- counting them reported "Modern districts analyzed:
    # 804" against the 785 polygons actually drawn, and the JSON written at the
    # end of make_map (which counts the polygons) disagreed with the console.
    _modern = {k: v for k, v in district_info.items() if k in modern_ids}
    n_name_keepers = sum(1 for v in _modern.values() if v['category'] == 'name_keeper')
    n_new_children = sum(1 for v in _modern.values() if v['category'] == 'new_child')
    n_no_split = sum(1 for v in _modern.values() if v['category'] == 'no_split')
    n_serial = sum(1 for v in _modern.values()
                   if v['category'] == 'name_keeper' and v['n_splits'] >= 2)

    print(f"Modern districts analyzed: {len(_modern)}")
    print(f"  No split history: {n_no_split}")
    print(f"  New child (new name): {n_new_children}")
    print(f"  Kept parent name, 1 split: {n_name_keepers - n_serial}")
    print(f"  Kept parent name, 2+ splits (serial): {n_serial}")
    print(f"  Total affected by splits: {n_name_keepers + n_new_children}")

    # Split events by year (for inset bar chart) — unique parent splits only
    split_years_all = []
    for pid, events in parent_to_events.items():
        yr = events[0]['year']
        if WINDOW_START <= yr <= WINDOW_END:
            split_years_all.append(yr)

    return district_info, split_years_all, id_to_name, id_to_state

# %% [markdown]
# ## 4. Draw the map

# %%
def make_map(district_info, split_years_all, id_to_name, id_to_state):
    """Create the overview map figure."""

    # Modern geometry with ids already attached.
    #
    # The original instantiated the legacy StableBoundary class from
    # india_hybrid_methodology/ purely to obtain a GeoDataFrame of modern
    # districts carrying an id. It also loaded the raw shapefile into `gdf` and
    # built a `remap`, neither of which it ever used. All of that is replaced by
    # reading the ID-attached GeoJSON directly, which removes the last dependency
    # this figure had on the unversioned legacy tree.
    print("Loading modern geometry...")
    gdf_stable = gpd.read_file(MODERN_GEOJSON)
    # --- features with no district id are drawn, not counted (begin, 2026-12-17) ---
    # Why: since the 2026-12-17 boundary repair the file's one feature with no id is
    # the disputed northern area (the Pakistan-administered areas, Indian claim).
    # Dropping it, as this did, left India's outline without it. It is drawn in the
    # background grey and kept out of every count and category.
    gdf_no_id = gdf_stable[gdf_stable['unit_id'].isna()]
    # --- features with no district id are drawn, not counted (end) ---
    gdf_stable = gdf_stable[gdf_stable['unit_id'].notna()].rename(
        columns={'unit_id': 'STABLE_ID'})
    print(f"  {len(gdf_stable)} modern polygons with an id")

    # Match modern shapefile rows to district_info via STABLE_ID
    # The stable shapefile at the latest year has one row per modern district
    categories = []
    n_splits_list = []
    for _, row in gdf_stable.iterrows():
        sid = row['STABLE_ID']
        if sid in district_info:
            info = district_info[sid]
            categories.append(info['category'])
            n_splits_list.append(info['n_splits'])
        else:
            categories.append('no_split')
            n_splits_list.append(0)

    gdf_stable['category'] = categories
    gdf_stable['n_splits'] = n_splits_list

    # Assign colors (CLASS_COLORS / NAMEKEEP_RAMP: parameters cell)
    def get_color(cat, n):
        if cat == 'name_keeper':
            return NAMEKEEP_RAMP[min(max(int(n), 1), 3)]
        return CLASS_COLORS.get(cat, pc.C_GREY)

    gdf_stable['color'] = [get_color(c, n) for c, n in zip(categories, n_splits_list)]

    # ── Create figure ──  (no in-figure title: the caption carries the counts,
    # which stage 07 also writes as macros from the JSON below)
    fig, ax_map = plt.subplots(1, 1, figsize=(FIG_WIDTH, FIG_HEIGHT))
    # The map fills the canvas so the saved width equals FIG_WIDTH (the
    # manuscript's placement width) after bbox_inches='tight'.
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)

    if len(gdf_no_id):
        gdf_no_id.plot(ax=ax_map, color=pc.C_GREY, edgecolor='white', linewidth=0.15)
    gdf_stable.plot(ax=ax_map, color=gdf_stable['color'], edgecolor='white',
                    linewidth=0.15)
    ax_map.set_xlim(MAP_EXTENT[0], MAP_EXTENT[1])
    ax_map.set_ylim(MAP_EXTENT[2], MAP_EXTENT[3])
    ax_map.set_aspect('equal')
    ax_map.axis('off')

    # Counts for annotation
    n_nk = sum(1 for c in categories if c == 'name_keeper')
    n_nc = sum(1 for c in categories if c == 'new_child')
    n_ns = sum(1 for c in categories if c == 'no_split')
    n_total = len(categories)
    n_affected = n_nk + n_nc

    # Legend
    legend_elements = [
        Patch(facecolor=CLASS_COLORS['no_split'], edgecolor='grey', linewidth=0.5,
              label=f'No split ({n_ns})'),
        Patch(facecolor=CLASS_COLORS['new_child'], edgecolor='grey', linewidth=0.5,
              label=f'New district from split ({n_nc})'),
        Patch(facecolor=NAMEKEEP_RAMP[1], edgecolor='grey', linewidth=0.5,
              label=f'Kept parent name, 1 split'),
        Patch(facecolor=NAMEKEEP_RAMP[2], edgecolor='grey', linewidth=0.5,
              label=f'Kept parent name, 2 splits'),
        Patch(facecolor=NAMEKEEP_RAMP[3], edgecolor='grey', linewidth=0.5,
              label=f'Kept parent name, 3+ splits'),
    ]
    ax_map.legend(handles=legend_elements, loc=LEGEND_LOC)

    # ── Inset: bar chart of splits by year (SHOW_INSET; bars are LINES['splits_by_year']) ──
    year_counts = pd.Series(split_years_all).value_counts().sort_index()
    if SHOW_INSET:
        ax_inset = fig.add_axes(INSET_RECT)
        LINES['splits_by_year'].bar(ax_inset, year_counts.index, year_counts.values)
        ax_inset.set_xlabel('Year')
        ax_inset.set_ylabel('Split events')
        ax_inset.tick_params(labelsize=pc.TICK_SIZE - 1)
        ax_inset.set_title('Splits by year', loc='left', pad=3)
        # The x-axis starts at the window (2026-12-24, Michael). Thinning matplotlib's automatic
        # ticks kept a 1990 tick, which stretched the axis back to 1990 and left white space
        # before the first bar (the window began in 1991 until the 1998 cut). Ticks every decade.
        ax_inset.set_xlim(WINDOW_START - 0.6, WINDOW_END + 0.6)
        ax_inset.set_xticks(range(-(-WINDOW_START // 10) * 10, WINDOW_END + 1, 10))

    # The paper figure split_overview_map.*
    pc.save_figure(fig, 'split_overview_map', fig_dir=FIG_OUT, lines=LINES)

    # The count the manuscript quotes. Written out so it has a file
    # behind it: the published 175 could not be reproduced from any reading of
    # the lineage, and no artifact recorded how it was obtained.
    numbers = {
        'window': [WINDOW_START, WINDOW_END],
        'modern_districts_analysed': n_total,
        'kept_parent_name': n_nk,
        'kept_parent_name_serial': sum(
            1 for c, n in zip(categories, n_splits_list)
            if c == 'name_keeper' and n >= 2),
        'new_child_new_name': n_nc,
        'no_split_history': n_ns,
        'affected_by_splits': n_affected,
        'modern_id_source': 'shipped modern shapefile (the polygons this map '
                            'draws), so the count describes the picture',
        'provisional': False,
    }
    out_json = FIG_OUT / 'numbers.json'
    with open(out_json, 'w') as fh:
        json.dump(numbers, fh, indent=2)
    print(f"  wrote {out_json}")

    # Every district behind the headline count, one row each, so the number can
    # be checked by eye instead of taken on trust. `in_2025_snapshot` is the
    # column to skim: False marks a district that exists on the 2024 map but
    # was merged away afterwards -- correctly counted, since the map draws it,
    # but the kind of entry worth seeing rather than discovering later.
    _snaps = pd.read_csv(SNAPSHOT_PATH, dtype={'ADM2_ID': str})
    snap_latest = set(_snaps[_snaps['YEAR'] == _snaps['YEAR'].max()]['ADM2_ID'])
    review_rows = []
    for _, row in gdf_stable.iterrows():
        sid = row['STABLE_ID']
        info = district_info.get(sid)
        if not info or info['category'] != 'name_keeper':
            continue
        review_rows.append({
            'unit_id': sid,
            'district': id_to_name.get(sid, ''),
            'state': id_to_state.get(sid, ''),
            'n_splits_in_window': info['n_splits'],
            'split_years': ';'.join(str(y) for y in info['split_years']),
            'root_parent_id': info['parent_id'],
            'root_parent_name': id_to_name.get(info['parent_id'], ''),
            'in_2025_snapshot': sid in snap_latest,
        })
    review = pd.DataFrame(review_rows).sort_values(
        ['state', 'district'], kind='stable')
    out_csv = FIG_OUT / 'name_keeping_districts.csv'
    review.to_csv(out_csv, index=False)
    print(f"  wrote {out_csv}  ({len(review)} districts)")
    if os.environ.get('MPLBACKEND', '').lower() != 'agg':
        plt.show()

# %% [markdown]
# ## 5. Run

# %%
if __name__ == '__main__':
    district_info, split_years_all, id_to_name, id_to_state = analyze_splits()
    make_map(district_info, split_years_all, id_to_name, id_to_state)
