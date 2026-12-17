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
# # India data coverage
#
# Inventory of the DESAGRI long-form crop statistics that feed StableBound's
# India pipeline. Draws the paper's two coverage figures, `district_reporting`
# (districts reporting per year) and `crop_seasons` (seasonal composition of the
# top crops), into out/figures/data_coverage/.
#
# This notebook describes the *raw input* — not the harmonized outputs.
# Cross-product correlations (FAOSTAT, ICRISAT) are deferred to the broader
# HarvestStat Asia paper; ICRISAT appears in the main paper only as the
# validation benchmark in its own §.
#
# ## What this notebook covers
# 1. Setup
# 2. Snapshot at a glance — overview counts
# 3. Crops and seasons — per-crop coverage table + the crop_seasons figure
# 4. Temporal coverage — the district_reporting figure
#
# (2026-12-16: the diagnostic maps and plots that were not in the paper -- top
# crops, spatial coverage, crop x season heatmap, events by decade, stable-group
# sizes -- the unused top-20 LaTeX table, the 2023 stash and the cells that needed
# a modern-boundary product this pipeline never builds were removed; they are in
# git history, see archive/README.md.)
#
# All counts surface from code output (never hardcoded in markdown), so the
# narrative cannot silently drift if the underlying data changes.
#

# %% [markdown]
# ## 1. Setup

# %%
from __future__ import annotations

import sys
from pathlib import Path


import os

# ensure_proj() MUST run before geopandas is imported: pyproj resolves its
# database at import time, so configuring PROJ afterwards is too late and fails
# with "Invalid projection: EPSG:4326".
# Find the repo without depending on the working directory. `__file__` exists
# when this file runs as a script; a notebook cell has none, so fall back to the
# cwd and walk up until the marker is found. That makes this work run as
# `python figures/data_coverage.py` from the repo root, as a notebook executed in
# place, or from any other directory.
try:
    _START = Path(__file__).resolve().parent
except NameError:                                  # notebook: no __file__
    _START = Path.cwd().resolve()
SBI = next(p for p in (_START, *_START.parents)
                 if (p / "pipeline" / "_paths.py").exists())
sys.path.insert(0, str(SBI / 'pipeline'))
sys.path.insert(0, str(SBI / 'figures'))
from _paths import ensure_proj, repo_path
from _lineage import india_lineage
from _window import RELEASE_END, RELEASE_START   # RELEASE_START: 2026-12-17
ensure_proj()

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Style (font, sizes, colours, widths) is set once by this import; crop names
# for axis labels come from _crops.
import _plot_config as pc
from _crops import display as crop_label

# Inputs from THIS pipeline (stage 05).
PREP_DIR   = SBI / 'out' / '05_model_inputs'

# The modern geometry ships in the repo (pipeline/_paths.py _IN_REPO), so this
# figure needs NO data root and NO environment variable -- clone and run.
MODERN_SHP = Path(os.environ.get('SBI_MODERN_SHP', repo_path('modern_shapefile')))

OUT_DIR = SBI / 'out' / 'figures' / 'data_coverage'
OUT_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## Parameters you may want to change
#
# Both of this notebook's figures are in the paper: `district_reporting` and
# `crop_seasons`. Style (font, sizes, colours, widths) comes from
# `figures/_plot_config.py`; nothing here sets rcParams. Lines elsewhere meant to
# be edited by hand carry an `# EDIT:` tag.

# %%
TOP_N = 20                 # crops in the stacked seasons (crop_seasons)                      # EDIT
TOP_N_COVERAGE = 7         # crops drawn in district_reporting besides "any crop"             # EDIT
# The two paper panels are placed at 12 cm in the manuscript.
FIG_W = pc.W_MID
COVERAGE_H = pc.W_MID * 0.6                                                                    # EDIT
SEASONS_H = pc.W_MID * 0.95                                                                    # EDIT
COVERAGE_LEGEND_LOC = 'lower right'   # the zero-based axis leaves this corner empty          # EDIT
SEASONS_LEGEND_LOC = 'lower right'                                                             # EDIT
SEASON_ORDER = ['Kharif', 'Rabi', 'Summer', 'Autumn', 'Winter', 'Whole Year', 'Total Year']
season_palette = pc.SEASON_COLORS   # one colour per season, shared with the other notebooks
# --- Lines: one entry per drawn series. show=False hides it; edit the fields to
#     restyle. TOP_N / TOP_N_COVERAGE / SEASON_ORDER decide WHICH crops and seasons
#     are drawn (TOP_N also feeds the CSV table); these decide HOW.
#     Later, in any cell:  LINES['any_crop'].show = False
LINES = {
    'any_crop': pc.Line('Any crop', color=pc.C_OURS, lw=pc.LINE_OURS + 0.4),   # district_reporting
    'crop':     pc.Line(None, lw=pc.LINE_REF),                  # district_reporting: one per crop, colour from pc.CROP_COLORS
    'season':   pc.Line(None, extra={'height': 0.75}),          # crop_seasons: one bar per season, colour from season_palette
}
pc.lines_table(LINES)


print('repo:', SBI)
print('inputs:', PREP_DIR)
print('outputs:', OUT_DIR.resolve())


# %% [markdown]
# ### Load the primary inputs
#
# `stats_long.csv` is the prepared DESAGRI long-form input. `India_modern_with_ids.geojson`
# gives the modern shapefile with canonical `unit_id` values already attached.
# The relationship table, baseline and name-change log come from the India
# lineage master in `lineage/`, loaded as shipped through its `stablebound.json`
# (`pipeline/_lineage.py`).
#

# %%
stats_full = pd.read_csv(PREP_DIR / 'crop_stats_long.csv')

# Everything outside RELEASE_START..RELEASE_END is internal to stage 05 and not released (the
# partial harvest years; see pipeline/_window.py). Until 2026-12-17 only the end was cut, so the
# figure kept 1997 after the release moved to 1998.
in_release = stats_full['year'].between(RELEASE_START, RELEASE_END)
excluded = stats_full[~in_release]
stats = stats_full[in_release].copy()
print(f'analysis window: {stats["year"].min()}-{stats["year"].max()}  '
      f'({len(stats):,} rows; {len(excluded):,} rows outside {RELEASE_START}-{RELEASE_END} excluded)')

modern_gdf = gpd.read_file(MODERN_SHP)
lin = india_lineage()

# Split each `variable` into a (crop, metric) pair. The two metrics in this
# dataset are area_ha and production_mt.
SUFFIX_TO_METRIC = {'_area_ha': 'area_ha', '_production_mt': 'production_mt'}

def split_variable(v: str) -> tuple[str, str]:
    for suf, metric in SUFFIX_TO_METRIC.items():
        if v.endswith(suf):
            return v[:-len(suf)], metric
    return v, 'unknown'

crops_metrics = [split_variable(v) for v in stats['variable']]
stats['crop'] = [c for c, _ in crops_metrics]
stats['metric'] = [m for _, m in crops_metrics]

print(f"stats_long: {len(stats):,} rows, {stats['unit_id'].nunique()} distinct unit_ids")
print(f"  year range: {stats['year'].min()}-{stats['year'].max()}")
print(f"  crops: {stats['crop'].nunique()},  metrics: {stats['metric'].nunique()}")
print(f"  seasons: {sorted(stats['season'].dropna().unique())}")
print(f"modern shapefile: {len(modern_gdf)} features")
print(f"lineage: {len(lin.lineage.events)} events {lin.lineage.min_event_year}-{lin.lineage.max_event_year}")
print(f"baseline: {len(lin.baseline)} units in {int(lin.baseline['year'].iloc[0])}")


# %% [markdown]
# ## 2. Snapshot at a glance
#
# A small key/value table summarising the dataset in one place. Mirrors what a
# reader needs from the paper's opening data paragraph.
#

# %%
overview = {
    'source': 'DESAGRI (Ministry of Agriculture and Farmers Welfare, India)',
    'source_url': 'https://data.desagri.gov.in/',
    'admin_level': 'ADM2 (district)',
    'year_min': int(stats['year'].min()),
    'year_max': int(stats['year'].max()),
    'n_years': int(stats['year'].nunique()),
    'n_rows': len(stats),
    'n_unit_ids_reporting': int(stats['unit_id'].nunique()),
    'n_crops': int(stats['crop'].nunique()),
    'n_variables': int(stats['variable'].nunique()),
    'seasons': ', '.join(sorted(stats['season'].dropna().unique())),
    'n_baseline_units_1991': int(len(lin.baseline)),
    'n_modern_features_2025': int(len(modern_gdf)),
    'n_lineage_events_total': int(len(lin.lineage.events)),
}

overview_df = pd.DataFrame(
    [(k, v) for k, v in overview.items()],
    columns=['field', 'value'],
)
overview_df.to_csv(OUT_DIR / 'overview.csv', index=False)
overview_df


# %% [markdown]
# ## 3. Crops and seasons
#
# For each crop, count how many districts ever reported it, when, and under
# which season tag. "District-years" = distinct (unit_id, year) pairs with a
# non-null value. The same crop can appear under multiple season tags
# (e.g. rice reports under Kharif, Rabi, *and* Whole Year).
#

# %%
def per_crop_stats(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for crop, crop_rows in df.groupby('crop'):
        # Area and production are counted separately: a crop can be reported for
        # one and not the other, and collapsing them would overstate coverage.
        area_rows = crop_rows[(crop_rows['metric'] == 'area_ha')
                              & crop_rows['value'].notna()]
        production_rows = crop_rows[(crop_rows['metric'] == 'production_mt')
                                    & crop_rows['value'].notna()]
        observed = crop_rows[crop_rows['value'].notna()]
        if observed.empty:
            continue
        # The season this crop is most often reported in -- the label the summary
        # table uses, not a claim that the crop grows only then.
        dominant_season = observed.groupby('season').size().idxmax()
        rows.append({
            'crop': crop,
            'n_districts_area': int(area_rows['unit_id'].nunique()),
            'n_districts_prod': int(production_rows['unit_id'].nunique()),
            'first_year': int(observed['year'].min()),
            'last_year': int(observed['year'].max()),
            # district-YEARS, so a district reporting 20 years counts 20 times --
            # this measures how much record there is, not how many places.
            'district_years_area': int(len(area_rows.drop_duplicates(['unit_id', 'year']))),
            'district_years_prod': int(len(production_rows.drop_duplicates(['unit_id', 'year']))),
            'dominant_season': dominant_season,
            'n_seasons_used': int(observed['season'].nunique()),
        })
    return (pd.DataFrame(rows)
            .sort_values('district_years_area', ascending=False)
            .reset_index(drop=True))

crops_df = per_crop_stats(stats)
crops_df.to_csv(OUT_DIR / 'crops_summary.csv', index=False)

print(f"All crops written to {OUT_DIR / 'crops_summary.csv'}")
crops_df.head(TOP_N)


# %%
# PAPER figure crop_seasons: seasonal composition of the top crops.
# Reads TOP_N, SEASON_ORDER, season_palette and the figure knobs. No title: the
# caption carries it. Crop names are the printed names from _crops.
present = stats['season'].dropna().unique().tolist()
seasons = [s for s in SEASON_ORDER if s in present] + [s for s in present if s not in SEASON_ORDER]

top_crops = crops_df.head(TOP_N)['crop'].tolist()
sub = stats[(stats['crop'].isin(top_crops)) & (stats['metric'] == 'area_ha') & stats['value'].notna()]
pivot = sub.groupby(['crop', 'season']).size().unstack(fill_value=0).reindex(top_crops)
pivot = pivot[[s for s in seasons if s in pivot.columns]]

fig, ax = plt.subplots(figsize=(FIG_W, SEASONS_H), layout='constrained')
left = np.zeros(len(pivot))
ylabels = [crop_label(c) for c in pivot.index]
for season in pivot.columns:
    LINES['season'].barh(ax, ylabels, pivot[season], left=left, label=season,
                         color=season_palette.get(season, '#888'))
    left += pivot[season].values
ax.invert_yaxis()
ax.set_xlabel('Reporting rows (area)')
ax.legend(loc=SEASONS_LEGEND_LOC)
pc.save_figure(fig, 'crop_seasons', fig_dir=OUT_DIR, lines=LINES)
plt.show()


# %% [markdown]
# ## 4. Temporal coverage
#
# How many districts report each year over the release window (1998-2022).
#

# %%
# PAPER figure district_reporting: districts reporting per year, any crop
# and the TOP_N_COVERAGE largest crops by area. No title (caption).
per_year_any = stats[stats['value'].notna()].groupby('year')['unit_id'].nunique()

top_cov = crops_df.head(TOP_N_COVERAGE)['crop'].tolist()
per_year_top = (
    stats[(stats['crop'].isin(top_cov)) & (stats['metric'] == 'area_ha') & stats['value'].notna()]
    .groupby(['crop', 'year'])['unit_id'].nunique().unstack('crop')
)

fig, ax = plt.subplots(figsize=(FIG_W, COVERAGE_H), layout='constrained')
LINES['any_crop'].plot(ax, per_year_any.index, per_year_any.values)
for i, crop in enumerate(top_cov):
    if crop in per_year_top.columns:
        LINES['crop'].plot(ax, per_year_top.index, per_year_top[crop],
                           color=pc.CROP_COLORS[i % len(pc.CROP_COLORS)], label=crop_label(crop))
ax.set_xlabel('Year')
ax.set_ylabel('Districts reporting')
ax.set_ylim(bottom=200)
ax.grid(True, alpha=0.1, linewidth=0.5)
ax.legend(ncol=2, loc=COVERAGE_LEGEND_LOC)
pc.save_figure(fig, 'district_reporting', fig_dir=OUT_DIR, lines=LINES)
plt.show()

# Print the tail so any drop-off is visible without hardcoding numbers
print('\nDistinct districts reporting, last 5 years:')
print(per_year_any.tail(5).to_string())


# %% [markdown]
# ## 5. Export confirmation

# %%
for p in sorted(OUT_DIR.iterdir()):
    print(f"{p.name:40s}  {p.stat().st_size/1024:8.1f} KB")
