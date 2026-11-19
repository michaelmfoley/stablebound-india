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
# # India data summary
#
# Inventory of the DESAGRI long-form crop statistics that feed StableBound's
# India pipeline. Produces the figures and tables for the paper's
# **§ The India Dataset** section.
#
# This notebook describes the *raw input* — not the harmonized outputs.
# Cross-product correlations (FAOSTAT, ICRISAT) are deferred to the broader
# HarvestStat Asia paper; ICRISAT appears in the main paper only as the
# validation benchmark in its own §.
#
# ## What this notebook covers
# 1. Setup
# 2. Snapshot at a glance — overview counts
# 3. Crops and seasons — per-crop coverage table + top-20 bar
# 4. Temporal coverage — districts reporting per year
# 5. Spatial coverage — choropleths of crop count + district-years
# 6. Seasonal structure — crop × season heatmap
# 7. Boundary-change context — lineage event counts + stable group sizes
# 8. Data nuances — late reporters, NaN fractions, asymmetries
#
# All counts surface from code output (never hardcoded in markdown), so the
# narrative cannot silently drift if the underlying data changes.
#

# %% [markdown]
# ## 1. Setup

# %%
from __future__ import annotations

import json
import sys
from pathlib import Path


import os

# ensure_proj() MUST run before geopandas is imported: pyproj resolves its
# database at import time, so configuring PROJ afterwards is too late and fails
# with "Invalid projection: EPSG:4326".
# Find the repo without depending on the working directory. `__file__` exists
# when this file runs as a script; a notebook cell has none, so fall back to the
# cwd and walk up until the marker is found. That makes this work run as
# `python figures/fig02_data_summary.py` from the repo root, as a notebook executed in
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
from _window import RELEASE_END
ensure_proj()

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# stablebound is an installed dependency (see environment.yml); it used to be
# imported from a sibling source checkout, which no deposit user has.
import stablebound as sb

# Style (font, sizes, colours, widths) is set once by this import; crop names
# for axis labels come from _crops.
import _plot_config as pc
from _crops import display as crop_label

# Inputs from THIS pipeline (stages 05 and 06).
PREP_DIR   = SBI / 'out' / '05_model_inputs'
STABLE_OUT = SBI / 'out' / '06_stabilized'

# The modern-boundary product. This pipeline does not build it and the
# manuscript has no modern-boundary content (the only substantive
# passage, is commented out), so cells depending on it are skipped.
MODERN_OUT = None

# The modern geometry ships in the repo (pipeline/_paths.py _IN_REPO), so this
# figure needs NO data root and NO environment variable -- clone and run.
MODERN_SHP = Path(os.environ.get('SBI_MODERN_SHP', repo_path('modern_shapefile')))

OUT_DIR = SBI / 'out' / 'figures' / 'fig02_data_summary'
OUT_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## Parameters you may want to change
#
# Two of this notebook's panels are in the paper: `fig04_temporal_coverage`
# (DistrictReporting) and `fig03b_top_crops_seasons` (SeasonalBreakdown). The
# rest are diagnostics. Style (font, sizes, colours, widths) comes from
# `figures/_plot_config.py`; nothing here sets rcParams. Lines elsewhere meant to
# be edited by hand carry an `# EDIT:` tag.

# %%
TOP_N = 20                 # crops in the ranked bars / stacked seasons (SeasonalBreakdown)   # EDIT
TOP_N_COVERAGE = 7         # crops drawn in DistrictReporting besides "any crop"              # EDIT
# The two paper panels are placed at 12 cm in the manuscript.
FIG_W = pc.W_MID
COVERAGE_H = pc.W_MID * 0.6                                                                    # EDIT
SEASONS_H = pc.W_MID * 0.95                                                                    # EDIT
COVERAGE_LEGEND_LOC = 'lower right'   # the zero-based axis leaves this corner empty          # EDIT
SEASONS_LEGEND_LOC = 'lower right'                                                             # EDIT
SEASON_ORDER = ['Kharif', 'Rabi', 'Summer', 'Autumn', 'Winter', 'Whole Year', 'Total Year']
season_palette = pc.SEASON_COLORS   # one colour per season, shared with the other notebooks
EVENT_ORDER = ['Split', 'Merge', 'Redistribute', 'NameChange', 'Coarse']          # fig07a (diagnostic)
EVENT_COLORS = {'Split': '#1b9e77', 'Merge': '#d95f02', 'Redistribute': '#7570b3',
                'NameChange': '#e7298a', 'Coarse': '#999999'}
# --- Lines: one entry per drawn series. show=False hides it; edit the fields to
#     restyle. TOP_N / TOP_N_COVERAGE / SEASON_ORDER decide WHICH crops and seasons
#     are drawn (TOP_N also feeds the CSV/TeX tables); these decide HOW.
#     Later, in any cell:  LINES['any_crop'].show = False
LINES = {
    'any_crop': pc.Line('Any crop', color=pc.C_OURS, lw=pc.LINE_OURS + 0.4),   # DistrictReporting
    'crop':     pc.Line(None, lw=pc.LINE_REF),                  # DistrictReporting: one per crop, colour from pc.CROP_COLORS
    'season':   pc.Line(None, extra={'height': 0.75}),          # SeasonalBreakdown: one bar per season, colour from season_palette
    'event':    pc.Line(None, extra={'width': 0.7}),            # fig07a: one bar per event type, colour from EVENT_COLORS
}
pc.lines_table(LINES)


def style_ax(ax, title=None):
    ax.set_aspect('equal')
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_facecolor('#fafafa')
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title)


print('repo:', SBI)
print('inputs:', PREP_DIR)
print('outputs:', OUT_DIR.resolve())


# %% [markdown]
# ### Load the primary inputs
#
# `stats_long.csv` is the prepared DESAGRI long-form input. `India_modern_with_ids.geojson`
# gives the modern shapefile with canonical `unit_id` values already attached.
# The bundled `Lineage("IN")` provides the relationship table, baseline, and
# name-change log.
#

# %%
stats_full = pd.read_csv(PREP_DIR / 'crop_stats_long.csv')

# DESAGRI's 2023 release is partial — only 14 of 53 crops have been
# published as of the Feb 2025 extract, with a transition to new pulse-naming
# conventions. We restrict the paper analysis to the complete and
# trustworthy window 1997-2022 and stash the 2023 rows to ../_archive/.
# See notebooks/_archive/README.md for the full rationale.
ARCHIVE_DIR = OUT_DIR / '_archive'   # was a write into the notebook's cwd
ARCHIVE_DIR.mkdir(exist_ok=True)
stash_2023 = ARCHIVE_DIR / 'stats_long_partial_2023.csv'

# Everything after RELEASE_END (2022) is internal to stage 05 and not released;
# see pipeline/_window.py.
excluded = stats_full[stats_full['year'] > RELEASE_END]
if not stash_2023.exists():
    excluded.to_csv(stash_2023, index=False)
    print(f'archived {len(excluded):,} post-{RELEASE_END} rows -> {stash_2023}')
else:
    print(f'stash already present at {stash_2023} ({len(excluded):,} rows; not overwritten)')

stats = stats_full[stats_full['year'] <= RELEASE_END].copy()
print(f'analysis window: {stats["year"].min()}-{stats["year"].max()}  '
      f'({len(stats):,} rows; {len(excluded):,} rows after {RELEASE_END} excluded)')

modern_gdf = gpd.read_file(MODERN_SHP)
lin = sb.Lineage('IN')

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


# %%
#Need to merge
# - arhartur and tur
# - moonggreen_gram and moong
# - lentil and masoor?
# - how to treat the moong/urad/khesari/gram and peas_beans_other_pulses?
stats['crop'].unique()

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

# LaTeX top-20 table (for \input{} in the paper).
# Escape underscores in crop names so the raw DESAGRI tokens
# (e.g. rapeseed_mustard, castor_seed) render correctly outside math mode.
top20 = crops_df.head(TOP_N).copy()
top20['crop'] = top20['crop'].map(crop_label)
top20.columns = [
    'Crop', 'Districts (area)', 'Districts (prod.)',
    'First yr', 'Last yr', 'District-yrs (area)', 'District-yrs (prod.)',
    'Dominant season', 'n seasons',
]
_yr_lo, _yr_hi = int(stats['year'].min()), int(stats['year'].max())
top20.to_latex(
    OUT_DIR / 'crops_summary_top.tex',
    index=False,
    column_format='lrrrrrrrr',
    caption=(
        f'Top-20 India crops by area district-years observed in the DESAGRI '
        f'long-form input ({_yr_lo}--{_yr_hi}). District-years count distinct '
        f'(district, year) pairs with a non-null area or production '
        f'observation. The dominant-season column is the most-used '
        f'seasonal tag; many crops report under more than one '
        f'(see the n-seasons column).'
    ),
    label='tab:india-crops-top20',
    escape=False,
)

print(f"All crops written to {OUT_DIR / 'crops_summary.csv'}")
print(f"LaTeX top-20 written to {OUT_DIR / 'crops_summary_top.tex'}")
crops_df.head(TOP_N)


# %%
# Fig 03 (diagnostic, not in the paper): top crops by district-years (area).
fig, ax = plt.subplots(figsize=(FIG_W, FIG_W * 1.0), layout='constrained')
top = crops_df.head(TOP_N)[::-1]
ax.barh(top['crop'].map(crop_label), top['district_years_area'], color=pc.C_REF)   # raw-draw: legend-free diagnostic
ax.set_xlabel('District-years observed (area)')
yr_lo, yr_hi = int(stats['year'].min()), int(stats['year'].max())
ax.set_title(f'Top-{TOP_N} crops by district-year coverage ({yr_lo}\u2013{yr_hi})', loc='left')
pc.save_figure(fig, 'fig03_top_crops', fig_dir=OUT_DIR)
plt.show()


# %%
# Fig 03b -- PAPER (SeasonalBreakdown): seasonal composition of the top crops.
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
pc.save_figure(fig, 'fig03b_top_crops_seasons', fig_dir=OUT_DIR, lines=LINES)   # + paper copy SeasonalBreakdown.*
plt.show()


# %% [markdown]
# ## 4. Temporal coverage
#
# How many districts report each year over the 1997-2022 window.
#

# %%
# Fig 04 -- PAPER (DistrictReporting): districts reporting per year, any crop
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
pc.save_figure(fig, 'fig04_temporal_coverage', fig_dir=OUT_DIR, lines=LINES)   # + paper copy DistrictReporting.*
plt.show()

# Print the tail so any drop-off is visible without hardcoding numbers
print('\nDistinct districts reporting, last 5 years:')
print(per_year_any.tail(5).to_string())


# %% [markdown]
# ## 5. Spatial coverage
#
# Two choropleths over the modern shapefile (2025):
# (a) number of distinct crops ever reported by each district;
# (b) total district-years observed (sum over crops and years where area_ha is
# present).
#

# %%
# Build per-district aggregates indexed by unit_id
non_null = stats[stats['value'].notna()].copy()
per_district = non_null.groupby('unit_id').agg(
    n_crops=('crop', 'nunique'),
    n_district_years=('year', 'count'),
).reset_index()

# Join onto modern shapefile
# left join, so a district with NO statistics still gets a polygon and is drawn
# as zero rather than vanishing from the map -- absence of data is the thing the
# map is partly about.
districts_with_counts = modern_gdf.merge(per_district, on='unit_id', how='left')
districts_with_counts['n_crops'] = (
    districts_with_counts['n_crops'].fillna(0).astype(int))
districts_with_counts['n_district_years'] = (
    districts_with_counts['n_district_years'].fillna(0).astype(int))

fig, axes = plt.subplots(1, 2, figsize=(pc.W_FULL, pc.W_FULL * 0.55), layout='constrained')
districts_with_counts.plot(
    column='n_crops', ax=axes[0], cmap='viridis', legend=True,
    legend_kwds={'shrink': 0.6, 'label': 'Crops reported'},
    missing_kwds={'color': 'lightgrey', 'label': 'No data'})
style_ax(axes[0], title='(a) Distinct crops ever reported per district')
districts_with_counts.plot(
    column='n_district_years', ax=axes[1], cmap='viridis', legend=True,
    legend_kwds={'shrink': 0.6, 'label': 'District-years (rows)'},
    missing_kwds={'color': 'lightgrey'})
style_ax(axes[1], title='(b) Total reporting rows per district')
pc.save_figure(fig, 'fig05_spatial_coverage', fig_dir=OUT_DIR)   # diagnostic
plt.show()

# A few aggregate stats useful for paper prose (printed, not hardcoded)
n_covered = (districts_with_counts['n_crops'] > 0).sum()
n_uncovered = (districts_with_counts['n_crops'] == 0).sum()
n_districts = len(districts_with_counts)
print(f"Modern districts with >=1 reported crop: {n_covered}/{n_districts}")
print(f"Modern districts with 0 reports:        {n_uncovered}/{n_districts}")
# Median AND mean: they diverge here, and the gap is the point -- a few districts
# report far more crops than typical.
print(f"Median crops per district: {int(districts_with_counts['n_crops'].median())}")
print(f"Mean crops per district:   {districts_with_counts['n_crops'].mean():.1f}")


# %% [markdown]
# ## 6. Seasonal structure
#
# A heatmap of crop × season. Some crops report exclusively under a single
# seasonal tag (e.g. *wheat* → Rabi); others span multiple tags either
# because they have separate sowings (rice's Kharif vs. Rabi) or because
# upstream sources varied their convention across districts and years.
#

# %%
crop_by_season = (
    non_null
    .groupby(['crop', 'season']).size()
    .unstack(fill_value=0)
)
# Rows: most-reported crops at the top, so the eye lands on the bulk of the record.
crop_by_season = crop_by_season.loc[
    crop_by_season.sum(axis=1).sort_values(ascending=False).index]
# Columns in agricultural order (SEASON_ORDER, parameters cell) rather than
# alphabetical, then anything unexpected appended rather than dropped -- a new
# season label should be visible, not silently discarded.
crop_by_season = crop_by_season[
    [s for s in SEASON_ORDER if s in crop_by_season.columns]
    + [s for s in crop_by_season.columns if s not in SEASON_ORDER]]

fig, ax = plt.subplots(figsize=(pc.W_MID, pc.W_MID * 1.9), layout='constrained')
# log1p, not the raw count: reporting spans several orders of magnitude, and on a
# linear scale every crop but rice and wheat would render as the same dark cell.
# log1p rather than log because many cells are legitimately zero.
heatmap = ax.imshow(np.log1p(crop_by_season.values), aspect='auto', cmap='viridis')
ax.set_xticks(range(crop_by_season.shape[1]))
ax.set_xticklabels(crop_by_season.columns, rotation=30, ha='right')
ax.set_yticks(range(crop_by_season.shape[0]))
ax.set_yticklabels([crop_label(c) for c in crop_by_season.index])
cbar = fig.colorbar(heatmap, ax=ax, shrink=0.5)
cbar.set_label('log(1 + rows)')
ax.set_title('Crop \u00d7 season reporting density', loc='left')
pc.save_figure(fig, 'fig06_crop_season_heatmap', fig_dir=OUT_DIR)   # diagnostic
plt.show()

# Surface: crops that use multiple season tags
multi_season = (crop_by_season > 0).sum(axis=1)
print(f"\nCrops using >1 seasonal tag: {(multi_season > 1).sum()} / {len(multi_season)}")
print('\nExamples (top by row count):')
print(crop_by_season.loc[multi_season > 1].head(8))


# %% [markdown]
# ## 7. Boundary-change context
#
# The DESAGRI data lives on top of a moving administrative target. The
# relationship table records every event that reshapes ADM2 between 1991 and
# 2025. Histogram below counts events by type per decade; the second figure
# shows the stable-group cardinality distribution (how many ADM2 ids fold
# into each stable polygon at the 1997 target year).
#

# %%
ev = lin.lineage.events.copy()
ev['decade'] = (ev['event_year'] // 10) * 10
type_counts = ev.groupby('event_type').size().to_dict()
print('Lineage event totals by type:', type_counts)
print(f"Total events: {len(ev)}  ({ev['event_year'].min()}-{ev['event_year'].max()})")

# Decade × type stacked bar
decade_ct = ev.groupby(['decade', 'event_type']).size().unstack(fill_value=0)
decade_ct = decade_ct[[c for c in EVENT_ORDER if c in decade_ct.columns]]   # EVENT_ORDER / EVENT_COLORS: parameters cell

fig, ax = plt.subplots(figsize=(pc.W_MID, pc.W_MID * 0.62), layout='constrained')
left = np.zeros(len(decade_ct))
for col in decade_ct.columns:
    LINES['event'].bar(ax, decade_ct.index.astype(str), decade_ct[col], bottom=left,
                       label=col, color=EVENT_COLORS[col])
    left += decade_ct[col].values
ax.set_xlabel('Decade (starting)')
ax.set_ylabel('Lineage events recorded')
ax.set_title('India ADM2 boundary events by decade and type', loc='left')
ax.legend()
pc.save_figure(fig, 'fig07a_events_by_decade', fig_dir=OUT_DIR, lines=LINES)   # diagnostic
plt.show()


# %%
# Stable group cardinality histogram (constituent ADM2s per stable polygon)
stable_1997 = gpd.read_file(STABLE_OUT / 'stable_1997.geojson')
print(f"stable_1997: {len(stable_1997)} polygons, columns: {list(stable_1997.columns)}")

# `source_ids` is a comma-joined list of constituent unit_ids per stable polygon
def n_consts(x):
    if pd.isna(x):
        return 1
    return len([s for s in str(x).split(',') if s.strip()])

stable_1997['n_constituents'] = stable_1997['source_ids'].apply(n_consts)

# Bucket
bins = [0.5, 1.5, 2.5, 5.5, 10.5, np.inf]
labels = ['1', '2', '3-5', '6-10', '11+']
stable_1997['bucket'] = pd.cut(stable_1997['n_constituents'], bins=bins, labels=labels)
bucket_counts = stable_1997['bucket'].value_counts().reindex(labels, fill_value=0)

fig, ax = plt.subplots(figsize=(pc.W_MID, pc.W_MID * 0.62), layout='constrained')
ax.bar(bucket_counts.index.astype(str), bucket_counts.values, color=pc.C_REF)   # raw-draw: legend-free diagnostic
ax.set_xlabel('ADM2 constituents per stable polygon')
ax.set_ylabel('Number of stable polygons')
ax.set_title(f'Stable-group cardinality (base year 1997, {len(stable_1997)} polygons)', loc='left')
pc.save_figure(fig, 'fig07b_stable_cardinality', fig_dir=OUT_DIR)   # diagnostic
plt.show()

print(f"\nMedian constituents per stable polygon: {int(stable_1997['n_constituents'].median())}")
print(f"Max constituents:    {int(stable_1997['n_constituents'].max())}")
print(f"Singletons (1:1 with ADM2): {(stable_1997['n_constituents'] == 1).sum()}/{len(stable_1997)}")


# %% [markdown]
# ## 8. Known data nuances
#
# Surface the artefacts that a downstream user needs to know about *before*
# running anything on top of this dataset.
#
# In addition to the items quantified below, two upstream-DESAGRI artefacts
# are folded into the analysis-window choice (1997-2022):
#
# - **2023 is a partial release.** Only 14 of the 53 crops have been
#   published as of the Feb 2025 extract, with the row count dropping from
#   ~35k (2022) to ~18k (2023). The 2023 rows are archived at
#   `notebooks/_archive/stats_long_partial_2023.csv` for future re-inclusion.
# - **Pulse-naming convention change.** Starting in 2021, DESAGRI began
#   publishing the new pulse tokens `moong`, `tur`, and `lentil` alongside
#   the legacy compound names `moonggreen_gram`, `arhartur`, and `masoor`.
#   Within the 2021-2022 overlap window the new names appear in only a
#   small fraction of reporting units, so the legacy tokens are treated as
#   canonical here.
#

# %%
# SKIPPED: this cell reads the modern-boundary product (late_reporting.csv,
# stats_modern.csv), which this pipeline does not build. See the config cell.
# It produces no figure -- it is a data-nuances summary. Re-enable by porting
# stablebound/regression/india/run_modern.py and setting MODERN_OUT.
if MODERN_OUT is not None:
    nuances = {}

    # (a) Late reporters — units reporting after their lineage end
    # Restrict to the analysis window (1997-2022) to match the rest of the section.
    late = pd.read_csv(MODERN_OUT / 'late_reporting.csv')
    late = late[late['year'] <= 2022]
    nuances['late_reporters_n_units']  = int(late['unit_id'].nunique())
    nuances['late_reporters_n_rows']   = int(len(late))
    nuances['late_reporters_year_min'] = int(late['year'].min())
    nuances['late_reporters_year_max'] = int(late['year'].max())

    # (b) NaN-fraction cells in the modern aggregation (data went in but its
    #     event-fraction had a NaN somewhere along the cascade)
    modern_stats = pd.read_csv(
        MODERN_OUT / 'stats_modern.csv',
        usecols=['year', 'has_nan_fraction'],
    )
    modern_stats = modern_stats[modern_stats['year'] <= 2022]
    nuances['modern_rows_total']           = int(len(modern_stats))
    nuances['modern_rows_has_nan_fraction']= int(modern_stats['has_nan_fraction'].sum())

    # (c) Area-without-production / production-without-area asymmetry
    ay = (stats[(stats['metric'] == 'area_ha') & stats['value'].notna()]
          [['unit_id', 'year', 'crop', 'season']])
    py = (stats[(stats['metric'] == 'production_mt') & stats['value'].notna()]
          [['unit_id', 'year', 'crop', 'season']])
    ay_key = set(map(tuple, ay.itertuples(index=False)))
    py_key = set(map(tuple, py.itertuples(index=False)))
    nuances['cells_area_without_prod'] = len(ay_key - py_key)
    nuances['cells_prod_without_area'] = len(py_key - ay_key)
    nuances['cells_both']              = len(ay_key & py_key)

    # (d) Unmatched modern features (modern shapefile features the lineage
    #     can't connect back to anything)
    unmatched_path = STABLE_OUT / 'unmatched_features.geojson'
    if unmatched_path.exists():
        try:
            un = gpd.read_file(unmatched_path)
            nuances['unmatched_modern_features'] = int(len(un))
        except Exception:
            nuances['unmatched_modern_features'] = 'unreadable'
    else:
        nuances['unmatched_modern_features'] = 0

    # (e) Pre-stable-window rows (years < 1997 should be zero in the current window)
    nuances['rows_pre_1997'] = int((stats['year'] < 1997).sum())

    # Save and display
    with open(OUT_DIR / 'nuances.json', 'w') as f:
        json.dump(nuances, f, indent=2)

    pd.Series(nuances).to_frame('value')

else:
    nuances = {}
    print('skipped: modern-boundary product not built')


# %%
# SKIPPED with cell 22: derives from `late`, which comes from the
# modern-boundary product this pipeline does not build.
if MODERN_OUT is not None:
    # Late reporters: which units, how many crops affected, year span
    late_by_unit = (
        late.groupby('unit_id')
        .agg(years=('year', lambda s: f"{int(s.min())}-{int(s.max())}"),
             n_crops=('variable', lambda s: s.str.replace('_area_ha', '', regex=False)
                                              .str.replace('_production_mt', '', regex=False)
                                              .nunique()),
             n_rows=('value', 'size'))
        .sort_values('n_rows', ascending=False)
        .reset_index()
    )
    late_by_unit.to_csv(OUT_DIR / 'late_reporters.csv', index=False)
    print(f"Late-reporter unit_ids: {len(late_by_unit)}")
    late_by_unit

else:
    print('skipped: depends on the modern-boundary product')


# %% [markdown]
# ## 9. Export confirmation

# %%
for p in sorted(OUT_DIR.iterdir()):
    print(f"{p.name:40s}  {p.stat().st_size/1024:8.1f} KB")


# %%
# The two paper panels were copied to the manuscript's file names
# (SeasonalBreakdown.*, DistrictReporting.*) by _plot_config.save_figure when
# they were drawn; the mapping lives in _plot_config.PAPER_FIGURES.
print('paper copies:', sorted(p.name for p in pc.FIG_DIR.glob('SeasonalBreakdown.*'))
      + sorted(p.name for p in pc.FIG_DIR.glob('DistrictReporting.*')))

