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
# # Extend ICRISAT to 2021 via area-weighted apportionment
#
# The ICRISAT *Apportioned* district dataset is harmonized on **1966** district
# boundaries and runs **1966-2017**. This notebook extends it forward to **2021**
# using our DESAGRI-derived StableBound product.
#
# **Method.** Area-weight the **stable product** (the canonical paper product,
# `target_year=1997`) onto the ICRISAT 1966 district polygons, collapse to annual
# totals, recompute yields, validate against ICRISAT over the 1998-2017 overlap,
# then splice our 2018-2021 years onto ICRISAT's 1966-2017 to produce a single
# drop-in ICRISAT-style wide file.
#
# We use **pure geometric area weighting** (no crop-map dasymetric surface) — the
# same areal-interpolation method ICRISAT used to build the Apportioned product,
# so the extension is methodologically consistent with the series it joins.
#
# **Years.** ICRISAT labels each record by its *agricultural* year (July-June,
# named for the first calendar year); our product labels by *harvest* year.
# Rabi and Summer harvests fall in the second calendar year of their
# agricultural year, so those rows are moved back one year before any
# comparison or splice (`to_agricultural_year`). Without that step every
# Rabi crop sat one year behind ICRISAT (found 2026-09-04). The last
# agricultural year we can complete is 2021 (Kharif 2021 + Rabi/Summer
# harvested in 2022); 2022-23 would need the 2023 Rabi harvest, which the
# release does not carry.
#
# **Source choice.** The stable product handles the past decade's
# redistributions in a principled way (guaranteed additive sums, no allocation
# model). The **modern** product and the **naive** reported series are run
# through the identical pipeline as robustness comparison lines.
#
# **Splice decision is deferred.** We build the *unspliced* apportioned product
# plus full validation first; the calibration/splice step is parameterized
# (`SPLICE_MODE`) and defaults to a raw splice. ICRISAT 2017 may be preliminary,
# so seam consistency is anchored on **2016**.
#
# ## Sections
#
# Released outputs come from sections **11** (the two paper figures),
# **12** (`metrics_by_crop.csv`, quoted in the paper's national comparison) and
# **16** (the extension file in the Zenodo deposit). Sections 13 and 14 are
# diagnostics. Everything a user is likely to change sits in the
# **Parameters** cell right after the imports; lines elsewhere that are meant
# to be edited by hand carry an `# EDIT:` tag.
#
# 1. Setup & constants
# 2. Crop / season / unit mappings
# 3. Load the stable product (geometry + stats)
# 4. Area-weight overlay → ICRISAT districts
# 5. Load ICRISAT stats + boundaries
# 6. Apportion extensive variables (area, production)
# 7. Annual collapse + sorghum Kharif/Rabi split
# 8. Recompute yield + convert to ICRISAT units
# 9. Assemble the apportioned long product
# 10. Modern + naive comparison lines (same pipeline)
# 11. Validation — national & per-crop timeseries
# 12. Validation — per-district scatter & metrics
# 13. Discrepancy maps
# 14. Seam consistency (2016 vs 2017)
# 15. Calibration / splice (parameterized)
# 16. Build the final wide ICRISAT-style file
# 17. Export confirmation
#

# %% [markdown]
# ## 1. Setup & constants

# %%
# %matplotlib inline
import os
import sys
import re
import json
from pathlib import Path

# ensure_proj() MUST run before geopandas is imported: pyproj resolves its
# database at import time, so setting PROJ_DATA afterwards is too late and
# fails with "Invalid projection: EPSG:4326".
# Find the repo without depending on the working directory. `__file__` exists
# when this file runs as a script; a notebook cell has none, so fall back to the
# cwd and walk up until the marker is found. That makes this work run as
# `python figures/fig06_icrisat_comparison.py` from the repo root, as a notebook executed in
# place, or from any other directory.
try:
    _START = Path(__file__).resolve().parent
except NameError:                                  # notebook: no __file__
    _START = Path.cwd().resolve()
REPO = next(p for p in (_START, *_START.parents)
                  if (p / "pipeline" / "_paths.py").exists())
sys.path.insert(0, str(REPO / 'pipeline'))
sys.path.insert(0, str(REPO / 'figures'))
from _paths import ensure_proj, path_for, require, resolve_root
from _window import PUB_END, PUB_START
ensure_proj()

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt

# Imported explicitly rather than relying on IPython injecting it. Inside a
# notebook `display` is a builtin; run as `python figures/fig06_...py` it is not,
# and the script died with NameError partway through. Same import
# analysis/breakpoint_attribution.py already uses.
from IPython.display import display

# Style (font, sizes, colours, widths) is set ONCE by this import; nothing in
# this notebook calls rcParams. Crop names and panel order come from _crops.
import _plot_config as pc
from _crops import comparison_grid_order, display as crop_label

# stablebound is an installed dependency (see environment.yml). It used to be
# put on sys.path from a sibling source checkout, which no deposit user has.
_ROOT0, _LAYOUT0 = resolve_root(os.environ.get('SBI_DATA_ROOT'))

# %% [markdown]
# ## Parameters you may want to change
#
# Every knob in this notebook, in one place. Each says what it does and what
# else moves when it changes. Style (font, sizes, colours, widths) is NOT set
# here: it comes from `figures/_plot_config.py`, shared by every figure.

# %%
# --- Which comparison products to build and score ------------------------------
# 'stable' (this pipeline's product, stage 06) is always built. Adding a source
# here BUILDS it on ICRISAT's frame (section 10) and scores it against ICRISAT
# (section 12, metrics_by_crop.csv); whether a built source is DRAWN in the
# national grids is LINES['naive'].show / LINES['modern'].show below.
#   'naive'   the raw reported series with no harmonisation (stage 05): the
#             name-matching contrast, drawn red.
#   'modern'  needs a modern-boundary product this pipeline does not build (port
#             stablebound/experimental/regression/india/run_modern.py and point
#             MODERN_STATS at its output).
OVERLAY_SOURCES = ['stable']                                  # EDIT: add 'naive' to build it

# --- Years ---------------------------------------------------------------------
# Agricultural years (ICRISAT's convention; see the Years note above). PUB_START
# and PUB_END come from pipeline/_window.py so nothing here can drift from the
# rest of the product.
ICRISAT_MAX = 2017          # last ICRISAT year; ICRISAT history <= this is kept untouched
ANCHOR_YEAR = 2016          # seam/calibration anchor: 2017 may be preliminary   # EDIT
# The last agricultural year we can complete is PUB_END - 1 (agricultural year
# 2021 = Kharif 2021 + the Rabi/Summer harvests of 2022). 2022-23 would need the
# 2023 Rabi harvest, which the release excludes.
EXT_MIN, EXT_MAX = ICRISAT_MAX + 1, PUB_END - 1   # the agricultural years we apportion and splice on
OVERLAP = (PUB_START, ICRISAT_MAX)                # validation window: both records exist here
STABLE_MIN = PUB_START                            # first year drawn

# --- Splice (section 15) -------------------------------------------------------
# 'raw' appends our years as they are. 'calibrated' multiplies them by a per-crop
# factor learned at CALIB_ANCHOR so the seam has no level jump. Decide only after
# reading sections 11-14; the released product is 'raw'.
SPLICE_MODE = 'raw'             # 'raw' | 'calibrated'                       # EDIT
CALIB_ANCHOR = ANCHOR_YEAR      # year at which ours is matched to ICRISAT
CALIB_LEVEL = 'crop_national'   # 'crop_national' | 'crop_district'

# --- The two paper figures (section 11) ----------------------------------------
# Both grids are drawn by plot_national_grid(); the FAOSTAT grids of
# analysis/national_comparison.py use the same helper and the same crop order,
# so a crop sits in the same panel in every comparison figure.
GRID_NCOL = 4                   # panels per row; 5 rows for 19 crops             # EDIT
GRID_WIDTH = pc.W_FULL          # placed at full text width (17 cm) in the paper
GRID_PANEL_H = 1.15             # inches per row of panels                        # EDIT
SCALE_BAR = dict(frac=0.10, loc='right strip')  # placement of the "10%" bar (frac of OUR national mean): in an empty strip right of the data   # EDIT
STRIP_YEARS = 4                 # the empty years added right of the data for the bar                    # EDIT
LEGEND_LOC = 'outside upper center'   # one legend for the whole grid, above the panels   # EDIT
ICR_SCALED = {'sugarcane': 10}  # crops that get an extra 'ICRISAT xN' line: ICRISAT reports sugarcane as gur (jaggery)
# --- The district-level agreement statistic (section 12) -----------------------
DISTRICT_MIN_CHANGES = 8        # a district scores only with at least this many consecutive-year changes
DISTRICT_AREA_FLOOR_HA = 1_000  # both records' area at or above this (ICRISAT carries 10 ha resolution)
LOW_COVERAGE = 0.98             # a stable polygon below this overlap share is "low coverage" (sensitivity column)
# --- Lines: one entry per drawn series. show=False hides it in every panel of
#     both grids; edit the fields to restyle. The legend follows this order.
#     Later, in any cell:  LINES['frame'].show = False
LINES = {
    'ours':    pc.Line('this record (all India)', color=pc.C_OURS, lw=pc.LINE_OURS, zorder=5),
    'excluded': pc.Line('left out of the statistics (suspected defect)', color=pc.C_OURS, marker='o',
                        ms=pc.MARKER_REF, lw=0, zorder=6, extra={'markerfacecolor': 'white', 'markeredgewidth': 0.8}),
    'frame':   pc.Line("this record on ICRISAT's districts", color=pc.C_OURS, ls=(0, (3, 2)), lw=pc.LINE_FRAME, zorder=4),
    'icrisat': pc.Line('ICRISAT', color=pc.C_REF, marker='o', ms=pc.MARKER_REF, lw=pc.LINE_REF, zorder=3),
    'icr_x':   pc.Line('ICRISAT \u00d7N', color=pc.C_REF, ls='--', lw=pc.LINE_REF, alpha=0.5, zorder=2),   # ICR_SCALED crops; the label gets the factor
    'naive':   pc.Line('name-matched', color=pc.C_NAIVE, lw=pc.LINE_NAIVE, zorder=4),          # drawn only if built (OVERLAY_SOURCES)
    'modern':  pc.Line('modern product', color=pc.CROP_COLORS[1], lw=pc.LINE_NAIVE, zorder=4),  # drawn only if built (OVERLAY_SOURCES)
    'seam':    pc.Line(None, color=pc.C_SEAM, ls=':', lw=pc.LINE_GUIDE, zorder=1),             # where ICRISAT ends and our extension begins
    'scale':   pc.Line(None, color=pc.C_SEAM),                                                  # the 10% bar; frac/loc in SCALE_BAR
    'unity':   pc.Line(None, color=pc.C_SEAM, ls='--', lw=pc.LINE_GUIDE),                       # section 12 scatter: the 1:1 line
}
pc.lines_table(LINES)
SHOW_NODATA_HATCH = True        # section 13 map: hatch ICRISAT districts with no data (a map layer, not a Line)

# --- Diagnostics (sections 12-13, not in the paper) ----------------------------
FOCUS_CROPS = ['rice', 'wheat', 'jowar', 'maize', 'sugarcane', 'groundnut']   # scatter panels   # EDIT
MAP_CROPS = ['rice', 'wheat', 'jowar']                                         # discrepancy maps # EDIT
MAP_BIN_EDGES = [-np.inf, -0.5, -0.1, 0.1, 0.5, np.inf]                        # (ours-ICRISAT)/ICRISAT classes
MAP_BIN_LABELS = ['< -50% (ours low)', '-50 to -10%', '-10 to +10% (agreement)',
                  '+10 to +50%', '> +50% (ours high)']
MAP_BIN_COLORS = ['#2c7bb6', '#abd9e9', '#ffffbf', '#fdae61', '#d7191c']     # ColorBrewer RdYlBu, colour-blind safe

# --- Geometry ------------------------------------------------------------------
# Every .area call happens after reprojecting to this equal-area CRS; areas in
# lat/lon degrees are meaningless.
EAA_CRS = 'ESRI:102028'         # India Lambert Azimuthal Equal Area

# %% [markdown]
# ### Inputs and outputs (resolved through pipeline/_paths.py; nothing to edit)

# %%
# --- StableBound products, from THIS pipeline ---------------------------------
STABLE_GEOJSON = REPO / 'out' / '06_stabilized' / 'stable_1997.geojson'
STABLE_STATS   = REPO / 'out' / '06_stabilized' / 'stats_aggregated.csv'
REMAP_JSON     = REPO / 'out' / '06_stabilized' / 'remap.json'
DEFECT_CELLS   = REPO / 'out' / '06_stabilized' / 'suspected_defect_cells.csv'   # stage 06b's flags, keyed as STABLE_STATS is
NAIVE_STATS    = REPO / 'out' / '05_model_inputs' / 'crop_stats_long.csv'
MODERN_STATS   = None        # see OVERLAY_SOURCES above

# Borrowed modern geometry -- on the final-pass removal list, shared with
# stages 06 and 08.
MODERN_GEOJSON = Path(os.environ.get(
    'SBI_MODERN_SHP', path_for('modern_shapefile', _ROOT0, _LAYOUT0)))

# --- ICRISAT inputs -------------------------------------------------
# Resolved through _paths like every other input, so this runs from the Zenodo
# deposit as well as from the working tree. These two were the last absolute
# literals in the repo.
ICRISAT_CSV = require('icrisat_stats', _ROOT0, _LAYOUT0, what='ICRISAT apportioned statistics')
ICRISAT_SHP = require('icrisat_shapefile', _ROOT0, _LAYOUT0, what='ICRISAT boundary match')

OUT_DIR = REPO / 'out' / 'figures' / 'fig06_icrisat'
OUT_DIR.mkdir(parents=True, exist_ok=True)

pd.set_option('display.max_columns', 40)
pd.set_option('display.float_format', lambda v: f'{v:,.3f}')

print('Setup OK.')
print(f'  body font: {Path(pc.resolved_font()).name}')
print(f'  overlap (validation): {OVERLAP[0]}-{OVERLAP[1]}')
print(f'  extension years:      {EXT_MIN}-{EXT_MAX}')
print(f'  seam anchor:          {ANCHOR_YEAR}')


# %% [markdown]
# ## 2. Crop / season / unit mappings
#
# `CROP_MAPPING` (our snake_case crop → ICRISAT column prefix) is the 19-crop
# dict from `india_icrisat_comparison.ipynb`. ICRISAT carries **potato and onion
# as area-only** (no production/yield columns), so we never emit those.
#
# ICRISAT's only seasonal crop is sorghum (jowar): it publishes `KHARIF SORGHUM`,
# `RABI SORGHUM`, and an aggregate `SORGHUM`. Our jowar has Kharif/Rabi rows plus
# some Summer/Autumn/Whole-Year rows; the aggregate `SORGHUM` therefore uses the
# full annual collapse (so those extra-season rows are captured), which means
# `SORGHUM >= KHARIF SORGHUM + RABI SORGHUM` by construction.
#

# %%
# Our snake_case crop name -> ICRISAT wide-column PREFIX. 19 crops total.
# jowar -> 'SORGHUM' here is the ANNUAL-total target; jowar additionally feeds
# the seasonal KHARIF/RABI SORGHUM targets in section 7 (see special case below).
CROP_MAPPING = {
    'rice':              'RICE',
    'wheat':             'WHEAT',
    'jowar':             'SORGHUM',
    'bajra':             'PEARL MILLET',
    'maize':             'MAIZE',
    'ragi':              'FINGER MILLET',
    'barley':            'BARLEY',
    'arhartur':          'PIGEONPEA',
    'groundnut':         'GROUNDNUT',
    'sesamum':           'SESAMUM',
    'rapeseed_mustard':  'RAPESEED AND MUSTARD',
    'safflower':         'SAFFLOWER',
    'castor_seed':       'CASTOR',
    'linseed':           'LINSEED',
    'soyabean':          'SOYABEAN',
    'sugarcane':         'SUGARCANE',
    'cottonlint':        'COTTON',
    'potato':            'POTATOES',
    'onion':             'ONION',
}
AREA_ONLY_CROPS = {'potato', 'onion'}      # ICRISAT carries these as AREA only (no prod/yield cols) -> emit area only
SORGHUM_CROP = 'jowar'                      # the one seasonal crop: split into KHARIF/RABI/SORGHUM-total

# Season buckets driving the seasonal->annual collapse (section's collapse_annual).
# SEASONAL seasons are summed to the annual total; ANNUAL-tagged seasons are the
# fallback used only where the seasonal sum is missing.
SEASONAL = {'Kharif', 'Rabi', 'Summer', 'Autumn', 'Winter'}
ANNUAL   = {'Whole Year', 'Annual', 'Total Year'}

# Our `year` is the HARVEST year (pipeline/_standardize.py, since 2026-08-27);
# ICRISAT's `Year` is the AGRICULTURAL year (July-June, named for its first
# calendar year). Rabi and Summer harvests fall in the second calendar year of
# their agricultural year, so they move back one year before anything is
# compared or spliced. Kharif, Autumn, Winter and Whole Year already coincide.
# Same rule as analysis/national_comparison.py (SECOND_YEAR_SEASONS).
HARVEST_TO_AG_OFFSET = {'Rabi': -1, 'Summer': -1}


def to_agricultural_year(df):
    '''Relabel `year` from harvest year to ICRISAT's agricultural year, by season.'''
    shift = df['season'].map(HARVEST_TO_AG_OFFSET).fillna(0).astype(int)
    return df.assign(year=df['year'].astype(int) + shift)

# Our stats `variable` strings are '<crop>_area_ha' / '<crop>_production_mt'.
# This regex splits crop from var type; anything not matching (e.g. yield, which
# we recompute rather than apportion) is dropped downstream.
VAR_RE = re.compile(r'^(?P<crop>.+)_(?P<vtype>area_ha|production_mt)$')
VTYPE_MAP = {'area_ha': 'area', 'production_mt': 'production'}

# ICRISAT wide-column suffixes + unit conversions (our units -> ICRISAT units).
# Our area is in ha and production in metric tons; ICRISAT reports both per 1000.
ICR_AREA_SUFFIX  = ' AREA (1000 ha)'        # our ha     / 1000 -> 1000 ha
ICR_PROD_SUFFIX  = ' PRODUCTION (1000 tons)'  # our t     / 1000 -> 1000 tons
ICR_YIELD_SUFFIX = ' YIELD (Kg per ha)'     # yield kg/ha is already in ICRISAT units (unchanged)
AREA_TO_ICR  = 1.0 / 1000.0                 # ha -> 1000 ha
PROD_TO_ICR  = 1.0 / 1000.0                 # metric tons -> 1000 tons

print(f'crops in mapping: {len(CROP_MAPPING)}  (area-only: {sorted(AREA_ONLY_CROPS)})')


# %% [markdown]
# ### Reusable helpers
#
# Three small functions carry the whole pipeline. They are deliberately generic
# over the source id column so the stable / modern / naive lines share code.
#

# %%
def build_overlay_weights(source_gdf, source_id_col, target_gdf, target_id_col,
                          eaa_crs=EAA_CRS, normalize='source'):
    '''Area-weighted overlay between two polygon sets.

    Returns a DataFrame [source_id_col, target_id_col, weight] where for source
    polygon S and target district I:
        normalize='source'  -> weight = area(S n I) / area(S)
        normalize='covered' -> weight = area(S n I) / sum_I area(S n I)

    Source-area normalization (default) drops the fraction of S that falls
    outside all target districts (coastal/border slivers) rather than
    re-inflating the districts it does touch — this preserves national totals
    up to the genuinely out-of-coverage area, which we report separately.
    '''
    # Reproject BOTH layers to the equal-area CRS before any .area call:
    # areas in lat/lon degrees are meaningless, so every area below is metric.
    src = source_gdf[[source_id_col, 'geometry']].to_crs(eaa_crs).copy()
    tgt = target_gdf[[target_id_col, 'geometry']].to_crs(eaa_crs).copy()
    src['_src_area'] = src.geometry.area      # area of each source feature (m^2)
    # Total area per SOURCE id, summing across any duplicate / multipart features
    # so a source split into multiple rows is added (not double-divided) below.
    src_area_by_id = src.groupby(source_id_col)['_src_area'].sum()

    # Geometric intersection of every target district with every source polygon.
    # keep_geom_type=False keeps slivers/line artifacts from collapsing the result.
    intersections = gpd.overlay(tgt[[target_id_col, 'geometry']],
                                src[[source_id_col, 'geometry']],
                                how='intersection', keep_geom_type=False)
    intersections['_inter_area'] = intersections.geometry.area   # m^2 per piece
    # Collapse to ONE row per (source, target) pair so duplicate source features
    # and multi-piece intersections are SUMMED, not multiplied.
    pair = (intersections
            .groupby([source_id_col, target_id_col], as_index=False)['_inter_area']
            .sum())

    if normalize == 'source':
        # weight(S, I) = area(S n I) / area(S). Weights for a source need NOT sum
        # to 1: the fraction of S falling outside all target districts (coastal /
        # border slivers) is simply dropped, NOT redistributed onto covered
        # districts. This preserves national totals up to the out-of-coverage area.
        pair['weight'] = pair['_inter_area'] / pair[source_id_col].map(src_area_by_id)
    elif normalize == 'covered':
        # Alternative (unused for the deliverable): renormalize so weights sum to
        # 1 over covered districts, which re-inflates covered districts to absorb
        # the uncovered fraction. Kept for experimentation only.
        denom = pair.groupby(source_id_col)['_inter_area'].transform('sum')
        pair['weight'] = pair['_inter_area'] / denom
    else:
        raise ValueError(normalize)

    # Coverage fraction per source id = (intersected area) / (total source area).
    # < 1 means part of S is outside ICRISAT coverage; reported, not corrected.
    cov = (pair.groupby(source_id_col)['_inter_area'].sum()
             / src_area_by_id).reindex(src_area_by_id.index)
    weights = pair[[source_id_col, target_id_col, 'weight']].copy()
    return weights, cov


def apportion_extensive(stats_long, weights, source_id_col, target_id_col):
    '''Area-weighted apportionment of extensive (additive) values.

    stats_long: [source_id_col, crop, season, year, var_type, value].
    weights:    [source_id_col, target_id_col, weight].
    Returns:    [target_id_col, crop, season, year, var_type, value]
                with value_I = sum_S value_S * weight(S, I).
    min_count=1: a cell is NaN only when every contributing source is NaN —
    missing source values are never coerced to zero.
    '''
    # Attach every (source -> target, weight) edge to each source value row.
    weighted = stats_long.merge(weights, on=source_id_col, how='left')
    weighted['wval'] = weighted['value'] * weighted['weight']   # S's share of I
    # Sum contributions into each target district: value(I) = sum_S value(S)*w(S,I).
    # min_count=1 => the sum is NaN ONLY when every contributing source is NaN;
    # a present source value is never treated as zero, and missing sources never
    # drag a real total down to zero.
    apportioned = (weighted
                   .groupby([target_id_col, 'crop', 'season', 'year', 'var_type'],
                            dropna=False)['wval']
                   .sum(min_count=1).reset_index()
                   .rename(columns={'wval': 'value'}))
    return apportioned


def collapse_annual(df_seasonal, id_col):
    '''Sum every season row to one annual value per (id, crop, year).

    df_seasonal: [id_col, crop, season, year, var_type, value].
    Returns:     [id_col, crop, year, var_type, value].

    Stage 05 guarantees that no district reports a crop BOTH seasonally and as
    `Whole Year` within one agricultural year (it keeps the seasonal rows and
    drops the annual one), so after apportionment the seasonal and annual rows of
    an ICRISAT district come from DIFFERENT source districts and must be added.
    An earlier version preferred the seasonal sum and used the annual rows only
    where no seasonal row existed; after apportionment that discarded every
    Whole-Year-reporting source district wherever another source reported
    seasonally, and lost about 15% of national sesame area and 10% of potato,
    sugarcane and onion relative to our own national totals (found 2026-09-04).
    '''
    keys = [id_col, 'crop', 'year', 'var_type']
    rows = df_seasonal[df_seasonal['season'].isin(SEASONAL | ANNUAL)]
    return (rows.groupby(keys, dropna=False)['value'].sum(min_count=1)
                .reset_index().dropna(subset=['value'])[keys + ['value']])


def parse_crop_vtype(df):
    '''Add crop + var_type columns from the `variable` column; keep mapped
    crops and the area/production var types only.'''
    # Split '<crop>_area_ha' / '<crop>_production_mt' into crop + var_type.
    p = df['variable'].str.extract(VAR_RE)
    df = df.assign(crop=p['crop'], var_type=p['vtype'].map(VTYPE_MAP))
    # Keep only area/production rows for the 19 mapped crops; yield and any
    # unmapped variables are dropped (yield is recomputed post-apportionment).
    df = df[df['var_type'].notna() & df['crop'].isin(CROP_MAPPING.keys())]
    return df

print('helpers defined.')


# %% [markdown]
# ## 3. Load the stable product (geometry + stats)
#
# The stable geometry (`stable_1997.geojson`, 479 dissolved stable-group
# polygons) carries `stable_id`; the stats (`stats_aggregated.csv`) carry one
# value per `(stable_id, year, season, variable)`. Late-reporting rows are
# re-routed into their proper stable group first (mirrors the comparison
# notebook), then we parse crop/var_type and keep area + production.
#

# %%
stable_gdf = gpd.read_file(STABLE_GEOJSON)
print(f'stable geometry: {len(stable_gdf)} polygons, CRS={stable_gdf.crs}')

stats_agg = pd.read_csv(STABLE_STATS, low_memory=False)
print(f'stable stats: {stats_agg.shape}, years {stats_agg.year.min()}-{stats_agg.year.max()}')

# Re-route late-reporting rows into their proper stable group before weighting.
# Some districts report after a boundary change; their rows carry the old id but
# belong to a different stable group. remap.json maps the leading constituent id
# to the correct stable_id (mirrors the comparison notebook). Skipped if absent.
if REMAP_JSON.exists():
    with open(REMAP_JSON) as f:
        _remap = json.load(f)
    late_mask = stats_agg['late_reporting'] == True   # rows flagged as late-reporting
    def _reroute(cstr):
        # Take the first constituent id from the comma list and look up its
        # corrected stable group; fall back to the id itself if not remapped.
        if not isinstance(cstr, str):
            return None
        first = cstr.split(',')[0].strip()
        return _remap.get(first, first)
    n_late = int(late_mask.sum())
    stats_agg.loc[late_mask, 'stable_id'] = (
        stats_agg.loc[late_mask, 'constituent_ids'].map(_reroute))
    # Re-aggregate after rerouting so rerouted rows merge with their new group's
    # existing rows (min_count=1 keeps an all-NaN cell NaN rather than 0).
    stats_agg = (stats_agg.groupby(['year', 'season', 'variable', 'stable_id'],
                                   dropna=False, as_index=False)['value']
                 .sum(min_count=1))
    print(f'  re-routed {n_late:,} late-reporting rows')
else:
    print('  WARNING: remap.json not found — skipping late-reporting reroute')

stable_long = parse_crop_vtype(stats_agg)
stable_long = stable_long.rename(columns={'stable_id': 'src_id'})[
    ['src_id', 'crop', 'season', 'year', 'var_type', 'value']]
stable_long = to_agricultural_year(stable_long)   # harvest year -> ICRISAT's agricultural year
print(f'stable_long (mapped crops, area+prod): {len(stable_long):,} rows')
print(f'  var_type counts: {stable_long.var_type.value_counts().to_dict()}')

# The suspected-defect flags, from stage 06b's sidecar (keyed as the package file
# is). Only the value class matters on this axis: a season-label defect lands
# every row in its own agricultural year, so nothing here is wrong for it. The
# flagged cells are carried as a separate key set rather than as a column through
# the apportionment, and inherited by every ICRISAT district a flagged cell
# contributes to (section 4) and by the yield computed from a flagged area or
# production (section 9).
defect_cells = pd.read_csv(DEFECT_CELLS)
defect_cells = defect_cells[defect_cells['defect_class'].astype(str).str.contains('value')]
_parts = defect_cells['variable'].str.extract(VAR_RE)
flagged_src = (defect_cells.assign(crop=_parts['crop'], var_type=_parts['vtype'].map(VTYPE_MAP))
               .dropna(subset=['crop'])
               .rename(columns={'stable_id': 'src_id'})
               [['src_id', 'crop', 'season', 'year', 'var_type', 'suspected_defect']])
flagged_src = to_agricultural_year(flagged_src)
print(f'  value-class suspected-defect cells on this axis: {len(flagged_src):,} '
      f'({flagged_src.suspected_defect.value_counts().to_dict()})')


# %% [markdown]
# ## 4. Area-weight overlay → ICRISAT districts
#
# We need the ICRISAT polygons first; load them in the next section, then build
# the overlay. (Geometry load is here so the weight build can reference it.)
#

# %%
icrisat_gdf = gpd.read_file(ICRISAT_SHP)
# 'Code' is the ICRISAT district id (1966-boundary harmonized); cast to int so it
# joins cleanly against the stats 'Dist Code'.
icrisat_gdf['Dist Code'] = icrisat_gdf['Code'].astype(int)
print(f'ICRISAT shapefile: {len(icrisat_gdf)} polygons, CRS={icrisat_gdf.crs}')

# Build the stable->ICRISAT area-weight table (normalize='source' by default).
W_stable, cov_stable = build_overlay_weights(
    stable_gdf, 'stable_id', icrisat_gdf, 'Dist Code')
W_stable = W_stable.rename(columns={'stable_id': 'src_id'})   # unify source id name across lines
print(f'stable→ICRISAT overlay pairs: {len(W_stable):,}')
print(f'  median source coverage fraction: {cov_stable.median():.4f}')
print(f'  stable polygons with <98% coverage: {int((cov_stable < 0.98).sum())} '
      f'(coastal/border slivers dropped)')

# Stable ids present in stats but absent from geometry cannot be apportioned:
# with no polygon there is no overlay weight, so their values have nowhere to go.
stats_ids = set(stable_long['src_id'].unique())
geom_ids  = set(stable_gdf['stable_id'].unique())
missing_geom = stats_ids - geom_ids
if missing_geom:
    lost = stable_long[stable_long['src_id'].isin(missing_geom)]
    print(f'  WARNING: {len(missing_geom)} stable_ids in stats lack geometry '
          f'({len(lost):,} rows) — excluded from apportionment')
pd.Series(cov_stable, name='coverage').to_csv(OUT_DIR / 'overlay_coverage_stable.csv')

# Every ICRISAT district that receives weight from a flagged stable cell inherits
# the flag for that crop, agricultural year and variable.
flagged_dist = (flagged_src.merge(W_stable[W_stable['weight'] > 0][['src_id', 'Dist Code']], on='src_id')
                [['Dist Code', 'crop', 'year', 'var_type', 'suspected_defect']].drop_duplicates())
print(f'  ICRISAT district cells inheriting a value-class suspected defect: {len(flagged_dist):,}')
# The districts that receive any weight from a low-coverage stable polygon, for the
# sensitivity column of the district statistic.
low_coverage_ids = set(pd.Series(cov_stable)[pd.Series(cov_stable) < LOW_COVERAGE].index)
low_coverage_districts = set(W_stable[W_stable['src_id'].isin(low_coverage_ids) & (W_stable['weight'] > 0)]['Dist Code'])
print(f'  ICRISAT districts touched by a low-coverage stable polygon: {len(low_coverage_districts)}')


# %% [markdown]
# ## 5. Load ICRISAT stats + boundaries
#
# ICRISAT's CSV is wide: one row per `(Dist Code, Year)`, separate columns per
# crop and metric. We replace the `-1` sentinel with NaN and record the
# **311-vs-310** mismatch — one district in the stats has no polygon, so it can
# keep its historical rows but cannot receive apportioned 2018-2021 values.
#

# %%
icrisat_wide = pd.read_csv(ICRISAT_CSV, low_memory=False)
print(f'ICRISAT stats: {icrisat_wide.shape}, '
      f'years {icrisat_wide.Year.min()}-{icrisat_wide.Year.max()}')

# ICRISAT uses -1 as a missing-data sentinel; convert to NaN so it never enters
# sums or metrics as a real value. Applied to all area/production/yield columns.
val_cols = [c for c in icrisat_wide.columns
            if c.endswith((ICR_AREA_SUFFIX, ICR_PROD_SUFFIX, ICR_YIELD_SUFFIX))]
icrisat_wide[val_cols] = icrisat_wide[val_cols].replace(-1.0, np.nan)
print(f'  crop value columns: {len(val_cols)}')

# 311-vs-310 mismatch: the ICRISAT stats carry one more district than the
# shapefile. The extra district (code 95) has statistics but no polygon, so it
# CAN keep its 1966-2017 history but CANNOT receive apportioned 2018-2021 values
# (no geometry -> no overlay weight). Tracked in NO_GEOMETRY_CODES.
codes_csv = set(icrisat_wide['Dist Code'].unique())
codes_shp = set(icrisat_gdf['Dist Code'].unique())
NO_GEOMETRY_CODES = sorted(codes_csv - codes_shp)
print(f'  districts in stats: {len(codes_csv)}; with geometry: {len(codes_shp)}')
print(f'  NO_GEOMETRY_CODES (keep history, no extension): {NO_GEOMETRY_CODES}')

# District metadata (for labelling the new rows later).
ID_COLS = ['Dist Code', 'State Code', 'State Name', 'Dist Name']
dist_meta = icrisat_wide[ID_COLS].drop_duplicates('Dist Code').set_index('Dist Code')

(pd.DataFrame({'Dist Code': NO_GEOMETRY_CODES})
   .to_csv(OUT_DIR / 'no_geometry_districts.csv', index=False))

# Melt ICRISAT wide -> long for validation, converting ICRISAT units back to
# OUR base units (so ours and ICRISAT are compared on the same scale): 1000 ha
# -> ha and 1000 tons -> metric tons (scale=1000 for both). Yield is not melted
# here; validation only compares the extensive variables.
def icrisat_to_long(prefix_to_crop):
    rows = []
    for icr_prefix, our_name in prefix_to_crop.items():
        for suffix, vtype, scale in [(ICR_AREA_SUFFIX, 'area', 1000.0),
                                      (ICR_PROD_SUFFIX, 'production', 1000.0)]:
            col = f'{icr_prefix}{suffix}'
            if col not in icrisat_wide.columns:    # crop missing this metric (e.g. area-only)
                continue
            sub = icrisat_wide[['Dist Code', 'Year', col]].copy()
            sub = sub.rename(columns={'Year': 'year', col: 'value'})
            sub['crop'] = our_name
            sub['var_type'] = vtype
            sub['value'] = sub['value'] * scale      # ICRISAT 1000-units -> base ha / metric tons
            rows.append(sub)
    out = pd.concat(rows, ignore_index=True).dropna(subset=['value'])
    return out

# Invert CROP_MAPPING (ICRISAT prefix -> our crop) for the standard crops.
# jowar inverts to the single 'SORGHUM' prefix here; the seasonal KHARIF/RABI
# SORGHUM columns are intentionally NOT pulled into this validation frame.
PREFIX_TO_CROP = {v: k for k, v in CROP_MAPPING.items()}
icrisat_long = icrisat_to_long(PREFIX_TO_CROP)
icrisat_long = icrisat_long[icrisat_long.year.between(*OVERLAP)]   # restrict to the validation window
print(f'ICRISAT long (overlap, mapped crops): {len(icrisat_long):,} rows')


# %% [markdown]
# ## 6. Apportion extensive variables (area, production)
#
# `value(I) = sum_S value(S) * weight(S, I)` over all stable polygons S that
# overlap ICRISAT district I, per `(Dist Code, crop, season, year, var_type)`.
#

# %%
# Apportion area + production onto ICRISAT districts, still split by season
# (the seasonal split is needed for the sorghum special case in section 7).
stable_app_seasonal = apportion_extensive(
    stable_long, W_stable, 'src_id', 'Dist Code')
print(f'apportioned (seasonal): {len(stable_app_seasonal):,} rows')

# Conservation check: area weighting should preserve national totals except for
# the genuinely out-of-coverage source area, so apportioned/source should be
# ~1 and strictly <=1 (any shortfall = sliver leakage outside ICRISAT coverage).
def national_totals(df_seasonal, id_col):
    ann = collapse_annual(df_seasonal, id_col)        # collapse to annual before summing nationally
    return ann.groupby(['crop', 'year', 'var_type'])['value'].sum(min_count=1)

# Source national totals: relabel src_id as 'Dist Code' only so it reuses the
# same helper; no actual apportionment happens to the source side.
src_tot = national_totals(
    stable_long.rename(columns={'src_id': 'Dist Code'}), 'Dist Code')
app_tot = national_totals(stable_app_seasonal, 'Dist Code')
chk = (pd.concat({'source': src_tot, 'apportioned': app_tot}, axis=1)
         .dropna().reset_index())
chk['ratio'] = chk['apportioned'] / chk['source']     # ~1 ideal; <1 = sliver leakage
print('national apportioned/source ratio (should be ~1, <1 = sliver leakage):')
print(chk[chk.var_type == 'area'].groupby('crop')['ratio']
      .median().sort_values().round(4).to_string())


# %% [markdown]
# ## 7. Annual collapse + sorghum Kharif/Rabi split
#
# All crops collapse to a single annual value per `(Dist Code, crop, year)`.
# Sorghum (jowar) additionally maps to three ICRISAT targets:
#
# - `KHARIF SORGHUM` = jowar **Kharif** rows only
# - `RABI SORGHUM`   = jowar **Rabi** rows only
# - `SORGHUM`        = jowar summed over every season (Kharif+Rabi+Summer+
#   Autumn+Whole Year) — so `SORGHUM >= KHARIF + RABI` by construction.
#

# %%
# Standard annual collapse for every mapped crop -> ICRISAT prefix from CROP_MAPPING.
ann = collapse_annual(stable_app_seasonal, 'Dist Code')
ann['icr_prefix'] = ann['crop'].map(CROP_MAPPING)

# Sorghum special case: jowar feeds THREE ICRISAT targets. The two seasonal
# families are pulled straight from the seasonal apportioned frame BEFORE the
# annual collapse, so each is just that single season's apportioned value.
def _season_subset(seasons, prefix):
    sub = stable_app_seasonal[
        (stable_app_seasonal['crop'] == SORGHUM_CROP)
        & (stable_app_seasonal['season'].isin(seasons))]
    g = (sub.groupby(['Dist Code', 'year', 'var_type'], dropna=False)['value']
           .sum(min_count=1).reset_index())
    g['crop'] = SORGHUM_CROP
    g['icr_prefix'] = prefix
    return g

kharif_sorg = _season_subset({'Kharif'}, 'KHARIF SORGHUM')   # Kharif jowar -> KHARIF SORGHUM
rabi_sorg   = _season_subset({'Rabi'},   'RABI SORGHUM')     # Rabi jowar   -> RABI SORGHUM

# Assemble the long product: every standard crop keeps its CROP_MAPPING prefix;
# jowar's standard row carries the 'SORGHUM' total (the FULL annual collapse, so
# Summer/Autumn/Whole-Year jowar is captured there too); then append the two
# seasonal sorghum families. Hence SORGHUM >= KHARIF + RABI by construction.
prod_long = pd.concat([
    ann[['Dist Code', 'crop', 'year', 'var_type', 'value', 'icr_prefix']],
    kharif_sorg[['Dist Code', 'crop', 'year', 'var_type', 'value', 'icr_prefix']],
    rabi_sorg[['Dist Code', 'crop', 'year', 'var_type', 'value', 'icr_prefix']],
], ignore_index=True)

# Sanity assert the construction invariant: the SORGHUM annual total must be at
# least KHARIF + RABI (it also absorbs Summer/Autumn/Whole-Year jowar). A 1e-6
# tolerance guards against floating-point noise.
def _wide_by_prefix(df):
    return df.pivot_table(index=['Dist Code', 'year', 'var_type'],
                          columns='icr_prefix', values='value', aggfunc='sum')
_w = _wide_by_prefix(prod_long)
for col in ['KHARIF SORGHUM', 'RABI SORGHUM', 'SORGHUM']:
    assert col in _w.columns, f'missing {col}'
_lhs = _w[['KHARIF SORGHUM', 'RABI SORGHUM']].sum(axis=1, min_count=1)
_viol = (_w['SORGHUM'] + 1e-6 < _lhs)      # any district-year where total < seasonal sum
print(f'SORGHUM >= KHARIF+RABI violations: {int(_viol.sum())} / {len(_w)}')
print(f'prod_long: {len(prod_long):,} rows, '
      f'{prod_long.icr_prefix.nunique()} ICRISAT target prefixes')


# %% [markdown]
# ## 8. Recompute yield + convert to ICRISAT units
#
# Yield is **intensive**: never area-weighted. After apportionment + annual
# collapse we recompute `yield_kg_ha = production_mt * 1000 / area_ha`, only where
# both apportioned area (>0) and production are present. Then area → 1000 ha,
# production → 1000 tons. Potato/onion emit area only (ICRISAT has no prod/yield).
#

# %%
# Pivot to area/production columns per (Dist Code, icr_prefix, year).
wide = prod_long.pivot_table(
    index=['Dist Code', 'icr_prefix', 'year', 'crop'],
    columns='var_type', values='value', aggfunc='sum').reset_index()
for c in ['area', 'production']:
    if c not in wide.columns:
        wide[c] = np.nan

# Yield is INTENSIVE: it is NEVER area-weighted. We recompute it from the
# already-apportioned extensive totals: yield_kg_ha = production_mt*1000/area_ha
# (mt -> kg via *1000, divided by ha). Only where area>0 AND production present;
# otherwise left NaN (no production, or a zero-area district, gives no yield).
both = wide['area'].gt(0) & wide['production'].notna()
n_area_no_prod = int((wide['area'].gt(0) & wide['production'].isna()).sum())
wide['yield_kg_ha'] = np.where(both, wide['production'] * 1000.0 / wide['area'], np.nan)
print(f'cells with area but no production (yield left NaN): {n_area_no_prod:,}')

# Convert the extensive variables to ICRISAT units (yield already in kg/ha).
wide['area_icr']  = wide['area'] * AREA_TO_ICR        # ha -> 1000 ha
wide['prod_icr']  = wide['production'] * PROD_TO_ICR  # metric tons -> 1000 tons
wide['yield_icr'] = wide['yield_kg_ha']               # kg/ha unchanged
# Potato/onion are AREA-ONLY in ICRISAT: blank their production and yield so we
# never emit values ICRISAT itself does not carry.
area_only_mask = wide['crop'].isin(AREA_ONLY_CROPS)
wide.loc[area_only_mask, ['prod_icr', 'yield_icr']] = np.nan
print(f'wide product rows: {len(wide):,}')

# Crop-keyed comparison frame for the validation below: keep only the canonical
# ICRISAT target per crop (the prefix == CROP_MAPPING[crop], i.e. jowar ->
# SORGHUM total). This drops the KHARIF/RABI SORGHUM split rows so jowar is not
# triple-counted against ICRISAT's single SORGHUM total in validation. The final
# wide file (section 16) still keeps all three sorghum families.
wide_primary = wide[wide['icr_prefix'] == wide['crop'].map(CROP_MAPPING)].copy()
display(wide.head())


# %% [markdown]
# ## 9. Assemble the apportioned long product
#
# Two long frames in **ICRISAT units**: the extension years (2018-2021) that get
# spliced on, and the overlap years (1998-2017) used for validation.
#

# %%
def to_metric_long(wide_df):
    rows = []
    for icr_suffix, col, vt in [(ICR_AREA_SUFFIX, 'area_icr', 'area'),
                                (ICR_PROD_SUFFIX, 'prod_icr', 'production'),
                                (ICR_YIELD_SUFFIX, 'yield_icr', 'yield')]:
        sub = wide_df[['Dist Code', 'icr_prefix', 'crop', 'year', col]].copy()
        sub = sub.rename(columns={col: 'value'}).dropna(subset=['value'])
        sub['icr_column'] = sub['icr_prefix'] + icr_suffix
        sub['var_type'] = vt
        rows.append(sub)
    return pd.concat(rows, ignore_index=True)

def with_defect_flags(long_df):
    '''Add `suspected_defect` (codes joined with ";", empty when clean) to a metric long
    frame from the district-level flags; a yield row inherits its area's and production's.'''
    keys = ['Dist Code', 'crop', 'year', 'var_type']
    join = lambda s: ';'.join(sorted(set(s)))
    flags = flagged_dist.groupby(keys)['suspected_defect'].agg(join).reset_index()
    yield_flags = (flagged_dist.groupby(['Dist Code', 'crop', 'year'])['suspected_defect'].agg(join)
                   .reset_index().assign(var_type='yield'))
    flags = pd.concat([flags, yield_flags], ignore_index=True).drop_duplicates(keys)
    out = long_df.merge(flags, on=keys, how='left')
    out['suspected_defect'] = out['suspected_defect'].fillna('')
    return out


ours_metric_long = with_defect_flags(to_metric_long(wide))
print(f'metric long rows carrying a suspected_defect code: {int((ours_metric_long.suspected_defect != "").sum()):,}')
# Split into the two windows: the extension years that get spliced onto ICRISAT
# (section 16) and the overlap years used only for validation (sections 11-14).
ours_ext_long = ours_metric_long[ours_metric_long.year.between(EXT_MIN, EXT_MAX)].copy()
ours_overlap_long = ours_metric_long[ours_metric_long.year.between(*OVERLAP)].copy()

ours_ext_long.to_csv(OUT_DIR / f'ours_apportioned_{EXT_MIN}_{EXT_MAX}_long.csv', index=False)
ours_overlap_long.to_csv(OUT_DIR / f'ours_overlap_{OVERLAP[0]}_{OVERLAP[1]}_long.csv', index=False)
print(f'extension long ({EXT_MIN}-{EXT_MAX}): {len(ours_ext_long):,} rows')
print(f'overlap long ({OVERLAP[0]}-{OVERLAP[1]}):   {len(ours_overlap_long):,} rows')


# %% [markdown]
# ## 10. Modern + naive comparison lines (same pipeline)
#
# Run the **modern** product and the **naive** reported series through the
# identical overlay→apportion→collapse path on the modern district geometry, as
# robustness lines for the validation. These are *not* the deliverable — the
# product uses the stable source.
#
# The naive line apportions raw reported `stats_long` keyed by `unit_id` on the
# modern shapefile; reported rows filed under historical IDs that are not modern
# features are dropped — which is exactly the naive name-matching failure mode,
# not a bug. We report the matched fraction.
#

# %%
modern_gdf = gpd.read_file(MODERN_GEOJSON)
print(f'modern geometry: {len(modern_gdf)} polygons')
W_modern, cov_modern = build_overlay_weights(
    modern_gdf, 'unit_id', icrisat_gdf, 'Dist Code')
W_modern = W_modern.rename(columns={'unit_id': 'src_id'})

def run_pipeline(stats_long_src):
    '''stats_long_src: [src_id, crop, season, year, var_type, value] on the
    MODERN geometry. Returns annual wide in OUR base units (area+production+
    yield). Same overlay -> apportion -> annual-collapse path as the stable line,
    so the comparison lines differ only in source, not in method.'''
    stats_long_src = to_agricultural_year(stats_long_src)   # same relabel as the stable line
    app = apportion_extensive(stats_long_src, W_modern, 'src_id', 'Dist Code')
    a = collapse_annual(app, 'Dist Code')
    w = a.pivot_table(index=['Dist Code', 'crop', 'year'],
                      columns='var_type', values='value', aggfunc='sum').reset_index()
    for c in ['area', 'production']:
        if c not in w.columns:
            w[c] = np.nan
    w['icr_prefix'] = w['crop'].map(CROP_MAPPING)
    return w

# Modern product -- only if requested; MODERN_STATS is None by default.
modern_wide = None
if 'modern' in OVERLAY_SOURCES:
    modern_stats = pd.read_csv(MODERN_STATS, low_memory=False).rename(columns={'modern_id': 'stable_id'})
    modern_stats = parse_crop_vtype(modern_stats).rename(columns={'stable_id': 'src_id'})[
        ['src_id', 'crop', 'season', 'year', 'var_type', 'value']]
    modern_wide = run_pipeline(modern_stats)

# Naive reported series: raw reported rows keyed by unit_id, no harmonization.
# Rows filed under historical ids that are not modern polygons simply have no
# match and are dropped here -- this IS the naive name-matching failure mode we
# are illustrating, not a bug. We report the matched fraction for transparency.
naive_wide = None
if 'naive' in OVERLAY_SOURCES:
    naive_stats = pd.read_csv(NAIVE_STATS, low_memory=False).rename(columns={'unit_id': 'stable_id'})
    naive_stats = parse_crop_vtype(naive_stats).rename(columns={'stable_id': 'src_id'})[
        ['src_id', 'crop', 'season', 'year', 'var_type', 'value']]
    matched = naive_stats['src_id'].isin(set(modern_gdf['unit_id']))
    print(f'naive rows matched to a modern polygon: {matched.mean():.1%} '
          f'({int(matched.sum()):,}/{len(naive_stats):,})')
    naive_wide = run_pipeline(naive_stats[matched])   # unmatched rows dropped

print(f'comparison lines built: {[s for s in OVERLAY_SOURCES if s != "stable"] or "none"}')


# %% [markdown]
# ## 11. The national comparison grids (paper figures)
#
# Every line is an entry of `LINES` in the parameters cell: `LINES['frame'].show
# = False` removes the footprint line from every panel and from the legend; the
# y-axis refits to what is shown. The 10% bar is keyed to the data, not to what
# is drawn.
#
# One panel per crop ICRISAT carries, on ICRISAT's year axis: the agricultural
# year (July-June, named for its first calendar year). Up to three lines: **this
# record** (all India, black; Rabi and Summer harvests moved back to the
# agricultural year that sowed them, the rule of section 2), **this record on
# ICRISAT's districts** (thin dashed black; where it differs from the solid
# line, ICRISAT's frame does not cover the crop fully) and **ICRISAT** (blue,
# markers). FAOSTAT is not on these grids: it publishes harvest years, and the
# comparison with it is drawn on that axis by `analysis/national_comparison.py`.
# All three grids show the same panels in the same places; potato and onion keep
# their production and yield panels although ICRISAT publishes no production for
# them. The yield grid (Supplement) divides national production by national area
# on both sides, never averaging yields; a year leaves it when its area or its
# production is left out.
#

# %%
from matplotlib.ticker import MaxNLocator

# Agricultural years drawn. Our national total runs past ICRISAT; the dotted
# seam marks where ICRISAT ends and our extension begins.
DISPLAY_MIN, DISPLAY_MAX = STABLE_MIN, EXT_MAX
SEAM_X = ICRISAT_MAX + 0.5

# This record, every district in India, on ICRISAT's axis. stable_long (section 3)
# is the product's long form with Rabi and Summer moved back one year
# (to_agricultural_year) and restricted to the mapped crops; summed nationally
# per crop, year and measure it is the solid black line.
ours_nat = (stable_long.groupby(['crop', 'year', 'var_type'])['value'].sum(min_count=1)
            .unstack('var_type').sort_index())          # index (crop, agricultural year); columns area, production
# The national totals a value-class suspected defect enters: drawn as open markers, off the line.
excluded_nat = set(map(tuple, flagged_src[['crop', 'year', 'var_type']].drop_duplicates().values.tolist()))
print(f"national totals on the agricultural year: {ours_nat.index.get_level_values('crop').nunique()} crops, "
      f"{ours_nat.index.get_level_values('year').min()}-{ours_nat.index.get_level_values('year').max()}")


def national_series(wide_df, vt_col):
    '''This record on ICRISAT's frame, summed nationally (the dashed footprint line).'''
    return (wide_df[wide_df.year.between(DISPLAY_MIN, DISPLAY_MAX)]
            .groupby(['crop', 'year'])[vt_col].sum(min_count=1))


def _window(series, lo=DISPLAY_MIN, hi=DISPLAY_MAX):
    series = series.dropna().sort_index()
    return series[(series.index >= lo) & (series.index <= hi)]


def plot_national_grid(var, name, ylabel, scale=1e6, icr_scaled=None):
    '''One panel per crop with the records described in the markdown above.

    var         'area', 'production' or 'yield' (national production over national area, t/ha)
    name        file stem under OUT_DIR; _plot_config.PAPER_FIGURES maps it to the
                manuscript's file name and copies it there
    ylabel      drawn once, on the left of the grid
    scale       base units -> plotted units (1e6: ha -> Mha, t -> Mt)
    icr_scaled  {crop: factor}: an extra dashed "ICRISAT xN" line (unit check)

    Panels: the crops ICRISAT carries, in _crops.comparison_grid_order, so a
    crop sits in the same panel here and in the FAOSTAT grids. Rules from
    _plot_config: a data-ranged y-axis (comparison_ylim) so each panel shows its
    own variance structure; the grey bar, in an empty strip right of the data,
    is SCALE_BAR['frac'] of OUR national mean over the ICRISAT overlap
    (discrepancy_scale_bar). A year a value-class suspected defect enters is an
    open marker off the line. Knobs: GRID_*, SCALE_BAR, STRIP_YEARS, LEGEND_LOC
    and every LINES entry (parameters cell); the naive/modern lines exist only if
    OVERLAY_SOURCES built them.
    '''
    icr_scaled = icr_scaled or {}

    def national(frame_long_or_wide, kind):
        '''A national series per (crop, year) for `var`: summed for area and production; for
        yield, national production over national area (t/ha), never a mean of yields.'''
        if kind == 'icrisat':
            def tot(v):
                return icrisat_long[icrisat_long.var_type == v].groupby(['crop', 'year'])['value'].sum(min_count=1)
            return (tot('production') / tot('area')).dropna() if var == 'yield' else tot(var)
        if kind == 'ours':
            return ((ours_nat['production'] / ours_nat['area']).dropna() if var == 'yield' else ours_nat[var])
        series = national_series(frame_long_or_wide, 'production') / national_series(frame_long_or_wide, 'area') \
            if var == 'yield' else national_series(frame_long_or_wide, var)
        return series.dropna()

    icr_nat = national(None, 'icrisat')
    icr_crops = set(icr_nat.index.get_level_values('crop'))
    frame = national(wide_primary, 'frame')
    ours_all = national(None, 'ours')
    extra = {'naive': naive_wide, 'modern': modern_wide}
    crops = comparison_grid_order(CROP_MAPPING)
    area_only_note = ' (ICRISAT: area only)' if var in ('production', 'yield') and LINES['icrisat'].show else ''
    excluded_vars = {'area', 'production'} if var == 'yield' else {var}     # a yield inherits both exclusions
    fig, axes = pc.crop_grid(crops, ncol=GRID_NCOL, width=GRID_WIDTH, panel_h=GRID_PANEL_H, ylabel=ylabel,
                             title_fn=lambda c: crop_label(c) + (area_only_note if c not in icr_crops else ''))
    for crop, ax in axes.items():
        drawn = []                                              # what is on the axes, for the y-limit
        # ICRISAT on its frame, and our record on the same frame.
        if crop in icr_crops:
            icr = icr_nat.loc[crop].sort_index()
            raw = LINES['icrisat'].plot(ax, icr.index, icr.values / scale)
            if crop in icr_scaled:
                # The scaled line is the comparison; the raw (gur) line is drawn but
                # does not set the axis, or the panel would run down to a tenth.
                fct = icr_scaled[crop]
                drawn.append(LINES['icr_x'].plot(ax, icr.index, icr.values * fct / scale,
                                                 label=f'ICRISAT \u00d7{fct}'))
            else:
                drawn.append(raw)
            if crop in frame.index.get_level_values('crop'):
                fr = _window(frame.loc[crop])
                drawn.append(LINES['frame'].plot(ax, fr.index, fr.values / scale))
        # This record, every district in India; a year a suspected defect enters is
        # an open marker off the line.
        ours = (_window(ours_all.loc[crop]) if crop in ours_all.index.get_level_values('crop')
                else pd.Series(dtype=float))
        if len(ours):
            left_out = sorted({y for (c, y, v) in excluded_nat if c == crop and v in excluded_vars and y in ours.index})
            line = ours.copy()
            line[left_out] = np.nan
            drawn.append(LINES['ours'].plot(ax, line.index, line.values / scale))
            if left_out:
                drawn.append(LINES['excluded'].plot(ax, left_out, ours[left_out].values / scale))
        # The comparison products OVERLAY_SOURCES built, on ICRISAT's frame.
        for src, wdf in extra.items():
            if wdf is not None:
                ser = national(wdf, src)
                if crop in ser.index.get_level_values('crop'):
                    o = _window(ser.loc[crop])
                    drawn.append(LINES[src].plot(ax, o.index, o.values / scale))
        pc.comparison_ylim(ax, *drawn)                          # fits the data; hidden lines (None) are skipped
        # The bar's level is a property of the data, not of what is drawn: our
        # national mean over the overlap, else ICRISAT's.
        ref = _window(ours, *OVERLAP) if len(ours) else pd.Series(dtype=float)
        if len(ref):
            level = ref.mean() / scale
        elif crop in icr_crops:
            level = icr_nat.loc[crop].mean() / scale
        else:
            level = 1.0
        ax.set_xlim(DISPLAY_MIN - 0.5, DISPLAY_MAX + 0.5 + STRIP_YEARS)   # the strip holds the bar
        pc.discrepancy_scale_bar(ax, level, line=LINES['scale'], **SCALE_BAR)   # the reference bar
        LINES['seam'].vline(ax, SEAM_X)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=4))
    # One legend for the whole grid, above the panels, built from what was drawn,
    # in LINES order; the "ICRISAT xN" entry appears only when a panel draws it.
    pc.figure_legend(fig, axes.values(), LINES, loc=LEGEND_LOC, ncol=3)   # EDIT: position / columns
    pc.save_figure(fig, name, fig_dir=OUT_DIR, lines=LINES)     # PDF + PNG, plus the paper copy
    plt.show()


plot_national_grid('area', 'fig_national_area', 'Area (Mha)')
plot_national_grid('production', 'fig_national_production', 'Production (Mt)', icr_scaled=ICR_SCALED)
plot_national_grid('yield', 'fig_national_yield', 'Yield (t/ha)', scale=1, icr_scaled=ICR_SCALED)   # Supplement


# %% [markdown]
# ## 12. Validation — per-district scatter & metrics
#
# Per `(Dist Code, crop, year)` agreement between ours and ICRISAT over the
# overlap, for each source line. Metrics per crop: R², RMSE, MAE, relative bias,
# Pearson r, n.
#

# %%
def district_metrics(wide_df, vt_col, icr_vt):
    '''Inner-join ours vs ICRISAT on (Dist Code, crop, year); per-crop metrics.'''
    ours_side = (wide_df[wide_df.year.between(*OVERLAP)]
                 [['Dist Code', 'crop', 'year', vt_col]]
                 .rename(columns={vt_col: 'ours'}).dropna(subset=['ours']))
    icrisat_side = (icrisat_long[icrisat_long.var_type == icr_vt]
                    [['Dist Code', 'crop', 'year', 'value']]
                    .rename(columns={'value': 'icr'}))
    # Inner join => only district-year-crop cells present in BOTH series score.
    paired = ours_side.merge(icrisat_side, on=['Dist Code', 'crop', 'year'],
                             how='inner')
    rows = []
    for crop, crop_rows in paired.groupby('crop'):
        # x is ICRISAT, treated as the reference; y is ours. The fit below is
        # against the 1:1 LINE, not a regression line -- the question is whether
        # the two agree, not whether they correlate.
        x, y = crop_rows['icr'].values, crop_rows['ours'].values
        n = len(crop_rows)
        if n < 3:                                   # too few points for a meaningful fit
            continue
        err = y - x                                 # signed error (ours - ICRISAT)
        ss_res = np.sum(err ** 2)                   # residual sum of squares vs the 1:1 line
        ss_tot = np.sum((x - x.mean()) ** 2)        # total variance of ICRISAT
        # R2 against the 1:1 line (not a fitted line): 1 = perfect agreement.
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
        rmse = np.sqrt(np.mean(err ** 2))           # root mean squared error (base units)
        mae = np.mean(np.abs(err))                  # mean absolute error (base units)
        rel_bias = err.sum() / x.sum() if x.sum() != 0 else np.nan   # net over/under as fraction of ICRISAT total
        r = np.corrcoef(x, y)[0, 1] if n > 1 else np.nan             # Pearson correlation
        rows.append(dict(crop=crop, var_type=icr_vt, R2=r2, RMSE=rmse, MAE=mae,
                         rel_bias=rel_bias, pearson_r=r, n=n))
    return pd.DataFrame(rows)

metric_frames = []
# Only the sources actually built -- see OVERLAY_SOURCES in the config cell.
_sources = [('stable', wide_primary)]
if modern_wide is not None:
    _sources.append(('modern', modern_wide))
if naive_wide is not None:
    _sources.append(('naive', naive_wide))
for name, wdf in _sources:
    for vt_col, icr_vt in [('area', 'area'), ('production', 'production')]:
        m = district_metrics(wdf, vt_col, icr_vt)
        m['source'] = name
        metric_frames.append(m)
metrics_by_crop = pd.concat(metric_frames, ignore_index=True)
metrics_by_crop = metrics_by_crop[
    ['source', 'crop', 'var_type', 'R2', 'RMSE', 'MAE', 'rel_bias', 'pearson_r', 'n']]
metrics_by_crop.to_csv(OUT_DIR / 'metrics_by_crop.csv', index=False)

print('Stable, AREA — per-crop agreement vs ICRISAT (overlap):')
display(metrics_by_crop[(metrics_by_crop.source == 'stable')
                        & (metrics_by_crop.var_type == 'area')]
        .sort_values('R2', ascending=False).round(3))
print('Median R2 (area) by source:')
print(metrics_by_crop[metrics_by_crop.var_type == 'area']
      .groupby('source')['R2'].median().round(3).to_string())

# %% [markdown]
# ### The district-level agreement on year-to-year changes
#
# The pooled R² above is dominated by how large a district is. The statistic the
# paper's table carries asks a different question, district by district: do the
# two records move together from year to year? For each ICRISAT district and
# crop, the Pearson r between the year-to-year changes of log value in this
# record (area-weighted onto ICRISAT's frame) and in ICRISAT, over consecutive
# overlap years, for area, production and yield (production over area on both
# sides); districts with at least `DISTRICT_MIN_CHANGES` changes, both records'
# area at or above `DISTRICT_AREA_FLOOR_HA` and production positive; the cells a
# value-class suspected defect reaches (`flagged_dist`) left out before the
# differences are taken. Per crop and variable: the unweighted mean over
# districts (the table's column, for yield), the median, the quartiles, the
# number of districts, and the same mean over the districts no low-coverage
# stable polygon touches. A constant scale factor (gur, partial coverage) cancels
# in a correlation of log changes, which is why every district can enter.

# %%
def district_change_r(wide_df):
    '''Per (Dist Code, crop): r of year-to-year log changes vs ICRISAT for area, production, yield.'''
    ours_side = (wide_df[wide_df.year.between(*OVERLAP)]
                 [['Dist Code', 'crop', 'year', 'area', 'production']]
                 .rename(columns={'area': 'area_ours', 'production': 'production_ours'}))
    icr_side = (icrisat_long.pivot_table(index=['Dist Code', 'crop', 'year'], columns='var_type',
                                         values='value', aggfunc='sum').reset_index()
                .rename(columns={'area': 'area_icr', 'production': 'production_icr'}))
    for col in ('area_icr', 'production_icr'):
        if col not in icr_side.columns:
            icr_side[col] = np.nan
    paired = ours_side.merge(icr_side, on=['Dist Code', 'crop', 'year'], how='inner')
    paired = paired[(paired['area_ours'] >= DISTRICT_AREA_FLOOR_HA) & (paired['area_icr'] >= DISTRICT_AREA_FLOOR_HA)]
    for side in ('ours', 'icr'):
        prod, area = paired[f'production_{side}'], paired[f'area_{side}']
        paired[f'yield_{side}'] = np.where(prod > 0, prod / area, np.nan)

    def flagged_cells(var):
        vts = ['area', 'production'] if var == 'yield' else [var]
        return (flagged_dist[flagged_dist['var_type'].isin(vts)][['Dist Code', 'crop', 'year']]
                .drop_duplicates().assign(_flagged=True))

    per_district = []
    for var in ('area', 'production', 'yield'):
        cols = [f'{var}_ours', f'{var}_icr']
        sub = paired[['Dist Code', 'crop', 'year', *cols]].dropna()
        sub = sub[(sub[cols[0]] > 0) & (sub[cols[1]] > 0)]
        sub = sub.merge(flagged_cells(var), on=['Dist Code', 'crop', 'year'], how='left')
        sub = sub[sub['_flagged'].isna()]
        for (dist, crop), g in sub.sort_values('year').groupby(['Dist Code', 'crop']):
            consecutive = g['year'].diff().eq(1).values
            changes = np.log(g[cols]).diff()[consecutive].dropna()
            if len(changes) < DISTRICT_MIN_CHANGES or changes[cols[0]].std() == 0 or changes[cols[1]].std() == 0:
                continue
            per_district.append(dict(crop=crop, dist_code=int(dist), var_type=var,
                                     r=float(changes[cols[0]].corr(changes[cols[1]])), n_changes=len(changes),
                                     low_coverage=dist in low_coverage_districts))
    per_district = pd.DataFrame(per_district)
    full = per_district.groupby(['crop', 'var_type'])['r'].agg(
        mean_r='mean', median_r='median', q25_r=lambda s: s.quantile(0.25), q75_r=lambda s: s.quantile(0.75),
        n_districts='size')
    covered = (per_district[~per_district['low_coverage']].groupby(['crop', 'var_type'])['r']
               .agg(mean_r_full_coverage='mean', n_districts_full_coverage='size'))
    by_crop = full.join(covered).reset_index()
    return per_district, by_crop


district_r_by_district, district_r_by_crop = district_change_r(wide_primary)
district_r_by_district.to_csv(OUT_DIR / 'district_change_r_by_district.csv', index=False)
district_r_by_crop.to_csv(OUT_DIR / 'district_change_r_by_crop.csv', index=False)
print(f'district change-r: {len(district_r_by_district):,} (district, crop, variable) scores; '
      f'{len(district_r_by_crop)} (crop, variable) rows')
print('Mean over districts of the r of year-to-year log changes vs ICRISAT (yield is the table column):')
display(district_r_by_crop.pivot(index='crop', columns='var_type', values='mean_r').round(2)
        .join(district_r_by_crop[district_r_by_crop.var_type == 'yield'].set_index('crop')['n_districts'])
        .sort_values('yield', ascending=False))


# %%
# Scatter facets (area) for a few high-area crops — stable vs ICRISAT.
focus = [c for c in FOCUS_CROPS if c in set(icrisat_long.crop)]
o = (wide_primary[wide_primary.year.between(*OVERLAP)][['Dist Code', 'crop', 'year', 'area']]
     .rename(columns={'area': 'ours'}))
i = (icrisat_long[icrisat_long.var_type == 'area']
     [['Dist Code', 'crop', 'year', 'value']].rename(columns={'value': 'icr'}))
j = o.merge(i, on=['Dist Code', 'crop', 'year'], how='inner')
fig, axes = plt.subplots(2, 3, figsize=(pc.W_FULL, pc.W_FULL * 0.62), squeeze=False,
                         layout='constrained')
for ax, crop in zip(axes.flat, focus):
    g = j[j.crop == crop]
    ax.scatter(g['icr'] / 1e3, g['ours'] / 1e3, s=4, alpha=0.3, color=pc.C_REF, linewidths=0)   # raw-draw: legend-free diagnostic
    hi = np.nanpercentile(pd.concat([g['icr'], g['ours']]) / 1e3, 99) if len(g) else 1
    LINES['unity'].plot(ax, [0, hi], [0, hi])                   # the 1:1 line
    row = metrics_by_crop[(metrics_by_crop.source == 'stable')
                          & (metrics_by_crop.var_type == 'area')
                          & (metrics_by_crop.crop == crop)]
    r2 = float(row['R2'].iloc[0]) if len(row) else np.nan
    ax.set_title(f'{crop_label(crop)}  (R\u00b2 = {r2:.2f})', loc='left')
    ax.set_xlabel('ICRISAT area (kha)'); ax.set_ylabel('this record (kha)')
for ax in axes.flat[len(focus):]:
    ax.set_visible(False)
pc.save_figure(fig, 'fig_scatter_area', fig_dir=OUT_DIR, lines=LINES)   # diagnostic; not in the paper
plt.show()


# %% [markdown]
# ## 13. Discrepancy maps
#
# Relative discrepancy `(ours - ICRISAT) / ICRISAT` mapped on the ICRISAT
# districts at the seam anchor year, for a few major crops. Districts with no
# overlapping stable data are left grey. The largest |discrepancies| are tabled.
#

# %%
def discrepancy_table(year):
    o = (wide_primary[wide_primary.year == year][['Dist Code', 'crop', 'area']]
         .rename(columns={'area': 'ours'}))
    i = (icrisat_long[(icrisat_long.var_type == 'area') & (icrisat_long.year == year)]
         [['Dist Code', 'crop', 'value']].rename(columns={'value': 'icr'}))
    j = o.merge(i, on=['Dist Code', 'crop'], how='inner')
    # Relative discrepancy: signed, normalized by ICRISAT. +ve = ours higher.
    j['rel_disc'] = (j['ours'] - j['icr']) / j['icr']
    return j

from matplotlib.patches import Patch

disc = discrepancy_table(ANCHOR_YEAR)
# Filter to non-trivial area, THEN sort by |rel_disc| within that subset
# (sorting the full frame's index and reindexing the filtered subset would
# inject all-NaN rows — that bug left this table empty).
filt = disc[disc['icr'] > 1000].copy()           # ICRISAT area > 1 (1000 ha)
filt['abs_disc'] = filt['rel_disc'].abs()
major = (filt.sort_values('abs_disc', ascending=False).head(40)
             .drop(columns='abs_disc')
             .merge(dist_meta.reset_index()[['Dist Code', 'Dist Name', 'State Name']],
                    on='Dist Code', how='left'))
major.to_csv(OUT_DIR / 'major_discrepancies.csv', index=False)
print(f'Top relative discrepancies (area, {ANCHOR_YEAR}, ICRISAT area > 1 kha):')
display(major[['Dist Code', 'Dist Name', 'State Name', 'crop',
               'icr', 'ours', 'rel_disc']].head(15).round(2))

# Maps: every district is drawn, binned into discrete discrepancy classes so
# "agreement" is one clear colour (pale yellow) and nothing renders white.
# Palette = ColorBrewer 5-class RdYlBu (colourblind-safe: blue->yellow->red,
# avoids the red-green axis). No-data districts stay hatched grey.
from matplotlib.colors import BoundaryNorm, ListedColormap

NODATA_FACE = '#e8e8e8'
NODATA_HATCH_EDGE = '0.45'
BIN_EDGES, BIN_LABELS, BIN_COLORS = MAP_BIN_EDGES, MAP_BIN_LABELS, MAP_BIN_COLORS   # parameters cell
bin_cmap = ListedColormap(BIN_COLORS)
bin_norm = BoundaryNorm(list(range(len(BIN_COLORS) + 1)), bin_cmap.N)

fig, axes = plt.subplots(1, len(MAP_CROPS), figsize=(pc.W_FULL, pc.W_FULL * 0.42),
                         squeeze=False, layout='constrained')
for ax, crop in zip(axes.flat, MAP_CROPS):
    d = disc[disc.crop == crop].copy()
    d['bin'] = pd.cut(d['rel_disc'], BIN_EDGES, labels=False)
    g = icrisat_gdf.merge(d[['Dist Code', 'bin']], on='Dist Code', how='left')
    nodata = g[g['bin'].isna()]
    hasdata = g[g['bin'].notna()]
    if len(nodata) and SHOW_NODATA_HATCH:
        nodata.plot(ax=ax, facecolor=NODATA_FACE, hatch='////',
                    edgecolor=NODATA_HATCH_EDGE, linewidth=0.4)
    hasdata.plot(ax=ax, column='bin', cmap=bin_cmap, norm=bin_norm,
                 edgecolor='0.7', linewidth=0.1)
    ax.set_title(f'{crop_label(crop)}: (ours \u2212 ICRISAT) / ICRISAT, {ANCHOR_YEAR}', loc='left')
    ax.axis('off')

# Legend for the choropleth classes (map layers, not Lines).
handles = [Patch(facecolor=c, edgecolor='0.4', label=l)
           for c, l in zip(BIN_COLORS, BIN_LABELS)]
if SHOW_NODATA_HATCH:
    handles.append(Patch(facecolor=NODATA_FACE, hatch='////', edgecolor=NODATA_HATCH_EDGE,
                         label='no data (crop not reported / outside ICRISAT coverage)'))
fig.legend(handles=handles, loc='outside lower center', ncol=3)
pc.save_figure(fig, f'fig_discrepancy_map_{ANCHOR_YEAR}', fig_dir=OUT_DIR)   # diagnostic; not in the paper
plt.show()


# %% [markdown]
# ## 14. Seam consistency (2016 vs 2017)
#
# Does our 2018 value join smoothly to ICRISAT's last years? We compare national
# ratios `ours/ICRISAT` at 2016 and 2017 — if 2017 is preliminary it will show a
# larger/odd ratio, in which case 2016 is the better calibration anchor.
#

# %%
# Seam consistency: compare national ours/ICRISAT ratios at 2015/2016/2017.
# A well-joined series has ratio ~ stable across these years; if 2017 is
# preliminary it shows an odd ratio, which is why ANCHOR_YEAR=2016 is preferred.
seam_rows = []
for crop in sorted(set(icrisat_long.crop)):
    for vt_col, icr_vt in [('area', 'area'), ('production', 'production')]:
        o = wide_primary[wide_primary.crop == crop].groupby('year')[vt_col].sum(min_count=1)
        i = (icrisat_long[(icrisat_long.crop == crop) & (icrisat_long.var_type == icr_vt)]
             .groupby('year')['value'].sum(min_count=1))
        rec = {'crop': crop, 'var_type': icr_vt}
        for y in [2015, 2016, 2017]:
            ov = o.get(y, np.nan); iv = i.get(y, np.nan)
            rec[f'ratio_{y}'] = ov / iv if iv else np.nan   # ours/ICRISAT national ratio at year y
        rec['ours_2018'] = o.get(2018, np.nan)              # first extension year, for eyeballing the join
        seam_rows.append(rec)
seam = pd.DataFrame(seam_rows)
seam.to_csv(OUT_DIR / 'seam_consistency.csv', index=False)
print('National ours/ICRISAT ratio at the seam (area):')
display(seam[seam.var_type == 'area'][['crop', 'ratio_2015', 'ratio_2016', 'ratio_2017']]
        .round(3))
print('Median |1-ratio| over crops (area): '
      f"2016={ (seam[seam.var_type=='area']['ratio_2016']-1).abs().median():.3f}, "
      f"2017={ (seam[seam.var_type=='area']['ratio_2017']-1).abs().median():.3f}")


# %% [markdown]
# ## 15. Calibration / splice (parameterized — decide after validation)
#
# `SPLICE_MODE='raw'` appends our 2018-2021 as-is. `'calibrated'` scales our years
# by a per-crop factor `c = ICRISAT_anchor / ours_anchor` learned at
# `CALIB_ANCHOR` (default 2016), so the series joins with no level jump. **Flip
# the switch only after reviewing §11-§14.**
#

# %%
# SPLICE IS DEFERRED. SPLICE_MODE, CALIB_ANCHOR and CALIB_LEVEL are set in the
# parameters cell at the top; 'raw' (the release) appends our years untouched.

def compute_calibration(level, anchor):
    '''Per-crop (or per-crop-district) factor c = ICRISAT_anchor / ours_anchor,
    so that multiplying ours by c reproduces ICRISAT exactly at the anchor year
    and the spliced series joins with no level jump. Computed on AREA.'''
    o = wide[wide.year == anchor]
    i = icrisat_long[(icrisat_long.var_type == 'area') & (icrisat_long.year == anchor)]
    if level == 'crop_national':
        # One factor per crop from national anchor-year totals.
        on = o.groupby('crop')['area'].sum(min_count=1)
        ino = i.groupby('crop')['value'].sum(min_count=1)
        return (ino / on).rename('factor').reset_index()
    elif level == 'crop_district':
        # One factor per (district, crop) from anchor-year district totals.
        j = (o[['Dist Code', 'crop', 'area']]
             .merge(i[['Dist Code', 'crop', 'value']], on=['Dist Code', 'crop']))
        j['factor'] = j['value'] / j['area']
        return j[['Dist Code', 'crop', 'factor']]
    raise ValueError(level)

if SPLICE_MODE == 'calibrated':
    factors = compute_calibration(CALIB_LEVEL, CALIB_ANCHOR)
    print(f'calibration factors ({CALIB_LEVEL} @ {CALIB_ANCHOR}):')
    display(factors.head())
else:
    factors = None
    print('SPLICE_MODE=raw — no calibration applied')


# %% [markdown]
# ## 16. Build the final wide ICRISAT-style file
#
# Pivot our 2018-2021 product to the exact ICRISAT wide schema (each crop's AREA
# / PRODUCTION / YIELD columns, the three sorghum families, potato/onion area
# only), attach district metadata, and concatenate ICRISAT's untouched 1966-2017
# rows. Unmapped ICRISAT crop columns pass through ≤2017 and are NaN for the new
# years; `NO_GEOMETRY_CODES` districts get no new rows.
#

# %%
# Take only the extension years for splicing; ICRISAT owns everything <=2017.
ext_wide = wide[wide.year.between(EXT_MIN, EXT_MAX)].copy()
if SPLICE_MODE == 'calibrated':
    # Multiply area + production by the per-crop (or per-district-crop) factor;
    # crops with no learned factor pass through unchanged (factor 1.0).
    if CALIB_LEVEL == 'crop_national':
        ext_wide = ext_wide.merge(factors, on='crop', how='left')
    else:
        ext_wide = ext_wide.merge(factors, on=['Dist Code', 'crop'], how='left')
    ext_wide['factor'] = ext_wide['factor'].fillna(1.0)
    for c in ['area', 'production']:
        ext_wide[c] = ext_wide[c] * ext_wide['factor']
    # Yield must be re-derived AFTER scaling so it stays consistent with the
    # calibrated area/production (yield itself is never scaled directly).
    both = ext_wide['area'].gt(0) & ext_wide['production'].notna()
    ext_wide['yield_kg_ha'] = np.where(
        both, ext_wide['production'] * 1000.0 / ext_wide['area'], np.nan)
    ext_wide['area_icr'] = ext_wide['area'] * AREA_TO_ICR
    ext_wide['prod_icr'] = ext_wide['production'] * PROD_TO_ICR
    ext_wide['yield_icr'] = ext_wide['yield_kg_ha']
    ext_wide.loc[ext_wide['crop'].isin(AREA_ONLY_CROPS), ['prod_icr', 'yield_icr']] = np.nan

# ICRISAT reports sugarcane production and yield as gur (jaggery), while StableBound-India
# reports them as cane. Gur is about a tenth of cane by weight, the same factor the paper and
# the comparison figures use (ICR_SCALED). The spliced years are divided by that factor so the
# extension continues ICRISAT's units. Before this conversion the extension's national
# sugarcane production jumped from about 37 to about 399 million tonnes at 2018. Area is the
# same in both records and is not converted.
GUR_FACTOR = ICR_SCALED['sugarcane']
is_sugarcane = ext_wide['crop'] == 'sugarcane'
ext_wide.loc[is_sugarcane, ['prod_icr', 'yield_icr']] /= GUR_FACTOR

# Long -> exact ICRISAT-named value columns -> wide, one row per (Dist Code, Year).
ext_long = to_metric_long(ext_wide)
ext_pivot = ext_long.pivot_table(index=['Dist Code', 'year'],
                                 columns='icr_column', values='value',
                                 aggfunc='sum').reset_index()
ext_pivot = ext_pivot.rename(columns={'year': 'Year'})

# Attach district metadata, then reindex to the FULL ICRISAT column set so the
# extension rows have the identical schema. Unmapped ICRISAT crop columns become
# NaN for the new years (we only produce the 19 mapped crops).
ext_pivot = ext_pivot.merge(dist_meta.reset_index(), on='Dist Code', how='left')
ext_full = ext_pivot.reindex(columns=icrisat_wide.columns)

# Match ICRISAT's reporting precision on the spliced rows: 2 decimal places for
# area, production, and yield (ICRISAT's own convention). History stays as-is.
for c in ext_full.columns:
    if c.endswith((ICR_AREA_SUFFIX, ICR_PROD_SUFFIX, ICR_YIELD_SUFFIX)):
        ext_full[c] = ext_full[c].round(2)

# Concatenate ICRISAT's <=2017 history UNTOUCHED with our spliced extension rows;
# sort so each district's years are contiguous. NO_GEOMETRY_CODES districts get
# no extension rows (they appear only in the history half).
icrisat_hist = icrisat_wide[icrisat_wide.Year <= ICRISAT_MAX]
extended = pd.concat([icrisat_hist, ext_full], ignore_index=True)
extended = extended.sort_values(['Dist Code', 'Year']).reset_index(drop=True)

out_path = OUT_DIR / f'icrisat_extended_1966_{EXT_MAX}_{SPLICE_MODE}.csv'
extended.to_csv(out_path, index=False)
print(f'wrote {out_path.name}: {extended.shape}, '
      f'years {extended.Year.min()}-{extended.Year.max()}')
print(f'  new rows (>{ICRISAT_MAX}): {(extended.Year > ICRISAT_MAX).sum():,} '
      f'(expect ~{len(codes_shp)} districts x {EXT_MAX - EXT_MIN + 1} years)')

# Metadata sidecar.
meta = dict(source='stable@1997', method='pure_area_weighting',
            normalize='source', splice_mode=SPLICE_MODE,
            calib_anchor=int(CALIB_ANCHOR), calib_level=CALIB_LEVEL,
            overlap=list(OVERLAP), extension=[EXT_MIN, EXT_MAX],
            year_convention='agricultural year as in ICRISAT (July-June, first calendar '
                            'year); Rabi and Summer harvests moved back one year',
            annual_collapse='sum of every season row incl. Whole Year (stage 05 guarantees '
                            'no district reports both seasonally and annually in one year)',
            no_geometry_codes=[int(c) for c in NO_GEOMETRY_CODES],
            sugarcane_units=(f'gur, as ICRISAT reports it: StableBound-India cane production and '
                             f'yield divided by {GUR_FACTOR} for {EXT_MIN}-{EXT_MAX}'),
            n_stable_low_coverage=int((cov_stable < 0.98).sum()))
with open(OUT_DIR / 'extension_metadata.json', 'w') as f:
    json.dump(meta, f, indent=2)
print('metadata written.')


# %% [markdown]
# ## 17. Export confirmation

# %%
for p in sorted(OUT_DIR.iterdir()):
    print(f'{p.name:42s}  {p.stat().st_size/1024:9.1f} KB')


# %%
# The two paper figures were copied to the manuscript's file names
# (ICRISAT_{area,production}_comparison.*) by _plot_config.save_figure when
# section 11 ran; the mapping lives in _plot_config.PAPER_FIGURES.
print('paper copies:', sorted(p.name for p in pc.FIG_DIR.glob('ICRISAT_*_comparison.*')))
