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
# # The base-year trade-off: data points and polygons for every base year
#
# Produces `base_year_tradeoff.png` (`fig:base_year_tradeoff`), the figure behind the
# Usage Notes' sentence that a later base year buys a finer mesh and pays in record
# length. For every base year $B$ from the product's base year (1998) to 2022 the stable product for $B$–2022 was
# built (`analysis/base_year_tradeoff.py`, one stage-06 run each) and counted.
#
# **What is counted.** A data point is one area or production value: one stable
# polygon, one harvest year, one season, one crop, one of the two reported
# quantities. Yield rows are derived from those and are not counted. This is the
# `\NstabilizedRows` definition, applied to each base year's product.
#
# **Why it is not polygons times years.** Pooling changes which cells exist. Two
# districts that must be pooled from the base year report as one polygon; from a base year
# after their split they report as two. So the count can rise with a later base year
# even though the window shrinks by a year. The dashed line isolates the effect: the
# base-year mesh restricted to the same years, which is what a user gets by keeping the
# coarsest product and simply starting later.

# %% [markdown]
# ## 1. Setup & constants

# %%
# %matplotlib inline
import json
import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

try:
    _START = Path(__file__).resolve().parent
except NameError:                                  # notebook: no __file__
    _START = Path.cwd().resolve()
REPO = next(p for p in (_START, *_START.parents)
            if (p / "pipeline" / "_paths.py").exists())
sys.path.insert(0, str(REPO / 'pipeline'))
sys.path.insert(0, str(REPO / 'figures'))
import _plot_config as pc   # noqa: E402  (applies the shared figure style on import)
from _window import BASE_YEAR, RELEASE_END  # noqa: E402

# Produced by analysis/base_year_tradeoff.py (about 35 s per base year); not regenerated here.
TRADEOFF_CSV = REPO / 'out' / 'analysis' / 'base_year_tradeoff' / 'base_year_tradeoff.csv'

OUT_DIR = REPO / 'out' / 'figures' / 'base_year_tradeoff_plot'   # this script's own folder
OUT_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## Parameters you may want to change
#
# Style comes from `figures/_plot_config.py`; nothing here sets rcParams.

# %%
FIG_WIDTH = pc.W_MID                                             # placed at 12 cm in the manuscript
FIG_HEIGHT = pc.W_MID * 0.46                                     # EDIT
XTICK_STEP = 5                                                   # EDIT: base-year tick spacing
LINES = {
    'product':   pc.Line('Product built at the base year', color=pc.C_OURS, marker='o', ms=pc.MARKER_REF, lw=pc.LINE_OURS),
    'base_mesh': pc.Line(f'{BASE_YEAR} mesh, same years', color=pc.C_SEAM, ls='--', lw=pc.LINE_GUIDE),   # the first base year's mesh, years >= B
    'polygons':  pc.Line('Stable polygons with statistics', color=pc.C_OURS, marker='o', ms=pc.MARKER_REF, lw=pc.LINE_OURS),
    'ceiling':   pc.Line('Present-day districts', color=pc.C_SEAM, ls=':', lw=pc.LINE_GUIDE),
}
# --- paper wording (2026-12-11) --- the manuscript's figure (Overleaf, 2026-09-16) carries Michael's
# legend labels, which existed only in the Jupyter twin and were lost; restored here so the paper
# figure is reproducible.
LINES['product'].label = 'Base year $t_0$'
LINES['base_mesh'].label = f'Base year {BASE_YEAR}'
LINES['polygons'].label = 'Stable polygons\nwith statistics'
LINES['ceiling'].label = 'Modern districts'
# --- end paper wording ---
pc.lines_table(LINES)

# %% [markdown]
# ## 2. Load the counts

# %%
if not TRADEOFF_CSV.exists():
    raise SystemExit(f"base-year counts not found: {TRADEOFF_CSV}\n"
                     "  regenerate with: python analysis/base_year_tradeoff.py  (about 15 min)")
table = pd.read_csv(TRADEOFF_CSV)
assert table['base_year'].iloc[0] == BASE_YEAR, table['base_year'].iloc[0]
assert (table['n_years'] == RELEASE_END - table['base_year'] + 1).all()
print(table[['base_year', 'n_years', 'n_data_points', 'n_data_points_base_mesh',
             'n_polygons_with_stats', 'n_matched_units']].to_string(index=False))

# %% [markdown]
# ## 3. Draw
#
# Panel (a): data points in the product built at each base year, against the first
# base year's mesh over the same years. Panel (b): stable polygons carrying statistics,
# with the number of present-day districts (shapefile features matched to a unit) as the
# ceiling no base year can pass.

# %%
fig, (ax_points, ax_polys) = plt.subplots(1, 2, figsize=(FIG_WIDTH, FIG_HEIGHT), layout='constrained')
years = table['base_year']

LINES['product'].plot(ax_points, years, table['n_data_points'])
LINES['base_mesh'].plot(ax_points, years, table['n_data_points_base_mesh'])
ax_points.set_ylabel('Data points\n(area and production values)')
ax_points.yaxis.set_major_formatter(FuncFormatter(pc.format_thousands))
ax_points.set_ylim(bottom=0)
ax_points.legend(loc='lower left', frameon=False)

LINES['polygons'].plot(ax_polys, years, table['n_polygons_with_stats'])
LINES['ceiling'].plot(ax_polys, years, table['n_matched_units'])
ax_polys.set_ylabel('Stable polygons')
ax_polys.set_ylim(bottom=0)
ax_polys.legend(loc='lower right', frameon=False)

for ax, letter in ((ax_points, 'a'), (ax_polys, 'b')):
    ax.set_xlabel('Base year')
    ax.set_xticks(range(int(years.min()), int(years.max()) + 1, XTICK_STEP))
    ax.set_xlim(years.min() - 0.5, years.max() + 0.5)
    pc.panel_label(ax, letter)

pc.save_figure(fig, 'base_year_tradeoff', fig_dir=OUT_DIR, lines=LINES)   # the paper figure
plt.show()

# %% [markdown]
# ## 4. Numbers for the caption and the text

# %%
first, last = table.iloc[0], table.iloc[-1]
peak = table.loc[table['n_data_points'].idxmax()]
half = table[table['n_data_points'] <= first['n_data_points'] / 2]
numbers = {
    'source': str(TRADEOFF_CSV),
    'first_base_year': int(first['base_year']), 'last_base_year': int(last['base_year']), 'end_year': int(RELEASE_END),
    'n_data_points_first': int(first['n_data_points']), 'n_data_points_last': int(last['n_data_points']),
    'n_polygons_first': int(first['n_polygons_with_stats']), 'n_polygons_last': int(last['n_polygons_with_stats']),
    'n_modern_units': int(first['n_modern_units']), 'n_matched_units': int(first['n_matched_units']),
    'peak_base_year': int(peak['base_year']), 'n_data_points_peak': int(peak['n_data_points']),
    'base_year_half_data_points': int(half['base_year'].iloc[0]) if len(half) else None,
    # Base years whose product carries MORE data points than the year before: the mesh
    # effect outrunning the lost year.
    'base_years_gaining_points': [int(y) for y, d in zip(years[1:], table['n_data_points'].diff()[1:]) if d > 0],
}
numbers_path = OUT_DIR / 'numbers.json'
numbers_path.write_text(json.dumps(numbers, indent=2) + '\n')
print(json.dumps(numbers, indent=2))
print(f'\nwrote {numbers_path}')
