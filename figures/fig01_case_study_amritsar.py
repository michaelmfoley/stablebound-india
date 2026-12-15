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
# # Figure 1 — Amritsar case study
#
# Figure 1 — Amritsar case study.
#
# Ported from the authors' earlier case-study script.
# Logic unchanged; the inputs now come from this pipeline rather than from an
# absolute path into one checkout, and figures land in ``out/figures``.
#
#
#
# Only the Amritsar case is active. Surguja and Karimnagar remain commented out in
# CASE_STUDIES, as in the original, and neither appears in the manuscript.
#
# Reproduces `fig:case_study_amritsar` and the inflation percentages quoted in
# the manuscript's case-study section.

# %% [markdown]
# ## 1. Setup and case definition

# %%
import json
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

import _plot_config as pc   # applies the shared figure style on import

# ── Data source ──────────────────────────────────────────────────────
# Naive and stable series are read from the current StableBound India
# regression artifacts (the same data the paper's breakpoint notebooks
# consume) rather than the legacy StableBoundary / ag_stats_combined.csv
# path. These prepared/aggregated files bake in the U2/U6 FNID fixes
# (2026-06-05); the old in-code name->ID matcher did not.
#   _prepared/stats_long.csv   -> naive series (per unit_id)
#   _out/stats_aggregated.csv  -> stable series (per stable_id)
#   _out/remap.json            -> unit_id -> stable_id
#   _prepared/{baseline,lineage}.csv -> name -> unit_id resolution
# Inputs come from THIS pipeline (stages 05 and 06). The original hardcoded an
# absolute path into one checkout of the stablebound regression tree.
# Find the repo without depending on the working directory. `__file__` exists
# when this file runs as a script; a notebook cell has none, so fall back to the
# cwd and walk up until the marker is found. That makes this work run as
# `python figures/fig01_case_study_amritsar.py` from the repo root, as a
# notebook executed in place, or from any other directory.
try:
    _START = Path(__file__).resolve().parent
except NameError:                                  # notebook: no __file__
    _START = Path.cwd().resolve()
REPO = next(p for p in (_START, *_START.parents)
                  if (p / "pipeline" / "_paths.py").exists())
PREPARED = REPO / "out" / "05_model_inputs"
OUT = REPO / "out" / "06_stabilized"

import sys as _sys
_sys.path.insert(0, str(REPO / 'pipeline'))
from _window import PUB_END, PUB_START   # single source for the year window

# %% [markdown]
# ## Parameters you may want to change
#
# Style (font, sizes, colours, widths) comes from `figures/_plot_config.py`;
# nothing here sets rcParams. Lines elsewhere meant to be edited by hand carry
# an `# EDIT:` tag.

# %%
# All case studies are Rice x Kharif. CROP is the lowercased crop token in the
# `variable` column (e.g. rice_area_ha, rice_production_mt).
CROP = "rice"                                                  # EDIT
SEASON = "Kharif"                                              # EDIT
# Analysis window, from pipeline/_window.py (1998-2022): 1997 has no Rabi.
MIN_YEAR, MAX_YEAR = PUB_START, PUB_END

# The figure: three stacked panels at the width the manuscript places it (12 cm).
FIG_WIDTH = pc.W_MID
FIG_HEIGHT = pc.W_MID * 1.05                          # EDIT: taller/shorter panels
LEGEND_LOC = 'best'                                            # EDIT
# --- Lines: one entry per drawn series. show=False hides it in all three panels;
#     edit the fields to restyle. Later, in any cell:  LINES['gap'].show = False
LINES = {
    'ours':  pc.Line('StableBound-India', color=pc.C_OURS, lw=pc.LINE_OURS, marker='o', ms=2, zorder=3),
    'naive': pc.Line('Name-matched', color=pc.C_NAIVE, lw=pc.LINE_NAIVE, marker='s', ms=2, zorder=3),
    'gap':   pc.Line(None, color=pc.C_FILL, alpha=0.10, zorder=1),               # shading between the two series   # EDIT: alpha
    'split': pc.Line('Split (year)', color=pc.C_SPLIT, ls='--', lw=pc.LINE_GUIDE, alpha=0.6, zorder=2),   # the year is filled in per case
}
pc.lines_table(LINES)

# ── Case study definitions ──
# data_drop_years: the year(s) when the area actually drops in the DES data
# (may differ from the lineage event year). Only Amritsar is drawn; the
# manuscript shows one case.
CASE_STUDIES = [                                                # EDIT: uncomment a case to draw it
    {
        'name': 'Amritsar',
        'title': 'Amritsar (Punjab)',
        'states': ['Punjab'],
        'stable_states': ['Punjab'],
        'data_drop_years': [2006],
        'lineage_years': [2006],
        'description': 'Split into 2 districts in 2006 (Tarn Taran carved out)',
    },
    # {
    #     'name': 'Surguja',
    #     'title': 'Surguja (Chhattisgarh)',
    #     'states': ['Chhattisgarh', 'Madhya Pradesh'],
    #     'stable_states': ['Madhya Pradesh'],  # 1997 base = pre-CG
    #     'data_drop_years': [2011],
    #     'lineage_years': [2011, 2012],
    #     'description': 'Serial split: 2011 and 2012, creating 4 children',
    # },
    # {
    #     'name': 'Karimnagar',
    #     'title': 'Karimnagar (Telangana)',
    #     'states': ['Telangana', 'Andhra Pradesh'],
    #     'stable_states': ['Andhra Pradesh'],  # 1997 base = pre-TG
    #     'data_drop_years': [2016],
    #     'lineage_years': [2016],
    #     'description': 'Split into 6 districts in 2016 (Telangana reorganization)',
    # },
    # {
    #     'name': 'Raipur',
    #     'title': 'Raipur (Chhattisgarh)',
    #     'states': ['Chhattisgarh', 'Madhya Pradesh'],
    #     'stable_states': ['Madhya Pradesh'],
    #     'data_drop_years': [2011],
    #     'lineage_years': [1998, 2012],
    #     'description': 'DES reported pre-split area until 2011; then -69% drop',
    # },
    # {
    #     'name': 'Nalgonda',
    #     'title': 'Nalgonda (Telangana)',
    #     'states': ['Telangana', 'Andhra Pradesh'],
    #     'stable_states': ['Andhra Pradesh'],
    #     'data_drop_years': [2016],
    #     'lineage_years': [2016],
    #     'description': 'Split into 3 districts in 2016',
    # },
]

# %% [markdown]
# ## 2. Resolving the district to lineage and stable ids

# %%
def _annualize(df):
    """Collapse long-form rows (year, variable, value) for one series into a
    year-indexed frame with area, production, yield. Assumes rows already
    filtered to a single (crop, season, unit-set)."""
    area = (df[df['variable'] == f'{CROP}_area_ha']
            .groupby('year')['value'].sum(min_count=1).rename('area'))
    prod = (df[df['variable'] == f'{CROP}_production_mt']
            .groupby('year')['value'].sum(min_count=1).rename('production'))
    series = pd.concat([area, prod], axis=1).reset_index()
    # Yield is DERIVED, not read: the source's reported yield does not always
    # agree with its own area and production, and this figure is about the
    # series this dataset publishes.
    series['yield'] = np.where(series['area'] > 0,
                               series['production'] / series['area'], np.nan)
    series = series[(series['year'] >= MIN_YEAR) & (series['year'] <= MAX_YEAR)]
    return series.sort_values('year').reset_index(drop=True)


def resolve_ids(baseline, lineage, remap, district_name, states):
    """Simulate a name-matcher against the current data: find every unit_id
    that ever carried this district name in these states (1991 baseline +
    lineage parents/children), and the stable group they belong to.

    Returns (naive_ids: set[str], stable_id: str | None).
    """
    name_l = district_name.lower()
    states_l = {s.lower() for s in states}

    def _hits(df, name_col, coarse_col, id_col):
        """Ids whose name CONTAINS the district name and whose state matches.

        Substring, not equality, because the same district appears as "Amritsar"
        and "Amritsar (PB)" across the sources. The state test is what keeps that
        loose match from picking up a same-named district elsewhere.
        """
        matches = (df[name_col].astype(str).str.lower().str.contains(name_l, na=False)
                   & df[coarse_col].astype(str).str.lower().isin(states_l))
        return set(df.loc[matches, id_col])

    naive_ids = (
        _hits(baseline, 'name', 'coarse_name', 'unit_id')
        | _hits(lineage, 'parent_name', 'parent_coarse_name', 'parent_id')
        | _hits(lineage, 'child_name', 'child_coarse_name', 'child_id')
    )

    # Stable group: map each name-matched unit_id through remap. They should
    # all agree; if not, take the most common (the modern district's group).
    stable_ids = [remap.get(uid) for uid in naive_ids if remap.get(uid)]
    if not stable_ids:
        print(f"  WARNING: no stable group found for {district_name}")
        return naive_ids, None
    stable_id = max(set(stable_ids), key=stable_ids.count)
    if len(set(stable_ids)) > 1:
        print(f"  NOTE: {district_name} name-matched ids span multiple stable "
              f"groups {sorted(set(stable_ids))}; using {stable_id}")
    return naive_ids, stable_id

# %% [markdown]
# ## 3. Building the naive and stable series
#
# The naive series is name-matched, the stable series comes from the harmonised
# product. The gap between them is the artifact the paper is about.

# %%
def get_naive_series(stats_long, naive_ids):
    """Naive name-matched series: the union of all rows filed under any
    unit_id sharing the district name -- the artifact a name-matcher creates
    by treating a split parent and its same-named child as one unit."""
    df = stats_long[
        (stats_long['season'] == SEASON)
        & stats_long['unit_id'].isin(naive_ids)
    ]
    return _annualize(df)


def get_stable_series(stats_agg, stable_id):
    """Stable-boundary series: the aggregated group containing this district
    (recombines the split children back into one continuous unit)."""
    if stable_id is None:
        return pd.DataFrame(columns=['year', 'area', 'production', 'yield'])
    df = stats_agg[
        (stats_agg['season'] == SEASON)
        & (stats_agg['stable_id'] == stable_id)
    ]
    return _annualize(df)

# %% [markdown]
# ## 4. The figure

# %%
def plot_case_study(case, naive_ts, stable_ts):
    """Create a 3-panel figure for one case study district."""

    fig, axes = plt.subplots(3, 1, figsize=(FIG_WIDTH, FIG_HEIGHT), sharex=True,
                             layout='constrained')

    panels = [
        ('area', 'Area planted (ha)'),
        ('production', 'Production (MT)'),
        ('yield', 'Yield (MT/ha)'),
    ]

    for ax, (col, ylabel) in zip(axes, panels):
        # This record in black, name matching in red: the paper's colour roles
        # (LINES, parameters cell).
        LINES['ours'].plot(ax, stable_ts['year'], stable_ts[col])
        LINES['naive'].plot(ax, naive_ts['year'], naive_ts[col])
        
        # # Overlay the log-linear trend used for detrending, so you can
        # # sanity-check it against the actual series
        # for ts, color in [(stable_ts, pc.C_STABLE), (naive_ts, pc.C_NAIVE)]:
        #     d = ts[['year', col]].dropna()
        #     d = d[d[col] > 0]
        #     if len(d) < 3:
        #         continue
        #     coeffs = np.polyfit(d['year'], np.log(d[col]), deg=1)
        #     trend = np.exp(np.polyval(coeffs, d['year']))
        #     ax.plot(d['year'], trend, color=color, linewidth=1.0,
        #             linestyle=':', alpha=0.7, zorder=2)

        # Shade the gap
        merged = pd.merge(
            naive_ts[['year', col]].rename(columns={col: 'naive'}),
            stable_ts[['year', col]].rename(columns={col: 'stable'}),
            on='year', how='inner'
        )
        if len(merged) > 0:
            LINES['gap'].fill(ax, merged['year'], merged['naive'], merged['stable'])

        # The split year(s): where the name-matched series actually drops.
        for i, yr in enumerate(case['data_drop_years']):
            LINES['split'].vline(ax, yr, label=f'Split ({yr})' if i == 0 else None)

        ax.set_ylabel(ylabel)
        if col in ('area', 'production'):
            ax.yaxis.set_major_formatter(FuncFormatter(pc.format_thousands))

        # Set y lower limit to 0 for area and production
        if col in ('area', 'production'):
            ax.set_ylim(bottom=0)

    # Legend on the top panel only; no in-figure title (the caption names the
    # district and the split).
    axes[0].legend(loc=LEGEND_LOC)

    axes[-1].set_xlabel('Year')
    axes[-1].set_xlim(MIN_YEAR - 1, MAX_YEAR + 1)

    for i, ax in enumerate(axes):
        pc.panel_label(ax, chr(97 + i))
    return fig

# --- ported from the Jupyter twin (2026-12-10) --- Michael's section, written in the .ipynb on
# 2026-11-18 and never saved back to this file; it prints the shifts the manuscript types by hand
# (Sect. 2.1: area -48%, production -46% at the 2006 split; yield drift 9% by 2022). The twin's
# scratch cell `test = np.array([1,2,3,4,5]); test[:-1]` was not ported. Section numbers 5-7 follow the twin.
# %% [markdown]
# ## 5. How much do the area, production, and yield for Amritsar shift?
# Calculates the drop in production and area, as well as the final yield drift between name-matched Amritsar and StableBound-India Amritsar.

# %%
def calculate_diffs(case, naive_ts, stable_ts):
    """Year-on-year % change in the name-matched series and the yield gap
    between the two series, keyed by year."""
    merged = pd.merge(naive_ts, stable_ts, on='year', suffixes=('_naive', '_stable'))
    return pd.DataFrame({
        'year': merged['year'],
        # pct_change = change into this year from the previous one,
        'naive_area_change': merged['area_naive'].pct_change(fill_method=None) * 100,
        'naive_production_change': merged['production_naive'].pct_change(fill_method=None) * 100,

        #look at the yield difference between the two series, expressed as a percentage of the naive yield
        'final_yield_diff': (merged['yield_naive'] - merged['yield_stable']) / merged['yield_naive'] * 100,
    })
# --- end ported section ---

# %% [markdown]
# ## 6. Detrended variance
#
# The quantity behind the manuscript's inflation percentages.

# %%
def detrended_variance(series, col, log=True):
    """OLS-detrend `col` against year; return (variance, std) of the residuals.

    Detrending first is the point: a district's raw variance is dominated by its
    long-run growth, so comparing raw variances would mostly compare trends. What
    the figure needs is the scatter AROUND the trend, which is where a boundary
    change shows up as a step.

    `log=True` fits the trend in log space, making the residuals proportional --
    appropriate because a 10% wobble on a large district and a small one are the
    same kind of event.
    """
    points = series[['year', col]].dropna()
    # log() of a zero or a negative is -inf/NaN, which would poison the fit
    # silently. Drop them instead.
    points = points[points[col] > 0] if log else points
    years = points['year'].values.astype(float)
    values = (np.log(points[col].values.astype(float)) if log
              else points[col].values.astype(float))
    # polyfit(deg=1) then polyval gives the fitted line at each year; the
    # residual is what the trend does not explain.
    residuals = values - np.polyval(np.polyfit(years, values, deg=1), years)
    # ddof=1: this is a sample of years, not the population of all years.
    return np.var(residuals, ddof=1), np.std(residuals, ddof=1)

# %% [markdown]
# ## 7. Run

# %%
def main():
    print("Loading prepared / aggregated artifacts...")
    baseline = pd.read_csv(PREPARED / 'baseline.csv', dtype=str)
    lineage = pd.read_csv(PREPARED / 'lineage.csv', dtype=str)
    stats_long = pd.read_csv(PREPARED / 'crop_stats_long.csv', low_memory=False)
    stats_agg = pd.read_csv(OUT / 'stats_aggregated.csv', low_memory=False)
    with open(OUT / 'remap.json') as f:
        remap = json.load(f)
    print(f"  stats_long: {len(stats_long):,} rows | "
          f"stats_aggregated: {len(stats_agg):,} rows | "
          f"remap: {len(remap):,} entries")

    # Collected so the manuscript's sigmas have a file behind them rather
    # than existing only as stdout from a script someone ran once.
    numbers = {}

    for case in CASE_STUDIES:
        print(f"\n--- {case['title']} ---")

        naive_ids, stable_id = resolve_ids(
            baseline, lineage, remap, case['name'], case['states'])
        print(f"  name-matched unit_ids: {sorted(naive_ids)}  "
              f"-> stable_id {stable_id}")

        naive_ts = get_naive_series(stats_long, naive_ids)
        print(f"  Naive: {len(naive_ts)} years, area range: "
              f"{naive_ts['area'].min():,.0f} - {naive_ts['area'].max():,.0f}")

        stable_ts = get_stable_series(stats_agg, stable_id)
        print(f"  Stable: {len(stable_ts)} years, area range: "
              f"{stable_ts['area'].min():,.0f} - {stable_ts['area'].max():,.0f}")

        if len(naive_ts) < 5 or len(stable_ts) < 5:
            print("  SKIPPING: insufficient data")
            continue

        case_numbers = {}
        for col in ('area', 'production', 'yield'):
            naive_var, naive_std = detrended_variance(naive_ts, col)
            stable_var, stable_std = detrended_variance(stable_ts, col)
            ratio = naive_std / stable_std
            print(f"{col:>10}: naive_std={naive_std:.4f}  stable_std={stable_std:.4f}  "
                f"ratio={ratio:.2f}")
            case_numbers[col] = {
                'sigma_naive': round(float(naive_std), 4),
                'sigma_stable': round(float(stable_std), 4),
                'ratio': round(float(ratio), 3),
                'inflation_pct': round(float((ratio - 1) * 100), 1),
            }
        numbers[case['name']] = {
            'stable_id': stable_id,
            'naive_unit_ids': sorted(naive_ids),
            'split_years': case['data_drop_years'],
            'metrics': case_numbers,
        }
        # --- ported from the Jupyter twin (2026-12-10) --- the shifts the manuscript quotes
        diffs = calculate_diffs(case, naive_ts, stable_ts)
        split_year = case['data_drop_years'][0]          # 2006, from the case definition
        picked = diffs[diffs['year'].isin([split_year, diffs['year'].max()])]
        print(picked.to_string(index=False, float_format="{:,.2f}".format))
        # --- end ported section ---
        # --- the quoted shifts, written to the numbers file (2026-12-15) --- why: Sect. 2 of
        # the paper types these by hand (area -48%, production -46% at the 2006 split, "a step
        # larger than any other year-to-year change", yield "under 1%" at the split, a 9% yield
        # drift by 2022); the file lets a rerun be checked against them. The naive yield's own
        # change at the split is added beside the gap that `calculate_diffs` reports, because
        # "yield changes by under 1%" can be read as either.
        at_split = diffs.set_index('year').loc[split_year]
        last_year = int(diffs['year'].max())
        others = diffs[diffs['year'] != split_year]
        naive_yield = naive_ts.set_index('year')['yield']
        numbers[case['name']]['shifts'] = {
            'split_year': int(split_year),
            'naive_area_change_pct': round(float(at_split['naive_area_change']), 2),
            'naive_production_change_pct': round(float(at_split['naive_production_change']), 2),
            'naive_yield_change_pct': round(float(naive_yield.pct_change().loc[split_year] * 100), 2),
            'yield_gap_at_split_pct': round(float(at_split['final_yield_diff']), 2),
            'largest_other_area_change_pct': round(float(others['naive_area_change'].abs().max()), 2),
            'last_year': last_year,
            'yield_gap_last_year_pct': round(float(diffs.set_index('year').loc[last_year, 'final_yield_diff']), 2),
        }

        fig = plot_case_study(case, naive_ts, stable_ts)
        fname = f"part1_case_study_{case['name'].lower()}"
        pc.save_figure(fig, fname, lines=LINES)
        plt.close(fig)

    out_json = pc.FIG_DIR / 'fig01_case_study_numbers.json'
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, 'w') as fh:
        json.dump(numbers, fh, indent=2)
    print(f"\n  wrote {out_json}")
    print("  The manuscript quotes sigma_A/sigma_P for Amritsar from these.")

        # The manuscript includes this as figures/part1_case_study_amritsar.png
        # (the manuscript's figure label), which happens to match the generated name -- unlike the ICRISAT
        # and data-summary figures, no rename is needed here.


if __name__ == '__main__':
    main()
