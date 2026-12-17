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
# # National breakpoint rate vs the adaptive-coarsening threshold
#
# Produces `adaptive_coarsening_rate.png` (`fig:breakpoint_rate`), the figure behind
# the manuscript's claim that
#
# > *Total breakpoint rates decline nearly monotonically, meaning that the
# > adaptive boundary tends to average out production shocks across districts.*
#
# **The question the figure answers.** Raw breakpoint counts fall with $q$ for a
# trivial reason: merging polygons leaves fewer series, so fewer total
# breakpoints. That is arithmetic, not evidence. The claim needs the **rate per
# data point**:
#
# $$\text{rate}(\text{crop}, q) = \frac{\sum_d n_{\text{breakpoints}}(d)}{\sum_d n_{\text{years}}(d)}$$
#
# summed over polygons $d$. If merging genuinely averages shocks out, the rate
# falls with $q$. If it merely thins the same shock density across fewer series,
# the lines stay flat. They fall — which is the result the manuscript reports.
#
# ## Why this reads a cache
#
# The counts come from BEAST runs over every crop at every $q$. Regenerating them
# takes 60–90 minutes and the cached posteriors
# are **unseeded**, predating `DEFAULT_MCMC_SEED`. Recomputing here would change
# the numbers for a reason unrelated to this figure, so the cache is the input and
# `analysis/adaptive/` holds the code that regenerates it.
#
# ## Provenance note — the producing code was lost
#
# The shipped figure (`BreakpointRate.png` until 2026-12-16) carries three labels that **neither**
# `_build_adaptive_notebook.py` nor the notebook cell it generates produces:
#
# | element | code on disk | shipped figure |
# |---|---|---|
# | title | `...(top-3 crops, area series)` | `...(top-3 crops by area)` |
# | x-label | `q (adaptive coarsening threshold)` | `q (adaptive coarsening percentile threshold)` |
# | y-label | `Confident breakpoints per polygon-year...` | `Breakpoints per polygon-year...` |
#
# The notebook's own stored output shows the code's labels, so the shipped figure
# came from a later edit that the generator then overwrote — the diverged-generator
# hazard, caught in the act. This notebook keeps the shipped axis labels; the
# title is no longer drawn (since 2026-09-04 no figure carries one: captions do).
# The plotted values reproduce the notebook's stored output exactly.

# %% [markdown]
# ## 1. Setup & constants

# %%
# %matplotlib inline
import json
import os
import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

# Find the repo without depending on the working directory. `__file__` exists
# when this file runs as a script; a notebook cell has none, so fall back to the
# cwd and walk up until the marker is found. That makes this work run as
# `python figures/adaptive_coarsening_rate.py` from the repo root, as a notebook executed in
# place, or from any other directory.
try:
    _START = Path(__file__).resolve().parent
except NameError:                                  # notebook: no __file__
    _START = Path.cwd().resolve()
REPO = next(p for p in (_START, *_START.parents)
                  if (p / "pipeline" / "_paths.py").exists())
sys.path.insert(0, str(REPO / 'pipeline'))
sys.path.insert(0, str(REPO / 'figures'))
from _paths import path_for, resolve_root   # noqa: E402
# --- ICRISAT size marker imports (begin, 2026-12-17) --- why: the marker reads the stable
# boundary and ICRISAT's 1966 districts, to place ICRISAT's mean district size on the q axis.
import geopandas as gpd   # noqa: E402
from _paths import ensure_proj, require   # noqa: E402
from _window import BASE_YEAR   # noqa: E402
ensure_proj()
# --- ICRISAT size marker imports (end) ---
import _plot_config as pc   # noqa: E402  (applies the shared figure style on import)
from _crops import display as crop_label  # noqa: E402

# Cached breakpoint counts. Produced by analysis/adaptive/; not regenerated here.
_ROOT, _LAYOUT = resolve_root(os.environ.get('SBI_DATA_ROOT'))
ADAPTIVE_OUT = Path(os.environ.get('SBI_ADAPTIVE_OUT',
                                   path_for('adaptive_out', _ROOT, _LAYOUT)))
# --- the counts analysis/adaptive_coarsening.py rebuilds (2026-12-17, base-1998 branch) --- why: the
# stored 1997-2022 table was a frozen input; on the 1998 window and base it is rebuilt, seeded.
COUNTS_CSV = REPO / 'out' / 'analysis' / 'adaptive_coarsening' / 'breakpoint_counts.csv'

OUT_DIR = REPO / 'out' / 'figures' / 'adaptive_coarsening_rate'   # this script's own folder
OUT_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## Parameters you may want to change
#
# Style comes from `figures/_plot_config.py`; nothing here sets rcParams.

# %%
# CROPS: which crops to draw, in legend order. The manuscript's figure is the
#   top 3 by area; the cache must contain every crop listed (checked below).
# BP_THRESHOLD: the BEAST posterior cutoff already applied when the cache was
#   built. Stated here for the y-label only -- changing it does NOT recompute.
CROPS = ['sugarcane', 'rice', 'wheat']                           # EDIT
BP_THRESHOLD = 0.9
# The figure: single column (8.3 cm) in the manuscript.
FIG_WIDTH = pc.W_SINGLE
FIG_HEIGHT = pc.W_SINGLE * 0.8                                   # EDIT
CROP_COLOR = dict(zip(CROPS, pc.CROP_COLORS))                    # EDIT: one colour per crop
LEGEND_LOC = 'lower left'                                        # EDIT
# --- Lines: one entry per drawn series. show=False hides it; edit the fields to
#     restyle. CROPS decides WHICH crops are drawn (and feeds the numbers file);
#     this decides HOW. Later, in any cell:  LINES['crop'].lw = 2
LINES = {
    'crop': pc.Line(None, marker='o', ms=pc.MARKER_REF + 0.5, lw=pc.LINE_OURS),   # one per crop in CROPS; colour from CROP_COLOR
    'icrisat_size': pc.Line(None, color=pc.C_SEAM, ls='--', lw=1, zorder=0),   # 2026-12-17: ICRISAT's mean district size on the q axis
}
# 2026-12-16: removed the ICRISAT reference lines (their three LINES entries and the read of
# out/09_breakpoint_comparisons/numbers.json, now out/analysis/matched_event_breakpoints/). They were archived with the ICRISAT extension;
# see archive/README.md. The adaptive curves are unchanged.
pc.lines_table(LINES)

# %% [markdown]
# ## 2. Load the cached counts

# %%
if not COUNTS_CSV.exists():
    raise SystemExit(
        f"cached breakpoint counts not found: {COUNTS_CSV}\n"
        "  Set SBI_ADAPTIVE_OUT (analysis/adaptive_coarsening.py builds a new table; see its docstring).")

counts = pd.read_csv(COUNTS_CSV)
print(f"{COUNTS_CSV.name}: {len(counts):,} rows")
print(f"  crops available: {sorted(counts.crop.unique())}")
print(f"  q values:        {sorted(counts.q.unique())}")

# Fail loudly on a crop the cache lacks rather than quietly drawing fewer lines
# than the title claims -- the title is generated from len(CROPS).
missing_crops = [c for c in CROPS if c not in set(counts.crop)]
if missing_crops:
    raise SystemExit(
        f"CROPS requests {missing_crops}, which the cache does not contain.\n"
        f"  Available: {sorted(counts.crop.unique())}\n"
        "  Extending the figure to more crops needs the cache rebuilt first --\n"
        "  see analysis/adaptive/. Do not silently plot a subset.")

# %% [markdown]
# ## 3. Aggregate to a national rate per crop and threshold
#
# Summing counts and years separately before dividing — not averaging per-polygon
# rates — so each polygon contributes in proportion to how many years it reports.
# A polygon with 3 years of data should not weigh the same as one with 26.

# %%
rates = (
    counts.groupby(['crop', 'q'])
          .agg(n_breakpoints=('n_breakpoints', 'sum'),
               n_polygon_years=('n_years', 'sum'),
               n_polygons=('adaptive_id', 'count'),
               n_polygons_with_data=('n_years', lambda years: int((years > 0).sum())))
          .reset_index()
)
# The ratio of the two SUMS, not the mean of per-polygon ratios -- see above.
rates['rate'] = rates['n_breakpoints'] / rates['n_polygon_years']
# One row per q, one column per crop: the shape the figure plots directly.
rate_by_q = rates.pivot(index='q', columns='crop', values='rate')

print('National breakpoint rate (sum n_breakpoints / sum n_years):')
print(rate_by_q[CROPS].round(4).to_string())

# %% [markdown]
# ### ICRISAT's district size on the $q$ axis (added 2026-12-17)
#
# An order-of-magnitude marker, not a measurement of ICRISAT's breakpoints: where on
# the $q$ axis do the merged polygons reach the size of ICRISAT's 1966 districts? Size
# is the mean area of a polygon (equal-area projection). For each $q$, the mean is
# pooled over the three crops' polygons carrying data; ICRISAT's is the mean over all
# its districts. The marker sits where the two meet, by straight-line interpolation
# between the two bracketing $q$ values. The median would place ICRISAT further right
# (adaptive merging makes a few very large polygons; ICRISAT's districts are more even).

# %%
# --- ICRISAT size marker (begin, 2026-12-17) --- why: Michael asked to show where ICRISAT
# falls on this figure without a new ICRISAT breakpoint test (essd TODO at the adaptive section).
AREA_CRS = 'ESRI:102028'        # India Lambert azimuthal equal-area, as in matched_event_breakpoints
_stable = gpd.read_file(REPO / 'out' / '06_stabilized' / f'stable_{BASE_YEAR}.geojson').to_crs(AREA_CRS)
_stable_km2 = dict(zip(_stable.stable_id, _stable.area / 1e6))
_icrisat = gpd.read_file(require('icrisat_shapefile', _ROOT, _LAYOUT, what='ICRISAT 1966 districts')).to_crs(AREA_CRS)
icrisat_mean_km2 = float((_icrisat.area / 1e6).mean())

_with_data = counts[(counts.n_years > 0) & counts.crop.isin(CROPS)].copy()
_unknown = set(_with_data.members_key.str.split(',').explode()) - set(_stable_km2)
assert not _unknown, f'{len(_unknown)} member ids have no stable polygon, e.g. {sorted(_unknown)[:3]}'
_with_data['km2'] = _with_data.members_key.str.split(',').apply(lambda ids: sum(_stable_km2[i] for i in ids))
mean_km2_by_q = _with_data.groupby('q').km2.mean()                       # pooled over the crops
mean_km2_by_crop_q = _with_data.groupby(['crop', 'q']).km2.mean()        # recorded, not plotted


def q_at_size(sizes, target):
    """The q where a size curve (index q, rising) reaches target, by linear interpolation."""
    qs, km = list(sizes.index), list(sizes.values)
    for (q0, a0), (q1, a1) in zip(zip(qs, km), zip(qs[1:], km[1:])):
        if a0 <= target <= a1:
            return float(q0 + (target - a0) / (a1 - a0) * (q1 - q0))
    return None                                                          # outside the range drawn


icrisat_q = q_at_size(mean_km2_by_q, icrisat_mean_km2)
assert icrisat_q is not None, (f'ICRISAT mean {icrisat_mean_km2:.0f} km2 is outside the adaptive '
                               f'range {mean_km2_by_q.min():.0f}-{mean_km2_by_q.max():.0f} km2')
icrisat_q_by_crop = {c: q_at_size(mean_km2_by_crop_q[c], icrisat_mean_km2) for c in CROPS}
print(f'ICRISAT: {len(_icrisat)} districts, mean {icrisat_mean_km2:,.0f} km2 -> q = {icrisat_q:.2f} '
      f'(per crop: {", ".join(f"{c} {v:.2f}" for c, v in icrisat_q_by_crop.items())})')
print('mean polygon km2 by q, pooled:', mean_km2_by_q.round(0).to_dict())
# --- ICRISAT size marker (end) ---

# %% [markdown]
# ### Sanity check, and a cache quirk it exposes
#
# Coarsening can only ever *reduce* the number of polygons, so the count must fall
# with $q$ or the cache mixes runs and the denominators are not comparable.
#
# Checking that on the raw row count **fails**: wheat has 427 rows at $q=0$ and 428
# at $q=0.1$. The cause is benign but worth stating, because it looks alarming.
#
# 1. A merged group adopts the id of one of its members, and that member may itself
#    have had no data for this crop — coarsening merges the *lowest*-production
#    polygons, so the absorbed ones are frequently empty. `IN.ADM2.00009` carries no
#    wheat alone; merged with `IN.ADM2.00014` it carries 27 years. So an id can
#    enter the table at $q>0$ having been absent at $q=0$.
# 2. The cache also emits a handful of zero-year singleton rows at $q>0$ and none at
#    $q=0$ (5 for wheat, 2 each for rice and sugarcane) — a genuine inconsistency in
#    how the cache was written.
#
# Neither can move the figure: a row with `n_years == 0` contributes nothing to
# either the numerator or the denominator. Verified directly — recomputing every
# rate with those rows dropped changes the maximum rate by **exactly 0.0**.
#
# So the invariant is asserted where it actually holds and actually matters: on the
# count of polygons **carrying data**.

# %%
polygons_by_q = rates.pivot(index='q', columns='crop', values='n_polygons_with_data')
for crop in CROPS:
    per_q = polygons_by_q[crop].tolist()
    assert per_q == sorted(per_q, reverse=True), (
        f"polygons WITH DATA for {crop} do not decrease monotonically with q: "
        f"{dict(polygons_by_q[crop])}. Coarsening cannot create data-bearing polygons, "
        "so the cache mixes runs and the rates are not comparable across q.")

# Prove the zero-year rows are inert rather than asserting it: recompute every
# rate with them dropped and check the largest difference is exactly zero.
rate_excluding_empty = counts[counts.n_years > 0].groupby(['crop', 'q']).apply(
    lambda group: group.n_breakpoints.sum() / group.n_years.sum(), include_groups=False)
rate_including_empty = counts.groupby(['crop', 'q']).apply(
    lambda group: group.n_breakpoints.sum() / group.n_years.sum(), include_groups=False)
max_rate_difference = float((rate_including_empty - rate_excluding_empty).abs().max())
assert max_rate_difference == 0.0, (
    f"zero-year rows move the rate by {max_rate_difference}; they are not inert")

n_zero_year_rows = int((counts.n_years == 0).sum())
print(f"\npolygons carrying data fall with q for all {len(CROPS)} crops, as coarsening requires:")
print(polygons_by_q[CROPS].to_string())
print(f"\n{n_zero_year_rows} zero-year rows in the cache; "
      f"verified to change the rate by {max_rate_difference}")

# %% [markdown]
# ## 4. The figure
#
# Labels are the shipped figure's, per the provenance note above.

# %%
# Reads: rate_by_q and the knobs in the parameters cell. No in-figure title.
fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT), layout='constrained')
for crop in CROPS:
    rate_series = rate_by_q[crop]
    LINES['crop'].plot(ax, rate_series.index, rate_series.values,
                       color=CROP_COLOR[crop], label=crop_label(crop))

# 2026-12-16: removed the ICRISAT reference lines drawn here (per crop: ICRISAT's rate, dotted;
# StableBound-India area-weighted onto ICRISAT's 1966 districts, dashed; a diamond at q = 0) and
# their second legend at lower right. Archived with the ICRISAT extension; see archive/README.md.

# --- ICRISAT size marker, drawn (2026-12-17) ---
LINES['icrisat_size'].vline(ax, icrisat_q)
ax.text(icrisat_q + 0.008, 0.02, 'ICRISAT district size', transform=ax.get_xaxis_transform(),
        rotation=90, ha='left', va='bottom', color='0.35', fontsize='small')
ax.set_xlabel('$q$ (adaptive coarsening percentile threshold)')
ax.set_ylabel(f'Breakpoints per polygon-year\n(posterior > {BP_THRESHOLD})')
ax.legend(loc=LEGEND_LOC)
ax.set_ylim(bottom=0)

pc.save_figure(fig, 'adaptive_coarsening_rate', fig_dir=OUT_DIR, lines=LINES)
plt.show()

# %% [markdown]
# ## 5. Numbers, for the record
#
# Written so the manuscript's claim can be checked against what was plotted
# rather than against a re-run.

# %%
smallest_q, largest_q = float(rate_by_q.index.min()), float(rate_by_q.index.max())
numbers = {
    'source': str(COUNTS_CSV),
    'crops': CROPS,
    'bp_threshold': BP_THRESHOLD,
    'q_values': [float(q) for q in rate_by_q.index],
    'rate_by_crop_and_q': {
        crop: {str(q): round(float(rate), 6) for q, rate in rate_by_q[crop].items()}
        for crop in CROPS
    },
    'n_polygons_with_data_by_crop_and_q': {
        crop: {str(q): int(n) for q, n in polygons_by_q[crop].items()} for crop in CROPS
    },
    # Recorded rather than dropped silently: the cache emits zero-year rows only
    # at q>0. Inert for the rate (verified, delta 0.0) but a real inconsistency.
    'n_inert_zero_year_rows': n_zero_year_rows,
    # ICRISAT size marker (2026-12-17): no breakpoints, only areas; see section 3.
    'icrisat_size_marker': {
        'icrisat_n_districts': int(len(_icrisat)),
        'icrisat_mean_km2': round(icrisat_mean_km2, 1),
        'mean_polygon_km2_by_q_pooled': {str(q): round(float(v), 1) for q, v in mean_km2_by_q.items()},
        'q_at_icrisat_size': round(icrisat_q, 3),
        'q_at_icrisat_size_by_crop': {c: round(v, 3) for c, v in icrisat_q_by_crop.items()},
        'crs': AREA_CRS,
    },
}

# The manuscript says rates "decline nearly monotonically". Quantify "nearly"
# rather than leaving the hedge unchecked: report the drop and any increases.
# A rise counts only if it exceeds RISE_TOL in relative terms. Wheat's q=0->0.1
# step rises by 1 part in 10,000 -- the 1-year denominator difference from the
# zero-year cache rows above, not a real reversal. Reporting that alongside
# sugarcane's genuine +8.5% bump would flatten a real distinction into a list.
RISE_TOL = 1e-3

for crop in CROPS:
    rate_series = rate_by_q[crop]
    # Walk consecutive q steps and record any where the rate went UP. zip of the
    # index against itself offset by one gives each (this q, next q) pair.
    steps = list(zip(rate_series.index[:-1], rate_series.index[1:]))
    relative_change = {(lo, hi): float(rate_series[hi] / rate_series[lo] - 1)
                       for lo, hi in steps}
    real_rises = [(float(lo), float(hi), change)
                  for (lo, hi), change in relative_change.items() if change > RISE_TOL]
    negligible_rises = [(float(lo), float(hi), change)
                        for (lo, hi), change in relative_change.items()
                        if 0 < change <= RISE_TOL]
    numbers.setdefault('monotonicity', {})[crop] = {
        'rate_at_q_min': round(float(rate_series.iloc[0]), 6),
        'rate_at_q_max': round(float(rate_series.iloc[-1]), 6),
        'total_decline_pct': round(
            (1 - rate_series.iloc[-1] / rate_series.iloc[0]) * 100, 1),
        'increases_between_steps': [f'{lo}->{hi} (+{c*100:.1f}%)'
                                    for lo, hi, c in real_rises],
        'negligible_increases': [f'{lo}->{hi} (+{c*100:.4f}%)'
                                 for lo, hi, c in negligible_rises],
    }

# %% [markdown]
# ## 5b. Composition or smoothing? Singletons, and merged groups against their own constituents
#
# The national rate can fall with $q$ for two reasons the figure pools: the
# polygons left unmerged are increasingly the large producers (a change of
# membership), and the merged groups are smoother than the districts they pool (a
# change of series). The cache separates them. A polygon that is still a singleton
# at $q$ has the same series it had at $q = 0$, so its count should not change
# (it does not, up to the MCMC noise of the unseeded cache). A merged group can be
# set against the pooled counts of its own constituents at $q = 0$: the same
# territory before and after merging. These numbers back the manuscript's
# adaptive-coarsening paragraph (macros Paired*, SingletonIdenticalMin,
# AdaptiveGroupSize*).

# %%
PAIRED_Q = [0.3, 0.7]                                            # EDIT: thresholds to report
_base = counts[counts.q == 0].set_index(['crop', 'adaptive_id'])[['n_breakpoints', 'n_years']]
_rate = lambda g: float(g.n_breakpoints.sum() / g.n_years.sum())
paired, identical_pct, group_size, group_median = {}, {}, {}, {}
print(f"{'crop':10s} {'q':>4s} {'singletons identical':>21s} {'merged groups':>14s} {'constituents@q0':>16s} {'change':>8s}")
for q in PAIRED_Q:
    n_groups_all = n_cons_all = 0
    sizes_all = []                                               # every merged group's member count, all crops
    for crop in CROPS:
        dq = counts[(counts.crop == crop) & (counts.q == q)]
        single, merged = dq[dq.n_members == 1], dq[dq.n_members > 1]
        sizes_all.extend(int(n) for n in merged.n_members)
        b = _base.loc[crop]
        same = (b.reindex(single.adaptive_id).n_breakpoints.values == single.n_breakpoints.values).mean()
        members = merged.members_key.str.split(',').explode()
        cons = b.loc[b.index.intersection(members.values)]
        r_group, r_cons = _rate(merged), _rate(cons)
        paired.setdefault(crop, {})[str(q)] = {
            'rate_merged_groups': round(r_group, 6), 'rate_constituents_at_q0': round(r_cons, 6),
            'change_pct': round(100 * (r_group / r_cons - 1), 1),
            'n_groups': int(len(merged)), 'n_constituents': int(len(cons))}
        identical_pct.setdefault(crop, {})[str(q)] = round(100 * float(same), 1)
        n_groups_all += len(merged); n_cons_all += len(cons)
        print(f"{crop:10s} {q:4.1f} {100 * same:20.0f}% {r_group:14.5f} {r_cons:16.5f} {100 * (r_group / r_cons - 1):+7.0f}%")
    group_size[str(q)] = round(n_cons_all / n_groups_all, 1)
    # The median is the one to set against the stable product's median (group sizes
    # run from two to over a dozen, so the mean sits above most groups).
    group_median[str(q)] = float(pd.Series(sizes_all).median()) if sizes_all else None
numbers['paired_same_territory'] = paired
numbers['singleton_identical_pct'] = identical_pct
numbers['merged_group_mean_constituents'] = group_size
numbers['merged_group_median_constituents'] = group_median
print('mean constituents per merged group, all crops:', group_size)
print('median constituents per merged group, all crops:', group_median)

# 2026-12-16: removed the `icrisat_reference` key (the ICRISAT rates drawn on the figure), with
# the lines themselves. Archived with the ICRISAT extension; see archive/README.md.
numbers_path = OUT_DIR / 'numbers.json'
numbers_path.write_text(json.dumps(numbers, indent=2) + '\n')

print(f'q ranges {smallest_q} to {largest_q}\n')
for crop in CROPS:
    summary = numbers['monotonicity'][crop]
    # Spell out "nearly monotonic" per crop, so the manuscript's hedge can be
    # checked against a specific list of exceptions rather than taken on trust.
    trend = (f", but RISES at {', '.join(summary['increases_between_steps'])}"
             if summary['increases_between_steps'] else ", monotonically")
    if summary['negligible_increases']:
        trend += f" [negligible: {', '.join(summary['negligible_increases'])}]"
    print(f"  {crop:<10} {summary['rate_at_q_min']:.4f} -> "
          f"{summary['rate_at_q_max']:.4f}  "
          f"({summary['total_decline_pct']:+.1f}% decline{trend})")
print(f'\nwrote {numbers_path}')
