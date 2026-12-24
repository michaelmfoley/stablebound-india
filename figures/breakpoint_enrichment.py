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
# # Breakpoint enrichment at lineage events — a specificity test
#
# The lineage-event notebook (`india_lineage_event_attribution.ipynb`) shows the
# stable-boundary product removes breakpoints that appear around district
# split/merge events. A reviewer can object:
#
# > *Maybe the stable product just smooths everything, so of course it has fewer
# > breakpoints — that doesn't prove it fixes the lineage artifact specifically.*
#
# This notebook answers that objection with a **placebo / specificity test**. We
# compare the breakpoint rate **at lineage events** with the rate in
# **background data** — years far from any event in the *same* series — for both
# the **naive** name-matched series and our **stable** product.
#
# **Metric.** For a posterior threshold $\tau$, the *breakpoint rate per data
# point* is the fraction of $(\text{series}, \text{crop}, \text{year})$
# observations BEAST flags ($\text{posterior} > \tau$). The **enrichment** is
#
# $$\text{enrichment}(\tau) = \frac{\text{rate at events}(\tau)}{\text{rate in background}(\tau)}$$
#
# — how many times breakier an event neighbourhood is than ordinary data.
# Enrichment $= 1$ means "events look no different from anywhere else."
#
# **The figure.** Enrichment vs threshold (the sensitivity axis), one line for
# naive, one for stable. The naive line rides high (the lineage artifact); the
# stable line hugs $1\times$ (artifact removed); and — the direct rebuttal to the
# objection — the *background* rate barely changes naive$\to$stable, so the
# product is not just globally smoothing.
#
# Everything is read from **cached BEAST posteriors** — no BEAST rerun.
#
# ## Sections
# 1. Setup & constants
# 2. Load data
# 3. Rebuild the name-preserved event universe
# 4. Enrichment helper + point estimates (W=1)
# 5. Bootstrap confidence intervals
# 6. Headline figure — enrichment vs threshold
# 7. Robustness — window W=2
# 8. Export confirmation
#

# %% [markdown]
# ## 1. Setup & constants

# %%
# %matplotlib inline
import hashlib
import os
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Find the repo without depending on the working directory. `__file__` exists
# when this file runs as a script; a notebook cell has none, so fall back to the
# cwd and walk up until the marker is found. That makes this work run as
# `python figures/breakpoint_enrichment.py` from the repo root, as a notebook executed in
# place, or from any other directory.
try:
    _START = Path(__file__).resolve().parent
except NameError:                                  # notebook: no __file__
    _START = Path.cwd().resolve()
REPO = next(p for p in (_START, *_START.parents)
                  if (p / "pipeline" / "_paths.py").exists())
sys.path.insert(0, str(REPO / 'pipeline'))
sys.path.insert(0, str(REPO / 'figures'))
from _paths import ensure_proj, path_for, resolve_root
from _window import BASE_YEAR, PUB_END, PUB_START   # BASE_YEAR, PUB_START: 2026-12-17
ensure_proj()
import _plot_config as pc   # applies the shared figure style on import

_ROOT0, _LAYOUT0 = resolve_root(os.environ.get('SBI_DATA_ROOT'))

# Lineage and remap come from THIS pipeline (stages 05 and 06), so the figure
# reflects the corrected lineage rather than the July snapshot the published
# version was built from.
LINEAGE_CSV = REPO / 'out' / '05_model_inputs' / 'lineage.csv'
REMAP_JSON  = REPO / 'out' / '06_stabilized' / 'remap.json'

# Cached BEAST posteriors. Not regenerated here -- analysis/breakpoint_attribution
# owns them (a real BEAST run, seeded with DEFAULT_MCMC_SEED and stamped in
# _provenance.json with the hashes of its inputs; it recomputes them when those change).
POSTERIORS = Path(os.environ.get(
    'SBI_POSTERIORS', path_for('beast_posteriors', _ROOT0, _LAYOUT0)))
# The variable BEAST scored: area (the published figure) or production, which
# analysis/breakpoint_sensitivity.py sets through SBI_BEAST_VARIABLE together with
# SBI_POSTERIORS. The variable is part of the cache file names, so this notebook reads the
# posteriors that analysis/breakpoint_attribution.py wrote for the same variable.
BEAST_VARIABLE = os.environ.get('SBI_BEAST_VARIABLE', 'area')
NAIVE_CSV   = POSTERIORS / f'breakpoints_naive_{BEAST_VARIABLE}_per_crop.csv'
STABLE_CSV  = POSTERIORS / f'breakpoints_stable_seasonal_{BEAST_VARIABLE}_per_crop.csv'

# --- refuse posteriors computed from other inputs (begin, 2026-12-16) --- why: this figure only
# reads the cache, and until 2026-12-16 it read whatever was there, even posteriors computed before
# the latest data fixes. analysis/breakpoint_attribution.py stamps the sha256 of the four files the
# series are built from (its BEAST_INPUTS: same names, same paths); run it first.
_BEAST_INPUTS = {'lineage.csv': LINEAGE_CSV,
                 'crop_stats_long.csv': REPO / 'out' / '05_model_inputs' / 'crop_stats_long.csv',
                 'stats_aggregated.csv': REPO / 'out' / '06_stabilized' / 'stats_aggregated.csv',
                 'remap.json': REMAP_JSON}
_cache_stamp = json.loads((POSTERIORS / '_provenance.json').read_text()) \
    if (POSTERIORS / '_provenance.json').exists() else {}
_inputs_now = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in _BEAST_INPUTS.items()}
if _cache_stamp.get('inputs') != _inputs_now or _cache_stamp.get('variable') != BEAST_VARIABLE:
    raise SystemExit(f'the BEAST posteriors in {POSTERIORS} were not computed from the current inputs '
                     f'(or not for {BEAST_VARIABLE}): run analysis/breakpoint_attribution.py first')
# --- refuse posteriors computed from other inputs (end) ---

OUT_DIR = REPO / 'out' / 'figures' / 'breakpoint_enrichment'   # this script's own folder
OUT_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## Parameters you may want to change
#
# Style (font, sizes, colours, widths) comes from `figures/_plot_config.py`;
# nothing here sets rcParams. Lines elsewhere meant to be edited by hand carry
# an `# EDIT:` tag.

# %%
# --- Analysis -------------------------------------------------------------
# WINDOW: half-width (in years) of the "at event" stratum. A data point is
#   "event" if its year is within +-WINDOW of the event year, else "background".
#   Section 7 re-runs the table at W=2 as a robustness check.
# THRESHOLDS: the sensitivity axis -- BEAST posterior cutoffs for calling a
#   (series, year) a breakpoint. 0.9 is the headline the paper quotes.
# MAX_YEAR: last analysis year, from pipeline/_window.py (2022).
# N_BOOT / SEED: event-level bootstrap for the 95% bands; SEED makes them
#   reproducible. Changing N_BOOT changes run time, not the point estimates.
WINDOW = 1                                                       # EDIT
THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]               # EDIT (must include 0.9)
MAX_YEAR = PUB_END
N_BOOT = 500                                                     # EDIT
SEED = 0

# Territorial event types (the ones that actually re-route data); 'Coarse' is
# metadata-only. A "name-preserved" event is one where the child keeps the
# parent's name -- exactly the case a naive name-matcher silently conflates.
TERRITORIAL_EVENT_TYPES = {'Split', 'Merge', 'Redistribute'}

# --- The figure (section 6) ----------------------------------------------
FIG_WIDTH = pc.W_MID            # placed at 12 cm in the manuscript
FIG_HEIGHT = pc.W_MID * 0.62                                     # EDIT
LEGEND_LOC = 'upper left'                                        # EDIT
# --- Lines: one entry per drawn series. show=False hides it (a band follows its
#     line); edit the fields to restyle. Paper roles: red = name matching, black =
#     this record. Later, in any cell:  LINES['naive'].show = False
LINES = {
    'naive':  pc.Line('Name-matched', color=pc.C_NAIVE, marker='o', ms=pc.MARKER_REF + 0.5, lw=pc.LINE_OURS, zorder=3),
    'stable': pc.Line('StableBound-India', color=pc.C_OURS, marker='o', ms=pc.MARKER_REF + 0.5, lw=pc.LINE_OURS, zorder=3),
    'band':   pc.Line(None, alpha=0.15, lw=0, zorder=2),        # the 95% bootstrap bands; colour follows the line   # EDIT: alpha
    'unity':  pc.Line(None, color=pc.C_SEAM, ls='--', lw=pc.LINE_GUIDE, zorder=1),   # rate at events = background
}
pc.lines_table(LINES)

print(f'WINDOW={WINDOW}  THRESHOLDS={THRESHOLDS}  MAX_YEAR={MAX_YEAR}  N_BOOT={N_BOOT}')


# %% [markdown]
# ## 2. Load data
#
# Four files: the lineage table, the `unit_id -> stable_id` map, and the two
# cached BEAST posterior tables (naive and stable). We cap both posterior tables
# at `MAX_YEAR`.
#

# %%
lineage = pd.read_csv(LINEAGE_CSV)
print(f'lineage:            {len(lineage):,} rows')

with open(REMAP_JSON) as f:
    remap = json.load(f)
print(f'remap:              {len(remap):,} unit_id -> stable_id entries')

naive_post = pd.read_csv(NAIVE_CSV)
naive_post = naive_post[naive_post['year'].between(PUB_START, MAX_YEAR)].reset_index(drop=True)   # lower bound 2026-12-17: both series on one window
print(f'naive posteriors:   {len(naive_post):,} rows  '
      f'({naive_post["naive_id"].nunique():,} naive_ids)')

stable_post = pd.read_csv(STABLE_CSV)
stable_post = stable_post[stable_post['year'].between(PUB_START, MAX_YEAR)].reset_index(drop=True)   # lower bound 2026-12-17
print(f'stable posteriors:  {len(stable_post):,} rows  '
      f'({stable_post["stable_id"].nunique():,} stable_ids)')


# %% [markdown]
# ## 3. Rebuild the name-preserved event universe
#
# Same filter as `india_lineage_event_attribution.ipynb` Section 2: keep
# territorial events whose parent and child share a name (normalised: lowercased,
# stripped). This defines the event years we score against.
#
# - **Naive side:** the event year is encoded in the `naive_id`
#   (`{parent_id}__{child_id}__{event_year}`), so we read it straight off each id.
# - **Stable side:** each same-named child maps to a stable group via `remap`; we
#   collect the set of event years per `stable_id` (a group can absorb more than
#   one event).
#

# %%
def _norm(s):
    """Lowercase + strip; used only for parent/child name comparison."""
    return str(s).strip().lower()


territorial = lineage[lineage['event_type'].isin(TERRITORIAL_EVENT_TYPES)].copy()
name_preserved = territorial[
    territorial['parent_name'].map(_norm) == territorial['child_name'].map(_norm)
].copy()
print(f'territorial events:      {len(territorial):,}')
print(f'name-preserved events:   {len(name_preserved):,}')
print('\nby event_type:')
print(name_preserved['event_type'].value_counts())

# Stable side: stable_id -> set of event years (via remap[child_id]).
name_preserved['stable_id'] = name_preserved['child_id'].map(remap)
_missing = name_preserved['stable_id'].isna().sum()
if _missing:
    print(f'\n(note: {_missing} same-named children have no remap entry; dropped)')

stable_event_years = (
    name_preserved.dropna(subset=['stable_id'])
    .groupby('stable_id')['event_year']
    .apply(lambda s: set(int(y) for y in s))
    .to_dict()
)
print(f'\nstable_ids carrying >=1 name-preserved event: {len(stable_event_years):,}')


# %% [markdown]
# ## 4. Enrichment helper and point estimates (W = 1)
#
# `enrichment_table` tags every posterior row **event** (within `+-W` of an event
# year for its series) or **background**, then, at each threshold, computes the
# flagged fraction in each stratum and their ratio.
#
# - Naive rows key on `naive_id`; the event year is parsed from the id.
# - Stable rows key on `stable_id`; a row is "event" if its year is within `+-W`
#   of *any* event year mapped to that `stable_id`.
#
# The stable table is restricted to `stable_id`s that actually carry a
# name-preserved event, so both sides describe the same universe.
#

# %%
def _event_mask(df, key_col, event_years_by_key, window):
    """Boolean Series: True where the row's year is within +-window of an
    event year associated with that row's key."""
    # to_numpy() first: this loops over every row, and pandas element access is
    # an order of magnitude slower than indexing a plain array.
    years = df['year'].to_numpy()
    keys = df[key_col].to_numpy()

    near_event = np.zeros(len(df), dtype=bool)
    for row in range(len(df)):
        event_years = event_years_by_key.get(keys[row])
        # A unit with no recorded event contributes only background rows.
        if not event_years:
            continue
        row_year = years[row]
        for event_year in event_years:
            if abs(row_year - event_year) <= window:
                near_event[row] = True
                break          # one event in range is enough
    return near_event


def enrichment_table(df, key_col, event_years_by_key, window, thresholds):
    """Return a tidy DataFrame with one row per threshold:
    (threshold, n_event, n_bg, rate_event, rate_bg, enrichment)."""
    labelled = df.copy()
    labelled['is_event'] = _event_mask(labelled, key_col, event_years_by_key, window)
    # Split the posteriors into the two populations the enrichment compares:
    # rows near a boundary event, and everything else.
    event_posteriors = labelled.loc[labelled['is_event'], 'posterior'].to_numpy()
    background_posteriors = labelled.loc[~labelled['is_event'], 'posterior'].to_numpy()

    rows = []
    for tau in thresholds:
        # NOTE: `event_rate`, not `re` -- the old name shadowed the `re` module
        # inside this function.
        event_rate = ((event_posteriors > tau).mean()
                      if len(event_posteriors) else np.nan)
        background_rate = ((background_posteriors > tau).mean()
                           if len(background_posteriors) else np.nan)
        rows.append({
            'threshold': tau,
            'n_event': len(event_posteriors),
            'n_bg': len(background_posteriors),
            'rate_event': event_rate,
            'rate_bg': background_rate,
            # Enrichment is the ratio: how much more often a near-event row
            # clears the threshold than a background row. Guarded because a zero
            # background rate would make it infinite rather than meaningful.
            'enrichment': (event_rate / background_rate) if background_rate else np.nan,
        })
    return pd.DataFrame(rows)


# Naive: event year is the trailing field of the naive_id.
naive_post = naive_post.copy()
naive_post['event_year'] = naive_post['naive_id'].str.split('__').str[-1].astype(int)
naive_event_years = (
    naive_post.groupby('naive_id')['event_year'].first()
    .apply(lambda y: {int(y)}).to_dict()
)

# Stable: restrict to the event universe.
stable_universe = stable_post[stable_post['stable_id'].isin(stable_event_years)].copy()

# --- top three crops per child district (2026-12-24, Michael) ---
# Why: the text and the 2x2 in analysis/breakpoint_attribution.py count breakpoints on the
# three largest crops of each child district; until today this figure used every crop, so
# its ratios and the 2x2's counts described different series. Keep exactly the
# (event, crop) and (stable group, crop) pairs of that 2x2, read from its own output
# (written by the line before this script in `make paper`), so the two cannot drift apart.
# Tested in scratch on the ec926a8 build: 457 name-matched and 353 stable series remain
# (rows 67,894 -> 10,339 and 51,449 -> 8,444); tau = 0.9 ratio 4.40 -> 8.86 name-matched,
# 1.52 -> 1.56 stable.
TOP_PAIRS = REPO / 'out' / 'analysis' / 'breakpoint_attribution' / 'event_attribution_top.csv'
_top = pd.read_csv(TOP_PAIRS)
_naive_keys = set(zip(_top['naive_id'], _top['crop']))
_stable_keys = set(zip(_top['stable_id'], _top['crop']))
_n_naive, _n_stable = (naive_post.groupby(['naive_id', 'crop']).ngroups,
                       stable_universe.groupby(['stable_id', 'crop']).ngroups)
naive_post = naive_post[[k in _naive_keys for k in zip(naive_post['naive_id'], naive_post['crop'])]].reset_index(drop=True)
stable_universe = stable_universe[[k in _stable_keys for k in zip(stable_universe['stable_id'], stable_universe['crop'])]].reset_index(drop=True)
print(f'top-3 crops per child district ({len(_top)} event-crop pairs): name-matched series '
      f'{_n_naive:,} -> {naive_post.groupby(["naive_id", "crop"]).ngroups:,}; stable series '
      f'{_n_stable:,} -> {stable_universe.groupby(["stable_id", "crop"]).ngroups:,}')
# --- end top three crops ---

naive_tab = enrichment_table(naive_post, 'naive_id', naive_event_years, WINDOW, THRESHOLDS)
stable_tab = enrichment_table(stable_universe, 'stable_id', stable_event_years, WINDOW, THRESHOLDS)

print(f'=== NAIVE  (W={WINDOW}) ===')
print(naive_tab.to_string(index=False,
      formatters={'rate_event': '{:.4f}'.format, 'rate_bg': '{:.4f}'.format,
                  'enrichment': '{:.2f}'.format}))
print(f'\n=== STABLE (W={WINDOW}) ===')
print(stable_tab.to_string(index=False,
      formatters={'rate_event': '{:.4f}'.format, 'rate_bg': '{:.4f}'.format,
                  'enrichment': '{:.2f}'.format}))


# %% [markdown]
# ## 5. Bootstrap confidence intervals
#
# The enrichment is a ratio of pooled rates, so its uncertainty is dominated by
# how many *events* we have, not how many rows. We resample **at the event level**
# — drawing series keys (`naive_id` / `stable_id`) with replacement — and recompute
# the pooled enrichment each time. The 2.5/97.5 percentiles give the shaded band.
#
# We precompute, per key, the flagged/total counts in each stratum at each
# threshold, so a bootstrap iteration is just summing sampled rows of a matrix
# (fast enough for `N_BOOT` in the hundreds).
#

# %%
def _bootstrap_ci(df, key_col, event_years_by_key, window, thresholds,
                  n_boot, seed):
    """Event-level bootstrap of the enrichment curve. Returns (lo, hi) arrays
    aligned to `thresholds` (2.5 / 97.5 percentiles)."""
    labelled = df.copy()
    labelled['is_event'] = _event_mask(labelled, key_col, event_years_by_key, window)
    threshold_grid = np.asarray(thresholds)

    # Resampling is done over KEYS, not rows: rows within a unit are correlated,
    # and resampling them independently would understate the interval. So the
    # counts are precomputed per key once, and each bootstrap iteration is just
    # summing sampled rows of these matrices.
    #
    #   event_flagged[key, t] = number of near-event rows for that key whose
    #                           posterior exceeds threshold_grid[t]
    keys = list(labelled[key_col].unique())
    key_index = {key: i for i, key in enumerate(keys)}
    n_keys, n_thresholds = len(keys), len(threshold_grid)
    event_flagged = np.zeros((n_keys, n_thresholds))
    background_flagged = np.zeros((n_keys, n_thresholds))
    event_total = np.zeros(n_keys)
    background_total = np.zeros(n_keys)

    for key, key_rows in labelled.groupby(key_col):
        row = key_index[key]
        event_posteriors = key_rows.loc[key_rows['is_event'], 'posterior'].to_numpy()
        background_posteriors = key_rows.loc[~key_rows['is_event'], 'posterior'].to_numpy()
        event_total[row] = len(event_posteriors)
        background_total[row] = len(background_posteriors)
        # [:, None] > [None, :] broadcasts posteriors against thresholds into a
        # (n_rows x n_thresholds) boolean matrix, summed down to per-threshold
        # counts in one pass. The `if` guards an empty stratum, where the
        # broadcast would produce a shape numpy cannot sum into the row.
        if len(event_posteriors):
            event_flagged[row] = (event_posteriors[:, None]
                                  > threshold_grid[None, :]).sum(axis=0)
        if len(background_posteriors):
            background_flagged[row] = (background_posteriors[:, None]
                                       > threshold_grid[None, :]).sum(axis=0)

    # Seeded, so the published interval is reproducible.
    rng = np.random.default_rng(seed)
    bootstrap_enrichment = np.empty((n_boot, n_thresholds))
    for iteration in range(n_boot):
        # Sample keys WITH replacement, same number as the original.
        sampled = rng.integers(0, n_keys, size=n_keys)
        # max(..., 1) avoids dividing by zero if a draw happens to contain no
        # rows of a stratum at all.
        event_rate = (event_flagged[sampled].sum(axis=0)
                      / max(event_total[sampled].sum(), 1))
        background_rate = (background_flagged[sampled].sum(axis=0)
                           / max(background_total[sampled].sum(), 1))
        bootstrap_enrichment[iteration] = np.where(
            background_rate > 0, event_rate / background_rate, np.nan)

    # A 95% percentile interval. nanpercentile because a draw with zero
    # background at some threshold contributes NaN there rather than a value.
    ci_low = np.nanpercentile(bootstrap_enrichment, 2.5, axis=0)
    ci_high = np.nanpercentile(bootstrap_enrichment, 97.5, axis=0)
    return ci_low, ci_high


naive_lo, naive_hi = _bootstrap_ci(
    naive_post, 'naive_id', naive_event_years, WINDOW, THRESHOLDS, N_BOOT, SEED)
stable_lo, stable_hi = _bootstrap_ci(
    stable_universe, 'stable_id', stable_event_years, WINDOW, THRESHOLDS, N_BOOT, SEED)

print('naive  95% CI at each threshold:')
for t, lo, hi in zip(THRESHOLDS, naive_lo, naive_hi):
    print(f'  tau={t:<4}  [{lo:.2f}, {hi:.2f}]')
print('stable 95% CI at each threshold:')
for t, lo, hi in zip(THRESHOLDS, stable_lo, stable_hi):
    print(f'  tau={t:<4}  [{lo:.2f}, {hi:.2f}]')


# %% [markdown]
# ## 6. Headline figure — enrichment vs threshold
#
# Two lines with 95% bootstrap bands using 500 draws. The dashed reference at $1\times$ is
# "events look like background." The naive line sits well above it (the lineage
# artifact); the stable line hugs it (artifact removed).
#

# %%
# Reads: THRESHOLDS, the two enrichment tables and their bootstrap bands, and the
# figure knobs in the parameters cell. No in-figure title: the caption carries it.
fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT), layout='constrained')

x = np.asarray(THRESHOLDS)
LINES['unity'].hline(ax, 1.0)
if LINES['unity'].show:                                          # the note belongs to the guide
    ax.text(x[0], 0.25, ' No different from background', va='bottom', ha='left',   # 0.25: below the stable band (Michael, 2026-12-24)
            fontsize=pc.TICK_SIZE, color=pc.C_SEAM)              # EDIT: annotation position

for key, tab, lo, hi in [('naive', naive_tab, naive_lo, naive_hi),
                         ('stable', stable_tab, stable_lo, stable_hi)]:
    if LINES[key].show:                                          # a band without its line is meaningless
        LINES['band'].fill(ax, x, lo, hi, color=LINES[key].color)
    LINES[key].plot(ax, x, tab['enrichment'].to_numpy())

ax.set_xlabel('BEAST breakpoint posterior threshold $\\tau$')
ax.set_ylabel('Breakpoint rate at events / background')
# Top just above the highest band edge (2026-12-24: Michael capped the axis at a typed 19.0 to drop
# the empty space; computed instead, because 19.0 clipped the name-matched band, whose upper edge at
# tau = 0.99 was 19.38, and a typed value would drift with the data).
ax.set_ylim(bottom=0, top=1.02 * float(np.nanmax(np.r_[naive_hi, stable_hi])))
ax.legend(loc=LEGEND_LOC)

pc.save_figure(fig, 'breakpoint_enrichment', fig_dir=OUT_DIR, lines=LINES)   # the paper figure
plt.show()


# %% [markdown]
# ## 7. Robustness — window W = 2
#
# Widening the event window to `+-2` years dilutes the event stratum with more
# ordinary years, so enrichment drops somewhat, but the naive-over-stable ordering
# holds. This documents that the headline isn't an artifact of the `W=1` choice.
#

# %%
W2 = 2
naive_tab_w2 = enrichment_table(naive_post, 'naive_id', naive_event_years, W2, THRESHOLDS)
stable_tab_w2 = enrichment_table(stable_universe, 'stable_id', stable_event_years, W2, THRESHOLDS)

compare = pd.DataFrame({
    'threshold': THRESHOLDS,
    'naive_enrich_W1': naive_tab['enrichment'].to_numpy(),
    'naive_enrich_W2': naive_tab_w2['enrichment'].to_numpy(),
    'stable_enrich_W1': stable_tab['enrichment'].to_numpy(),
    'stable_enrich_W2': stable_tab_w2['enrichment'].to_numpy(),
})
print(compare.to_string(index=False, float_format=lambda v: f'{v:.2f}'))


# %% [markdown]
# ## 7b. Machine-readable numbers
#
# The enrichment table used to exist only as cell output, which is exactly the
# fragility `analysis/breakpoint_attribution.py` fixed for the 2x2. Stage 07
# reads this file for the manuscript's macros.

# %%
import json  # noqa: E402

# The posteriors' own provenance (the MCMC seed and missing-value mode of the BEAST
# run that produced them), so this file says which posteriors it was computed from;
# `seed` below is the bootstrap seed, not the MCMC seed.
_stamp = POSTERIORS / '_provenance.json'
_provenance = json.loads(_stamp.read_text()) if _stamp.exists() else {}
numbers = {
    'window': WINDOW,
    'max_year': MAX_YEAR,
    'n_boot': N_BOOT,
    'seed': SEED,
    'posteriors_mcmc_seed': _provenance.get('mcmc_seed'),
    'posteriors_missing_mode': _provenance.get('missing', 'interpolate' if _provenance else None),
    'posteriors_source': str(POSTERIORS),
    'thresholds': [float(t) for t in THRESHOLDS],
    'series': 'top three crops per child district (pairs in event_attribution_top.csv)',   # 2026-12-24
    'naive': {
        'n_event': int(naive_tab['n_event'].iloc[0]),
        'n_bg': int(naive_tab['n_bg'].iloc[0]),
        'enrichment': [round(float(v), 4) for v in naive_tab['enrichment']],
        'ci_low': [round(float(v), 4) for v in naive_lo],
        'ci_high': [round(float(v), 4) for v in naive_hi],
        'enrichment_w2': [round(float(v), 4) for v in naive_tab_w2['enrichment']],
    },
    'stable': {
        'n_event': int(stable_tab['n_event'].iloc[0]),
        'n_bg': int(stable_tab['n_bg'].iloc[0]),
        'enrichment': [round(float(v), 4) for v in stable_tab['enrichment']],
        'ci_low': [round(float(v), 4) for v in stable_lo],
        'ci_high': [round(float(v), 4) for v in stable_hi],
        'enrichment_w2': [round(float(v), 4) for v in stable_tab_w2['enrichment']],
    },
}
for _side, _tab in (('naive', naive_tab), ('stable', stable_tab)):
    # The two rates behind each ratio. The background rate is the smoothing gauge:
    # it would fall if aggregation removed breakpoints everywhere.
    numbers[_side]['rate_event'] = [round(float(v), 4) for v in _tab['rate_event']]
    numbers[_side]['rate_bg'] = [round(float(v), 4) for v in _tab['rate_bg']]
_i09 = THRESHOLDS.index(0.9)
numbers['headline_tau'] = 0.9
for _side in ('naive', 'stable'):
    numbers[f'{_side}_rate_event_at_0_9'] = numbers[_side]['rate_event'][_i09]
    numbers[f'{_side}_rate_bg_at_0_9'] = numbers[_side]['rate_bg'][_i09]
    numbers[f'{_side}_ci_at_0_9'] = [numbers[_side]['ci_low'][_i09], numbers[_side]['ci_high'][_i09]]
numbers['naive_enrichment_at_0_9'] = numbers['naive']['enrichment'][_i09]
numbers['stable_enrichment_at_0_9'] = numbers['stable']['enrichment'][_i09]
numbers['naive_enrichment_at_max_tau'] = numbers['naive']['enrichment'][-1]
# The stable universe: which polygons the stable side scores and how many present-day
# districts each unites (n_modern from the base-year boundary file). Every one should be a
# merged group, since only a polygon that absorbed a name-preserving split is scored.
_props = {f['properties']['stable_id']: f['properties'].get('n_modern')
          for f in json.loads((REPO / 'out' / '06_stabilized' / f'stable_{BASE_YEAR}.geojson').read_text())['features']}   # was stable_1997
_nm = pd.Series({sid: _props.get(sid) for sid in stable_universe['stable_id'].unique()})
numbers['stable_universe'] = {
    'n_polygons': int(_nm.size),
    'n_modern_counts': {str(int(k)): int(v) for k, v in _nm.value_counts().sort_index().items()},
    'n_singletons': int((_nm == 1).sum()),
    'n_rows': int(len(stable_universe)),
}
print(f"stable universe: {numbers['stable_universe']['n_polygons']} polygons, "
      f"{numbers['stable_universe']['n_singletons']} singletons")
# A production run says so in its numbers. The key is left out for area, so the shipped
# file keeps its exact bytes.
if BEAST_VARIABLE != 'area':
    numbers['variable'] = BEAST_VARIABLE
(OUT_DIR / 'numbers.json').write_text(json.dumps(numbers, indent=2) + '\n')
print(f"wrote {OUT_DIR / 'numbers.json'}: "
      f"naive {numbers['naive_enrichment_at_0_9']:.2f}x, "
      f"stable {numbers['stable_enrichment_at_0_9']:.2f}x at tau=0.9")


# %% [markdown]
# ## 8. Export confirmation

# %%
for p in sorted(OUT_DIR.iterdir()):
    print(f'{p.name:46s}  {p.stat().st_size/1024:8.1f} KB')

