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
# # India — Lineage-Event Breakpoint Attribution
#
# This notebook answers a specific scientific question:
#
# > When a lineage event happens (Split / Merge / Redistribute) AND a child
# > preserves the parent's name, a naive researcher running name-matching
# > against a modern shapefile would silently splice parent + same-named
# > child as ONE continuous unit. We expect that spliced series to show a
# > drop at the event year — some of the parent's land is now being
# > reported under the renamed sibling.
# >
# > **Our stable-boundary product aggregates parent and all children
# > together, so no drop should appear.**
# >
# > The question: across name-preserved events, what fraction of naive
# > series show a breakpoint near the event year, and what fraction does
# > the stable-boundary product fix?
#
# This is a sharper, more directly attributable test of the package's
# value than the broad breakpoint sweep in
# `india_breakpoint_explorer.ipynb`.
#
# ## Outline
#
# 1. **Setup and load data**
# 2. **Identify name-preserved event children** — the universe of the analysis
# 3. **Compute annual area totals** from per-season rows
# 4. **Construct the naive spliced series** (parent pre + same-named child post)
# 5. **Run BEAST** on the naive and stable series
# 6. **Classify each (event, crop)** by event-window flag
# 7. **Headline summary table** — the 2×2 and reduction percentage
# 8. **Interactive event explorer** — pick an event and inspect it
# 9. **Sensitivities** — by window, threshold, and event type
#
# Each section is mostly self-contained: once Section 1 has run, later
# sections can be re-run after edits without redoing everything.
#
# ---
#
# > ## ⚠️ THIS NOTEBOOK PRODUCES PUBLISHED HEADLINE NUMBERS
# >
# > **Section 7b (the `TOP_N_HEADLINE` cell) is the sole source of the breakpoint
# > figures in the manuscript.** Its 2×2 table maps to the manuscript's attribution table:
# >
# > | notebook output | paper |
# > |---|---|
# > | `naive=Yes` total (10 + 107) | "a sample of 117 high-confidence breakpoints" |
# > | `naive=Yes, stable=Yes` = 10 | "fixes all but 10" |
# > | 107 / 117 | "a 91.5\\% reduction" |
# > | `P(naive flagged near event)` 24.2% | "falls from 24%" |
# > | `P(stable flagged near event)` 5.2% | "to 5% under StableBound" |
# >
# > Parameters live in Section 6: `WINDOW = 1`, `THRESHOLD = 0.9`,
# > `TOP_N_HEADLINE = 3`. These are what the paper describes as "top-three
# > producing crops", "within ±1 year", "posterior above 0.9".
# >
# > **These numbers exist only as stored cell output.** This notebook writes no
# > CSV or figure for them. Clearing outputs without re-running destroys the only
# > artifact behind a published claim.
# >
# > **The cached BEAST posteriors are seeded** (`DEFAULT_MCMC_SEED = 1`, stamped in
# > `_provenance.json` beside them). Delete the two cached CSVs after any change to
# > the stable product to force a fresh run; the numbers above are then rewritten
# > to `out/analysis/breakpoint_attribution/numbers.json` (Section 7b), which
# > analysis/paper_macros.py reads. The table of paper values above is historical (the pre-release draft).
#

# %%
# --- Imports and paths -----------------------------------------------
#
# Ported from the authors' earlier event-attribution notebook.
# Cell content is unchanged except for these paths, the removal of the
# ipywidgets explorer (it hangs under headless execution), and a cell at the end
# of Section 7b that writes the headline 2x2 to disk.
# %matplotlib inline
import hashlib
import os
import sys
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

# Find the repo without depending on the working directory. `__file__` exists
# when this file runs as a script; a notebook cell has none, so fall back to the
# cwd and walk up until the marker is found. That makes this work run as
# `python analysis/breakpoint_attribution.py` from the repo root, as a notebook executed in
# place, or from any other directory.
try:
    _START = Path(__file__).resolve().parent
except NameError:                                  # notebook: no __file__
    _START = Path.cwd().resolve()
REPO = next(p for p in (_START, *_START.parents)
                  if (p / "pipeline" / "_paths.py").exists())

# Point PROJ at this interpreter's own database before geopandas is imported.
# Without it a conda env can pick up another PROJ installation's proj.db and
# fail with "Invalid projection: EPSG:4326". Shared with the pipeline stages so
# CI does not have to remember an environment variable.
sys.path.insert(0, str(REPO / 'pipeline'))
sys.path.insert(0, str(REPO / 'figures'))
from _paths import ensure_proj, path_for, resolve_root
ensure_proj()
import _plot_config as pc   # the shared figure style (font, sizes, colours); nothing here sets rcParams
# stablebound is an installed dependency (see environment.yml). It used to be
# put on sys.path from a sibling source checkout, which no deposit user has.
_ROOT0, _LAYOUT0 = resolve_root(os.environ.get('SBI_DATA_ROOT'))

# Fail fast if Rbeast is missing.
from stablebound import analyze_breakpoints

# Pipeline outputs (stages 05 and 06).
PREPARED = REPO / 'out' / '05_model_inputs'
OUT      = REPO / 'out' / '06_stabilized'
ANALYSIS_OUT = REPO / 'out' / 'analysis' / 'breakpoint_attribution'   # this script's own folder
ANALYSIS_OUT.mkdir(parents=True, exist_ok=True)

# Cached BEAST posteriors. Regenerating them is a real BEAST run (~6 min), so
# they are cached rather than rebuilt on every execution; delete the two CSVs
# to force one. Override the location with SBI_POSTERIORS.
#
# These are SEEDED, as of 2026-09-03. The previous cache was not -- it predated
# DEFAULT_MCMC_SEED in stablebound/breakpoint.py, so every published breakpoint
# count was one unreproducible draw. Re-running seeded moved the headline from
# 91.51% to 91.59% and the event-crop pairs from 499 to 504 (the latter from
# the Stage C lineage fixes, not from seeding).
#
# Two seeded runs under different PYTHONHASHSEEDs now produce byte-identical
# posteriors. `_provenance.json` beside the CSVs records the seed and the
# package version that produced them; numbers.json reports it rather than
# asserting it.
POSTERIORS = Path(os.environ.get(
    'SBI_POSTERIORS', path_for('beast_posteriors', _ROOT0, _LAYOUT0)))

# The MCMC seed and the missing-value mode of a FRESH BEAST run (a cached run is
# whatever its `_provenance.json` says). Both default to what every published
# number used. `analysis/breakpoint_sensitivity.py` sets them through the
# environment, together with SBI_POSTERIORS, so a variant never overwrites the
# shipped cache. `missing='native'` needs stablebound 0.2.0 or later, the version
# environment.yml pins. The keyword is passed only when it is not the default, so
# an older install still runs the shipped configuration.
from stablebound.breakpoint import DEFAULT_MCMC_SEED   # noqa: E402
MCMC_SEED = int(os.environ.get('SBI_MCMC_SEED', DEFAULT_MCMC_SEED))
BEAST_MISSING = os.environ.get('SBI_BEAST_MISSING', 'interpolate')
_BEAST_KWARGS = {'missing': BEAST_MISSING} if BEAST_MISSING != 'interpolate' else {}

# The variable BEAST scores: planted area (every published number) or production.
# `analysis/breakpoint_sensitivity.py` sets SBI_BEAST_VARIABLE=production for its production
# variant, together with SBI_POSTERIORS, so the production run writes its own posteriors and
# never touches the shipped area cache. Whatever the variable, the top-3 crops of each district
# are ranked on area (Section 7b), so production is scored on exactly the same (event, crop)
# pairs as area.
BEAST_VARIABLE = os.environ.get('SBI_BEAST_VARIABLE', 'area')
if BEAST_VARIABLE not in ('area', 'production'):
    raise ValueError(f"SBI_BEAST_VARIABLE must be 'area' or 'production', got {BEAST_VARIABLE!r}")

# The ID-attached modern shapefile. Borrowed from the stablebound checkout for
# now, exactly as stages 06 and 08 do -- this pipeline does not yet build it
# (prepare_shapefile.py is unported) and the shipped Geolocet-derived file does
# not exist. On the removal list for the final pass.
MODERN_SHP = Path(os.environ.get(
    'SBI_MODERN_SHP', path_for('modern_shapefile', _ROOT0, _LAYOUT0)))

pd.set_option('display.max_rows', 50)
pd.set_option('display.max_columns', 30)
pd.set_option('display.float_format', lambda v: f'{v:,.3f}')

print('Imports OK. Paths:')
print(f'  PREPARED   = {PREPARED}')
print(f'  OUT        = {OUT}')
print(f'  POSTERIORS = {POSTERIORS}')

# %% [markdown]
# ## Parameters you may want to change — where they live
#
# This notebook's knobs sit next to the step that uses them, because several
# are re-run in place. They are listed here so they can be found, and each
# carries an `# EDIT:` tag at its definition:
#
# | knob | section | what it does |
# |---|---|---|
# | `TERRITORIAL_EVENT_TYPES` | 2 | which lineage event types count as boundary changes |
# | `ANNUAL_SEASONS`, `SEASONAL_SEASONS`, `STRICT_SEASONAL` | 3 | how seasonal rows collapse to annual totals |
# | `WINDOW`, `THRESHOLD` | 6 | +-years around an event; posterior cutoff for a flag (paper: 1 and 0.9) |
# | `TOP_N_HEADLINE` | 7 | crops per district in the headline table (paper: 3) |
# | `MIN_YEARS_FOR_VAR`, `EPS` | 11 | series length floor and zero guard for the CV reduction |
# | `TOP_N_CROPS_RAW`, `TOP_N_CROPS`, `MIN_YEARS_FOR_FIT` | 11b-12 | crops per unit and series floor for the detrended CV |
# | `LINES` | below | style and on/off switch of the lines section 10 draws |
# | `SBI_BEAST_VARIABLE` (environment) | imports | the variable BEAST scores, area (default) or production; set by `analysis/breakpoint_sensitivity.py` |
#
# The figures in sections 10-12 are diagnostics (not in the paper); they take
# their font, sizes and colours from `figures/_plot_config.py`.

# %%
# --- Lines: the one family of lines this notebook draws (section 10's sensitivity
#     surface; the maps are GeoDataFrame layers, not Lines). show=False hides it;
#     edit the fields to restyle. Colour comes from the default cycle, one per W.
LINES = {
    'reduction': pc.Line(None, marker='o'),   # label 'W = n' is set per window
}
pc.lines_table(LINES)


# %% [markdown]
# ## 1. Load data
#
# Four files:
#
# - `_prepared/lineage.csv` — all lineage events (Split / Merge / Redistribute / Coarse)
# - `_prepared/stats_long.csv` — raw per-(unit, season, variable) crop stats
# - `_out/stats_aggregated.csv` — the package's stable-aggregated output
# - `_out/remap.json` — the canonical `unit_id → stable_id` map
#

# %%
# --- Load the four data files ----------------------------------------
lineage = pd.read_csv(PREPARED / 'lineage.csv')
print(f'lineage:           {len(lineage):,} rows')

stats = pd.read_csv(PREPARED / 'crop_stats_long.csv', low_memory=False)
# --- both series on the release window (begin, 2026-12-17) --- why: until then only the end was
# cut (<= 2022), so when the release moved to 1998 the name-matched series kept 1997 while the
# stable series started in 1998, and the two were scored over different years.
from _window import RELEASE_END, RELEASE_START   # noqa: E402
stats = stats[stats['year'].between(RELEASE_START, RELEASE_END)].reset_index(drop=True)
print(f'stats (raw):       {len(stats):,} rows ({RELEASE_START}-{RELEASE_END} window)')

stats_aggregated = pd.read_csv(OUT / 'stats_aggregated.csv', low_memory=False)
stats_aggregated = stats_aggregated[stats_aggregated['year'].between(RELEASE_START, RELEASE_END)].reset_index(drop=True)
print(f'stats_aggregated:  {len(stats_aggregated):,} rows ({RELEASE_START}-{RELEASE_END} window)')
# --- both series on the release window (end) ---

with open(OUT / 'remap.json') as f:
    remap = json.load(f)
print(f'remap:             {len(remap):,} unit_id -> stable_id entries')

# Sanity check: lineage event type distribution.
print('\nLineage event type counts:')
print(lineage['event_type'].value_counts())


# %% [markdown]
# ## 1a. Identify data statistics
#
# How many crops do we have? What is the coverage? How do seasons interact?

# %%
sorted(stats_aggregated['variable'].unique())

# %%
sorted(stats_aggregated['variable'].unique())

# %% [markdown]
# ## 2. Identify name-preserved event children
#
# The universe of this analysis is exactly the cases where naive
# name-matching would silently splice a parent and its same-named child
# into one continuous "unit" — e.g. parent "Bhagalpur" (`IN.ADM2.00063`)
# splits into child "Bhagalpur" (`IN.ADM2.00470`) plus other children in
# 1991. A researcher mapping all "Bhagalpur" stats to the modern Bhagalpur
# shapefile ID would inherit the parent's pre-1991 (larger-area) values
# as if they belonged to the modern smaller unit. This is the artifact
# our stable product is designed to fix.
#
# We restrict to **territorial event types** (Split / Merge / Redistribute);
# `Coarse` events are metadata-only and don't affect data routing.
#

# %%
# --- Filter to name-preserved territorial-event rows -----------------
#
# Definition: a "name-preserved" event row is one where parent_name and
# child_name are identical after lowercasing + stripping whitespace.
# These are exactly the cases where naive name-matching would conflate
# parent and child as one continuous series.
TERRITORIAL_EVENT_TYPES = {'Split', 'Merge', 'Redistribute'}   # EDIT (Coarse = hierarchy only, never a boundary change)

# Step 1: keep only territorial events.
territorial = lineage[lineage['event_type'].isin(TERRITORIAL_EVENT_TYPES)].copy()
print(f'territorial event rows: {len(territorial):,}')

# Step 2: normalize names for comparison. Keep the original casing for display.
def _norm(s):
    """Lowercase + strip whitespace; used only for name comparison."""
    return str(s).strip().lower()


territorial['parent_name_norm'] = territorial['parent_name'].map(_norm)
territorial['child_name_norm'] = territorial['child_name'].map(_norm)

# Step 3: keep rows where parent_name == child_name (normalized).
name_preserved_events = territorial[
    territorial['parent_name_norm'] == territorial['child_name_norm']
].copy()
print(f'name-preserved event rows: {len(name_preserved_events):,}')

# Step 4: breakdown by event type — sanity check against the planning notes.
print('\nName-preserved rows by event_type:')
print(name_preserved_events['event_type'].value_counts())

# Step 5: show sample rows.
print('\nSample (first 5 rows):')
display(name_preserved_events[[
    'event_year', 'event_type', 'parent_id', 'parent_name',
    'child_id', 'child_name',
]].head())

# Drop helper columns now that the filter is done.
name_preserved_events = name_preserved_events.drop(
    columns=['parent_name_norm', 'child_name_norm']
)


# %% [markdown]
# ## 3. Compute annual area totals from seasonal rows
#
# The raw `stats_long.csv` has one row per `(unit_id, year, season,
# variable)`. We need annual totals per `(unit_id, crop, year)` so BEAST
# sees one number per year.
#
# Complication: India's `season` column has both per-season labels
# (Kharif, Rabi, Summer, Autumn, Winter) AND an annual-total label
# (`Whole Year`). Summing all rows blindly would double-count whenever
# both seasonal AND annual rows are present for the same triple.
#
# **Policy (editable below):** trust our own per-season sum when seasonal
# rows exist; fall back to the explicit annual row otherwise. A
# `STRICT_SEASONAL` toggle lets you drop annual-only triples entirely.
#

# %%
# --- Inspect what season labels are actually present -----------------
#
# Always confirm the partition lists in the NEXT cell match these
# distinct values before assuming the resolution rule is doing what you
# expect. If a label appears that isn't in either list, the cell below
# will drop those rows (with no value count diagnostic).
print('Distinct seasons in stats_long.csv:')
print(stats['season'].value_counts(dropna=False))
print()
print('Distinct seasons in stats_aggregated.csv:')
print(stats_aggregated['season'].value_counts(dropna=False))


# %%
# --- Compute annual area totals per (unit, crop, year) ---------------
#
# Policy knobs. Edit these in one place; the logic below is generic.
ANNUAL_SEASONS = {'Whole Year', 'Annual', 'Total Year'}
SEASONAL_SEASONS = {'Kharif', 'Rabi', 'Summer', 'Autumn', 'Winter'}
STRICT_SEASONAL = False   # True: drop triples with only annual rows   # EDIT

# The `variable` column encodes crop + metric, e.g. "rice_area_ha",
# "rice_production_mt". Split it out.
VAR_RE = re.compile(r'^(?P<crop>.+)_(?P<vtype>area_ha|production_mt)$')


def _parse_crop_and_metric(df):
    """Return df with `crop` and `var_type` columns extracted from `variable`."""
    parsed = df['variable'].str.extract(VAR_RE)
    out = df.assign(
        crop=parsed['crop'],
        var_type=parsed['vtype'].map(
            {'area_ha': 'area', 'production_mt': 'production'}
        ),
    )
    # Drop rows whose variable didn't match the pattern (rare, but safe).
    return out.dropna(subset=['crop', 'var_type'])


def _compute_annual(df, unit_col, var_type=BEAST_VARIABLE):
    """
    Collapse seasonal rows to one annual total per (unit, crop, year).

    `var_type` picks the variable: 'area' or 'production'. It defaults to the
    variable BEAST scores in this run (BEAST_VARIABLE); Section 7b also calls it
    with 'area' to rank crops on area in a production run.

    Resolution rule:
      - If seasonal rows exist, use their sum.
      - Else if STRICT_SEASONAL is False AND an annual row exists, use it
        (tag the row `from_annual_fallback=True`).
      - Else: drop the triple.

    Returns: DataFrame with columns
        (unit_col, 'crop', 'year', 'value', 'from_annual_fallback')
    """
    # Keep only the requested variable's rows.
    df = df[df['var_type'] == var_type].copy()

    # Tag each row as seasonal vs annual vs other.
    df['season_kind'] = df['season'].map(
        lambda s: 'seasonal' if s in SEASONAL_SEASONS
                  else ('annual' if s in ANNUAL_SEASONS else 'other')
    )
    df = df[df['season_kind'] != 'other']

    # Per (unit, crop, year): sum the seasonal rows.
    seasonal_sums = (
        df[df['season_kind'] == 'seasonal']
        .groupby([unit_col, 'crop', 'year'], dropna=False)['value']
        .sum(min_count=1)
        .reset_index()
        .rename(columns={'value': 'from_seasonal'})
    )
    # Per (unit, crop, year): the annual row (sum if multiple, defensive).
    annual_sums = (
        df[df['season_kind'] == 'annual']
        .groupby([unit_col, 'crop', 'year'], dropna=False)['value']
        .sum(min_count=1)
        .reset_index()
        .rename(columns={'value': 'from_annual'})
    )

    # Outer-merge to get one row per triple with both candidate values.
    merged = pd.merge(
        seasonal_sums, annual_sums,
        on=[unit_col, 'crop', 'year'], how='outer',
    )

    # Apply the resolution rule.
    if STRICT_SEASONAL:
        merged['value'] = merged['from_seasonal']
    else:
        merged['value'] = merged['from_seasonal'].fillna(merged['from_annual'])
    merged['from_annual_fallback'] = (
        merged['from_seasonal'].isna() & merged['from_annual'].notna()
    )

    # Drop triples that didn't resolve to a value.
    out = merged.dropna(subset=['value'])[
        [unit_col, 'crop', 'year', 'value', 'from_annual_fallback']
    ].reset_index(drop=True)

    # Diagnostics: how many triples in each case, and how much do
    # seasonal/annual disagree when both are present?
    both_mask = merged['from_seasonal'].notna() & merged['from_annual'].notna()
    n_both = int(both_mask.sum())
    n_seasonal_only = int(merged['from_seasonal'].notna().sum() - n_both)
    n_annual_only = int(merged['from_annual'].notna().sum() - n_both)
    print(f'  seasonal-only triples: {n_seasonal_only:,}')
    print(f'  annual-only triples:   {n_annual_only:,}')
    print(f'  both:                  {n_both:,}')
    if n_both > 0:
        both = merged[both_mask].copy()
        denom = both[['from_seasonal', 'from_annual']].abs().max(axis=1)
        # Avoid div-by-zero (both zero would mean both NaN, but be safe).
        denom = denom.where(denom > 0, np.nan)
        both['rel_diff'] = (
            (both['from_seasonal'] - both['from_annual']).abs() / denom
        )
        print(f'  median |seasonal - annual| / max: '
              f'{both["rel_diff"].median():.3%}  '
              f'(95th pct: {both["rel_diff"].quantile(0.95):.3%})')
    print(f'  -> {len(out):,} triples after resolution')
    return out


# Run both sides.
print('Naive side (stats_long.csv -> per unit_id):')
stats_parsed = _parse_crop_and_metric(stats)
area_pre = _compute_annual(stats_parsed, 'unit_id')

print('\nStable side (stats_aggregated.csv -> per stable_id):')
stats_agg_parsed = _parse_crop_and_metric(stats_aggregated)
area_stable = _compute_annual(stats_agg_parsed, 'stable_id')

print(f'\narea_pre:    {len(area_pre):,} rows (unit_id, crop, year)')
print(f'area_stable: {len(area_stable):,} rows (stable_id, crop, year)')
display(area_pre.head())


# %% [markdown]
# ### 3a. Re-route late-reporting data into its proper stable group
#
# The stable product surfaces "late-reporting" rows under the *constituent's
# own singleton* stable_id rather than the unified stable group, as a
# transparency feature (you can see which units kept reporting after their
# lineage event). For our before/after breakpoint comparison we want the
# unified view, so we re-route those rows into the stable group each
# constituent semantically belongs to and re-aggregate.
#
# Concrete example: Adilabad. The 1997-2014 reports under `IN.ADM2.00926`
# arrive flagged `late_reporting=True` with `stable_id=IN.ADM2.00926`
# (singleton). After re-routing they join the unified Adilabad stable group
# `IN.ADM2.00003`, giving a continuous 1997-2022 timeseries.
#

# %%
# --- Re-route late-reporting rows into the proper stable group ------
#
# Logic: every late_reporting row carries a `constituent_ids` field with the
# unit_id whose reports triggered the late-reporting flag. We look that
# unit_id up in `remap` to find its proper stable group, and re-route the row.
# The non-late-reporting rows are passed through unchanged.
agg_routed = stats_aggregated.copy()

late_mask = agg_routed['late_reporting'] == True   # noqa: E712 (explicit cast)
n_late = int(late_mask.sum())
print(f'late-reporting rows in stats_aggregated: {n_late:,}')

# For each late row, look up the proper stable_id via remap[constituent_id].
# constituent_ids is a comma-separated string; for late_reporting rows it
# should be a single unit_id but we split defensively.
def _proper_stable_id(constituent_ids_str):
    """Map the first constituent in the comma-list to its real stable_id."""
    if not isinstance(constituent_ids_str, str):
        return None
    first = constituent_ids_str.split(',')[0].strip()
    return remap.get(first, first)  # fall back to the unit_id itself

new_sids = agg_routed.loc[late_mask, 'constituent_ids'].map(_proper_stable_id)
n_rerouted = int((new_sids != agg_routed.loc[late_mask, 'stable_id']).sum())
print(f'  rows whose stable_id changes after re-routing: {n_rerouted:,}')

agg_routed.loc[late_mask, 'stable_id'] = new_sids

# After re-routing, multiple rows may share the same (year, season, variable,
# stable_id). Sum them. We keep min_count=1 so all-NaN groups remain NaN
# rather than becoming 0.
agg_routed = (
    agg_routed
    .groupby(['year', 'season', 'variable', 'stable_id'], dropna=False, as_index=False)
    ['value'].sum(min_count=1)
)

# Re-compute the annual totals using the same season-handling rules from
# Section 3, but on the re-routed data.
print('\nRe-computing annual stable totals after re-route:')
stats_agg_routed_parsed = _parse_crop_and_metric(agg_routed)
area_stable = _compute_annual(stats_agg_routed_parsed, 'stable_id')

print(f'\narea_stable (re-routed): {len(area_stable):,} rows')

# Spot-check Adilabad rice: should now show data from 1997 onwards.
adi_sid = remap.get('IN.ADM2.00926')   # should be IN.ADM2.00003
adi_rice = area_stable[
    (area_stable['stable_id'] == adi_sid) & (area_stable['crop'] == 'rice')
].sort_values('year')
print(f'\nSpot check -- Adilabad rice under stable_id {adi_sid}:')
print(f'  {len(adi_rice)} years, range {adi_rice.year.min()}..{adi_rice.year.max()}')


# %% [markdown]
# ## 4. Construct the naive spliced series
#
# For each name-preserved event row (parent `P`, child `C`, event_year
# `T`), build the timeseries a naive researcher would see:
#
# - For years `< T`: use parent `P`'s area data
# - For years `>= T`: use same-named child `C`'s area data
#
# Each spliced series gets a synthetic `naive_id` of the form
# `{parent_id}__{child_id}__{T}` so we can run BEAST per
# `(naive_id, crop)` without collisions across events.
#
# Edge cases handled silently:
# - Parent has no pre-event data → skip (no "before").
# - Child has no post-event data → skip (no "after").
# - Combined series has < 8 years → BEAST will skip it in Section 5.
#

# %%
# --- Construct the naive name-matched series ------------------------
#
# A naive researcher sees the modern district name and pulls every stats row
# tagged with it. In our pipeline that corresponds to the UNION of all data
# filed under either the lineage parent_id OR the same-named child_id, across
# all years. We don't slice by event_year -- the whole point is to simulate
# the artifact a researcher creates by treating both IDs as one unit.
def _build_naive_series(annual):
    """The name-matched series for every name-preserved event, from one annual table.

    `annual` is a (unit_id, crop, year, value) table from `_compute_annual`. For
    each event, the parent's and the same-named child's rows are pooled into one
    series under `naive_id = {parent_id}__{child_id}__{event_year}`. The main run
    passes the variable BEAST scores; Section 7b passes area, to rank crops.
    Returns one long table over all events.
    """
    naive_rows = []
    for event_row in name_preserved_events.itertuples(index=False):
        parent_id = event_row.parent_id
        child_id = event_row.child_id
        event_year = int(event_row.event_year)
        naive_id = f'{parent_id}__{child_id}__{event_year}'

        # All rows for parent and child, across all years.
        parent_rows = annual[annual['unit_id'] == parent_id].copy()
        child_rows = annual[annual['unit_id'] == child_id].copy()

        # Skip if neither side has any data, or if combined they cover only one
        # of pre/post. We require at least one year strictly before the event AND
        # at least one at-or-after it, otherwise there is no before/after to
        # detect a breakpoint with.
        combined_years = set(parent_rows['year']) | set(child_rows['year'])
        if not any(y < event_year for y in combined_years):
            continue
        if not any(y >= event_year for y in combined_years):
            continue

        combined = pd.concat([parent_rows, child_rows], ignore_index=True)
        # If the same (crop, year) shows up under both ids (rare; late-reporting
        # parent overlapping with child), sum them. This is the conservative
        # choice: it mirrors what a name-matcher would compute if their tool
        # double-counted the year.
        combined = (
            combined.groupby(['crop', 'year'], as_index=False)['value']
            .sum(min_count=1)
        )
        combined['naive_id'] = naive_id
        combined['event_year'] = event_year
        combined['parent_id'] = parent_id
        combined['child_id'] = child_id
        combined['event_type'] = event_row.event_type
        combined['persisted_name'] = event_row.parent_name
        naive_rows.append(combined)
    return pd.concat(naive_rows, ignore_index=True)


# `area_pre` holds the variable BEAST scores in this run (area unless SBI_BEAST_VARIABLE
# says production); the name predates the production option.
naive_series = _build_naive_series(area_pre)
# The relevant stable group is the one containing the modern (child) unit.
# We use child_id rather than parent_id here -- many pre-1997 parents are not
# unioned with their children in the stable product (their lifespans ended
# before the base year), so remap[parent_id] would give wrong context for
# those events.
naive_series['stable_id'] = naive_series['child_id'].map(remap)

print(f'naive series:                    {len(naive_series):,} rows')
print(f'distinct naive_ids:              {naive_series["naive_id"].nunique():,}')
print(f'distinct (naive_id, crop) pairs: '
      f'{naive_series.groupby(["naive_id", "crop"]).ngroups:,}')

# Diagnostic: child not in remap (rare). These events get NaN stable_id and
# will be dropped from the stable side comparison (has_stable_post=False).
child_missing = (
    name_preserved_events[
        ~name_preserved_events['child_id'].isin(remap.keys())
    ]
    [['parent_id', 'child_id', 'event_year']]
)
print(f'\nchild_id missing from remap: {len(child_missing)} events')
if len(child_missing):
    display(child_missing.head())

# Diagnostic: parent and same-named child end up in DIFFERENT stable groups.
# This is mostly an artifact of pre-base-year parents not being unioned with
# their descendants in the stable product (pre-1997 parents have their own
# singleton stable_id). It is a real finding worth investigating separately,
# but it does not break this analysis (we use the child's stable_id).
mismatches = []
for event in name_preserved_events.itertuples(index=False):
    # If parent and child landed in DIFFERENT stable groups, the boundary did not
    # actually absorb the split and the comparison for that event is not valid.
    parent_group = remap.get(event.parent_id)
    child_group = remap.get(event.child_id)
    if (parent_group is not None and child_group is not None
            and parent_group != child_group):
        mismatches.append((event.parent_id, parent_group,
                           event.child_id, child_group, int(event.event_year)))
print(f'\nevents where remap[parent] != remap[child] (both present): '
      f'{len(mismatches)}')
print('(these still work in this analysis -- we route to the child\'s stable group.')
print(' worth investigating as a separate stable-product diagnostic.)')
if mismatches:
    print('first 5:')
    for row in mismatches[:5]:
        print(f'  parent={row[0]}->{row[1]}, child={row[2]}->{row[3]}, year={row[4]}')


# %% [markdown]
# ## 5. Run BEAST on the naive and stable series
#
# We use `stablebound.analyze_breakpoints` (which wraps the RBeast
# Bayesian changepoint detector). To keep the comparison apples-to-apples,
# both sides use the same season-exclusion rule from Section 3.
#
# The stable BEAST run is restricted to only the stable_ids touched by
# name-preserved events (a few hundred, not the full ~15K). Total runtime
# is ~3–5 minutes. Results are cached to disk; re-running this notebook
# will skip the recompute.
#
# To force a fresh run, delete the two CSV files in `_out/`:
# - `breakpoints_naive_area_per_crop.csv`
# - `breakpoints_stable_seasonal_area_per_crop.csv`
#

# %%
# --- Posterior provenance --------------------------------------------
# Whether a cached posterior was produced by a seeded BEAST run is not
# recoverable from the CSV itself, and it decides whether the headline below
# is reproducible or one draw. This used to be reported as a hardcoded
# `False`, which is worse than reporting nothing: it asserted a fact it never
# checked, and stayed False through a run that WAS seeded.
PROVENANCE_JSON = POSTERIORS / '_provenance.json'


# --- the cache is reused only for the inputs it was computed from (begin, 2026-12-16) ---
# Why: until 2026-12-16 a cached posterior was reused whenever its file existed, so the
# 2026-12-15/16 data fixes left the published breakpoint numbers on the posteriors of the
# day before. The stamp now records the sha256 of the four files the series are built from
# (BEAST_INPUTS); the cache is reused only when those, the seed, the missing-value mode, the
# variable and the stablebound version all match this run. Otherwise both posteriors are
# recomputed together (they must come from one run). figures/breakpoint_enrichment.py
# refuses a cache whose stamp does not match the same files.
BEAST_INPUTS = {'lineage.csv': PREPARED / 'lineage.csv',
                'crop_stats_long.csv': PREPARED / 'crop_stats_long.csv',
                'stats_aggregated.csv': OUT / 'stats_aggregated.csv',
                'remap.json': OUT / 'remap.json'}


def _input_hashes() -> dict:
    return {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in BEAST_INPUTS.items()}


def _this_run() -> dict:
    """What a fresh BEAST run here would be stamped with."""
    import stablebound
    return {'mcmc_seed': MCMC_SEED, 'missing': BEAST_MISSING, 'variable': BEAST_VARIABLE,
            'stablebound_version': stablebound.__version__, 'inputs': _input_hashes()}


def _record_posterior_provenance() -> None:
    """Stamp the seed, the missing-value mode, the variable, the package version and the
    input hashes beside freshly generated posteriors: the values this run actually used."""
    POSTERIORS.mkdir(parents=True, exist_ok=True)
    PROVENANCE_JSON.write_text(json.dumps(_this_run(), indent=2) + '\n')
# --- the cache is reused only for the inputs it was computed from (end) ---


def _posterior_provenance() -> dict:
    """What produced the posteriors now in POSTERIORS, as far as we can tell.

    Returns ``mcmc_seed: None`` for a cache with no stamp -- which means
    "generated before this was recorded", i.e. unseeded, but says so as an
    absence rather than asserting a seed it never saw. A stamp without a
    `missing` entry predates the option and was interpolated.
    """
    if PROVENANCE_JSON.exists():
        stamp = json.loads(PROVENANCE_JSON.read_text())
        stamp.setdefault('missing', 'interpolate')
        stamp.setdefault('variable', 'area')
        return stamp
    return {'mcmc_seed': None, 'missing': None, 'stablebound_version': None, 'variable': None}


# %%
# --- Run BEAST on the naive series -----------------------------------
# The variable is part of the file name, so a production run can never load area posteriors
# (or the reverse). For area these are the original names of the shipped cache.
NAIVE_CSV = POSTERIORS / f'breakpoints_naive_{BEAST_VARIABLE}_per_crop.csv'
STABLE_CSV = POSTERIORS / f'breakpoints_stable_seasonal_{BEAST_VARIABLE}_per_crop.csv'

# Reuse the cache only if both files exist and its stamp matches this run (2026-12-16).
_stamp_now = json.loads(PROVENANCE_JSON.read_text()) if PROVENANCE_JSON.exists() else {}
_stale = [k for k, v in _this_run().items() if _stamp_now.get(k) != v]
CACHE_CURRENT = NAIVE_CSV.exists() and STABLE_CSV.exists() and not _stale
if not CACHE_CURRENT:
    print('BEAST cache not reused:', 'files missing' if not (NAIVE_CSV.exists() and STABLE_CSV.exists())
          else f'stamp differs in {_stale}')

if CACHE_CURRENT:
    naive_posteriors = pd.read_csv(NAIVE_CSV)
    print(f'(loaded cached naive posteriors: {len(naive_posteriors):,} rows)')
else:
    print(f'Running BEAST on naive series (~3 min; seed {MCMC_SEED}, missing={BEAST_MISSING})...')
    naive_result = analyze_breakpoints(
        naive_series,
        value_col='value',
        group_cols=('naive_id', 'crop'),
        season_col=None,       # naive_series is already annual (Section 4)
        season_filter=None,
        min_years=8,
        mcmc_seed=MCMC_SEED,
        **_BEAST_KWARGS,
    )
    naive_posteriors = naive_result.per_series
    naive_posteriors.to_csv(NAIVE_CSV, index=False)
    _record_posterior_provenance()
    print(f'Saved {len(naive_posteriors):,} rows to {NAIVE_CSV.name}')

display(naive_posteriors.head())


# %%
# --- Run BEAST on the stable side (restricted to the same universe) --
if CACHE_CURRENT:
    stable_posteriors = pd.read_csv(STABLE_CSV)
    print(f'(loaded cached stable posteriors: {len(stable_posteriors):,} rows)')
else:
    # Only need stable_ids that appear in our universe.
    relevant_stable_ids = set(naive_series['stable_id'].dropna().unique())
    stable_subset = area_stable[area_stable['stable_id'].isin(relevant_stable_ids)]
    print(f'Running BEAST on {len(stable_subset):,} stable rows '
          f'({len(relevant_stable_ids):,} stable_ids)...')
    stable_result = analyze_breakpoints(
        stable_subset,
        value_col='value',
        group_cols=('stable_id', 'crop'),
        season_col=None,
        season_filter=None,
        min_years=8,
        mcmc_seed=MCMC_SEED,
        **_BEAST_KWARGS,
    )
    stable_posteriors = stable_result.per_series
    stable_posteriors.to_csv(STABLE_CSV, index=False)
    _record_posterior_provenance()
    print(f'Saved {len(stable_posteriors):,} rows to {STABLE_CSV.name}')

display(stable_posteriors.head())


# %% [markdown]
# ## 6. Classify each (event, crop) by event-window flag
#
# For each `(name-preserved event, crop)`, ask:
#
# - **`naive_flagged`** — any year in `[event_year - W, event_year + W]`
#   has naive posterior > threshold?
# - **`stable_flagged`** — same check on stable posteriors for the event's
#   stable_id.
#
# These two booleans give us a 2×2 table per `(event, crop)`. Section 7
# aggregates them.
#
# Defaults in Section 6 are `W = 1`, threshold `0.9` — these are the values behind the published headline. Section 9 sweeps both.
#

# %%
# --- Build the (event, crop) classification frame --------------------
WINDOW = 1          # +-1 year window around event_year (paper: "within +-1 year")   # EDIT
THRESHOLD = 0.9     # posterior > THRESHOLD counts as a flag (paper: 0.9)   # EDIT


def _build_posterior_lookup(df, id_col):
    """Return a dict: (id, crop) -> dict[year, posterior]."""
    lookup = {}
    for (key, crop), sub in df.groupby([id_col, 'crop']):
        lookup[(key, crop)] = dict(zip(sub['year'].astype(int), sub['posterior']))
    return lookup


naive_lookup = _build_posterior_lookup(naive_posteriors, 'naive_id')
stable_lookup = _build_posterior_lookup(stable_posteriors, 'stable_id')


def _in_window(posterior_dict, T, window, threshold):
    """True if any year in [T - window, T + window] has posterior > threshold."""
    for y in range(T - window, T + window + 1):
        if posterior_dict.get(y, 0.0) > threshold:
            return True
    return False


# One row per (event, crop) where the naive BEAST run produced posteriors.
naive_event_crop_keys = set(zip(naive_series['naive_id'], naive_series['crop']))

# Pre-index naive metadata by naive_id for fast lookup.
naive_meta = (
    naive_series.drop_duplicates('naive_id')
    .set_index('naive_id')[['parent_id', 'child_id', 'event_year',
                            'event_type', 'persisted_name', 'stable_id']]
)

classification_rows = []
for naive_id, crop in naive_event_crop_keys:
    meta = naive_meta.loc[naive_id]
    T = int(meta['event_year'])
    sid = meta['stable_id']

    naive_post = naive_lookup.get((naive_id, crop), {})
    stable_post = stable_lookup.get((sid, crop), {})

    # If BEAST didn't produce posteriors for naive (e.g. series < 8 years),
    # we can't evaluate this (event, crop). Skip.
    if not naive_post:
        continue

    classification_rows.append({
        'naive_id': naive_id,
        'parent_id': meta['parent_id'],
        'child_id': meta['child_id'],
        'event_year': T,
        'event_type': meta['event_type'],
        'persisted_name': meta['persisted_name'],
        'stable_id': sid,
        'crop': crop,
        'naive_flagged': _in_window(naive_post, T, WINDOW, THRESHOLD),
        'stable_flagged': _in_window(stable_post, T, WINDOW, THRESHOLD),
        'has_stable_post': bool(stable_post),
        'window': WINDOW,
        'threshold': THRESHOLD,
    })

classification = pd.DataFrame(classification_rows)
print(f'classification: {len(classification):,} (event, crop) rows')
# The full classification is saved for the area run only; a production run keeps it in
# memory. (Until 2026-12-16 this and the two CV tables below were written into the product
# folder out/06_stabilized/; they now go to this script's own folder.)
if BEAST_VARIABLE == 'area':
    ATTRIBUTION_CSV = ANALYSIS_OUT / 'event_attribution_area.csv'
    classification.to_csv(ATTRIBUTION_CSV, index=False)
    print(f'saved to {ATTRIBUTION_CSV.name}')
display(classification.head())


# %% [markdown]
# ## 7. Headline summary table
#
# The 2×2 table: `naive_flagged` (Yes/No) × `stable_flagged` (Yes/No).
# Three headline rates:
#
# - `P(naive flagged near event)` — how often the naive series shows a
#   breakpoint within ±W of the lineage event
# - `P(stable flagged near event)` — same metric on the stable side
# - `Reduction = (P_naive - P_stable) / P_naive` — fraction of naive
#   artifacts the stable product fixes
#
# Rows where the stable series was too short for BEAST are excluded from
# the comparison so we don't inflate the apparent reduction artificially.
#

# %%
# --- Headline summary ------------------------------------------------
def _summarize_2x2(df, label=''):
    """Print the 2x2 table and headline rates for a subset of classifications."""
    # AUDIT 2026-05-22: independently verified that 100% of
    # classification rows currently have has_stable_post=True
    # (every name-preserved event with valid naive series also
    # has stable posteriors). So this filter is a no-op for now,
    # but the guard remains for robustness if future events fall
    # into stable groups with insufficient post-event data.
    usable = df[df['has_stable_post']].copy()
    n_events = len(usable)
    # The four cells of the 2x2, named rather than a/b/c/d: every ratio below is
    # only interpretable if you know which cell is which.
    both_flagged = int((usable['naive_flagged'] & usable['stable_flagged']).sum())
    naive_only = int((usable['naive_flagged'] & ~usable['stable_flagged']).sum())
    stable_only = int((~usable['naive_flagged'] & usable['stable_flagged']).sum())
    neither = int((~usable['naive_flagged'] & ~usable['stable_flagged']).sum())

    # Marginal rates: how often each method flags a breakpoint at all.
    p_naive = (both_flagged + naive_only) / n_events if n_events else 0.0
    p_stable = (both_flagged + stable_only) / n_events if n_events else 0.0
    # The headline: the share of the naive flag rate the stable boundary removes.
    reduction = (p_naive - p_stable) / p_naive if p_naive else 0.0
    # Of the events naive flagged, the fraction stable does NOT -- i.e. those that
    # were boundary artifacts rather than real production shocks.
    fixed_fraction = (naive_only / (both_flagged + naive_only)
                      if (both_flagged + naive_only) else 0.0)

    tbl = pd.DataFrame(
        [[both_flagged, naive_only], [stable_only, neither]],
        index=['naive=Yes', 'naive=No'],
        columns=['stable=Yes', 'stable=No'],
    )
    print(f'=== {label} ===')
    print(tbl)
    print()
    print(f'N (event, crop) pairs:                 {n_events:,}')
    print(f'P(naive flagged near event):           {p_naive:.1%}')
    print(f'P(stable flagged near event):          {p_stable:.1%}')
    print(f'Reduction in attribution rate:         {reduction:.1%}')
    print(f'Naive-flagged events fixed by stable:  {fixed_fraction:.1%}  '
          f'({naive_only:,} / {both_flagged + naive_only:,})')
    print()


_summarize_2x2(classification, label=f'W = {WINDOW}, threshold = {THRESHOLD}')


# %% [markdown]
# ### 7b. Headline restricted to top-N producing crops per district
#
# The headline 2x2 above averages over every `(event, crop)` pair. Minor
# crops contribute lots of noisy single-flag-or-not booleans, which can
# dilute the overall signal. This cell repeats the same 2x2 metric but
# keeps only the **top-N crops** per modern district by total reported
# area on the naive side.
#
# Default N=3 (rice, wheat, plus whichever third crop dominates locally).
# Edit `TOP_N_HEADLINE` to try other values.
#
# **⚠️ The cell below is the source of the paper's 117 / 10 / 91.5% / 24% / 5%.**
# See the note at the top of this notebook for the mapping to the manuscript's attribution table.
#

# %%
# --- 7b. Top-N headline ----------------------------------------------
TOP_N_HEADLINE = 3       # crops per district in the headline table   # EDIT

# Compute per-(child_id, crop) total reported area on the naive side,
# then rank crops within each modern unit. Crops are always ranked on area. In a
# production run the area version of the naive series is rebuilt for this ranking
# only, so production is scored on the same (event, crop) pairs as area.
if BEAST_VARIABLE == 'area':
    ranking_series = naive_series
else:
    ranking_series = _build_naive_series(_compute_annual(stats_parsed, 'unit_id', 'area'))
naive_totals_h = (
    ranking_series.groupby(['child_id', 'crop'])['value']
    .sum(min_count=1).reset_index().rename(columns={'value': 'total_area'})
)
naive_totals_h['rank'] = (
    naive_totals_h.groupby('child_id')['total_area']
    .rank(method='first', ascending=False)
)
top_keys = (
    naive_totals_h[naive_totals_h['rank'] <= TOP_N_HEADLINE]
    [['child_id', 'crop']].drop_duplicates()
)
print(f'top-{TOP_N_HEADLINE} (child_id, crop) keys: {len(top_keys):,}')

# Filter the classification frame from Section 6 to those pairs.
classification_top = classification.merge(
    top_keys, on=['child_id', 'crop'], how='inner',
)
print(f'classification rows: '
      f'{len(classification):,} total -> '
      f'{len(classification_top):,} after top-{TOP_N_HEADLINE} filter')
print()

# Reuse the same summary helper from Section 7.
_summarize_2x2(
    classification_top,
    label=f'top-{TOP_N_HEADLINE} crops, W={WINDOW}, threshold={THRESHOLD}',
)


# %%
# --- Persist the headline 2x2 ----------------------------------------
#
# The original notebook printed these and stopped. 117 / 10 / 91.5% / 24% / 5%
# then existed ONLY as stored cell output -- clearing outputs without re-running
# destroyed the only artifact behind a published claim. Write them out.
_sub = classification_top[classification_top['has_stable_post']]
_a = int((( _sub['naive_flagged']) & ( _sub['stable_flagged'])).sum())
_b = int((( _sub['naive_flagged']) & (~_sub['stable_flagged'])).sum())
_c = int(((~_sub['naive_flagged']) & ( _sub['stable_flagged'])).sum())
_d = int(((~_sub['naive_flagged']) & (~_sub['stable_flagged'])).sum())
_n = len(_sub)

pd.DataFrame(
    [[_a, _b], [_c, _d]],
    index=['naive=Yes', 'naive=No'], columns=['stable=Yes', 'stable=No'],
).to_csv(ANALYSIS_OUT / 'attribution_2x2.csv')

_headline = {
    'window': WINDOW, 'threshold': THRESHOLD, 'top_n_crops': TOP_N_HEADLINE,
    'n_event_crop_pairs': _n,
    'naive_flagged': _a + _b,
    'still_flagged_under_stable': _a,
    'fixed_by_stable': _b,
    'pct_fixed': round(100 * _b / (_a + _b), 2) if (_a + _b) else None,
    'p_naive_flagged_pct': round(100 * (_a + _b) / _n, 2) if _n else None,
    'p_stable_flagged_pct': round(100 * (_a + _c) / _n, 2) if _n else None,
    # Derived, not asserted: None means the cache carries no stamp, so it
    # predates seeding and the counts above are one unreproducible draw.
    'posteriors_mcmc_seed': _posterior_provenance()['mcmc_seed'],
    'posteriors_missing_mode': _posterior_provenance()['missing'],
    'posteriors_stablebound_version': _posterior_provenance()['stablebound_version'],
    'posteriors_seeded': _posterior_provenance()['mcmc_seed'] is not None,
    'posteriors_source': str(POSTERIORS),
}
# The accounting behind the three percentages, on the same pairs: posterior years in the
# +-W windows, flagged years, flagged pairs, per side. The subset itself is persisted so
# the table can be rebuilt without re-running this notebook (review of 2026-09-10).
_sub.to_csv(ANALYSIS_OUT / 'event_attribution_top.csv', index=False)
_acct = {'naive_window_years': 0, 'naive_flagged_years': 0, 'stable_window_years': 0, 'stable_flagged_years': 0}
for _, _r in _sub.iterrows():
    _T = int(_r['event_year'])
    _n = naive_lookup.get((_r['naive_id'], _r['crop']), {})
    _s = stable_lookup.get((_r['stable_id'], _r['crop']), {})
    for _y in range(_T - WINDOW, _T + WINDOW + 1):
        _acct['naive_window_years'] += int(_y in _n)
        _acct['naive_flagged_years'] += int(_n.get(_y, 0.0) > THRESHOLD)
        _acct['stable_window_years'] += int(_y in _s)
        _acct['stable_flagged_years'] += int(_s.get(_y, 0.0) > THRESHOLD)
_headline.update(_acct)
_headline['naive_flagged_pairs'] = _a + _b
_headline['stable_flagged_pairs'] = _a + _c
_headline['new_under_stable'] = _c
# A production run says so in its numbers. The key is left out for area, so the shipped
# numbers.json keeps its exact bytes.
if BEAST_VARIABLE != 'area':
    _headline['variable'] = BEAST_VARIABLE
(ANALYSIS_OUT / 'numbers.json').write_text(json.dumps(_headline, indent=2) + '\n')

print('manuscript attribution table maps to:')
print(f"  {_headline['naive_flagged']} high-confidence breakpoints")
print(f"  fixes all but {_headline['still_flagged_under_stable']}")
print(f"  {_headline['pct_fixed']}% reduction")
print(f"  {_headline['p_naive_flagged_pct']}% -> {_headline['p_stable_flagged_pct']}% per-event rate")
print(f"\nwrote {ANALYSIS_OUT}/attribution_2x2.csv and numbers.json")


# %% [markdown]
# ## 4. Construct the naive name-matched series
#
# For each name-preserved event (parent `P`, child `C` sharing parent's name,
# event_year `T`), build the timeseries a researcher running naive name-matching
# against a modern shapefile would actually see.
#
# A name-matcher sees the modern district `"Adilabad"` and maps it to one
# modern unit_id (say `IN.ADM2.00926`). They then pull every stats row tagged
# with that name across every year — which in our pipeline is the **union of
# data filed under `parent_id` AND `child_id`**, across all years, regardless
# of when the lineage says the event happened.
#
# This matters because upstream data prep often routes pre-event data under the
# modern child ID (the source already "name-matched" pre-event years to the
# post-event unit). A splice that strictly partitions parent-pre + child-post
# misses that pre-event data and produces a sparse series BEAST can't analyze.
#
# Example: Adilabad 2016 Split. Parent `IN.ADM2.00003` only has 2015 + 2016
# data. Child `IN.ADM2.00926` has 1997–2014 + 2017–2023. The naive union spans
# 1997–2023 (27 points) with a clear step at the event year. The splice would
# have given 8 points and missed the step entirely.
#
# If the same year has rows under BOTH ids, we sum them (defensive — rare in
# practice, only happens with late-reporting parents).
#

# %% [markdown]
# ## 9. Sensitivities and per-event-type breakdown
#
# How robust is the headline reduction to the window size and threshold?
# The grid below sweeps:
#
# - `window ∈ {1, 2}`
# - `threshold ∈ {0.5, 0.6, 0.8}`
# - `event_type ∈ {ALL, Split, Merge, Redistribute}`
#
# A robust result should hold across reasonable parameter choices.
# The plot at the bottom shows reduction vs threshold, one line per
# window, faceted by event type.
#

# %%
# --- Sensitivity grid ------------------------------------------------
def _build_sensitivity_row(window, threshold):
    """
    Recompute naive/stable flags for any (window, threshold) combination
    from the cached posterior dicts. Returns a small DataFrame.
    """
    rows = []
    for naive_id, crop in naive_event_crop_keys:
        meta = naive_meta.loc[naive_id]
        T = int(meta['event_year'])
        sid = meta['stable_id']

        npost = naive_lookup.get((naive_id, crop), {})
        spost = stable_lookup.get((sid, crop), {})
        if not npost:
            continue

        rows.append({
            'event_type': meta['event_type'],
            'naive_flagged': _in_window(npost, T, window, threshold),
            'stable_flagged': _in_window(spost, T, window, threshold),
            'has_stable_post': bool(spost),
        })
    return pd.DataFrame(rows)


grid = []
for W in (1, 2):
    for thr in (0.5, 0.6, 0.8, 0.9, 0.95, 0.99):
        df = _build_sensitivity_row(W, thr)
        for event_type in ('ALL', 'Split', 'Merge', 'Redistribute'):
            # 'ALL' is the unfiltered set; the others restrict to one event type
            # so the sensitivity grid shows whether the result depends on which
            # kind of boundary change is being corrected.
            sub = df if event_type == 'ALL' else df[df['event_type'] == event_type]
            sub = sub[sub['has_stable_post']]
            n_events = len(sub)
            if n_events == 0:
                continue
            p_naive = sub['naive_flagged'].mean()
            p_stable = sub['stable_flagged'].mean()
            reduction = (p_naive - p_stable) / p_naive if p_naive else 0.0
            grid.append({
                'window': W, 'threshold': thr, 'event_type': event_type,
                'n_events': n_events,
                'p_naive': p_naive,
                'p_stable': p_stable,
                'reduction': reduction,
            })

grid_df = pd.DataFrame(grid)
print('Sensitivity grid:')
display(grid_df)


# %%
# --- Plot the sensitivity surface ------------------------------------
fig, axes = plt.subplots(1, 4, figsize=(15, 4), sharey=True)
for ax, et in zip(axes, ('ALL', 'Split', 'Merge', 'Redistribute')):
    for W in (1, 2):
        sub = grid_df[(grid_df['event_type'] == et) & (grid_df['window'] == W)]
        if sub.empty:
            continue
        LINES['reduction'].plot(ax, sub['threshold'], sub['reduction'], label=f'W = {W}')
    ax.set_xlabel('threshold')
    ax.set_title(et)
    ax.grid(alpha=0.3)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=8)
axes[0].set_ylabel('reduction = (P_naive - P_stable) / P_naive')
plt.tight_layout()
plt.show()


# %% [markdown]
# ## 10. Map of modern units involved in the analysis
#
# Colored polygons are the modern districts that show up as either a parent
# or a same-named child in our name-preserved event table. Grey polygons are
# all other Indian districts (shown lightly for geographic context).
#
# This is the population the headline reduction is computed over.
#

# %%
# --- Map: modern units involved in this analysis ---------------------
import geopandas as gpd

# Load the modern shapefile (one polygon per modern ADM2 district, with
# unit_id already attached by the regression pipeline).
modern_gdf = gpd.read_file(MODERN_SHP)
print(f'modern shapefile: {len(modern_gdf):,} districts')

# The modern district a naive researcher would name-match against is the
# SAME-NAMED CHILD of each name-preserved event. Parents are pre-event
# historical IDs that generally no longer exist in today's shapefile, so
# they don't belong on this map. (Intermediate IDs from chained events
# also drop out for the same reason -- only the latest descendant survives
# into the modern shapefile.)
child_ids = set(name_preserved_events['child_id'])
modern_gdf['in_analysis'] = modern_gdf['unit_id'].isin(child_ids)
n_in_modern = int(modern_gdf['in_analysis'].sum())
print(f'modern units in the analysis: {n_in_modern:,} '
      f'(of {len(child_ids):,} same-named child_ids; '
      'the rest are intermediate IDs in chained events that themselves '
      'got superseded by a later event)')

# Two-layer plot: grey background, colored foreground.
fig, ax = plt.subplots(figsize=(10, 11))
modern_gdf.plot(
    ax=ax, color='lightgrey', edgecolor='white', linewidth=0.3,
)
modern_gdf[modern_gdf['in_analysis']].plot(
    ax=ax, color='steelblue', edgecolor='white', linewidth=0.3,
)
ax.set_axis_off()
ax.set_title(
    f'Modern Indian districts in the lineage-event analysis '
    f'({n_in_modern} of {len(modern_gdf)})',
    fontsize=11,
)
plt.tight_layout()
plt.show()


# %% [markdown]
# ## 11. Coefficient-of-variation reduction per modern unit
#
# The metric:
#
# ```
# CV = std(values) / mean(values)
# reduction = -1*(1 - CV_stable / CV_naive)
# ```
#
# CV measures how much a series wiggles **relative to its own mean**, so it's
# **scale-invariant**. That matters here because the stable series sums more
# constituents (parent + all children) than the naive series (parent + one
# same-named child), so its raw variance is mechanically larger even when it's
# "smoother." CV cancels that out.
#
# Interpretation:
#
# - **Positive (green)**: the stable series is relatively smoother around its
#   mean than the naive series — the lineage-event artifact was removed.
# - **Zero**: same relative wiggle on both sides — there wasn't an artifact
#   worth removing, or it survived aggregation.
# - **Negative (red)**: the stable series wiggles more, in relative terms.
#   Usually this is because the stable group captures a real long-run trend
#   (agricultural growth, intensification) that the naive view, with its sparse
#   pre-event coverage, missed.
#
# We aggregate per modern unit by taking the **median** reduction across crops.
#

# %%
# --- Per-(event, crop) CV reduction ---------------------------------
#
# CV = std/mean. Scale-invariant; suitable for comparing series whose
# absolute magnitudes differ (the stable side aggregates more constituents
# and therefore has larger values than the naive side).
MIN_YEARS_FOR_VAR = 5    # EDIT
EPS = 1e-9   # guard against divide-by-zero on near-flat naive series


def _cv(values):
    """Return coefficient of variation (std/mean), or NaN if undefined."""
    v = pd.Series(values).dropna()
    if len(v) < MIN_YEARS_FOR_VAR:
        return float('nan')
    m = v.mean()
    if abs(m) < EPS:
        return float('nan')
    return float(v.std(ddof=0) / m)


variance_rows = []
for er in name_preserved_events.itertuples(index=False):
    p, c, T = er.parent_id, er.child_id, int(er.event_year)
    naive_id = f'{p}__{c}__{T}'
    sid = remap.get(c)
    if sid is None:
        continue

    naive_sub = naive_series[naive_series['naive_id'] == naive_id]
    if naive_sub.empty:
        continue

    for crop, n_grp in naive_sub.groupby('crop'):
        cv_naive = _cv(n_grp['value'])
        if pd.isna(cv_naive) or cv_naive < EPS:
            # No meaningful naive variability to reduce; skip this pair.
            continue
        s_grp = area_stable[
            (area_stable['stable_id'] == sid) & (area_stable['crop'] == crop)
        ]
        cv_stable = _cv(s_grp['value'])
        if pd.isna(cv_stable):
            continue

        reduction = -1*(1.0 - (cv_stable / cv_naive))
        variance_rows.append({
            'parent_id': p, 'child_id': c, 'event_year': T,
            'event_type': er.event_type, 'crop': crop,
            'cv_naive': cv_naive, 'cv_stable': cv_stable,
            'reduction': reduction,
        })


variance_df = pd.DataFrame(variance_rows)
print(f'CV reduction rows: {len(variance_df):,} (event, crop) pairs')
print()
print('Distribution of CV reduction:')
print(variance_df['reduction'].describe().to_string())

variance_df.to_csv(ANALYSIS_OUT / 'cv_reduction_area.csv', index=False)
print(f'\nsaved to cv_reduction_area.csv')


# %%
# --- Map: median CV reduction per modern unit ------------------------
per_unit = (
    variance_df.groupby('child_id')['reduction']
    .median()
    .reset_index()
    .rename(columns={'child_id': 'unit_id'})
)
print(f'modern units with a CV-reduction score: {len(per_unit):,}')

mapped = modern_gdf.merge(per_unit, on='unit_id', how='left')
print(f'  scored units present in modern shapefile: '
      f'{mapped["reduction"].notna().sum():,}')

# Clip to a sensible visualization range. Real outliers exist (CV can be
# tiny on a near-flat series, blowing up the ratio), but for the map a
# bounded range is more readable.
CLIP_LO, CLIP_HI = -0.4, 0.4
mapped['reduction_clipped'] = mapped['reduction'].clip(CLIP_LO, CLIP_HI)

fig, ax = plt.subplots(figsize=(10, 11))
mapped[mapped['reduction'].isna()].plot(
    ax=ax, color='lightgrey', edgecolor='white', linewidth=0.3,
)
mapped[mapped['reduction'].notna()].plot(
    ax=ax, column='reduction_clipped',
    cmap='RdBu', vmin=CLIP_LO, vmax=CLIP_HI,
    edgecolor='white', linewidth=0.3,
    legend=True,
    legend_kwds={'label': 'median CV reduction (1 - CV_stable / CV_naive)',
                 'shrink': 0.5},
)
ax.set_axis_off()
ax.set_title(
    'CV reduction per modern unit (median across crops)\n'
    'green = stable series is relatively smoother than naive (artifact removed)\n'
    'red = stable series has relatively more variability',
    fontsize=10,
)
plt.tight_layout()
plt.show()

# Summary numbers.
print()
print(f'Fraction with reduction:         '
      f'{(per_unit["reduction"] < 0).mean():.1%}')
print(f'Fraction with >25% reduction:             '
      f'{(per_unit["reduction"] < -0.25).mean():.1%}')
print(f'Fraction with inflation:              '
      f'{(per_unit["reduction"] > 0).mean():.1%}')
print(f'Fraction with no change:         '
      f'{(per_unit["reduction"] == 0).mean():.1%}')
print(f'Median CV reduction across scored units: '
      f'{per_unit["reduction"].median():.2%}')


# %% [markdown]
# ### 11a. Raw CV reduction, top-N crops per district
#
# Same scale-invariant CV metric as Section 11 — `1 - CV_stable / CV_naive`
# over the **entire** timeseries (not detrended) — but restricted to the
# **top-N crops per modern unit** by total reported area. Minor crops with
# sparse, noisy series add no signal and pull the median down, so dropping
# them gives a cleaner per-district picture.
#
# This sits between Section 11 (all crops, no detrend) and Section 11b
# (top-N crops, detrended) for direct comparison.
#

# %%
# --- Raw CV reduction, top-N crops only ------------------------------
TOP_N_CROPS_RAW = 3      # mirror Section 11b's default   # EDIT

# Compute total reported area per (event, crop) from the naive side so we
# can rank crops within each modern unit (child_id) the same way 11b does.
naive_totals = (
    naive_series.groupby(['child_id', 'crop'])['value']
    .sum(min_count=1)
    .reset_index()
    .rename(columns={'value': 'total_area'})
)

# Join total_area into the raw variance_df from Section 11.
raw_with_totals = variance_df.merge(
    naive_totals, on=['child_id', 'crop'], how='left',
)

# Rank crops within each modern unit by total reported area (1 = biggest).
raw_with_totals['rank_in_unit'] = (
    raw_with_totals.groupby('child_id')['total_area']
    .rank(method='first', ascending=False)
)
top_n_raw = raw_with_totals[raw_with_totals['rank_in_unit'] <= TOP_N_CROPS_RAW].copy()

print(f'rows after restricting to top {TOP_N_CROPS_RAW} crops per unit: '
      f'{len(top_n_raw):,}  (of {len(raw_with_totals):,} total)')
print()
print('Distribution of raw CV reduction (top-N only):')
print(top_n_raw['reduction'].describe().to_string())

# Per-unit median over the top-N filter.
per_unit_raw = (
    top_n_raw.groupby('child_id')['reduction']
    .median()
    .reset_index()
    .rename(columns={'child_id': 'unit_id'})
)
print(f'\nmodern units scored (top {TOP_N_CROPS_RAW} crops, median): '
      f'{len(per_unit_raw):,}')

mapped_raw = modern_gdf.merge(per_unit_raw, on='unit_id', how='left')
print(f'  scored units present in modern shapefile: '
      f'{mapped_raw["reduction"].notna().sum():,}')

CLIP_LO, CLIP_HI = -1.0, 1.0
mapped_raw['reduction_clipped'] = mapped_raw['reduction'].clip(CLIP_LO, CLIP_HI)

fig, ax = plt.subplots(figsize=(10, 11))
mapped_raw[mapped_raw['reduction'].isna()].plot(
    ax=ax, color='lightgrey', edgecolor='white', linewidth=0.3,
)
mapped_raw[mapped_raw['reduction'].notna()].plot(
    ax=ax, column='reduction_clipped',
    cmap='RdBu', vmin=CLIP_LO, vmax=CLIP_HI,
    edgecolor='white', linewidth=0.3,
    legend=True,
    legend_kwds={'label':
                 f'raw CV reduction (median of top {TOP_N_CROPS_RAW} crops)',
                 'shrink': 0.5},
)
ax.set_axis_off()
ax.set_title(
    f'Raw CV reduction, top {TOP_N_CROPS_RAW} crops/unit\n'
    'green = stable series is relatively smoother than naive (artifact removed)\n'
    'red = stable series has relatively more variability',
    fontsize=10,
)
plt.tight_layout()
plt.show()

print()
print(f'Median raw CV reduction across units (top {TOP_N_CROPS_RAW}): '
      f'{per_unit_raw["reduction"].median():.2%}')
print(f'Fraction with >0% reduction:              '
      f'{(per_unit_raw["reduction"] > 0).mean():.1%}')
print(f'Fraction with >50% reduction:             '
      f'{(per_unit_raw["reduction"] > 0.5).mean():.1%}')
print(f'Fraction with inflation:         '
      f'{(per_unit_raw["reduction"] < 0).mean():.1%}')


# %%

# %% [markdown]
# ### 11b. Detrended residual reduction (top-N crops per district)
#
# The CV reduction above measures relative variability over the **entire**
# timeseries, so it's dragged down by climate trends and noise that have
# nothing to do with the lineage event. Two refinements here:
#
# 1. **Detrend each series independently** before computing CV. We fit a linear
#    trend `value ~ a + b * year` to each side, take residuals, and use
#    `std(residuals) / |mean(values)|` as the detrended CV. A series that
#    "follows a trend" gets that trend absorbed by the fit; a series with a
#    step has the step survive as residual variance.
#
# 2. **Restrict to top-N crops per district** (default N=3, by total reported
#    area). Minor crops with sparse, noisy series add no signal and pull the
#    median toward zero. Major crops are the ones a researcher would care
#    about anyway.
#
# Reduction:
#
# ```
# reduction = 1 - detrended_cv(stable) / detrended_cv(naive)
# ```
#
# Same color convention: green = stable is relatively smoother around its trend
# than naive (artifact removed cleanly), red = stable wiggles more around its
# trend (real shifts the naive view missed).
#

# %%
# --- Detrended residual reduction, top-N crops per district ---------
TOP_N_CROPS = 3      # how many top crops per modern unit to keep   # EDIT
MIN_YEARS_FOR_FIT = 5    # EDIT


def _detrended_cv(years, values):
    """
    std(residuals after linear detrend) / |mean(values)|.
    Returns NaN if series is too short or has zero mean.
    """
    y = pd.Series(values, index=years).dropna()
    if len(y) < MIN_YEARS_FOR_FIT:
        return float('nan')
    m = y.mean()
    if abs(m) < EPS:
        return float('nan')
    x = np.asarray(y.index, dtype=float)
    v = y.values
    # numpy polyfit returns slope, intercept for deg=1.
    slope, intercept = np.polyfit(x, v, 1)
    residuals = v - (slope * x + intercept)
    return float(np.std(residuals, ddof=0) / abs(m))


detrended_rows = []
for er in name_preserved_events.itertuples(index=False):
    p, c, T = er.parent_id, er.child_id, int(er.event_year)
    naive_id = f'{p}__{c}__{T}'
    sid = remap.get(c)
    if sid is None:
        continue

    naive_sub = naive_series[naive_series['naive_id'] == naive_id]
    if naive_sub.empty:
        continue

    for crop, n_grp in naive_sub.groupby('crop'):
        n_years = n_grp['year'].values
        n_vals = n_grp['value'].values
        cv_naive = _detrended_cv(n_years, n_vals)
        if pd.isna(cv_naive) or cv_naive < EPS:
            continue
        s_grp = area_stable[
            (area_stable['stable_id'] == sid) & (area_stable['crop'] == crop)
        ]
        if s_grp.empty:
            continue
        cv_stable = _detrended_cv(s_grp['year'].values, s_grp['value'].values)
        if pd.isna(cv_stable):
            continue
        # Also compute the crop's total reported area (across all years on
        # the NAIVE side) so we can rank crops per modern unit.
        total_area = float(n_grp['value'].sum(skipna=True))
        reduction = 1.0 - (cv_stable / cv_naive)
        detrended_rows.append({
            'parent_id': p, 'child_id': c, 'event_year': T,
            'event_type': er.event_type, 'crop': crop,
            'cv_naive': cv_naive, 'cv_stable': cv_stable,
            'reduction': reduction,
            'total_area': total_area,
        })


detrended_df = pd.DataFrame(detrended_rows)
print(f'detrended-CV rows: {len(detrended_df):,} (event, crop) pairs')
print()
print('Distribution of detrended-CV reduction (all crops):')
print(detrended_df['reduction'].describe().to_string())

# Filter to top-N crops per (child_id) by total reported area.
detrended_df['rank_in_unit'] = (
    detrended_df.groupby('child_id')['total_area']
    .rank(method='first', ascending=False)
)
top_n = detrended_df[detrended_df['rank_in_unit'] <= TOP_N_CROPS].copy()
print(f'\nrows after restricting to top {TOP_N_CROPS} crops per unit: '
      f'{len(top_n):,}')
print('Distribution of detrended-CV reduction (top-N crops only):')
print(top_n['reduction'].describe().to_string())

detrended_df.to_csv(ANALYSIS_OUT / 'detrended_cv_reduction_area.csv', index=False)
print(f'\nsaved to detrended_cv_reduction_area.csv')


# %%
# --- Map: detrended-CV reduction (top-N crops), per modern unit -----
per_unit = (
    top_n.groupby('child_id')['reduction']
    .median()
    .reset_index()
    .rename(columns={'child_id': 'unit_id'})
)
print(f'modern units scored (top {TOP_N_CROPS} crops, median): {len(per_unit):,}')

mapped = modern_gdf.merge(per_unit, on='unit_id', how='left')
print(f'  scored units present in modern shapefile: '
      f'{mapped["reduction"].notna().sum():,}')

CLIP_LO, CLIP_HI = -1.0, 1.0
mapped['reduction_clipped'] = mapped['reduction'].clip(CLIP_LO, CLIP_HI)

fig, ax = plt.subplots(figsize=(10, 11))
mapped[mapped['reduction'].isna()].plot(
    ax=ax, color='lightgrey', edgecolor='white', linewidth=0.3,
)
mapped[mapped['reduction'].notna()].plot(
    ax=ax, column='reduction_clipped',
    cmap='RdBu', vmin=CLIP_LO, vmax=CLIP_HI,
    edgecolor='white', linewidth=0.3,
    legend=True,
    legend_kwds={'label':
                 f'detrended-CV reduction (median of top {TOP_N_CROPS} crops)',
                 'shrink': 0.5},
)
ax.set_axis_off()
ax.set_title(
    f'Detrended-residual variance reduction, top {TOP_N_CROPS} crops/unit\n'
    'Blue = step survives in naive but absorbed by trend on stable (artifact removed)\n'
    'Red = stable has more residual variance than naive even after detrending',
    fontsize=10,
)
plt.tight_layout()
plt.show()

print()
print(f'Median detrended-CV reduction across units (top {TOP_N_CROPS}): '
      f'{per_unit["reduction"].median():.2%}')
print(f'Fraction with >0% reduction:              '
      f'{(per_unit["reduction"] > 0).mean():.1%}')
print(f'Fraction with >50% reduction:             '
      f'{(per_unit["reduction"] > 0.5).mean():.1%}')
print(f'Fraction with negative reduction:         '
      f'{(per_unit["reduction"] < 0).mean():.1%}')


# %%
