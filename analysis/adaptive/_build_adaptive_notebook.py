"""Generate notebooks/india_adaptive_coarsening.ipynb from cell sources here.

This script is the source of truth for the notebook — edit the CELLS list
below and rerun to regenerate the .ipynb. Kept in notebooks/ alongside the
generated file so the relationship is obvious.
"""
from __future__ import annotations

import json
from pathlib import Path


def md(src: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": src.splitlines(keepends=True),
    }


def code(src: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": src.splitlines(keepends=True),
    }


CELLS = [
    md("""# India adaptive coarsening (experimental)

Adaptive mesh on top of the **1997 StableBoundary**. For each of the top-5 crops by
national total production, greedily merge low-production stable polygons with their
spatially contiguous neighbors, preferring merges that yield more compact (circle-like)
shapes, until every polygon meets a production-floor threshold.

**Scope:** notebook-only experiment, no package code touched. Output GeoJSONs and
audit CSVs are intended as a handoff artifact for remote-sensing comparisons where
boosted statistical signal-to-noise matters more than administrative interpretability.

**Methodology notes:**
- Criterion = total production (tonnes) summed over full reported history (1997–2022).
- Per-crop meshes diverge — rice geography differs from cotton geography.
- Production is the *gate* (a polygon at threshold is frozen); Polsby–Popper
  compactness is the *selector* among candidate merges.
- No cross-state constraint. Merges can cross coarse_id boundaries. The whole
  point of this experiment is to trade interpretability for S/N.
- CV reduction expected to be sublinear in n_merged because crop series are
  spatially correlated. The notebook measures actual reduction, doesn't assume it.
"""),
    md("## 1. Imports + setup"),
    code("""from __future__ import annotations

import json
import math
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ipywidgets import interact, widgets
from shapely.ops import unary_union

REPO = Path('../../stablebound').resolve()  # sibling package-repo checkout
# Make `stablebound` importable when the kernel doesn't have it installed
# (e.g. pygeo env used by jupyter nbconvert; see [[jupyter-kernel-for-geo-notebooks]]).
_src = str(REPO / 'src')
if _src not in sys.path:
    sys.path.insert(0, _src)
IN_DIR = REPO / 'regression' / 'india' / '_out'
OUT_DIR = Path('_adaptive_out')
OUT_DIR.mkdir(exist_ok=True)
print('repo:', REPO)
print('inputs:', IN_DIR)
print('outputs:', OUT_DIR.resolve())
"""),
    md("""## 2. Load cached inputs (1997 stable boundary + aggregated stats + remap)

We use the cached artifacts under `regression/india/_out/` rather than rebuilding —
the StableBoundary at `target_year=1997` is already there from the regression run.
"""),
    code("""stable_gdf = gpd.read_file(IN_DIR / 'stable_1997.geojson')
print('stable_1997.geojson:', len(stable_gdf), 'polygons,', stable_gdf.crs)
display(stable_gdf.head(2))

stats = pd.read_csv(IN_DIR / 'stats_aggregated.csv')
# DESAGRI 2023 release is partial — see notebooks/india_data_summary.ipynb
# §8 nuances. Crop the analysis window to the complete 1997-2022 slice.
_n_full = len(stats)
stats = stats[stats['year'] <= 2022].reset_index(drop=True)
print(f'stats_aggregated.csv: {len(stats):,} rows (dropped {_n_full - len(stats):,} '
      f'partial 2023 rows), {stats["stable_id"].nunique()} distinct stable_ids, '
      f'years {stats["year"].min()}-{stats["year"].max()}')
display(stats.head(2))

with open(IN_DIR / 'remap.json') as f:
    remap = json.load(f)
print('remap.json:', len(remap), 'unit_id->stable_id entries')
"""),
    md("""## 3. Late-reporting reroute

The package surfaces `late_reporting=True` rows under their own singleton stable_id
(transparency feature). For this analysis we want the unified view: re-route those
rows to their proper stable group via `remap[constituent_id]`, then groupby+sum.

This mirrors the convention used in the existing breakpoint analysis notebooks
(see memory `feedback_breakpoint_methodology_2026_05_22`).
"""),
    code("""def reroute_late(stats: pd.DataFrame, remap: dict) -> pd.DataFrame:
    df = stats.copy()
    # For late-reporting rows, the surfaced stable_id IS the unit_id.
    # remap[unit_id] gives the proper stable group.
    late_mask = df['late_reporting'] == True
    df.loc[late_mask, 'stable_id'] = df.loc[late_mask, 'stable_id'].map(remap)
    df = df.dropna(subset=['stable_id'])
    # Re-aggregate so split rows for the same (year, season, variable, stable_id)
    # collapse into one. Use sum(min_count=1) so all-NaN stays NaN.
    grouped = (
        df.groupby(['year', 'season', 'variable', 'stable_id'], as_index=False)['value']
        .sum(min_count=1)
    )
    return grouped


stats_rerouted = reroute_late(stats, remap)
print('after reroute:', len(stats_rerouted), 'rows,',
      stats_rerouted['stable_id'].nunique(), 'distinct stable_ids')

# Restrict to stable_ids that have geometry. We can't merge a stable_id with
# no polygon. Drop any that vanish.
gdf_ids = set(stable_gdf['stable_id'])
stats_rerouted = stats_rerouted[stats_rerouted['stable_id'].isin(gdf_ids)]
print('after geometry filter:', stats_rerouted['stable_id'].nunique(), 'stable_ids with polygons')
"""),
    md("""## 4. Top-5 crops by national production

Rank crops by total reported production (tonnes) over the full window, pick the top 5
— this is the universe of meshes we'll build.
"""),
    code("""prod_only = stats_rerouted[stats_rerouted['variable'].str.endswith('_production_mt')].copy()
prod_only['crop'] = prod_only['variable'].str.removesuffix('_production_mt')

national_totals = (
    prod_only.groupby('crop')['value'].sum().sort_values(ascending=False)
)
print('Top-10 crops by national production (tonnes, full history):')
display(national_totals.head(10).to_frame('total_tonnes'))

TOP_N = 5
TOP_CROPS = national_totals.head(TOP_N).index.tolist()
print(f'Top {TOP_N} crops for adaptive coarsening:', TOP_CROPS)
"""),
    md("""## 5. Rook adjacency for stable polygons

Reuse the `sjoin(predicate="touches")` pattern from `src/stablebound/validate.py:674-700`,
adapted to operate on stable polygons (keyed by stable_id) instead of unit polygons.
Computed once and cached — every per-crop merge reuses it.
"""),
    code("""def build_stable_adjacency(gdf: gpd.GeoDataFrame) -> dict[str, set[str]]:
    '''Build a {stable_id: set(neighbor_stable_ids)} dict via spatial self-join.'''
    # Repair geometries defensively; sjoin can give odd results on invalid ones.
    g = gdf[['stable_id', 'geometry']].copy()
    g['geometry'] = g['geometry'].apply(
        lambda x: x if (x is None or x.is_valid) else x.buffer(0)
    )
    g = g.set_index('stable_id')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        joined = g.sjoin(g, predicate='touches', how='inner')
    neighbors: dict[str, set[str]] = defaultdict(set)
    right_col = 'index_right' if 'index_right' in joined.columns else next(
        c for c in joined.columns if c.endswith('_right')
    )
    for left_id, right_id in zip(joined.index, joined[right_col]):
        if left_id != right_id:
            neighbors[left_id].add(right_id)
    return dict(neighbors)


ADJACENCY = build_stable_adjacency(stable_gdf)
n_neighbors = pd.Series({k: len(v) for k, v in ADJACENCY.items()})
print(f'adjacency built: {len(ADJACENCY)} polygons with >=1 neighbor')
print(f'median neighbors: {n_neighbors.median():.0f}, max: {n_neighbors.max()}, isolated: {len(stable_gdf) - len(ADJACENCY)}')
"""),
    md("""## 6. Polsby–Popper compactness helper

`PP = 4π·area / perimeter²`. Score in [0, 1]; a circle scores 1, a thin sliver
approaches 0. Standard isoperimetric compactness measure.
"""),
    code("""def polsby_popper(geom) -> float:
    '''Compactness in [0, 1]. Circle = 1, sliver -> 0. Returns NaN on zero perimeter.'''
    if geom is None or geom.is_empty:
        return float('nan')
    perim = geom.length
    if perim <= 0:
        return float('nan')
    return 4.0 * math.pi * geom.area / (perim * perim)
"""),
    md("""## 7. Greedy compactness-aware merge

For one crop's production score frame:
1. Below-threshold polygons are merged with the contiguous neighbor that maximizes
   post-merge Polsby–Popper. Ties broken by lower neighbor score (prefer absorbing
   smaller neighbors over eating into already-fine large ones).
2. Production is the **gate** — at-or-above-threshold polygons are frozen.
3. Zero-production polygons (the crop isn't grown there) always count as below-
   threshold and merge with neighbors, even when threshold itself is 0. There's
   no signal to preserve in a zero polygon.
4. Loop until every below-threshold polygon has no neighbors left to merge with
   (orphans remain as-is; they're logged in the audit).
"""),
    code("""def adaptive_merge(
    scores: dict[str, float],
    adjacency: dict[str, set[str]],
    polygons: dict[str, object],
    threshold: float,
    verbose: bool = False,
) -> tuple[dict[str, str], list[dict], dict]:
    '''
    Greedy compactness-aware merging.

    Returns (mapping, audit, state):
      mapping  : stable_id -> adaptive_id (lex-smallest original ID in each group)
      audit    : per-merge step records
      state    : {adaptive_id: {'members':..., 'score':..., 'compactness':..., 'polygon':...}}
    '''
    # Working state, all keyed by current group root.
    g_scores: dict[str, float] = dict(scores)
    g_polys: dict[str, object] = dict(polygons)
    g_neighbors: dict[str, set[str]] = {k: set(v) for k, v in adjacency.items()}
    parent: dict[str, str] = {k: k for k in g_scores}
    members: dict[str, set[str]] = {k: {k} for k in g_scores}
    audit: list[dict] = []

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    # Polygons with no entry in scores (geometry exists, no production for this crop)
    # are treated as score=0 — they're below threshold and eligible to be absorbed.

    iteration = 0
    while True:
        # Find lowest-score below-threshold group with at least one neighbor.
        # Zero-production polygons always count as below-threshold even if
        # threshold == 0 — there's no S/N to preserve there.
        candidates = [
            r for r in g_scores
            if (g_scores[r] < threshold or g_scores[r] == 0)
            and g_neighbors.get(r, set())
        ]
        if not candidates:
            break
        # Lex tiebreak for determinism if two groups have identical scores.
        candidates.sort(key=lambda r: (g_scores[r], r))
        p = candidates[0]

        # Score each neighbor merge by post-merge Polsby–Popper; tiebreak on lower neighbor score.
        best = None  # (-pp_after, neighbor_score, neighbor_id)
        best_polygon = None
        for n in g_neighbors[p]:
            try:
                merged_geom = unary_union([g_polys[p], g_polys[n]])
            except Exception:
                continue
            pp_after = polsby_popper(merged_geom)
            if math.isnan(pp_after):
                continue
            key = (-pp_after, g_scores[n], n)
            if best is None or key < best:
                best = key
                best_polygon = merged_geom

        if best is None:
            # No valid merge for this polygon; mark its neighbors empty so we skip it next loop.
            g_neighbors[p] = set()
            continue

        neighbor = best[2]
        pp_after = -best[0]
        merged_score = g_scores[p] + g_scores[neighbor]

        # Union: keep the lex-smallest as the new root for determinism (matches package convention).
        new_root = min(p, neighbor)
        old_root = neighbor if new_root == p else p

        parent[old_root] = new_root
        members[new_root] = members[p] | members[neighbor]
        if old_root in members:
            del members[old_root]
        g_polys[new_root] = best_polygon
        g_scores[new_root] = merged_score
        merged_neighbors = (g_neighbors.get(p, set()) | g_neighbors.get(neighbor, set())) - {p, neighbor}
        g_neighbors[new_root] = merged_neighbors
        # Patch every other group's neighbor sets so references to the old root
        # become references to the new root.
        for other in list(merged_neighbors):
            if other in g_neighbors:
                s = g_neighbors[other]
                if p in s or neighbor in s:
                    s.discard(p)
                    s.discard(neighbor)
                    s.add(new_root)
        if old_root != new_root:
            g_scores.pop(old_root, None)
            g_polys.pop(old_root, None)
            g_neighbors.pop(old_root, None)

        audit.append({
            'iteration': iteration,
            'merged_into': new_root,
            'absorbed': old_root,
            'merged_score': merged_score,
            'pp_after': pp_after,
            'n_members_after': len(members[new_root]),
        })
        iteration += 1
        if verbose and iteration % 50 == 0:
            print(f'  iter {iteration}, remaining below-threshold: {sum(1 for r in g_scores if g_scores[r] < threshold)}')

    # Flatten parent map and emit final assignment.
    mapping = {k: find(k) for k in parent}
    state = {
        root: {
            'members': members[root],
            'score': g_scores[root],
            'compactness': polsby_popper(g_polys[root]),
            'polygon': g_polys[root],
        }
        for root in members
    }
    return mapping, audit, state
"""),
    md("""## 8. Variable-aware data helpers + CV utilities

Score the merge gate by **production (tonnes)**, **area (ha)**, or **yield (t/ha)**.
Production and area are extensive (sum constituents); yield is intensive and must
be combined by summing production AND area separately per year then dividing.

CV formulas match the existing breakpoint analysis convention: `std(values, ddof=0) /
abs(mean(values))`, skip series with < 5 years. Series are keyed by year (pandas
Series with year as index) so cross-constituent combine aligns properly — fixing a
latent bug where positional concat silently misaligned constituents with different
reporting windows.
"""),
    code("""UNITS = {'production': 't', 'area': 'ha', 'yield': 't/ha'}


def cv_raw(values) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) < 5:
        return float('nan')
    m = abs(np.mean(arr))
    if m < 1e-9:
        return float('nan')
    return float(np.std(arr, ddof=0) / m)


def cv_detrended(values) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) < 5:
        return float('nan')
    m = abs(np.mean(arr))
    if m < 1e-9:
        return float('nan')
    x = np.arange(len(arr), dtype=float)
    slope, intercept = np.polyfit(x, arr, 1)
    resid = arr - (slope * x + intercept)
    return float(np.std(resid, ddof=0) / m)


def _annual_series_by_id(stats_rerouted: pd.DataFrame, variable: str) -> dict[str, pd.Series]:
    df = stats_rerouted[stats_rerouted['variable'] == variable]
    annual = df.groupby(['stable_id', 'year'], as_index=False)['value'].sum(min_count=1)
    return {sid: g.set_index('year')['value'].dropna().sort_index()
            for sid, g in annual.groupby('stable_id')}


def variable_data(stats_rerouted: pd.DataFrame, crop: str, variable_mode: str):
    '''Returns (scores: dict[sid -> float], series: dict[sid -> pd.Series indexed by year],
    aux: dict | None).

    scores[sid] is the merge gate — total over history for extensive variables, or
    total_production / total_area for yield.
    series[sid] is the per-year series used for CV computation.
    aux carries the underlying production + area series for yield mode so that
    multi-constituent merges can recombine via sum_prod / sum_area per year.'''
    if variable_mode in ('production', 'area'):
        suffix = 'production_mt' if variable_mode == 'production' else 'area_ha'
        series = _annual_series_by_id(stats_rerouted, f'{crop}_{suffix}')
        scores = {sid: float(s.sum()) for sid, s in series.items() if s.sum() > 0}
        return scores, series, None
    elif variable_mode == 'yield':
        prod = _annual_series_by_id(stats_rerouted, f'{crop}_production_mt')
        area = _annual_series_by_id(stats_rerouted, f'{crop}_area_ha')
        # Per-id weighted-mean yield = total_prod / total_area (skip when area=0).
        scores = {}
        series = {}
        for sid in set(prod) | set(area):
            p_total = float(prod.get(sid, pd.Series(dtype=float)).sum())
            a_total = float(area.get(sid, pd.Series(dtype=float)).sum())
            if a_total > 0:
                scores[sid] = p_total / a_total
                # Per-year yield where both production and area reported and area > 0.
                p_s = prod.get(sid, pd.Series(dtype=float))
                a_s = area.get(sid, pd.Series(dtype=float))
                common = p_s.index.intersection(a_s.index)
                if len(common):
                    mask = a_s.loc[common] > 0
                    valid = common[mask]
                    if len(valid):
                        series[sid] = p_s.loc[valid] / a_s.loc[valid]
        return scores, series, {'production': prod, 'area': area}
    else:
        raise ValueError(f"variable_mode must be 'production', 'area', or 'yield', not {variable_mode!r}")


def combine_for_merged(members, series, aux, variable_mode) -> pd.Series:
    '''Combine constituent series for a merged polygon.
    For extensive variables (production, area): year-aligned sum.
    For yield: sum production AND sum area per year separately, then divide.'''
    if variable_mode in ('production', 'area'):
        member_series = [series[sid] for sid in members if sid in series]
        if not member_series:
            return pd.Series(dtype=float)
        # axis=1 concat aligns by index (year); sum across constituents per year.
        combined = pd.concat(member_series, axis=1).sum(axis=1, min_count=1).dropna()
        return combined.sort_index()
    elif variable_mode == 'yield':
        prod = aux['production']
        area = aux['area']
        p_members = [prod[sid] for sid in members if sid in prod]
        a_members = [area[sid] for sid in members if sid in area]
        if not p_members or not a_members:
            return pd.Series(dtype=float)
        p_sum = pd.concat(p_members, axis=1).sum(axis=1, min_count=1).dropna()
        a_sum = pd.concat(a_members, axis=1).sum(axis=1, min_count=1).dropna()
        common = p_sum.index.intersection(a_sum.index)
        if not len(common):
            return pd.Series(dtype=float)
        mask = a_sum.loc[common] > 0
        valid = common[mask]
        if not len(valid):
            return pd.Series(dtype=float)
        return (p_sum.loc[valid] / a_sum.loc[valid]).sort_index()
"""),
    code("""def run_for_crop(
    crop: str,
    threshold_mode: str,
    threshold_value: float,
    stats_rerouted: pd.DataFrame = stats_rerouted,
    stable_gdf: gpd.GeoDataFrame = stable_gdf,
    adjacency: dict = ADJACENCY,
):
    '''Merge always on PRODUCTION. Returns score + CV per polygon for all three
    variables (production / area / yield) on the same mesh, so the interactive
    widget can switch what's plotted without re-running the merge.'''
    # Production is the merge criterion — always.
    scores_prod, series_prod, _ = variable_data(stats_rerouted, crop, 'production')
    scores_area, series_area, _ = variable_data(stats_rerouted, crop, 'area')
    scores_yield, series_yield, aux_yield = variable_data(stats_rerouted, crop, 'yield')

    polygons = {row.stable_id: row.geometry for row in stable_gdf.itertuples()}
    scores_full = {sid: scores_prod.get(sid, 0.0) for sid in polygons}

    score_series = pd.Series(scores_full)
    if threshold_mode == 'absolute':
        threshold_abs = float(threshold_value)
    elif threshold_mode == 'quantile':
        threshold_abs = float(score_series.quantile(threshold_value))
    else:
        raise ValueError(f"threshold_mode must be 'absolute' or 'quantile', not {threshold_mode!r}")

    mapping, audit, state = adaptive_merge(
        scores=scores_full, adjacency=adjacency, polygons=polygons,
        threshold=threshold_abs,
    )

    # Build the adaptive GeoDataFrame with score columns for all three variables.
    rows = []
    for adaptive_id, info in state.items():
        members = info['members']
        p_total = sum(float(series_prod.get(sid, pd.Series(dtype=float)).sum()) for sid in members)
        a_total = sum(float(series_area.get(sid, pd.Series(dtype=float)).sum()) for sid in members)
        y_score = (p_total / a_total) if a_total > 0 else float('nan')
        rows.append({
            'adaptive_id': adaptive_id,
            'n_members': len(members),
            'score_production': p_total,
            'score_area': a_total,
            'score_yield': y_score,
            'compactness': info['compactness'],
            'source_stable_ids': ','.join(sorted(members)),
            'geometry': info['polygon'],
        })
    adaptive_gdf = gpd.GeoDataFrame(rows, geometry='geometry', crs=stable_gdf.crs)

    # Baseline with scores for all three variables, so the widget can recolor
    # the left panel on dropdown change without recomputing.
    base_gdf = stable_gdf.copy()
    base_gdf['score_production'] = base_gdf['stable_id'].map(scores_prod).fillna(0.0)
    base_gdf['score_area'] = base_gdf['stable_id'].map(scores_area).fillna(0.0)
    base_gdf['score_yield'] = base_gdf['stable_id'].map(scores_yield)  # NaN preserved

    # CV before/after for each of the three variables on the same mesh.
    cv_dfs = {}
    for var_name, ser, aux_for in [
        ('production', series_prod, None),
        ('area', series_area, None),
        ('yield', series_yield, {'production': series_prod, 'area': series_area}),
    ]:
        cv_rows = []
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='All-NaN slice encountered')
            warnings.filterwarnings('ignore', message='Mean of empty slice')
            for adaptive_id, info in state.items():
                members = info['members']
                member_series = [ser[sid] for sid in members if sid in ser and len(ser[sid]) > 0]
                before_raw = np.nanmedian([cv_raw(s.values) for s in member_series]) if member_series else float('nan')
                before_det = np.nanmedian([cv_detrended(s.values) for s in member_series]) if member_series else float('nan')
                combined = combine_for_merged(members, ser, aux_for, var_name)
                after_raw = cv_raw(combined.values) if len(combined) else float('nan')
                after_det = cv_detrended(combined.values) if len(combined) else float('nan')
                cv_rows.append({
                    'adaptive_id': adaptive_id,
                    'n_members': len(members),
                    'cv_raw_before_median': before_raw,
                    'cv_raw_after': after_raw,
                    'cv_det_before_median': before_det,
                    'cv_det_after': after_det,
                })
        cv_dfs[var_name] = pd.DataFrame(cv_rows)

    return {
        'crop': crop,
        'threshold_mode': threshold_mode,
        'threshold_value': threshold_value,
        'threshold_abs': threshold_abs,
        'mapping': mapping,
        'audit': pd.DataFrame(audit),
        'state': state,
        'adaptive_gdf': adaptive_gdf,
        'base_gdf': base_gdf,
        'cv_dfs': cv_dfs,            # {'production', 'area', 'yield'} -> DataFrame
        'cv_df': cv_dfs['production'],  # back-compat alias for cells using production CV
        'n_before': len(scores_full),
        'n_after': len(state),
    }
"""),
    md("""## 9. Static side-by-side comparison

Render all 5 crops at the same default threshold (10th percentile of per-polygon production)
so you can see at a glance which crops compress the most.
"""),
    code("""DEFAULT_QUANTILE = 0.10

results = {}
for crop in TOP_CROPS:
    print(f'running {crop}...')
    results[crop] = run_for_crop(crop, 'quantile', DEFAULT_QUANTILE)
    r = results[crop]
    print(f'  {r[\"n_before\"]} -> {r[\"n_after\"]} polygons '
          f'(threshold_abs = {r[\"threshold_abs\"]:,.0f} tonnes)')

# Summary table.
# 'all-polygon' medians wash out the merge effect because most polygons aren't
# merged at low thresholds. The 'merged-only' columns isolate the actual S/N
# improvement among groups where the algorithm actually fired.
def _pct(b, a):
    return float('nan') if (b is None or b == 0 or pd.isna(b)) else 100 * (b - a) / b


def _merged_cv_reduction(cv_df):
    merged = cv_df[cv_df['n_members'] > 1]
    if len(merged) == 0:
        return float('nan'), float('nan')
    raw_pct = [_pct(b, a) for b, a in zip(merged['cv_raw_before_median'], merged['cv_raw_after'])]
    det_pct = [_pct(b, a) for b, a in zip(merged['cv_det_before_median'], merged['cv_det_after'])]
    return (float(np.nanmedian(raw_pct)), float(np.nanmedian(det_pct)))


summary_rows = []
for r in results.values():
    raw_pct, det_pct = _merged_cv_reduction(r['cv_df'])
    n_merged = int((r['cv_df']['n_members'] > 1).sum())
    summary_rows.append({
        'crop': r['crop'],
        'n_before': r['n_before'],
        'n_after': r['n_after'],
        'n_merged_groups': n_merged,
        'threshold_abs_tonnes': r['threshold_abs'],
        'max_n_members': r['cv_df']['n_members'].max(),
        'merged_median_cv_raw_pct_reduction': raw_pct,
        'merged_median_cv_det_pct_reduction': det_pct,
    })
summary = pd.DataFrame(summary_rows)
display(summary)
print('Note: positive % = CV reduction. Reduction is computed only over the '
      'groups where merging actually happened (n_members > 1); singletons '
      'have unchanged CV by construction so including them would dilute the signal.')
"""),
    code("""fig, axes = plt.subplots(1, len(TOP_CROPS), figsize=(4 * len(TOP_CROPS), 5))
for ax, crop in zip(axes, TOP_CROPS):
    r = results[crop]
    r['adaptive_gdf'].plot(
        column='score_production', cmap='viridis',
        edgecolor='black', linewidth=0.2, legend=False, ax=ax,
    )
    ax.set_title(f'{crop}\\n{r[\"n_before\"]} -> {r[\"n_after\"]} polys '
                 f'(q={DEFAULT_QUANTILE} -> {r[\"threshold_abs\"]:,.0f}t)', fontsize=10)
    ax.set_axis_off()
fig.suptitle(f'Adaptive coarsening at quantile threshold q={DEFAULT_QUANTILE} '
             '(colored by production)', y=1.02)
plt.tight_layout()
plt.show()
"""),
    md("""## 10. Interactive widget — side-by-side baseline vs adaptive

The merge **always** runs on production. The variable dropdown only changes which
quantity is plotted on the resulting mesh — useful for seeing how a
production-driven coarsening looks when viewed through area or yield.

**Layout:** left panel = untouched 1997 StableBoundary colored by the chosen
variable; right panel = adaptive mesh at the current production threshold,
colored by the same chosen variable. Both share the same color scale so the
merge effect is visually direct.

**Absolute threshold:** logarithmic slider in tonnes (covers the 5+ orders of
magnitude across crops); paired text box accepts arbitrary values.

**Quantile threshold:** ranges 0 → 0.95.
"""),
    code("""from ipywidgets import HBox, VBox, Output, link

VARIABLE_COLUMN = {
    'production': 'score_production',
    'area': 'score_area',
    'yield': 'score_yield',
}


def _render_pair(out, crop, view_variable, mode, abs_thresh, q_thresh):
    out.clear_output(wait=True)
    threshold_value = abs_thresh if mode == 'absolute' else q_thresh
    # Production-driven merge; mesh is the same regardless of view_variable.
    r = run_for_crop(crop, mode, threshold_value)
    col = VARIABLE_COLUMN[view_variable]
    unit = UNITS[view_variable]
    base_vals = r['base_gdf'][col].dropna()
    adapt_vals = r['adaptive_gdf'][col].dropna()
    vmax = float(max(base_vals.max() if len(base_vals) else 0,
                     adapt_vals.max() if len(adapt_vals) else 0) or 1.0)
    cv_df = r['cv_dfs'][view_variable]
    with out:
        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15, 7.5))
        r['base_gdf'].plot(
            column=col, cmap='viridis', edgecolor='black', linewidth=0.1,
            vmin=0, vmax=vmax, ax=ax_l, legend=False, missing_kwds={'color': 'lightgray'},
        )
        ax_l.set_title(f'Baseline 1997 StableBoundary\\n{r[\"n_before\"]} polygons', fontsize=11)
        ax_l.set_axis_off()
        r['adaptive_gdf'].plot(
            column=col, cmap='viridis', edgecolor='black', linewidth=0.1,
            vmin=0, vmax=vmax, ax=ax_r, legend=True,
            legend_kwds={'label': f'{view_variable} ({unit})', 'shrink': 0.7},
            missing_kwds={'color': 'lightgray'},
        )
        ax_r.set_title(
            f'Adaptive mesh (production-{mode}={threshold_value:g}'
            f' -> {r[\"threshold_abs\"]:,.3g} t)\\n{r[\"n_after\"]} polygons',
            fontsize=11,
        )
        ax_r.set_axis_off()
        cv_b_raw = cv_df['cv_raw_before_median'].median()
        cv_a_raw = cv_df['cv_raw_after'].median()
        cv_b_det = cv_df['cv_det_before_median'].median()
        cv_a_det = cv_df['cv_det_after'].median()
        fig.suptitle(
            f'{crop} | viewing {view_variable} ({unit}) on production-driven mesh | '
            f'median CV_raw: {cv_b_raw:.3f} -> {cv_a_raw:.3f}  ||  '
            f'median CV_det: {cv_b_det:.3f} -> {cv_a_det:.3f}',
            fontsize=12, y=1.00,
        )
        plt.tight_layout(); plt.show()


# Sensible default for absolute slider: 1% of the 99th-percentile per-polygon
# PRODUCTION for the current crop. Wrong by an order of magnitude across crops;
# log scale + text box let you correct it.
def _default_abs_production(crop):
    scores, _, _ = variable_data(stats_rerouted, crop, 'production')
    if not scores:
        return 1.0
    s = pd.Series(scores)
    return max(float(s.quantile(0.99)) * 0.01, 1e-3)


w_crop = widgets.Dropdown(options=TOP_CROPS, value=TOP_CROPS[0], description='crop')
w_view = widgets.Dropdown(
    options=['production', 'area', 'yield'], value='production',
    description='view as',
)
w_mode = widgets.RadioButtons(
    options=['quantile', 'absolute'], value='quantile', description='threshold',
)
w_abs_slider = widgets.FloatLogSlider(
    base=10, min=-1, max=9, step=0.02,
    value=_default_abs_production(TOP_CROPS[0]),
    description='abs (t)', readout_format='.3g', continuous_update=False,
)
w_abs_text = widgets.FloatText(
    value=_default_abs_production(TOP_CROPS[0]),
    description='custom (t)', step=None,
)
link((w_abs_slider, 'value'), (w_abs_text, 'value'))
w_q = widgets.FloatSlider(
    min=0.0, max=0.95, step=0.01, value=0.10, description='quantile',
    continuous_update=False,
)
out = Output()


def _on_change(*_):
    _render_pair(out, w_crop.value, w_view.value, w_mode.value,
                 w_abs_slider.value, w_q.value)


def _on_crop(*_):
    # Reset abs default when crop changes (production magnitudes vary by crop).
    w_abs_slider.value = _default_abs_production(w_crop.value)


for w in (w_crop, w_view, w_mode, w_abs_slider, w_q):
    w.observe(_on_change, names='value')
w_crop.observe(_on_crop, names='value')

controls = VBox([
    HBox([w_crop, w_view, w_mode]),
    HBox([w_abs_slider, w_abs_text]),
    w_q,
])
display(VBox([controls, out]))
_on_change()
"""),
    md("""## 11. Threshold-sweep diagnostic

For one chosen crop, sweep the quantile threshold from 0.05 to 0.50 and plot
n_polygons, median post-merge CV, and median compactness. Look for the knee
where CV plateaus — that's where extra merging stops paying off.
"""),
    code("""SWEEP_CROP = TOP_CROPS[0]
SWEEP_QS = np.linspace(0.05, 0.50, 10)

sweep_rows = []
for q in SWEEP_QS:
    r = run_for_crop(SWEEP_CROP, 'quantile', float(q))
    sweep_rows.append({
        'q': q,
        'threshold_abs': r['threshold_abs'],
        'n_after': r['n_after'],
        'median_cv_raw_after': r['cv_df']['cv_raw_after'].median(),
        'median_cv_det_after': r['cv_df']['cv_det_after'].median(),
        'median_compactness': r['cv_df'].merge(
            r['adaptive_gdf'][['adaptive_id', 'compactness']], on='adaptive_id'
        )['compactness'].median(),
    })
sweep_df = pd.DataFrame(sweep_rows)
display(sweep_df.round(3))

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].plot(sweep_df['q'], sweep_df['n_after'], marker='o')
axes[0].set_xlabel('quantile threshold'); axes[0].set_ylabel('n_polygons after merge')
axes[0].set_title(f'{SWEEP_CROP}: mesh size vs threshold')

axes[1].plot(sweep_df['q'], sweep_df['median_cv_raw_after'], marker='o', label='raw')
axes[1].plot(sweep_df['q'], sweep_df['median_cv_det_after'], marker='s', label='detrended')
axes[1].set_xlabel('quantile threshold'); axes[1].set_ylabel('median CV after')
axes[1].set_title(f'{SWEEP_CROP}: post-merge CV vs threshold'); axes[1].legend()

axes[2].plot(sweep_df['q'], sweep_df['median_compactness'], marker='o', color='tab:green')
axes[2].set_xlabel('quantile threshold'); axes[2].set_ylabel('median Polsby–Popper')
axes[2].set_title(f'{SWEEP_CROP}: shape quality vs threshold')
# No sanity floor here — raw Indian-district PP scores hover around 0.22-0.25,
# so the relevant question is whether the merge degrades the existing baseline,
# not whether the result clears some absolute bar.
axes[2].axhline(sweep_df['median_compactness'].iloc[0], color='gray', linestyle='--',
                alpha=0.5, label='baseline (lowest q)')
axes[2].legend()
plt.tight_layout(); plt.show()
"""),
    md("""## 12. Per-merge inspection

Pick one merged polygon and overlay its constituent timeseries with the merged sum.
Useful for sanity-checking that the merge actually does what we hope: smooths
the year-to-year jaggedness while preserving secular trends.
"""),
    code("""INSPECT_CROP = TOP_CROPS[0]
INSPECT_VARIABLE = 'production'  # change to 'area' or 'yield' to inspect those
inspect_r = results[INSPECT_CROP]

# Pick the merged polygon with the most members (the most aggressive merge).
inspect_id = inspect_r['cv_df'].sort_values('n_members', ascending=False).iloc[0]['adaptive_id']
members = sorted(inspect_r['state'][inspect_id]['members'])
print(f'inspecting {inspect_id} ({len(members)} members): {members[:6]}'
      f'{\"...\" if len(members) > 6 else \"\"}')

# Pull the per-stable_id series + the proper merged series via the same helpers
# the algorithm uses, so this view is yield-aware.
scores, series, aux = variable_data(stats_rerouted, INSPECT_CROP, INSPECT_VARIABLE)
combined = combine_for_merged(members, series, aux, INSPECT_VARIABLE)
unit = UNITS[INSPECT_VARIABLE]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
for sid in members:
    s = series.get(sid)
    if s is not None and len(s):
        ax1.plot(s.index, s.values, alpha=0.4, label=sid)
ax1.set_title(f'{INSPECT_CROP} ({INSPECT_VARIABLE}): {len(members)} constituents (raw)')
ax1.set_xlabel('year'); ax1.set_ylabel(f'{INSPECT_VARIABLE} ({unit})')
if len(members) <= 10:
    ax1.legend(fontsize=7, loc='upper left')

ax2.plot(combined.index, combined.values, color='black', linewidth=2)
ax2.set_title(f'{INSPECT_CROP}: merged adaptive polygon {inspect_id}')
ax2.set_xlabel('year'); ax2.set_ylabel(f'{INSPECT_VARIABLE} ({unit})')

cv_row = inspect_r['cv_df'][inspect_r['cv_df']['adaptive_id'] == inspect_id].iloc[0]
fig.suptitle(
    f'median constituent CV_raw: {cv_row[\"cv_raw_before_median\"]:.3f} | '
    f'merged CV_raw: {cv_row[\"cv_raw_after\"]:.3f}  ||  '
    f'CV_det: {cv_row[\"cv_det_before_median\"]:.3f} -> {cv_row[\"cv_det_after\"]:.3f}',
    y=1.02,
)
plt.tight_layout(); plt.show()
"""),
    md("""## 13. Save outputs

Adaptive meshes (GeoJSON, one per crop) + per-crop audit tables (CSV) land in
`notebooks/_adaptive_out/`. These are the handoff artifact for downstream
remote-sensing comparisons.
"""),
    code("""for crop, r in results.items():
    # adaptive_gdf has score columns for all three variables already.
    gdf_path = OUT_DIR / f'adaptive_{crop}_q{DEFAULT_QUANTILE:.2f}.geojson'
    r['adaptive_gdf'].to_file(gdf_path, driver='GeoJSON')

    # Save one CV CSV per variable view (production / area / yield) on the same
    # production-driven mesh — downstream can pick whichever it needs.
    for var_name, cv_df in r['cv_dfs'].items():
        cv_df.to_csv(
            OUT_DIR / f'adaptive_{crop}_q{DEFAULT_QUANTILE:.2f}_cv_{var_name}.csv',
            index=False,
        )

    audit_path = OUT_DIR / f'adaptive_{crop}_q{DEFAULT_QUANTILE:.2f}_audit.csv'
    r['audit'].to_csv(audit_path, index=False)

# Summary table across crops.
summary.to_csv(OUT_DIR / 'summary.csv', index=False)
print(f'wrote {len(list(OUT_DIR.iterdir()))} files to {OUT_DIR.resolve()}')
for p in sorted(OUT_DIR.iterdir()):
    print(' ', p.name)
"""),
    md("""## 14. Verification

Quick checks that the mesh is well-formed and the algorithm did what we asked.
"""),
    code("""# (a) Audit-trail contiguity: every member set should be spatially connected.
def check_contiguity(state, adjacency):
    bad = []
    for root, info in state.items():
        members = info['members']
        if len(members) <= 1:
            continue
        seed = next(iter(members))
        seen = {seed}; queue = [seed]
        while queue:
            u = queue.pop()
            for n in adjacency.get(u, set()):
                if n in members and n not in seen:
                    seen.add(n); queue.append(n)
        if seen != members:
            bad.append((root, len(members), len(seen)))
    return bad


inspect_r = results[TOP_CROPS[0]]
bad = check_contiguity(inspect_r['state'], ADJACENCY)
print(f'{TOP_CROPS[0]}: contiguity check — {len(bad)} broken groups out of '
      f'{sum(1 for s in inspect_r[\"state\"].values() if len(s[\"members\"]) > 1)} multi-member groups')
if bad:
    print('  worst:', bad[:5])

# (b) Production gate respected: every multi-member group should meet threshold,
#     or be an orphan (no remaining neighbors after merging).
under = [
    (root, info['score']) for root, info in inspect_r['state'].items()
    if info['score'] < inspect_r['threshold_abs']
]
print(f'{TOP_CROPS[0]}: polygons still below threshold after merge: {len(under)} (these are orphans — no available neighbors)')

# (c) Adjacency sanity: pick 3 known-adjacent districts (any Maharashtra cluster).
mh_ids = [s for s in stable_gdf['stable_id'] if s.startswith('IN.ADM2.')][:5]
print(f'adjacency sample for first 5 stable_ids: '
      f'{ {sid: len(ADJACENCY.get(sid, set())) for sid in mh_ids} }')
"""),
    md("""## 15. Breakpoint count vs q (area, top-3 crops)

Does aggressive coarsening reduce the number of structural breakpoints BEAST
flags in the area timeseries? Hypothesis: as `q` grows, merging averages out
short-lived shocks within constituents, so highly-confident (posterior > 0.9)
breakpoints should decline.

**Experiment**

- Crops: `TOP_CROPS[:3]` (top 3 by national production)
- Variable: **area (ha)** — most agronomically stable; expected to show the
  cleanest q-trend
- q values: `[0.0, 0.1, 0.3, 0.5, 0.7]`. q=0 = the unaltered 1997 stable mesh
  (bypassing `adaptive_merge` entirely — a true no-coarsening baseline)
- BEAST count = `(cpOccPr > 0.9).sum()` per polygon — very confident breakpoints only

**Caching**

BEAST is slow (~1–3s/series × ~6000 series ≈ 1 hr cold). To avoid repaying
that cost on every notebook re-run, results are cached to
`_adaptive_out/breakpoint_counts.csv`, keyed by `(crop, frozenset(members))`.
A polygon that stays a singleton across multiple q values gets BEAST'd once.
Set `RUN_BREAKPOINTS = False` below to skip the loop and just load the cache.
"""),
    code("""from stablebound.breakpoint import _beast_one_series

RUN_BREAKPOINTS = False         # opt-in: set True before running this cell to do the BEAST loop.
                                # When False (default), the loop is skipped and we just read the cache.
                                # This keeps Run All fast — the widget above won't be blocked by a 60-90 min BEAST job.
BP_QS = [0.0, 0.1, 0.3, 0.5, 0.7]
BP_CROPS = TOP_CROPS[:3]
BP_THRESHOLD = 0.9              # very confident only
BP_CACHE_PATH = OUT_DIR / 'breakpoint_counts_1997_2022.csv'  # window-versioned; pre-2022-cutoff cache lives at breakpoint_counts.csv

print(f'crops: {BP_CROPS}')
print(f'q values: {BP_QS}')
print(f'posterior threshold: {BP_THRESHOLD}')
print(f'cache: {BP_CACHE_PATH}')


def count_breakpoints(series: pd.Series) -> tuple[int, int]:
    '''Run BEAST on a polygon's area series; return (n_breakpoints, n_years_in).

    Drops NaN, requires ≥5 years (BEAST is uninformative on shorter series),
    counts years where the changepoint posterior exceeds BP_THRESHOLD.
    '''
    s = series.dropna().sort_index()
    if len(s) < 5:
        return (0, len(s))
    years = s.index.to_numpy(dtype=int)
    values = s.values.astype(float)
    posteriors = _beast_one_series(years, values)
    return (int((np.asarray(posteriors) > BP_THRESHOLD).sum()), len(s))


def members_key(members) -> str:
    return ','.join(sorted(members))


# Load any pre-existing cache so we can short-circuit polygons we've already done.
if BP_CACHE_PATH.exists():
    cached = pd.read_csv(BP_CACHE_PATH)
    print(f'loaded cache: {len(cached)} rows')
else:
    cached = pd.DataFrame(columns=['crop', 'q', 'adaptive_id', 'members_key',
                                    'n_members', 'n_breakpoints', 'n_years'])
    print('no cache yet — first run')

# (crop, members_key) -> n_breakpoints — same merge at multiple q's reuses one BEAST run.
cache_by_members = {(r['crop'], r['members_key']): (int(r['n_breakpoints']), int(r['n_years']))
                    for _, r in cached.iterrows()}
print(f'unique (crop, members) keys cached: {len(cache_by_members)}')
"""),
    md("""### Run BEAST across (q × crop × polygon)

For q=0 we bypass the merge entirely and BEAST each original stable polygon.
For q>0 we use `run_for_crop` and `combine_for_merged` to get each adaptive
polygon's merged area series.
"""),
    code("""new_rows = []

def beast_with_cache(crop, members, area_series_dict, aux_for_yield=None):
    '''Look up or compute the breakpoint count for one merged group's area series.'''
    key = (crop, members_key(members))
    if key in cache_by_members:
        return cache_by_members[key]
    combined = combine_for_merged(members, area_series_dict, None, 'area')
    n_bp, n_yr = count_breakpoints(combined)
    cache_by_members[key] = (n_bp, n_yr)
    return n_bp, n_yr


if RUN_BREAKPOINTS:
    for q in BP_QS:
        for crop in BP_CROPS:
            print(f'  q={q:.2f}  {crop}', end='', flush=True)
            area_series = _annual_series_by_id(stats_rerouted, f'{crop}_area_ha')

            if q == 0.0:
                # No coarsening — BEAST each stable polygon directly.
                # adaptive_id = stable_id, n_members = 1 for every row.
                polys = [(sid, {sid}) for sid in stable_gdf['stable_id']
                         if sid in area_series]
            else:
                r = run_for_crop(crop, 'quantile', q)
                polys = [(aid, info['members']) for aid, info in r['state'].items()]

            for aid, members in polys:
                n_bp, n_yr = beast_with_cache(crop, members, area_series)
                new_rows.append({
                    'crop': crop, 'q': q, 'adaptive_id': aid,
                    'members_key': members_key(members),
                    'n_members': len(members),
                    'n_breakpoints': n_bp, 'n_years': n_yr,
                })
            print(f' — {len(polys)} polygons')

    bp_df = pd.DataFrame(new_rows)
    # Merge fresh rows with the on-disk cache (deduped by crop/q/adaptive_id).
    combined_df = pd.concat([cached, bp_df], ignore_index=True)
    combined_df = combined_df.drop_duplicates(
        subset=['crop', 'q', 'adaptive_id'], keep='last'
    )
    combined_df.to_csv(BP_CACHE_PATH, index=False)
    print(f'wrote {BP_CACHE_PATH}: {len(combined_df)} rows')
    bp_df = combined_df
else:
    bp_df = cached
    print(f'skipped BEAST loop; using {len(bp_df)} cached rows')

print('shape:', bp_df.shape)
display(bp_df.head())
"""),
    md("""### Summary table: median breakpoints per polygon at each q

Rows = q value, columns = crop, cells = median (across all polygons in that
crop's mesh at that q) of the per-polygon breakpoint count.
"""),
    code("""bp_summary = (
    bp_df.groupby(['crop', 'q'])['n_breakpoints']
    .agg(['median', 'mean', 'count'])
    .reset_index()
)
# Wide for legibility: q × crop with median in cell.
table_median = bp_df.pivot_table(index='q', columns='crop',
                                  values='n_breakpoints', aggfunc='median')
table_mean = bp_df.pivot_table(index='q', columns='crop',
                                values='n_breakpoints', aggfunc='mean')
table_count = bp_df.pivot_table(index='q', columns='crop',
                                 values='n_breakpoints', aggfunc='count')

print('Median breakpoints per polygon (count where posterior > 0.9):')
display(table_median.round(2))
print('\\nMean breakpoints per polygon:')
display(table_mean.round(2))
print('\\nPolygon count per (q, crop):')
display(table_count.astype(int))
"""),
    md("""### Line plot: breakpoint count vs q

One line per crop; x = q, y = median (and dashed = mean) breakpoints per polygon.
If the hypothesis holds, all three lines slope downward as q grows.
"""),
    code("""fig, ax = plt.subplots(figsize=(8, 5))
for crop in BP_CROPS:
    med = table_median[crop]
    mean = table_mean[crop]
    line, = ax.plot(med.index, med.values, 'o-', label=f'{crop} (median)')
    ax.plot(mean.index, mean.values, 'x--', color=line.get_color(), alpha=0.6,
            label=f'{crop} (mean)')
ax.set_xlabel('q (adaptive coarsening threshold)')
ax.set_ylabel(f'breakpoints per polygon (posterior > {BP_THRESHOLD})')
ax.set_title(f'Confident breakpoints in {{crop}}_area_ha vs q')
ax.grid(alpha=0.3)
ax.legend(fontsize=8, ncol=2)
plt.tight_layout()
plt.savefig(OUT_DIR / 'breakpoints_vs_q.png', dpi=120)
plt.show()
"""),
    md("""### Line plot: breakpoint *rate* vs q (the main plot)

Raw breakpoint counts mechanically decline with q because polygons get merged
— fewer time series, fewer total breakpoints. The interesting question is
whether the **rate per data point** declines: i.e., does merging actually
average shocks out, or does it just spread the same breakpoint density across
fewer (longer-effective) series?

We aggregate nationally per crop at each q:

    rate(crop, q) = Σ n_breakpoints / Σ n_years    (sums over polygons)

One line per crop. If merging is doing real noise-averaging, rate should
slope downward with q; if it's just thinning out the same density of
shocks, the lines should be roughly flat.
"""),
    code("""rate_df = (
    bp_df.groupby(['crop', 'q'])
         .agg(n_bp=('n_breakpoints', 'sum'),
              n_yr=('n_years', 'sum'),
              n_poly=('adaptive_id', 'count'))
         .reset_index()
)
rate_df['rate'] = rate_df['n_bp'] / rate_df['n_yr']
rate_wide = rate_df.pivot(index='q', columns='crop', values='rate')
print('National breakpoint rate (\\u03a3 n_breakpoints / \\u03a3 n_years):')
display(rate_wide.round(4))

fig, ax = plt.subplots(figsize=(8, 5))
for crop in BP_CROPS:
    series = rate_wide[crop]
    ax.plot(series.index, series.values, 'o-', label=crop, linewidth=2)
ax.set_xlabel('q (adaptive coarsening threshold)')
ax.set_ylabel(f'Confident breakpoints per polygon-year (posterior > {BP_THRESHOLD})')
ax.set_title('National breakpoint rate vs q (top-3 crops, area series)')
ax.grid(alpha=0.3)
ax.legend(fontsize=9)
ax.set_ylim(bottom=0)
plt.tight_layout()
plt.savefig(OUT_DIR / 'breakpoint_rate_vs_q.png', dpi=120)
plt.show()
"""),
    md("""### Maps: per-polygon breakpoint count, 3 crops × 5 q values

Top row: crop A. Middle row: crop B. Bottom row: crop C. Columns are q from 0
→ 0.7. Color scale shared across the entire grid so panels are comparable.
Darker = more breakpoints. Watch how the dark patches dilute (and the panels
get chunkier from polygon merges) as you scan left-to-right.
"""),
    code("""# Need a per-q adaptive_gdf for each crop to attach geometries to breakpoint counts.
# At q=0 we use stable_gdf with adaptive_id=stable_id.
geom_cache = {}  # (crop, q) -> GeoDataFrame[adaptive_id, geometry]
for q in BP_QS:
    if q == 0.0:
        for crop in BP_CROPS:
            geom_cache[(crop, q)] = stable_gdf[['stable_id', 'geometry']].rename(
                columns={'stable_id': 'adaptive_id'}
            )
    else:
        for crop in BP_CROPS:
            # Cheap: just re-call run_for_crop (mesh, not BEAST).
            r = run_for_crop(crop, 'quantile', q)
            geom_cache[(crop, q)] = r['adaptive_gdf'][['adaptive_id', 'geometry']]


# Shared color scale across all panels for direct comparability.
vmax = float(bp_df['n_breakpoints'].quantile(0.98))
vmax = max(vmax, 1.0)
print(f'shared color scale: 0 → {vmax:.1f}')

import matplotlib as mpl
norm = mpl.colors.Normalize(vmin=0, vmax=vmax)
cmap = mpl.cm.magma_r

fig, axes = plt.subplots(len(BP_CROPS), len(BP_QS),
                         figsize=(3.2 * len(BP_QS), 3.5 * len(BP_CROPS)))
# Make axes always 2D for uniform indexing.
if len(BP_CROPS) == 1:
    axes = np.atleast_2d(axes)
for i, crop in enumerate(BP_CROPS):
    for j, q in enumerate(BP_QS):
        ax = axes[i, j]
        gdf = geom_cache[(crop, q)]
        sub = bp_df[(bp_df['crop'] == crop) & (bp_df['q'] == q)][['adaptive_id', 'n_breakpoints']]
        m = gdf.merge(sub, on='adaptive_id', how='left')
        # Plot without geopandas's built-in legend (which mishandles colorbars
        # in some matplotlib versions). We add ONE shared colorbar below.
        m.plot(column='n_breakpoints', cmap=cmap, norm=norm,
               edgecolor='white', linewidth=0.1,
               legend=False,
               ax=ax, missing_kwds={'color': '#eeeeee'})
        ax.set_aspect('equal')
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_facecolor('#fafafa')
        n_poly = len(sub)
        med = sub['n_breakpoints'].median()
        ax.set_title(f'{crop} | q={q} | n={n_poly}, median={med:.1f}',
                     fontsize=9)
# One shared colorbar for the whole grid.
sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
sm.set_array([])
cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), shrink=0.6, pad=0.02,
                    label=f'n_breakpoints (posterior > {BP_THRESHOLD})')
plt.savefig(OUT_DIR / 'breakpoints_maps.png', dpi=120, bbox_inches='tight')
plt.show()
"""),
    md("""## Open follow-ups

- **No state-boundary constraint.** Trivial to add: pre-compute `{stable_id: coarse_id}`
  from the baseline and forbid merges where they differ.
- **Per-crop convergence rate.** The sweep cell only diagnoses the first crop; could
  loop over all 5 to compare knee positions.
- **Multi-criterion thresholding.** Right now production is the sole gate. A hybrid
  with CV bound (`merge if score < S OR cv > C`) would be a small extension.
- **Coupling to remote sensing.** The output GeoJSONs are ready to overlay onto an
  NDVI / yield product — the next session.
- **Graduation to package.** If the methodology proves useful, lift to
  `src/stablebound/adaptive.py` with an `AdaptiveBoundary` class mirroring
  `StableBoundary`'s API.
"""),
]


def main() -> None:
    nb = {
        "cells": CELLS,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (hvstat)",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_path = Path(__file__).parent / "india_adaptive_coarsening.ipynb"
    out_path.write_text(json.dumps(nb, indent=1))
    print(f"wrote {out_path} ({len(CELLS)} cells)")


if __name__ == "__main__":
    main()
