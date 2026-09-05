"""Adaptive-mesh construction — the single home for the merge algorithm.

Consolidates two hand-synchronised copies of the same logic:

  * the authors' earlier adaptive-coarsening notebook builder kept it inline
    inside ``code(\"\"\"...\"\"\")`` CELL STRINGS, so it could not be imported;
  * a helper module beside that notebook kept a second real copy
    for the grid-noise notebook, opening with the warning that *"there's no
    shared parent ... If the merge algorithm in the adaptive notebook ever
    changes, update this file too."*

They were checked against each other before consolidation. The **merge algorithm
is identical**; the only differences were bookkeeping the notebook copy carried
and the module copy dropped — a ``verbose`` flag, an iteration counter, and an
``audit`` list, making the notebook version a strict superset. That is the version
kept here, so nothing is lost and both callers can share it. The adaptive and
grid-noise experiments therefore did run on the same mesh, which was not
guaranteed by anything but hand discipline.

Two further fixes that came with the move:

  * The old module was imported via ``sys.path.insert(0, '.')`` and only resolved
    when the working directory happened to be ``notebooks/``. This is a normal
    module inside a package directory.
  * ``adaptive_merge`` now always returns ``(mapping, audit, state)``. The old
    module returned a 2-tuple, so the two copies could not be swapped for one
    another even where the logic agreed.

**Scope.** This is a reorganisation, not a re-derivation. The algorithm is
unchanged from what produced the cached ``_adaptive_out/`` products and the
manuscript's Section 4 figures. The paper section itself is still in progress and
completing it is explicitly out of scope here.

**Adjacency is queen, not rook.** ``build_stable_adjacency`` uses
``predicate='touches'``, which is True when two polygons share *any* boundary
point -- a single corner included. The manuscript's Algorithm 1 calls this "a rook
adjacency graph: two polygons are neighbors if they share a boundary segment",
then names ``predicate='touches'`` in the same sentence. The two halves disagree
and the code is queen.

Impact is bounded and was checked rather than assumed: across all eight cached
meshes, exactly **1 of 335** merged groups has members not connected by shared
edges -- ``IN.ADM2.00053`` + ``IN.ADM2.00058`` at ``rice q=0.60``. Note the
grid-noise experiment ran at q=0.60, so that group IS in the published
signal-to-noise analysis; at every q the breakpoint-rate figure uses, it is 0.
The compactness selector is why: a corner-joined pair scores PP=0.393 against
0.698 for an edge-joined one, so it is chosen only when nothing better exists.

Behaviour is left as-is. Switching to a rook predicate would invalidate the cached
products for a difference of one polygon at an unreported threshold. The
manuscript wording is the thing to fix.

**This deliberately does not live in StableBound.** The adaptive boundary is a
*test* of the stable product, not a product of its own, and keeping it out of the
package avoids bloat and a third boundary type users would have to reason about.
So this module is its permanent home.

The manuscript's pseudocode section says StableBound produces the adaptive
boundary product, which it does not -- ``adaptive`` appears nowhere in
``src/stablebound/``. That is a wording fix, not a missing feature. See the
*Algorithm 6 audit* of that pseudocode, which lists it with five other
places the manuscript's pseudocode and this code disagree.
"""

from __future__ import annotations

import math
import warnings
from collections import defaultdict

import geopandas as gpd
import pandas as pd
from shapely.ops import unary_union


def build_stable_adjacency(gdf: gpd.GeoDataFrame) -> dict[str, set[str]]:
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


def polsby_popper(geom) -> float:
    '''Compactness in [0, 1]. Circle = 1, sliver -> 0. Returns NaN on zero perimeter.'''
    if geom is None or geom.is_empty:
        return float('nan')
    perim = geom.length
    if perim <= 0:
        return float('nan')
    return 4.0 * math.pi * geom.area / (perim * perim)


def adaptive_merge(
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
        # NOTE: only P -- the polygon merged AWAY -- must be below threshold.
        # The neighbour loop below applies no such filter, so an above-threshold
        # polygon can absorb a small neighbour. That is intended; the
        # manuscript's "frozen and never merged" is wrong about it. See the
        # note on the Algorithm 6 audit in the module docstring.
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


def build_adaptive_mesh(
    crop: str,
    q: float,
    stable_gdf: gpd.GeoDataFrame,
    stats_rerouted: pd.DataFrame,
    save_to=None,
) -> gpd.GeoDataFrame:
    """Build an adaptive mesh at quantile threshold q for one crop.

    Returns a GeoDataFrame with columns
    `adaptive_id, n_members, score_production, score_area, score_yield,
    compactness, source_stable_ids, geometry` — matching the cached schema
    from `_build_adaptive_notebook.py`.
    """
    prod_var = f'{crop}_production_mt'
    area_var = f'{crop}_area_ha'

    def _annual(var):
        df = stats_rerouted[stats_rerouted['variable'] == var]
        annual = df.groupby(['stable_id', 'year'], as_index=False)['value'].sum(min_count=1)
        return {sid: g.set_index('year')['value'].dropna().sort_index()
                for sid, g in annual.groupby('stable_id')}

    series_prod = _annual(prod_var)
    series_area = _annual(area_var)

    scores_prod = {sid: float(s.sum()) for sid, s in series_prod.items() if s.sum() > 0}

    polygons = {row.stable_id: row.geometry for row in stable_gdf.itertuples()}
    scores_full = {sid: scores_prod.get(sid, 0.0) for sid in polygons}

    adjacency = build_stable_adjacency(stable_gdf)
    threshold_abs = float(pd.Series(scores_full).quantile(q))
    # 3-tuple now: the consolidated adaptive_merge is the notebook's fuller
    # version, which also returns the per-merge audit trail.
    mapping, audit, state = adaptive_merge(scores_full, adjacency, polygons, threshold_abs)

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

    if save_to is not None:
        adaptive_gdf.to_file(save_to, driver='GeoJSON')

    return adaptive_gdf
