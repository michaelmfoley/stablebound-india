"""Pin the adaptive merge algorithm's behaviour.

`analysis/_adaptive_mesh.py` consolidates two copies of this algorithm that were
kept in step by hand, with a comment in one of them asking whoever edits the other
to remember. They happened to still agree when merged -- verified by running both
against these same inputs -- but nothing enforced it.

These tests are that enforcement. They use a synthetic 6x6 grid rather than the
real mesh so they run in under a second and need no data root: rook adjacency on a
regular grid is exactly known, so a change in the merge decisions shows up as a
changed group count or mapping rather than being lost in real-world noise.

The expected values were recorded from the consolidated module at the point where
it was proven equivalent to the authors' earlier notebook copy of the same logic.
A failure here means the merge behaviour moved -- which may be intended, but must
be deliberate, because the cached `_adaptive_out/` products and the manuscript's
Section 4 figures were built with this behaviour.

    pytest tests/test_adaptive_mesh.py
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import pandas as pd
import pytest

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "analysis"))
sys.path.insert(0, str(_REPO / "pipeline"))

# pyproj resolves its database at import time, so PROJ has to be configured before
# geopandas is imported. Without this the suite passes only when the caller happens
# to have exported PROJ_DATA, which contradicts "no data root needed" in the
# docstring above -- and it failed exactly that way once.
from _paths import ensure_proj  # noqa: E402

ensure_proj()

gpd = pytest.importorskip("geopandas")
from shapely.geometry import box  # noqa: E402

import _adaptive_mesh as _mesh  # noqa: E402


#: Group count after merging at each quantile threshold, on the grid below.
#: Recorded at the consolidation commit; see the module docstring.
EXPECTED_GROUPS = {0.1: 33, 0.25: 30, 0.5: 23, 0.75: 15, 0.9: 12}


@pytest.fixture(scope="module")
def grid():
    """6x6 unit squares. Scores spread deterministically so several fall below
    any quantile, and no two neighbours tie by accident."""
    ids, geoms, scores = [], [], {}
    for i, j in itertools.product(range(6), range(6)):
        sid = f"S{i}{j}"
        ids.append(sid)
        geoms.append(box(i, j, i + 1, j + 1))
        scores[sid] = float((i * 7 + j * 13) % 11)
    gdf = gpd.GeoDataFrame({"stable_id": ids, "geometry": geoms}, crs="EPSG:3857")
    return gdf, dict(zip(ids, geoms)), scores


def test_rook_adjacency_is_exact(grid):
    """Interior cells touch 8 neighbours, corners 3 -- queen contiguity via
    `touches`, which counts corner contact. Pinned because switching to rook-only
    would silently change every merge decision downstream."""
    gdf, _, _ = grid
    adj = _mesh.build_stable_adjacency(gdf)
    assert len(adj["S22"]) == 8, "interior cell should touch 8 neighbours"
    assert len(adj["S00"]) == 3, "corner cell should touch 3 neighbours"
    assert "S22" not in adj["S22"], "a polygon must not be its own neighbour"


def test_polsby_popper_of_a_square():
    """PP = 4*pi*A/P^2. For a unit square: 4*pi/16 = pi/4."""
    import math
    assert _mesh.polsby_popper(box(0, 0, 1, 1)) == pytest.approx(math.pi / 4)


def test_polsby_popper_penalises_slivers():
    fat = _mesh.polsby_popper(box(0, 0, 10, 10))
    thin = _mesh.polsby_popper(box(0, 0, 100, 1))
    assert thin < fat, "an elongated polygon must score lower than a compact one"


@pytest.mark.parametrize("q", sorted(EXPECTED_GROUPS))
def test_merge_group_count_is_stable(grid, q):
    gdf, polys, scores = grid
    adj = _mesh.build_stable_adjacency(gdf)
    thr = float(pd.Series(scores).quantile(q))
    mapping, audit, state = _mesh.adaptive_merge(scores, adj, polys, thr)
    assert len(state) == EXPECTED_GROUPS[q], (
        f"merge at q={q} produced {len(state)} groups, expected "
        f"{EXPECTED_GROUPS[q]}. The algorithm's behaviour has changed.")
    # every input polygon is accounted for exactly once
    assert sorted(mapping) == sorted(scores)
    members = [m for info in state.values() for m in info["members"]]
    assert sorted(members) == sorted(scores), "members must partition the inputs"


def test_merging_is_monotone_in_q(grid):
    """More aggressive thresholds cannot produce more groups."""
    gdf, polys, scores = grid
    adj = _mesh.build_stable_adjacency(gdf)
    counts = []
    for q in sorted(EXPECTED_GROUPS):
        thr = float(pd.Series(scores).quantile(q))
        _, _, state = _mesh.adaptive_merge(scores, adj, polys, thr)
        counts.append(len(state))
    assert counts == sorted(counts, reverse=True), f"group counts not monotone: {counts}"


def test_audit_length_matches_merges_performed(grid):
    """The audit trail is the reason this version was kept over the other copy;
    an empty or short trail means merges happened without being recorded."""
    gdf, polys, scores = grid
    adj = _mesh.build_stable_adjacency(gdf)
    thr = float(pd.Series(scores).quantile(0.5))
    _, audit, state = _mesh.adaptive_merge(scores, adj, polys, thr)
    assert len(audit) == len(scores) - len(state), (
        "each merge absorbs exactly one group, so audit length must equal "
        "inputs minus outputs")
