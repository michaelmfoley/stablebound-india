"""Build the India district lineage explorer as one self-contained HTML file.

The page (viewer/lineage_explorer.html) draws the district map of any year from 1991 to
2025 and the split, merge and renaming history behind it. This script computes the data
it reads, from four released files only:

    lineage_adm2.xlsx                district events, 1991 on (one row per parent-child link)
    baseline_1991.csv                districts in place at the start of the record
    name_changes.xlsx                renamings of districts (level 2) and states (level 1)
    India_modern_with_ids.geojson    the 2024 district polygons with their district ids

**Nodes.** One per district id: first name, year created, year ended, links to its
children, renamings, and changes of state. An id is a territory, so a district that keeps
its name through a split has a new id afterwards.

**Outlines.** Every ring is cut into arcs at the points where the pair of polygons it
separates changes. Each arc is simplified once and used by both neighbours, so shared
borders stay shared. Coordinates are longitude and latitude scaled to a 1000-unit wide
page and rounded to 0.1 unit.

The output holds d3 (viewer/vendor/) and the data inline, so it opens offline.

    python viewer/build_lineage_explorer.py --out out/viewer/lineage_explorer.html
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from _paths import ensure_proj, path_for, record, reset_stage, resolve_root  # noqa: E402

ensure_proj()

import geopandas as gpd  # noqa: E402
from shapely.geometry import LineString  # noqa: E402

HERE = Path(__file__).resolve().parent
WIDTH = 1000.0
TOLERANCE = 0.12   # page units; one unit is about 3 km
GAP = 0.6          # page units; slivers between polygons narrower than twice this are not coast
LAST_YEAR = 2025


def short(unit_id) -> str:
    return str(unit_id).rsplit(".", 1)[-1]


def build_nodes(events, baseline, names):
    """Return (nodes, state of each family). Nodes are ordered by year created, then id."""
    events = events.assign(EVENT_YEAR=events.EVENT_YEAR.astype(int))
    territorial = events[events.EVENT_TYPE != "Coarse"]
    moves = events[events.EVENT_TYPE == "Coarse"]
    node = {}

    def add(uid, name, state, born):
        node.setdefault(uid, {"id": short(uid), "n": name, "s": state, "b": born, "d": 0,
                              "ch": [], "r": [], "m": []})

    first = int(baseline.YEAR.astype(int).min())
    for r in baseline.itertuples():
        add(r.ADM2_ID, r.ADM2_NAME, r.ADM1_NAME, first)
    for r in territorial.itertuples():
        add(r.CHILD_ID, r.CHILD_NAME, r.CHILD_COARSE_NAME, r.EVENT_YEAR)
    missing = set(territorial.PARENT_ID) - set(node)
    if missing:
        raise SystemExit(f"parents with no origin in the baseline or the lineage: {sorted(missing)}")
    for uid, g in names[names.LEVEL.astype(int) == 2].groupby("UNIT_ID"):
        g = g.assign(y=g.CHANGE_YEAR.astype(int)).sort_values("y", kind="stable")
        node[uid]["r"] = [[int(a), b, c] for a, b, c in
                          zip(g.y, g.OLD_OFFICIAL_NAME, g.NEW_OFFICIAL_NAME)]
        node[uid]["n"] = node[uid]["r"][0][1]
    for r in moves.sort_values("EVENT_YEAR", kind="stable").itertuples():
        node[r.PARENT_ID]["m"].append([r.EVENT_YEAR, r.PARENT_COARSE_NAME, r.CHILD_COARSE_NAME])
        node[r.PARENT_ID]["s"] = r.CHILD_COARSE_NAME

    order = sorted(node, key=lambda u: (node[u]["b"], u))
    at = {u: i for i, u in enumerate(order)}

    def name_in(uid, year):
        name = node[uid]["n"]
        for y, _, new in node[uid]["r"]:
            if y <= year:
                name = new
        return name

    root = list(range(len(order)))

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    for r in territorial.itertuples():
        # A child "keeps the name" if it carries the parent's name before or after a
        # renaming dated to the same year (Jyotiba Phule Nagar, renamed Amroha in 2012).
        kept = r.CHILD_NAME in (name_in(r.PARENT_ID, r.EVENT_YEAR), name_in(r.PARENT_ID, r.EVENT_YEAR - 1))
        node[r.PARENT_ID]["ch"].append([at[r.CHILD_ID], r.EVENT_TYPE[0], int(kept)])
        node[r.PARENT_ID]["d"] = r.EVENT_YEAR
        root[find(at[r.CHILD_ID])] = find(at[r.PARENT_ID])

    renamed_states = [[int(r.CHANGE_YEAR), None, r.OLD_OFFICIAL_NAME, r.NEW_OFFICIAL_NAME]
                      for r in names[names.LEVEL.astype(int) == 1].itertuples()]
    present = {}
    for y, _, old, new in renamed_states:
        present[old] = new
    for r in renamed_states:
        r[1] = present.get(r[3], r[3])

    # The page files each family under one present-day state. Families that straddle two
    # (Bihar and Jharkhand, for example) go by the state most of their living districts are in.
    votes = defaultdict(lambda: defaultdict(int))
    for u in order:
        n = node[u]
        if not n["d"]:
            votes[find(at[u])][present.get(n["s"], n["s"])] += 1
    family = {}
    for u in order:
        family.setdefault(find(at[u]), len(family))
    states = [max(sorted(votes[f]), key=votes[f].get) for f in family]
    nodes = [node[u] | {"c": family[find(at[u])], "s": present.get(node[u]["s"], node[u]["s"])}
             for u in order]
    return nodes, states, at, renamed_states


def build_outlines(gdf, at):
    """Return (polygons, borders, page height). See the module docstring for the arcs."""
    gdf = gdf.copy()
    gdf["geometry"] = gdf.geometry.make_valid() if not gdf.geometry.is_valid.all() else gdf.geometry
    x0, y0, x1, y1 = gdf.total_bounds
    k = WIDTH / (x1 - x0)
    ky = k / math.cos(math.radians((y0 + y1) / 2))
    rings = []   # (polygon index, [vertices]) with the closing vertex dropped
    for i, geom in enumerate(gdf.geometry):
        for part in getattr(geom, "geoms", [geom]):
            if part.geom_type != "Polygon":
                continue
            for ring in (part.exterior, *part.interiors):
                pts = [(round((x - x0) * k, 5), round((y1 - y) * ky, 5)) for x, y in ring.coords]
                pts = [p for j, p in enumerate(pts) if j == 0 or p != pts[j - 1]]
                if len(pts) > 3:
                    rings.append((i, pts[:-1]))

    owners, around = defaultdict(set), defaultdict(set)
    for i, pts in rings:
        for u, v in zip(pts, pts[1:] + pts[:1]):
            owners[(min(u, v), max(u, v))].add(i)
            around[u].add(v)
            around[v].add(u)

    def is_junction(p):
        return len(around[p]) != 2 or len({tuple(sorted(owners[(min(p, q), max(p, q))]))
                                           for q in around[p]}) > 1

    arcs, polygons = {}, [[] for _ in range(len(gdf))]
    for i, pts in rings:
        cuts = [j for j, p in enumerate(pts) if is_junction(p)]
        if not cuts:   # an island: cut at its first vertex and at the one farthest from it
            a = pts.index(min(pts))
            cuts = [a, max(range(len(pts)), key=lambda j: math.dist(pts[a], pts[j]))]
        elif len(cuts) == 1:
            a = cuts[0]
            cuts.append(max(range(len(pts)), key=lambda j: math.dist(pts[a], pts[j])))
        cuts = sorted(set(cuts))
        flat = []
        for a, b in zip(cuts, cuts[1:] + [cuts[0] + len(pts)]):
            line = [pts[j % len(pts)] for j in range(a, b + 1)]
            forward = line if line <= line[::-1] else line[::-1]
            key = tuple(forward)
            if key not in arcs:
                kept = LineString(forward).simplify(TOLERANCE, preserve_topology=False).coords
                drawn = [(round(x, 1), round(y, 1)) for x, y in kept]
                drawn = [p for j, p in enumerate(drawn) if j == 0 or p != drawn[j - 1]]
                arcs[key] = (owners[(min(line[0], line[1]), max(line[0], line[1]))], drawn)
            drawn = arcs[key][1]
            flat += (drawn if forward is line else drawn[::-1])[:-1] or drawn[:1]
        if len(set(flat)) > 2:
            polygons[i].append([c for p in flat + flat[:1] for c in p])   # closed: the page needs it

    page = gpd.GeoSeries(gdf.geometry.values, crs=None).set_crs(None, allow_override=True).affine_transform([k, 0, 0, -ky, -x0 * k, y1 * ky])
    land = page.buffer(GAP).union_all().buffer(-GAP)
    coast = land.boundary.buffer(GAP / 2)
    borders = []
    for key, (own, drawn) in arcs.items():
        if len(drawn) < 2:
            continue
        a, *rest = sorted(own)
        other = rest[0] if rest else (-1 if coast.contains(LineString(key).interpolate(0.5, normalized=True)) else -2)
        borders.append([a, other, [c for p in drawn for c in p]])
    borders.sort(key=lambda b: (b[0], b[1] < 0, b[1]))
    polys = [[at.get(u, -1), r] for u, r in zip(gdf.unit_id, polygons)]
    empty = [n for n, p in zip(gdf.name, polys) if not p[1]]
    if empty:
        raise SystemExit(f"polygons lost to simplification: {empty}")
    return polys, borders, round((y1 - y0) * ky, 1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root")
    ap.add_argument("--out", default="out/viewer/lineage_explorer.html")
    ap.add_argument("--manifest", default="out/manifest.json")
    args = ap.parse_args()
    root, layout = resolve_root(args.data_root)
    src = {k: path_for(k, root, layout) for k in
           ("lineage_adm2", "baseline_1991", "name_change_log", "modern_shapefile")}
    nodes, states, at, renamed = build_nodes(pd.read_excel(src["lineage_adm2"], dtype=str),
                                             pd.read_csv(src["baseline_1991"], dtype=str),
                                             pd.read_excel(src["name_change_log"], dtype=str))
    gdf = gpd.read_file(src["modern_shapefile"])
    unknown = set(gdf.unit_id.dropna()) - set(at)
    if len(unknown) > 1:   # the one polygon with no statistics carries a placeholder id
        raise SystemExit(f"polygons whose id is not in the lineage: {sorted(unknown)}")
    polys, borders, height = build_outlines(gdf, at)
    data = json.dumps({"H": height, "comps": states, "nodes": nodes, "polys": polys,
                       "borders": borders, "stateRenames": renamed},
                      ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    page = (HERE / "lineage_explorer.html").read_text(encoding="utf-8")
    for mark, text in (("__D3__", (HERE / "vendor/d3-7.8.5.min.js").read_text(encoding="utf-8")),
                       ("__DATA__", "window.DATA=" + data)):
        if page.count(mark) != 1:
            raise SystemExit(f"template must contain {mark} exactly once")
        page = page.replace(mark, text)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    reset_stage(args.manifest, "lineage_explorer")
    record(out, args.manifest, stage="lineage_explorer")
    print(f"{len(nodes)} districts, {sum(len(n['ch']) for n in nodes)} parent-child links, "
          f"{len(polys)} polygons, {len(borders)} borders -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
