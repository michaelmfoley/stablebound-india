"""One-shot script: produce an India modern shapefile with canonical IDs.

Reads:
    - The Geolocet 2023/2024 shapefile, trimmed by prepare_geolocet.py (names + state)
    - The India lineage master, loaded as shipped (``pipeline/_lineage.india_lineage``)
    - Country-specific name overrides (MANUAL_OVERRIDES) from `india_overrides.py`

Writes (to ``--out-dir``, default ``tools/_prepared/``):
    - `India_modern_with_ids.geojson` — the input geometry, repaired (see
      repair_geometry below), plus a `unit_id` column with the canonical
      `IN.ADM2.XXXXX` IDs. The pipeline's copy is
      ``data/India_modern_with_ids.geojson``.
    - `repair_log.json` — every geometry change the repair made.
    - `match_log.csv` — per-feature: proposal CSV from the package's matcher
      (review-ready).
    - `match_review.txt` — human-readable summary.

Moved here 2026-11-19 from the stablebound package's tools/india/. Changed:
the lineage comes from the master instead of the package's bundled copy (same
tables), the input path is this repo's data/, and --out-dir was added.

Algorithm comes from ``stablebound.match.propose_shapefile_mapping``;
this script is just the I/O wrapper around the India lineage plus one
India-specific override dict (MANUAL_OVERRIDES in ``india_overrides.py``).
Homonyms are resolved from the shapefile's own ``state`` column rather than by
a hand-maintained list. The India normalizer adds suffix stripping
("district", "dist", "Dr.", "Sri", "Shri") on top of the package's
default.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
import shapely
from shapely.validation import explain_validity

# Resolve inputs through tools/paths.py (this repo's data/; see sources.toml).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import REPO, resolve  # noqa: E402

sys.path.insert(0, str(REPO / "pipeline"))
from _lineage import india_lineage  # noqa: E402

from stablebound.match import (  # noqa: E402
    normalize_name,
    propose_shapefile_mapping,
)

from india_overrides import MANUAL_OVERRIDES  # noqa: E402

# --- Inputs --------------------------------------------------------------

# The trimmed, state-carrying file built by prepare_geolocet.py -- not the raw
# 160-column Geolocet. The state column is what lets the matcher separate the
# two Bilaspurs; without it they collapse onto one id and one polygon dissolves
# into a stable group 1,100 km away (stablebound-dev#4).
SHAPEFILE_PATH = resolve("data/boundary_sources/India_districts_2024/India_districts_2024.shp")
#: The column carrying the ADM1 name, used to disambiguate homonyms.
COARSE_COLUMN = "state"

MODERN_YEAR = 2024  # filename says 2023 but the data is actually 2024
FUZZY_THRESHOLD = 0.80
SKETCHY_FUZZY_THRESHOLD = 0.90

DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "_prepared"


# --- geometry repair and India's northern outline (begin, 2026-12-17) ---
# Why: the Geolocet file as matched had (1) 35 self-intersecting district
# polygons, (2) a stray 0.9 km2 feature with no district ("Security Men Path
# Way", 83.04 E 24.22 N), (3) 39 places inside India that no district covered,
# the largest 1,160.6 km2 around the Gir forest between Junagadh, Gir Somnath
# and Amreli, and (4) a national outline that leaves out the northern areas
# India claims, which is not acceptable in India. Michael decided on 2026-12-17
# to keep Geolocet's districts and coastline and take only the northern areas
# from geoBoundaries IND ADM2 (2021; Pathways Data + LGD; ODbL 1.0, credited in
# the README). Before/after maps of every change were inspected by Michael the
# same day. Districts the repair does not touch keep their exact geometry.
GEOBOUNDARIES_PATH = resolve(
    "data/boundary_sources/geoBoundaries_IND_ADM2_2021/geoBoundaries-IND-ADM2.geojson")
AREA_CRS = "ESRI:102028"  # Asia South Albers equal area; for the log only
LEH_ID = "IN.ADM2.00164"
#: geoBoundaries features whose area beyond Geolocet's outline is added:
#: its Leh(Ladakh) piece (Aksai Chin) joins Leh; its "DATA NOT AVAILABLE"
#: piece (the Pakistan-administered areas) becomes one feature with no id,
#: which every pipeline stage skips and the stable products carry as an
#: UNMATCHED_ placeholder.
GB_LEH, GB_NO_DATA = "Leh(Ladakh)", "DATA NOT AVAILABLE"
DISPUTED_NAME = "Disputed area, no statistics (Indian claim; source geoBoundaries)"


def _km2(geom) -> float:
    return float(gpd.GeoSeries([geom], crs=4326).to_crs(AREA_CRS).area.iloc[0] / 1e6)


def _polygonal(geom):
    parts = [p for p in getattr(geom, "geoms", [geom]) if p.geom_type in ("Polygon", "MultiPolygon")]
    return shapely.union_all(parts) if parts else shapely.Polygon()


def repair_geometry(geo: gpd.GeoDataFrame, gb: gpd.GeoDataFrame) -> tuple[gpd.GeoDataFrame, dict]:
    """Repair polygons, drop the stray feature, add the northern areas, fill gaps.

    Order matters: the northern areas go in before the gap fill, because the
    two drawings of the Line of Control leave ~200 slivers between them that
    the fill then closes.
    """
    if geo.crs.to_epsg() != 4326 or gb.crs.to_epsg() != 4326:
        raise SystemExit("repair_geometry expects EPSG:4326 for both files")
    geo = geo.copy()
    log: dict[str, list] = {"repaired": [], "dropped": [], "north": [], "gaps": []}

    # 1. self-intersecting polygons: make_valid, keeping the polygonal parts
    for i in geo.index[~geo.is_valid]:
        g0 = geo.at[i, "geometry"]
        g1 = _polygonal(shapely.make_valid(g0))
        log["repaired"].append({"unit_id": geo.at[i, "unit_id"], "name": geo.at[i, "name"],
                                "why": explain_validity(g0),
                                "km2_before": _km2(g0), "km2_after": _km2(g1)})
        geo.at[i, "geometry"] = g1

    # 2. features with no district id (the stray polygon)
    stray = geo["unit_id"].isna()
    for i in geo.index[stray]:
        log["dropped"].append({"name": geo.at[i, "name"], "km2": _km2(geo.at[i, "geometry"]),
                               "xy": list(geo.at[i, "geometry"].representative_point().coords[0])})
    geo = geo[~stray].copy()

    # 3. the northern areas, from geoBoundaries
    union = shapely.union_all(geo.geometry.values)
    added = {}
    for name in (GB_LEH, GB_NO_DATA):
        piece = shapely.union_all(gb.loc[gb["shapeName"] == name].geometry.values)
        added[name] = _polygonal(piece.difference(union))
        log["north"].append({"gb_feature": name, "added_km2": _km2(added[name])})
    leh = geo.index[geo["unit_id"] == LEH_ID]
    if len(leh) != 1:
        raise SystemExit(f"expected one Leh feature ({LEH_ID}), found {len(leh)}")
    geo.at[leh[0], "geometry"] = shapely.union_all([geo.at[leh[0], "geometry"], added[GB_LEH]])
    disputed = gpd.GeoDataFrame({"name": [DISPUTED_NAME], "unit_id": [None]},
                                geometry=[added[GB_NO_DATA]], crs=4326)
    geo = gpd.GeoDataFrame(pd.concat([geo, disputed], ignore_index=True), geometry="geometry", crs=4326)

    # 4. gaps: every hole in the national union goes to the neighbouring
    #    district geoBoundaries puts it in (matched to Geolocet by overlap);
    #    any part geoBoundaries does not cover goes to the neighbour with the
    #    longest shared border.
    union = shapely.union_all(geo.geometry.values)
    holes = [shapely.Polygon(r) for p in getattr(union, "geoms", [union]) for r in p.interiors]
    gb_index = gb.sindex
    for hole in holes:
        neigh = geo[geo.intersects(hole.buffer(1e-6))]
        border = {k: neigh.at[k, "geometry"].boundary.intersection(hole.boundary).length for k in neigh.index}
        longest = max(border, key=border.get) if border else None
        assigned: dict = {}
        covered = []
        for j in gb_index.query(hole, predicate="intersects"):
            gb_geom = gb.geometry.iloc[j]
            part = _polygonal(hole.intersection(gb_geom))
            if part.is_empty or _km2(part) < 1e-6:
                continue
            overlap = neigh.geometry.intersection(gb_geom).to_crs(AREA_CRS).area
            target = neigh.index[overlap.values.argmax()] if len(overlap) and overlap.max() > 0 else longest
            assigned.setdefault(target, []).append((part, gb["shapeName"].iloc[j]))
            covered.append(part)
        rest = _polygonal(hole.difference(shapely.union_all(covered))) if covered else hole
        if not rest.is_empty and _km2(rest) > 0:
            assigned.setdefault(longest, []).append((rest, "(not in geoBoundaries)"))
        for k, parts in assigned.items():
            add = shapely.union_all([p for p, _ in parts])
            geo.at[k, "geometry"] = shapely.union_all([geo.at[k, "geometry"], add])
            log["gaps"].append({"hole_km2": _km2(hole), "xy": list(hole.representative_point().coords[0]),
                                "to_unit": geo.at[k, "unit_id"], "to_name": geo.at[k, "name"],
                                "piece_km2": _km2(add), "gb_names": sorted({g for _, g in parts})})

    if not geo.is_valid.all():
        raise SystemExit("repair_geometry left an invalid polygon")
    return geo[["name", "geometry", "unit_id"]], log
# --- geometry repair and India's northern outline (end) ---


def india_normalizer(name: str) -> str:
    """India-specific normalizer.

    Strips administrative suffixes ("district", "dist.", "dist") and
    common honorifics (Dr., Sri, Shri) before applying the package's
    default normalization. Captures the country-specific spelling
    quirks that the generic matcher wouldn't otherwise resolve.
    """
    s = str(name).lower().strip()
    s = s.replace(" district", "").replace(" dist.", "").replace(" dist", "")
    for pat in (r"\bdr\.\s*", r"\bsri\s+", r"\bshri\s+"):
        s = re.sub(pat, "", s)
    return normalize_name(s)


def main() -> int:
    ap = argparse.ArgumentParser(description="Attach lineage ids to the India district shapefile.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                    help="where to write the geojson, match log and review (default tools/_prepared/)")
    OUT_DIR = ap.parse_args().out_dir
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading shapefile: {SHAPEFILE_PATH.name}")
    # prepare_geolocet.py writes a .cpg declaring UTF-8, so the encoding is no
    # longer a guess. The explicit argument stays as a belt-and-braces: without
    # it the raw file's readers fell back to Latin-1 and mangled Mahe,
    # Tseminyu, Zunheboto and Chumoukedima badly enough that two lost their
    # ids entirely.
    gdf = gpd.read_file(SHAPEFILE_PATH, encoding="utf-8")
    print(f"  {len(gdf)} features")

    print("Loading the India lineage master (lineage/stablebound.json)…")
    ln = india_lineage()
    print(f"  {len(ln.relationship_table)} RT rows, baseline {len(ln.baseline)} units")

    print(f"Matching features against the year={MODERN_YEAR} snapshot…")
    proposal = propose_shapefile_mapping(
        gdf,
        ln.lineage,
        name_column="name",
        year=MODERN_YEAR,
        baseline=ln.baseline,
        name_change_log=ln.name_change_log,
        manual_overrides=MANUAL_OVERRIDES,
        coarse_column=COARSE_COLUMN,
        normalizer=india_normalizer,
        fuzzy_threshold=FUZZY_THRESHOLD,
        sketchy_threshold=SKETCHY_FUZZY_THRESHOLD,
    )
    method_counts = proposal.proposals["method"].value_counts().to_dict()
    print(f"  matched: {dict(method_counts)}")

    # Attach unit_ids by index (preserves homonym disambiguation that
    # name-based joins would lose). The proposal is sorted by
    # source_idx, which matches gdf's row order.
    gdf_out = gdf[["name", "geometry"]].copy()
    gdf_out["unit_id"] = proposal.proposals["proposed_unit_id"].replace("", None).tolist()

    # Repair after matching, so the match log keeps describing the source file.
    print(f"Repairing geometry (northern outline from {GEOBOUNDARIES_PATH.name})…")
    gdf_out, repair_log = repair_geometry(gdf_out, gpd.read_file(GEOBOUNDARIES_PATH))
    (OUT_DIR / "repair_log.json").write_text(json.dumps(repair_log, indent=1, default=str))
    print(f"  repaired {len(repair_log['repaired'])}, dropped {len(repair_log['dropped'])}, "
          f"gap pieces filled {len(repair_log['gaps'])}, "
          + ", ".join(f"{n['gb_feature']} +{n['added_km2']:,.0f} km2" for n in repair_log["north"]))
    out_geo = OUT_DIR / "India_modern_with_ids.geojson"
    gdf_out.to_file(out_geo, driver="GeoJSON")
    print(f"Wrote {out_geo}")

    # Match log + human-readable review.
    proposal.to_csv(OUT_DIR / "match_log.csv")
    proposal.write_review(OUT_DIR / "match_review.txt")
    print(f"Wrote {OUT_DIR / 'match_log.csv'}")
    print(f"Wrote {OUT_DIR / 'match_review.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
