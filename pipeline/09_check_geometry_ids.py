"""Stage 09 — referential integrity between the modern shapefile and the lineage.

Every defect in stablebound issues #4 and #5 has the same shape: a polygon
carries a ``unit_id`` the lineage does not agree with, nothing checks it, and the
error is silently baked into ``stable_<year>.geojson`` by ``build_boundaries``.
That is a geometry-VALUE defect, not a labelling one -- a wrong id dissolves the
polygon into the wrong stable group.

The guard #4 proposes -- assert every feature has a distinct ``unit_id`` -- is
necessary but **not sufficient**. Three Assam polygons carry ``01070/01071/01072``,
which are perfectly distinct and appear in zero of the relationship table's 1018
rows. Uniqueness passes; the ids are still wrong.

So this stage checks three independent properties, and reports which one each
failure violates:

  UNIQUE     one feature per unit_id            catches Bilaspur (#4)
  KNOWN      the id exists in the lineage       catches the Assam orphans
  ALIVE      the id exists in the vintage year  catches Raigarh, Rajasthan 2023

and the reverse direction, which is what surfaced the Assam case at all:

  ORPHANED   a lineage unit alive in the vintage year with no polygon

Finally it reports the consequence that actually matters -- whether a defective id
lands the polygon in a different stable group than the correct id would. Raigarh
fails ALIVE but both ids map to the same group, so its geometry is fine; the Assam
three and Chhattisgarh Bilaspur land in the wrong group.

**Reports, does not fail.** The defects are known, documented, and fixable only
upstream in StableBound. Failing here would block the pipeline on a condition no
one can resolve from this repo. ``--strict`` makes it exit non-zero, which is what
the StableBound review should run once the fixes land.

    python pipeline/09_check_geometry_ids.py
    python pipeline/09_check_geometry_ids.py --strict
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import path_for, ensure_proj, record, reset_stage, resolve_root  # noqa: E402

ensure_proj()

import geopandas as gpd  # noqa: E402

from stablebound import Lineage  # noqa: E402
from stablebound.groups import build_stable_groups  # noqa: E402
from stablebound.snapshot import build_snapshot  # noqa: E402

AREA_CRS = "EPSG:32644"          # UTM 44N -- metric area for India
#: The Geolocet shapefile is a late-2023/early-2024 vintage. Ids created after it
#: legitimately have no polygon; that is absence, not error.
DEFAULT_VINTAGE = 2024


def load(shapefile: Path) -> gpd.GeoDataFrame:
    """Read the shapefile and attach a metric area to every feature."""
    polygons = gpd.read_file(shapefile)
    # A shapefile with no declared CRS is assumed lat/lon, the near-universal
    # default; without this the reprojection below fails.
    if polygons.crs is None:
        polygons = polygons.set_crs("EPSG:4326")
    polygons["unit_id"] = polygons["unit_id"].astype(str)
    # Reproject to metres before measuring — area in degrees is meaningless.
    polygons["area_km2"] = polygons.to_crs(AREA_CRS).geometry.area / 1e6
    return polygons


def lineage_universe(lineage) -> tuple[set, dict]:
    """Every id the lineage knows, and the (name, state) it carries for each.

    Returns (set of known ids, {id: (name, state)}).

    Two sources: the relationship table's parent and child columns, then the
    baseline. setdefault rather than assignment, so the FIRST description of an id
    wins — a unit appears many times across events and they need not agree.
    """
    relationships = lineage.relationship_table
    known_ids, description = set(), {}

    # Each event names two units, one on each side, in identically-shaped columns.
    for side in ("parent", "child"):
        side_ids = relationships[f"{side}_id"].astype(str)
        known_ids |= set(side_ids)
        for unit_id, name, state in zip(side_ids, relationships[f"{side}_name"],
                                        relationships[f"{side}_coarse_name"]):
            description.setdefault(str(unit_id), (name, state))

    # The baseline adds districts that never participated in any event at all.
    if lineage.baseline is not None:
        baseline = lineage.baseline
        baseline_ids = baseline["unit_id"].astype(str)
        known_ids |= set(baseline_ids)
        for unit_id, name, state in zip(baseline_ids, baseline.get("name"),
                                        baseline.get("coarse_name")):
            description.setdefault(str(unit_id), (name, state))
    return known_ids, description


def check(shapefile: Path, vintage: int, base_year: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    polygons = load(shapefile)
    # Total area is taken BEFORE dropping id-less features, so the percentages
    # reported at the end are shares of the whole map, not of the checked subset.
    total_area = float(polygons["area_km2"].sum())
    n_features = len(polygons)
    # "None"/"nan" as STRINGS, not just nulls — these arrive from a GeoJSON where
    # a missing value was serialised as text.
    polygons = polygons[polygons.unit_id.notna()
                        & ~polygons.unit_id.isin({"None", "nan", ""})]
    print(f"  shapefile: {n_features} features, {len(polygons)} with a unit_id, "
          f"{polygons.unit_id.nunique()} distinct")

    lineage = Lineage("IN")
    known_ids, description = lineage_universe(lineage)
    shapefile_ids = set(polygons.unit_id)
    # For the stable-group remap only, seed BOTH the shapefile's ids and the
    # baseline's, so every id under test can be looked up.
    remap_seed_ids = shapefile_ids | (set(lineage.baseline["unit_id"].astype(str))
                                      if lineage.baseline is not None else set())

    # The baseline units must be seeded in: build_snapshot walks the event graph
    # and returns only what the events reach, so an untouched district like Pune
    # is absent without this. The SHAPEFILE ids are deliberately NOT seeded --
    # doing so is what injects the orphan ids as phantom districts.
    baseline_ids = (set(lineage.baseline["unit_id"].astype(str))
                    if lineage.baseline is not None else set())
    ids_alive_at_vintage = set(build_snapshot(lineage.lineage, vintage,
                                              additional_units=baseline_ids))
    remap = build_stable_groups(lineage.lineage, base_year,
                                additional_units=remap_seed_ids)

    # --- forward direction: what each polygon's id violates -------------------
    ids_on_several_features = set(
        polygons.groupby("unit_id").size().pipe(lambda counts: counts[counts > 1]).index)

    violations = []
    for unit_id, features in polygons.groupby("unit_id"):
        violated = []
        if unit_id in ids_on_several_features:
            violated.append("UNIQUE")
        if unit_id not in known_ids:
            violated.append("KNOWN")
        # elif, not if: an id the lineage has never heard of cannot meaningfully
        # be "not alive in 2024" as well. Reporting both would double-count.
        elif unit_id not in ids_alive_at_vintage:
            violated.append("ALIVE")
        if not violated:
            continue

        lineage_name, lineage_state = description.get(unit_id, (None, None))
        violations.append({
            "unit_id": unit_id,
            "shapefile_name": "; ".join(
                sorted(set(features.get("name", pd.Series(dtype=str)).dropna()))),
            "lineage_name": lineage_name, "lineage_state": lineage_state,
            "n_features": len(features),
            "area_km2": round(float(features["area_km2"].sum()), 1),
            "violates": "+".join(violated),
            "stable_group": remap.get(unit_id),
        })
    # Sorted by area: the biggest polygon in the wrong place is the one that
    # matters most, and the list is read from the top.
    bad = (pd.DataFrame(violations).sort_values("area_km2", ascending=False)
           if violations else pd.DataFrame())

    # --- reverse direction: lineage units alive at the vintage, no polygon ----
    # This is the check that surfaced the Assam case: a unit the lineage says
    # exists, with no polygon claiming it, is the other half of a wrong id.
    ids_without_polygon = sorted(ids_alive_at_vintage - shapefile_ids)
    rev = pd.DataFrame([{
        "unit_id": unit_id,
        "lineage_name": description.get(unit_id, (None, None))[0],
        "lineage_state": description.get(unit_id, (None, None))[1],
        "stable_group": remap.get(unit_id),
    } for unit_id in ids_without_polygon])

    summary = {
        "shapefile": shapefile.name, "vintage_year": vintage, "base_year": base_year,
        "n_features": n_features, "n_with_id": len(polygons),
        "n_distinct_ids": int(polygons.unit_id.nunique()),
        "total_area_km2": round(total_area, 1),
        "n_violating_ids": len(bad),
        "area_on_bad_ids_km2": round(float(bad["area_km2"].sum()), 1) if len(bad) else 0.0,
        "n_lineage_units_without_polygon": len(ids_without_polygon),
    }
    return bad, rev, summary


def _norm(value) -> str:
    """Lowercase, drop a trailing ' district', reduce to letters/digits/spaces.

    Deliberately NOT shared with the identically-named helpers in
    08_misattribution.py and analysis/. Each is tuned to the vocabulary of the
    file it reads; unifying them would silently change how all of them match.
    """
    text = str(value).lower().strip().replace(" district", "")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text)).strip()


#: Homonyms the shapefile cannot resolve on its own. The prepared GeoJSON carries
#: no state column, so two districts of the same name are indistinguishable by
#: name alone -- which is the root of stablebound issue #4. Each entry names the
#: MISPLACED feature by approximate (lat, lon) and the id it should carry.
#: Delete an entry once the shapefile gains an ADM1 column and the pairing can be
#: derived instead of asserted.
HOMONYM_HINTS = [
    ("IN.ADM2.00144", (22.18, 82.12), "IN.ADM2.00994"),   # Bilaspur, Chhattisgarh
]


def consequence(g: gpd.GeoDataFrame, bad_ids: set, rev: pd.DataFrame,
                remap: dict) -> pd.DataFrame:
    """Pair each defective FEATURE to the lineage unit that should own it.

    Per feature, not per id: an id shared by two features has one legitimate
    owner and one interloper, and charging both to the defect would overstate it.

    Pairing is by name against the orphan list -- lineage units alive at the
    shapefile's vintage with no polygon -- which is exactly the reverse-direction
    check, reused. That is what surfaced the Assam cases, and deriving the pairing
    rather than hand-listing it means the report stays correct when the lineage
    changes. ``HOMONYM_HINTS`` covers only what name-pairing provably cannot
    resolve.

    An orphan can be claimed by at most one feature. Where two compete and no hint
    separates them, both are reported AMBIGUOUS and neither is counted -- an
    unresolved pairing is not evidence of correctness.
    """
    # Index the orphans by normalized name, so a feature can look up which
    # unowned lineage unit shares its name. A name can map to several orphans.
    orphans_by_name = {}
    for orphan in rev.itertuples():
        if pd.notna(orphan.lineage_name):
            orphans_by_name.setdefault(_norm(orphan.lineage_name), []).append(orphan.unit_id)

    defective_features = g[g.unit_id.isin(bad_ids)].copy()
    # Centroids computed in the METRIC CRS then converted back to lat/lon —
    # a centroid taken in degrees is not the centre of the polygon.
    projected = defective_features.to_crs(AREA_CRS)
    defective_features["_cy"] = projected.geometry.centroid.to_crs("EPSG:4326").y
    defective_features["_cx"] = projected.geometry.centroid.to_crs("EPSG:4326").x

    # Apply the hand-written homonym hints FIRST, so their claims are reserved
    # before name-pairing runs and cannot be taken by a competing feature.
    claimed_orphans, assignment_by_row = set(), {}
    for unit_id, near_latlon, correct_id in HOMONYM_HINTS:
        candidates = defective_features[defective_features.unit_id == unit_id]
        if candidates.empty:
            continue
        # Plain Euclidean distance in degrees. Good enough: the hint only has to
        # separate two polygons in different states, which are far apart.
        distance = ((candidates["_cy"] - near_latlon[0]) ** 2
                    + (candidates["_cx"] - near_latlon[1]) ** 2) ** 0.5
        assignment_by_row[distance.idxmin()] = (correct_id, "hint")
        claimed_orphans.add(correct_id)

    rows = []
    for row_index, feature in defective_features.iterrows():
        if row_index in assignment_by_row:
            correct_id, paired_by = assignment_by_row[row_index]
        else:
            feature_name = _norm(feature.get("name"))
            # Orphans with this name that no hint has already claimed.
            available = [o for o in orphans_by_name.get(feature_name, [])
                         if o not in claimed_orphans]
            # Other un-hinted features competing for the same name.
            competitors = [other_index for other_index, other
                           in defective_features.iterrows()
                           if other_index not in assignment_by_row
                           and _norm(other.get("name")) == feature_name]
            # Pair only when it is unambiguous in BOTH directions: exactly one
            # orphan available and exactly one feature (this one) wanting it.
            if len(available) == 1 and len(competitors) == 1:
                correct_id, paired_by = available[0], "name"
                claimed_orphans.add(correct_id)
            elif not available:
                correct_id, paired_by = None, "unpaired"
            else:
                # An unresolved pairing is not evidence of correctness, so this is
                # reported and counted neither as broken nor as fine.
                correct_id, paired_by = None, "AMBIGUOUS"

        assigned_group = remap.get(feature.unit_id)
        correct_group = remap.get(correct_id) if correct_id else None
        rows.append({
            "shapefile_name": feature.get("name"), "assigned_id": feature.unit_id,
            "assigned_group": assigned_group, "should_be_id": correct_id,
            "correct_group": correct_group,
            "paired_by": paired_by, "area_km2": round(float(feature.area_km2), 1),
            # The consequence that matters: a wrong id only damages the geometry
            # if it lands the polygon in a DIFFERENT stable group.
            "geometry_misplaced": bool(correct_id) and assigned_group != correct_group,
        })
    paired = pd.DataFrame(rows)
    return paired.sort_values("area_km2", ascending=False) if len(paired) else paired


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root")
    parser.add_argument("--shapefile", default=None)
    parser.add_argument("--out-dir", default="out/09_geometry_ids")
    parser.add_argument("--manifest", default="out/manifest.json")
    parser.add_argument("--vintage-year", type=int, default=DEFAULT_VINTAGE,
                    help="year the shapefile represents; ids must be alive in it")
    parser.add_argument("--base-year", type=int, default=1997,
                    help="stable-group base year, for the consequence report")
    parser.add_argument("--strict", action="store_true",
                    help="exit non-zero if anything fails. For the StableBound "
                         "review once the fixes land, not for the pipeline.")
    args = parser.parse_args()
    reset_stage(args.manifest, "09_check_geometry_ids")

    root, layout = resolve_root(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shapefile = (Path(args.shapefile) if args.shapefile
                 else path_for("modern_shapefile", root, layout))
    if not shapefile.exists():
        raise SystemExit(f"modern shapefile not found: {shapefile}\n  pass --shapefile")
    print(f"data root: {root}  (layout: {layout})")

    bad, rev, summary = check(shapefile, args.vintage_year, args.base_year)

    print("\n=== ids assigned to a polygon that the lineage disagrees with ===")
    if bad.empty:
        print("  none")
    else:
        # Summarise by which property was violated first, then list the worst
        # offenders — the three checks have different causes and different fixes.
        for violated, group in bad.groupby("violates"):
            print(f"  {violated:<14} {len(group):>3} ids  "
                  f"{group['area_km2'].sum():>10,.0f} km2")
        print()
        for _, row in bad.head(20).iterrows():
            print(f"    {row.unit_id}  {str(row.shapefile_name)[:30]:<30} "
                  f"{row.area_km2:>9,.0f} km2  {row.violates}")
        if len(bad) > 20:
            print(f"    ... {len(bad)-20} more in the CSV")

    print(f"\n=== lineage units alive in {args.vintage_year} with no polygon: {len(rev)} ===")
    for _, row in rev.head(15).iterrows():
        print(f"    {row.unit_id}  {row.lineage_name} / {row.lineage_state}")
    if len(rev) > 15:
        print(f"    ... {len(rev)-15} more in the CSV")

    # --- the consequence: which defective features land in the wrong group ----
    # Recomputed here rather than returned from check(), because the remap needs
    # the shapefile ids seeded and check() deliberately does not seed them into
    # its snapshot (doing so is what injects the phantom districts).
    polygons = load(shapefile)
    lineage = Lineage("IN")
    remap_seed_ids = (set(polygons.unit_id)
                      | set(lineage.baseline["unit_id"].astype(str)))
    remap = build_stable_groups(lineage.lineage, args.base_year,
                                additional_units=remap_seed_ids)
    paired = consequence(polygons, set(bad["unit_id"]) if len(bad) else set(),
                         rev, remap)
    misplaced = paired[paired.geometry_misplaced] if len(paired) else paired

    print("\n=== consequence: does the polygon land in the wrong stable group? ===")
    if len(paired):
        ambiguous = paired[paired.paired_by == "AMBIGUOUS"]
        for _, row in misplaced.iterrows():
            print(f"    {str(row.shapefile_name)[:26]:<28} "
                  f"{row.assigned_id} -> {row.assigned_group}"
                  f"   should be {row.should_be_id} -> {row.correct_group}"
                  f"   {row.area_km2:>8,.0f} km2   [{row.paired_by}]")
        # Defective but harmless: the id is wrong, yet both ids happen to dissolve
        # into the same stable group, so the geometry is unaffected.
        harmless = paired[(~paired.geometry_misplaced) & paired.should_be_id.notna()]
        print(f"\n    {len(harmless)} further defective ids map to the CORRECT group "
              f"anyway ({harmless['area_km2'].sum():,.0f} km2) -- stale, not yet harmful")
        unpaired = paired[paired.paired_by == "unpaired"]
        if len(unpaired):
            print(f"    {len(unpaired)} features could not be paired to any orphaned "
                  f"lineage unit ({unpaired['area_km2'].sum():,.0f} km2)")
        if len(ambiguous):
            print(f"    {len(ambiguous)} AMBIGUOUS -- two features compete for one "
                  f"orphan, not counted either way:")
            for _, row in ambiguous.iterrows():
                print(f"      {row.shapefile_name} ({row.assigned_id}, "
                      f"{row.area_km2:,.0f} km2)")

    misplaced_area = float(misplaced["area_km2"].sum()) if len(misplaced) else 0.0
    print(f"\n  area in the WRONG stable group: {misplaced_area:,.0f} km2 "
          f"({misplaced_area/summary['total_area_km2']*100:.2f}% of mapped area)")
    print("  This is a geometry-VALUE defect: it is baked into stable_<year>.geojson.")

    summary["area_in_wrong_stable_group_km2"] = round(misplaced_area, 1)
    summary["pct_in_wrong_stable_group"] = round(
        misplaced_area / summary["total_area_km2"] * 100, 3)

    for filename, frame in (("violating_ids.csv", bad),
                            ("lineage_units_without_polygon.csv", rev),
                            ("stable_group_consequence.csv", paired)):
        output_path = out_dir / filename
        frame.to_csv(output_path, index=False)
        record(output_path, args.manifest, stage="09_check_geometry_ids")

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    record(summary_path, args.manifest, stage="09_check_geometry_ids")
    print(f"\nwrote {out_dir}/  (4 files)")

    if args.strict and (len(bad) or len(rev)):
        print("\nSTRICT: referential integrity is not satisfied.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
