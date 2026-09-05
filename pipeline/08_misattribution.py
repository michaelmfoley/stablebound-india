"""Stage 08 — how much of India's area a naive name-match gets wrong.

THE QUESTION THIS ANSWERS
-------------------------
Suppose you skip the whole stable-boundary apparatus and just match districts by
name across years, as most analyses do. How much of India's land area ends up
attached to the wrong statistics?

That number is the paper's motivation, and this stage computes it for comparison.

HOW A DISTRICT GOES WRONG
-------------------------
Take a district that split after the base year. The child that kept the parent's
name will still match by name — but it now covers less land, while the base-year
statistic covering the whole original territory still attaches to it. The other
child, which took a new name, matches nothing at all: its land was part of the
base-year parent, but no base-year statistic will ever be attributed to it.

So every modern district falls into exactly one of four classes, relative to a
base year (default 1997, the start of the DES crop window):

    matched        its own base-year unit. Area and name both fine.
    inflated       name-keeper of a post-base-year split. The full base-year
                   statistic lands on a shrunken footprint.
    misattributed  split sibling that LOST the parent name. Its territory was
                   part of the base-year parent, but no statistic attaches.
    unmatchable    no base-year identity at all.

The headline is (misattributed + unmatchable) as a share of total area.

FIXED 2026-09-01: classification.csv IS NOW BYTE-REPRODUCIBLE
-------------------------------------------------------------
It was not. Running this stage twice, unchanged, used to produce two different
classification.csv files — 33 of 772 rows differing by up to 1.11e-16 in
`area_ratio_to_base_parent`, one unit in the last place of a double. No class
ever changed and the headline 29.3% was never affected, but a file that changes
every run cannot carry a meaningful checksum in the Zenodo manifest.

The cause was OURS, not the stablebound package's. `build_stable_groups` sorts
deliberately and returns a content-identical mapping every run; what varies is
the ITERATION ORDER of the dict it returns, which was never part of a mapping's
contract. This module summed floats in that order, and float addition is not
associative.

The fix is `sorted()` around the `group_area` sum below. Do not remove it.

Verified: two consecutive unseeded runs now produce an identical sha256.

Note the file's bytes DID move relative to any single previous run — sorted()
picks a stable order, not whichever order a given process happened to use. The
change is 38 of 772 rows in `area_ratio_to_base_parent`, max |delta| 1.11e-16,
and `numbers.json` is unchanged including the headline 29.26%. Nothing that is
reported anywhere moved; only a column that was never stable became stable.

THE NUMBER IS NO LONGER PROVISIONAL (2026-09-03)
------------------------------------------------
It was, until stablebound issues #4 and #5 were fixed, and both now are:

  #4  Chhattisgarh Bilaspur carried Himachal Pradesh's id, so its area was
      classified under the wrong state's lineage history whatever we did about
      double-counting. Fixed by giving the published shapefile a `state`
      column and matching on (name, state); the same change also caught a
      Raigarh polygon holding an id the 2022 Sarangarh-Bilaigarh split had
      retired. Zero ids now collide, so the duplicate-id gate below passes on
      its own and `--allow-duplicate-ids` is no longer passed by the Makefile.

  #5  West Tripura and Central Delhi were missing from the lineage. Both now
      exist (IN.ADM2.01125, IN.ADM2.01126), are in force at 2024, and have
      polygons.

The headline moved 29.26% -> 28.55% when the gate was enforced, and the
components with it: misattributed 25.02 -> 24.72, unmatched 4.24 -> 3.82. The
drop is what you would expect from removing double-counted area, not a
methodology change.

Verified reproducible: three consecutive runs under PYTHONHASHSEED 0 and 12345
produce an identical classification.csv sha256 and an identical numbers.json.

An earlier draft of the paper carried the OLD figures (31.3% = 26.8 + 4.5) in four
places. They are deliberately not updated here: the
breakpoint figure in the same sentences is itself pending a re-run against
seeded BEAST, and a paper carrying one refreshed number beside one stale one is
worse than one that is consistently out of date. Update them together.

This stage remains outside `make all` because it answers a motivating question
about the data rather than producing any part of the product.

    python pipeline/08_misattribution.py
    python pipeline/08_misattribution.py --allow-duplicate-ids   # provisional
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import path_for, ensure_proj, record, reset_stage, resolve_root  # noqa: E402

# MUST precede the geopandas import: pyproj resolves its database at import time.
ensure_proj()

import geopandas as gpd  # noqa: E402

from stablebound import Lineage  # noqa: E402
from stablebound.groups import build_stable_groups  # noqa: E402
from stablebound.lineage import _name_of_unit_in_year  # noqa: E402
from stablebound.snapshot import build_snapshot  # noqa: E402

#: UTM zone 44N. A METRIC projection is required — computing area in degrees
#: (EPSG:4326) is meaningless, and the error grows with latitude.
AREA_CRS = "EPSG:32644"

#: How similar two names must be to count as the same district. 0.90 on
#: SequenceMatcher's ratio tolerates spelling drift ("Gurgaon"/"Gurugram" does NOT
#: pass; "Sivaganga"/"Sivagangai" does) without merging genuinely distinct names.
FUZZY_THRESHOLD = 0.90

MATCHED, INFLATED, MISATTR, UNMATCH = "matched", "inflated", "misattributed", "unmatchable"


def norm_name(value) -> str:
    """Lowercase, drop a trailing ' district', and reduce to letters/digits/spaces.

    NOTE this is deliberately NOT the same normalizer as the ones in
    analysis/upag_portal_comparison.py or 09_check_geometry_ids.py. Each is tuned
    to the vocabulary of the file it reads; sharing one would silently change how
    all three match. See the note in analysis/national_cross_validation.py.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value).lower().strip().replace(" district", "")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text)).strip()


def names_match(first, second) -> bool:
    """True if two district names refer to the same district, allowing for drift."""
    normalized_first, normalized_second = norm_name(first), norm_name(second)
    # An empty name cannot match anything — treating "" == "" as a match would
    # collapse every unnamed unit into one.
    if not normalized_first or not normalized_second:
        return False
    return (normalized_first == normalized_second
            or SequenceMatcher(None, normalized_first,
                               normalized_second).ratio() >= FUZZY_THRESHOLD)


def unit_state_map(lineage) -> dict:
    """Build {unit_id: state name}, for reporting only.

    Three sources, in priority order: the baseline first because it is
    hand-authored and authoritative, then the lineage's parent and child coarse
    names as fallbacks. setdefault, not assignment, is what preserves that
    priority — the first writer of a key wins.
    """
    state_by_unit = {}
    baseline = lineage.baseline
    if baseline is not None and "coarse_name" in baseline.columns:
        state_by_unit.update(dict(zip(baseline["unit_id"].astype(str),
                                      baseline["coarse_name"])))
    relationships = lineage.relationship_table
    for parent_id, parent_state in zip(relationships.get("parent_id", []),
                                       relationships.get("parent_coarse_name", [])):
        state_by_unit.setdefault(str(parent_id), parent_state)
    for child_id, child_state in zip(relationships.get("child_id", []),
                                     relationships.get("child_coarse_name", [])):
        state_by_unit.setdefault(str(child_id), child_state)
    return state_by_unit


def is_jk(state) -> bool:
    """True for Jammu & Kashmir or Ladakh, whose inclusion is a stated choice."""
    return bool(state) and bool(re.search(r"jammu|kashmir|ladakh", str(state), re.I))


def check_unique_ids(modern: pd.DataFrame, allow: bool) -> None:
    """Assert one shapefile feature per unit_id, or stop.

    The original silently aggregated here — `groupby('unit_id').sum()`, commented
    "in case of duplicate ids". That line was defensive programming which
    CONCEALED the condition it defended against, and the concealment is what let a
    3.89% inflation reach a published number. Hence a hard failure by default.
    """
    features_per_id = modern.groupby("unit_id").size()
    colliding = features_per_id[features_per_id > 1]
    if colliding.empty:
        return

    # Name the offending ids and their features — a bare count would not be enough
    # to tell a homonym from a vintage artefact.
    detail = [f"    {unit_id}  {n} features: "
              f"{list(modern.loc[modern.unit_id == unit_id, 'name'])}"
              for unit_id, n in colliding.items()]
    message = (f"{len(colliding)} unit_id(s) are shared by {int(colliding.sum())} "
               f"features. Area cannot be attributed unambiguously.\n"
               + "\n".join(detail) +
               "\n  Causes are known: see stablebound issues #4 (homonyms) and #5 "
               "(lineage gaps), plus the 2023/24 shapefile vintage carrying districts "
               "abolished by 2025.\n"
               "  Re-run with --allow-duplicate-ids for a PROVISIONAL number.")
    if not allow:
        raise SystemExit("REFUSING TO COMPUTE: " + message)
    print("  WARNING — PROVISIONAL RESULT: " + message)


def classify(root: Path, layout: str, shapefile: Path, base_year: int,
             modern_year: int, allow_dups: bool) -> pd.DataFrame:
    """Put every modern district into one of the four classes. One row per district."""
    modern = gpd.read_file(shapefile)
    # A shapefile without a declared CRS is assumed to be lat/lon, which is the
    # near-universal default; without this the reprojection below would fail.
    if modern.crs is None:
        modern = modern.set_crs("EPSG:4326")
    modern["unit_id"] = modern["unit_id"].astype(str)
    # "None" as a STRING, not just null — the id column arrives from a GeoJSON
    # where a missing value was serialised as text.
    modern = modern[modern.unit_id.notna() & (modern.unit_id != "None")]
    print(f"  shapefile: {len(modern)} features with a unit_id")
    check_unique_ids(modern, allow_dups)

    # Reproject to metres before measuring. This is the only place area is
    # computed, so an error here scales every number the stage reports.
    modern["area_km2"] = modern.to_crs(AREA_CRS).geometry.area / 1e6
    area_by_id = modern.groupby("unit_id")["area_km2"].sum().to_dict()
    shapefile_name = dict(zip(modern["unit_id"], modern.get("name", modern["unit_id"])))

    lineage = Lineage("IN")
    graph = lineage.lineage
    state_by_unit = unit_state_map(lineage)
    modern_ids = set(modern["unit_id"])
    # Units the lineage might not mention on its own: everything in the shapefile,
    # plus everything in the baseline. Without these, a district that never
    # participated in an event would vanish from the grouping.
    known_units = modern_ids | (set(lineage.baseline["unit_id"].astype(str))
                                if lineage.baseline is not None else set())

    # `remap` says which stable group each unit belongs to; `base_snapshot` says
    # which units existed at the base year. Classification is a question about how
    # those two relate.
    remap = build_stable_groups(graph, base_year, additional_units=known_units)
    base_snapshot = build_snapshot(graph, base_year, additional_units=known_units)
    print(f"  {base_year} snapshot: {len(base_snapshot)} units; "
          f"remap covers {len(remap)} ids")

    # Invert remap into {stable group: [member units]}.
    members_by_group = defaultdict(list)
    for unit_id, group_id in remap.items():
        members_by_group[group_id].append(unit_id)

    # _name_of_unit_in_year walks the event list on every call, and the loop below
    # asks for the same (unit, year) repeatedly. Memoising turns a quadratic-ish
    # scan into a linear one.
    name_cache: dict[tuple[str, int], str | None] = {}

    def name_in_year(unit_id, year):
        if (unit_id, year) not in name_cache:
            name_cache[(unit_id, year)] = _name_of_unit_in_year(graph, unit_id, year)
        return name_cache[(unit_id, year)]

    def modern_name(unit_id):
        """Best available present-day name: lineage, then shapefile, then the id."""
        return name_in_year(unit_id, modern_year) or shapefile_name.get(unit_id) or unit_id

    records = []
    # One record per unit_id, never per feature — see check_unique_ids.
    for unit_id in modern["unit_id"].drop_duplicates():
        group_id = remap.get(unit_id)
        group_members = members_by_group.get(group_id, [unit_id])
        # Restrict to members that still exist today, and to those that existed at
        # the base year. The relationship between these two lists is the classifier.
        present_members = [m for m in group_members if m in modern_ids]
        base_year_ancestors = [m for m in group_members if m in base_snapshot]
        ancestor_names = [n for n in (name_in_year(a, base_year)
                                      for a in base_year_ancestors) if n]

        if len(present_members) <= 1:
            # Nothing split: this district is alone in its group. It is matched if
            # it had a base-year ancestor, and unmatchable if it did not.
            classification = MATCHED if base_year_ancestors else UNMATCH
        else:
            # The group did split. Which of today's districts kept an ancestor name?
            name_keepers = [m for m in present_members
                            if any(names_match(modern_name(m), ancestor_name)
                                   for ancestor_name in ancestor_names)]
            if not base_year_ancestors:
                classification = UNMATCH
            elif unit_id in name_keepers:
                # Keeps the name, so a name-match will attach the full base-year
                # statistic to what is now only part of the original territory.
                classification = INFLATED
            elif name_keepers:
                # A sibling kept the name; this one did not, so nothing attaches.
                classification = MISATTR
            else:
                # Nobody kept the parent's name, so the whole group is unreachable
                # by name matching.
                classification = UNMATCH

        # The ratio of own area to the group's present-day area says how much of
        # the original parent this district represents — the severity of the
        # inflation, for an `inflated` unit.
        #
        # sorted() IS LOAD-BEARING. present_members' order derives from the
        # iteration order of the dict build_stable_groups returns, and a dict's
        # iteration order is not part of a mapping's contract — it varies per
        # process with Python's string-hash randomisation. Float addition is not
        # associative, so an unsorted sum moved this ratio by ~1e-16 and made
        # classification.csv differ on every run. See the note at the top.
        group_area = float(sum(area_by_id.get(m, 0.0) for m in sorted(present_members)))
        own_area = float(area_by_id.get(unit_id, 0.0))
        records.append({
            "unit_id": unit_id, "name": modern_name(unit_id),
            "state": state_by_unit.get(unit_id),
            "stable_id": group_id, "group_size": len(present_members),
            "parent_name_base": "; ".join(sorted(set(ancestor_names))),
            "class": classification, "area_km2": own_area,
            "area_ratio_to_base_parent": (own_area / group_area
                                          if group_area > 0 else np.nan),
        })
    return pd.DataFrame(records)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root")
    parser.add_argument("--shapefile", default=None)
    parser.add_argument("--out-dir", default="out/08_misattribution")
    parser.add_argument("--manifest", default="out/manifest.json")
    parser.add_argument("--base-year", type=int, default=1997)
    parser.add_argument("--modern-year", type=int, default=2024)
    parser.add_argument("--exclude-jk", action="store_true",
                        help="drop Jammu & Kashmir and Ladakh. The original did this "
                             "silently and unmotivated; kept only so the choice is "
                             "visible, not so two numbers get reported.")
    parser.add_argument("--allow-duplicate-ids", action="store_true",
                        help="proceed despite id collisions, deduplicated. PROVISIONAL.")
    args = parser.parse_args()
    reset_stage(args.manifest, "08_misattribution")

    root, layout = resolve_root(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shapefile = (Path(args.shapefile) if args.shapefile
                 else path_for("modern_shapefile", root, layout))
    print(f"data root: {root}  (layout: {layout})")

    classified = classify(root, layout, shapefile, args.base_year, args.modern_year,
                          args.allow_duplicate_ids)

    # Apply the J&K choice only to the REPORTED totals; the CSV keeps every row, so
    # a reader can recompute either way.
    reported = (classified[~classified["state"].apply(is_jk)] if args.exclude_jk
                else classified)
    total_area = reported["area_km2"].sum()
    area_by_class = reported.groupby("class")["area_km2"].sum()
    misattributed_area = float(area_by_class.get(MISATTR, 0.0))
    unmatchable_area = float(area_by_class.get(UNMATCH, 0.0))

    scope = "excluding J&K/Ladakh" if args.exclude_jk else "all of India"
    print(f"\n=== Misattribution, base {args.base_year}, {scope} ===")
    for class_name in (MATCHED, INFLATED, MISATTR, UNMATCH):
        class_area = float(area_by_class.get(class_name, 0.0))
        print(f"  {class_name:<14} {class_area:>11,.0f} km2  "
              f"({class_area/total_area*100:5.1f}%)  "
              f"n={int((reported['class'] == class_name).sum())}")
    print(f"  total analysed {total_area:>11,.0f} km2")

    # The headline sums the two classes a name-match gets WRONG. `inflated` is
    # excluded because such a district is still found by name — its statistic is
    # attached to the wrong footprint, which is a different (also real) problem.
    print(f"\n  HEADLINE: "
          f"{(misattributed_area+unmatchable_area)/total_area*100:.1f}% of India's area is "
          f"misattributed or unmatched by name-only matching at {args.base_year}")
    print(f"            ({misattributed_area/total_area*100:.1f}% misattributed + "
          f"{unmatchable_area/total_area*100:.1f}% unmatched)")
    if args.allow_duplicate_ids:
        print("\n  PROVISIONAL — computed with unresolved id collisions "
              "(stablebound issues #4, #5). Not for publication.")

    classification_path = out_dir / "classification.csv"
    classified.sort_values(["class", "state", "name"]).to_csv(classification_path,
                                                              index=False)
    record(classification_path, args.manifest, stage="08_misattribution")

    # The JSON carries the flags alongside the numbers, so a stored result can
    # never be read without knowing whether it was provisional or excluded J&K.
    numbers_path = out_dir / "numbers.json"
    numbers_path.write_text(json.dumps({
        "base_year": args.base_year, "exclude_jk": args.exclude_jk,
        "provisional": bool(args.allow_duplicate_ids),
        "total_area_km2": round(total_area, 1),
        "class_area_km2": {c: round(float(area_by_class.get(c, 0.0)), 1)
                           for c in (MATCHED, INFLATED, MISATTR, UNMATCH)},
        "pct_misattributed": round(misattributed_area / total_area * 100, 2),
        "pct_unmatched": round(unmatchable_area / total_area * 100, 2),
        "pct_headline": round((misattributed_area + unmatchable_area) / total_area * 100, 2),
    }, indent=2) + "\n")
    record(numbers_path, args.manifest, stage="08_misattribution")
    print(f"\nwrote {classification_path}\nwrote {numbers_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
