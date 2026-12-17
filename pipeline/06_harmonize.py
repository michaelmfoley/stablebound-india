"""Stage 06 — build stable boundaries and aggregate the statistics onto them.

WHAT A STABLE BOUNDARY IS, AND WHY THE DATASET NEEDS ONE
--------------------------------------------------------
If a district splits in 2001, then "Bilaspur, 1999" and "Bilaspur, 2003" describe
different areas of land. Plotting a time series for Bilaspur across that date
shows a drop in area that is purely administrative — nothing happened in the
fields. 

A stable boundary fixes this by choosing units that do not change. Take every
district that interacts through a split or a merge over the study period and
dissolve them together into one group. The group's outline is stable even though
its members' outlines are not.

The analogy is coarsening a mesh. You give up spatial resolution — a stable group
can be several districts — and in exchange every cell means the same thing in
every year, so a change in the numbers is a change in the world.

The trade-off is set by the BASE YEAR. Boundaries are stable forward from it, so
a later base year gives a finer mesh over a shorter usable record. See
`_window.py`, which holds that constant and explains the current choice.

WHAT THIS STAGE ACTUALLY DOES
-----------------------------
The stablebound package does the work; this stage supplies it with stage 05's
outputs instead of one checkout's `_prepared/` directory, and writes somewhere the
rest of this repo can find. Two steps:

    build_boundaries()   work out the stable groups from the lineage
    aggregate_stats()    sum each district's crop statistics onto its group

`reconcile_mode="off"` is a deliberate inherited choice, not a default. This is a
feature that is still in active development, so it is recommended to leave the setting
as-is until the package's API stabilizes.

YIELD (since stablebound v0.1.4)
--------------------------------
Every crop's yield is declared as an intensive `<crop>_yield_mt_ha =
<crop>_production_mt / <crop>_area_ha`. The package computes it per stable polygon,
year and season from ONLY the districts that reported both production and area in
that cell, so a district that reported one without the other cannot bias the ratio;
the yield row's `constituent_ids` names exactly the districts used.

THE RELEASE WINDOW
------------------
The statistics are trimmed to `RELEASE_START..RELEASE_END` (1998-2022 since 2026-12-17;
see `_window.py`) before aggregation, and the boundary loop runs over the same years,
so nothing from 1997 or 2023-24 reaches the product. Stage 05's long form keeps those
years internally for the fingerprint's 2023 guards, and writes them, flagged, to
`crop_stats_partial_years.csv`.

INPUTS   out/05_model_inputs/{lineage,baseline,name_changes,crop_stats_long}.csv
         plus the modern shapefile (see the licensing note in main())
OUTPUTS  out/06_stabilized/ — stats_aggregated.csv (the package's long form), the
         completeness report, remap.json, and one stable_<year>.geojson per base
         year in the release window. Stage 06b turns stats_aggregated.csv into the
         user-facing crop_stats_stabilized.csv.

    python pipeline/06_harmonize.py
    python pipeline/06_harmonize.py --compare      # diff vs the published copy
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import path_for, ensure_proj, record, reset_stage, resolve_root, reference_for  # noqa: E402
from _window import BASE_YEAR, RELEASE_END  # noqa: E402

# Must run before the geopandas import chain below. pyproj resolves its coordinate
# database at import time, and the shell exports a bad PROJ_DATA from base conda;
# calling this afterwards is too late to help.
ensure_proj()

from stablebound import Lineage, StableBoundary  # noqa: E402
from stablebound.lineage import TERRITORIAL_EVENT_TYPES  # noqa: E402
from _lineage import india_facts  # noqa: E402

#: Stage 05 outputs this stage cannot run without. Checked together, before any
#: expensive work, so a missing file fails in a second rather than after minutes.
REQUIRED_STAGE05_FILES = ("lineage.csv", "baseline.csv", "name_changes.csv",
                          "crop_stats_long.csv")

#: Outputs to checksum into the manifest. `crop_stats_stabilized.csv` is no longer
#: an alias written here: stage 06b derives it from stats_aggregated.csv, so the
#: former hardlink workaround for stablebound#3 (hardcoded output filenames) is
#: retired — the package file keeps its name and the release file is a real,
#: differently-shaped product.
OUTPUTS_TO_RECORD = ("stats_aggregated.csv", "completeness_report.csv", "remap.json")

#: A stale alias from a pre-2026-09-04 run would be a hardlink to the package
#: file and would look current. Remove it so 06b's real file is the only one.
STALE_ALIAS = "crop_stats_stabilized.csv"


def trim_to_release_window(prepared_dir: Path, out_dir: Path,
                           base_year: int, last_year: int) -> Path:
    """Keep statistics in [base_year, last_year] and return the path to use.

    Two reasons a row leaves. A stable boundary is only valid forward from its
    base year — the package enforces this, and `validate_stats` rejects any row
    with year < base_year. And the release ends at `RELEASE_END`: the harvest
    years after it are three-season, partial-crop rows from a later workbook
    that the paper excludes (see `_window.py`), so they are dropped here rather
    than shipped.

    Returns the original path when nothing needed trimming, so a run with the
    default window on a windowed input writes no extra file.
    """
    stats_path = prepared_dir / "crop_stats_long.csv"
    long_stats = pd.read_csv(stats_path)
    data_last_year = int(long_stats["year"].max())

    # Catch the nonsensical case explicitly. Without this the trim below would
    # silently produce an empty frame and the failure would surface much later,
    # somewhere far less informative.
    if base_year > data_last_year:
        raise SystemExit(
            f"base year {base_year} is later than the last year of statistics "
            f"({data_last_year}).\n  A stable boundary is only valid forward from its "
            f"base year, so nothing would remain to aggregate.\n"
            f"  Pick a base year <= {data_last_year}.")

    before = long_stats["year"] < base_year
    after = long_stats["year"] > last_year
    if not before.any() and not after.any():
        return stats_path

    trimmed_path = out_dir / "crop_stats_long_release_window.csv"
    long_stats[~before & ~after].to_csv(trimmed_path, index=False)
    if before.any():
        print(f"  trimmed {int(before.sum()):,} rows before base year {base_year}; "
              "a stable boundary does not apply to them")
    if after.any():
        print(f"  trimmed {int(after.sum()):,} rows after {last_year} "
              f"({last_year + 1}-{data_last_year}); outside the release window")
    return trimmed_path


def declare_intensives(stats_path: Path) -> dict[str, tuple[str, str]]:
    """One yield per crop, from the crops present in the long form.

    Built from the data rather than a crop list so a crop added upstream gets a
    yield without anyone remembering to register it. A crop that has area rows
    but no production rows (or the reverse) is declared too; the package simply
    emits no yield row where no district reported both.
    """
    variables = set(pd.read_csv(stats_path, usecols=["variable"])["variable"].unique())
    crops = sorted({v[: -len("_area_ha")] for v in variables if v.endswith("_area_ha")}
                   | {v[: -len("_production_mt")] for v in variables
                      if v.endswith("_production_mt")})
    return {f"{crop}_yield_mt_ha": (f"{crop}_production_mt", f"{crop}_area_ha")
            for crop in crops}


def compare(out_dir: Path, reference: Path) -> None:
    """Compare this run's aggregated statistics with the published copy.

    The reference is the deposit's products/crop_stats_stabilized.csv, the released
    long file. It carries the same rows as this stage's stats_aggregated.csv, with the
    package's `variable` kept so the two join on (stable_id, year, season, variable).
    Until 2026-12-16 the reference was the deposit's stats_aggregated.csv, which no
    longer ships: the release has one authoritative long file. With no change, every
    count is zero; a nonzero count names the stable groups whose cells changed. Accept
    a change with `make reference-capture`.
    """
    print("\ncomparing aggregated stats against the reference:")
    if not reference.exists():
        print(f"  no reference at {reference}")
        return

    produced = pd.read_csv(out_dir / "stats_aggregated.csv")
    canonical = pd.read_csv(reference, usecols=lambda c: c in (
        "stable_id", "year", "season", "variable", "value", "late_reporting"), low_memory=False)
    print(f"  reference {len(canonical):,} rows   new {len(produced):,} rows")

    # `late_reporting` must be part of the key. Those rows carry stable_id equal to
    # their unit_id, so a group has two rows per (stable_id, year, season,
    # variable); leaving it out produced a 2x2 cross join that read as 324 phantom
    # value differences.
    key_columns = [c for c in ("stable_id", "year", "season", "variable", "late_reporting")
                   if c in produced.columns and c in canonical.columns]
    joined = produced.merge(canonical, on=key_columns, how="outer",
                            suffixes=("_new", "_ref"), indicator=True)
    print(f"  keys only in new: {int((joined['_merge']=='left_only').sum()):,}   "
          f"only in reference: {int((joined['_merge']=='right_only').sum()):,}")

    in_both = joined[joined["_merge"] == "both"]
    if "value_new" not in in_both.columns:
        return

    # round(6) before comparing: these are sums of floats, and the last decimal
    # place moves with summation order without meaning anything.
    differing = in_both[~in_both["value_new"].round(6).eq(in_both["value_ref"].round(6))]
    print(f"  value differences on shared keys: {len(differing):,}")
    if len(differing):
        # Group by stable_id so a single group whose membership changed reads as
        # one line rather than thousands of separate cell differences.
        print("  top stable_ids by changed cells:")
        for stable_id, n_cells in differing["stable_id"].value_counts().head(8).items():
            print(f"    {stable_id}  {n_cells:,}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root")
    parser.add_argument("--prepared", default="out/05_model_inputs",
                        help="stage 05 output")
    parser.add_argument("--out-dir", default="out/06_stabilized")
    parser.add_argument("--manifest", default="out/manifest.json")
    parser.add_argument("--shapefile", default=None,
                        help="ID-attached modern shapefile (GeoJSON). Defaults to the "
                             "existing prepared one in the stablebound checkout.")
    parser.add_argument("--base-year", type=int, default=BASE_YEAR)
    parser.add_argument("--max-year", type=int, default=RELEASE_END,
                        help="last harvest year to aggregate and last base year to "
                             "build a boundary for (default: the release window's end)")
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()

    # Drop this stage's previous manifest entries before writing new ones,
    # so an output we stop producing cannot linger as a stale checksum.
    reset_stage(args.manifest, "06_harmonize")

    root, layout = resolve_root(args.data_root)
    prepared_dir = Path(args.prepared)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"data root: {root}  (layout: {layout})")

    for filename in REQUIRED_STAGE05_FILES:
        if not (prepared_dir / filename).exists():
            raise SystemExit(
                f"missing {prepared_dir/filename}\n"
                "  run stage 05 first: python pipeline/05_prepare_model_inputs.py")

    # The modern shapefile is Geolocet-derived. Licensing to redistribute a modified version was
    # granted via private communication with Geolocet, so the modified version is shipped as
    # intermediates/India_modern_with_ids.geojson — see package_deposit.py, where
    # it is a required item.
    #
    # Under the working-tree layout it still resolves to the stablebound
    # checkout's prepared copy (_paths._CROPS), which is a sibling-checkout
    # dependency for us but NOT for anyone using the deposit. Moving that copy
    # into the Crops data tree would remove the last such dependency from the
    # working tree; it is not needed for reproduction.
    shapefile_path = (Path(args.shapefile) if args.shapefile
                      else path_for("modern_shapefile", root, layout))
    if not shapefile_path.exists():
        raise SystemExit(f"modern shapefile not found: {shapefile_path}\n"
                         "  pass --shapefile; see README.md (Data) for the boundary file's terms")

    # The Lineage is the family tree of districts: which unit became which, when.
    # It is assembled from stage 05's outputs rather than the package's bundled
    # copies, so this pipeline's corrections are the ones actually used.
    print("building lineage from stage 05 outputs...")
    # No max_year here: the lineage keeps its full coverage (through 2025) so the
    # 2024-vintage shapefile is dated and validated at its own year. The release
    # window is applied to the PRODUCT below, via StableBoundary(max_year=...).
    # Capping the lineage instead made attach_shapefile check a 2024 map against
    # 2022 and report 81 not-yet-in-force ids and 41 missing polygons, none real.
    # India's facts (district level, state lineage, 1991-2025, name rules) come
    # from the master's stablebound.json, since these files carry none of them.
    def load_lineage(relationship_table: Path) -> Lineage:
        return Lineage(
            "IN",
            relationship_table_path=relationship_table,
            baseline_path=prepared_dir / "baseline.csv",
            name_change_log_path=prepared_dir / "name_changes.csv",
            **india_facts(root, layout),
        )

    # Attaching geometry lets the boundary builder dissolve polygons, not just ids. The full
    # lineage is attached first: it dates the map and checks it against the districts in
    # force that year.
    full_lineage = load_lineage(prepared_dir / "lineage.csv")
    full_lineage.attach_shapefile(shapefile_path)
    map_year = full_lineage.shapefile_year
    print(f"  shapefile: {shapefile_path.name}  (dated {map_year})")
    if map_year is None:
        raise SystemExit("could not date the modern shapefile; refusing to group without it")

    # --- Leave out boundary changes the map does not show (2026-12-15, Michael) ---
    # The map is the district set of its year Y, which already reflects every change dated
    # Y-1 or earlier. A change dated Y or later is not on the map, yet grouping traced it
    # and joined areas over it: the 2024 Bichom split (from East and West Kameng) merged
    # the two Kamengs into one stable area that the map draws as two districts. Grouping
    # therefore uses the lineage without territorial changes dated Y or later. The full
    # lineage is still the one shipped and the one the map was checked against above; for
    # years before Y the districts in force are identical either way.
    relationship_table = pd.read_csv(prepared_dir / "lineage.csv")
    after_map = (relationship_table["event_type"].isin(TERRITORIAL_EVENT_TYPES)
                 & (relationship_table["event_year"] >= map_year))
    print(f"  leaving out {int(after_map.sum())} territorial lineage rows dated {map_year} or "
          f"later (not on the map): "
          f"{sorted(set(relationship_table.loc[after_map, 'parent_name']))}")
    scratch = tempfile.TemporaryDirectory()
    trimmed_path = Path(scratch.name) / "lineage.csv"
    relationship_table[~after_map].to_csv(trimmed_path, index=False)
    lineage = load_lineage(trimmed_path)
    lineage.attach_shapefile(shapefile_path, validate=False)   # validated above, on the full lineage

    stable_boundary = StableBoundary(lineage, target_year=args.base_year,
                                     max_year=args.max_year, output_dir=out_dir)

    # Step 1: work out the stable groups. refresh=True forces a rebuild rather
    # than reading back a cached run, which is what makes the output reproducible
    # from the inputs rather than from whatever happens to be on disk.
    print(f"build_boundaries ({args.base_year}-{args.max_year})...")
    started_at = time.time()
    stable_boundary.build_boundaries(refresh=True)
    print(f"  done in {time.time() - started_at:.1f}s")
    print(f"  summary: {stable_boundary.summary()}")

    stats_path = trim_to_release_window(prepared_dir, out_dir, args.base_year, args.max_year)

    # Step 2: sum each district's statistics onto its stable group, and derive
    # one yield per crop from the districts that reported both inputs.
    intensive = declare_intensives(stats_path)
    print(f"aggregate_stats (reconcile_mode='off', {len(intensive)} yields declared)...")
    started_at = time.time()
    stable_boundary.aggregate_stats(stats=stats_path, intensive=intensive,
                                    reconcile_mode="off", refresh=True)
    print(f"  done in {time.time() - started_at:.1f}s")

    # Print the shape of the result. These numbers are the quickest way to see
    # that a run did what the last one did; tests/fingerprint.py pins the ones
    # that matter most (row count, stable id count, yield row count).
    aggregated = stable_boundary.get_stats()
    n_yield = int(aggregated["variable"].str.endswith("_yield_mt_ha").sum())
    print()
    print(f"  long-form rows: {len(aggregated):,}  (of which yield rows: {n_yield:,})")
    print(f"  variables:      {aggregated['variable'].nunique():,}")
    print(f"  stable ids:     {aggregated['stable_id'].nunique():,}")
    print(f"  years:          {int(aggregated['year'].min())}-{int(aggregated['year'].max())}")
    print(f"  late-reporting: {int(aggregated['late_reporting'].sum()):,} rows")

    # --- Refuse late-reporting rows (2026-12-16, Michael) ---
    # Why: a late row is a district reported outside the years the lineage says it existed,
    # filed under its own id outside any stable group. The 12-15 matcher fix removed all
    # 424; the release no longer has a column to mark one, so one appearing again must stop
    # the build rather than ship unmarked.
    late = aggregated[aggregated["late_reporting"].astype(str).str.lower().eq("true")]
    if len(late):
        raise SystemExit(
            f"{len(late):,} late-reporting rows (ids {sorted(late['stable_id'].unique())[:10]}); "
            "find why the matcher gave these districts an id outside its listed years "
            "(out/04_matching/match_log.csv) before building the release")

    # --- The completeness report without the columns the release dropped (2026-12-16) ---
    # Why: mean/min completeness summarise the per-row `completeness` share, which the
    # release no longer carries, and the late count is now always 0 (checked above).
    report_path = out_dir / "completeness_report.csv"
    report = pd.read_csv(report_path)
    report.drop(columns=[c for c in ("mean_completeness", "min_completeness", "n_late_reporting_rows")
                         if c in report.columns]).to_csv(report_path, index=False)

    stale_alias = out_dir / STALE_ALIAS
    if stale_alias.exists() and stale_alias.stat().st_ino == (out_dir / "stats_aggregated.csv").stat().st_ino:
        stale_alias.unlink()
        print(f"  removed the pre-06b hardlink alias {STALE_ALIAS}; run stage 06b to rebuild it")

    for filename in OUTPUTS_TO_RECORD:
        output_path = out_dir / filename
        if output_path.exists():
            record(output_path, args.manifest, stage="06_harmonize")

    if args.compare:
        compare(out_dir, reference_for("06", root, layout))
    scratch.cleanup()
    return 0


if __name__ == "__main__":
    sys.exit(main())
