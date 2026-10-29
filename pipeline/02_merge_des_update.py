"""Stage 02 — add the recent years (2021-24) to the historical statistics.

WHAT THIS STAGE IS FOR
----------------------
The historical DES crop tables that stage 01 parses stop partway through. The
most recent years arrive separately, as a single Excel workbook covering
agricultural years 2021-22 through 2023-24. This stage joins the two into one
continuous record, without double-counting the years they overlap, and then puts
every row onto this dataset's published year convention.

THE YEAR PROBLEM, WHICH IS EASY TO GET WRONG
--------------------------------------------
An Indian agricultural year runs July to June and is written "2012-13". A crop
can be labelled by the year the season STARTED or the year it was HARVESTED, and
for two of the six seasons those differ:

    Kharif, Autumn, Winter    sown and harvested inside the same calendar year
    Rabi, Summer (Zaid)       sown in year Y, harvested in year Y+1

This dataset publishes the HARVEST year, because that is when the crop existed as
a crop. Stage 01 already applies that rule; the workbook reports the start year.

So the order is: put both sides in agricultural-year space, join, then convert
once at the end.

    1. realign stage 01's rows back to the agricultural start year (in memory)
    2. transform the workbook, which is already in start-year terms
    3. join and de-duplicate
    4. re-apply the harvest-year rule to the whole combined record

Step 4 recomputes from `Source Year` (the "2012-13" string), which no step
modifies. That makes it idempotent — running it again on already-corrected rows
gives the same answer, so a re-run cannot double-shift a year.

INPUTS
------
  --stats   stage 01's output (the parsed historical tables)
  --des     the DES 2021-24 workbook (.xlsx)

OUTPUTS
-------
  out/02_crop_stats_merged.csv   the combined record
  out/02_diagnostics/            what the join changed or discarded

    python pipeline/02_merge_des_update.py --compare
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import record, require, reset_stage, resolve_root, reference_for  # noqa: E402
from _combine import combine_datasets, write_diagnostics  # noqa: E402
from _des_workbook import transform_des_to_agstats  # noqa: E402
from _window import RELEASE_END  # noqa: E402

#: The six season labels the harvest-year rule knows how to place. Anything else
#: (a blank, a typo, an aggregate) is left with whatever year the source gave it
#: and reported as a warning rather than guessed at.
KNOWN_SEASONS = ["Kharif", "Autumn", "Winter", "Rabi", "Summer", "Whole Year"]

#: Columns that together identify one observation, used for the --compare diff.
OBSERVATION_KEY = ["Admin 1", "Admin 2", "Year", "Source crop", "Season"]


def to_agricultural_start_year(stage01: pd.DataFrame) -> pd.DataFrame:
    """Put `Year` back to the agricultural START year, for the join.

    Step 1 of the sequence in the module docstring. Both sides of the join must
    use the same convention, and it has to be the start year — see the note there
    about Rabi/Winter having different harvest offsets.

    Returns a copy; the caller's frame is untouched.
    """
    stage01 = stage01.copy()

    # No `Source Year` means there is nothing to derive the start year FROM, so
    # leave the frame alone rather than guessing.
    if "Source Year" not in stage01.columns:
        return stage01

    # `Source Year` looks like "2012-13"; its first four characters are the
    # agricultural start year. Deriving it from the STRING rather than by
    # subtracting an offset means this does not need to know which seasons shift.
    start_year = pd.to_numeric(stage01["Source Year"].astype(str).str.slice(0, 4),
                               errors="coerce")
    n_realigned = int((pd.to_numeric(stage01["Year"], errors="coerce") != start_year).sum())

    # Plain int64, not the nullable Int64: this frame is about to be concatenated
    # with the workbook's int64 Year, and mixing the two changes how the combined
    # column is written to CSV. Any unparseable Source Year would raise here
    # rather than pass silently as <NA>, which is the behaviour we want.
    stage01["Year"] = start_year.astype("int64")

    print(f"  realigned {n_realigned:,} rows to the agricultural start year "
          f"so both sides of the join share one convention")
    return stage01


def apply_harvest_year_rule(combined: pd.DataFrame) -> pd.DataFrame:
    """Step 4: re-derive Year and the season window for every row.

    Everything is computed from `Source Year`, which nothing else modifies.
    """
    if "Source Year" not in combined.columns:
        print("  WARNING no 'Source Year' column; cannot verify the harvest-year rule")
        return combined

    combined = combined.copy()

    # `_des_workbook.format_output` does not carry `Source Year` through, so the
    # workbook's rows arrive without it. Their `Year` IS the agricultural start
    # year at this point, which is exactly what is needed to rebuild the label.
    # Filling it in first makes the frame uniform and keeps this idempotent.
    needs_source_year = (combined["Source Year"].isna()
                         & pd.to_numeric(combined["Year"], errors="coerce").notna())
    if needs_source_year.any():
        start_year = pd.to_numeric(combined.loc[needs_source_year, "Year"],
                                   errors="coerce").astype(int)
        # "2012" + "-" + "13". The % 100 handles the century roll and the format
        # string keeps the leading zero for a year like 2000-01.
        combined.loc[needs_source_year, "Source Year"] = (
            start_year.astype(str) + "-" + ((start_year + 1) % 100).map("{:02d}".format))
        print(f"  reconstructed Source Year for {int(needs_source_year.sum()):,} "
              "workbook rows")

    # One definition of the season-to-date rule, shared with stage 01, so the two
    # cannot drift apart. This is the function that encodes the Y / Y+1 offsets
    # and the reasoning for keeping Winter at Y.
    from _standardize import get_period_dates

    season_inputs = pd.DataFrame({
        "Year": pd.to_numeric(combined["Source Year"].astype(str).str.slice(0, 4),
                              errors="coerce"),
        "Season": combined["Season"].astype(str).str.strip().str.title(),
    })

    # Only rows with both a parseable year and a recognised season can be placed.
    # The rest keep the source's value and are counted in the warning below —
    # guessing at them would be inventing data.
    is_placeable = (season_inputs["Year"].notna()
                    & season_inputs["Season"].isin(KNOWN_SEASONS))
    period_dates = season_inputs[is_placeable].apply(get_period_dates, axis=1)

    # Captured before overwriting, so the console can report how many rows
    # actually moved — the expected answer is "the Rabi and Summer rows", and a
    # wildly different count means something upstream is wrong.
    year_before = pd.to_numeric(combined.loc[is_placeable, "Year"], errors="coerce")

    combined.loc[is_placeable, "Start Period"] = period_dates["Start Period"]
    combined.loc[is_placeable, "End Period"] = period_dates["End Period"]
    # .values to assign positionally: period_dates carries the filtered frame's
    # index, and aligning on it here would be a no-op for the rows being set.
    combined.loc[is_placeable, "Year"] = period_dates["Harvest Year"].values

    n_moved = int((year_before.values != period_dates["Harvest Year"].values).sum())
    print(f"  harvest-year rule applied to {int(is_placeable.sum()):,} rows; "
          f"{n_moved:,} moved by a year (Rabi and Summer)")

    if (~is_placeable).any():
        print(f"  WARNING {int((~is_placeable).sum()):,} rows had no usable "
              "Source Year/Season and keep whatever the source gave them")
    return combined


def compare(new_path: Path, reference: Path) -> None:
    """Compare this run's merged statistics with the published copy.

    The reference is the deposit's intermediates/02_crop_stats_merged.csv, which
    package_deposit.py writes from this stage's output with harvest years after
    RELEASE_END removed. The new output is filtered the same way first, so with no
    change to the code or the inputs every count printed here is zero. After a
    change the counts say what moved: keys only on one side are observations
    added or removed, value differences are observations whose planted area
    changed, and the season table shows which seasons were affected. Accept a
    change with `make reference-capture`.

    This is also where stage 01's changes show up: this stage's output contains
    everything stage 01 produces plus the 2021-24 workbook, and it is the earliest
    stage the deposit publishes.

    History (2026-09-02): against the authors' earlier file
    ag_stats_final_021326.csv, stage 01 differed on 98,097 of 346,616 shared area
    values, all of them Rabi or Summer, because Year became the harvest year on
    2026-08-27. Kharif, Autumn, Winter and Whole Year matched exactly (242,297 keys).
    """
    if not reference.exists():
        print(f"  no reference at {reference}  (build it: make reference-capture)")
        return

    produced = pd.read_csv(new_path, low_memory=False)
    canonical = pd.read_csv(reference, low_memory=False)
    # The same filter package_deposit.py applies when it copies this file.
    produced = produced[pd.to_numeric(produced["Year"], errors="coerce") <= RELEASE_END]
    print(f"  reference: {reference.name}  ({len(canonical):,} rows)   "
          f"new, years <= {RELEASE_END}: {len(produced):,} rows")

    if any(column not in produced.columns or column not in canonical.columns
           for column in OBSERVATION_KEY):
        print(f"  cannot align; new cols {list(produced.columns)[:6]}")
        return

    # astype(str) so an int/float difference in Year does not read as a real
    # difference on every row; drop_duplicates so the merge cannot fan out.
    produced_keys = produced[OBSERVATION_KEY].astype(str).drop_duplicates()
    canonical_keys = canonical[OBSERVATION_KEY].astype(str).drop_duplicates()
    joined = produced_keys.merge(canonical_keys, on=OBSERVATION_KEY,
                                 how="outer", indicator=True)
    print(f"  keys only in new: {int((joined['_merge']=='left_only').sum()):,}   "
          f"only in reference: {int((joined['_merge']=='right_only').sum()):,}")
    # Reported separately because a shifted window is a different failure from a
    # changed row set, and the key diff alone cannot distinguish them.
    print(f"  year coverage new: {produced['Year'].min()}-{produced['Year'].max()}   "
          f"reference: {canonical['Year'].min()}-{canonical['Year'].max()}")

    # Planted area is populated for nearly every row, so a difference here is a
    # real difference rather than two missing values. round(2): hectares parsed
    # from text, and a difference in the third decimal is float representation.
    value = "Area Planted: ha"
    key_types = {column: str for column in OBSERVATION_KEY}
    new_values = produced[OBSERVATION_KEY + [value]].astype(key_types).drop_duplicates(OBSERVATION_KEY)
    ref_values = canonical[OBSERVATION_KEY + [value]].astype(key_types).drop_duplicates(OBSERVATION_KEY)
    shared = new_values.merge(ref_values, on=OBSERVATION_KEY, suffixes=("_new", "_ref"))
    differing = shared[~pd.to_numeric(shared[f"{value}_new"], errors="coerce").round(2).eq(
        pd.to_numeric(shared[f"{value}_ref"], errors="coerce").round(2))]
    print(f"  '{value}' differences on shared keys: {len(differing):,} of {len(shared):,}")

    # By season. A change to the season rules should show up confined to the
    # seasons it touched; differences in every season point at something else.
    by_season = pd.DataFrame({
        "shared keys": shared["Season"].value_counts(),
        "value differences": differing["Season"].value_counts(),
        "only in new": joined.loc[joined["_merge"] == "left_only", "Season"].value_counts(),
        "only in reference": joined.loc[joined["_merge"] == "right_only", "Season"].value_counts(),
    }).fillna(0).astype(int)
    if by_season.drop(columns="shared keys").to_numpy().any():
        print("  by season:")
        print(by_season.to_string())
    else:
        print("  by season: no differences in any season")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root")
    parser.add_argument("--stats", default="out/01_crop_stats_parsed.csv",
                        help="stage 01 output")
    parser.add_argument("--des", default=None, help="DES 2021-24 workbook")
    parser.add_argument("--out-dir", default="out")
    parser.add_argument("--manifest", default="out/manifest.json")
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()

    # Drop this stage's previous manifest entries before writing new ones,
    # so an output we stop producing cannot linger as a stale entry.
    reset_stage(args.manifest, "02_merge_des_update")

    root, layout = resolve_root(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"data root: {root}  (layout: {layout})")

    # Check both inputs before doing any work. Stage 01's output is ours, so its
    # error names the command to run; the workbook is source data, so its error
    # names the flag to point somewhere else.
    stage01_path = Path(args.stats)
    if not stage01_path.exists():
        raise SystemExit(f"stage 01 output not found: {stage01_path}\n"
                         "  run: python pipeline/01_parse_raw_tables.py")

    # Resolved through _paths, not hardcoded, so this works under BOTH the working
    # tree and the Zenodo deposit layout. That is the whole point of the stage
    # being self-contained — see the docstring.
    if args.des:
        workbook_path = Path(args.des)
        if not workbook_path.exists():
            raise SystemExit(f"--des not found: {workbook_path}")
    else:
        workbook_path = require("des_workbook", root, layout,
                                what="the DES 2021-24 workbook")

    # --- step 1: both sides into agricultural-year space ---------------------
    print(f"loading\n  historical: {stage01_path}\n  workbook:   {workbook_path.name}")
    historical = pd.read_csv(stage01_path, low_memory=False)
    historical = to_agricultural_start_year(historical)

    # --- step 2: read the workbook into this dataset's schema ----------------
    workbook = transform_des_to_agstats(workbook_path)
    print(f"  workbook: {len(workbook):,} rows after transform")

    # --- step 3: join and de-duplicate ---------------------------------------
    print("combining...")
    combined, tracker = combine_datasets(historical, workbook)
    for label, value in tracker.summary.items():
        print(f"    {label}: {value:,}" if isinstance(value, int)
              else f"    {label}: {value}")

    # --- step 4: onto the published harvest-year convention ------------------
    combined = apply_harvest_year_rule(combined)

    combined_path = out_dir / "02_crop_stats_merged.csv"
    combined.to_csv(combined_path, index=False)
    record(combined_path, args.manifest, stage="02_merge_des_update")

    diagnostics_dir = out_dir / "02_diagnostics"
    n_diagnostics = write_diagnostics(tracker, diagnostics_dir)
    print(f"wrote {combined_path}  "
          f"(+{n_diagnostics} diagnostics in {diagnostics_dir.name}/)")

    if args.compare:
        print("\ncomparing against the published copy:")
        compare(combined_path, reference_for("02", root, layout))
    return 0


if __name__ == "__main__":
    sys.exit(main())
