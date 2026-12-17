"""Stage 02b — assign CPCv2 crop codes, and merge crops that turn out to be the same crop.

WHAT A CPCv2 CODE IS AND WHY EVERY ROW NEEDS ONE
-------------------------------------------------
CPCv2 is the UN Central Product Classification, in the variant FEWS NET adapted
for crop statistics. It gives each crop a stable identifier that does not depend
on what a particular source chose to call it — so `R01701AS` means the same thing
whether the table says "Beans" or "Peas & beans (Pulses)".

This stage fills in the `Crop` column with the CPCv2 code for every row. The crosswalk is a
CSV that maps the source's crop names to CPCv2 codes. It is maintained in the
`stablebound-india/lineage/cpcv2_crosswalk_IN.csv` file.

WHY IT ALSO MERGES CROPS — THE PART THAT CHANGES THE DATA
----------------------------------------------------------
The DES 2021-24 workbook renamed three crops. The combined record therefore
carries each of them under two names, the old one stopping at 2022 and the new
one starting at 2023:

    Arhar/Tur          1997-2022        Tur      2021-2023
    Moong(Green Gram)  1997-2022        Moong    2021-2023
    Masoor             1997-2022        Lentil   2022-2023

Anyone plotting "Arhar/Tur" sees a series that simply ends in 2022, with nothing
saying it continues under another name. The crosswalk resolves this BY
CONSTRUCTION — both names carry the same code — so merging on the code is a
principled identity rather than a hand-maintained rename list. (`combine_des_data.py`
declares the same three renames in `CROP_EXACT_RENAMES`, but uses them only to
delete duplicate rows, never to rename the survivors.)

Checked for unintended collapses: exactly three codes are shared by more than one
`Source crop`, and they are exactly those three pairs. `Peas & beans (Pulses)`
maps to `R01701AS` (Beans, Mixed), distinct from `Other Pulses` `R01709XA/XB` —
so the crosswalk keeps apart the pair that `CROP_AGGREGATES` conflates. `Other
Pulses` is the one season-dependent case, which is why the join is on
(Source crop, Season) with a fallback, not on name alone.

WHEN THE TWO SOURCES DISAGREE
------------------------------
When there are disagreements, we revert to the statistics from the original DES tables.
Every conflict is written to conflicts.csv rather than silently resolved. The published dataset
is 1997-2022 from the historical source, and mixing vintages mid-series would
itself look like a breakpoint. Recording the revisions leaves the choice open to
revisit.

TWO-VOCABULARY DUPLICATES (fixed upstream 2026-12-15)
-----------------------------------------------------
The collision key below cannot catch a workbook row that repeats a historical row
under a different crop name AND a different season (Angul ag2021: `Moong(Green Gram)`
Autumn 1067 / Winter 854 against `Moong` Kharif 1067 / Rabi 854), because the seasons
differ. Until 2026-12-15 both copies reached the release: 72 cells, 218.7 kha, all
Odisha moong 2021-22 (this docstring said "220.3 kha over 80 cells"). Stage 02 now drops
the workbook copy (`_combine.find_rename_and_season_duplicates`, which requires area
and production to agree) and lists every drop in
out/02_diagnostics/issues_rename_and_season_duplicates_removed.csv.

This stage does not modify any input. It reads stage 02's output and writes its own.

    python pipeline/02b_apply_crop_codes.py
    python pipeline/02b_apply_crop_codes.py --report-only
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import record, require, reset_stage, resolve_root  # noqa: E402

#: The columns that locate one observation in space and time. Crop identity is
#: added to this to form the duplicate key, further down.
LOCATION_KEY = ["Admin 1", "Admin 2", "Year", "Season"]

#: The column collisions are judged on. Area is the right choice because it is
#: populated for essentially every row, whereas production and yield have gaps
#: that would read as "values agree" when really neither side has a value.
COMPARISON_COLUMN = "Area Planted: ha"

# --- Crops left out of the release (2026-12-15, Michael) ---
#: Gram (chickpea) and Other Pulses exist only in the 2021-24 DES workbook: the DES tables
#: for 1997-2020 have no chickpea or Other Pulses table (checked in data/raw_statistics), so
#: the release would carry them for 2021 and 2022 only. Two years of a crop is not a series,
#: so both are dropped here, before coding, and every dropped row is written to
#: out/02b_crop_codes/excluded_crops.csv. Their crosswalk rows were removed at the same time,
#: so the crop code table lists only crops the release carries. (UPAG's own downloads,
#: upag_stats/, do carry district chickpea from 2013-14; they are not part of this build.)
EXCLUDED_CROPS = {"Gram", "Other Pulses"}


def load_crosswalk(path: Path) -> pd.DataFrame:
    """Read the name-to-CPCv2-code table, checking it has the columns we need."""
    crosswalk = pd.read_csv(path)
    required_columns = {"Source crop", "Crop"}
    if not required_columns <= set(crosswalk.columns):
        raise SystemExit(
            f"crosswalk missing columns {required_columns - set(crosswalk.columns)}: {path}")

    # Normalize the empty Season cell to None. It arrives as NaN, and NaN != NaN,
    # which would make the "no season specified" rows fail to group later.
    crosswalk["Season"] = crosswalk["Season"].where(crosswalk["Season"].notna(), None)
    return crosswalk


def assign_codes(stats: pd.DataFrame, crosswalk: pd.DataFrame) -> pd.DataFrame:
    """Attach a CPCv2 code to every row.

    Joins on (Source crop, Season) first, then falls back to (Source crop) alone.

    The two-step join exists for a single crop: `Other Pulses` carries a different
    code in Kharif than in Rabi. A name-only join would silently pick one of its
    two codes for every row, and which one it picked would depend on row order.
    """
    # Split the crosswalk into its season-specific rows and its general rows, so
    # each can be joined on its own key.
    season_specific = crosswalk[crosswalk["Season"].notna()][["Source crop", "Season", "Crop"]]
    name_only = (crosswalk[crosswalk["Season"].isna()][["Source crop", "Crop"]]
                 .drop_duplicates("Source crop"))

    # First pass: the precise (name, season) match. Rows with no season-specific
    # entry come back with a null here and are filled by the second pass.
    coded = stats.merge(season_specific, on=["Source crop", "Season"], how="left",
                        suffixes=("", "_seasonal"))
    # Second pass: the name-only match, under a temporary column name so the two
    # results can be combined rather than one overwriting the other.
    coded = coded.merge(name_only.rename(columns={"Crop": "_crop_name_only"}),
                        on="Source crop", how="left")

    # Prefer the season-specific code; fall back to the name-only one. The
    # conditional handles the case where no season-specific rows matched at all,
    # in which case pandas does not create the suffixed column.
    seasonal_code = (coded["Crop_seasonal"] if "Crop_seasonal" in coded.columns
                     else coded.get("Crop"))
    coded["Crop"] = (seasonal_code.fillna(coded["_crop_name_only"])
                     if seasonal_code is not None else coded["_crop_name_only"])

    return coded.drop(columns=[c for c in ("Crop_seasonal", "_crop_name_only")
                               if c in coded.columns])


def survivors(coded: pd.DataFrame) -> dict[str, str]:
    """Decide which name to keep where several names share one CPCv2 code.

    Returns {name to replace: name to keep}. The name with the most rows wins.

    Data-driven rather than a hardcoded list, for two reasons: if DES renames
    another crop this keeps working without an edit, and "keep the longer series"
    is the rule that minimises churn in the shipped variable names — the 1997-2022
    historical name is nearly always the longer one.
    """
    row_counts = coded.groupby(["Crop", "Source crop"]).size().rename("n").reset_index()

    replacements: dict[str, str] = {}
    for _code, names_for_code in row_counts.groupby("Crop"):
        # Only codes carried by more than one name need a decision.
        if len(names_for_code) <= 1:
            continue
        # Sort by row count descending, then by name ascending. The name tiebreak
        # matters: without it, two names with equal counts would resolve according
        # to groupby order, and the output would not be reproducible.
        winner = names_for_code.sort_values(["n", "Source crop"],
                                            ascending=[False, True]).iloc[0]
        for name in names_for_code["Source crop"]:
            if name != winner["Source crop"]:
                replacements[name] = winner["Source crop"]
    return replacements


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root")
    parser.add_argument("--stats", default=None,
                        help="statistics to code. Defaults to stage 02's output when it "
                             "exists, else the canonical combined file from the data "
                             "root -- so this works on both the from-raw and the "
                             "from-intermediates path.")
    parser.add_argument("--out", default="out/02b_crop_stats_coded.csv")
    parser.add_argument("--out-dir", default="out/02b_crop_codes")
    parser.add_argument("--manifest", default="out/manifest.json")
    parser.add_argument("--report-only", action="store_true",
                        help="report, write nothing")
    args = parser.parse_args()

    # --report-only must not touch the manifest either, or a dry run would erase
    # the checksums of outputs it is not about to rewrite.
    if not args.report_only:
        reset_stage(args.manifest, "02b_apply_crop_codes")

    root, layout = resolve_root(args.data_root)
    crosswalk = load_crosswalk(require("crop_codes", root, layout, what="CPCv2 crosswalk"))

    # Choosing the input. An explicit --stats always wins. Otherwise prefer stage
    # 02's output if it exists, and fall back to the canonical combined file — this
    # is what lets `make all` (from intermediates) and `make all-from-raw` both
    # arrive here with coded crops.
    if args.stats:
        stats_path = Path(args.stats)
        if not stats_path.exists():
            raise SystemExit(f"--stats not found: {stats_path}")
    else:
        stage02_output = Path("out/02_crop_stats_merged.csv")
        stats_path = stage02_output if stage02_output.exists() else require(
            "stats_combined", root, layout, what="standardized DES statistics")
        print(f"  input: {stats_path}"
              f"{'  (stage 02 output)' if stage02_output.exists() else '  (canonical, stage 02 not run)'}")

    stats = pd.read_csv(stats_path, low_memory=False)
    n_rows_in = len(stats)
    print(f"data root: {root}  (layout: {layout})")
    print(f"  {n_rows_in:,} rows, {stats['Source crop'].nunique()} source crops")

    # Refuse to run on already-coded input. Re-coding would be harmless in itself,
    # but a populated Crop column means this stage has already run and the merge
    # below would then be applied a second time to already-merged names.
    if "Crop" in stats.columns and stats["Crop"].notna().any():
        raise SystemExit("the Crop column already carries values; refusing to overwrite")
    stats = stats.drop(columns=["Crop"], errors="ignore")

    excluded = stats["Source crop"].isin(EXCLUDED_CROPS)
    print(f"  excluding {int(excluded.sum()):,} rows of {sorted(EXCLUDED_CROPS)} "
          f"(years {sorted(stats.loc[excluded, 'Year'].unique().tolist())})")
    if not args.report_only and excluded.any():
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
        stats[excluded].to_csv(Path(args.out_dir) / "excluded_crops.csv", index=False)
        record(Path(args.out_dir) / "excluded_crops.csv", args.manifest, stage="02b_apply_crop_codes")
    stats = stats[~excluded].copy()

    stats = assign_codes(stats, crosswalk)

    # Every row must end up with a code. An uncoded crop is a crosswalk gap, and
    # continuing would drop that crop silently at the next stage, so stop here and
    # name the crops and the file to add them to.
    uncoded = sorted(stats.loc[stats["Crop"].isna(), "Source crop"].astype(str).unique())
    if uncoded:
        raise SystemExit(
            f"{len(uncoded)} source crops have no CPCv2 code: {uncoded}\n"
            f"  add them to the crosswalk: {require('crop_codes', root, layout)}")
    print(f"  every row coded; {stats['Crop'].nunique()} distinct CPCv2 codes")

    # Decide which names to merge where several names share a code. The crosswalk
    # already declares the three renames, but this data-driven check is a sanity
    # check that no other codes are shared by more than one name. The merge is
    # applied to the statistics, not the crosswalk, so that the crosswalk can be
    # used to code other datasets without merging them.
    replacements = survivors(stats)
    if not replacements:
        print("  no codes are shared by several names; nothing to merge")
    for replaced_name, kept_name in sorted(replacements.items()):
        print(f"  merging {replaced_name!r} -> {kept_name!r} (same code "
              f"{stats.loc[stats['Source crop'] == replaced_name, 'Crop'].iloc[0]})")

    # Mark which rows are about to be renamed BEFORE renaming them. This flag is
    # what lets the de-duplication below prefer the historical vintage: after the
    # rename the two vintages are indistinguishable by name.
    stats["_is_renamed"] = stats["Source crop"].isin(replacements)
    stats["Source crop"] = stats["Source crop"].replace(replacements)

    # A collision is a renamed row landing on a district-year-season-crop that the
    # historical vintage already occupies.
    duplicate_key = LOCATION_KEY + ["Source crop", "Crop"]
    is_duplicated = stats.duplicated(duplicate_key, keep=False)
    colliding = stats[is_duplicated].copy()

    out_dir = Path(args.out_dir)
    n_disagreeing_cells = 0
    if len(colliding):
        # sort by the flag so False (historical) sorts before True (renamed).
        ordered = colliding.sort_values("_is_renamed")
        # For each colliding cell, do the two vintages actually report the same
        # number? round(2) because these are floats read from CSV and a difference
        # in the third decimal of a hectare is not a disagreement.
        values_agree = (ordered.groupby(duplicate_key)[COMPARISON_COLUMN]
                        .apply(lambda values: pd.to_numeric(values, errors="coerce")
                               .round(2).nunique() <= 1))
        n_disagreeing_cells = int((~values_agree).sum())
        print(f"  {len(colliding)} colliding rows in {len(values_agree)} cells; "
              f"{n_disagreeing_cells} disagree on '{COMPARISON_COLUMN}'")

        # Write every collision out, agreeing or not, so the vintage decision is
        # auditable rather than a number in a log.
        if not args.report_only:
            out_dir.mkdir(parents=True, exist_ok=True)
            conflicts = colliding.merge(values_agree.rename("values_agree").reset_index(),
                                        on=duplicate_key)
            conflicts.to_csv(out_dir / "conflicts.csv", index=False)

    # Apply the decision: historical vintage wins. Sorting by the flag puts the
    # historical row first within each duplicate group, so keep="first" keeps it.
    n_rows_before_dedup = len(stats)
    stats = stats.sort_values("_is_renamed").drop_duplicates(duplicate_key, keep="first")
    n_dropped = n_rows_before_dedup - len(stats)
    stats = stats.drop(columns="_is_renamed")
    print(f"  dropped {n_dropped} rows in favour of the historical vintage")
    print(f"  {len(stats):,} rows out, {stats['Source crop'].nunique()} source crops "
          f"({stats['Crop'].nunique()} codes)")

    if args.report_only:
        print("\n--report-only: nothing written")
        return 0

    # Write the coded-and-merged statistics out, and record the output in the manifest.
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stats.to_csv(out_path, index=False)
    record(out_path, args.manifest, stage="02b_apply_crop_codes")
    if n_disagreeing_cells:
        record(out_dir / "conflicts.csv", args.manifest, stage="02b_apply_crop_codes")
        print(f"wrote {out_dir}/conflicts.csv  ({n_disagreeing_cells} conflicting cells)")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
