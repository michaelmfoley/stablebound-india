"""Stage 05 — reshape the identified statistics into the schemas the model expects.

WHAT THIS STAGE DOES
--------------------
Stage 04 produced a wide table: one row per district-year-crop-season, with
separate columns for area and production. The stablebound package wants long form
— one row per measurement — plus three supporting tables describing the
administrative map. This stage produces all four:

    lineage.csv          which district became which, and when
    baseline.csv         the 1991 starting map
    name_changes.csv     renames that are not territorial changes
    crop_stats_long.csv  the measurements themselves
    crop_lookup.csv      slug -> DES crop name and CPCv2 code, per season (for 06b)

`crop_stats_long.csv` is internal and carries every harvest year the sources
publish (1997-2024). The released product is trimmed to the release window by
stage 06 (see `_window.py`); the later years are kept here only because the
fingerprint's 2023 guards need them. The years outside the release window are also
written, flagged, to `crop_stats_partial_years.csv` (2026-12-17), which the deposit
ships under supplementary/.

The reshaping rules are inherited from `stablebound/regression/india/
prepare_inputs.py` and are load-bearing; what changed is that inputs and outputs
are parameters rather than module constants pointing into one checkout.

The wide-to-long step doubles the row count by design: each source row carries
both an area and a production figure, and each becomes its own row, tagged in the
`variable` column as e.g. `rice_area_ha` and `rice_production_mt`.

============================================================================
THIS STAGE IS WHERE SOURCE OBSERVATIONS CAN BE DISCARDED.
============================================================================

**(1) Rows with no district id after name matching. CURRENTLY ZERO.**
Any row stage 04 could not resolve to an `ADM2_ID` is dropped here by the
`notna()` filter in prepare_stats(). They are listed per-row in `out/04_matching/unmatched.csv`.".

**(2) Annual rows that duplicate seasonal ones — 405 rows / 163,028 ha.**
Where a district, crop and agricultural year carries BOTH an annual `Whole Year`
row and sub-season rows, the sub-season rows are kept and the annual one is
discarded. The 405 rows are 203 area values totalling 163,028 ha plus the 202
matching production values; 189 of the 405 disagree with the seasonal total
replacing them. Every dropped row is written to `dropped_whole_year.csv` with the
total it was set against. It is a 0.3% edge case — 74,739 of 74,941 annual cells
are kept — but it is a deletion, so it is made visible".

Cut (1) WAS roughly 22x larger than cut (2) over all years and 163x larger inside
the analysis window; it is now zero, so cut (2) is the only one that remains.
(Counts re-measured after the stablebound v0.1.3 rebuild.)

    python pipeline/05_prepare_model_inputs.py --stats out/04_crop_stats_with_ids.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import record, require, reset_stage, resolve_root  # noqa: E402
from _window import RELEASE_END, RELEASE_START  # noqa: E402  2026-12-17: the years outside go to a separate file

from stablebound.schemas import validate_baseline, validate_stats  # noqa: E402

#: DESAGRI's five sub-season tags. "Whole Year" is deliberately NOT in this set —
#: it is the annual rollup, and telling it apart from these is the whole point of
#: the de-duplication in prepare_stats().
SUB_SEASONS = {"Kharif", "Rabi", "Summer", "Autumn", "Winter"}

#: The columns that identify one long-form measurement.
LONG_FORM_KEY = ["unit_id", "year", "season", "variable"]

#: The key the Whole Year de-duplication groups on. Note `ag_year`, NOT `year` —
#: see the long comment in prepare_stats() for why that distinction is essential.
AG_YEAR_KEY = ["unit_id", "ag_year", "variable"]


def prepare_lineage(lineage_path: Path, out_dir: Path) -> Path:
    """Write the cleaned lineage (the district family tree) as CSV.

    Lowercases before de-duplicating, so this works whether it was handed the
    canonical (UPPERCASE) workbook or the bundled (lowercase) copy. The original
    de-duplicated on the uppercase names and raised a KeyError once the source was
    repointed — and that went unnoticed because nothing re-ran the step. Same
    failure mode as stablebound issue #2.
    """
    lineage = pd.read_excel(lineage_path)
    lineage.columns = [c.lower() for c in lineage.columns]

    n_before = len(lineage)
    # Exact duplicate events are data-entry repetitions in the source. Left in,
    # they double-count a district's ancestry when the graph is built.
    lineage = lineage.drop_duplicates(
        subset=["event_year", "event_type", "parent_id", "child_id"], keep="first")
    if len(lineage) != n_before:
        print(f"  dropped {n_before - len(lineage)} duplicate event row(s)")

    out_path = out_dir / "lineage.csv"
    lineage.to_csv(out_path, index=False)
    print(f"  wrote {out_path.name} ({len(lineage):,} events)")
    return out_path


def prepare_baseline(baseline_path: Path, out_dir: Path) -> Path:
    """Write the baseline starting map, renamed into the package's column names."""
    # The canonical file names its columns ADM1_*/ADM2_*; the package schema wants
    # coarse_*/unit_* . "Coarse" is the package's generic word for the level above
    # the unit — here, state above district.
    baseline = pd.read_csv(baseline_path).rename(columns={
        "YEAR": "year", "ADM1_ID": "coarse_id", "ADM1_NAME": "coarse_name",
        "ADM2_ID": "unit_id", "ADM2_NAME": "name",
    })
    # Fail here rather than deep inside the model if the schema is wrong.
    validate_baseline(baseline)

    out_path = out_dir / "baseline.csv"
    baseline.to_csv(out_path, index=False)
    print(f"  wrote {out_path.name} ({len(baseline):,} rows)")
    return out_path


def prepare_name_change_log(name_change_path: Path, out_dir: Path) -> Path:
    """Write the rename log (name changed, territory did not) in the package schema.

    Emitted here, rather than read directly by stage 06, so that stage takes every
    one of its inputs from 05_model_inputs/ and never has to know which spelling a
    given source file happens to use.
    """
    name_changes = pd.read_excel(name_change_path).rename(columns={
        "CHANGE_YEAR": "event_year", "LEVEL": "level", "UNIT_ID": "unit_id",
        "OLD_OFFICIAL_NAME": "old_name", "NEW_OFFICIAL_NAME": "new_name",
    })
    # Force string ids: these are zero-padded and would lose leading zeros if
    # pandas inferred an integer type.
    name_changes["unit_id"] = name_changes["unit_id"].astype(str)

    out_path = out_dir / "name_changes.csv"
    name_changes[["event_year", "level", "unit_id", "old_name",
                  "new_name"]].to_csv(out_path, index=False)
    print(f"  wrote {out_path.name} ({len(name_changes):,} renames)")
    return out_path


def prepare_stats(stats_path: Path, out_dir: Path, base_year: int, max_year: int) -> Path:
    """Reshape the statistics to long form, dropping what cannot be placed.

    Read the "DISCARDS SOURCE OBSERVATIONS" section of the module docstring before
    changing anything in here.
    """
    print(f"  loading {stats_path.name}")
    # usecols keeps this to eight columns of a 26-column, 117 MB file — the rest
    # (data source, survey type, the yield columns) are not inputs to the model.
    # `Crop` in stage 04's output is the CPCv2 code; it is carried only to write
    # the crop lookup below and is dropped from the long form.
    wide = pd.read_csv(
        stats_path,
        usecols=["ADM2_ID", "Year", "Source Year", "Season", "Source crop", "Crop",
                 "Area Planted: ha", "Quantity Produced: MT", "Publication Name"],
        dtype={"ADM2_ID": str},
    ).rename(columns={"Crop": "crop_code", "Source crop": "Crop"})
    print(f"    {len(wide):,} raw rows")

    # ---- CUT (1): rows that cannot be placed on the map -------------------
    # A missing ADM2_ID means stage 04 could not resolve the district name. These
    # rows carry real observations and are DISCARDED here, not merely reshaped.
    # See out/04_matching/unmatched.csv and the module docstring.
    n_no_district = int(wide["ADM2_ID"].isna().sum())
    n_no_crop = int(wide["Crop"].isna().sum())
    wide = wide[wide["ADM2_ID"].notna() & wide["Crop"].notna()]
    if n_no_district or n_no_crop:
        print(f"    DROPPED {n_no_district:,} rows with no district id "
              f"(unresolved names -- see out/04_matching/unmatched.csv)"
              + (f" and {n_no_crop:,} with no crop" if n_no_crop else ""))

    # Sentinel ids like "__FILTER__" mark rows stage 04 deliberately excluded, as
    # opposed to rows it failed to resolve. Reported separately for that reason.
    is_sentinel = wide["ADM2_ID"].astype(str).str.match(r"^__.*__$")
    if is_sentinel.any():
        print(f"    dropping {int(is_sentinel.sum())} sentinel-ID rows "
              f"({sorted(wide[is_sentinel]['ADM2_ID'].unique())})")
        wide = wide[~is_sentinel]

    # ---- GUARD: one district reported by BOTH sources (added 2026-12-15) ----
    # The collapse further down sums rows that share a key, which is right for two
    # districts merged into one unit and wrong for one district that arrives twice, once
    # from the historical DES tables and once from the 2021-24 workbook. That happened:
    # Konaseema and Manendragarh came in under two spellings and were summed in the
    # released 2022 data until stage 02 learned both names (pipeline/_combine.py). This
    # stops the build if any district again carries a row from each source for the same
    # agricultural year, season and crop, whatever the cause.
    source = (wide["Publication Name"].astype(str).str.contains("upag", case=False)
                  .map({True: "workbook", False: "DES tables"}))
    cell = ["ADM2_ID", "Source Year", "Season", "crop_code"]
    both = wide.assign(_source=source).groupby(cell)["_source"].nunique()
    both = both[both > 1]
    if len(both):
        raise SystemExit(
            f"{len(both)} (district, agricultural year, season, crop) cells carry a row from "
            "BOTH the DES tables and the workbook, which the collapse below would sum. "
            "Teach stage 02 the second name (pipeline/_combine.py DISTRICT_SPELLING_FIXES) or "
            f"the second vocabulary. First cells:\n{both.reset_index().head(10).to_string()}")
    wide = wide.drop(columns="Publication Name")

    wide = wide[(wide["Year"] >= base_year) & (wide["Year"] <= max_year)]
    print(f"    after ID+Crop present and {base_year}-{max_year}: {len(wide):,} rows")

    # ---- wide to long ------------------------------------------------------
    # Build the variable name from the crop: "Rapeseed &Mustard" ->
    # "rapeseed_mustard". Lowercase, spaces to underscores, then strip anything
    # that is not alphanumeric — the result becomes a column name downstream and
    # has to survive being written to CSV and read back.
    crop_slug = (wide["Crop"].astype(str).str.lower().str.replace(" ", "_")
                 .str.replace(r"[^a-z0-9_]", "", regex=True))

    # The slug is what the package sees; the DES name and the CPCv2 code are what
    # a user wants. Write the mapping so stage 06b can put them back. Keyed by
    # (slug, season) because "Other Pulses" carries one code in Kharif and
    # another in Rabi.
    lookup = (pd.DataFrame({"slug": crop_slug, "crop": wide["Crop"].astype(str),
                            "season": wide["Season"].astype(str),
                            "crop_code": wide["crop_code"].astype(str)})
              .drop_duplicates().sort_values(["slug", "season"]).reset_index(drop=True))
    ambiguous = lookup.groupby(["slug", "season"]).size()
    if (ambiguous > 1).any():
        raise SystemExit(
            "a (crop, season) pair maps to more than one CPCv2 code: "
            f"{ambiguous[ambiguous > 1].index.tolist()[:5]}")
    lookup_path = out_dir / "crop_lookup.csv"
    lookup.to_csv(lookup_path, index=False)
    print(f"  wrote {lookup_path.name} ({lookup['slug'].nunique()} crops, "
          f"{lookup['crop_code'].nunique()} codes)")

    # `ag_year` is carried ONLY so the Whole Year de-duplication below can key on
    # the source report rather than the calendar year. It is dropped before output.
    # No silent fallback: without Source Year the de-duplication would quietly key
    # on the calendar year and behave as though nothing had changed, which is
    # exactly how this was got wrong once.
    if "Source Year" not in wide.columns:
        raise SystemExit(
            "stage 04 output has no 'Source Year' column; the Whole Year "
            "de-duplication needs it to key on the agricultural year. Re-run "
            "stages 01-02 so the column is carried through.")

    # Columns shared by both the area row and the production row.
    shared_columns = {
        "unit_id": wide["ADM2_ID"].astype(str),
        "year": wide["Year"].astype(int),
        "season": wide["Season"].astype(str),
        "ag_year": wide["Source Year"].astype(str),
    }
    # One source row becomes two long-form rows. dropna on value discards cells the
    # source left blank — an absent measurement, not a zero one.
    long_form = pd.concat([
        pd.DataFrame({**shared_columns, "variable": crop_slug + "_area_ha",
                      "value": pd.to_numeric(wide["Area Planted: ha"], errors="coerce")}),
        pd.DataFrame({**shared_columns, "variable": crop_slug + "_production_mt",
                      "value": pd.to_numeric(wide["Quantity Produced: MT"],
                                             errors="coerce")}),
    ], ignore_index=True).dropna(subset=["value"])

    # ---- CUT (2): Whole Year rows that duplicate sub-season rows ------------
    #
    # DESAGRI sometimes files an annual rollup AND sub-season rows for the same
    # (unit_id, agricultural year, variable). The audit (regression/india/audit,
    # checks A6/C8/C9) found 650 of 768 dual-tagged stable cells — 85% — where
    # Whole Year != sum(sub-seasons). They are not consistent rollups but distinct,
    # often conflicting, observations.
    #
    # Convention: trust the sub-season rows, drop the Whole Year row. Whole Year as
    # the SOLE tag (perennials, year-round crops) is preserved untouched.
    #
    # THIS KEYS ON THE AGRICULTURAL YEAR, NOT THE CALENDAR YEAR, and that is not
    # incidental. Once `Year` became the harvest year the two stopped coinciding: a
    # Whole Year row for 1999-00 shares calendar 1999 with a Rabi row from 1998-99,
    # a different source report entirely. Measured on this data, 949 of 1,126
    # calendar-year collisions were cross-agricultural-year — 84% of them wrong.
    # Since 2026-12-23 some Whole Year rows are dated at their second year instead
    # (_whole_year_rule.py): a 1999-00 one then shares calendar 2000 with the Kharif
    # rows of 2000-01. The agricultural-year key is unaffected; this drop counts 405
    # rows with and without that rule.
    # `Source Year` is carried through stages 01-04 for exactly this test.
    # NOTE the marker column is named `_has_sub`, not something more readable.
    # It survives into dropped_whole_year.csv as a column HEADER, so renaming it
    # changes a published file. (Renaming it to `_has_sub_season` during the 2026
    # readability pass changed that file by exactly 7 bytes and was reverted.)
    cells_with_sub_seasons = (long_form[long_form["season"].isin(SUB_SEASONS)]
                              .drop_duplicates(AG_YEAR_KEY)[AG_YEAR_KEY]
                              .assign(_has_sub=True))
    long_form = long_form.merge(cells_with_sub_seasons, on=AG_YEAR_KEY, how="left")
    is_redundant_annual = ((long_form["season"] == "Whole Year")
                           & long_form["_has_sub"].fillna(False).astype(bool))
    n_dropped = int(is_redundant_annual.sum())

    # Write every dropped row out, with the sub-season total it was set against and
    # whether the two agreed. These are DISCARDED OBSERVATIONS, not derived
    # duplicates, and roughly half disagree with the seasonal rows replacing them —
    # so the decision has to be inspectable rather than a count in a log line.
    if n_dropped:
        sub_season_totals = (long_form[long_form["season"].isin(SUB_SEASONS)]
                             .groupby(AG_YEAR_KEY, as_index=False)["value"].sum()
                             .rename(columns={"value": "sub_season_total"}))
        dropped_rows = (long_form.loc[is_redundant_annual]
                        .merge(sub_season_totals, on=AG_YEAR_KEY, how="left")
                        .rename(columns={"value": "whole_year_value"}))
        # 1% tolerance: a rollup that matches its parts to within a percent is a
        # rounding difference, not a conflicting observation.
        dropped_rows["agrees_within_1pct"] = (
            (dropped_rows["whole_year_value"] - dropped_rows["sub_season_total"]).abs()
            <= 0.01 * dropped_rows["sub_season_total"].abs())

        dropped_path = out_dir / "dropped_whole_year.csv"
        dropped_rows.to_csv(dropped_path, index=False)
        n_conflicting = int((~dropped_rows["agrees_within_1pct"].fillna(False)).sum())
        print(f"    DROPPED {n_dropped:,} 'Whole Year' rows that duplicate sub-season data")
        print(f"      {n_dropped - n_conflicting:,} agree with the sub-season total "
              f"within 1% (safe de-duplication)")
        print(f"      {n_conflicting:,} DISAGREE -- these are conflicting observations, and the")
        print(f"      sub-season rows are kept by convention. Listed in {dropped_path.name}")
    else:
        print("    no 'Whole Year' rows duplicated sub-season data")

    # --- Whole Year rows dated at the second year (2026-12-23, Michael) ---
    # The readers that turn a harvest year back into an agricultural year (ICRISAT,
    # matched events) see only (unit_id, year, season, variable), which cannot tell a
    # moved Whole Year row from an unmoved one. A Whole Year row whose year is its
    # agricultural start year + 1 was moved by stage 02's rule (_whole_year_rule.py);
    # list them for those readers. The mixing count must be 0: a long-form key holding
    # both a moved and an unmoved Whole Year row could not be moved back as one.
    from _whole_year_rule import MOVED_ROWS_FILE
    kept = long_form.loc[~is_redundant_annual]
    moved = (kept["season"].eq("Whole Year")
             & (kept["year"] == pd.to_numeric(kept["ag_year"].str.slice(0, 4)) + 1))
    moved_rows = kept.loc[moved, ["unit_id", "year", "season", "variable"]].drop_duplicates()
    moved_rows.to_csv(out_dir / MOVED_ROWS_FILE.name, index=False)
    n_mixed = (kept[kept["season"].eq("Whole Year")].assign(m=moved)
               .groupby(["unit_id", "year", "variable"])["m"].nunique().gt(1).sum())
    print(f"  wrote {MOVED_ROWS_FILE.name} ({len(moved_rows):,} rows); "
          f"keys mixing a moved and an unmoved Whole Year row: {int(n_mixed)}")
    if n_mixed:
        raise SystemExit(f"{int(n_mixed)} long-form keys would hold both a moved and an unmoved Whole "
                         "Year row; the readers of whole_year_rabi_dated.csv cannot move them back")
    long_form = (long_form.loc[~is_redundant_annual]
                 .drop(columns=["_has_sub", "ag_year"]).reset_index(drop=True))

    # ---- collapse rows that now share a key --------------------------------
    # Stage 04's ancestor walk can land two source rows on one (unit_id, year,
    # season, variable). Both area and production are EXTENSIVE quantities — they
    # add across territory — so summing is the correct semantic here, not taking
    # one or averaging. Two districts merged into one unit contribute both areas.
    n_before_collapse = len(long_form)
    long_form = long_form.groupby(LONG_FORM_KEY, as_index=False,
                                  sort=False).agg({"value": "sum"})
    if n_before_collapse != len(long_form):
        print(f"    collapsed {n_before_collapse - len(long_form):,} duplicate-key rows "
              f"by summing; {len(long_form):,} unique-key rows remain")

    # --- partial harvest years, as a separate flagged file (begin, 2026-12-17) ---
    # Why: the release is RELEASE_START..RELEASE_END. The harvest years outside it are
    # incomplete in the source (1997 has no Rabi or Summer: agricultural year 1996-97 is
    # not covered; the years after 2022 lack seasons the 2021-24 workbook does not reach).
    # Michael's decision (2026-12-17): keep them, as reported, by district and not
    # stabilized, in their own file, which the deposit ships under supplementary/, outside
    # the data products. They stay in crop_stats_long.csv too, which is internal. Each
    # year's note lists the seasons that have no rows that year, computed here from the
    # data, against the seasons the release window carries.
    in_release = long_form["year"].between(RELEASE_START, RELEASE_END)
    partial = long_form[~in_release].copy()
    if len(partial):
        release_seasons = set(long_form.loc[in_release, "season"].unique())
        missing = {year: sorted(release_seasons - set(group["season"].unique()))
                   for year, group in partial.groupby("year")}
        partial["notes"] = partial["year"].map(
            lambda y: "partial_harvest_year: no rows for " + (", ".join(missing[y]) or "none")
                      + "; as reported, by district id, not stabilized")
        partial_path = out_dir / "crop_stats_partial_years.csv"
        partial.to_csv(partial_path, index=False)
        print(f"  wrote {partial_path.name} ({len(partial):,} rows; not a data product)")
        for year in sorted(missing):
            print(f"    {year}: {int((partial['year'] == year).sum()):,} rows, no rows for {missing[year] or 'none'}")
    # --- partial harvest years (end) ---

    validate_stats(long_form, base_year=base_year)
    out_path = out_dir / "crop_stats_long.csv"
    long_form.to_csv(out_path, index=False)
    print(f"  wrote {out_path.name} ({len(long_form):,} long-form rows)")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root")
    parser.add_argument("--stats", default="out/04_crop_stats_with_ids.csv",
                        help="output of stage 04")
    parser.add_argument("--out-dir", default="out/05_model_inputs")
    parser.add_argument("--manifest", default="out/manifest.json")
    parser.add_argument("--base-year", type=int, default=1997,
                        help="first harvest year kept in this stage's internal long form; the DES "
                             "source starts in 1997. Not the stable base year, which is "
                             "_window.BASE_YEAR and is applied by stage 06")
    parser.add_argument("--max-year", type=int, default=2025)
    args = parser.parse_args()

    # Drop this stage's previous manifest entries before writing new ones,
    # so an output we stop producing cannot linger as a stale checksum.
    reset_stage(args.manifest, "05_prepare_model_inputs")

    root, layout = resolve_root(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"data root: {root}  (layout: {layout})")

    stats_path = Path(args.stats)
    if not stats_path.exists():
        raise SystemExit(f"stats not found: {stats_path}\n"
                         "  run stage 04 first: python pipeline/04_attach_ids.py")

    # The three map tables first, then the statistics. Order is not significant —
    # they are independent — but the statistics are much the slowest, so failing on
    # a malformed lineage takes a second rather than a minute.
    print("preparing lineage...")
    lineage_out = prepare_lineage(require("lineage_adm2", root, layout), out_dir)
    print("preparing baseline...")
    baseline_out = prepare_baseline(require("baseline_1991", root, layout), out_dir)
    print("preparing name-change log...")
    name_changes_out = prepare_name_change_log(
        require("name_change_log", root, layout), out_dir)
    print("preparing stats...")
    stats_out = prepare_stats(stats_path, out_dir, args.base_year, args.max_year)

    from _whole_year_rule import MOVED_ROWS_FILE
    for output_path in (lineage_out, baseline_out, name_changes_out, stats_out,
                        out_dir / "crop_lookup.csv", out_dir / MOVED_ROWS_FILE.name):
        record(output_path, args.manifest, stage="05_prepare_model_inputs")

    # Recorded separately because it is written conditionally — there may be no
    # dropped rows to report.
    dropped_path = out_dir / "dropped_whole_year.csv"
    if dropped_path.exists():
        record(dropped_path, args.manifest, stage="05_prepare_model_inputs")
    partial_path = out_dir / "crop_stats_partial_years.csv"   # 2026-12-17, written when any year is outside the release
    if partial_path.exists():
        record(partial_path, args.manifest, stage="05_prepare_model_inputs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
