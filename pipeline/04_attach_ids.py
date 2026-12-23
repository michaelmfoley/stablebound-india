"""Stage 04 — give every statistics row a district identifier that is stable over time.

THE PROBLEM THIS SOLVES
-----------------------
India's districts are not fixed. Between 1997 and 2024 they split, merged, were
renamed, and were moved between states — roughly a thousand such changes. The
crop statistics record only a district's NAME in the year it was reported, so
"Kamrup, Assam, 2005" and "Kamrup Metropolitan, Assam, 2015" may refer to
overlapping land without saying so.

Treat it as a family tree. Each district has ancestors and descendants, and a
name is only meaningful together with a year — the same name can point to
different territory in different decades, and different names can point to the
same territory. This stage walks that tree to decide which historical district
each row actually refers to.

Two identifiers come out of it, and they answer different questions:

  ADM2_ID   e.g. IN.ADM2.00475 — WHICH DISTRICT, as a permanent id that does not
                                  change when the district is renamed.
  FNID      e.g. IN2005A2000475 — WHICH DISTRICT IN WHICH ADMINISTRATIVE ERA,
                                  the FEWSNET-style code the wider crop-statistics
                                  community uses. It encodes the year, so the same
                                  district has different FNIDs across a boundary
                                  change.

INPUTS
------
  --stats       the crop statistics (normally stage 02b's output, which carries
                the CPCv2 crop codes)
  --snapshots   stage 03's output: which districts existed in which year
  from the data root: the ADM2 lineage (the family tree), the name-change log,
                and the 1991 baseline the ids are anchored to

OUTPUTS
-------
  out/04_crop_stats_with_ids.csv     the statistics, plus ADM2_ID, FNID and `notes`
                                     (short codes; see district_notes below)
  out/04_matching/code_map.csv       the id encoding table
  out/04_matching/match_log.csv      every (state, district, year) with the id it
                                     resolved to and the match rule that fired
  out/04_matching/unmatched.csv      rows whose district could NOT be resolved
  out/04_matching/ambiguous_ancestor.csv, zero_ancestor.csv   matcher diagnostics

  !! Rows listed in unmatched.csv carry now ADM2_ID and are dropped by Stage 05.  !!
  !! This is one of the few places the pipeline removes source observations       !!
  !! rather than adding information. Read that file after every run. See the      !!
  !! "what gets dropped" note further down.                                       !!

The matching and id-encoding logic belongs to the stablebound package and is used
here unchanged, so this stage is the wrapper around it. Why it differs from the
original ``attach_fnid.py`` script — a lineage read in the wrong case that
silently disabled the ancestor walk (stablebound issue #2), and a snapshot glob
that read the same rows 34 times — is recorded in the commit history.

    python pipeline/04_attach_ids.py --snapshots out/03_admin_snapshots.csv
    python pipeline/04_attach_ids.py --compare   # diff vs the published copy
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import record, require, reset_stage, resolve_root, reference_for  # noqa: E402
from _window import RELEASE_END  # noqa: E402

from stablebound import assign_fnids, build_admin2_code_map  
from _india_matcher import _build_parents_map, match_stats_to_lineage  # noqa: E402
from stablebound.io import (  
    merge_name_changes,
    read_baseline,
    read_relationship_table,
)
from stablebound.lineage import LineageGraph  

ISO_CODE = "IN"
ADMIN_LEVEL = 2          # ADM2 = district. ADM1 would be state.
BASELINE_YEAR = 1991     # the administrative map all ids are anchored to

# The matcher writes this into ADM2_ID for rows it deliberately excludes
# (as opposed to rows it simply could not resolve, which get a null). Keeping the
# two apart matters: a filtered row is a decision, a null is a failure.
DELIBERATELY_FILTERED = "__FILTER__"


def build_code_map(lineage_events: pd.DataFrame, name_changes: pd.DataFrame,
                   baseline_path: Path) -> pd.DataFrame:
    """Build the table that turns an ADM2_ID plus a year into an FNID.

    A wrinkle worth knowing before reading this function: the two halves of the
    stablebound package disagree about column case. The India matcher reads
    UPPERCASE column names, but the generic readers used here want lowercase. So this
    function lowercases its inputs, and the caller keeps the uppercase originals
    for the matcher. That is why both spellings appear in this one file — it is
    not an oversight.

    The package readers take file paths rather than DataFrames, hence the two
    temporary-file round trips below.
    """
    # Drop exact duplicate lineage events before encoding. These are data-entry
    # repetitions in the source; leaving them in double-counts a district's
    # ancestry and can shift which id an encoding lands on.
    deduplicated_lineage = lineage_events.drop_duplicates(
        subset=["EVENT_YEAR", "EVENT_TYPE", "PARENT_ID", "CHILD_ID"], keep="first"
    ).copy()
    deduplicated_lineage.columns = [c.lower() for c in deduplicated_lineage.columns]

    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as handle:
        deduplicated_lineage.to_csv(handle.name, index=False)
        lineage_temp_path = handle.name
    try:
        relationship_table = read_relationship_table(lineage_temp_path)
    finally:
        os.unlink(lineage_temp_path)

    # The name-change log uses its own column names; rename to what the package
    # reader expects, and keep only ADM2 (district) rows — the log also carries
    # state-level renames, which are handled elsewhere.
    renames = name_changes.copy()
    renames.columns = [c.lower() for c in renames.columns]
    renames = renames.rename(columns={
        "change_year": "event_year", "old_official_name": "old_name",
        "new_official_name": "new_name",
    })
    renames["unit_id"] = renames["unit_id"].astype(str)
    renames = renames[renames["unit_id"].str.contains(r"IN\.ADM2\.")][
        ["event_year", "unit_id", "old_name", "new_name"]
    ]
    relationship_table = merge_name_changes(relationship_table, renames)

    lineage_graph = LineageGraph.from_dataframe(relationship_table)

    # The canonical baseline file names its columns ADM2_ID/ADM2_NAME; the package
    # reader wants unit_id/name/coarse_*. The same mapping as the "columns" in
    # lineage/stablebound.json.
    baseline_rows = pd.read_csv(baseline_path, dtype=str).rename(columns={
        "YEAR": "year", "ADM1_ID": "coarse_id", "ADM1_NAME": "coarse_name",
        "ADM2_ID": "unit_id", "ADM2_NAME": "name",
    })
    baseline_rows = baseline_rows[baseline_rows["year"] == str(BASELINE_YEAR)]

    # The package reader takes a file path rather than a DataFrame, so write the
    # baseline out to a temporary file. It is small enough that this is cheap.
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as handle:
        baseline_rows[["unit_id", "name", "year", "coarse_id", "coarse_name"]].to_csv(
            handle.name, index=False)
        baseline_temp_path = handle.name
    try:
        baseline = read_baseline(baseline_temp_path, base_year=BASELINE_YEAR)
    finally:
        os.unlink(baseline_temp_path)

    return build_admin2_code_map(lineage_graph, baseline, iso=ISO_CODE)


def attach_ids(stats: pd.DataFrame, snapshots: pd.DataFrame,
               name_changes: pd.DataFrame, lineage_events: pd.DataFrame):
    """Resolve each row's (state, district, year) to an ADM2_ID.

    Returns (stats with an ADM2_ID column, unmatched triples, matcher diagnostics).

    WHAT GETS DROPPED, AND WHY IT IS WORTH WATCHING
    -----------------------------------------------
    Three outcomes are possible per row, and only the first keeps the data:

      matched      the district was resolved -> ADM2_ID set
      filtered     deliberately excluded     -> DELIBERATELY_FILTERED sentinel
      unmatched    could not be resolved     -> null, and stage 05 drops the row

    Unmatched rows are written to out/04_matching/unmatched.csv with the closest
    candidate name and a score, so a near-miss is visible rather than silent. Two
    ways a row lands there:

      - the name is not in the snapshots for that year, and no close match scores
        high enough (score is a similarity fraction);
      - the name matches, but the year-validation ancestor walk finds the district
        did not yet exist and cannot trace an ancestor ("no_ancestor").

    A rising count here means district data is being discarded that was previously
    kept. `tests/fingerprint.py` pins this count for exactly that reason.
    """
    # The ancestor walk is the part of matching that repairs a name reported under
    # the wrong year. It depends on a parents map built from the UPPERCASE lineage
    # columns; a lowercased frame yields an EMPTY map with no error at all, and
    # every row failing year-validation is then dropped as "no_ancestor" instead
    # of being remapped. That failure is invisible in the output, so assert here
    # rather than trust it. See stablebound issue #2.
    parents = _build_parents_map(lineage_events)
    if not parents:
        raise SystemExit(
            "the lineage produced an EMPTY parents map, which silently disables the "
            "U2 year-validation ancestor walk and drops rows that should be remapped.\n"
            "  The India matcher reads UPPERCASE PARENT_ID/CHILD_ID; a lowercase frame "
            "yields an empty map with no error.\n"
            f"  columns seen: {sorted(lineage_events.columns)[:6]}\n"
            "  see https://github.com/michaelmfoley/stablebound/issues/2"
        )
    print(f"  parents map: {len(parents):,} children with parents")

    match_map, unmatched, match_log, ancestor_diagnostics = match_stats_to_lineage(
        stats, snapshots, name_changes, lineage=lineage_events
    )
    # The per-name audit trail: which rule resolved each (state, district, year)
    # and to which id. This is the "name-to-identifier crosswalk, together with
    # the match rule that produced it" that the manuscript releases; until
    # 2026-09-04 it was computed and discarded.
    attach_ids.match_log = pd.DataFrame(match_log)

    def district_id_for(row):
        """Look up one row's district id; None if the matcher could not resolve it."""
        match = match_map.get((row["Admin 1"], row["Admin 2"], int(row["Year"])))
        return match[0] if match is not None else None

    # copy() so the caller's frame is not mutated — this function is called once,
    # but a stage that silently rewrites its input is a trap for anyone reusing it.
    # apply(axis=1) is row-at-a-time and therefore slow, but the lookup key is a
    # 3-tuple that cannot be expressed as a vectorized merge without first
    # materializing the whole match_map as a frame; at ~376k rows it costs seconds.
    stats = stats.copy()
    stats["ADM2_ID"] = stats.apply(district_id_for, axis=1)

    # Count the three outcomes separately. Note that `notna()` counts filtered rows
    # too, since the sentinel is a real string — hence subtracting them below.
    n_filtered = (stats["ADM2_ID"] == DELIBERATELY_FILTERED).sum()
    n_unmatched = stats["ADM2_ID"].isna().sum()
    print(f"  matched:   {stats['ADM2_ID'].notna().sum() - n_filtered:,}")
    print(f"  filtered:  {n_filtered:,}")
    print(f"  unmatched: {n_unmatched:,}  ({len(unmatched)} unique triples)")

    n_remapped = sum(1 for entry in ancestor_diagnostics
                     if entry["status"] == "ambiguous_picked_earliest")
    n_dropped = sum(1 for entry in ancestor_diagnostics
                    if entry["status"] == "no_ancestor_dropped")
    print(f"  year-validation: {n_remapped} ambiguous remap, {n_dropped} no-ancestor drop")
    return stats, unmatched, ancestor_diagnostics


def compare(new: pd.DataFrame, reference: Path) -> None:
    """Compare this run's id assignment with the published copy.

    The reference is the deposit's intermediates/04_crop_stats_with_ids.csv
    (years <= RELEASE_END; the new output is filtered the same way). With no
    change to the code or the lineage, every count is zero. An ADM2_ID difference
    means a row now matches a different district; an FNID-only difference means
    the same district is encoded in a different administrative era. Accept a
    change with `make reference-capture`.
    """
    if not reference.exists():
        print(f"  no reference at {reference}")
        return

    # The same filter package_deposit.py applies when it copies this file.
    new = new[pd.to_numeric(new["Year"], errors="coerce") <= RELEASE_END]

    shipped = pd.read_csv(reference, low_memory=False)
    print(f"  reference: {reference.name}  ({len(shipped):,} rows)")
    # Report a row-count difference separately from the value differences below:
    # it means the two files do not even describe the same set of observations,
    # which makes the per-key comparison less meaningful.
    if len(shipped) != len(new):
        print(f"  ROW COUNT DIFFERS: new {len(new):,} vs reference {len(shipped):,}")

    # These five columns identify one observation. Intersect with what both files
    # actually have, so an older reference missing a column still compares on the
    # rest instead of raising.
    key_columns = ["Admin 1", "Admin 2", "Year", "Source crop", "Season"]
    key_columns = [c for c in key_columns if c in new.columns and c in shipped.columns]

    # astype(str) before comparing: the two files were written at different times
    # and a year may be int in one and float in the other ("2005" vs "2005.0"),
    # which would otherwise register as a difference on every single row.
    # drop_duplicates keeps one row per key so the merge cannot fan out.
    new_keyed = new[key_columns + ["ADM2_ID", "FNID"]].fillna("").astype(str).drop_duplicates(key_columns)
    shipped_keyed = shipped[key_columns + ["ADM2_ID", "FNID"]].fillna("").astype(str).drop_duplicates(key_columns)
    # outer join with indicator: keys present in only one side are as interesting
    # as keys whose values disagree, and an inner join would hide them.
    joined = new_keyed.merge(shipped_keyed, on=key_columns, how="outer",
                             suffixes=("_new", "_ref"), indicator=True)

    print(f"  keys only in new: {(joined['_merge']=='left_only').sum():,}   "
          f"only in reference: {(joined['_merge']=='right_only').sum():,}")

    # Value differences are only defined where both sides have the key.
    in_both = joined[joined["_merge"] == "both"]
    # Count the two id differences separately. An ADM2_ID change means the row was
    # matched to a different district; an FNID-only change means the same district
    # was encoded into a different administrative era. The second is much less
    # alarming than the first.
    differing_ids = in_both[in_both["ADM2_ID_new"] != in_both["ADM2_ID_ref"]]
    differing_fnids = in_both[in_both["FNID_new"] != in_both["FNID_ref"]]
    print(f"  ADM2_ID differences: {len(differing_ids):,}")
    print(f"  FNID differences:    {len(differing_fnids):,}")

    if len(differing_ids):
        # Group the moves so a systematic remap reads as one line rather than
        # thousands — a whole district moving is one story, not N stories.
        most_common_moves = (differing_ids.groupby(["ADM2_ID_ref", "ADM2_ID_new"])
                             .size().sort_values(ascending=False).head(15))
        for (old_id, new_id), n_rows in most_common_moves.items():
            print(f"    {old_id} -> {new_id}   {n_rows:,} rows")


def district_notes(with_ids: pd.DataFrame) -> pd.Series:
    """The district file's `notes` column: short codes, joined with ";", empty for most rows.

    Added 2026-12-16 (Michael), with the release's one-notes-column design; every code is
    listed in the README's "Data notes".

      shared_id                  this row's ADM2_ID carries more than one source district name
                                 in this year. It happens when the source reports a new district
                                 before our list has it (two or more years early, or an old name
                                 alongside its new districts): the new district's rows are filed
                                 under the district it came from, e.g. Raipur, Baloda Bazar and
                                 Gariaband all under old Raipur (IN.ADM2.00686) in 2011. Every
                                 row of such an id-year carries it, the old name's rows too,
                                 because grouping by id is what it warns about. The stable
                                 statistics are unaffected: every part lies in the same group.
      suspected_defect:<code>    the same codes, resolved by the same rule, as stage 06b writes
                                 into the stable files (pipeline/suspected_defects.csv).
      whole_year_dated_as_rabi   a Whole Year row that stage 02 dated at the second year of its
                                 agricultural year, because its state files the crop only as Rabi
                                 or Summer (pipeline/_whole_year_rule.py; 2026-12-23, Michael). Its
                                 agricultural year is `Source Year`, its `Year` the year after.
                                 Same test as stage 06b's attach_dating, so both files mark the
                                 same rows; every such row carries it, with or without an ID.
    """
    resolved_id = with_ids["ADM2_ID"].notna() & (with_ids["ADM2_ID"] != DELIBERATELY_FILTERED)
    codes = pd.Series([[] for _ in range(len(with_ids))], index=with_ids.index, dtype=object)

    on_id = with_ids[resolved_id]
    names_per_id_year = on_id.groupby(["ADM2_ID", "Year"])["Admin 2"].transform("nunique")
    for row in names_per_id_year.index[names_per_id_year > 1]:
        codes[row].append("shared_id")

    # The defect resolver lives in stage 06b, which also applies it to the stable files;
    # loading it from there keeps one rule for both files.
    spec = importlib.util.spec_from_file_location(
        "release_format", Path(__file__).resolve().parent / "06b_release_format.py")
    release_format = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(release_format)
    defects = pd.read_csv(release_format.DEFECTS_DEFAULT, dtype=str)
    frame = (on_id[list(release_format.WITH_IDS_COLUMNS)]
             .rename(columns=release_format.WITH_IDS_COLUMNS))
    frame["year"] = frame["year"].astype(int)
    hits = release_format.resolve_defects(defects, frame, keep_rows=True)
    for row, code in sorted(set(zip(hits["row"], hits["code"]))):
        codes[row].append(release_format.DEFECT_NOTE_PREFIX + code)

    # Last, as in stage 06b: the dating code follows any defect codes.
    from _whole_year_rule import MARKER
    start = pd.to_numeric(with_ids["Source Year"].astype(str).str.slice(0, 4), errors="coerce")
    dated_as_rabi = (with_ids["Season"].astype(str).eq("Whole Year")
                     & (pd.to_numeric(with_ids["Year"], errors="coerce") == start + 1))
    for row in with_ids.index[dated_as_rabi]:
        codes[row].append(MARKER)

    notes = codes.map(lambda c: ";".join(c))
    print(f"  notes: {int(notes.str.contains('shared_id').sum()):,} rows shared_id, "
          f"{int(notes.str.contains(release_format.DEFECT_NOTE_PREFIX).sum()):,} rows "
          f"with a suspected_defect code, {int(dated_as_rabi.sum()):,} rows {MARKER}")
    return notes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root")
    parser.add_argument("--snapshots", default="out/03_admin_snapshots.csv",
                        help="output of stage 03: which districts existed when")
    parser.add_argument("--stats", default=None,
                        help="statistics to attach ids to. Defaults to the canonical "
                             "combined file from the data root; pass stage 02b's output "
                             "to pick up the CPCv2 codes and the merged crops.")
    parser.add_argument("--out-dir", default="out")
    parser.add_argument("--manifest", default="out/manifest.json")
    parser.add_argument("--compare", action="store_true",
                        help="diff against the shipped ag_stats_combined_fnid.csv")
    args = parser.parse_args()

    # Drop this stage's previous manifest entries before writing new ones,
    # so an output we stop producing cannot linger as a stale checksum.
    reset_stage(args.manifest, "04_attach_ids")

    # Locate the data. The root comes from --data-root, $STABLEBOUND_INDIA_DATA or
    # the clone's .data_root (pipeline/_paths.py); the returned `layout` says
    # whether it is the Zenodo deposit or the working tree, because the two
    # arrange their subdirectories differently.
    root, layout = resolve_root(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "04_matching").mkdir(exist_ok=True)
    print(f"data root: {root}  (layout: {layout})")

    # Resolve every input path up front, before any expensive reading, so a
    # missing file fails in a second rather than after a two-minute load.
    # `require` raises with a helpful message.
    stats_path = (Path(args.stats) if args.stats else
                  require("stats_combined", root, layout,
                          what="standardized DES statistics"))
    if args.stats and not stats_path.exists():
        raise SystemExit(f"--stats not found: {stats_path}")
    lineage_path = require("lineage_adm2", root, layout, what="canonical ADM2 lineage")
    name_change_path = require("name_change_log", root, layout,
                               what="canonical name-change log")
    baseline_path = require("baseline_1991", root, layout, what="1991 baseline")

    # Snapshots are this pipeline's own output rather than source data, so the
    # error names the stage to run instead of pointing at the data root.
    snapshots_path = Path(args.snapshots)
    if not snapshots_path.exists():
        raise SystemExit(
            f"snapshots not found: {snapshots_path}\n"
            "  run stage 03 first: python pipeline/03_build_snapshots.py"
        )

    print("loading...")
    # low_memory=False: the statistics file has mixed types in several columns and
    # pandas' chunked type inference would otherwise guess differently per chunk.
    stats = pd.read_csv(stats_path, low_memory=False)
    print(f"  stats: {len(stats):,} rows, "
          f"{int(stats['Year'].min())}-{int(stats['Year'].max())}")
    # Read the id columns as strings. They are zero-padded ("IN.ADM2.00475"), and
    # letting pandas infer would strip leading zeros on any all-numeric variant.
    snapshots = pd.read_csv(snapshots_path, dtype={"ADM1_ID": str, "ADM2_ID": str})
    print(f"  snapshots: {len(snapshots):,} rows, "
          f"{snapshots['YEAR'].min()}-{snapshots['YEAR'].max()}")

    # Read these two in their original UPPERCASE schema — that is what the India
    # matcher requires (see the parents-map check in attach_ids). build_code_map
    # lowercases its own copies for the generic package readers.
    lineage_events = pd.read_excel(lineage_path,
                                   dtype={"PARENT_ID": str, "CHILD_ID": str})
    name_changes = pd.read_excel(name_change_path)
    if "UNIT_ID" in name_changes.columns:
        name_changes["UNIT_ID"] = name_changes["UNIT_ID"].astype(str)
    print(f"  lineage: {len(lineage_events):,} events   "
          f"name changes: {len(name_changes):,}")

    # Step 1 of 2: work out WHICH district each row refers to.
    print("matching...")
    stats, unmatched, ancestor_diagnostics = attach_ids(
        stats, snapshots, name_changes, lineage_events)

    # Step 2 of 2: build the table that turns (district id, year) into an FNID.
    # This is independent of the matching above — it describes the administrative
    # map itself, not the statistics — so it could run first; it runs second only
    # because the matching output is the more interesting thing to see printed.
    print("building code map...")
    code_map = build_code_map(lineage_events, name_changes, baseline_path)
    # 'SS' is the two-digit origin-state field inside the FNID encoding. Its
    # distinct count is a cheap sanity check: it should be about 32, the number of
    # states in the 1991 baseline, and a sharp drop means the encoding lost states.
    print(f"  {len(code_map):,} units, {code_map['SS'].nunique()} origin states")
    code_map_path = out_dir / "04_matching" / "code_map.csv"
    code_map.to_csv(code_map_path, index=False)
    # `record` writes this file's sha256 into out/manifest.json, so a later run can
    # be compared to this one without re-deriving anything.
    record(code_map_path, args.manifest, stage="04_attach_ids")

    print("assigning FNIDs...")
    # Only genuinely matched rows can be encoded. Filtered and unmatched rows keep
    # an empty FNID and are carried through rather than deleted here, so that the
    # decision to drop them stays visible in stage 05 instead of happening twice.
    is_resolved = stats["ADM2_ID"].notna() & (stats["ADM2_ID"] != DELIBERATELY_FILTERED)
    resolved = assign_fnids(stats[is_resolved].copy(), code_map, iso=ISO_CODE,
                            level=ADMIN_LEVEL, year_col="Year", unit_id_col="ADM2_ID",
                            fnid_col="FNID")
    unresolved = stats[~is_resolved].copy()
    unresolved["FNID"] = ""

    # sort_index() restores the original row order after the split above, so the
    # output is comparable row-for-row with the input and with previous runs.
    with_ids = pd.concat([resolved, unresolved], ignore_index=False).sort_index()
    column_order = ([c for c in stats.columns if c not in ("ADM2_ID", "FNID")]
                    + ["ADM2_ID", "FNID"])
    with_ids = with_ids.reindex(columns=column_order)
    with_ids["notes"] = district_notes(with_ids)

    out_path = out_dir / "04_crop_stats_with_ids.csv"
    with_ids.to_csv(out_path, index=False)
    record(out_path, args.manifest, stage="04_attach_ids")
    print(f"  wrote {out_path} ({len(with_ids):,} rows, "
          f"{(with_ids['FNID'].astype(str) != '').sum():,} with an FNID, "
          f"{with_ids['FNID'].nunique():,} distinct)")

    # Write the failures out, not just their count. `best_candidate` and `score`
    # are what make a near-miss diagnosable: a score of 0.73 against a plausible
    # name is a threshold problem, while "no_ancestor" means the name matched and
    # the year check rejected it. 
    
    unmatched_path = out_dir / "04_matching" / "unmatched.csv"
    pd.DataFrame(unmatched,
                 columns=["Admin 1", "Admin 2", "Year", "parsed_name",
                          "best_candidate", "score"]).to_csv(unmatched_path, index=False)
    record(unmatched_path, args.manifest, stage="04_attach_ids")

    # The full crosswalk with its match rule: one row per (state, district name,
    # year) as it appears in the statistics, the id it was attached to, the
    # snapshot name it matched, and the ladder rung that fired (plus any
    # `+ancestor_walk` / `+ambiguous_pick_earliest` tag from year validation).
    match_log_path = out_dir / "04_matching" / "match_log.csv"
    (attach_ids.match_log
     .rename(columns={"stats_state": "Admin 1", "stats_district": "Admin 2",
                      "year": "Year", "adm2_id": "ADM2_ID"})
     .sort_values(["Admin 1", "Admin 2", "Year"], kind="mergesort")
     .to_csv(match_log_path, index=False))
    record(match_log_path, args.manifest, stage="04_attach_ids")
    print(f"  wrote {match_log_path.name} ({len(attach_ids.match_log):,} name-year rows "
          f"with the match rule that resolved each)")
    if unmatched:
        print(f"  wrote {unmatched_path.name} ({len(unmatched)} triples)"
              f"  <- these rows are DROPPED by stage 05; check them")
    else:
        print(f"  wrote {unmatched_path.name} (empty: every district matched)")

    # Split the ancestor-walk diagnostics into two files by outcome, because they
    # mean opposite things: "ambiguous" rows were KEPT (the walk chose the earliest
    # candidate) and "no_ancestor" rows were DROPPED. Mixing them in one file
    # invites reading a kept row as a lost one.
    if ancestor_diagnostics:
        diagnostics = pd.DataFrame(ancestor_diagnostics)
        for status, filename in [("ambiguous_picked_earliest", "ambiguous_ancestor.csv"),
                                 ("no_ancestor_dropped", "zero_ancestor.csv")]:
            rows_with_status = diagnostics[diagnostics["status"] == status]
            # Written even when empty, for the reason given above: a stale
            # zero_ancestor.csv claiming a dropped district is worse than an
            # empty one saying none were dropped.
            diagnostic_path = out_dir / "04_matching" / filename
            rows_with_status.to_csv(diagnostic_path, index=False)
            record(diagnostic_path, args.manifest, stage="04_attach_ids")
            print(f"  wrote {diagnostic_path.name} ({len(rows_with_status)} rows)")

    if args.compare:
        print("\ncomparing against the published copy:")
        compare(with_ids, reference_for("04", root, layout))
    return 0


if __name__ == "__main__":
    sys.exit(main())
