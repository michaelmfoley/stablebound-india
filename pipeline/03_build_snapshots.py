"""Stage 03 — work out which districts existed in each year, and what they were called.

WHAT A SNAPSHOT IS
------------------
A snapshot is the answer to "what did India's district map look like in year N?"
— one row per district that existed that year, carrying its id, its name as of that year, 
and the state it belonged to at the time.

All three can change: a district can be renamed (Gurgaon -> Gurugram), a state can be renamed (Orissa ->
Odisha, Uttaranchal -> Uttarakhand), and a district can be moved between states. Stage 04 matches statistics 
rows to districts on (district name, state name, year), so a snapshot that reports the wrong-era name makes 
that match fail silently.

The lineage — the record of splits, merges and renames — is the input. This stage
walks it once per year and writes the result out.

    python pipeline/03_build_snapshots.py --out out/03_admin_snapshots.csv
    python pipeline/03_build_snapshots.py --compare-legacy   # diff vs the old files
"""

from __future__ import annotations

import argparse
import glob
import re
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import record, require, reset_stage, resolve_root  # noqa: E402

import stablebound as sb  # noqa: E402
from stablebound.lineage import _name_of_unit_in_year  # noqa: E402
from stablebound.snapshot import build_snapshot  # noqa: E402

OUT_COLUMNS = ["YEAR", "ADM1_ID", "ADM1_NAME", "ADM2_ID", "ADM2_NAME", "Alias"]

#: Columns --compare-legacy checks.
COMPARED_COLUMNS = ["ADM2_NAME", "ADM1_NAME", "ADM1_ID"]

# The canonical hand-authored files use an uppercase schema; the package reads a
# lowercase one. stablebound/regression/india/bundle_data.py performs the same
# mapping when it builds the wheel's bundled copies. It is repeated here rather
# than imported because that script lives in the stablebound repo's dev tooling,
# which this repo does not depend on -- if the two ever disagree, bundle_data.py
# is authoritative and this should be corrected to match.
_NAME_CHANGE_LOG_RENAME = {
    "CHANGE_YEAR": "event_year", "LEVEL": "level", "UNIT_ID": "unit_id",
    "OLD_OFFICIAL_NAME": "old_name", "NEW_OFFICIAL_NAME": "new_name",
}


def _normalize(lineage_path: Path, name_change_path: Path,
               temp_dir: Path) -> tuple[Path, Path]:
    """Write package-schema copies of the canonical inputs into `temp_dir`.

    The package's readers take file paths, not DataFrames, which is why this
    round-trips through temporary CSVs rather than passing frames directly.
    """
    lineage = pd.read_excel(lineage_path, dtype={"PARENT_ID": str, "CHILD_ID": str})

    # Exact duplicate events are source data-entry repetitions; left in, they
    # double-count a district's ancestry when the graph is built.
    n_before = len(lineage)
    lineage = lineage.drop_duplicates(
        subset=["EVENT_YEAR", "EVENT_TYPE", "PARENT_ID", "CHILD_ID"], keep="first")
    if len(lineage) != n_before:
        print(f"  note: dropped {n_before - len(lineage)} duplicate event row(s)")

    # The package's readers expect lowercase column names, and the canonical files are uppercase.
    lineage.columns = [c.lower() for c in lineage.columns]
    lineage_out = temp_dir / "lineage.csv"
    lineage.to_csv(lineage_out, index=False)

    name_changes = pd.read_excel(name_change_path).rename(columns=_NAME_CHANGE_LOG_RENAME)
    # String ids: these are zero-padded and pandas would strip leading zeros.
    name_changes["unit_id"] = name_changes["unit_id"].astype(str)
    name_change_out = temp_dir / "name_change_log.csv"
    name_changes[["event_year", "unit_id", "old_name",
                  "new_name"]].to_csv(name_change_out, index=False)
    return lineage_out, name_change_out


def _field_in_year(graph, unit: str, year: int, child_col: str, parent_col: str):
    """Read an event column for `unit` as it stood in `year`.

    Mirrors `stablebound.lineage._name_of_unit_in_year` — latest past event first,
    earliest future event where the unit is a parent second — but parameterised by
    column. The package exposes a lookup for the coarse (state) NAME but not the 
    coarse ID, and the two must come from the same event row, or a district ends 
    up with a state name that contradicts its state id.
    """
    events = graph.events
    if child_col not in events.columns and parent_col not in events.columns:
        return None

    def first_non_null(*values):
        """First value that is not None, not NaN, and not blank."""
        for value in values:
            if (value is not None
                    and not (isinstance(value, float) and pd.isna(value))
                    and str(value).strip()):
                return str(value)
        return None

    # Consider only events that actually carry a value in these columns.
    has_value = events[child_col].notna() if child_col in events.columns else False
    if parent_col in events.columns:
        has_value = has_value | events[parent_col].notna()
    events = events[has_value]

    # Preferred: the most recent event before `year` that involved this unit.
    past_events = events[(events["event_year"] < year)
                         & ((events["parent_id"] == unit) | (events["child_id"] == unit))]
    if len(past_events) > 0:
        latest = past_events.loc[past_events["event_year"].idxmax()]
        # Read the side of the event this unit was on: as a child, its own value
        # is in the child column; as a parent, in the parent column.
        if latest["child_id"] == unit:
            return first_non_null(latest.get(child_col), latest.get(parent_col))
        return first_non_null(latest.get(parent_col), latest.get(child_col))

    # Fallback: a unit that has no history yet, but is a parent in some future
    # event, carried that event's parent value before it happened.
    future_events = events[(events["event_year"] >= year) & (events["parent_id"] == unit)]
    if len(future_events) > 0:
        earliest = events.loc[future_events["event_year"].idxmin()]
        return first_non_null(earliest.get(parent_col))
    return None


def _adm1_rename_table(name_change_path: Path) -> dict[str, list[tuple[int, str, str]]]:
    """Build {state id: [(change_year, old_name, new_name), ...]}, sorted by year.

    The state-level rows of the name-change log never reach the lineage's coarse
    columns: merge_name_changes() keys renames by unit_id, and an `IN.ADM1.*` id
    matches no ADM2 unit. So Orissa stays "Orissa" and Uttaranchal stays
    "Uttaranchal" in the lineage's `*_coarse_name` fields no matter what the log
    says. This table is how they get applied.

    Four renames are affected — Delhi (1992), Pondicherry U.T. (2006), Uttaranchal
    (2007), Orissa (2011) — covering 985 snapshot rows. Getting them wrong breaks
    the FNID matcher outright, because it keys on (district, state) and a
    statistics row filed under "Odisha" will not find a snapshot row saying
    "Orissa".
    """
    name_changes = pd.read_excel(name_change_path)
    # Keep state-level rows only; district renames are handled by the package.
    name_changes = name_changes[
        name_changes["UNIT_ID"].astype(str).str.contains(r"IN\.ADM1\.")]

    renames_by_state: dict[str, list[tuple[int, str, str]]] = {}
    for _, row in name_changes.iterrows():
        renames_by_state.setdefault(str(row["UNIT_ID"]), []).append(
            (int(row["CHANGE_YEAR"]), str(row["OLD_OFFICIAL_NAME"]),
             str(row["NEW_OFFICIAL_NAME"])))
    # Sort so "the newest rename already in force" is simply the last match.
    for rename_list in renames_by_state.values():
        rename_list.sort()
    return renames_by_state


def _adm1_name_in_year(adm1_id: str | None, year: int, fallback: str | None,
                       renames_by_state: dict[str, list[tuple[int, str, str]]]) -> str | None:
    """Return the state's name as of `year`, applying any state-level renames.

    Uses the same year+1 convention as unit names: a rename dated Y is in force
    from Y+1 onward, so the comparison is strictly less-than.
    """
    changes = renames_by_state.get(str(adm1_id)) if adm1_id else None
    if not changes:
        return fallback
    already_applied = [change for change in changes if change[0] < year]
    if already_applied:
        return already_applied[-1][2]     # newest name already in force
    return changes[0][1]                  # before any rename: the original name


def build(root: Path, layout: str, start: int, end: int) -> pd.DataFrame:
    """Walk the lineage once per year and return one long snapshot frame."""
    lineage_path = require("lineage_adm2", root, layout, what="canonical ADM2 lineage")
    baseline_path = require("baseline_1991", root, layout, what="1991 baseline snapshot")
    name_change_path = require("name_change_log", root, layout,
                               what="canonical name-change log")

    # The canonical baseline carries three things the package has no concept of —
    # the ADM1 columns and Alias — so read it directly for those, and let the
    # package use its own bundled copy (bundle_data.py keeps the two in sync).
    # These four dicts are the fallbacks used wherever the lineage walk finds
    # nothing, i.e. for a district that never appears in any event.
    baseline = pd.read_csv(baseline_path, dtype=str)
    alias_by_unit = dict(zip(baseline["ADM2_ID"], baseline["Alias"]))
    baseline_state_id = dict(zip(baseline["ADM2_ID"], baseline["ADM1_ID"]))
    baseline_state_name = dict(zip(baseline["ADM2_ID"], baseline["ADM1_NAME"]))
    baseline_district_name = dict(zip(baseline["ADM2_ID"], baseline["ADM2_NAME"]))

    temp_dir = Path(tempfile.mkdtemp(prefix="sbi_snap_"))
    normalized_lineage, normalized_name_changes = _normalize(
        lineage_path, name_change_path, temp_dir)
    graph = sb.Lineage("IN", relationship_table_path=normalized_lineage,
                       name_change_log_path=normalized_name_changes).lineage

    # Districts present in 1991 must appear even in years where no event mentions
    # them, so they are passed to build_snapshot as additional_units.
    baseline_unit_ids = set(baseline["ADM2_ID"])
    state_renames = _adm1_rename_table(name_change_path)

    rows = []
    for year in range(start, end + 1):
        # sorted() so the output row order is deterministic across runs — a set's
        # iteration order is not stable, and the file is checksummed.
        for unit_id in sorted(build_snapshot(graph, year,
                                             additional_units=baseline_unit_ids)):
            state_id = (_field_in_year(graph, unit_id, year,
                                       "child_coarse_id", "parent_coarse_id")
                        or baseline_state_id.get(unit_id))
            # _field_in_year rather than the package's _coarse_name_of_unit_in_year,
            # so the state name and the state id come from the same event row.
            # See the note in that function.
            state_name = (_field_in_year(graph, unit_id, year,
                                         "child_coarse_name", "parent_coarse_name")
                          or baseline_state_name.get(unit_id))
            rows.append({
                "YEAR": year,
                "ADM1_ID": state_id,
                "ADM1_NAME": _adm1_name_in_year(state_id, year, state_name, state_renames),
                "ADM2_ID": unit_id,
                "ADM2_NAME": (_name_of_unit_in_year(graph, unit_id, year)
                              or baseline_district_name.get(unit_id)),
                "Alias": alias_by_unit.get(unit_id),
            })
    return pd.DataFrame(rows, columns=OUT_COLUMNS)


def compare_legacy(new: pd.DataFrame, root: Path, layout: str) -> int:
    """Diff against the legacy cumulative files. Returns the difference count.

    The legacy set is stale BY DESIGN — it predates the July/August corrections —
    so differences are expected. The point is that they should be only the KNOWN
    ones. An unexplained difference means the rewrite changed something it should
    not have.
    """
    pattern = str(root / (
        "data/india/boundaries/relationship_table/admin_snapshots/admin_snapshot_*_test.csv"
    ))
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"  no legacy files at {pattern}")
        return -1

    # Each legacy file is cumulative from 1991, so the newest one alone covers the
    # whole series — no need to read, let alone concatenate, all 34.
    newest_path = max(files, key=lambda f: int(re.search(r"(\d{4})", Path(f).name).group(1)))
    legacy = pd.read_csv(newest_path, dtype=str)
    print(f"  legacy reference: {Path(newest_path).name}  ({len(legacy):,} rows)")

    key = ["YEAR", "ADM2_ID"]
    # astype(str) so a year read as int on one side and str on the other does not
    # register as a difference on every row. The legacy files carry duplicate
    # (year, unit) rows, so de-duplicate both sides before aligning.
    produced = new.astype(str)[key + COMPARED_COLUMNS].drop_duplicates(key)
    legacy_keyed = legacy.astype(str)[key + COMPARED_COLUMNS].drop_duplicates(key)
    n_legacy_duplicates = len(legacy) - len(legacy_keyed)
    if n_legacy_duplicates:
        print(f"  note: legacy file had {n_legacy_duplicates:,} duplicate (year, unit) row(s)")

    joined = produced.merge(legacy_keyed, on=key, how="outer",
                            suffixes=("_new", "_legacy"), indicator=True)
    print(f"  rows only in new:    {int((joined['_merge'] == 'left_only').sum()):,}")
    print(f"  rows only in legacy: {int((joined['_merge'] == 'right_only').sum()):,}")
    in_both = joined[joined["_merge"] == "both"]

    n_differences = 0
    for column in COMPARED_COLUMNS:
        differing = in_both[in_both[f"{column}_new"] != in_both[f"{column}_legacy"]]
        n_differences += len(differing)
        print(f"  {column} differences: {len(differing):,}")
        # Group so one district changing across 20 years prints as one line with a
        # year range, rather than 20 separate lines.
        for (unit_id, legacy_value, new_value), group in differing.groupby(
                ["ADM2_ID", f"{column}_legacy", f"{column}_new"]):
            years = sorted(int(y) for y in group["YEAR"])
            print(f"    {unit_id}  {legacy_value} -> {new_value:<28} "
                  f"years {years[0]}-{years[-1]} ({len(years)})")
    return n_differences


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root")
    parser.add_argument("--out", default="out/03_admin_snapshots.csv")
    parser.add_argument("--manifest", default="out/manifest.json")
    parser.add_argument("--start-year", type=int, default=1991)
    parser.add_argument("--end-year", type=int, default=2025)
    parser.add_argument("--compare-legacy", action="store_true",
                        help="diff the result against the legacy cumulative files")
    args = parser.parse_args()

    # Drop this stage's previous manifest entries before writing new ones,
    # so an output we stop producing cannot linger as a stale checksum.
    reset_stage(args.manifest, "03_build_snapshots")

    root, layout = resolve_root(args.data_root)
    print(f"data root: {root}  (layout: {layout})")

    snapshots = build(root, layout, args.start_year, args.end_year)
    print(f"built {len(snapshots):,} rows, {args.start_year}-{args.end_year}, "
          f"{snapshots['ADM2_ID'].nunique():,} distinct units")

    # A missing name or state id is not fatal — the row still carries its id — but
    # it will fail to match in stage 04, so it is worth seeing immediately.
    for column in ("ADM1_ID", "ADM1_NAME", "ADM2_NAME"):
        n_missing = snapshots[column].isna().sum()
        if n_missing:
            print(f"  warning: {n_missing:,} rows have no {column}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    snapshots.to_csv(out_path, index=False)
    record(out_path, args.manifest, stage="03_build_snapshots")
    print(f"wrote {out_path}")

    if args.compare_legacy:
        print("\ncomparing against legacy cumulative snapshots:")
        compare_legacy(snapshots, root, layout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
