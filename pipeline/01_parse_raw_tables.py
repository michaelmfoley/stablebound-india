"""Stage 01 — read the raw Ministry crop tables and standardize them into one file.

India's Directorate of Economics and Statistics (DESAGRI) publishes district crop statistics as downloadable tables. 
We downloaded ~3-4 crops of data per file. Each is a wide table: districts down the side, years across the top, 
one block per crop and measure. Each file has to be un-pivoted ("restacked") before the twelve can be joined, 
because they do not share a column layout.

WHAT THIS STAGE DOES
--------------------
For each file, in a fixed order:

    read_file      parse the HTML table
    restack        wide -> long (one row per district-year-crop-season)
    convert_units  the source mixes tonnes/quintals and hectares/'000 hectares
    renaming       source column names -> this dataset's schema
    merge_tables   fold into the accumulating result

INPUT    the directory of raw .xls tables, from the data root
OUTPUT   out/01_crop_stats_parsed.csv

Runtime is roughly 2.5 minutes for ~340 MB of HTML.

    python pipeline/01_parse_raw_tables.py
    python pipeline/01_parse_raw_tables.py --limit 2      # smoke test
    python pipeline/01_parse_raw_tables.py --compare
"""

from __future__ import annotations

import argparse
import glob
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

# The extracted notebook code calls read_html on a literal string and uses the
# pre-2.1 stack(). Both are deprecated, and both warn once per crop family, which
# buries the progress output under 36 identical messages. Silenced here rather
# than in _standardize.py so that file stays a clean diff against its origin.
warnings.filterwarnings("ignore", category=FutureWarning, module="_standardize")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import path_for, record, reset_stage, resolve_root  # noqa: E402
from _standardize import convert_units, merge_tables, read_file, renaming, restack  # noqa: E402

#: The columns that identify one observation. Used only by --compare here, but it
#: is the same key merge_tables de-duplicates on, which is why order matters.
OBSERVATION_KEY = ["Admin 1", "Admin 2", "Year", "Source crop", "Season"]

#: The column --compare checks values on. Area is populated for nearly every row,
#: so a difference here is a real difference rather than two missing values.
COMPARISON_COLUMN = "Area Planted: ha"


def standardize(raw_dir: Path, limit: int | None = None) -> pd.DataFrame:
    """Parse every raw crop family and merge them into one long-form frame.

    """
    files = sorted(glob.glob(str(raw_dir / "*.xls")))
    if not files:
        raise SystemExit(f"no .xls files in {raw_dir}")
    # --limit exists so a change can be smoke-tested in seconds instead of the 2.5
    # minutes it takes to run the whole thing. A limited run deliberately does not write a manifest entry,
    # because its output is a fragment and must not be mistaken for a full one.
    if limit:
        files = files[:limit]
    print(f"  {len(files)} raw families in {raw_dir}")

    #Set up the final dataframe to hold all the merged data
    merged: pd.DataFrame | None = None

    for file_number, path in enumerate(files, 1):
        # The family name is the set of crops in each of the raw tables, e.g. "Cereals" or "Pulses". It is used in progress output only.
        family_name = Path(path).stem
        started_at = time.time()
        # The four-step chain: parse -> wide-to-long -> fix units -> rename columns.
        family = renaming(convert_units(restack(read_file(path))))
        # First family of crops seeds the table and the rest fold into it
        merged = family if merged is None else merge_tables(merged, family)
        # Per-family progress with a running total, because a silent 2.5-minute
        # stage is indistinguishable from a hung one.
        print(f"  [{file_number:>2}/{len(files)}] {family_name:<48} "
              f"{len(family):>8,} rows  total {len(merged):>9,}  "
              f"({time.time() - started_at:.0f}s)")
    return merged


def compare(new: pd.DataFrame, reference: Path) -> None:
    """Compare the results against a canonical previously-built file.

    EXPECT LARGE DIFFERENCES, AND THEY ARE NOT A FAULT. Measured 2026-09-02:

        keys only in new: 19,373   only in reference: 19,373
        'Area Planted: ha' differences on shared keys: 98,097 of 346,616

    `Year` is part of the comparison key, and this pipeline changed what `Year`
    MEANS on 2026-08-27 (harvest year, so Rabi and Summer moved to Y+1). The
    reference predates that. So a "shared" key like (Bihar, Patna, 2015, Rice,
    Rabi) refers to agricultural 2015-16 in the reference and 2014-15 here --
    the same label on different observations.

    Verified 2026-09-02: 100.0% of the 98,097 differences are Rabi or Summer.
    Kharif, Autumn, Winter and Whole Year show **0 differences across 242,297
    shared keys**. Stage 01 still reproduces the reference exactly wherever the
    year convention did not change.
    """
    if not reference.exists():
        print(f"  no reference at {reference}")
        return
    canonical = pd.read_csv(reference, low_memory=False)
    print(f"  reference: {reference.name}  ({len(canonical):,} rows)   "
          f"new: {len(new):,} rows")

    # Both files need the full key for the comparison to mean anything.
    missing_columns = [c for c in OBSERVATION_KEY
                       if c not in new.columns or c not in canonical.columns]
    if missing_columns:
        print(f"  cannot align, missing key columns: {missing_columns}")
        return

    # astype(str) so an int/float difference in Year does not read as a real
    # difference on every row; drop_duplicates so the merge cannot fan out.
    new_keys = new[OBSERVATION_KEY].astype(str).drop_duplicates()
    canonical_keys = canonical[OBSERVATION_KEY].astype(str).drop_duplicates()
    joined = new_keys.merge(canonical_keys, on=OBSERVATION_KEY, how="outer",
                            indicator=True)
    print(f"  keys only in new: {int((joined['_merge']=='left_only').sum()):,}   "
          f"only in reference: {int((joined['_merge']=='right_only').sum()):,}")

    # Having established which observations both files contain, check whether they
    # agree on the numbers. This is the part that catches a changed parse.
    if COMPARISON_COLUMN not in new.columns or COMPARISON_COLUMN not in canonical.columns:
        return
    key_types = {column: str for column in OBSERVATION_KEY}
    new_values = (new[OBSERVATION_KEY + [COMPARISON_COLUMN]]
                  .astype(key_types).drop_duplicates(OBSERVATION_KEY))
    canonical_values = (canonical[OBSERVATION_KEY + [COMPARISON_COLUMN]]
                        .astype(key_types).drop_duplicates(OBSERVATION_KEY))
    shared = new_values.merge(canonical_values, on=OBSERVATION_KEY,
                              suffixes=("_new", "_ref"))
    # round(2) — these are hectares parsed from text, and a difference in the
    # third decimal place is float representation, not a changed value.
    differing = shared[~pd.to_numeric(shared[f"{COMPARISON_COLUMN}_new"],
                                      errors="coerce").round(2).eq(
        pd.to_numeric(shared[f"{COMPARISON_COLUMN}_ref"], errors="coerce").round(2))]
    print(f"  '{COMPARISON_COLUMN}' differences on shared keys: "
          f"{len(differing):,} of {len(shared):,}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # The data root is the top-level directory of the stablebound-india repo. It is used to locate the raw .xls files and the canonical reference file.
    parser.add_argument("--data-root")
    #Points to where the raw .xls files are. If not specified, defaults to the data root's.
    parser.add_argument("--raw-dir", default=None,
                        help="directory of raw .xls tables; defaults to the data root's")
    #Specify output file and manifest paths
    parser.add_argument("--out", default="out/01_crop_stats_parsed.csv")
    parser.add_argument("--manifest", default="out/manifest.json")
    parser.add_argument("--limit", type=int,
                        help="parse only the first N families (smoke test)")
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()

    # Drop this stage's previous manifest entries before writing new ones,
    # so an output we stop producing cannot linger as a stale entry
    reset_stage(args.manifest, "01_parse_raw_tables")

    # Resolve the data root and layout, and print them for confirmation. The layout is used to locate the raw .xls files and the canonical reference file.
    root, layout = resolve_root(args.data_root)
    print(f"data root: {root}  (layout: {layout})")

    # Locate the raw .xls files. If --raw-dir is not specified, use the data root's default location. If the directory does not exist, exit with an error message.
    raw_dir = (Path(args.raw_dir) if args.raw_dir
               else path_for("stats_raw_dir", root, layout))
    if not raw_dir.is_dir():
        raise SystemExit(f"raw directory not found: {raw_dir}\n  pass --raw-dir")

    # Parse the raw .xls files and standardize them into one long-form DataFrame. Print progress and timing information. Write the resulting DataFrame to a CSV file. 
    # If --limit is not specified, record the output in the manifest. If --compare is specified, compare the new output against a canonical reference file.
    print("parsing raw families...")
    started_at = time.time()
    parsed = standardize(raw_dir, limit=args.limit)
    print(f"  done in {time.time() - started_at:.0f}s -> {len(parsed):,} rows, "
          f"years {parsed['Year'].min()}-{parsed['Year'].max()}")

    # Write the parsed DataFrame to a CSV file. Create the parent directory if it does not exist. Record the output in the manifest if --limit is not specified. 
    # Print a message indicating where the output was written.
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    parsed.to_csv(out_path, index=False)
    # Only checksum a COMPLETE parse. Recording a --limit run would put the
    # checksum of a fragment into the manifest under the full output's name.
    if not args.limit:
        record(out_path, args.manifest, stage="01_parse_raw_tables")
    print(f"wrote {out_path}")

    # If --compare is specified, compare the new output against a canonical reference file. 
    # Right now, this is hardcoded in. Change this path if a canonical reference file is somewhere else.
    if args.compare:
        print("\ncomparing against the canonical raw-derived file:")
        compare(parsed, root / ("Subnational_Yield_Database/data/processed/IND/"
                                "ag_stats_final_021326.csv"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
