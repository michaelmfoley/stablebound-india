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
"""

from __future__ import annotations

import argparse
import glob
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

# Silence the warnings about FutureWarning that do not affect this pipeline. The _standardize module is a local one, so we can filter on it.
warnings.filterwarnings("ignore", category=FutureWarning, module="_standardize")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import path_for, record, reset_stage, resolve_root  # noqa: E402
from _standardize import convert_units, merge_tables, read_file, renaming, restack  # noqa: E402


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
    # If --limit is not specified, record the output in the manifest. 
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
    # Only checksum a complete parse. Recording a --limit run would put the
    # checksum of a fragment into the manifest under the full output's name.
    if not args.limit:
        record(out_path, args.manifest, stage="01_parse_raw_tables")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    sys.exit(main())
