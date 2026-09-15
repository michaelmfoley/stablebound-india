"""Base-year trade-off: how many data points each base year's stable product carries.

WHY
---
A stable polygon built for base year B is valid from B onward. A later base year gives a
finer mesh (fewer districts have to be pooled, because fewer changes lie ahead) and a
shorter record. The manuscript's Usage Notes say so in words; a co-author asked
(2026-09-15) for the number behind it: for every base year, the count of data points in
the product built at that year. That count is not polygons times years. Pooling changes
which cells exist (a merged group reports where its constituents did, once), and the
crops reported change over the years, so the only way to get it is to build every
product and count.

HOW
---
For each base year in [first, last] this runs `pipeline/06_harmonize.py --base-year B`
into its own folder with its own manifest (`out/06_base_year/manifest.json`), so the
shipped product's `out/manifest.json` is never touched, and skips base years whose
`stats_aggregated.csv` already exists unless --refresh. It then counts, per base year:

  n_data_points            area + production rows (the NstabilizedRows definition)
  n_area_rows, n_production_rows, n_yield_rows
  n_polygons_with_stats    distinct stable_id carrying any row
  n_polygons_ordinary      the same without late-reporting-only polygons (NstableGroupsWithData)
  n_merged_polygons        polygons pooling more than one district
  n_stable_groups_at_base  the geometry's count, from the package's summary.json
  n_modern_units, n_matched_units   the reference shapefile's features, and those matched to a unit
  n_years                  last - B + 1
  n_data_points_base_mesh  the FIRST base year's product restricted to years >= B, so the
                           gain from the finer mesh can be told from the loss of years

OUTPUT   out/06_base_year/<B>/ (one stage-06 run each), base_year_tradeoff.csv and .json
         (read by figures/fig12_base_year_tradeoff.py and pipeline/07_paper_stats.py)

    python analysis/base_year_tradeoff.py                    # 1997-2022, about 35 s per base year
    python analysis/base_year_tradeoff.py --summarise-only   # recount from the runs on disk
    python analysis/base_year_tradeoff.py --first 2005 --last 2015

Do not run while `make figures` is running stage 06: both import the same prepared inputs
(read only), which is harmless, but the timing numbers in the logs would be meaningless.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "pipeline"))
from _window import BASE_YEAR, RELEASE_END  # noqa: E402

STAGE06 = REPO / "pipeline" / "06_harmonize.py"
OUT = REPO / "out" / "06_base_year"
SUMMARY_CSV = OUT / "base_year_tradeoff.csv"
SUMMARY_JSON = OUT / "base_year_tradeoff.json"

COUNT_COLUMNS = ["base_year", "n_years", "n_data_points", "n_area_rows", "n_production_rows",
                 "n_yield_rows", "n_rows_total", "n_late_rows", "n_polygons_with_stats",
                 "n_polygons_ordinary", "n_merged_polygons", "n_stable_groups_at_base",
                 "n_modern_units", "n_matched_units", "n_data_points_base_mesh"]


def run_stage06(base_year: int, out_dir: Path, python: str, refresh: bool) -> float:
    """Run stage 06 for one base year into out_dir; return the wall time (0 if skipped)."""
    if (out_dir / "stats_aggregated.csv").exists() and not refresh:
        return 0.0
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with open(out_dir / "run.log", "w") as log:
        subprocess.run([python, str(STAGE06), "--base-year", str(base_year),
                        "--out-dir", str(out_dir), "--manifest", str(OUT / "manifest.json")],
                       cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=True)
    return time.time() - started


def count_product(stats: pd.DataFrame) -> dict:
    """Count one stable product's rows and polygons (the definitions of 07_paper_stats.py)."""
    variable = stats["variable"].astype(str)
    is_area = variable.str.endswith("_area_ha")
    is_prod = variable.str.endswith("_production_mt")
    is_yield = variable.str.endswith("_yield_mt_ha")
    late = stats["late_reporting"].astype(str).str.lower().eq("true")
    constituents = stats.groupby("stable_id")["n_constituents"].max()
    return {
        "n_data_points": int((is_area | is_prod).sum()),
        "n_area_rows": int(is_area.sum()),
        "n_production_rows": int(is_prod.sum()),
        "n_yield_rows": int(is_yield.sum()),
        "n_rows_total": int(len(stats)),
        "n_late_rows": int(late.sum()),
        "n_polygons_with_stats": int(stats["stable_id"].nunique()),
        "n_polygons_ordinary": int(stats.loc[~late, "stable_id"].nunique()),
        "n_merged_polygons": int((constituents > 1).sum()),
    }


def read_product(out_dir: Path) -> pd.DataFrame:
    return pd.read_csv(out_dir / "stats_aggregated.csv",
                       usecols=["year", "variable", "stable_id", "n_constituents", "late_reporting"],
                       low_memory=False)


def summarise(first: int, last: int, end_year: int) -> pd.DataFrame:
    """One row per base year from the runs on disk; fails on a missing run."""
    reference = read_product(OUT / str(first))          # the coarsest mesh, restricted per row below
    ref_variable = reference["variable"].astype(str)
    ref_is_point = ref_variable.str.endswith("_area_ha") | ref_variable.str.endswith("_production_mt")
    rows = []
    for base_year in range(first, last + 1):
        out_dir = OUT / str(base_year)
        if not (out_dir / "stats_aggregated.csv").exists():
            raise SystemExit(f"no stage-06 run for base year {base_year} in {out_dir}; "
                             "run without --summarise-only")
        stats = read_product(out_dir)
        summary = json.loads((out_dir / "summary.json").read_text())
        counted = count_product(stats)
        years = stats["year"].astype(int)
        assert years.min() == base_year and years.max() == end_year, (
            f"base year {base_year}: years run {years.min()}-{years.max()}, expected {base_year}-{end_year}")
        rows.append({
            "base_year": base_year,
            "n_years": end_year - base_year + 1,
            **counted,
            "n_stable_groups_at_base": int(summary["n_stable_groups_at_base"]),
            "n_modern_units": int(summary["n_modern_units"]),
            # The shapefile's features less the ones no relationship-table unit matched (NdistrictsTwentyTwentyFour).
            "n_matched_units": int(summary["n_modern_units"]) - int(summary.get("n_unmatched_features", 0)),
            "n_data_points_base_mesh": int((ref_is_point & (reference["year"] >= base_year)).sum()),
        })
        print(f"  {base_year}: {counted['n_data_points']:>9,} data points  "
              f"{counted['n_polygons_with_stats']:>4} polygons  {end_year - base_year + 1:>2} years")
    table = pd.DataFrame(rows)[COUNT_COLUMNS]
    # The geometry can only get finer with a later base year (fewer changes ahead to pool).
    # The count CARRYING statistics need not: a polygon whose only data fall before the
    # base year drops out (547 at 1999, 544 at 2000, 543 at 2001 on the India record).
    assert table["n_stable_groups_at_base"].is_monotonic_increasing, table["n_stable_groups_at_base"].tolist()
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--first", type=int, default=BASE_YEAR, help="first base year (default: the product's)")
    parser.add_argument("--last", type=int, default=RELEASE_END, help="last base year (default: the release end)")
    parser.add_argument("--end-year", type=int, default=RELEASE_END, help="last harvest year of every product")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--refresh", action="store_true", help="re-run stage 06 even where a run exists")
    parser.add_argument("--summarise-only", action="store_true", help="count the runs on disk; run nothing")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    if not args.summarise_only:
        for base_year in range(args.first, args.last + 1):
            elapsed = run_stage06(base_year, OUT / str(base_year), args.python, args.refresh)
            print(f"base year {base_year}: {'run in %.0f s' % elapsed if elapsed else 'already on disk'}")

    table = summarise(args.first, args.last, args.end_year)
    table.to_csv(SUMMARY_CSV, index=False)
    first, last = table.iloc[0], table.iloc[-1]
    half = table[table["n_data_points"] <= first["n_data_points"] / 2]
    payload = {
        "first_base_year": int(first["base_year"]), "last_base_year": int(last["base_year"]),
        "end_year": int(args.end_year),
        "n_data_points_first": int(first["n_data_points"]), "n_data_points_last": int(last["n_data_points"]),
        "n_polygons_first": int(first["n_polygons_with_stats"]), "n_polygons_last": int(last["n_polygons_with_stats"]),
        "n_modern_units": int(first["n_modern_units"]), "n_matched_units": int(first["n_matched_units"]),
        "peak_base_year": int(table.loc[table["n_data_points"].idxmax(), "base_year"]),
        "n_data_points_peak": int(table["n_data_points"].max()),
        "base_year_half_data_points": int(half["base_year"].iloc[0]) if len(half) else None,
        "by_base_year": {str(r.base_year): {c: int(getattr(r, c)) for c in COUNT_COLUMNS[1:]}
                         for r in table.itertuples(index=False)},
    }
    SUMMARY_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nwrote {SUMMARY_CSV} and {SUMMARY_JSON}: {len(table)} base years")


if __name__ == "__main__":
    main()
