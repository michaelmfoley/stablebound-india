"""Adaptive coarsening: does merging small polygons alone lower the breakpoint rate?

The paper's appendix on adaptive coarsening (adaptive_coarsening_rate figure; macros
\\PairedRiceQThree and relatives, \\AdaptiveGroupMedianQThree and relatives) asks
whether the drop in breakpoints the stable boundary brings could come from
aggregation alone. This script answers it the way the original experiment did, but
reproducibly: it replaces `archive/analysis/adaptive/_build_adaptive_notebook.py`, a notebook
generator that pointed at folders that no longer exist and ran BEAST without a seed.
Its stored output (`archive/analysis/adaptive/breakpoint_counts_1997_2022.csv`, archived 2026-12-17) cannot be
rebuilt from the released product. Traced 2026-12-15: its mesh is reproduced exactly
(every polygon's members and year count) by this module's mesh code run on a product
snapshot of 5 June 2026, taken before the matcher fixes of the June release review,
with harvest years 1997-2023 -- despite the file name, 2023 was in. Built on today's
product, about 200 of its ~1,730 polygon memberships differ. Because the merge is
greedy, a small change to any polygon's production total can change later merges, so
a mesh is reproducible only together with the exact inputs it was built from; the
provenance file therefore records the sha256 of all three.

WHAT IT DOES, per crop (rice, wheat, sugarcane) and threshold q (0, 0.1, 0.3, 0.5, 0.7)
1. Polygons. q = 0 is the base-year (BASE_YEAR) stable boundary itself, no merging. For q > 0,
   `analysis/_adaptive_mesh.build_adaptive_mesh` merges every stable polygon whose
   total production over the window falls below the q-th percentile into a
   neighbour, preferring compact results (production decides the merges; the
   function is unit-tested in tests/test_adaptive_mesh.py).
2. Series. A polygon's area series is the year-by-year sum of its members' annual
   area (all seasons), after late-reporting rows are moved into the stable group
   their district belongs to, as the original experiment did.
3. Breakpoints. BEAST (stablebound.breakpoint.analyze_breakpoints, seed
   DEFAULT_MCMC_SEED) on every polygon with at least five years; a year counts as a
   breakpoint when its posterior exceeds 0.9. Shorter polygons add their years to the
   rate's denominator and no breakpoints. Values are in thousands (ha / 1000), as in
   the seeded recount that analysis/breakpoint_comparisons.py (now matched_event_breakpoints.py)
   section 4 used to make,
   so the two could be checked against each other polygon by polygon. (2026-12-16:
   that section was removed with the ICRISAT extension; see archive/README.md. Its
   code is in the git history, at commit 7d8fc61 and earlier.)

Years: RELEASE_START-RELEASE_END from pipeline/_window.py (1998-2022 since 2026-12-17,
when the release and the base moved to 1998), the window the stable product's own
breakpoint analysis uses.

Output, in out/analysis/adaptive_coarsening/:
  breakpoint_counts.csv  one row per (crop, q, polygon), the stored table's seven
                         columns, sorted: crop, q, adaptive_id, members_key,
                         n_members, n_breakpoints, n_years
  provenance.json        seed, threshold, window, crops, q values, the sha256 of each
                         input (statistics, base-year geometry, late-reporting remap), and
                         the run time

    python analysis/adaptive_coarsening.py
    python analysis/adaptive_coarsening.py --seed 2 --out-dir /tmp/seed2   # sampling-noise check
    python analysis/adaptive_coarsening.py --members-from archive/analysis/adaptive/breakpoint_counts_1997_2022.csv \\
           --out-dir /tmp/check     # recount the stored table's own polygons (a check, not the product)

Written 2026-12-15 (A1 of the repo cleanup). Since 2026-12-17 `make paper` runs it and
figures/adaptive_coarsening_rate.py reads its output instead of the stored table.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
for sub in ("pipeline", "analysis"):
    sys.path.insert(0, str(REPO / sub))
from _paths import ensure_proj  # noqa: E402
ensure_proj()
import geopandas as gpd  # noqa: E402
from _adaptive_mesh import build_adaptive_mesh  # noqa: E402
from _window import BASE_YEAR, RELEASE_END, RELEASE_START  # noqa: E402  (BASE_YEAR: 2026-12-17)
from stablebound.breakpoint import DEFAULT_MCMC_SEED, analyze_breakpoints  # noqa: E402

CROPS = ["rice", "wheat", "sugarcane"]   # the three largest crops by national production, as in the original
Q_VALUES = [0.0, 0.1, 0.3, 0.5, 0.7]
THRESHOLD = 0.9                          # posterior above this = a breakpoint (the paper's threshold)
MIN_YEARS = 5                            # shortest series BEAST is run on
SCALE = 1000                             # values in thousands, as breakpoint_comparisons section 4 did (removed 2026-12-16)
WINDOW = (RELEASE_START, RELEASE_END)    # 1998-2022 since 2026-12-17; see the docstring
COLUMNS = ["crop", "q", "adaptive_id", "members_key", "n_members", "n_breakpoints", "n_years"]


def load_stats(stable_dir: Path, polygons: set[str]) -> pd.DataFrame:
    """Stable statistics in the window, late-reporting rows moved into their group."""
    stats = pd.read_csv(stable_dir / "stats_aggregated.csv", low_memory=False,
                        usecols=["year", "season", "variable", "stable_id", "value", "late_reporting"])
    stats = stats[stats["year"].between(*WINDOW)]
    remap = json.loads((stable_dir / "remap.json").read_text())
    late = stats["late_reporting"].astype(str).str.lower().eq("true")
    stats.loc[late, "stable_id"] = stats.loc[late, "stable_id"].map(remap)
    stats = stats.dropna(subset=["stable_id"])
    stats = (stats.groupby(["year", "season", "variable", "stable_id"], as_index=False)["value"]
                  .sum(min_count=1))
    return stats[stats["stable_id"].isin(polygons)]


def annual_area(stats: pd.DataFrame, crop: str) -> dict[str, pd.Series]:
    """stable_id -> annual area series (seasons summed), in hectares."""
    df = stats[stats["variable"] == f"{crop}_area_ha"]
    annual = df.groupby(["stable_id", "year"], as_index=False)["value"].sum(min_count=1)
    return {sid: g.set_index("year")["value"].dropna().sort_index()
            for sid, g in annual.groupby("stable_id")}


def polygons_for(crop: str, q: float, stable_gdf, stats, area) -> list[tuple[str, list[str]]]:
    """(adaptive_id, members) for one crop and q."""
    if q == 0.0:   # no merging: every stable polygon that has an area series, as the original
        return [(sid, [sid]) for sid in stable_gdf["stable_id"] if sid in area]
    mesh = build_adaptive_mesh(crop, q, stable_gdf, stats)
    return [(row.adaptive_id, row.source_stable_ids.split(",")) for row in mesh.itertuples()]


def count(table: pd.DataFrame, area_by_crop: dict[str, dict[str, pd.Series]],
          seed: int = DEFAULT_MCMC_SEED) -> pd.DataFrame:
    """Fill n_years and n_breakpoints for every row of `table` (crop, members_key, ...)."""
    keys = table[["crop", "members_key"]].drop_duplicates()
    long, n_years = [], {}
    for crop, members in keys.itertuples(index=False):
        parts = [area_by_crop[crop][sid] for sid in members.split(",") if sid in area_by_crop[crop]]
        combined = (pd.concat(parts, axis=1).sum(axis=1, min_count=1).dropna()
                    if parts else pd.Series(dtype=float))
        n_years[(crop, members)] = len(combined)
        if len(combined):
            long.append(pd.DataFrame({"crop": crop, "members_key": members,
                                      "year": combined.index, "value": combined.values / SCALE}))
    posteriors = analyze_breakpoints(pd.concat(long, ignore_index=True), value_col="value",
                                     group_cols=("crop", "members_key"), season_col=None,
                                     season_filter=None, min_years=MIN_YEARS,
                                     mcmc_seed=seed).per_series
    flagged = (posteriors.assign(hit=posteriors["posterior"] > THRESHOLD)
                         .groupby(["crop", "members_key"])["hit"].sum())
    out = table.copy()
    idx = pd.MultiIndex.from_frame(out[["crop", "members_key"]])
    out["n_years"] = [n_years[k] for k in idx]
    out["n_breakpoints"] = flagged.reindex(idx).fillna(0).astype(int).to_numpy()
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--stable-dir", default=str(REPO / "out" / "06_stabilized"))
    parser.add_argument("--out-dir", default=str(REPO / "out" / "analysis" / "adaptive_coarsening"))
    parser.add_argument("--members-from", default=None,
                        help="recount the polygons of an existing table instead of building them")
    parser.add_argument("--seed", type=int, default=DEFAULT_MCMC_SEED,
                        help="BEAST's MCMC seed; vary it to see how much of a result is sampling noise")
    args = parser.parse_args()
    started = time.time()
    stable_dir, out_dir = Path(args.stable_dir), Path(args.out_dir)
    stable_gdf = gpd.read_file(stable_dir / f"stable_{BASE_YEAR}.geojson")   # was stable_1997 until 2026-12-17
    stats = load_stats(stable_dir, set(stable_gdf["stable_id"]))
    area_by_crop = {crop: annual_area(stats, crop) for crop in CROPS}

    if args.members_from:
        table = pd.read_csv(args.members_from)[["crop", "q", "adaptive_id", "members_key", "n_members"]]
    else:
        rows = []
        for crop in CROPS:
            for q in Q_VALUES:
                for aid, members in polygons_for(crop, q, stable_gdf, stats, area_by_crop[crop]):
                    rows.append({"crop": crop, "q": q, "adaptive_id": aid,
                                 "members_key": ",".join(sorted(members)), "n_members": len(members)})
                print(f"  {crop:<10} q={q:.1f}: {sum(1 for r in rows if r['crop'] == crop and r['q'] == q)} polygons")
        table = pd.DataFrame(rows)

    result = count(table, area_by_crop, args.seed)[COLUMNS].sort_values(["crop", "q", "adaptive_id"])
    out_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_dir / "breakpoint_counts.csv", index=False)
    stats_file = stable_dir / "stats_aggregated.csv"
    provenance = {
        "seed": int(args.seed), "threshold": THRESHOLD, "min_years": MIN_YEARS,
        "scale": SCALE, "window": list(WINDOW), "crops": CROPS, "q_values": Q_VALUES,
        "members_from": str(Path(args.members_from).name) if args.members_from else None,
        "stats_aggregated_sha256": hashlib.sha256(stats_file.read_bytes()).hexdigest(),
        f"stable_{BASE_YEAR}_geojson_sha256": hashlib.sha256((stable_dir / f"stable_{BASE_YEAR}.geojson").read_bytes()).hexdigest(),
        "remap_json_sha256": hashlib.sha256((stable_dir / "remap.json").read_bytes()).hexdigest(),
        "n_rows": int(len(result)),
        "n_series_run": int(result.drop_duplicates(["crop", "members_key"])["n_years"].ge(MIN_YEARS).sum()),
        "runtime_s": round(time.time() - started, 1),
    }
    (out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"wrote {out_dir / 'breakpoint_counts.csv'} ({len(result):,} rows) in {provenance['runtime_s']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
