"""Cross-check the Kharif product's inputs against UPAG's own Kharif figures.

Run by ``pipeline/10_kharif_product.py``; can be run alone once the build exists.

The product folds Kharif + Autumn + Winter. UPAG, for agricultural years up to 2022-23,
folds Autumn into Kharif and Winter into Rabi (verified exactly in
UPAG_PORTAL_COMPARISON.md), so a like-for-like test of the DES years has two halves:

    ours Kharif + Autumn   vs  UPAG Kharif      (the part UPAG calls Kharif)
    ours Rabi + Winter     vs  UPAG Rabi        (where Winter went)

Both keyed on the AGRICULTURAL year, from `Source Year`, as analysis/upag_portal_comparison.py
does and for the reason it gives. Its loaders and name normalisers are reused unchanged;
UPAG's district names go through the same alias table stage 02c uses.

Then the seam: harvest year 2023's Kharif in the build (UPAG's rows) against the DES
2021-24 workbook's own 2023 Kharif rows, which should be identical.

Outputs, into --product:
    crosscheck_upag_kharif_cells.csv     every matched cell that differs by more than --tol,
                                         tagged with the known clusters
    crosscheck_upag_kharif_summary.json  the numbers the product README quotes
    kharif_series_seam.csv               national and state Kharif area/production per crop,
                                         2019-2024, from the product itself

    python analysis/upag_kharif_crosscheck.py --build out/kharif_build --product out/products/kharif_1997
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "analysis"))
sys.path.insert(0, str(REPO / "pipeline"))
import upag_portal_comparison as upc  # noqa: E402

OVERLAP_AG_YEARS = (2013, 2022)          # agricultural start years both sources carry pre-fold
SEAM_HARVEST_YEAR = 2023
#: Our season labels -> UPAG's, for agricultural years up to 2022-23.
OUR_SEASON_TO_UPAG = {"Kharif": "Kharif", "Autumn": "Kharif", "Rabi": "Rabi", "Winter": "Rabi",
                      "Summer": "Summer"}
NORTHEAST_RICE = {"meghalaya", "mizoram", "tripura"}
NORTHWEST_MOONG = {"gujarat", "haryana", "himachal pradesh", "jammu and kashmir",
                   "jammu & kashmir", "punjab", "rajasthan", "telangana"}


def load_aliases() -> dict[tuple[str, str], str]:
    spec = importlib.util.spec_from_file_location("s02c", REPO / "pipeline" / "02c_merge_upag.py")
    s02c = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s02c)
    table = pd.read_csv(s02c.ALIASES_DEFAULT, dtype=str).fillna("")
    return {(upc.norm_name(s), upc.norm_name(u)): upc.norm_name(r)
            for s, u, r in zip(table["state"], table["upag_name"], table["record_name"])}


def compare(ours: pd.DataFrame, upag: pd.DataFrame, tol: float) -> tuple[pd.DataFrame, dict]:
    # Planted area only: `load_old` carries no production column for this record's
    # vintage ("Quantity Produced: MT"), and area is the like-for-like quantity.
    key = ["s", "d", "c", "season", "year"]
    a = ours.groupby(key, as_index=False)[["Area"]].sum()
    b = upag.groupby(key, as_index=False)[["Area"]].sum()
    m = a.merge(b, on=key, how="inner", suffixes=("_ours", "_upag"))
    m = m[(m["Area_ours"] > 0) & (m["Area_upag"] > 0)]
    rel = (m["Area_ours"] - m["Area_upag"]).abs() / m["Area_upag"]
    m["rel_diff_area"] = rel
    m["ratio_upag_over_ours"] = m["Area_upag"] / m["Area_ours"]
    m["agree"] = rel <= tol
    m["cluster"] = ""
    m.loc[(m["c"] == "rice") & m["s"].isin(NORTHEAST_RICE), "cluster"] = "northeast_rice_season_aggregation"
    m.loc[(m["c"] == "moong(green gram)") & m["s"].isin(NORTHWEST_MOONG), "cluster"] = "northwest_moong"
    stats = {
        "n_matched": int(len(m)),
        "n_agree": int(m["agree"].sum()),
        "pct_within_tol": float(100 * m["agree"].mean()) if len(m) else float("nan"),
        "tol_pct": 100 * tol,
        "total_area_ours": float(m["Area_ours"].sum()),
        "total_area_upag": float(m["Area_upag"].sum()),
        "total_area_diff_pct": float(100 * (m["Area_ours"].sum() / m["Area_upag"].sum() - 1)),
        "n_differ_by_cluster": m.loc[~m["agree"], "cluster"].replace("", "other").value_counts().to_dict(),
        "pct_within_tol_by_year": {int(y): float(100 * g["agree"].mean())
                                   for y, g in m.groupby("year")},
    }
    return m, stats


def seam_2023(build: Path, old: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The build's 2023 Kharif (UPAG) against the workbook's own 2023 Kharif rows."""
    folded = pd.read_csv(build / "04_kharif_folded.csv", low_memory=False,
                         usecols=["Admin 1", "Admin 2", "Source crop", "Year", "Area Planted: ha"])
    folded = folded[folded["Year"] == SEAM_HARVEST_YEAR]
    ours = (folded.assign(s=folded["Admin 1"].map(upc.norm_name), d=folded["Admin 2"].map(upc.norm_name),
                          c=folded["Source crop"].map(upc.norm_crop))
                  .groupby(["s", "d", "c"], as_index=False)["Area Planted: ha"].sum()
                  .rename(columns={"Area Planted: ha": "Area_build"}))
    wb = old[(old["Year"] == SEAM_HARVEST_YEAR) & (old["Season"] == "Kharif")]
    wb = wb.groupby(["s", "d", "c"], as_index=False)["Area"].sum().rename(columns={"Area": "Area_workbook"})
    m = ours.merge(wb, on=["s", "d", "c"], how="outer", indicator=True)
    both = m[m["_merge"] == "both"]
    identical = (both["Area_build"] - both["Area_workbook"]).abs() <= 0.5
    stats = {"n_build_cells": int(len(ours)), "n_workbook_cells": int(len(wb)),
             "n_matched": int(len(both)), "pct_identical": float(100 * identical.mean()) if len(both) else float("nan"),
             "n_only_in_build": int((m["_merge"] == "left_only").sum()),
             "n_only_in_workbook": int((m["_merge"] == "right_only").sum())}
    return m, stats


def seam_series(product_dir: Path) -> pd.DataFrame:
    product = pd.read_csv(product_dir / "kharif_stabilized_1997.csv", low_memory=False)
    lookup = pd.read_csv(product_dir / "stable_groups_lookup.csv")
    live = product[~product["late_reporting"] & product["year"].between(2019, 2024)]
    live = live.assign(state=live["stable_id"].map(lookup.set_index("stable_id")["state"]))
    by_state = live.groupby(["state", "crop", "year"], as_index=False)[["area_ha", "production_mt"]].sum()
    national = live.groupby(["crop", "year"], as_index=False)[["area_ha", "production_mt"]].sum()
    national.insert(0, "state", "INDIA")
    out = pd.concat([national, by_state], ignore_index=True)
    return out.pivot_table(index=["state", "crop"], columns="year",
                           values=["area_ha", "production_mt"]).reset_index()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--build", default="out/kharif_build")
    ap.add_argument("--product", default="out/products/kharif_1997")
    ap.add_argument("--upag", default="upag_stats")
    ap.add_argument("--old", default="out/02_crop_stats_merged.csv",
                    help="the record before UPAG (stage 02 output)")
    ap.add_argument("--tol", type=float, default=0.005)
    args = ap.parse_args()
    build, product_dir = Path(args.build), Path(args.product)
    product_dir.mkdir(parents=True, exist_ok=True)

    upag = upc.load_upag(Path(args.upag))
    upag = upag[~upag["Crop"].isin(upc.AGG_CROPS) & ~upag["Season"].isin(upc.AGG_SEASONS)]
    aliases = load_aliases()
    upag["d"] = [aliases.get((s, d), d) for s, d in zip(upag["s"], upag["d"])]
    wide = (upag.pivot_table(index=["s", "d", "c", "Season", "year"], columns="variable",
                             values="value", aggfunc="sum").reset_index()
                .rename(columns={"Season": "season"}))
    first, last = OVERLAP_AG_YEARS
    upag_overlap = wide[wide["year"].between(first, last)]

    old = upc.load_old(Path(args.old))
    ours = old[old["year"].between(first, last) & old["Season"].isin(OUR_SEASON_TO_UPAG)].copy()
    ours["season"] = ours["Season"].map(OUR_SEASON_TO_UPAG)

    tests, cells = {}, []
    for label, season in (("Kharif+Autumn vs UPAG Kharif", "Kharif"),
                          ("Rabi+Winter vs UPAG Rabi", "Rabi")):
        m, stats = compare(ours[ours["season"] == season], upag_overlap[upag_overlap["season"] == season],
                           args.tol)
        tests[label] = stats
        cells.append(m[~m["agree"]].assign(test=label))
        print(f"  {label}: {stats['n_matched']:,} cells, {stats['pct_within_tol']:.2f}% within "
              f"{100 * args.tol:.1f}%, total area {stats['total_area_diff_pct']:+.2f}%; "
              f"differ by cluster {stats['n_differ_by_cluster']}")

    differing = pd.concat(cells, ignore_index=True)
    differing = differing.sort_values(["test", "rel_diff_area"], ascending=[True, False])
    differing.to_csv(product_dir / "crosscheck_upag_kharif_cells.csv", index=False)

    seam_cells, seam_stats = seam_2023(build, old)
    print(f"  2023 seam: {seam_stats['n_matched']:,} cells matched, "
          f"{seam_stats['pct_identical']:.2f}% identical; only in build {seam_stats['n_only_in_build']}, "
          f"only in workbook {seam_stats['n_only_in_workbook']}")
    seam_cells[seam_cells["_merge"] != "both"].to_csv(product_dir / "crosscheck_seam_2023_unpaired.csv", index=False)

    series = seam_series(product_dir)
    series.columns = ["_".join(str(p) for p in c if str(p)) for c in series.columns]
    series.to_csv(product_dir / "kharif_series_seam.csv", index=False)

    summary = {"agricultural_years": f"{first}-{str(first + 1)[-2:]} to {last}-{str(last + 1)[-2:]}",
               "tol": args.tol, "tests": tests, "seam_2023": seam_stats}
    (product_dir / "crosscheck_upag_kharif_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"  wrote crosscheck files to {product_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
