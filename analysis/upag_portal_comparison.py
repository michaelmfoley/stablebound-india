"""Compare the new UPAG portal's district statistics against the old DESAGRI ones.

The Ministry of Agriculture has moved publication to the Unified Portal for
Agricultural Statistics (UPAG). Both portals are said to carry the same underlying
DES district statistics, so the released figures should agree. This report tests
that, because UPAG is where future versions of this dataset will have to come from.

**Nothing here feeds the pipeline.** The published product stays on the old portal's
data for now -- it is what the shipped shapefile and the relationship table were
built against. This is a v2.0 readiness assessment.

Inputs: ``upag_stats/DES-District-Data-For-*.csv``, four files covering 2013-14
through 2024-25, downloaded from UPAG.

Two conventions have to be reconciled before anything can be compared:

* **Agricultural year.** The UPAG files are keyed by agricultural year
  (``Area-2014-15``); our ``Year`` is the HARVEST year, so Rabi and Summer sit at Y+1.
  The comparison is therefore made on the agricultural year on both sides, recovered
  from ``Source Year``. Reading ``Year`` directly puts those two seasons a year out and
  drops agreement from 99.3% to 59.6% -- see ``load_old``.
* **District naming.** The old tables suffix the state (``Amritsar (PB)``); UPAG does
  not (``Amritsar``). Compared on the normalised name plus state.

    python analysis/upag_portal_comparison.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

# Find the repo without depending on the working directory. `__file__` exists
# when this file runs as a script; a notebook cell has none, so fall back to the
# cwd and walk up until the marker is found. That makes this work run as
# `python analysis/upag_portal_comparison.py` from the repo root, as a notebook executed in
# place, or from any other directory.
try:
    _START = Path(__file__).resolve().parent
except NameError:                                  # notebook: no __file__
    _START = Path.cwd().resolve()
REPO = next(p for p in (_START, *_START.parents)
                  if (p / "pipeline" / "_paths.py").exists())
sys.path.insert(0, str(REPO / "pipeline"))
from _paths import record, reset_stage  # noqa: E402

#: UPAG rows that are aggregates of other rows, not crops. Summing them alongside
#: the constituents would double-count.
AGG_CROPS = {
    "Cereals", "Nutri/Coarse Cereals", "Shree Anna /Nutri Cereals",
    "Total Food Grains", "Total Oil Seeds", "Total Pulses", "Jute & Mesta",
}
AGG_SEASONS = {"Total"}

#: Vestigial, and deliberately left empty: **both sides are keyed on the agricultural
#: year**, so no season needs an offset here.
#:
#: It exists because this file once had to guess. When it was written, `Year` in our
#: statistics was the first year of the agricultural pair for EVERY season, which made
#: it the sowing year for Rabi and Zaid and contradicted the manuscript's stated convention. That
#: was corrected on 2026-08-27 -- `add_season` now overwrites `Year` with the harvest
#: year (`_standardize.py:251`), Rabi and Summer at Y+1 -- and this comparison must not
#: re-derive the mapping from either convention. It reads `Source Year`, which carries
#: the raw "2015-2016" label unchanged through stage 02 and is the only column that
#: means the same thing on both sides of the join. See `load_old`.

#: Spelling differences between the portals. Verified one-to-one, not guessed:
#: each pair is the same crop under two spellings and never co-occurs.
CROP_ALIASES = {
    "castorseed": "castor seed", "guarseed": "guar seed", "nigerseed": "niger seed",
    "sannhemp": "sannhamp", "soybean": "soyabean", "cotton": "cotton(lint)",
    "small millets": "small millets", "rapeseed & mustard": "rapeseed &mustard",
    # The three DES renames. UPAG uses the new vocabulary throughout; the old
    # portal's tables use the historical names before 2021. Same crops -- both
    # spellings carry the same CPCv2 code in the pinned crosswalk, which is what
    # stage 02b merges on. Applied to both sides here so they compare.
    "tur": "arhar/tur", "moong": "moong(green gram)", "lentil": "masoor",
}


def norm_name(value: object) -> str:
    """Lowercase, drop a trailing state suffix like ' (PB)', squeeze whitespace.

    The suffix has to go because the two portals disagree about it: UPAG writes
    "Amritsar", the historical tables "Amritsar (PB)". The "&" spacing is
    normalised for the same reason ("Rapeseed &Mustard" vs "Rapeseed & Mustard").
    """
    without_suffix = re.sub(r"\s*\([A-Z]{2}\)\s*$", "", str(value).strip())
    return re.sub(r"\s+", " ", without_suffix.lower().replace("&", " & ")).strip()


def norm_crop(value: object) -> str:
    """Lowercase and squeeze a crop name, then map it through CROP_ALIASES."""
    squeezed = re.sub(r"\s+", " ", str(value).strip().lower())
    return CROP_ALIASES.get(squeezed, squeezed)


def load_upag(folder: Path) -> pd.DataFrame:
    """Melt the wide UPAG files into (state, district, crop, season, year, var, value)."""
    frames = []
    for path in sorted(folder.glob("DES-District-Data-For-*.csv")):
        portal_file = pd.read_csv(path, low_memory=False)
        # Strip the UTF-8 BOM and stray quotes the portal's export leaves on the
        # header row; without this the first column name never matches.
        portal_file.columns = [c.strip().lstrip("﻿").strip('"')
                               for c in portal_file.columns]
        id_columns = ["State", "District", "Crop", "Season"]
        # Value columns look like "Area-2013-14"; the regex is what keeps a
        # future extra column from being melted in as if it were a measurement.
        value_columns = [c for c in portal_file.columns
                         if re.match(r"^(Area|Production|Yield)-\d{4}-\d{2}$", c)]
        melted = portal_file.melt(id_vars=id_columns, value_vars=value_columns,
                                  var_name="col", value_name="value")
        # "Area-2013-14" -> variable "Area", agyear "2013-14".
        melted[["variable", "agyear"]] = melted["col"].str.split("-", n=1, expand=True)
        frames.append(melted.drop(columns="col"))

    upag = pd.concat(frames, ignore_index=True)
    upag["value"] = pd.to_numeric(upag["value"], errors="coerce")

    # Every season keys on the agricultural START year here -- no per-season
    # offset. This comparison is done entirely in agricultural-year space,
    # because that is what UPAG's column labels ("2013-14") carry. See the note
    # in load_old() for what happened when the two sides disagreed about this.
    upag["year"] = upag["agyear"].str.slice(0, 4).astype(int)

    # NOTE the short column names. "s", "d" and "c" are the join key AND they
    # reach differing_area_cells.csv and unmatched_cells.csv as headers, so
    # renaming them changes published files. Left as they are deliberately.
    upag["d"] = upag["District"].map(norm_name)
    upag["s"] = upag["State"].map(norm_name)
    upag["c"] = upag["Crop"].map(norm_crop)
    return upag


def load_old(path: Path) -> pd.DataFrame:
    """Load this dataset's own statistics, keyed for comparison against UPAG."""
    historical = pd.read_csv(path, low_memory=False)
    # Matched by PREFIX because the exact column names have varied across
    # vintages ("Area Planted: ha", "Production (MT)").
    area = next(c for c in historical.columns if c.startswith("Area Planted"))
    prod = next((c for c in historical.columns if c.startswith("Production")), None)
    keep = historical[["Admin 1", "Admin 2", "Source crop", "Season", "Year",
                       "Source Year", area] + ([prod] if prod else [])].copy()
    keep = keep.rename(columns={area: "Area", prod: "Production"})
    keep["d"] = keep["Admin 2"].map(norm_name)
    keep["s"] = keep["Admin 1"].map(norm_name)
    keep["c"] = keep["Source crop"].map(norm_crop)
    # Align on the AGRICULTURAL year, which is what UPAG's column labels carry.
    # `Year` is the HARVEST year (Rabi and Summer at Y+1) and reading it here put
    # those two seasons a year out against UPAG: 59.6% agreement instead of 99.3%,
    # with 37,763 of 38,342 disagreements in Rabi and Summer alone. `Source Year`
    # preserves the "2015-2016" label through stage 02 for exactly this.
    keep["year"] = pd.to_numeric(
        keep["Source Year"].astype(str).str.slice(0, 4), errors="coerce")
    return keep


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--upag", default=str(REPO / "upag_stats"))
    parser.add_argument("--old", default=str(REPO / "out" / "02_crop_stats_merged.csv"))
    parser.add_argument("--out-dir", default=str(REPO / "out" / "analysis" / "upag_portal_comparison"))
    parser.add_argument("--manifest", default=str(REPO / "out" / "manifest.json"))
    parser.add_argument("--tol", type=float, default=0.005,
                    help="relative tolerance for calling two values equal")
    args = parser.parse_args()
    reset_stage(args.manifest, "upag_portal_comparison")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    upag = load_upag(Path(args.upag))
    historical = load_old(Path(args.old))
    print(f"UPAG:  {len(upag):,} melted rows, {upag.year.min()}-{upag.year.max()}")
    print(f"old:   {len(historical):,} rows, "
          f"{int(historical.year.min())}-{int(historical.year.max())}")

    summary: dict = {"tolerance": args.tol}

    # ---- structural differences ------------------------------------------
    # AGG_CROPS are UPAG rows that are sums of other rows (Total Pulses and the
    # like). Excluded from the crop inventory so the two counts compare real
    # crops against real crops.
    upag_crops = set(upag["c"]) - {norm_crop(name) for name in AGG_CROPS}
    historical_crops = set(historical["c"])
    summary["crops"] = {
        "upag_total": int(upag["Crop"].nunique()),
        "upag_aggregate_rows": sorted(AGG_CROPS),
        "upag_real": len(upag_crops), "old_real": len(historical_crops),
        "only_upag": sorted(upag_crops - historical_crops),
        "only_old": sorted(historical_crops - upag_crops),
        "shared": len(upag_crops & historical_crops),
    }
    summary["seasons"] = {"upag": sorted(upag["Season"].unique()),
                          "old": sorted(historical["Season"].dropna().unique())}
    print(f"\ncrops: UPAG {len(upag_crops)} real (+{len(AGG_CROPS)} aggregates) | "
          f"old {len(historical_crops)} | shared {len(upag_crops & historical_crops)}")
    print(f"seasons: UPAG {sorted(upag['Season'].unique())}")
    print(f"         old  {sorted(historical['Season'].dropna().unique())}")

    # ---- cell-by-cell, on the overlap ------------------------------------
    # Drop UPAG's aggregate crops AND aggregate seasons (its "Total") before
    # comparing: both are rollups of rows already present, so leaving them in
    # would double-count against a source that has no equivalent.
    upag_real = upag[(~upag["Crop"].isin(AGG_CROPS))
                     & (~upag["Season"].isin(AGG_SEASONS))]
    upag_area = upag_real[upag_real["variable"] == "Area"].dropna(subset=["value"])

    # The join key. Short names because they are also output column headers --
    # see the note in load_upag().
    key = ["s", "d", "c", "Season", "year"]

    # Compare only where both sources have years, so a source's shorter record
    # does not read as disagreement.
    first_year = int(max(upag.year.min(), historical.year.min()))
    last_year = int(min(upag.year.max(), historical.year.max()))
    summary["overlap_years"] = [first_year, last_year]

    # Sum to the key on both sides: one source may split a cell the other reports
    # whole, and the comparison is about the total for that district-crop-season.
    upag_cells = (upag_area[(upag_area.year >= first_year) & (upag_area.year <= last_year)]
                  .groupby(key, as_index=False)["value"].sum())
    historical_cells = (historical[(historical.year >= first_year)
                                   & (historical.year <= last_year)]
                        .dropna(subset=["Area"])
                        .groupby(key, as_index=False)["Area"].sum())

    joined = upag_cells.merge(historical_cells, on=key, how="outer", indicator=True)
    matched = joined[joined._merge == "both"].copy()
    # Relative difference, not absolute: a 100 ha gap means something different on
    # a 200 ha cell than on a 200,000 ha one. replace(0, NA) avoids dividing by
    # zero, leaving those cells to the exact-equality test below.
    matched["rel"] = ((matched["value"] - matched["Area"]).abs()
                      / matched["Area"].replace(0, pd.NA))
    # The `==` arm is what rescues the zero-area cells the division just made NA.
    agree = (matched["rel"] <= args.tol) | (matched["value"] == matched["Area"])
    summary["area_cells"] = {
        "overlap_window": f"{first_year}-{last_year}",
        "in_both": int((joined._merge == "both").sum()),
        "only_upag": int((joined._merge == "left_only").sum()),
        "only_old": int((joined._merge == "right_only").sum()),
        "agree_within_tol": int(agree.sum()),
        "differ": int((~agree).sum()),
        "pct_agree": round(float(agree.mean()) * 100, 2),
        "median_rel_diff_of_differing": (
            round(float(matched.loc[~agree, "rel"].median()), 4)
            if (~agree).any() else None),
        "upag_total_ha": round(float(matched["value"].sum()), 1),
        "old_total_ha": round(float(matched["Area"].sum()), 1),
    }
    summary["area_cells"]["total_pct_diff"] = round(
        (summary["area_cells"]["upag_total_ha"] / summary["area_cells"]["old_total_ha"] - 1) * 100, 4)

    print(f"\nArea cells over {first_year}-{last_year}: {summary['area_cells']['in_both']:,} matched, "
          f"{summary['area_cells']['only_upag']:,} UPAG-only, "
          f"{summary['area_cells']['only_old']:,} old-only")
    print(f"  agree within {args.tol:.1%}: {summary['area_cells']['pct_agree']}%  "
          f"({summary['area_cells']['differ']:,} differ)")
    print(f"  national area on matched cells differs by "
          f"{summary['area_cells']['total_pct_diff']:+.4f}%")

    matched.loc[~agree].sort_values("rel", ascending=False).to_csv(
        out_dir / "differing_area_cells.csv", index=False)
    joined[joined._merge != "both"].to_csv(out_dir / "unmatched_cells.csv", index=False)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    for filename in ("summary.json", "differing_area_cells.csv", "unmatched_cells.csv"):
        record(out_dir / filename, args.manifest, stage="upag_portal_comparison")
    print(f"\nwrote {out_dir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
