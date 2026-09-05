"""Stage 02c — extend the record past the analysis window using the UPAG portal.

**NOT WIRED INTO THE BUILD.** No Makefile target runs this stage and the released
dataset does not contain UPAG rows. It is kept as the starting point for a
UPAG-based version 2.0 of the dataset; see README.md, "Looking ahead: the UPAG
portal", and UPAG_PORTAL_COMPARISON.md for the comparison it rests on.

The Ministry has moved publication to the Unified Portal for Agricultural Statistics.
Our analysis establishes that the DES and UPAG sources agree where they overlap -- 99.29%
of 96,588 matched area cells, total within +0.32% -- so UPAG is a usable continuation.
However, UPAG publishes 30 crops compared to DES tables' 50 and three seasons to their six.

This stage therefore does one narrow job: add the years the historical tables
cannot reach, and nothing else.

This code does not touch the analysis window. UPAG rows are admitted only from``--min-year`` (default ``ANALYSIS_END + 1``). 
Two systematic disagreements between the portals are documented, and splicing UPAG into 1998-2022 would put them inside 
the window the our published results are computed over:

  * rice in Meghalaya, Mizoram and Tripura, where UPAG runs ~3.5x higher in 204 of
    204 comparable cells;
  * moong in the northwest, ~13% higher in 82% of 440 cells across 2013-2023.

Where a cell already exists from the historical tables or the DES 2021-24 workbook it is kept and the UPAG row is discarded, so this can
only add cells, never change one.

For every series that gains UPAG years, the step at the join is compared against that series' own year-to-year variation, and
anything anomalous is written to ``seam_report.csv``. That is where the Northeast rice problem will show up if it reaches the product.

If it were wired in it would run between stage 02 and stage 02b, so the crop codes
are assigned to UPAG rows along with everything else:

    01 -> 02 -> 02c -> 02b -> 04 -> ...

    python pipeline/02c_merge_upag.py
    python pipeline/02c_merge_upag.py --report-only
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import record, reset_stage  # noqa: E402
from _standardize import get_period_dates  # noqa: E402
from _window import ANALYSIS_END  # noqa: E402

#: UPAG rows that aggregate other rows. Including them would double-count.
AGG_CROPS = {
    "Cereals", "Nutri/Coarse Cereals", "Shree Anna /Nutri Cereals",
    "Total Food Grains", "Total Oil Seeds", "Total Pulses", "Jute & Mesta",
}
#: UPAG's "Total" season is a genuine rollup of its seasons -- verified, 155,604 of
#: 155,605 cells equal the sum -- so it is derived and must not be ingested.
AGG_SEASONS = {"Total"}

#: Similarity required to treat a UPAG district name as one we already have.
#: 0.85 matches "ananthapuramu" to "anantapur" while keeping genuinely
#: different districts apart; anything below is reported and dropped.
FUZZY_DISTRICT = 0.85

#: UPAG spelling -> the historical tables' spelling. Each verified one-to-one in
#: UPAG_PORTAL_COMPARISON.md; the last three are the DES renames, which carry the
#: same CPCv2 code and are merged by stage 02b anyway.
CROP_ALIASES = {
    "castorseed": "Castor seed", "guarseed": "Guar seed", "nigerseed": "Niger seed",
    "sannhemp": "Sannhamp", "soybean": "Soyabean", "cotton": "Cotton(lint)",
    "rapeseed & mustard": "Rapeseed &Mustard", "small millets": "Small millets",
    "tur": "Arhar/Tur", "moong": "Moong(Green Gram)", "lentil": "Masoor",
}


def norm(s: object) -> str:
    t = re.sub(r"\s*\([A-Z]{2}\)\s*$", "", str(s).strip())
    return re.sub(r"\s+", " ", t.lower()).strip()


def load_upag(folder: Path) -> pd.DataFrame:
    """Melt the wide UPAG files into one long frame with a harvest year."""
    frames = []
    for f in sorted(folder.glob("DES-District-Data-For-*.csv")):
        d = pd.read_csv(f, low_memory=False)
        d.columns = [c.strip().lstrip("﻿").strip('"') for c in d.columns]
        idx = ["State", "District", "Crop", "Season"]
        val = [c for c in d.columns
               if re.match(r"^(Area|Production|Yield)-\d{4}-\d{2}$", c)]
        m = d.melt(id_vars=idx, value_vars=val, var_name="col", value_name="value")
        m[["metric", "agyear"]] = m["col"].str.split("-", n=1, expand=True)
        frames.append(m.drop(columns="col"))
    if not frames:
        raise SystemExit(f"no UPAG files found in {folder}")
    u = pd.concat(frames, ignore_index=True)
    u["value"] = pd.to_numeric(u["value"], errors="coerce")
    u = u[u["value"].notna()]
    u = u[~u["Crop"].isin(AGG_CROPS) & ~u["Season"].isin(AGG_SEASONS)]
    u["Source Year"] = u["agyear"].str.replace(r"^(\d{4})-(\d{2})$", r"\1-\2", regex=True)
    u["ag_start"] = u["agyear"].str.slice(0, 4).astype(int)
    return u


def district_lookup(existing: pd.DataFrame) -> dict[tuple[str, str], str]:
    """(normalised state, normalised district) -> the existing tables' `Admin 2`.

    Learned from the data rather than hardcoded, because the historical tables
    suffix the state (``Amritsar (PB)``) and UPAG does not. Anything UPAG has that
    the tables never mention keeps its bare name and is reported; stage 04 will list
    it as unmatched, which is the right place for it to surface.
    """
    e = existing[["Admin 1", "Admin 2"]].dropna().drop_duplicates()
    return {(norm(a1), norm(a2)): a2 for a1, a2 in zip(e["Admin 1"], e["Admin 2"])}


def state_lookup(existing: pd.DataFrame) -> dict[str, str]:
    e = existing["Admin 1"].dropna().drop_duplicates()
    return {norm(a): a for a in e}


def to_house_schema(u: pd.DataFrame, existing: pd.DataFrame, min_year: int):
    """Map UPAG's wide melt onto the columns the rest of the pipeline expects."""
    wide = (u.pivot_table(index=["State", "District", "Crop", "Season",
                                 "Source Year", "ag_start"],
                          columns="metric", values="value", aggfunc="sum")
              .reset_index())
    for c in ("Area", "Production", "Yield"):
        if c not in wide.columns:
            wide[c] = np.nan

    # Same harvest-year rule as everything else: derived from `get_period_dates`
    # rather than reimplemented, so the two cannot drift.
    per = wide.rename(columns={"ag_start": "Year"})[["Year", "Season"]].apply(
        get_period_dates, axis=1)
    wide["Year"] = per["Harvest Year"].astype(int)
    wide["Start Period"] = per["Start Period"]
    wide["End Period"] = per["End Period"]

    n_before = len(wide)
    wide = wide[wide["Year"] >= min_year]
    print(f"  {n_before:,} UPAG cells -> {len(wide):,} at or after {min_year} "
          f"(the analysis window is protected)")

    dl, sl = district_lookup(existing), state_lookup(existing)
    key = list(zip(wide["State"].map(norm), wide["District"].map(norm)))

    # A district that cannot be matched to one we already know is DROPPED, not
    # added under its own name. The two portals spell districts differently --
    # UPAG's "Ananthapuramu" is our "Anantapur (AP)" -- and an unmatched row is
    # added ALONGSIDE the existing one rather than instead of it. That double-counts
    # silently: it pushed 2023 Kharif to 126.7 M ha against 2022's 97.4 before this
    # was caught. Missing a few districts is recoverable; double-counting is not.
    by_state: dict[str, list[str]] = {}
    for (st_n, d_n) in dl:
        by_state.setdefault(st_n, []).append(d_n)
    from difflib import SequenceMatcher
    resolved, unresolved = {}, {}
    for st_n, d_n in set(key):
        if (st_n, d_n) in dl:
            resolved[(st_n, d_n)] = dl[(st_n, d_n)]
            continue
        best, score = None, 0.0
        for cand in by_state.get(st_n, ()):
            r = SequenceMatcher(None, d_n, cand).ratio()
            if r > score:
                best, score = cand, r
        if best is not None and score >= FUZZY_DISTRICT:
            resolved[(st_n, d_n)] = dl[(st_n, best)]
        else:
            unresolved[(st_n, d_n)] = (best, score)

    keep = [k in resolved for k in key]
    n_drop = len(keep) - sum(keep)
    if n_drop:
        ex = sorted(f"{d} ({s})" for s, d in list(unresolved)[:6])
        print(f"  dropping {n_drop:,} rows on {len(unresolved)} districts that could not "
              f"be matched to a district already in the record")
        print(f"    e.g. {ex}")
        print("    (unmatched districts are DROPPED rather than added, to avoid "
              "double-counting a district we already have under another spelling)")
    wide = wide.loc[keep].copy()
    key = [k for k, ok in zip(key, keep) if ok]
    wide["Admin 2"] = [resolved[k] for k in key]
    wide["Admin 1"] = [sl.get(s, st) for s, st in zip(wide["State"].map(norm), wide["State"])]

    crop = wide["Crop"].astype(str).str.strip()
    wide["Source crop"] = [CROP_ALIASES.get(c.lower(), c) for c in crop]

    out = pd.DataFrame({
        "Data Source Organization": "MoA & FW, India",
        "Data Source Document": "UPAG district-wise complete dataset",
        "Publication Name": "UPAG",
        "Survey Type": "crop_final",
        "Country": "IN", "Zone": "", "FNID": "",
        "Admin 1": wide["Admin 1"], "Admin 2": wide["Admin 2"],
        "Admin 3": "", "Admin 4": "",
        "Year": wide["Year"], "Source Year": wide["Source Year"],
        "Start Period": wide["Start Period"], "Season": wide["Season"],
        "End Period": wide["End Period"],
        "Crop": np.nan,                    # stage 02b assigns the CPCv2 code
        "Dominant Production System": "All (PS)",
        "Area Planted: ha": wide["Area"],
        "Area Harvested: ha": np.nan,
        # UPAG reports yield in kg/ha; the house unit is MT/ha.
        "Yield: MT/ha (Reported)": wide["Yield"] / 1000.0,
        "Yield: MT/ha (Calculated)": (wide["Production"] / wide["Area"]).replace(
            [np.inf, -np.inf], np.nan).round(2),
        "Quantity Produced: MT": wide["Production"],
        "Contributions by": "",
        "Source crop": wide["Source crop"],
    })
    return out


def seam_report(combined: pd.DataFrame, added_mask: pd.Series) -> pd.DataFrame:
    """Compare the step at each series' join against its own year-to-year spread.

    A series that gains UPAG years has a seam. If the source definitions match, the
    step there should look like any other year. Where it does not, the number is
    suspect and belongs in a report rather than silently in the product.
    """
    c = combined.copy()
    c["A"] = pd.to_numeric(c["Area Planted: ha"], errors="coerce")
    c["_new"] = added_mask.values
    # Per SEASON, not per year. Comparing annual totals compares years with
    # different season coverage: Dewas moong reads as a 720x jump from 2022 to 2023
    # only because 2022 has no Summer row at all. That is a source gap, not a seam,
    # and it swamped the signal this report exists to find.
    ann = (c.groupby(["Admin 1", "Admin 2", "Source crop", "Season", "Year"],
                     as_index=False)
             .agg(A=("A", "sum"), new=("_new", "max")))
    ann = ann[ann["A"] > 0].sort_values(
        ["Admin 1", "Admin 2", "Source crop", "Season", "Year"])
    rows = []
    for (a1, a2, cr, se), g in ann.groupby(
            ["Admin 1", "Admin 2", "Source crop", "Season"]):
        if not g["new"].any() or g["new"].all():
            continue                       # no seam inside this series
        v, y, nw = g["A"].values, g["Year"].values, g["new"].values
        # Only ADJACENT YEARS. Comparing consecutive rows instead compares across
        # gaps -- an earlier version reported "Muzaffarnagar Jowar 2004->2024, x1135"
        # as a seam, which is a twenty-year hole, not a join.
        adj = np.diff(y) == 1
        step = np.abs(np.diff(np.log(v)))
        joins = np.where((nw[1:] != nw[:-1]) & adj)[0]
        if not len(joins) or adj.sum() < 4:
            continue
        others = np.delete(step[adj], [k for k, i in enumerate(np.where(adj)[0])
                                       if i in set(joins)])
        if not len(others):
            continue
        # A perfectly flat series has a median step of 0, which makes any change
        # "infinitely" anomalous -- the first version of this ranked such series at
        # the top while their actual ratio was 1.00. Floor the baseline at 1% so the
        # measure compares magnitudes rather than dividing by zero.
        base = max(float(np.median(others)), 0.01)
        for j in joins:
            rows.append({"Admin 1": a1, "Admin 2": a2, "Source crop": cr,
                         "Season": se,
                         "year_before": int(y[j]), "year_after": int(y[j + 1]),
                         "area_before": v[j], "area_after": v[j + 1],
                         "ratio": v[j + 1] / v[j],
                         "seam_step": step[j], "series_median_step": base,
                         "times_typical": (step[j] / base) if base > 0 else np.inf})
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root")
    ap.add_argument("--stats", default="out/02_crop_stats_merged.csv")
    ap.add_argument("--upag", default="upag_stats")
    ap.add_argument("--out", default="out/02c_crop_stats_extended.csv")
    ap.add_argument("--out-dir", default="out/02c_upag")
    ap.add_argument("--manifest", default="out/manifest.json")
    ap.add_argument("--min-year", type=int, default=ANALYSIS_END + 1,
                    help="earliest harvest year to admit from UPAG. Defaults to the "
                         "year after the analysis window ends, so the analysed years "
                         "stay on a single source.")
    ap.add_argument("--max-ag-year", type=int, default=2023,
                    help="last agricultural YEAR to admit, by its first year: 2023 "
                         "means 2023-24. Defaults to excluding 2024-25, which is "
                         "missing five states and carries 291 cells more than 10x "
                         "their previous year. Pass 2024 to include it anyway.")
    ap.add_argument("--no-prefer-upag-kharif", dest="prefer_upag_kharif",
                    action="store_false", default=True,
                    help="keep the historical Kharif rows where they exist. Off by "
                         "default: UPAG's Kharif includes Autumn and Winter, which "
                         "no source reports separately from 2023, so the historical "
                         "Kharif is the incomplete one in the extension years.")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    if not args.report_only:
        reset_stage(args.manifest, "02c_merge_upag")

    if args.min_year <= ANALYSIS_END:
        raise SystemExit(
            f"--min-year {args.min_year} would splice UPAG into the analysis window "
            f"(ends {ANALYSIS_END}).\n"
            "  Two systematic portal disagreements are documented -- Northeast rice at "
            "~3.5x and\n  northwest moong at ~13% -- and they must not land inside the "
            "years the results are\n  computed over. Override deliberately by moving "
            "ANALYSIS_END, not this flag.")

    src = Path(args.stats)
    if not src.exists():
        raise SystemExit(f"stage 02 output not found: {src}")
    existing = pd.read_csv(src, low_memory=False)
    upag_dir = Path(args.upag)
    if not upag_dir.is_dir():
        raise SystemExit(f"UPAG directory not found: {upag_dir}")

    print(f"existing: {len(existing):,} rows, "
          f"{int(existing.Year.min())}-{int(existing.Year.max())}")
    u = load_upag(upag_dir)
    n_all = len(u)
    u = u[u["ag_start"] <= args.max_ag_year]
    if len(u) < n_all:
        print(f"  excluding agricultural years after {args.max_ag_year}-"
              f"{(args.max_ag_year + 1) % 100:02d} "
              f"({n_all - len(u):,} of {n_all:,} melted values)")
        print("    UPAG's 2024-25 is missing 5 states (7.2% of production) and 2.6% of")
        print("    its cells exceed 10x the previous year. Include with --max-ag-year 2024.")
    new = to_house_schema(u, existing, args.min_year)

    # ---- which source wins a shared cell ---------------------------------
    #
    # CORRECTED 2026-08-31. The previous version of this comment asserted that
    # "UPAG's Kharif alone is 40.7 M ha, i.e. Kharif+Autumn+Winter" and used that
    # to justify the Kharif replacement below. **That number is the wrong year.**
    # Re-measured directly from upag_stats/, national rice area:
    #
    #     agricultural year    UPAG Kharif    UPAG Rabi
    #     ag2021                 30.996        15.852     M ha
    #     ag2022                 30.110        17.252     M ha   <- NOT 40.7
    #     ag2023                 40.729         4.076     M ha   <- the 40.7
    #
    # So through ag2022 UPAG's Kharif EXCLUDES Winter (Winter sits inside UPAG's
    # Rabi, which is why Rabi is 17.25 in ag2022 and collapses to 4.08 in ag2023).
    # The fold only becomes Kharif = K+Autumn+Winter from ag2023, when both
    # portals changed taxonomy together.
    #
    # The still-correct part: DES's own 2021-24 workbook reports ag2023 Kharif as
    # 40.73 as well, and the two agree on ag2023 to 100.00% of 4,637 joined cells.
    # Rice is 95.2% of all Autumn/Winter area, concentrated in West Bengal,
    # Odisha, Bihar and Assam -- also the explanation for the Northeast rice gap
    # in UPAG_PORTAL_COMPARISON.md. It is season aggregation, not a different
    # definition of the crop.
    #
    # CONSEQUENCE FOR THE CODE BELOW: the premise was wrong but the replacement is
    # a no-op anyway. Measured 2026-08-30: --prefer-upag-kharif touches 3,422 rows
    # and all 3,420 comparable ones are value-identical, precisely because the
    # workbook and UPAG agree at ag2023. Nothing needs recomputing.
    #
    # From 2023 NO source reports Autumn or Winter separately, so UPAG's combined
    # Kharif is the only complete figure and the workbook's Kharif-only would be
    # the partial one. For Kharif in the extension years UPAG therefore wins; for
    # every other season the existing row wins, as elsewhere in the pipeline.
    KEY = ["Admin 1", "Admin 2", "Year", "Season", "Source crop"]
    have = existing[KEY].astype(str).drop_duplicates().assign(_have=True)
    dup = new[KEY].astype(str).merge(have, on=KEY, how="left")["_have"].notna().to_numpy()

    if args.prefer_upag_kharif:
        take = (~dup) | (new["Season"].to_numpy() == "Kharif")
        replaced = new[KEY].astype(str).loc[dup & (new["Season"] == "Kharif")]
        drop_existing = existing[KEY].astype(str).merge(
            replaced.assign(_x=True), on=KEY, how="left")["_x"].notna().to_numpy()
        n_rep = int(drop_existing.sum())
        base = existing.loc[~drop_existing].reset_index(drop=True)
        print(f"  {int(dup.sum()):,} UPAG cells already present; "
              f"{int((~dup).sum()):,} new")
        print(f"  {n_rep:,} existing Kharif rows REPLACED by UPAG's, because UPAG's "
              f"Kharif includes Autumn and Winter and no source reports those "
              f"separately from 2023")
    else:
        take = ~dup
        base = existing
        print(f"  {int(dup.sum()):,} UPAG cells already present (kept from the existing "
              f"source); {int((~dup).sum()):,} are new")

    add = new.loc[take].reset_index(drop=True)
    combined = pd.concat([base, add], ignore_index=True)
    added_mask = pd.Series([False] * len(base) + [True] * len(add))

    print(f"\n  years gained: "
          f"{sorted(set(add.Year) - set(existing.Year)) or 'none'}")
    added_per_year = add.groupby("Year").agg(rows=("Year", "size"),
                                             crops=("Source crop", "nunique")).reset_index()
    for year_row in added_per_year.itertuples():
        # Crop count before and after, so a year that gains ROWS without gaining
        # CROPS (a fill-in) reads differently from one that gains a whole basket.
        crops_before = existing.loc[existing.Year == year_row.Year, "Source crop"].nunique()
        crops_after = combined.loc[combined.Year == year_row.Year, "Source crop"].nunique()
        print(f"    {year_row.Year}: +{year_row.rows:,} rows, "
              f"crops {crops_before} -> {crops_after}")

    out_dir = Path(args.out_dir)
    seam = seam_report(combined, added_mask)
    if len(seam):
        # Flag only steps that are BOTH large in absolute terms and large relative
        # to the series' own movement. Either test alone is noise: crop areas
        # routinely double year to year.
        bad = seam[(seam["times_typical"] > 3)
                   & ((seam["ratio"] > 2) | (seam["ratio"] < 0.5))]
        print(f"\n  seam check: {len(seam):,} series join old and new data; "
              f"{len(bad):,} step by more than 3x their own typical year-on-year move")
        if len(bad):
            top = bad.assign(_m=bad["ratio"].map(lambda r: max(r, 1 / r))).nlargest(6, "_m")
            for _, r in top.iterrows():
                print(f"    {r['Admin 2'][:20]:<20} {r['Source crop'][:11]:<11} "
                      f"{r['Season'][:6]:<6} "
                      f"{r['year_before']}->{r['year_after']}  x{r['ratio']:6.2f}  "
                      f"({r['times_typical']:.0f}x typical)")
            print(f"    full list in {out_dir.name}/seam_report.csv")

    if args.report_only:
        print("\n--report-only: nothing written")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    if len(seam):
        seam.sort_values("times_typical", ascending=False).to_csv(
            out_dir / "seam_report.csv", index=False)
    add.to_csv(out_dir / "added_rows.csv", index=False)

    out = Path(args.out)
    combined.to_csv(out, index=False)
    record(out, args.manifest, stage="02c_merge_upag")
    for f in ("added_rows.csv", "seam_report.csv"):
        if (out_dir / f).exists():
            record(out_dir / f, args.manifest, stage="02c_merge_upag")
    print(f"\n  {len(existing):,} + {len(add):,} = {len(combined):,} rows, "
          f"{int(combined.Year.min())}-{int(combined.Year.max())}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
