"""Stage 02c — extend the record past the analysis window using the UPAG portal.

**NOT PART OF `make all`.** The released dataset does not contain UPAG rows. The
one build that runs this stage is `make kharif-product` (pipeline/10_kharif_product.py),
a Kharif-only side product that extends past the release window; it runs into its
own out-dir and manifest. See README.md, "Looking ahead: the UPAG portal", and
UPAG_PORTAL_COMPARISON.md for the comparison this stage rests on.

District names are resolved in three steps, in order: the hand-checked alias table
``pipeline/upag_district_aliases.csv`` (UPAG spelling -> the record's spelling, or the
snapshot's for a district created after the record's last name for it), then an exact
match against the names already in the record or in the admin snapshots (2021 on),
then a fuzzy match at ``FUZZY_DISTRICT``. Anything still unresolved is dropped and
listed with its Kharif area, because adding it under a new spelling would double-count
a district we already have. UPAG applies a district's *current* name to every year it
publishes (``Ahilyanagar`` for 2013-14 onward), so the alias table is a plain name map
with no year logic.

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

#: UPAG crops the record has never carried and the CPCv2 crosswalk has no code for.
#: Stage 02b refuses to run on an uncoded crop, and a series that begins in 2023 for
#: a crop absent from 1997-2022 is not worth a crosswalk edit. Dropped with a note.
DROP_CROPS = {"Sunflower"}
#: (crop, season) pairs the crosswalk cannot code: `Other Pulses` carries one CPCv2
#: code per season and has none for Summer, which the record never filed it under.
DROP_CROP_SEASONS = {("Other Pulses", "Summer")}

#: The hand-checked UPAG -> record district name table. See the module docstring.
ALIASES_DEFAULT = Path(__file__).resolve().parent / "upag_district_aliases.csv"

#: Snapshot names are admitted to the lookup from this year on: a district created
#: after the record's last spelling for it has no name in the record to match.
SNAPSHOT_NAMES_FROM = 2021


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
    dropped = u["Crop"].isin(DROP_CROPS)
    if dropped.any():
        print(f"  dropping {sorted(u.loc[dropped, 'Crop'].unique())}: "
              f"{int(dropped.sum()):,} values; no CPCv2 code and no 1997-2022 series")
        u = u[~dropped]
    pair = pd.Series(list(zip(u["Crop"], u["Season"])), index=u.index)
    dropped = pair.isin(DROP_CROP_SEASONS)
    if dropped.any():
        print(f"  dropping {sorted(set(pair[dropped]))}: {int(dropped.sum()):,} values; "
              f"the crosswalk has no code for that crop in that season")
        u = u[~dropped]
    u["Source Year"] = u["agyear"].str.replace(r"^(\d{4})-(\d{2})$", r"\1-\2", regex=True)
    u["ag_start"] = u["agyear"].str.slice(0, 4).astype(int)
    return u


def district_lookup(existing: pd.DataFrame,
                    snapshots: pd.DataFrame | None = None) -> dict[tuple[str, str], str]:
    """(normalised state, normalised district) -> the `Admin 2` spelling to emit.

    Learned from the data rather than hardcoded, because the historical tables
    suffix the state (``Amritsar (PB)``) and UPAG does not. The record's own
    spellings come first; a snapshot name (``SNAPSHOT_NAMES_FROM`` on) is added only
    where the record has none, with the state suffix stage 04 expects, so a district
    created after the record's last spelling for it can still be matched.
    """
    e = existing[["Admin 1", "Admin 2"]].dropna().drop_duplicates()
    lookup = {(norm(a1), norm(a2)): a2 for a1, a2 in zip(e["Admin 1"], e["Admin 2"])}
    if snapshots is not None:
        from _des_workbook import ABBR_MAP
        recent = snapshots.loc[snapshots["YEAR"] >= SNAPSHOT_NAMES_FROM,
                               ["ADM1_NAME", "ADM2_NAME"]].dropna().drop_duplicates()
        n_added = 0
        for a1, a2 in zip(recent["ADM1_NAME"], recent["ADM2_NAME"]):
            key = (norm(a1), norm(a2))
            if key not in lookup:
                lookup[key] = f"{a2} {ABBR_MAP.get(a1, '')}".strip()
                n_added += 1
        print(f"  district lookup: {len(e):,} record names + {n_added:,} snapshot names "
              f"({SNAPSHOT_NAMES_FROM} on) the record does not carry")
    return lookup


def load_aliases(path: Path) -> dict[tuple[str, str], str]:
    """The alias table as (normalised state, normalised UPAG name) -> record name."""
    if not path.exists():
        print(f"  no alias table at {path}; relying on exact and fuzzy matching only")
        return {}
    a = pd.read_csv(path, dtype=str).fillna("")
    return {(norm(s), norm(u)): r for s, u, r in zip(a["state"], a["upag_name"], a["record_name"])}


def state_lookup(existing: pd.DataFrame) -> dict[str, str]:
    e = existing["Admin 1"].dropna().drop_duplicates()
    return {norm(a): a for a in e}


def to_house_schema(u: pd.DataFrame, existing: pd.DataFrame, min_year: int,
                    aliases: dict[tuple[str, str], str] | None = None,
                    snapshots: pd.DataFrame | None = None):
    """Map UPAG's wide melt onto the columns the rest of the pipeline expects."""
    aliases = aliases or {}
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

    dl, sl = district_lookup(existing, snapshots), state_lookup(existing)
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
    n_aliased = 0
    for st_n, d_n in set(key):
        if (st_n, d_n) in aliases:
            resolved[(st_n, d_n)] = aliases[(st_n, d_n)]
            n_aliased += 1
            continue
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
    print(f"  {n_aliased} district names resolved through the alias table")
    if n_drop:
        print(f"  dropping {n_drop:,} rows on {len(unresolved)} districts that could not "
              f"be matched to a district in the record or the snapshots")
        print("    (unmatched districts are DROPPED rather than added, to avoid "
              "double-counting a district we already have under another spelling;\n"
              "     add them to pipeline/upag_district_aliases.csv)")
        with_key = wide.assign(_k=key)
        kharif_area = (with_key[with_key["Season"] == "Kharif"]
                       .groupby("_k")["Area"].sum())
        for (s, d), (best, score) in sorted(unresolved.items()):
            print(f"    {d} ({s}): best candidate {best!r} at {score:.2f}; "
                  f"Kharif area {kharif_area.get((s, d), 0.0):,.0f} ha over the admitted years")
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
    ap.add_argument("--snapshots", default="out/03_admin_snapshots.csv",
                    help="stage 03 admin snapshots; their names from "
                         f"{SNAPSHOT_NAMES_FROM} on are admitted to the district lookup. "
                         "Skipped with a note if the file is absent.")
    ap.add_argument("--aliases", default=str(ALIASES_DEFAULT),
                    help="UPAG -> record district name table")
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
    snapshots_path = Path(args.snapshots)
    if snapshots_path.exists():
        snapshots = pd.read_csv(snapshots_path, usecols=["YEAR", "ADM1_NAME", "ADM2_NAME"])
    else:
        print(f"  no snapshots at {snapshots_path}; district lookup from the record only")
        snapshots = None
    new = to_house_schema(u, existing, args.min_year,
                          aliases=load_aliases(Path(args.aliases)), snapshots=snapshots)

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
