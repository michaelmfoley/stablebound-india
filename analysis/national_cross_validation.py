"""Check the crop record against ICRISAT and FAOSTAT, and list the cells that look wrong.

This is a diagnostic. It reads stage 02's output and two outside datasets, and writes a
report to out/cross_validation/. Nothing in the pipeline reads that report, so nothing
here can change the released data. Three other scripts import this file's loaders:
analysis/national_comparison.py (the comparison the paper reports),
analysis/cross_validation_explorer.py and analysis/case_audit.py.

Why it exists
-------------
The Odisha Summer rice defect of agricultural year 2012-13, an area inflated 32 times
inside the analysis window, was found by accident. Nothing compared our totals with
anything outside the record, so there was no way to tell whether it was the only error
of its kind or one of many. This script is that comparison.

What it does
------------
1. Loads three datasets into the same shape (crop, year, area, production): our stage 02
   output, ICRISAT's district data summed to national totals, and FAOSTAT's national
   series.

2. Runs four tests. One test is not enough, because the errors found so far are of
   different kinds and each kind is invisible to some tests:

   A. National totals. Our area and production for each crop and year against ICRISAT
      and FAOSTAT. Catches values that are simply wrong (Odisha's rice area), and crop
      names counted twice under two vocabularies (the DES workbook's moong and tur,
      about 220,000 ha).
   B. Season shares, per state and crop. Catches one season's area filed under another.
      Madhya Pradesh filed its entire 2009-10 rice crop, 1.593 M ha, as "Whole Year", with
      Kharif at exactly zero. The annual total is right, so test A, ICRISAT and FAOSTAT
      all see a normal year. Half of the apparent national collapse in 2009 Kharif rice
      is this one relabelling.
   C. Area against production, per state, crop and season. Catches one column jumping
      while the other stays put, which is what a corrupt column looks like (Odisha
      again: area 32 times the neighbouring years, production unchanged).
   D. Coverage, per state and crop. Catches years with no report inside the pair's own
      reporting span (Jharkhand 2000-01; gram before 2021). The national total then
      reads too low.

3. Writes three files to out/cross_validation/: flagged_cells.csv (every flag from all
   four tests), crop_offsets.csv (each crop's usual offset from each reference) and
   summary.json (the counts).

How test A decides a difference is large
----------------------------------------
Each crop is compared with its own usual offset from the reference, not with zero. The
offsets are real and stable: we sit 24% below ICRISAT on onion and 4% above on maize,
year after year, because the sources cover different districts or define the crop
differently, not because either is wrong. Scored against zero, those constant gaps
would hide every real error. crop_offsets.csv publishes the offsets so they can be
questioned.

    python analysis/national_cross_validation.py
    python analysis/national_cross_validation.py --report-only
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Find the repository root from wherever this is run. A script knows its own location
# (`__file__`); a notebook does not, so start from the working folder instead. Then
# walk up until a folder containing pipeline/_paths.py turns up.
try:
    _START = Path(__file__).resolve().parent
except NameError:                                  # notebook: no __file__
    _START = Path.cwd().resolve()
REPO = next(p for p in (_START, *_START.parents)
                  if (p / "pipeline" / "_paths.py").exists())
sys.path.insert(0, str(REPO / "pipeline"))
from _paths import record, require, resolve_root  # noqa: E402
from _window import ANALYSIS_START  # noqa: E402

#: Our crop name -> ICRISAT's column prefix, for three crops ICRISAT does report but the
#: shipped crop key leaves blank. Each was checked against ICRISAT's column headers.
ICRISAT_CROPKEY_EXTRA = {
    "Linseed": "LINSEED",
    "Safflower": "SAFFLOWER",
    "Gram": "CHICKPEA",
}

#: ICRISAT reports these crops of ours only as one combined total. Both sides are summed
#: to the group before comparing.
ICRISAT_GROUPS = {
    "MINOR PULSES": ["Moong(Green Gram)", "Masoor", "Urad", "Moth", "Khesari",
                     "Horse-gram", "Cowpea(Lobia)", "Peas & beans (Pulses)",
                     "Other Pulses", "Lentil"],
}

#: FAOSTAT item name -> our crop name. The FAOSTAT export identifies crops by name, not by
#: CPCv2 code, so the two are matched by name. A FAOSTAT item missing from this list is
#: not compared.
FAOSTAT_CROPKEY = {
    "Rice": "Rice",
    "Wheat": "Wheat",
    "Maize (corn)": "Maize",
    "Sorghum": "Jowar",
    "Millet": "Bajra",
    "Barley": "Barley",
    "Chick peas, dry": "Gram",
    "Lentils, dry": "Masoor",
    "Sugar cane": "Sugarcane",
    "Groundnuts, excluding shelled": "Groundnut",
    "Soya beans": "Soyabean",
    "Rape or colza seed": "Rapeseed &Mustard",
    "Sesame seed": "Sesamum",
    "Linseed": "Linseed",
    "Safflower seed": "Safflower",
    "Castor oil seeds": "Castor seed",
    "Sunflower seed": "Sunflower",
    "Potatoes": "Potato",
    "Onions and shallots, dry (excluding dehydrated)": "Onion",
    "Unmanufactured tobacco": "Tobacco",       # the export's wording; "Tobacco, unmanufactured" matches nothing
    "Bananas": "Banana",
    "Coconuts, in shell": "Coconut",
    "Ginger, raw": "Ginger",
    "Green garlic": "Garlic",                   # FAOSTAT's only garlic item
    "Cassava, fresh": "Tapioca",
    "Sweet potatoes": "Sweet potato",
    "Jute, raw or retted": "Jute",
    # Added 2026-09-11. These crops had been reported as having no national reference,
    # but FAOSTAT carries each of them under the item name shown.
    "Pigeon peas, dry": "Arhar/Tur",
    "Areca nuts": "Arecanut",
    "Cashew nuts, in shell": "Cashewnut",
    "Pepper (Piper spp.), raw": "Black pepper",
    "Chillies and peppers, dry (Capsicum spp., Pimenta spp.), raw": "Dry chillies",
    # Cotton is not in this list, so it is not compared with FAOSTAT at all. FAOSTAT
    # reports unginned seed cotton ("Seed cotton, unginned"); ours is ginned lint.
}

#: FAOSTAT items whose area is not compared (their production still is). FAOSTAT reports
#: harvested area and we report planted area; for most crops in India the two differ by a
#: percent or two, which the per-crop offset absorbs. Items listed here are exceptions.
#: Seed cotton is listed but has no effect while it is missing from FAOSTAT_CROPKEY.
FAOSTAT_AREA_INCOMPARABLE = {"Seed cotton, unginned"}

#: (source, crop, measure) combinations left out of test A because the two sides measure
#: different things. Leaving them to the per-crop offset does not work: around a usual
#: offset of +887%, no deviation means anything.
#:
#: ICRISAT's sugarcane production is gur (jaggery) equivalent, not cane. Its implied yield
#: is 6.0-7.3 t/ha over 2008-2013, against our 65-73 t/ha and a true cane yield of about
#: 70. Its sugarcane area agrees with ours to about 10%, so area is still compared.
INCOMPARABLE = {
    ("ICRISAT", "Sugarcane", "prod"),
}

#: National totals below these are not scored in test A. At that size a percentage
#: difference mostly reflects rounding and which districts each source happens to cover.
#: 50,000 ha is about 0.03% of India's cropped area.
MIN_AREA_HA = 50_000.0
MIN_PROD_MT = 50_000.0


def norm_crop(s: object) -> str:
    return " ".join(str(s).strip().lower().split())


# ---------------------------------------------- step 1: load the three datasets

def load_ours(path: Path) -> pd.DataFrame:
    """Load stage 02's output, with both year conventions.

    Our `Year` is the harvest year, so Rabi and Summer sit one year after the
    agricultural year they belong to. The two references use different conventions
    (ICRISAT the agricultural year, FAOSTAT the harvest year), so this adds `ag`, the
    agricultural start year read from `Source Year`, and keeps `Year` as well. Treating
    both references as one convention once made FAOSTAT appear to "diverge in recent
    years": the mismatch is invisible while a series is flat and shows only where it
    changes quickly.
    """
    ours = pd.read_csv(path, low_memory=False, usecols=[
        "Admin 1", "Admin 2", "Year", "Source Year", "Season", "Source crop",
        "Area Planted: ha", "Quantity Produced: MT", "Yield: MT/ha (Reported)"])
    
    # `ag` is the first year of the `Source Year` label ("2012-13" -> 2012). Everything
    # below keys on it.
    ours["ag"] = pd.to_numeric(ours["Source Year"].astype(str).str.slice(0, 4),
                               errors="coerce")
    ours = ours[ours["ag"].notna()]
    ours["ag"] = ours["ag"].astype(int)
    ours["area"] = pd.to_numeric(ours["Area Planted: ha"], errors="coerce")
    ours["prod"] = pd.to_numeric(ours["Quantity Produced: MT"], errors="coerce")

    # Use the crop names the released data uses. The DES 2021-24 workbook renamed three
    # crops; stage 02b merges each back into its historical name by CPCv2 code, and the
    # same three renames are repeated here. Without them each renamed crop would be
    # scored as a separate crop with a three-year series.
    ours["Source crop"] = ours["Source crop"].replace(
        {"Tur": "Arhar/Tur", "Moong": "Moong(Green Gram)", "Lentil": "Masoor"})
    return ours


def load_icrisat(path: Path, cropkey: Path) -> tuple[pd.DataFrame, dict[str, str]]:
    """Load ICRISAT's district data and sum it to national totals per crop and year.

    ICRISAT's `Year` is the agricultural start year, the same as our `ag`. Its units are
    1000 ha and 1000 t; this converts them to ha and t. Returns the totals and the crop
    mapping that was used.
    """
    icrisat = pd.read_csv(path, low_memory=False)
    # Header cells arrive quoted in this export; strip so the column lookups match.
    icrisat.columns = [c.strip().strip('"') for c in icrisat.columns]
    key = pd.read_csv(cropkey)
    key.columns = [c.strip().lstrip("﻿") for c in key.columns]
    mapping = {r["crop"]: r["icrisat_crop"] for _, r in key.iterrows()
               if isinstance(r.get("icrisat_crop"), str) and r["icrisat_crop"].strip()}
    mapping.update(ICRISAT_CROPKEY_EXTRA)

    rows = []
    for our_crop, stem in mapping.items():
        # ICRISAT's columns are named "<CROP> AREA (1000 ha)" and "<CROP> PRODUCTION
        # (1000 tons)", hence the x1000 below.
        area_col = f"{stem} AREA (1000 ha)"
        prod_col = f"{stem} PRODUCTION (1000 tons)"
        if area_col not in icrisat.columns:
            continue
        # Some crops have an area column but no production column. They still count
        # for area: the production aggregation is then a stand-in (a row count) that
        # is replaced with NaN just below, so every crop's table has the same columns.
        national = icrisat.groupby("Year").agg(
            area=(area_col, "sum"),
            prod=(prod_col, "sum") if prod_col in icrisat.columns else (area_col, "size"))
        national["area"] *= 1e3
        national["prod"] = (national["prod"] * 1e3
                            if prod_col in icrisat.columns else np.nan)
        rows.append(national.reset_index().assign(crop=our_crop))

    # The combined groups (ICRISAT_GROUPS). Only ICRISAT's side is summed here; our
    # side is summed in detector_a.
    for stem in ICRISAT_GROUPS:
        area_col = f"{stem} AREA (1000 ha)"
        prod_col = f"{stem} PRODUCTION (1000 tons)"
        if area_col not in icrisat.columns:
            continue
        national = icrisat.groupby("Year").agg(area=(area_col, "sum"),
                                               prod=(prod_col, "sum"))
        national[["area", "prod"]] *= 1e3
        # A "__group__" prefix on the crop name marks a group total, so later steps
        # can tell it from a single crop.
        rows.append(national.reset_index().assign(crop=f"__group__{stem}"))

    reference = pd.concat(rows, ignore_index=True).rename(columns={"Year": "ag"})
    return reference, mapping


def load_faostat(path: Path) -> pd.DataFrame:
    """Load FAOSTAT's national series for India: harvested area and production.

    FAOSTAT's year is the harvest year ("the calendar year in which the bulk of the
    harvest took place"), not the agricultural start year. It is still stored in a
    column called `ag`, because test A joins every reference on that one column and
    then tries FAOSTAT at two alignments (see ALIGNMENTS). The national comparison the
    paper reports (analysis/national_comparison.py) renames it to `year` and joins it
    to our harvest year directly.

    FAOSTAT's area is harvested and ours is planted; see FAOSTAT_AREA_INCOMPARABLE.
    """
    # utf-8-sig: the export starts with a byte-order mark, which would otherwise
    # become part of the first column's name.
    faostat = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)

    # The export holds many measures (yield, stocks, ...); only these two are
    # comparable with ours.
    faostat = faostat[faostat["Element"].isin(["Area harvested", "Production"])]
    faostat["Value"] = pd.to_numeric(faostat["Value"], errors="coerce")

    # One row per (crop, year), with area and production side by side.
    # aggfunc="first" rather than "sum": there should be exactly one value per
    # cell, and summing would hide a duplicated row in the export.
    wide = (faostat.pivot_table(index=["Item", "Year"], columns="Element",
                                values="Value", aggfunc="first").reset_index())
    wide.columns.name = None
    wide = wide.rename(columns={"Area harvested": "area", "Production": "prod",
                                "Year": "ag", "Item": "item"})
    wide["crop"] = wide["item"].map(FAOSTAT_CROPKEY)

    # Blank only the area, not the whole row, for items in FAOSTAT_AREA_INCOMPARABLE:
    # their production is still comparable.
    wide.loc[wide["item"].isin(FAOSTAT_AREA_INCOMPARABLE), "area"] = np.nan

    # Drop items with no match in FAOSTAT_CROPKEY. Unmatched means "we cannot say
    # these are the same crop", which is not the same as "they disagree".
    return wide[wide["crop"].notna()][["crop", "ag", "area", "prod"]]


# ------------------------------- step 2, test A: national totals against the references

# Which year convention each reference uses. This was measured, not assumed: each
# crop's series was scored against the reference at offset 0 and at offset +1 from our
# agricultural year, and the offset with less scatter around the crop's median won.
#
#     ICRISAT   agricultural start year   18 of 19 crops, every Rabi crop included
#               (wheat 0.4% scatter at offset 0 vs 2.8% at +1; barley 1.0 vs 10.5)
#     FAOSTAT   harvest year              Kharif crops 7 of 8 at offset 0, Rabi 6 of 8 at +1
#               (rapeseed 2.1% at +1 vs 10.3% at 0; sugarcane 1.2 vs 6.9)
#
# FAOSTAT splits exactly along the Kharif/Rabi line, which is what a harvest-year
# convention looks like: a Rabi crop sown in year Y is harvested in Y+1. Our published
# `Year` is already the harvest year, so the paper's comparison joins FAOSTAT to it
# directly. This file instead keeps everything on the agricultural year and tries
# FAOSTAT at both offsets (ALIGNMENTS, below).

#: Not used anywhere in this file or the scripts that import it.
_LATE_SEASONS = {"Rabi", "Summer"}


def dominant_season(ours: pd.DataFrame) -> pd.Series:
    """Each crop's largest season by total area.

    Not used by the tests in this file; analysis/cross_validation_explorer.py uses it
    (as DOM_SEASON).
    """
    return (ours.groupby(["Source crop", "Season"])["area"].sum().reset_index()
            .sort_values("area", ascending=False)
            .drop_duplicates("Source crop").set_index("Source crop")["Season"])


def ours_national(ours: pd.DataFrame, year_col: str = "ag") -> pd.DataFrame:
    """Our national totals per crop and year, on the year column given."""
    n = ours.groupby(["Source crop", year_col], as_index=False).agg(
        area=("area", "sum"), prod=("prod", "sum"))
    return n.rename(columns={"Source crop": "crop", year_col: "ag"})


#: The year alignments test A tries for each reference, as an offset from our
#: agricultural year: 0 means the reference's year Y is our agricultural year Y; 1 means
#: it is our Y-1. ICRISAT fits 0 for 18 of 19 crops, so only 0 is tried. On our
#: agricultural year, FAOSTAT's Kharif crops fit 0 and its Rabi crops fit 1 (the note
#: above), so both are tried, and a cell is flagged only if it looks wrong under both.
#: No flag then depends on which alignment is right for that crop. The cost: a real
#: error that happens to look acceptable under either alignment is missed.
ALIGNMENTS = {"ICRISAT": (0,), "FAOSTAT": (0, 1)}


def _compare(mine: pd.DataFrame, ref: pd.DataFrame, src: str, off: int,
             start: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score one reference at one alignment.

    The reference's years are shifted onto our agricultural year first, so `ag` means
    the same thing in every row returned. Returns the scored cells and, per crop, the
    offset summary that goes into crop_offsets.csv.
    """
    shifted_ref = ref.copy()
    shifted_ref["ag"] = shifted_ref["ag"] - off   # reference year -> our ag year
    joined = mine.merge(shifted_ref, on=["crop", "ag"], suffixes=("_ours", "_ref"))
    joined = joined[joined["ag"] >= start]

    recs, offs = [], []
    for measure in ("area", "prod"):
        ours_values = joined[f"{measure}_ours"]
        ref_values = joined[f"{measure}_ref"]

        # Both sides must be above the floor (MIN_AREA_HA / MIN_PROD_MT): a percentage
        # difference on a near-zero total can be huge without meaning anything.
        floor = MIN_AREA_HA if measure == "area" else MIN_PROD_MT
        comparable = (ours_values.notna() & ref_values.notna()
                      & (ref_values > floor) & (ours_values > floor)
                      & ~joined["crop"].map(
                          lambda c: (src, c, measure) in INCOMPARABLE))
        sub = joined[comparable].copy()
        if sub.empty:
            continue

        # Our value's percentage difference from the reference.
        sub["pct"] = 100 * (ours_values[comparable] / ref_values[comparable] - 1)
        sub["measure"], sub["source"], sub["align"] = measure, src, off

        # Each crop's median difference across years is its usual offset. A cell's
        # deviation (`dev_pp`) is its difference minus that offset.
        median_offset = sub.groupby("crop")["pct"].median()
        offs.append(pd.DataFrame({
            "source": src, "measure": measure, "align_offset": off,
            "median_offset_pct": median_offset.round(2),
            "n_years": sub.groupby("crop")["pct"].size(),
            "iqr_pp": sub.groupby("crop")["pct"].agg(
                lambda s: s.quantile(.75) - s.quantile(.25)).round(2)}).reset_index())
        sub["baseline_pct"] = sub["crop"].map(median_offset)
        sub["dev_pp"] = sub["pct"] - sub["baseline_pct"]
        recs.append(sub)
    empty = pd.DataFrame()
    return (pd.concat(recs, ignore_index=True) if recs else empty,
            pd.concat(offs, ignore_index=True) if offs else empty)


def detector_a(ours: pd.DataFrame, refs: dict[str, pd.DataFrame],
               start: int, dev_pp: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Test A: compare our national totals with each reference.

    A cell (crop, year, measure, reference) is flagged when its deviation from the
    crop's usual offset is more than `dev_pp` percentage points under every alignment
    tried for that reference. For each flagged cell the best-fitting alignment is the
    one reported, so the deviation shown is the smallest one.

    Everything is keyed on our agricultural year, with the reference shifted onto it.
    That is what lets two alignments be compared cell by cell.

    Returns the flagged cells and the offset table (crop_offsets.csv).
    """
    # Our national totals, plus our side of the ICRISAT group totals (ICRISAT's side
    # is summed in load_icrisat).
    mine = ours_national(ours, "ag")
    for stem, members in ICRISAT_GROUPS.items():
        g = (mine[mine.crop.isin(members)].groupby("ag", as_index=False)
             .agg(area=("area", "sum"), prod=("prod", "sum")))
        if len(g):
            mine = pd.concat([mine, g.assign(crop=f"__group__{stem}")], ignore_index=True)

    all_flags, all_offsets = [], []
    KEY = ["crop", "ag", "measure", "source"]
    for src, ref in refs.items():
        per = {}
        for off in ALIGNMENTS.get(src, (0,)):
            cmp_, offs = _compare(mine, ref, src, off, start)
            if len(cmp_):
                per[off] = cmp_
            if len(offs):
                all_offsets.append(offs)
        if not per:
            continue
        # For each cell, find the alignment that fits best. The cell is flagged below
        # only if even that best fit is beyond the threshold.
        stacked = pd.concat(per.values(), ignore_index=True)
        stacked["absdev"] = stacked["dev_pp"].abs()
        worst = stacked.groupby(KEY)["absdev"].min().rename("min_absdev")
        best = (stacked.sort_values("absdev").drop_duplicates(KEY)
                .merge(worst, on=KEY))
        best["n_alignments"] = len(per)
        all_flags.append(best)

    allcmp = pd.concat(all_flags, ignore_index=True)
    flagged = allcmp[allcmp["min_absdev"] > dev_pp].copy()
    return flagged, (pd.concat(all_offsets, ignore_index=True)
                     if all_offsets else pd.DataFrame())


def attribute(ours: pd.DataFrame, crop: str, ag: int, measure: str,
              cover: float = 0.95, jump_pct: float = 10.0,
              year_col: str = "ag") -> tuple[str, str, float]:
    """For a cell flagged by test A, name the states and districts behind it.

    Each state's (then each district's) value in the flagged year is compared with the
    mean of the years either side, the same breakdown that was first done by hand for
    Odisha. The list stops once it covers `cover` of the total change, or at eight
    names, so a broad difference in definition does not list every district in India.

    This only runs when our own national series jumps by more than `jump_pct` that
    year. If it does not, the difference lies with the reference or with definitions,
    and there is nothing in our record to point at. Returns (states, districts, our
    own jump in percent).
    """
    col = "area" if measure == "area" else "prod"

    # Use the same year column the flag was raised on; otherwise the neighbouring
    # years compared against would be a different year's crop.
    sub = ours[(ours["Source crop"] == crop) & ours[year_col].between(ag - 2, ag + 2)]

    if sub.empty:
        return "", "", float("nan")
    tot = sub.groupby(year_col)[col].sum()
    nb = [y for y in (ag - 1, ag + 1) if y in tot.index]

    if ag not in tot.index or not nb:
        return "", "", float("nan")
    base = tot[nb].mean()
    self_jump = 100 * (tot[ag] / base - 1) if base > 0 else float("nan")

    if not np.isfinite(self_jump) or abs(self_jump) < jump_pct:
        return "", "", round(float(self_jump), 2) if np.isfinite(self_jump) else float("nan")
    out = []
    
    for level in ("Admin 1", "Admin 2"):
        p = sub.pivot_table(index=level, columns=year_col, values=col, aggfunc="sum")
        if ag not in p.columns:
            out.append("")
            continue
        nb = [c for c in (ag - 1, ag + 1) if c in p.columns]
        base = p[nb].mean(axis=1) if nb else pd.Series(0.0, index=p.index)
        delta = (p[ag].fillna(0) - base.fillna(0)).sort_values(key=abs, ascending=False)
        total = delta.sum()
        if not np.isfinite(total) or abs(total) < 1e-9:
            out.append("")
            continue
        run, names = 0.0, []
        for name, v in delta.items():
            names.append(f"{name} ({v/1e3:+,.0f}k)")
            run += v
            if abs(run) >= abs(total) * cover or len(names) >= 8:
                break
        out.append("; ".join(names))
    return out[0], out[1], round(float(self_jump), 2)


# ------------------------------------------- step 2, test B: season relabelling

def detector_b(ours: pd.DataFrame, start: int, min_share: float = 0.20
               ) -> pd.DataFrame:
    """Test B: one season's area filed under another season.

    For each state and crop, flags a year in which a season that normally carries at
    least `min_share` of the area (including in the years either side) falls to almost
    nothing, while the state's annual total for the crop stays within 25% of those
    neighbouring years. The unchanged total is what separates a relabelling from a real
    failure of that season, and it is why this is the only test that sees the Madhya
    Pradesh 2009-10 rice case.

    The test runs per state because seasons are regional: winter rice matters in Odisha
    and not in Punjab, and a national share would average the signal away.
    """
    d = ours[ours["ag"] >= start]
    g = (d.groupby(["Admin 1", "Source crop", "ag", "Season"], as_index=False)["area"]
         .sum())
    tot = g.groupby(["Admin 1", "Source crop", "ag"], as_index=False)["area"].sum()
    tot = tot.rename(columns={"area": "total"})
    g = g.merge(tot, on=["Admin 1", "Source crop", "ag"])
    g = g[g["total"] > 0]
    g["share"] = g["area"] / g["total"]

    rows = []
    for (a1, crop), sub in g.groupby(["Admin 1", "Source crop"]):
        piv = sub.pivot_table(index="ag", columns="Season", values="share").fillna(0.0)
        tots = sub.groupby("ag")["total"].first()
        if len(piv) < 5:
            continue
        for season in piv.columns:
            s = piv[season]
            typical = s.median()
            if typical < min_share:
                continue
            for ag, v in s.items():
                if v > 0.02:
                    continue                      # the season is present this year
                prev, nxt = ag - 1, ag + 1
                if prev not in s.index or nxt not in s.index:
                    continue
                if min(s.get(prev, 0), s.get(nxt, 0)) < min_share:
                    continue                      # not a major season in the years either side
                # The annual total must still be there; if it is not, this is a
                # coverage gap (test D), not a relabelling.
                nb = np.mean([tots.get(prev, np.nan), tots.get(nxt, np.nan)])
                if not np.isfinite(nb) or nb <= 0:
                    continue
                kept = tots.get(ag, 0) / nb
                if not (0.75 <= kept <= 1.25):
                    continue
                absorbed = (piv.loc[ag] - piv.loc[[prev, nxt]].mean()).drop(season)
                gainer = absorbed.idxmax() if len(absorbed) else ""
                rows.append(dict(
                    detector="B_season_relabel", measure="area",
                    admin1=a1, crop=crop, ag=int(ag), season=season,
                    typical_share=round(float(typical), 3), share_this_year=round(float(v), 3),
                    annual_total_kept=round(float(kept), 3),
                    absorbed_by=gainer,
                    area_moved_ha=round(float(tots.get(ag, 0) * absorbed.max()), 1)
                    if len(absorbed) else np.nan))
    return pd.DataFrame(rows)


# --------------------------------- step 2, test C: area and production moving apart

def detector_c(ours: pd.DataFrame, start: int, ratio: float = 4.0,
               min_area: float = 20_000.0) -> pd.DataFrame:
    """Test C: area and production moving apart.

    For each state, crop and season, each year is compared with the mean of the years
    either side. Two cases are flagged:

    * Area at least `ratio` times its neighbours while production stays within a
      factor of 2: the area column is wrong. This is the test that isolates the Odisha
      defect, where area is 32 times its neighbours, production is within a few
      percent, and the source's own reported yield falls to 0.02 t/ha.
    * The mirror case, production at least `ratio` times its neighbours while area
      stays within a factor of 2. Either the production column is wrong or the crop
      really recovered (after a drought, say). The test cannot tell which, so these
      rows carry the yields before, at and after the year, and are marked for review.

    The test runs per season rather than on annual totals, because a season missing in
    one year would read as an infinite jump.
    """
    d = ours[ours["ag"] >= start]
    g = (d.groupby(["Admin 1", "Source crop", "Season", "ag"], as_index=False)
         .agg(area=("area", "sum"), prod=("prod", "sum")))
    g = g[g["area"] > 0].sort_values(["Admin 1", "Source crop", "Season", "ag"])
    rows = []
    for (a1, crop, season), s in g.groupby(["Admin 1", "Source crop", "Season"]):
        s = s.reset_index(drop=True)
        A, P, Y = s["area"].values, s["prod"].values, s["ag"].values
        for i in range(1, len(s) - 1):
            if Y[i] - Y[i - 1] != 1 or Y[i + 1] - Y[i] != 1:
                continue
            nbA = (A[i - 1] + A[i + 1]) / 2
            nbP = (P[i - 1] + P[i + 1]) / 2
            if nbA <= 0 or A[i] < min_area:
                continue
            ra = A[i] / nbA
            rp = P[i] / nbP if nbP > 0 else np.nan
            # Area jumps and production does not: the area column is wrong (Odisha).
            if ra >= ratio and (not np.isfinite(rp) or 0.5 <= rp <= 2.0):
                rows.append(dict(
                    detector="C_area_prod_divergence", measure="area",
                    admin1=a1, crop=crop, season=season, ag=int(Y[i]),
                    area_x=round(float(ra), 2),
                    prod_x=round(float(rp), 2) if np.isfinite(rp) else np.nan,
                    excess_ha=round(float(A[i] - nbA), 1)))
            # The mirror case: production jumps and area does not. If the production
            # column is wrong, the source's reported yield moves with it. Ginger is the
            # clearest instance: our national ginger yield swings between 5 and 17 t/ha
            # in adjacent years on an area that barely moves.
            elif (np.isfinite(rp) and abs(rp) >= ratio and 0.5 <= ra <= 2.0
                  and nbP > MIN_PROD_MT):
                # Record the yields. A real drought recovery and a corrupt production
                # column give the same ratio but very different yields: Rajasthan moth
                # in 2003-04 goes from 0.1 to 0.4 t/ha after the 2002 drought, which is
                # real, while a broken column gives a yield the crop cannot reach. The
                # test cannot separate the two, so it reports the yields for a person
                # to judge.
                rows.append(dict(
                    detector="C_prod_area_divergence", measure="prod",
                    admin1=a1, crop=crop, season=season, ag=int(Y[i]),
                    area_x=round(float(ra), 2), prod_x=round(float(rp), 2),
                    excess_mt=round(float(P[i] - nbP), 1),
                    yield_before=round(float(P[i - 1] / A[i - 1]), 2) if A[i - 1] else None,
                    yield_at=round(float(P[i] / A[i]), 2) if A[i] else None,
                    yield_after=round(float(P[i + 1] / A[i + 1]), 2) if A[i + 1] else None,
                    needs_review="genuine recovery vs corrupt column"))
    return pd.DataFrame(rows)


# ---------------------------------------------------- step 2, test D: coverage gaps

def detector_d(ours: pd.DataFrame, start: int) -> pd.DataFrame:
    """Test D: a state and crop with years missing inside their own reporting span.

    The span runs from the pair's first to its last reporting year, so a crop that was
    not grown, or a state that did not exist yet, is not counted as a gap. Pairs with
    fewer than ten reporting years are skipped as too sparse to judge.
    """
    d = ours[(ours["ag"] >= start) & (ours["area"] > 0)]
    g = d.groupby(["Admin 1", "Source crop"])["ag"].agg(["min", "max", "nunique"])
    present = d.groupby(["Admin 1", "Source crop"])["ag"].apply(set)
    rows = []
    for k, r in g.iterrows():
        if r["nunique"] < 10:
            continue
        span = set(range(int(r["min"]), int(r["max"]) + 1))
        missing = sorted(span - present.loc[k])
        if missing:
            rows.append(dict(detector="D_coverage_gap", measure="area",
                             admin1=k[0], crop=k[1],
                             span=f"{int(r['min'])}-{int(r['max'])}",
                             n_reporting=int(r["nunique"]),
                             n_missing=len(missing),
                             missing_years=",".join(str(y) for y in missing)))
    return pd.DataFrame(rows)


# ------------------------------------ step 3: run the four tests and write the report

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root")
    ap.add_argument("--stats", default=str(REPO / "out" / "02_crop_stats_merged.csv"))
    ap.add_argument("--out-dir", default=str(REPO / "out" / "cross_validation"))
    ap.add_argument("--manifest", default=str(REPO / "out" / "manifest.json"))
    ap.add_argument("--start", type=int, default=ANALYSIS_START,
                    help="first agricultural year to score. Defaults to ANALYSIS_START; "
                         "1997 is a partial year and dominates every detector.")
    ap.add_argument("--max-year", type=int, default=None,
                    help="last year to score. Defaults to the last year our record is "
                         "crop-complete; the trailing year is a partial (14 crops of "
                         "50) and every crop absent from it flags as a -100% collapse.")
    ap.add_argument("--dev-pp", type=float, default=15.0,
                    help="detector A: flag deviation from the crop's own median offset "
                         "beyond this many percentage points")
    ap.add_argument("--include-1997", action="store_true",
                    help="score the partial 1997 year too")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    start = 1997 if args.include_1997 else args.start
    root, layout = resolve_root(args.data_root)
    out_dir = Path(args.out_dir)
    print(f"data root: {root}  (layout: {layout})")

    stats = Path(args.stats)
    if not stats.exists():
        raise SystemExit(f"stage 02 output not found: {stats}")
    ours = load_ours(stats)
    print(f"ours:    {len(ours):,} rows, ag {ours.ag.min()}-{ours.ag.max()}, "
          f"{ours['Source crop'].nunique()} crops")

    ic, mapping = load_icrisat(require("icrisat_stats", root, layout),
                               require("icrisat_cropkey", root, layout))
    fao = load_faostat(require("faostat_qcl", root, layout))
    print(f"ICRISAT: ag {int(ic.ag.min())}-{int(ic.ag.max())}, "
          f"{ic.crop.nunique()} mapped crops")
    print(f"FAOSTAT: ag {int(fao.ag.min())}-{int(fao.ag.max())}, "
          f"{fao.crop.nunique()} mapped crops")

    unmapped = sorted(set(ours["Source crop"].dropna())
                      - set(mapping) - set(FAOSTAT_CROPKEY.values())
                      - {m for ms in ICRISAT_GROUPS.values() for m in ms})
    print(f"\n  {len(unmapped)} of our crops have NO external reference and are "
          f"unvalidated by detector A:")
    print(f"    {', '.join(unmapped)}" if unmapped else "    (none)")

    # The last year is partial under both year conventions: our last agricultural year
    # carries 14 of 50 crops, and the last harvest year only Rabi and Summer. Scored
    # against a reference that has the full year, every missing crop would read as a
    # collapse. So, unless --max-year is given, scoring stops at the last year in which
    # at least 80% of the usual number of crops report.
    if args.max_year is None:
        ncrop = ours.groupby("ag")["Source crop"].nunique()
        full = ncrop[ncrop >= 0.8 * ncrop.median()]
        end = int(full.index.max())
    else:
        end = args.max_year
    ours = ours[(ours["ag"] <= end) & (ours["Year"] <= end)]
    print(f"\nscoring ag{start}-{end} "
          f"({'including' if start == 1997 else 'excluding'} the partial 1997; "
          f"the trailing partial year is excluded)")

    # ---- test A ----------------------------------------------------------
    flagA, offsets = detector_a(ours, {"ICRISAT": ic, "FAOSTAT": fao},
                                start, args.dev_pp)
    print(f"\nA  national totals: {len(flagA):,} flagged crop-year-measure cells "
          f"(deviation > {args.dev_pp:g} pp from the crop's own median, under EVERY "
          f"year alignment tested)")
    print("   FAOSTAT is tested at two alignments and a cell is flagged only if both "
          "agree it is\n   anomalous, so no flag depends on the unresolved alignment "
          "question.")
    rowsA = []
    for _, r in flagA.sort_values("dev_pp", key=abs, ascending=False).iterrows():
        # `ag` is already our agricultural year for every reference (detector_a shifts
        # the reference onto it), so the breakdown needs no conversion.
        ag_of = int(r["ag"])
        st, di, jump = attribute(ours, r["crop"], ag_of, r["measure"], year_col="ag")
        rowsA.append(dict(detector="A_national_total", measure=r["measure"],
                          source=r["source"], crop=r["crop"], ag=int(r["ag"]),
                          ours=r[f"{r['measure']}_ours"], reference=r[f"{r['measure']}_ref"],
                          pct=round(r["pct"], 2), baseline_pct=round(r["baseline_pct"], 2),
                          dev_pp=round(r["dev_pp"], 2),
                          dev_pp_worst_alignment=round(r["min_absdev"], 2),
                          align_offset=int(r["align"]),
                          n_alignments_tested=int(r["n_alignments"]),
                          our_series_jump_pct=jump,
                          states=st, districts=di))
    A = pd.DataFrame(rowsA)
    if len(A):
        ours_side = A[A["states"] != ""]
        print(f"   of which {len(ours_side):,} coincide with a jump in OUR OWN series "
              f"(attributable); {len(A) - len(ours_side):,} do not and are reference-side "
              f"or definitional")
        for _, r in ours_side.head(10).iterrows():
            print(f"    {r['crop'][:20]:<20} ag{r['ag']}  {r['measure']:<4} "
                  f"vs {r['source']:<7} {r['pct']:+7.1f}% "
                  f"(dev {r['dev_pp']:+.0f}pp @off{r['align_offset']}, "
                  f"ours {r['our_series_jump_pct']:+.0f}%)  {r['states'][:34]}")

    # ---- tests B, C, D ---------------------------------------------------
    B = detector_b(ours, start)
    print(f"\nB  season relabelling: {len(B):,} (state, crop, year) cells where a season "
          f"vanishes but the annual total survives")
    for _, r in B.sort_values("area_moved_ha", ascending=False).head(8).iterrows():
        print(f"    {r['admin1'][:18]:<18} {r['crop'][:14]:<14} ag{r['ag']}  "
              f"{r['season']:<10} {r['typical_share']:.0%}->{r['share_this_year']:.0%}"
              f"  absorbed by {r['absorbed_by']}  ({r['area_moved_ha']/1e3:,.0f}k ha)")

    C = detector_c(ours, start)
    nA = int((C["detector"] == "C_area_prod_divergence").sum()) if len(C) else 0
    nP = len(C) - nA
    print(f"\nC  internal divergence: {nA:,} cells where AREA moves and production does "
          f"not (a corrupt area column); {nP:,} the mirror case, which needs review "
          f"because a drought recovery has the same shape")
    if nA:
        ca = C[C["detector"] == "C_area_prod_divergence"]
        for _, r in ca.sort_values("excess_ha", ascending=False).head(5).iterrows():
            print(f"    AREA  {r['admin1'][:16]:<16} {r['crop'][:14]:<14} ag{r['ag']}  "
                  f"{r['season']:<10} area x{r['area_x']:.1f} prod x{r['prod_x']:.2f}"
                  f"  (+{r['excess_ha']/1e3:,.0f}k ha)")
    if nP:
        cp = C[C["detector"] == "C_prod_area_divergence"]
        for _, r in cp.sort_values("excess_mt", ascending=False).head(5).iterrows():
            print(f"    PROD  {r['admin1'][:16]:<16} {r['crop'][:14]:<14} ag{r['ag']}  "
                  f"{r['season']:<10} prod x{r['prod_x']:.1f}  yield "
                  f"{r['yield_before']}->{r['yield_at']}->{r['yield_after']} t/ha")

    D = detector_d(ours, start)
    print(f"\nD  coverage gaps: {len(D):,} (state, crop) pairs silent inside their own span"
          f"  [{int(D.n_missing.sum()) if len(D) else 0} missing years total]")
    for _, r in D.sort_values("n_missing", ascending=False).head(6).iterrows():
        print(f"    {r['admin1'][:18]:<18} {r['crop'][:14]:<14} span {r['span']}  "
              f"missing {r['missing_years'][:40]}")

    flagged = pd.concat([f for f in (A, B, C, D) if len(f)], ignore_index=True)
    summary = {
        "scored_from_ag": start,
        "dev_threshold_pp": args.dev_pp,
        "our_crops": int(ours["Source crop"].nunique()),
        "crops_unvalidated_by_A": unmapped,
        "counts": {"A_national_total": len(A), "B_season_relabel": len(B),
                   "C_area_prod_divergence": len(C), "D_coverage_gap": len(D),
                   "total": len(flagged)},
        "reference_spans": {
            "ICRISAT": [int(ic.ag.min()), int(ic.ag.max())],
            "FAOSTAT": [int(fao.ag.min()), int(fao.ag.max())],
            "ours": [int(ours.ag.min()), int(ours.ag.max())],
        },
    }

    if args.report_only:
        print("\n--report-only: nothing written")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    flagged.to_csv(out_dir / "flagged_cells.csv", index=False)
    offsets.to_csv(out_dir / "crop_offsets.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    for f in ("flagged_cells.csv", "crop_offsets.csv", "summary.json"):
        record(out_dir / f, args.manifest, stage="cross_validation")
    print(f"\nwrote {out_dir}/  ({len(flagged):,} flagged cells)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
