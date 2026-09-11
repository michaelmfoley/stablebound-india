"""Cross-validate the crop record against ICRISAT and FAOSTAT, and inventory the defects.

The Odisha agricultural 2012-13 Summer rice defect -- area inflated 32x, +8.36 M ha,
inside the analysis window -- was found by accident. Nothing in the pipeline was
checking our totals against anything external, so there was no way to know whether it
was one of one or one of twenty. This answers that.

**Nothing here feeds the product.** It reads stage 02's output and two external
reference datasets and writes a report. No pipeline stage depends on it.

Four detectors, because a national-total comparison alone is provably insufficient:

    A  national area/production vs ICRISAT and FAOSTAT, per crop and year
    B  season share within (state, crop) -- a season collapsing into another
    C  internal consistency -- area moving while production does not
    D  coverage -- a (state, crop) going silent inside its own reporting span

**Why four.** The defects already found fall into classes that no single test spans:

    class                     example                              annual total
    A value corruption        Odisha Summer rice ag2012, 32x       wrong
    B season mislabelling     MP rice ag2009, all in Whole Year    CORRECT
    C cross-vocab duplication DES workbook moong/tur, 220 kha      wrong
    D coverage gap            Jharkhand 2000-01; Gram pre-2021     too low

Class B is the reason for detector B specifically: Madhya Pradesh's entire ag2009 rice
crop, 1.593 M ha, is filed under `Whole Year` with `Kharif` at exactly zero. The annual
total never moves, so ICRISAT and FAOSTAT both call that year clean -- while half the
apparent national Kharif rice collapse of 2009 is that one relabelling.

**Deviations are scored against each crop's own median offset, not against zero.** The
offsets are real and structural: we sit 24% below ICRISAT on onion and 4% above on maize,
consistently, for reasons of coverage and crop definition rather than error. Scoring
against zero would bury every real signal under those constants. `crop_offsets.csv`
publishes the baselines so they can be argued with.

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

# Find the repo without depending on the working directory. `__file__` exists
# when this file runs as a script; a notebook cell has none, so fall back to the
# cwd and walk up until the marker is found. That makes this work run as
# `python analysis/national_cross_validation.py` from the repo root, as a notebook executed in
# place, or from any other directory.
try:
    _START = Path(__file__).resolve().parent
except NameError:                                  # notebook: no __file__
    _START = Path.cwd().resolve()
REPO = next(p for p in (_START, *_START.parents)
                  if (p / "pipeline" / "_paths.py").exists())
sys.path.insert(0, str(REPO / "pipeline"))
from _paths import record, require, resolve_root  # noqa: E402
from _window import ANALYSIS_START  # noqa: E402

#: Our `Source crop` -> ICRISAT column stem, for pairs the shipped crop key leaves blank
#: although ICRISAT carries the column. Verified against the ICRISAT header, not guessed.
ICRISAT_CROPKEY_EXTRA = {
    "Linseed": "LINSEED",
    "Safflower": "SAFFLOWER",
    "Gram": "CHICKPEA",
}

#: Crops where ICRISAT publishes only a GROUP total that several of ours roll into.
#: Compared as a group sum on both sides; scoring them individually would report a
#: deficit that is an artifact of the grouping rather than a defect.
ICRISAT_GROUPS = {
    "MINOR PULSES": ["Moong(Green Gram)", "Masoor", "Urad", "Moth", "Khesari",
                     "Horse-gram", "Cowpea(Lobia)", "Peas & beans (Pulses)",
                     "Other Pulses", "Lentil"],
}

#: FAOSTAT `Item` -> our `Source crop`. Extends the 10-crop INDIA_CROP_MAPPING in
#: the authors' earlier FAOSTAT crosswalk script, which targets ICRISAT names; this targets
#: ours directly so the join needs no second hop.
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
    "Unmanufactured tobacco": "Tobacco",       # the export names it this way; "Tobacco, unmanufactured" never matched
    "Bananas": "Banana",
    "Coconuts, in shell": "Coconut",
    "Ginger, raw": "Ginger",
    "Green garlic": "Garlic",                   # FAOSTAT's garlic item is called "Green garlic"
    "Cassava, fresh": "Tapioca",
    "Sweet potatoes": "Sweet potato",
    "Jute, raw or retted": "Jute",
    # One-to-one items added 2026-09-11 (review of the co-author's comment 12): these crops
    # were counted as having no national reference while FAOSTAT carries them under one item.
    "Pigeon peas, dry": "Arhar/Tur",
    "Areca nuts": "Arecanut",
    "Cashew nuts, in shell": "Cashewnut",
    "Pepper (Piper spp.), raw": "Black pepper",
    "Chillies and peppers, dry (Capsicum spp., Pimenta spp.), raw": "Dry chillies",
    # Reported by FAOSTAT as UNGINNED seed cotton; ours is ginned lint. Left out of
    # the area comparison deliberately -- see AREA_INCOMPARABLE below.
}

#: FAOSTAT reports HARVESTED area; we report PLANTED. For most crops the two are within
#: a percent or two in India and the median-offset scoring absorbs the difference. These
#: are the ones where the definitions differ enough that a comparison is meaningless.
FAOSTAT_AREA_INCOMPARABLE = {"Seed cotton, unginned"}

#: (source, crop, measure) triples where the two sides measure DIFFERENT THINGS, so no
#: offset can rescue the comparison. Excluded rather than left to the median, because a
#: baseline of +887% makes every deviation around it meaningless too.
#:
#: ICRISAT sugarcane production is GUR (jaggery) equivalent, not cane: its implied yield
#: is 6.0-7.3 t/ha across 2008-2013 where ours is 65-73 t/ha and the true cane figure is
#: ~70. Area agrees to about 10% and is kept.
INCOMPARABLE = {
    ("ICRISAT", "Sugarcane", "prod"),
}

#: Below this, a percentage deviation is dominated by rounding and by which districts
#: each source happens to cover. 50,000 ha nationally is about 0.03% of the cropped area.
MIN_AREA_HA = 50_000.0
MIN_PROD_MT = 50_000.0


def norm_crop(s: object) -> str:
    return " ".join(str(s).strip().lower().split())


# --------------------------------------------------------------------------- loaders

def load_ours(path: Path) -> pd.DataFrame:
    """Stage 02's output, carrying BOTH year conventions.

    `ag` is the agricultural start year, recovered from `Source Year`; `Year` is the
    harvest year (Rabi and Summer at Y+1). The two references are keyed differently --
    ICRISAT on `ag`, FAOSTAT on `Year` -- so both are carried and `REFERENCE_YEAR_KEY`
    decides which each comparison uses. Assuming a single convention for both is what
    made FAOSTAT look like it "diverged in recent years": the mismatch is invisible
    while a series is flat and only surfaces where it moves fast.
    """
    ours = pd.read_csv(path, low_memory=False, usecols=[
        "Admin 1", "Admin 2", "Year", "Source Year", "Season", "Source crop",
        "Area Planted: ha", "Quantity Produced: MT", "Yield: MT/ha (Reported)"])
    # `ag` is the AGRICULTURAL year, taken from the "2012-13" label rather than
    # from `Year` (which is the harvest year). Everything downstream keys on it --
    # see the module docstring on why mixing the two conventions breaks the join.
    ours["ag"] = pd.to_numeric(ours["Source Year"].astype(str).str.slice(0, 4),
                               errors="coerce")
    ours = ours[ours["ag"].notna()]
    ours["ag"] = ours["ag"].astype(int)
    ours["area"] = pd.to_numeric(ours["Area Planted: ha"], errors="coerce")
    ours["prod"] = pd.to_numeric(ours["Quantity Produced: MT"], errors="coerce")
    # Apply stage 02b's crop merge so the comparison uses the SHIPPED vocabulary. The
    # DES 2021-24 workbook renamed three crops, and without this each appears as an
    # unmapped crop with a three-year series while its own historical series is scored
    # separately -- inventing a coverage gap and a reference gap that the product
    # does not have. 02b merges on the shared CPCv2 code; the names are reproduced here
    # rather than importing it, because 02b is a stage and this is a report.
    ours["Source crop"] = ours["Source crop"].replace(
        {"Tur": "Arhar/Tur", "Moong": "Moong(Green Gram)", "Lentil": "Masoor"})
    return ours


def load_icrisat(path: Path, cropkey: Path) -> tuple[pd.DataFrame, dict[str, str]]:
    """ICRISAT apportioned district data, melted to (crop, ag year, measure).

    ICRISAT's `Year` is the agricultural start year, matching our `ag`. Its units are
    1000 ha and 1000 t, converted here so every source is in ha and t.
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
        # ICRISAT names its columns "<CROP> AREA (1000 ha)" / "... PRODUCTION
        # (1000 tons)". The unit is in the header, hence the x1000 below.
        area_col = f"{stem} AREA (1000 ha)"
        prod_col = f"{stem} PRODUCTION (1000 tons)"
        if area_col not in icrisat.columns:
            continue
        # A crop with area but no production column still contributes its area;
        # the (area_col, "size") aggregation is a placeholder overwritten by NaN
        # on the next line, so the frame keeps a consistent shape either way.
        national = icrisat.groupby("Year").agg(
            area=(area_col, "sum"),
            prod=(prod_col, "sum") if prod_col in icrisat.columns else (area_col, "size"))
        national["area"] *= 1e3
        national["prod"] = (national["prod"] * 1e3
                            if prod_col in icrisat.columns else np.nan)
        rows.append(national.reset_index().assign(crop=our_crop))

    # Group totals, summed on the ICRISAT side only; the ours-side sum happens later.
    for stem in ICRISAT_GROUPS:
        area_col = f"{stem} AREA (1000 ha)"
        prod_col = f"{stem} PRODUCTION (1000 tons)"
        if area_col not in icrisat.columns:
            continue
        national = icrisat.groupby("Year").agg(area=(area_col, "sum"),
                                               prod=(prod_col, "sum"))
        national[["area", "prod"]] *= 1e3
        # The "__group__" prefix marks a row as a GROUP total rather than a crop,
        # so the scoring step can tell them apart without a second list.
        rows.append(national.reset_index().assign(crop=f"__group__{stem}"))

    reference = pd.concat(rows, ignore_index=True).rename(columns={"Year": "ag"})
    return reference, mapping


def load_faostat(path: Path) -> pd.DataFrame:
    """FAOSTAT QCL export for India, national, melted to (crop, year, measure).

    The `ag` column is FAOSTAT's published year, which its methodology calls the
    harvest year ("the calendar year in which the bulk of the harvest took place").
    It is NOT the agricultural start year; the column keeps the name `ag` only
    because this module's district-level scorer joins every reference on one key.
    The national comparison the paper reports (analysis/national_comparison.py)
    renames it to `year` and joins it on our harvest year, as published. Area is
    HARVESTED, not planted -- the per-crop median offset absorbs the difference,
    and the crops where it does not are in FAOSTAT_AREA_INCOMPARABLE.
    """
    # utf-8-sig: the FAOSTAT export carries a byte-order mark that would
    # otherwise become part of the first column's name.
    faostat = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    # The export is long-form over many Elements (yield, stocks, ...); only these
    # two are comparable to what this dataset holds.
    faostat = faostat[faostat["Element"].isin(["Area harvested", "Production"])]
    faostat["Value"] = pd.to_numeric(faostat["Value"], errors="coerce")

    # Long to wide, so area and production for one (crop, year) sit on one row.
    # aggfunc="first" rather than "sum": there should be exactly one value per
    # cell, and summing would silently hide a duplicate export row.
    wide = (faostat.pivot_table(index=["Item", "Year"], columns="Element",
                                values="Value", aggfunc="first").reset_index())
    wide.columns.name = None
    wide = wide.rename(columns={"Area harvested": "area", "Production": "prod",
                                "Year": "ag", "Item": "item"})
    wide["crop"] = wide["item"].map(FAOSTAT_CROPKEY)
    # Blank the AREA (not the row) for crops whose FAOSTAT area is not comparable
    # to ours -- their production is still usable, so dropping the row would
    # discard a valid comparison.
    wide.loc[wide["item"].isin(FAOSTAT_AREA_INCOMPARABLE), "area"] = np.nan
    # Crops with no mapping fall out here: unmapped means "we cannot say these
    # are the same crop", which is different from "they disagree".
    return wide[wide["crop"].notna()][["crop", "ag", "area", "prod"]]


# ------------------------------------------------------------------- detector A

#: Which of OUR year columns each reference lines up with. Established empirically,
#: per crop, by scoring each crop's series against the reference at both offsets and
#: taking the one with the smaller scatter about its own median -- not assumed.
#:
#:     ICRISAT   agricultural start year   18 of 19 crops, every Rabi crop
#:               (wheat 0.4% scatter at offset 0 vs 2.8% at +1; barley 1.0 vs 10.5)
#:     FAOSTAT   HARVEST year              Kharif 7/8 at offset 0, Rabi 6/8 at +1
#:               (rapeseed 2.1% at +1 vs 10.3% at 0; sugarcane 1.2 vs 6.9)
#:
#: The FAOSTAT split falls exactly along the Kharif/Rabi line, which is the signature
#: of a harvest-year convention: a Rabi crop sown in Y is harvested in Y+1. Our
#: published `Year` already IS the harvest year, so FAOSTAT keys against it directly.
#:
#: Getting this wrong is not cosmetic and it is not obvious: it stays invisible while
#: a series is flat and only shows up where the series moves fast, which is why it
#: masqueraded as a "divergence in recent years". It is the same failure that broke
#: `upag_portal_comparison.py` -- a year convention that differs for only some seasons.
#: Seasons whose harvest falls in the SECOND calendar year of the agricultural pair.
_LATE_SEASONS = {"Rabi", "Summer"}


def dominant_season(ours: pd.DataFrame) -> pd.Series:
    """Each crop's largest season by area. The reference year is a property of the
    CROP, not of an individual row: FAOSTAT publishes one figure per crop-year, so
    keying row by row would split a multi-season crop across two FAOSTAT labels --
    which put 9% of rice under one label and 91% under another and produced a
    spurious -91% flag at the break year. Caught by the negative control."""
    return (ours.groupby(["Source crop", "Season"])["area"].sum().reset_index()
            .sort_values("area", ascending=False)
            .drop_duplicates("Source crop").set_index("Source crop")["Season"])


def ours_national(ours: pd.DataFrame, year_col: str = "ag") -> pd.DataFrame:
    n = ours.groupby(["Source crop", year_col], as_index=False).agg(
        area=("area", "sum"), prod=("prod", "sum"))
    return n.rename(columns={"Source crop": "crop", year_col: "ag"})


#: Candidate year alignments to test per reference, as an offset from OUR agricultural
#: year: 0 means the reference's year Y is our agricultural year Y, 1 means its Y is our
#: Y-1. ICRISAT is unambiguous (18 of 19 crops fit offset 0, every Rabi crop included).
#: FAOSTAT is NOT -- see the long note above -- so **both are tested and a cell is only
#: flagged if it is anomalous under BOTH.** That makes the flagging immune to an
#: alignment this analysis cannot pin down, at the cost of missing a defect that happens
#: to look acceptable under one of the two.
ALIGNMENTS = {"ICRISAT": (0,), "FAOSTAT": (0, 1)}


def _compare(mine: pd.DataFrame, ref: pd.DataFrame, src: str, off: int,
             start: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One (source, alignment) comparison, keyed throughout on OUR agricultural year."""
    shifted_ref = ref.copy()
    shifted_ref["ag"] = shifted_ref["ag"] - off   # reference year -> our ag year
    joined = mine.merge(shifted_ref, on=["crop", "ag"], suffixes=("_ours", "_ref"))
    joined = joined[joined["ag"] >= start]

    recs, offs = [], []
    for measure in ("area", "prod"):
        ours_values = joined[f"{measure}_ours"]
        ref_values = joined[f"{measure}_ref"]
        # A floor on BOTH sides: a percentage difference on a near-zero
        # denominator is arbitrarily large and would dominate the flag list
        # without indicating anything wrong.
        floor = MIN_AREA_HA if measure == "area" else MIN_PROD_MT
        comparable = (ours_values.notna() & ref_values.notna()
                      & (ref_values > floor) & (ours_values > floor)
                      & ~joined["crop"].map(
                          lambda c: (src, c, measure) in INCOMPARABLE))
        sub = joined[comparable].copy()
        if sub.empty:
            continue
        # Percentage difference of ours against the reference.
        sub["pct"] = 100 * (ours_values[comparable] / ref_values[comparable] - 1)
        sub["measure"], sub["source"], sub["align"] = measure, src, off
        # Each alignment gets its OWN baseline: the median offset differs between them,
        # and scoring one alignment against the other's baseline would be meaningless.
            # The per-crop MEDIAN offset, which becomes that crop's baseline. Scoring
        # against zero instead would bury every real signal under structural
        # differences (Coconut -73%, Onion -59%, Maize +4%).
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
    """National totals vs each reference, scored on deviation from the crop's own median
    offset, and **flagged only where every candidate year alignment agrees** that the
    cell is anomalous.

    Everything is keyed on our agricultural year; the reference is shifted onto it. That
    is what lets two alignments be compared for the same cell, and it means the `ag`
    column in the output always means the same thing.
    """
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
        # A cell is anomalous only if it is anomalous under EVERY alignment tested.
        # Keep the alignment that fits BEST, so the reported number is the fairest one.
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
    """Rank the states, then districts, that explain a crop-year's deviation.

    Contribution is measured against the cell's own neighbouring-year mean, the same
    decomposition used by hand on Odisha. Truncated at `cover` of the total gap so a
    broad definitional offset does not enumerate every district in India.

    **Attribution is only meaningful when OUR OWN series jumps at that year.** If our
    value is continuous with its neighbours, the deviation lives on the reference side
    or in the crop definition, and naming "the states that moved most" would be reading
    noise as a cause -- the first version of this happily attributed a Safflower
    baseline offset to three states whose contributions were all negative. So the
    self-jump is measured first and returned; the drill-down runs only past `jump_pct`.
    """
    col = "area" if measure == "area" else "prod"
    # Drill down on the SAME year column the flag was raised on, or the neighbours
    # compared against are a different year's crop.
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


# ------------------------------------------------------------------- detector B

def detector_b(ours: pd.DataFrame, start: int, min_share: float = 0.20
               ) -> pd.DataFrame:
    """A season that normally carries the crop going to zero while another absorbs it.

    Keyed on (state, crop) because seasons are regional: winter rice matters in Odisha
    and not in Punjab, so a national season share would average the signal away.
    Requires the annual total to be roughly PRESERVED -- that is what distinguishes a
    relabelling from a genuine failure of the season, and it is what makes this the only
    detector that can see the Madhya Pradesh ag2009 case.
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
                    continue                      # the season is present; nothing to see
                prev, nxt = ag - 1, ag + 1
                if prev not in s.index or nxt not in s.index:
                    continue
                if min(s.get(prev, 0), s.get(nxt, 0)) < min_share:
                    continue                      # not normally present either side
                # The area must still be there, or this is a coverage gap (detector D).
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


# ------------------------------------------------------------------- detector C

def detector_c(ours: pd.DataFrame, start: int, ratio: float = 4.0,
               min_area: float = 20_000.0) -> pd.DataFrame:
    """Area moving while production does not -- the shape of a corrupt area column.

    This is the test that isolates the Odisha defect: area 32x its neighbours while
    production stays within a few percent, so the source's own reported yield collapses
    to 0.02 t/ha. Run per (state, crop, season) rather than annually, because a season
    absent in one year reads as an infinite jump.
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
            # Area jumps, production does not -> the AREA column is wrong (Odisha).
            if ra >= ratio and (not np.isfinite(rp) or 0.5 <= rp <= 2.0):
                rows.append(dict(
                    detector="C_area_prod_divergence", measure="area",
                    admin1=a1, crop=crop, season=season, ag=int(Y[i]),
                    area_x=round(float(ra), 2),
                    prod_x=round(float(rp), 2) if np.isfinite(rp) else np.nan,
                    excess_ha=round(float(A[i] - nbA), 1)))
            # The mirror case: production jumps, area does not -> the PRODUCTION column
            # is wrong, and the source's reported yield moves with it. Ginger is the
            # clearest instance -- our own national yield swings 5 to 17 t/ha between
            # adjacent years on an area that barely moves.
            elif (np.isfinite(rp) and abs(rp) >= ratio and 0.5 <= ra <= 2.0
                  and nbP > MIN_PROD_MT):
                # Carry the implied yields. A genuine drought recovery and a corrupt
                # production column look identical in the ratio and differ entirely in
                # the yield it implies: Rajasthan moth ag2003 goes 0.1 -> 0.4 t/ha after
                # the 2002 drought, which is real, while a broken column lands outside
                # anything the crop can do. This detector cannot separate them, so it
                # reports the evidence instead of guessing.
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


# ------------------------------------------------------------------- detector D

def detector_d(ours: pd.DataFrame, start: int) -> pd.DataFrame:
    """A (state, crop) reporting nothing inside its own span.

    Bounded by the pair's FIRST and LAST reporting year, so a crop that genuinely was
    not grown -- or a state that did not yet exist -- is not counted as a gap. Requires
    at least ten reporting years, so a sparse series does not generate noise.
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


# ------------------------------------------------------------------------- main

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

    # The trailing year is partial on BOTH keys -- our last agricultural year carries
    # 14 crops of 50, and the last harvest year only Rabi and Summer. Left in, every
    # absent crop reads as a -85% collapse against a reference that has the full year.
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

    # ---- detector A ------------------------------------------------------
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
        # `ag` is already OUR agricultural year for every source -- detector_a shifts
        # the reference onto it -- so the drill-down needs no conversion.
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

    # ---- detectors B, C, D ----------------------------------------------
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
