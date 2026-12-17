"""Load ICRISAT's and FAOSTAT's national series in the shape the national comparison uses.

`analysis/national_comparison.py` imports the two loaders and FAOSTAT_CROPKEY from here.
Nothing else in the repository uses this file; it has no command line.

Until 2026-12-16 this file was also a diagnostic: it ran four tests of the record against
ICRISAT and FAOSTAT (national totals, season shares, area against production, coverage)
and wrote `out/cross_validation/{flagged_cells,crop_offsets,summary}`. That is how the
Odisha 2012-13 Summer rice defect and Madhya Pradesh's 2009-10 Whole Year filing were
first pinned down. Their readers (`cross_validation_explorer.py`, `case_audit.py`) are archived,
so the tests were cut. One more reader was found by the clean `make paper` run the same day:
`national_comparison.py` took its list of crops no reference carries from `summary.json`; it now
computes that list itself, by the same rule. The full file is kept at
`archive/analysis/national_cross_validation.py`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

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

    # The combined groups (ICRISAT_GROUPS). Only ICRISAT's side is summed here; the caller
    # sums ours.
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
    column called `ag` for historical reasons (the diagnostic this file once ran joined
    every reference on that one column). The national comparison
    (analysis/national_comparison.py) renames it to `year` and joins it to our harvest
    year directly.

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
