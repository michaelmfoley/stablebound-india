"""National series for the comparison grids: this record, ICRISAT and FAOSTAT on one year axis.

WHY THIS EXISTS
---------------
The paper's national comparison figures (fig06's two grids) draw three records
per crop. They are keyed on different years and cover different ground:

- this record      harvest year; every district in India
- ICRISAT          agricultural year (July-June, named for its first calendar
                   year); its 1966 district frame, which covers most but not all
                   of the country (sesame: 83% of our area; potato, sugarcane: 89%)
- FAOSTAT          one calendar-year label per crop; all India. FAOSTAT's
                   methodology says production refers to "the calendar year in
                   which the bulk of the harvest took place", i.e. the harvest
                   year -- but the file carries no season, so which agricultural
                   year a label belongs to is NOT in the data.

This module puts all three on the agricultural-year axis so a panel compares
like with like, and it is the single place the year rules live. Placing FAOSTAT
on that axis is a TRANSLATION of its harvest-year label using this record's
season shares (fao_join_offset): mechanical for a pure Kharif or pure Rabi crop,
a judgment for mixed-season and long-duration crops. It is not a correction of
FAOSTAT, and it is not what a FAOSTAT user would do: they would take the label
as the harvest year and join on it. ours_national_harvest_year() exists for that
comparison. The FAOSTAT alignment notebook (analysis/faostat_year_alignment.py)
imports its thresholds from here rather than restating them.

WHAT A USER MIGHT EDIT
----------------------
KHARIF_RULE_PCT   a crop with at least this share of its area harvested in
                  Kharif/Autumn/Winter is treated as a Kharif crop (FAO year y).
LATE_PERENNIAL    long-duration crops cut Dec-Mar, whose harvest falls in y+1
                  despite a "Whole Year" label.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from _crops import SOURCE_TO_SLUG  # noqa: E402

#: Share of area harvested in the Kharif cycle above which FAO's rule says year y.
KHARIF_RULE_PCT = 70
#: Long-duration crops cut Dec-Mar: their harvest falls in y+1 despite the
#: `Whole Year` label. `Whole Year` is a reporting label, not a harvest date.
LATE_PERENNIAL = {"Sugarcane", "Banana", "Coconut", "Tapioca", "Arecanut", "Ginger",
                  "Sweet potato"}
LATE_PERENNIAL_SLUGS = {SOURCE_TO_SLUG[c] for c in LATE_PERENNIAL}

#: Seasons harvested in the first calendar year of the agricultural year.
KHARIF_CYCLE = ("Kharif", "Autumn", "Winter")
#: Harvest-year seasons that belong to the previous agricultural year.
SECOND_YEAR_SEASONS = ("Rabi", "Summer")


def _split_variable(variable: pd.Series) -> tuple[pd.Series, pd.Series]:
    """'<slug>_area_ha' / '<slug>_production_mt' -> (slug, 'area' | 'production')."""
    parts = variable.str.extract(r"^(?P<slug>.+)_(?P<vt>area_ha|production_mt)$")
    return parts["slug"], parts["vt"].map({"area_ha": "area", "production_mt": "production"})


def ours_national(stats_agg: pd.DataFrame) -> pd.DataFrame:
    """Our national totals by agricultural year: columns crop (slug), ag, area, production.

    ``stats_agg`` is the stabilized long form (year, season, variable, value).
    Rabi and Summer harvests move back one year to the agricultural year that
    sowed them; yield rows are ignored (recomputed downstream if needed).
    """
    df = stats_agg[["year", "season", "variable", "value"]].copy()
    df["crop"], df["vt"] = _split_variable(df["variable"])
    df = df[df["vt"].notna()]
    df["ag"] = df["year"].astype(int) - df["season"].isin(SECOND_YEAR_SEASONS).astype(int)
    wide = (df.groupby(["crop", "ag", "vt"])["value"].sum(min_count=1)
              .unstack("vt").reset_index())
    for col in ("area", "production"):
        if col not in wide:
            wide[col] = float("nan")
    return wide[["crop", "ag", "area", "production"]]


def ours_national_harvest_year(stats_agg: pd.DataFrame) -> pd.DataFrame:
    """Our national totals by HARVEST year (the product's own year): crop, year, area, production.

    This is the series a user of the released product has in hand, and the one
    to set against FAOSTAT's label taken at face value as the harvest year.
    """
    df = stats_agg[["year", "variable", "value"]].copy()
    df["crop"], df["vt"] = _split_variable(df["variable"])
    df = df[df["vt"].notna()]
    wide = (df.groupby(["crop", "year", "vt"])["value"].sum(min_count=1)
              .unstack("vt").reset_index())
    for col in ("area", "production"):
        if col not in wide:
            wide[col] = float("nan")
    return wide[["crop", "year", "area", "production"]]


def kharif_share(stats_agg: pd.DataFrame, years=(1998, 2022)) -> pd.Series:
    """Percent of each crop's area harvested in the Kharif cycle (slug -> %)."""
    df = stats_agg[["year", "season", "variable", "value"]].copy()
    df["crop"], df["vt"] = _split_variable(df["variable"])
    df = df[(df["vt"] == "area") & df["year"].between(*years)]
    by_season = df.pivot_table(index="crop", columns="season", values="value", aggfunc="sum").fillna(0)
    kharif = by_season[[s for s in KHARIF_CYCLE if s in by_season]].sum(axis=1)
    return (100 * kharif / by_season.sum(axis=1)).rename("kharif_pct")


def fao_join_offset(slug: str, kharif_pct: float) -> int:
    """The FAOSTAT year that matches our agricultural year ``ag``: ag + offset.

    0 for a Kharif crop (harvested in the agricultural year's first calendar
    year), 1 for a Rabi or long-duration crop. FAO's published rule, applied with
    the season shares of this record.
    """
    if slug in LATE_PERENNIAL_SLUGS:
        return 1
    return 0 if kharif_pct >= KHARIF_RULE_PCT else 1


def faostat_national(path) -> pd.DataFrame:
    """FAOSTAT's national series: columns crop (slug), fao_year, area, production."""
    import national_cross_validation as X  # analysis/, on sys.path above
    fao = X.load_faostat(path)
    out = fao.rename(columns={"ag": "fao_year", "prod": "production"})
    out["crop"] = out["crop"].map(SOURCE_TO_SLUG)
    return out.dropna(subset=["crop"])[["crop", "fao_year", "area", "production"]]


def faostat_on_ag_axis(fao: pd.DataFrame, offsets: dict[str, int]) -> dict[str, pd.DataFrame]:
    """Re-key FAOSTAT onto agricultural years: value at ag = FAOSTAT(ag + offset[crop])."""
    out = {}
    for crop, g in fao.groupby("crop"):
        off = offsets.get(crop, 0)
        s = g.set_index("fao_year")[["area", "production"]].sort_index()
        s.index = s.index - off
        s.index.name = "ag"
        out[crop] = s
    return out
