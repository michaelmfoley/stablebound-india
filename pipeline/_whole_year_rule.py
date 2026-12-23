"""Harvest year for the Whole Year rows of crops a state files only as Rabi or Summer.

Added 2026-12-23 (Michael; tested in a scratch build on 2026-12-22 first).

WHY. A Whole Year row has no season, and stage 02 dates it at the first year of its
agricultural year, Y. That is the harvest year of a Kharif crop but the sowing year of a
Rabi or Summer crop. Where a state files a crop only as Rabi or Summer, its Whole Year
rows were therefore one year early on the harvest-year axis. The clearest case is Madhya
Pradesh's 2009-10 record, filed entirely as Whole Year: national wheat area read 16.4 %
above FAOSTAT in 2009 and 15.6 % below in 2010, and +0.3 % and +0.1 % once its wheat rows
are dated at 2010. `_standardize.py` had noted the plan for "a crop-specific offset
depending on whether or not the crop is primarily grown in Rabi or Kharif"; this is that
offset, decided per (state, crop) from the state's own seasonal filings.

THE RULE. A Whole Year row is dated at the second year of its agricultural year, Y+1,
when its crop, in its state (`Admin 1` as reported):
  1. is an annual crop (PERENNIAL lists the ones excluded),
  2. has seasonal rows with planted area in at least MIN_YEARS agricultural years whose
     harvest year lies in the release window (`_window.RELEASE_START..RELEASE_END`), and
  3. in every one of those agricultural years, has at least MIN_SHARE of its seasonal
     planted area in Rabi or Summer.
Every other Whole Year row keeps the first-year date. Only `Year` (and the row's Start
and End Period, set to the Rabi window) changes: the season label stays `Whole Year`,
and `Source Year` still names the agricultural year. The release marks every moved row
with MARKER in its `notes` column (stage 04's district file, stage 06b's stable files).

WHAT IT SELECTS (2026-12-22 build): 32 state-crops, 2,731 Whole Year rows, 10.77 Mha.
Any MIN_SHARE from 0.90 to 0.99, and any MIN_YEARS from 3 to 5, selects the same 32: the
lowest yearly Rabi/Summer share of the 165 annual state-crops with 5 or more seasonal
years is 0.99 or more for these 32, 0.81-0.88 for two (Jammu and Kashmir garlic 0.81,
Andhra Pradesh coriander 0.87), and at most 0.40 for the other 131. At MIN_YEARS 8 three
drop out (Bihar onion, Madhya Pradesh khesari, Meghalaya onion); at 1-2 years, 15 thinly
evidenced state-crops would join, which is why the minimum is 5. Decided with Michael
2026-12-23: 0.99 and 5 years, onion kept in (the rule is not tuned to FAOSTAT), Madhya
Pradesh barley not moved (its lowest share is 0: in some years it files barley only in a
first-year season), and the FDW products left on their own dating.

Each moved state-crop, with its evidence, is written by stage 02 to
out/02_diagnostics/whole_year_rabi_dating.csv and shipped in the deposit's supplementary/.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from _window import RELEASE_END, RELEASE_START

#: Annual crops only: a perennial's Whole Year row is not a Rabi harvest dated early.
PERENNIAL = {"Arecanut", "Banana", "Black pepper", "Cardamom", "Cashewnut", "Coconut",
             "Sugarcane", "Tapioca"}
SECOND_YEAR_SEASONS = {"Rabi", "Summer"}        # harvested in the second calendar year
FIRST_YEAR_SEASONS = {"Kharif", "Autumn", "Winter"}
WINDOW = (RELEASE_START, RELEASE_END)           # the release's harvest years
MIN_YEARS = 5
MIN_SHARE = 0.99
#: The code a moved row carries in the release's `notes` column.
MARKER = "whole_year_dated_as_rabi"
#: Stage 05's list of the moved rows in its long form, under out/. The readers that turn a
#: harvest year back into an agricultural year (ICRISAT, matched events) see only
#: (unit_id, year, season, variable), so they need it.
MOVED_ROWS_FILE = Path("05_model_inputs") / "whole_year_rabi_dated.csv"

STATE, CROP, SEASON, SOURCE_YEAR, AREA = "Admin 1", "Source crop", "Season", "Source Year", "Area Planted: ha"


def rabi_state_crops(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per (state, crop) that meets the rule, with its evidence.

    `rows` is stage 02's combined frame (both sources, agricultural-year space).
    """
    df = rows[[STATE, CROP, SEASON, SOURCE_YEAR, AREA]].copy()
    df[SEASON] = df[SEASON].astype(str).str.strip().str.title()
    df["ay"] = pd.to_numeric(df[SOURCE_YEAR].astype(str).str.slice(0, 4), errors="coerce")
    df["area"] = pd.to_numeric(df[AREA], errors="coerce")
    seasonal = df[df[SEASON].isin(SECOND_YEAR_SEASONS | FIRST_YEAR_SEASONS) & (df["area"] > 0)].copy()
    seasonal["harvest"] = seasonal["ay"] + seasonal[SEASON].isin(SECOND_YEAR_SEASONS).astype(int)
    seasonal = seasonal[seasonal["harvest"].between(*WINDOW)]
    seasonal["second"] = seasonal["area"].where(seasonal[SEASON].isin(SECOND_YEAR_SEASONS), 0.0)
    by_year = seasonal.groupby([STATE, CROP, "ay"])[["second", "area"]].sum()
    by_year["share"] = by_year["second"] / by_year["area"]
    evidence = by_year.groupby([STATE, CROP])["share"].agg(n_years="size", min_share="min")

    whole = df[df[SEASON] == "Whole Year"]
    wy = whole.groupby([STATE, CROP]).agg(whole_year_rows=("area", "size"),
                                          whole_year_area_ha=("area", "sum"))
    table = wy.join(evidence, how="inner").reset_index()
    keep = (~table[CROP].isin(PERENNIAL) & (table["n_years"] >= MIN_YEARS)
            & (table["min_share"] >= MIN_SHARE))
    return table[keep].sort_values("whole_year_area_ha", ascending=False).reset_index(drop=True)


def is_moved(rows: pd.DataFrame, table: pd.DataFrame) -> pd.Series:
    """True for the Whole Year rows of a (state, crop) in `table`."""
    listed = set(zip(table[STATE], table[CROP]))
    whole_year = rows[SEASON].astype(str).str.strip().str.title().eq("Whole Year")
    in_table = pd.Series([key in listed for key in zip(rows[STATE], rows[CROP])], index=rows.index)
    return whole_year & in_table


def read_moved_rows(out_dir: Path | str) -> pd.DataFrame:
    """Stage 05's moved rows (unit_id, year, season, variable), from `out_dir`/MOVED_ROWS_FILE.

    Refuses to run without the file rather than treating every row as unmoved: a missing
    or stale list would silently put the moved rows a year late.
    """
    path = Path(out_dir) / MOVED_ROWS_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: stage 05 writes it (make paper, or "
                                "pipeline/05_prepare_model_inputs.py)")
    return pd.read_csv(path)
