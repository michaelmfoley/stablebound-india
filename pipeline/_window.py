"""The year constants everything else keys off. Two different things are called a "year window" 
and they are not the same:

``BASE_YEAR``
    The year the stable boundary is built at. Units that interact from this year onward 
    are dissolved together, so a later base year gives a finer spatial resolution over 
    a shorter usable record. Verified to work across 1991-2023. Changing it changes 
    the geometry and requires re-running stage 06.

``ANALYSIS_START`` / ``ANALYSIS_END``
    The window our analysis figures and headline results use. A presentation
    choice. Changing these changes what is plotted and what the validation numbers
    are computed over. It does not touch the boundaries, and it does not restrict
    what data products are released.

``RELEASE_START`` / ``RELEASE_END``
    The harvest years the released product covers. Stage 06 trims the
    statistics to this window before aggregating. No data is released outside
    this window.

Why the current values:

* ``BASE_YEAR = 1998`` -- the first complete harvest year (see ANALYSIS_START), so the
  stable boundary is the finest one valid over the released record. Until 2026-12-17
  it was 1997, the first year of the DES crop window; 1998 gives 518 stable polygons
  with statistics instead of 475. The partial harvest years outside the release (1997,
  2023, 2024) are written by stage 05 as a separate, flagged file
  (out/05_model_inputs/crop_stats_partial_years.csv), by district and not stabilized
  (the stablebound package refuses statistics older than the base year), and the
  deposit ships it under supplementary/, outside the data products.

* ``ANALYSIS_START = 1998`` -- 1997 is not a complete year under the harvest-year
  convention. Rabi and Zaid harvested in 1997 belong to agricultural year 1996-97,
  which the source does not cover, so 1997 carries only Kharif, Autumn, Winter and
  Whole Year. 1998 is the first year with all six seasons.

* ``ANALYSIS_END = 2022`` -- the last year with all six seasons. From 2023 the record is
  Kharif/Rabi/Summer only: Autumn, Winter and Whole Year would have to come from
  agricultural year 2023-24, which only the DES 2021-24 workbook covers, and it
  does not carry them. (Since 2026-12-23 2023 does hold some Whole Year rows: those
  of 2022-23 that the Whole Year rule dates at their second year, see
  _whole_year_rule.py. Its own Whole Year rows, of 2023-24, are still missing.) The UPAG portal does not either -- it publishes Kharif,
  Rabi, Summer and a derived Total. So 2023 onward cannot be six-season complete
  from any currently available source, and 2022 is the natural end of the
  headline product.

* ``RELEASE_END = 2022`` -- the 2023 and 2024 harvest years are excluded, not appended 
  as a partial extension. They carry three season labels instead of six, 42 and 11 
  crops against 50, no Kharif at all in 2024, and the Ministry's 2023 season reclassification (most states'
  Autumn and Winter crops reported as Kharif; Tamil Nadu's and Kerala's Winter rice as Rabi) would put a jump in every Kharif series without
  proper correction.Publishing them introduces the need for a shift in the paper and a
  flag column in the product.
"""

from __future__ import annotations

#: Stable boundary base year. Changing it changes the geometry.
BASE_YEAR = 1998   # was 1997 until 2026-12-17; see the docstring

#: The release window (harvest years).Changing it changes what is released, but not what is analysed or plotted.
RELEASE_START = 1998   # was 1997 until 2026-12-17: 1997 lacks Rabi and Summer
RELEASE_END = 2022
RELEASE_WINDOW = (RELEASE_START, RELEASE_END)

#: The analysis window. Figures and headline validation numbers are computed over
#: this range, but data is released outside of it. 
ANALYSIS_START = 1998
ANALYSIS_END = 2022
ANALYSIS_WINDOW = (ANALYSIS_START, ANALYSIS_END)

#: Kept as aliases so nothing silently changes meaning mid-refactor. 
PUB_START = ANALYSIS_START
PUB_END = ANALYSIS_END
PUB_WINDOW = ANALYSIS_WINDOW


def in_window(years, start: int = ANALYSIS_START, end: int = ANALYSIS_END):
    """Boolean mask for the analysis window. Accepts a Series or an array."""
    return (years >= start) & (years <= end)


def label(start: int = ANALYSIS_START, end: int = ANALYSIS_END) -> str:
    """``"1998-2022"`` -- for figure titles and captions, so they cannot drift."""
    return f"{start}-{end}"
