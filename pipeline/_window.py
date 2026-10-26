"""The year constants everything else keys off. One definition, imported everywhere. Two different things are called a "year window" 
and they are NOT the same:

``BASE_YEAR``
    The year the **stable boundary** is built at. A structural property of the
    product: units that interact from this year onward are dissolved together, so
    a later base year gives a finer mesh over a shorter usable record. Verified to
    work across 1991-2023. Changing it changes the geometry and requires re-running
    stage 06.

``ANALYSIS_START`` / ``ANALYSIS_END``
    The window our **analysis figures and headline results** use. A presentation
    choice. Changing these changes what is plotted and what the validation numbers
    are computed over; it does not touch the boundaries, and it does not restrict
    what is released.

``RELEASE_START`` / ``RELEASE_END``
    The harvest years the released product covers. Stage 06 trims the
    statistics to this window before aggregating; nothing outside it ships.

Three windows, stated separately: stage 05's long form is internal and keeps
every published harvest year (the fingerprint's 2023 guards need them); the
release is ``RELEASE_START``-``RELEASE_END``; the analysis window sits inside
it. Stage 07 emits a macro for each.

Why the current values:

* ``BASE_YEAR = 1997`` -- the first year of the DES crop window. Kept at 1997 even
  though the published record starts in 1998, because the difference is about ten
  stable groups and keeping it here lets the partial 1997 statistics be used
  against the same mesh.

* ``ANALYSIS_START = 1998`` -- 1997 is not a complete year under the harvest-year
  convention. Rabi and Zaid harvested in 1997 belong to agricultural year 1996-97,
  which the source does not cover, so 1997 carries only Kharif, Autumn, Winter and
  Whole Year. 1998 is the first year with all six seasons.

* ``ANALYSIS_END = 2022`` -- the last year with all six seasons. From 2023 the record is
  Kharif/Rabi/Summer only: Autumn, Winter and Whole Year would have to come from
  agricultural year 2023-24, which only the DES 2021-24 workbook covers, and it
  does not carry them. The UPAG portal does not either -- it publishes Kharif,
  Rabi, Summer and a derived Total. So **2023 onward cannot be six-season complete
  from any currently available source**, and 2022 is the natural end of the
  headline product.

* ``RELEASE_END = 2022`` -- decided 2026-09-04: the 2023 and 2024 harvest years
  are EXCLUDED from everything that ships, not appended as a partial extension.
  They carry three season labels instead of six, 42 and 11 crops against 50, no
  Kharif at all in 2024, and the Ministry's 2023 season reclassification (Autumn
  and Winter folded into Kharif) would put a definitional +42% step in every
  Kharif series. Publishing them would need a seam explanation in the paper and a
  flag column in the product; leaving them out needs neither.

  One side product deliberately crosses that line: ``pipeline/10_kharif_product.py``
  (``make kharif-product``) folds Kharif, Autumn and Winter into one Kharif series
  and appends UPAG's 2023-24 and 2024-25 Kharif, with the seam explanation and the
  source column that this note says such a product needs. It builds into its own
  tree and does not change anything that ships.
"""

from __future__ import annotations

#: Stable boundary base year. Structural; changing it changes the geometry.
BASE_YEAR = 1997

#: The release window (harvest years). Stage 06 trims to it; nothing outside it
#: ships. Stage 05's long form deliberately extends past it (see the docstring).
RELEASE_START = 1997
RELEASE_END = 2022
RELEASE_WINDOW = (RELEASE_START, RELEASE_END)

#: The analysis window. Figures and headline validation numbers are computed over
#: this; the RELEASED DATASET is not restricted to it.
ANALYSIS_START = 1998
ANALYSIS_END = 2022
ANALYSIS_WINDOW = (ANALYSIS_START, ANALYSIS_END)

#: Kept as aliases so nothing silently changes meaning mid-refactor. Prefer the
#: ANALYSIS_ names in new code -- "publication" was ambiguous between the released
#: record and the analysed window, which is precisely the confusion to avoid.
PUB_START = ANALYSIS_START
PUB_END = ANALYSIS_END
PUB_WINDOW = ANALYSIS_WINDOW


def in_window(years, start: int = ANALYSIS_START, end: int = ANALYSIS_END):
    """Boolean mask for the analysis window. Accepts a Series or an array."""
    return (years >= start) & (years <= end)


def label(start: int = ANALYSIS_START, end: int = ANALYSIS_END) -> str:
    """``"1998-2022"`` -- for figure titles and captions, so they cannot drift."""
    return f"{start}-{end}"
