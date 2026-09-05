"""The district name map exists twice. Assert the copies agree.

`_standardize.district_fix` maps names on the .xls path (stage 01, 1997-2020);
`_des_workbook.DISTRICT_MAPPING` maps them on the workbook path (stage 02,
2021-24). They are hand-maintained duplicates of the same table, and nothing
connected them.

That cost real data. Retargeting two entries in `_standardize` alone -- Mohla
Manpur Ambagarh Chouki and Spsr Nellore -- fixed those districts for the years
that arrive via .xls and left them unmatched for the years that arrive via the
workbook, which are exactly the years they report. The pipeline ran green and
the merged output carried BOTH spellings of each district.

A drift here is silent: a district simply stops matching for some years.
"""

from __future__ import annotations

import re
from pathlib import Path

PIPELINE = Path(__file__).resolve().parents[1] / "pipeline"


def _mapping(path: Path, name: str) -> dict[str, str]:
    """Parse the literal dict out of the source, without importing it.

    Regex rather than import: these modules pull in pandas and resolve a data
    root at import time, and this test needs neither.
    """
    text = path.read_text()
    start = text.index(name)
    body = text[start : text.index("}", start)]
    pairs = dict(re.findall(r"'([^']+)':\s*'([^']+)'", body))
    # The dict opens with a `# Format: 'Old name': 'New name'` comment, which
    # matches the same shape as a real entry.
    pairs.pop("Old name", None)
    return pairs


def test_the_two_district_name_maps_agree():
    standardize = _mapping(PIPELINE / "_standardize.py", "district_mapping = {")
    workbook = _mapping(PIPELINE / "_des_workbook.py", "DISTRICT_MAPPING = {")

    assert standardize, "parsed no entries from _standardize.district_fix"
    assert workbook, "parsed no entries from _des_workbook.DISTRICT_MAPPING"

    only_std = sorted(set(standardize) - set(workbook))
    only_wb = sorted(set(workbook) - set(standardize))
    disagree = sorted(
        k for k in set(standardize) & set(workbook) if standardize[k] != workbook[k]
    )
    assert not only_std, f"in _standardize but not _des_workbook: {only_std}"
    assert not only_wb, f"in _des_workbook but not _standardize: {only_wb}"
    assert not disagree, (
        "the two copies map the same source name to different districts: "
        + ", ".join(
            f"{k!r} -> {standardize[k]!r} vs {workbook[k]!r}" for k in disagree
        )
    )
