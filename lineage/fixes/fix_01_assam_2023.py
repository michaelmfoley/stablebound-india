"""Model Assam's Bajali, Hojai, Biswanath and Tamulpur as continuously existing.

WHAT THE SOURCES SAY

All four districts were merged into their parents effective 1 January 2023 --
the Election Commission barred reshuffling administrative units ahead of the
delimitation exercise -- and all four were restored effective 1 January 2024
(cabinet 25 August 2023; Bajali notified separately on 12 October 2023).

WHAT WE RECORDED

All four creations, correctly. The 2023 merge for Tamulpur ONLY. None of the
four restorations. So the record treated four structurally identical events
inconsistently: one reversed, three not.

WHY WE MODEL THEM AS CONTINUOUS RATHER THAN ROUND-TRIPPING

Checked against the released statistics before deciding. The merge year is
invisible in the crop record either way:

    Bajali      never reported -- absent from all 745,118 records
    Tamulpur    never reported -- absent from all 745,118 records
    Hojai       reported continuously 2019-20 through 2023-24, no gap
    Biswanath   reported continuously 2019-20 through 2023-24, no gap

Hojai and Biswanath reporting straight across the merge is positive evidence,
not merely absence of evidence: had DES treated them as dissolved, the
signature would be a gap at the merge year, and there is none.

Modelling the full round trip would add ~14 rows describing a state no
statistic can observe, create four transient ids, and risk tripping
_check_resurrected_units, which is error-severity and would make Lineage("IN")
unconstructible. It would also NOT fix the id collision below, because at the
shapefile's 2024 vintage the 2023 merge applies and the 2024 restoration does
not.

WHAT THIS FIXES

IN.ADM2.01065 (merged Baksa) is alive at vintage 2024 while 01019 Tamulpur and
01020 Baksa are dead, so the shapefile's separate Baksa and Tamulpur polygons
both collapse onto 01065 -- one of the five remaining violating ids. Deleting
the merge gives each its own id. It is a geometry-only fix: Tamulpur carries no
statistics, so no number moves.

THE LIMITATION THIS CREATES, WHICH THE PAPER MUST STATE

We do not represent the 1 Jan 2023 - 31 Dec 2023 window in which these four
districts did not legally exist. Anyone using this table for administrative
rather than agricultural purposes in that window needs to know that.
"""
from pathlib import Path
import pandas as pd

RT = (Path(__file__).resolve().parents[1] /
      "boundaries/relationship_table/lineage_files/ADM2_LINEAGE_NEW_IDS_complete.xlsx")

EXPECT = [
    (2023, "Merge", "IN.ADM2.01020", "Baksa",    "IN.ADM2.01065", "Baksa"),
    (2023, "Merge", "IN.ADM2.01019", "Tamulpur", "IN.ADM2.01065", "Baksa"),
]
KEY = ["EVENT_YEAR", "EVENT_TYPE", "PARENT_ID", "PARENT_NAME", "CHILD_ID", "CHILD_NAME"]


def main() -> int:
    df = pd.read_excel(RT)
    before = len(df)

    # Precondition: exactly the two rows we mean, and nothing else touching 01065.
    mask = df[KEY].apply(tuple, axis=1).isin(EXPECT)
    if int(mask.sum()) != 2:
        raise SystemExit(f"expected exactly 2 matching rows, found {int(mask.sum())} -- refusing to edit")
    others = ((df.PARENT_ID == "IN.ADM2.01065") | (df.CHILD_ID == "IN.ADM2.01065")) & ~mask
    if others.any():
        raise SystemExit(f"01065 also appears in {int(others.sum())} other row(s) -- refusing to edit")

    df[~mask].to_excel(RT, index=False)

    # Postcondition: re-read from disk, do not trust the frame we just wrote.
    after = pd.read_excel(RT)
    assert len(after) == before - 2, f"row count {len(after)}, expected {before - 2}"
    assert not ((after.PARENT_ID == "IN.ADM2.01065") | (after.CHILD_ID == "IN.ADM2.01065")).any(), "01065 survived"
    for uid in ("IN.ADM2.01019", "IN.ADM2.01020"):
        assert ((after.PARENT_ID == uid) | (after.CHILD_ID == uid)).any(), f"{uid} lost"
    terr = int((~after.EVENT_TYPE.isin(["Coarse"])).sum())
    print(f"rows {before} -> {len(after)}; territorial -> {terr}; 01065 retired; 01019 and 01020 intact")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
