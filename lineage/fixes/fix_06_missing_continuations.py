"""Restore two units the record loses: West Tripura and Central Delhi.

WEST TRIPURA -- a missing continuation row

The January 2012 reorganisation took Tripura from four districts to eight, and
West Tripura still exists. We record it as three splits, two of which have a
same-name continuation child and one of which does not:

    00569 North Tripura -> 00857 North Tripura + 00858 Unakoti   continuation
    00570 South Tripura -> 00859 South Tripura + 00860 Gomati    continuation
    00387 West Tripura  -> 00861 Khowai + 00862 Sipahijala       MISSING

So West Tripura appears in no snapshot from 2013 onward and Tripura reads
4 -> 7. DES reports it 2014-2024; those 237 rows / 316,458 ha are dropped.
An omission in one row, not a convention: 292 splits carry a continuation and
the ones that do not are genuine total dissolutions.

CENTRAL DELHI -- absent entirely

Delhi's nine districts date from January 1997. We record eight children of the
1997 split; Central is not among them, and its polygon takes New Delhi's 00590.
Named "Central" to match its siblings, which are bare directions.

NEW IDS

Both continuations take a NEW id, which is the convention here: every split
child gets one, including the same-name continuation (00569 -> 00857). Ids
extend past the current maximum (01124) rather than reusing any of the freed
slots -- 01058-01063, 01065, 01070-01072, 01082 -- because those are stranded
allocations or retirements and reusing them would make provenance ambiguous.

RETIRES (package repo): india_overrides.py "west tripura": "Khowai".
The Delhi entry changes rather than retires: "central delhi": "New Delhi" was a
defect workaround; "central delhi": "Central" is an ordinary name variant,
matching "east delhi": "East" and its siblings.
"""
from pathlib import Path
import pandas as pd

RT = (Path(__file__).resolve().parents[1] /
      "boundaries/relationship_table/lineage_files/ADM2_LINEAGE_NEW_IDS_complete.xlsx")

ROWS = [
    dict(EVENT_YEAR=2012, EVENT_TYPE="Split",
         PARENT_ID="IN.ADM2.00387", PARENT_NAME="West Tripura",
         CHILD_ID="IN.ADM2.01125", CHILD_NAME="West Tripura",
         PARENT_COARSE_ID="IN.ADM1.00031", PARENT_COARSE_NAME="Tripura",
         CHILD_COARSE_ID="IN.ADM1.00031", CHILD_COARSE_NAME="Tripura"),
    dict(EVENT_YEAR=1997, EVENT_TYPE="Split",
         PARENT_ID="IN.ADM2.00106", PARENT_NAME="Delhi",
         CHILD_ID="IN.ADM2.01126", CHILD_NAME="Central",
         PARENT_COARSE_ID="IN.ADM1.00009", PARENT_COARSE_NAME="NCT of Delhi",
         CHILD_COARSE_ID="IN.ADM1.00009", CHILD_COARSE_NAME="NCT of Delhi"),
]


def main() -> int:
    df = pd.read_excel(RT)
    before = len(df)

    known = set(df.PARENT_ID) | set(df.CHILD_ID)
    for r in ROWS:
        if r["CHILD_ID"] in known:
            raise SystemExit(f"{r['CHILD_ID']} is already in use -- refusing")
        if not (df.PARENT_ID == r["PARENT_ID"]).any():
            raise SystemExit(f"parent {r['PARENT_ID']} has no rows -- refusing")
    wt = df[(df.EVENT_YEAR == 2012) & (df.PARENT_ID == "IN.ADM2.00387")]
    if "West Tripura" in set(wt.CHILD_NAME):
        raise SystemExit("West Tripura already has a 2012 continuation -- refusing")
    dl = df[(df.EVENT_YEAR == 1997) & (df.PARENT_ID == "IN.ADM2.00106")]
    if len(dl) != 8:
        raise SystemExit(f"expected 8 Delhi children, found {len(dl)} -- refusing")

    out = pd.concat([df, pd.DataFrame(ROWS)[df.columns]], ignore_index=True)
    out.sort_values(["EVENT_YEAR", "EVENT_TYPE"], kind="stable").reset_index(drop=True) \
       .to_excel(RT, index=False)

    after = pd.read_excel(RT)
    assert len(after) == before + 2, f"row count {len(after)}, expected {before + 2}"
    wt2 = after[(after.EVENT_YEAR == 2012) & (after.PARENT_ID == "IN.ADM2.00387")]
    assert "West Tripura" in set(wt2.CHILD_NAME), "West Tripura continuation missing"
    dl2 = after[(after.EVENT_YEAR == 1997) & (after.PARENT_ID == "IN.ADM2.00106")]
    assert len(dl2) == 9 and "Central" in set(dl2.CHILD_NAME), f"Delhi children {len(dl2)}"
    print(f"rows {before} -> {len(after)}; Tripura 2012 children {sorted(wt2.CHILD_NAME)}; "
          f"Delhi 1997 children now {len(dl2)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
