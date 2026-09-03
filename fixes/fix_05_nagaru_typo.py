"""Collapse the "Nagaru" typo, which split one Rajasthan district into two ids.

Row: 2023 Split IN.ADM2.00353 Nagaur -> IN.ADM2.01082 "Nagaru".

Nagaur split twice in 2023 -- once contributing to Beawar, once creating
Didwana-Kuchaman -- and each event carries its own continuation row. The
upstream id assigner keys multi-contributor children on (name, year, state), so
the misspelling made the two continuations look like different districts and it
issued two ids. Both 01082 "Nagaru" and 01103 "Nagaur" are alive 2023-2025:
one district, two ids, one of them a district that does not exist.

Fix: repoint 01082 -> 01103, correct the name, then drop the row that becomes
an exact duplicate of the surviving Nagaur continuation.

Not catchable by name similarity, which is why it survived: "Nagaur" vs
"Nagaru" scores 0.83, below any threshold that does not also flag the genuine
compass pairs (East/West Godavari, East/West Kameng, the Meghalaya Hills).
A sweep of every year 1991-2025 for duplicate or near-duplicate live district
names within a state returns this as the only illegitimate hit.
"""
from pathlib import Path
import pandas as pd

RT = (Path(__file__).resolve().parents[1] /
      "boundaries/relationship_table/lineage_files/ADM2_LINEAGE_NEW_IDS_complete.xlsx")
BAD, GOOD = "IN.ADM2.01082", "IN.ADM2.01103"
KEY = ["EVENT_YEAR", "EVENT_TYPE", "PARENT_ID", "CHILD_ID"]


def main() -> int:
    df = pd.read_excel(RT)
    before = len(df)

    bad = df[(df.PARENT_ID == BAD) | (df.CHILD_ID == BAD)]
    if len(bad) != 1 or bad.iloc[0].CHILD_NAME != "Nagaru":
        raise SystemExit(f"expected one row naming {BAD} as 'Nagaru', found "
                         f"{len(bad)} {list(bad.CHILD_NAME)} -- refusing")
    good = df[df.CHILD_ID == GOOD]
    if len(good) != 1 or good.iloc[0].CHILD_NAME != "Nagaur":
        raise SystemExit(f"expected one row naming {GOOD} as 'Nagaur', found {len(good)} -- refusing")

    df.loc[df.CHILD_ID == BAD, "CHILD_NAME"] = "Nagaur"
    df.loc[df.CHILD_ID == BAD, "CHILD_ID"] = GOOD
    dup = df.duplicated(subset=KEY, keep="first")
    if int(dup.sum()) != 1:
        raise SystemExit(f"expected exactly 1 duplicate row after repointing, got {int(dup.sum())}")
    df[~dup].to_excel(RT, index=False)

    after = pd.read_excel(RT)
    assert len(after) == before - 1, f"row count {len(after)}, expected {before - 1}"
    assert not ((after.PARENT_ID == BAD) | (after.CHILD_ID == BAD)).any(), f"{BAD} survives"
    assert not (after.CHILD_NAME == "Nagaru").any(), "'Nagaru' survives"
    assert not after.duplicated(subset=KEY).any(), "duplicate event rows remain"
    kids = sorted(after[(after.EVENT_YEAR == 2023) & (after.PARENT_ID == "IN.ADM2.00353")].CHILD_NAME)
    print(f"rows {before} -> {len(after)}; 01082 retired; Nagaur's 2023 children now {kids}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
