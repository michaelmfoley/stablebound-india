"""Complete fix_02: give Siddharthnagar the continuation row it needs to survive.

WHAT fix_02 GOT WRONG

fix_02 added `1997 Split 00443 Siddharthnagar -> 00644 Sant Kabir Nagar` and
stopped there. But a Split REMOVES its parent, so that edit killed
Siddharthnagar in 1997 -- a district that still exists -- and its polygon came
out of the matcher with no unit_id at all.

That is precisely the West Tripura defect (fix_06), reintroduced by the fix for
a different one. The convention is visible in the very event being edited:
Basti contributes to Sant Kabir Nagar AND takes a same-name continuation under
a new id (00398 -> 00643 + 00644). Siddharthnagar needs the same shape.

WHY THE ID CHANGES

Under this record's convention a surviving parent does not keep its id across a
territorial event; it is re-issued. So Siddharthnagar is 00443 for 1991-1997
and 01127 from 1998. The 2000 Coarse row, which re-keys it from the pre-2000
Uttar Pradesh id to the post-2000 one, has to follow.

NOT A "NO CONTINUATION" CASE

15 parents in the record contribute to a multi-parent child with no
continuation, and those are legitimate: Warangal 2016 genuinely dissolved into
six differently-named districts, Neem Ka Thana 2024 merged away, Panipat 1991
merged. Siddharthnagar did none of those -- it lost 161 villages and carried on.
"""
from pathlib import Path
import pandas as pd

RT = (Path(__file__).resolve().parents[1] /
      "boundaries/relationship_table/lineage_files/ADM2_LINEAGE_NEW_IDS_complete.xlsx")
OLD, NEW = "IN.ADM2.00443", "IN.ADM2.01127"

ROW = dict(EVENT_YEAR=1997, EVENT_TYPE="Split",
           PARENT_ID=OLD, PARENT_NAME="Siddharthnagar",
           CHILD_ID=NEW, CHILD_NAME="Siddharthnagar",
           PARENT_COARSE_ID="IN.ADM1.00032", PARENT_COARSE_NAME="Uttar Pradesh",
           CHILD_COARSE_ID="IN.ADM1.00032", CHILD_COARSE_NAME="Uttar Pradesh")


def main() -> int:
    df = pd.read_excel(RT)
    before = len(df)

    if (df.CHILD_ID == NEW).any() or (df.PARENT_ID == NEW).any():
        raise SystemExit(f"{NEW} already in use -- refusing")
    split = df[(df.EVENT_YEAR == 1997) & (df.PARENT_ID == OLD)]
    if len(split) != 1 or split.iloc[0].CHILD_ID != "IN.ADM2.00644":
        raise SystemExit(f"expected fix_02's single 1997 row, found {len(split)} -- refusing")
    if "Siddharthnagar" in set(split.CHILD_NAME):
        raise SystemExit("continuation already present -- refusing")
    coarse = df[(df.EVENT_TYPE == "Coarse") & (df.PARENT_ID == OLD)]
    if len(coarse) != 1:
        raise SystemExit(f"expected one Coarse row for {OLD}, found {len(coarse)} -- refusing")

    out = pd.concat([df, pd.DataFrame([ROW])[df.columns]], ignore_index=True)
    # The post-2000 state re-key now applies to the re-issued unit, not the retired one.
    m = (out.EVENT_TYPE == "Coarse") & (out.PARENT_ID == OLD)
    out.loc[m, ["PARENT_ID", "CHILD_ID"]] = NEW
    out.sort_values(["EVENT_YEAR", "EVENT_TYPE"], kind="stable").reset_index(drop=True) \
       .to_excel(RT, index=False)

    after = pd.read_excel(RT)
    assert len(after) == before + 1, f"row count {len(after)}, expected {before + 1}"
    kids = after[(after.EVENT_YEAR == 1997) & (after.PARENT_ID == OLD)]
    assert set(kids.CHILD_NAME) == {"Siddharthnagar", "Sant Kabir Nagar"}, set(kids.CHILD_NAME)
    assert not ((after.EVENT_TYPE == "Coarse") & (after.PARENT_ID == OLD)).any(), "Coarse row still on the retired id"
    assert ((after.EVENT_TYPE == "Coarse") & (after.PARENT_ID == NEW)).any(), "Coarse row did not move"
    print(f"rows {before} -> {len(after)}; 1997 children of {OLD}: {sorted(kids.CHILD_NAME)}; "
          f"Coarse re-key moved to {NEW}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
