"""Call Assam's Kamrup district by its actual name.

The official name of the non-metropolitan district is KAMRUP. "Kamrup Rural" is
a disambiguating label used to distinguish it from Kamrup Metropolitan, not the
district's name. Wikipedia: "Kamrup Rural district, or simply Kamrup district".

Everyone else agrees and only we do not:

    DES statistics    "Kamrup"           1997-2023, continuously
    Geolocet shapefile "Kamrup District"
    our lineage       "Kamrup Rural"     <- the odd one out

WHAT THIS COSTS TODAY

Because the 2003 split renamed BOTH children, the lineage has no same-name
continuation for Kamrup, so stage 04 cannot resolve DES's post-2003 "Kamrup"
and drops every row carrying it: 586 rows, 2,972,102 ha of planted area,
2005-2024. That is 83% of the pipeline's largest discard, and it removes a
major Assam rice district from two decades of the released product.

WHY A RENAME AND NOT AN ALIAS

Renaming makes the 2003 event a normal same-name continuation:

    1991-2003  00048 Kamrup
    2004       00728 Kamrup Metropolitan + 00729 Kamrup
    2005+      00728 Kamrup Metropolitan + 00742 Kamrup

so no alias is needed anywhere. Verified before editing: NO year has two live
units named Kamrup, so this creates no homonym.

An earlier draft of this fix proposed an alias in the name-change log. That was
the wrong diagnosis -- it treated our own naming error as a source quirk.

RETIRES: india_overrides.py "kamrup": "Kamrup Rural" (package repo).
"""
from pathlib import Path
import pandas as pd

RT = (Path(__file__).resolve().parents[1] /
      "boundaries/relationship_table/lineage_files/ADM2_LINEAGE_NEW_IDS_complete.xlsx")
IDS = ("IN.ADM2.00729", "IN.ADM2.00742")


def main() -> int:
    df = pd.read_excel(RT)

    cells = (((df.PARENT_ID.isin(IDS)) & (df.PARENT_NAME == "Kamrup Rural")).sum()
             + ((df.CHILD_ID.isin(IDS)) & (df.CHILD_NAME == "Kamrup Rural")).sum())
    if cells != 4:
        raise SystemExit(f"expected 4 'Kamrup Rural' cells on {IDS}, found {cells} -- refusing")
    stray = ((df.PARENT_NAME == "Kamrup Rural") & ~df.PARENT_ID.isin(IDS)).sum() \
          + ((df.CHILD_NAME == "Kamrup Rural") & ~df.CHILD_ID.isin(IDS)).sum()
    if stray:
        raise SystemExit(f"'Kamrup Rural' also appears on {stray} other id(s) -- refusing")

    df.loc[df.PARENT_ID.isin(IDS) & (df.PARENT_NAME == "Kamrup Rural"), "PARENT_NAME"] = "Kamrup"
    df.loc[df.CHILD_ID.isin(IDS) & (df.CHILD_NAME == "Kamrup Rural"), "CHILD_NAME"] = "Kamrup"
    df.to_excel(RT, index=False)

    after = pd.read_excel(RT)
    assert not (after.PARENT_NAME == "Kamrup Rural").any(), "'Kamrup Rural' survives as a parent"
    assert not (after.CHILD_NAME == "Kamrup Rural").any(), "'Kamrup Rural' survives as a child"
    kids = after[(after.EVENT_YEAR == 2003) & (after.PARENT_ID == "IN.ADM2.00048")]
    assert "Kamrup" in set(kids.CHILD_NAME), "the 2003 split still has no same-name continuation"
    print(f"renamed 4 cells; 2003 split children now {sorted(kids.CHILD_NAME)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
