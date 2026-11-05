"""Unswap Ladakh and Leh.

The union territory created on 31 October 2019 is LADAKH. LEH is one of its two
districts, the other being Kargil (MHA press note, 4 Nov 2019). The record has
the two names exchanged: the UT is called "Leh" and the Leh district is called
"Ladakh".

Consequence: the shipped relationship table names a state that does not exist,
and misnames a real district. Anyone joining on ADM1_NAME for 2020+ gets "Leh"
as a state.

Five fields across two files:

  ADM1_LINEAGE     2019 Split J&K -> IN.ADM1.00042   CHILD_NAME  Leh -> Ladakh
  ADM2 _complete   2019 Coarse row for 00164         PARENT_NAME Ladakh -> Leh
                                                     CHILD_NAME  Ladakh -> Leh
  ADM2 _complete   2019 Coarse rows 00161 and 00164  CHILD_COARSE_NAME Leh -> Ladakh

MUST BE ATOMIC. Landing only the ADM1 half leaves a lineage with two Ladakhs
and no Leh, which is worse than the bug.

THREE OVERRIDES RETIRE WITH THIS (handled separately, in the package repo).
The statistics arrive from DES with the CORRECT names and are translated into
our wrong ones:

  india/matcher.py       STATE_NAME_MAP["Ladakh"] = "Leh"
  india/matcher.py       STATS_MANUAL_OVERRIDES["leh"] = "Ladakh"
  india_overrides.py     "leh": "Ladakh"

Those three are what rescued the 37 Ladakh statistics rows despite the wrong
name -- the question the earlier review left open. They must go in the same
change, or matching breaks in the opposite direction.
"""
from pathlib import Path
import pandas as pd

LF = Path(__file__).resolve().parents[1] / "boundaries/relationship_table/lineage_files"
ADM2, ADM1 = LF / "ADM2_LINEAGE_NEW_IDS_complete.xlsx", LF / "ADM1_LINEAGE.xlsx"
UT, LEH_DISTRICT = "IN.ADM1.00042", "IN.ADM2.00164"


def main() -> int:
    a2, a1 = pd.read_excel(ADM2), pd.read_excel(ADM1)

    ut_rows = a1[(a1.EVENT_YEAR == 2019) & (a1.CHILD_ID == UT)]
    if len(ut_rows) != 1 or ut_rows.iloc[0].CHILD_NAME != "Leh":
        raise SystemExit(f"ADM1: expected one 2019 row for {UT} named 'Leh', "
                         f"found {len(ut_rows)} {list(ut_rows.CHILD_NAME)} -- refusing")
    coarse = a2[a2.CHILD_COARSE_ID == UT]
    if len(coarse) != 2 or set(coarse.CHILD_COARSE_NAME) != {"Leh"}:
        raise SystemExit(f"ADM2: expected two rows with CHILD_COARSE_NAME 'Leh', "
                         f"found {len(coarse)} {set(coarse.CHILD_COARSE_NAME)} -- refusing")
    dist = a2[(a2.PARENT_ID == LEH_DISTRICT) | (a2.CHILD_ID == LEH_DISTRICT)]
    if len(dist) != 1:
        raise SystemExit(f"ADM2: expected one row naming {LEH_DISTRICT}, found {len(dist)} -- refusing")

    a1.loc[(a1.EVENT_YEAR == 2019) & (a1.CHILD_ID == UT), "CHILD_NAME"] = "Ladakh"
    a2.loc[a2.CHILD_COARSE_ID == UT, "CHILD_COARSE_NAME"] = "Ladakh"
    a2.loc[a2.PARENT_ID == LEH_DISTRICT, "PARENT_NAME"] = "Leh"
    a2.loc[a2.CHILD_ID == LEH_DISTRICT, "CHILD_NAME"] = "Leh"
    a1.to_excel(ADM1, index=False)
    a2.to_excel(ADM2, index=False)

    b2, b1 = pd.read_excel(ADM2), pd.read_excel(ADM1)
    assert set(b1[(b1.EVENT_YEAR == 2019) & (b1.CHILD_ID == UT)].CHILD_NAME) == {"Ladakh"}
    assert set(b2[b2.CHILD_COARSE_ID == UT].CHILD_COARSE_NAME) == {"Ladakh"}
    r = b2[b2.CHILD_ID == LEH_DISTRICT].iloc[0]
    assert (r.PARENT_NAME, r.CHILD_NAME) == ("Leh", "Leh"), (r.PARENT_NAME, r.CHILD_NAME)
    assert not (b2.CHILD_COARSE_NAME == "Leh").any(), "a state still named Leh survives"
    print("UT IN.ADM1.00042 -> 'Ladakh'; district IN.ADM2.00164 -> 'Leh'; "
          "both 2019 Coarse rows now say state 'Ladakh'")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
