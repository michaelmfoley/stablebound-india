"""Record Siddharthnagar as a second contributing parent of Sant Kabir Nagar (1997).

WHAT THE SOURCES SAY

Sant Kabir Nagar was created 5 September 1997. The district administration's
own history page states its composition verbatim:

    "Formation of district Sant Kabir Nagar consists of complete Tahsil
     Khalilabad of erstwhile District Basti, 131 villages of Tahsil Basti and
     all 161 villages of development block Santha of Tahsil Bansi of the
     District Siddharth Nagar."

So Siddharthnagar contributed 161 of the 292 named villages -- the larger
share -- and we recorded Basti as the sole parent.

HOW STRONG THE EVIDENCE IS, HONESTLY

  sknagar.nic.in/history        primary, authoritative for its own formation
  KVK/ICAR district profile     same claim, but near-identical wording, so
                                probably a common source rather than an
                                independent attestation
  FEWS NET                      records the edge; we do not
  Census 1991 vs 2001           consistent: Sant Kabir Nagar appears between
                                the two, with Basti AND Siddharthnagar both
                                surviving -- the signature of a two-parent
                                split, though not proof of one
  Block structure               Siddharthnagar's 14 blocks contain no Santha;
                                Sant Kabir Nagar has a block "Sotha", plausibly
                                the same name transliterated

  NOT obtained: a quantitative before/after (area or village count) showing
  Siddharthnagar shrank. Siddharthnagar's own Wikipedia page is silent on the
  loss -- silence, not contradiction.

Confidence the edge is real: ~90%.

WHY ADD IT AT 90% RATHER THAN WAIT FOR CERTAINTY

The paper's own asymmetry argument (Section 4.4): omission costs more than
fabrication. A spurious edge coarsens the product by merging two stable groups
that need not have merged, and every value still lands inside a polygon that
contains the territory it came from. A missing edge silently mixes two
different territories in one series, which no user can detect.

COST, MEASURED

Siddharthnagar joins Basti's stable group (3 -> 4 members), 1997 groups
528 -> 527, and 0.505% of records (3,756 rows) move to a different group.

REVERSIBLE: delete the single added row and re-bundle.
"""
from pathlib import Path
import pandas as pd

RT = (Path(__file__).resolve().parents[1] /
      "boundaries/relationship_table/lineage_files/ADM2_LINEAGE_NEW_IDS_complete.xlsx")

ROW = {
    "EVENT_YEAR": 1997, "EVENT_TYPE": "Split",
    "PARENT_ID": "IN.ADM2.00443", "PARENT_NAME": "Siddharthnagar",
    "CHILD_ID": "IN.ADM2.00644", "CHILD_NAME": "Sant Kabir Nagar",
    "PARENT_COARSE_ID": "IN.ADM1.00032", "PARENT_COARSE_NAME": "Uttar Pradesh",
    "CHILD_COARSE_ID": "IN.ADM1.00032", "CHILD_COARSE_NAME": "Uttar Pradesh",
}


def main() -> int:
    df = pd.read_excel(RT)
    before = len(df)

    # Preconditions: the child exists with one parent, and this row is not already there.
    parents = df[(df.EVENT_YEAR == 1997) & (df.CHILD_ID == "IN.ADM2.00644")]
    if len(parents) != 1 or parents.iloc[0].PARENT_ID != "IN.ADM2.00398":
        raise SystemExit(
            f"expected exactly one 1997 parent (Basti 00398) for 00644, found "
            f"{len(parents)}: {list(parents.PARENT_ID)} -- refusing to edit")
    if ((df.EVENT_YEAR == 1997) & (df.PARENT_ID == "IN.ADM2.00443")).any():
        raise SystemExit("Siddharthnagar already has a 1997 territorial row -- refusing to edit")

    out = pd.concat([df, pd.DataFrame([ROW])[df.columns]], ignore_index=True)
    out = out.sort_values(["EVENT_YEAR", "EVENT_TYPE"], kind="stable").reset_index(drop=True)
    out.to_excel(RT, index=False)

    # Postcondition: re-read from disk rather than trusting the frame just written.
    after = pd.read_excel(RT)
    assert len(after) == before + 1, f"row count {len(after)}, expected {before + 1}"
    got = after[(after.EVENT_YEAR == 1997) & (after.CHILD_ID == "IN.ADM2.00644")]
    assert set(got.PARENT_ID) == {"IN.ADM2.00398", "IN.ADM2.00443"}, f"parents now {set(got.PARENT_ID)}"
    print(f"rows {before} -> {len(after)}; Sant Kabir Nagar now has parents "
          f"{sorted(got.PARENT_ID)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
