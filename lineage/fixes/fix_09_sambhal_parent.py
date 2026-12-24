"""Record Moradabad, not Amroha, as Sambhal's second parent (2012).

WHAT THE SOURCES SAY

Sambhal (first named Bhimnagar) was announced on 28 September 2011 and renamed
Sambhal on 23 July 2012. The district court's history page states its
composition:

    "carving out Sambhal and Chandausi sub divisions form district Moradabad
     and Gunnor Sub division from Badaun district."
                                  -- https://sambhal.dcourts.gov.in/?p=5859

The Moradabad Division page (moradabaddivision.nic.in/district-sambhal/) and
the district's own page (sambhal.nic.in/?p=1532) give the date and the old name
but not the parents. None of the three names Amroha (Jyotiba Phule Nagar) as a
source. Amroha's only 2012 change was its rename from Jyotiba Phule Nagar,
already in NAME_CHANGE_LOG.xlsx (00659, 2012).

WHAT THE DATA SAY

When Sambhal first reports (2012), Moradabad's area falls and Amroha's does
not (DES, stage-05 long file):

    wheat      Moradabad 193,634 -> 118,320 ha   Amroha 91,042 -> 90,059 ha
    rice       Moradabad 129,362 ->  91,097 ha
    sugarcane  Moradabad  69,975 ->  53,415 ha

With Amroha as the parent, the stable polygon of Amroha + Budaun + Sambhal
gained Moradabad's two tehsils in 2012 (+19.9 % wheat), and Moradabad's own
stable series silently lost them. Found 2026-12-24 while documenting the six
breakpoints flagged only in the stabilised series (Amroha wheat 2012 was one).

THE CHANGE (Michael, 2026-12-24)

    delete  2012 Split  00659 Amroha    -> 00863 Amroha     (no split happened)
    change  2012 Split  00659 Amroha    -> 00827 Sambhal
        to  2012 Split  00658 Moradabad -> 00827 Sambhal
    add     2012 Split  00658 Moradabad -> 01128 Moradabad  (continuation)

Moradabad's continuation takes a new id, the convention for every split
child here including the same-name one (see fix_06). 01128 is the next id
after the current maximum, 01127. Amroha keeps 00659 throughout; 00863 is no
longer used. The modern map (data/India_modern_with_ids.geojson) is
regenerated from this table by tools/prepare_shapefile.py, which gives
Moradabad 01128 and Amroha 00659.

Budaun's two rows (00400 -> 00864 Budaun, 00400 -> 00827 Sambhal) are correct
and unchanged.

NOT CHANGED: the FEWS NET relationship file already issued
(HarvestStat-Asia/fdw/IN/issued/IN_GeographicUnitRelationship.csv) carries
the same Amroha -> Sambhal row in FEWS codes; telling them is a separate step.

REVERSIBLE: restore the three rows and re-run prepare_shapefile.py.
"""
from pathlib import Path
import pandas as pd

RT = (Path(__file__).resolve().parents[1] /
      "lineage_files/ADM2_LINEAGE_NEW_IDS_complete.xlsx")

AMROHA, AMROHA_2012 = "IN.ADM2.00659", "IN.ADM2.00863"
MORADABAD, MORADABAD_NEW = "IN.ADM2.00658", "IN.ADM2.01128"
SAMBHAL, BUDAUN = "IN.ADM2.00827", "IN.ADM2.00400"
UP = dict(PARENT_COARSE_ID="IN.ADM1.00037", PARENT_COARSE_NAME="Uttar Pradesh",
          CHILD_COARSE_ID="IN.ADM1.00037", CHILD_COARSE_NAME="Uttar Pradesh")

CONTINUATION = dict(EVENT_YEAR=2012, EVENT_TYPE="Split",
                    PARENT_ID=MORADABAD, PARENT_NAME="Moradabad",
                    CHILD_ID=MORADABAD_NEW, CHILD_NAME="Moradabad", **UP)


def main() -> int:
    df = pd.read_excel(RT)
    before = len(df)

    # Preconditions: the table is exactly as found on 2026-12-24.
    y12 = df.EVENT_YEAR == 2012
    amroha = df[y12 & (df.PARENT_ID == AMROHA)]
    if sorted(amroha.CHILD_ID) != sorted([AMROHA_2012, SAMBHAL]):
        raise SystemExit(f"expected Amroha 2012 children {AMROHA_2012} and {SAMBHAL}, "
                         f"found {list(amroha.CHILD_ID)} -- refusing to edit")
    if (y12 & (df.PARENT_ID == MORADABAD)).any():
        raise SystemExit("Moradabad already has a 2012 row -- refusing to edit")
    if ((df.PARENT_ID == MORADABAD_NEW) | (df.CHILD_ID == MORADABAD_NEW)).any():
        raise SystemExit(f"{MORADABAD_NEW} is already in use -- refusing to edit")
    if ((df.PARENT_ID == AMROHA_2012) | (df.CHILD_ID == AMROHA_2012)).sum() != 1:
        raise SystemExit(f"{AMROHA_2012} appears in other rows -- refusing to edit")
    sambhal = df[y12 & (df.CHILD_ID == SAMBHAL)]
    if set(sambhal.PARENT_ID) != {AMROHA, BUDAUN}:
        raise SystemExit(f"Sambhal parents are {set(sambhal.PARENT_ID)} -- refusing to edit")

    # The re-sort below must not reorder anything else, so the table must already be in that order.
    if not df.equals(df.sort_values(["EVENT_YEAR", "EVENT_TYPE"], kind="stable")):
        raise SystemExit("table is not sorted by (EVENT_YEAR, EVENT_TYPE) -- refusing to edit")

    drop = y12 & (df.PARENT_ID == AMROHA) & (df.CHILD_ID == AMROHA_2012)
    swap = y12 & (df.PARENT_ID == AMROHA) & (df.CHILD_ID == SAMBHAL)
    untouched = df[~(drop | swap)].reset_index(drop=True)

    out = df[~drop].copy()
    out.loc[swap[~drop].values, ["PARENT_ID", "PARENT_NAME"]] = [MORADABAD, "Moradabad"]
    out = pd.concat([out, pd.DataFrame([CONTINUATION])[df.columns]], ignore_index=True)
    out = out.sort_values(["EVENT_YEAR", "EVENT_TYPE"], kind="stable").reset_index(drop=True)
    out.to_excel(RT, index=False)

    # Postconditions: re-read from disk rather than trusting the frame just written.
    after = pd.read_excel(RT)
    assert len(after) == before, f"row count {len(after)}, expected {before}"
    a12 = after.EVENT_YEAR == 2012
    assert set(after[a12 & (after.CHILD_ID == SAMBHAL)].PARENT_ID) == {MORADABAD, BUDAUN}
    assert not (a12 & (after.PARENT_ID == AMROHA)).any(), "Amroha still splits in 2012"
    assert sorted(after[a12 & (after.PARENT_ID == MORADABAD)].CHILD_ID) == [SAMBHAL, MORADABAD_NEW]
    assert not ((after.PARENT_ID == AMROHA_2012) | (after.CHILD_ID == AMROHA_2012)).any()
    # Every other row is unchanged, value for value.
    changed = (a12 & (after.PARENT_ID == MORADABAD))
    rest = after[~changed].reset_index(drop=True)
    pd.testing.assert_frame_equal(rest, untouched, check_dtype=True)
    print(f"rows {before} -> {len(after)}; Sambhal 2012 parents now "
          f"{sorted(after[a12 & (after.CHILD_ID == SAMBHAL)].PARENT_ID)}; "
          f"Moradabad 2012 children {sorted(after[a12 & (after.PARENT_ID == MORADABAD)].CHILD_ID)}; "
          f"{len(rest)} other rows identical")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
