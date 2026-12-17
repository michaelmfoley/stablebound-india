"""Complete fix_03: name the 1991 baseline's district Leh, alias Ladakh.

fix_03 renamed district IN.ADM2.00164 from "Ladakh" to "Leh" in the lineage but
left the 1991 baseline saying "Ladakh", so the two disagreed. That surfaced as a
failure in the legacy-relationship round-trip test: name_of_unit_in_year has no
past event for this unit, so it reaches FORWARD to the 2019 row and returned
"Leh" even for 1991, contradicting the baseline. Before fix_03 both said
"Ladakh" and the disagreement was invisible.

WHY NOT A NameChange

The obvious repair -- record Ladakh -> Leh as a rename -- is wrong, and the
statistics say so. DES reports this district as "Leh Ladakh", standardised to
"Leh", in ALL 26 years:

    1997-98 .. 2018-19   state "Jammu And Kashmir", district "Leh"   22 years
    2020-21 .. 2023-24   state "Ladakh",            district "Leh"    4 years

It has never been reported as "Ladakh". A rename dated 2019 would make the
lineage say "Ladakh" for 22 years while every statistic said "Leh", breaking
the matching that retiring the Ladakh/Leh overrides just fixed. Any earlier
date would be an invented one -- there is no evidence of a formal rename, only
a census that used a variant.

WHAT THIS IS INSTEAD

A source-name variant, which the baseline already has a column for. The
convention is visible in the three entries that use it: ADM2_NAME carries the
name we use, Alias carries the variant.

    Uttarkashi     alias Uttar Kashi
    Chengalpattu   alias Chengai-Anna
    Dindigul Anna  alias Dindigul-Quaid-E-Milleth

So: ADM2_NAME "Leh", Alias "Ladakh" -- the 1991 census name, preserved rather
than erased.

KNOWN GAP, not fixed here: bundle_data.py does not carry Alias into the
package's baseline.csv, so this variant stays upstream-only for now.
"""
from pathlib import Path
import pandas as pd

BASE = (Path(__file__).resolve().parents[1] /
        "lineage_files/baseline_1991.csv")   # lineage/admin_snapshots/admin_snapshot_1991.csv until 2026-12-16
UNIT = "IN.ADM2.00164"


def main() -> int:
    df = pd.read_csv(BASE)
    row = df[df.ADM2_ID == UNIT]
    if len(row) != 1:
        raise SystemExit(f"expected one baseline row for {UNIT}, found {len(row)} -- refusing")
    if row.iloc[0].ADM2_NAME != "Ladakh":
        raise SystemExit(f"baseline already says {row.iloc[0].ADM2_NAME!r} -- refusing")
    if pd.notna(row.iloc[0].Alias):
        raise SystemExit(f"Alias already set to {row.iloc[0].Alias!r} -- refusing")

    df.loc[df.ADM2_ID == UNIT, "ADM2_NAME"] = "Leh"
    df.loc[df.ADM2_ID == UNIT, "Alias"] = "Ladakh"
    df.to_csv(BASE, index=False)

    after = pd.read_csv(BASE).set_index("ADM2_ID").loc[UNIT]
    assert after.ADM2_NAME == "Leh" and after.Alias == "Ladakh", (after.ADM2_NAME, after.Alias)
    assert len(pd.read_csv(BASE)) == len(df), "row count changed"
    print(f"{UNIT}: name 'Leh', alias 'Ladakh' (was name 'Ladakh', no alias)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
