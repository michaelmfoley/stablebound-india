"""Group the crops by how the national totals compare with ICRISAT and FAOSTAT.

WHY THIS EXISTS
---------------
`national_cross_validation.py` and `year_offsets.py` produce a per-crop table of
median offsets. The manuscript's validation section needs the opposite of a
table: a handful of groups a reader can hold in mind. This script draws the
groups from those outputs with one stated rule, writes them to
`out/cross_validation/national_verdicts.{csv,json}`, and `07_paper_stats.py`
turns the counts and crop lists into macros, so the prose and the data cannot
drift apart.

THE RULE
--------
A crop AGREES with a reference when the median relative offset of our national
planted area from that reference, over the years both carry, is within
AGREE_PCT (5%). The offsets are the ones the comparison table prints
(`year_offsets.csv`, written by analysis/year_offsets.py): ICRISAT joined on the
agricultural year; FAOSTAT at the year FAO's rule prescribes for the crop (y for
Kharif-dominated crops, y+1 for Rabi-dominated and long-duration crops), and for
pearl millet our three millets summed against FAOSTAT's single millet item. A
crop with fewer than four usable shared years has no offset there and is
"untestable". Area, not production, decides, because three production offsets
are unit conventions (rice milled vs paddy, coconut nut counts vs weight,
ICRISAT's sugarcane as gur) rather than disagreements; they are listed separately.

Groups: agree_both, icrisat_not_fao, fao_not_icrisat, disagree_both,
icrisat_only (no FAOSTAT series) split into agree/disagree, fao_only likewise,
and the FAOSTAT crops whose label runs a year later than our harvest year
(from analysis/faostat_year_alignment.py's sidecar).

USAGE
-----
    python analysis/national_verdicts.py        # after national_cross_validation.py, year_offsets.py
                                                # and the FAOSTAT alignment notebook
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "figures"))
from _crops import SOURCE_TO_SLUG, display  # noqa: E402

XV = REPO / "out" / "cross_validation"
AGREE_PCT = 5.0                    # |median area offset| within this = agreement
MIN_YEARS = 4                      # the table's floor: fewer shared years and it prints no offset (gram: one year)
#: Production offsets that are unit conventions, not disagreements (kept out of the groups).
CONVENTIONS = {
    "Rice": "DES reports milled rice, FAOSTAT paddy",
    "Coconut": "nut counts converted at 5000 nuts per tonne here, fresh weight in FAOSTAT",
    "Bajra": "FAOSTAT's single millet item also contains finger millet and the small millets",
    "Sugarcane": "ICRISAT reports gur (jaggery), roughly one tenth of cane",
}


def main() -> int:
    yo = pd.read_csv(XV / "year_offsets.csv").set_index("crop")
    area_share = _area_share()
    unvalidated = json.load(open(XV / "summary.json")).get("crops_unvalidated_by_A", []) if (XV / "summary.json").exists() else []

    def offset(crop, source, align):
        """The table's median area offset for this crop and reference; None when the
        table has none (no series, or fewer than MIN_YEARS shared years)."""
        col = "icrisat_area_offset_pct_ag" if source == "ICRISAT" else "fao_area_offset_pct"
        v = yo.loc[crop, col] if col in yo.columns else float("nan")
        return None if pd.isna(v) else float(v)

    shift_path = XV / "faostat_label_shift.json"
    marks = json.load(open(shift_path))["crops"] if shift_path.exists() else {}
    if not marks:
        print(f"note: {shift_path.name} absent (run analysis/faostat_year_alignment.py); no label-shift group")

    rows = []
    for crop in yo.index:
        rule = 1 if str(yo.loc[crop, "fao_rule"]).strip() == "y+1" else 0
        icr, fao = offset(crop, "ICRISAT", 0), offset(crop, "FAOSTAT", rule)
        slug = SOURCE_TO_SLUG.get(crop)
        rows.append({
            "crop": crop, "name": display(slug) if slug else crop, "slug": slug,
            "icrisat_area_offset_pct": icr, "faostat_area_offset_pct": fao, "fao_join": "y+1" if rule else "y",
            "agrees_icrisat": None if icr is None else abs(icr) <= AGREE_PCT,
            "agrees_faostat": None if fao is None else abs(fao) <= AGREE_PCT,
            "faostat_label_shift": (marks.get(slug) or {}).get("kind") if slug in marks else None,
            "area_share_pct": round(100 * area_share.get(slug, 0.0), 1),
        })
    v = pd.DataFrame(rows)

    def grp(mask):
        return v[mask].sort_values("area_share_pct", ascending=False)
    both = v.agrees_icrisat.notna() & v.agrees_faostat.notna()
    groups = {
        "agree_both": grp(both & v.agrees_icrisat.eq(True) & v.agrees_faostat.eq(True)),
        "icrisat_not_fao": grp(both & v.agrees_icrisat.eq(True) & v.agrees_faostat.eq(False)),
        "fao_not_icrisat": grp(both & v.agrees_icrisat.eq(False) & v.agrees_faostat.eq(True)),
        "disagree_both": grp(both & v.agrees_icrisat.eq(False) & v.agrees_faostat.eq(False)),
        "icrisat_only_agree": grp(v.agrees_icrisat.eq(True) & v.agrees_faostat.isna()),
        "icrisat_only_disagree": grp(v.agrees_icrisat.eq(False) & v.agrees_faostat.isna()),
        "fao_only_agree": grp(v.agrees_faostat.eq(True) & v.agrees_icrisat.isna()),
        "fao_only_disagree": grp(v.agrees_faostat.eq(False) & v.agrees_icrisat.isna()),
        "fao_label_shifted": grp(v.faostat_label_shift.notna()),
    }
    groups["untestable"] = grp(v.agrees_icrisat.isna() & v.agrees_faostat.isna())   # a reference exists, too few years
    v["group"] = ""
    for key, g in groups.items():
        if key != "fao_label_shifted":
            v.loc[g.index, "group"] = key
    XV.mkdir(parents=True, exist_ok=True)
    v.to_csv(XV / "national_verdicts.csv", index=False)
    summary = {
        "rule": f"agree = |median national area offset| <= {AGREE_PCT:g}% over the shared years; ICRISAT on the "
                "agricultural year, FAOSTAT at the year FAO's rule prescribes (fao_join)",
        "agree_pct": AGREE_PCT,
        "groups": {k: g["name"].tolist() for k, g in groups.items()},
        "counts": {k: int(len(g)) for k, g in groups.items()},
        "area_share_pct": {k: round(float(g.area_share_pct.sum()), 1) for k, g in groups.items()},
        "n_with_both": int(both.sum()), "n_with_icrisat": int(v.agrees_icrisat.notna().sum()),
        "n_with_faostat": int(v.agrees_faostat.notna().sum()),
        "validated_area_share_pct": round(float(v[v.group.isin(
            ["agree_both", "icrisat_not_fao", "fao_not_icrisat", "disagree_both",
             "icrisat_only_agree", "icrisat_only_disagree", "fao_only_agree", "fao_only_disagree"])].area_share_pct.sum()), 1),
        "unvalidated": [display(SOURCE_TO_SLUG[c]) if c in SOURCE_TO_SLUG else c for c in unvalidated],
        "n_unvalidated": len(unvalidated),
        "conventions": CONVENTIONS,
        "faostat_label_shift_kind": {r["name"]: r["faostat_label_shift"] for _, r in groups["fao_label_shifted"].iterrows()},
    }
    (XV / "national_verdicts.json").write_text(json.dumps(summary, indent=2) + "\n")
    for k, g in groups.items():
        print(f"{k:22s} ({len(g):2d}, {summary['area_share_pct'][k]:5.1f}% of area): {', '.join(g['name'])}")
    print(f"wrote {XV / 'national_verdicts.csv'} and .json")
    return 0


def _area_share() -> dict[str, float]:
    """Each crop's share of the record's planted area (slug -> fraction), 1998-2022."""
    agg = pd.read_csv(REPO / "out" / "06_stabilized" / "stats_aggregated.csv", usecols=["year", "variable", "value"])
    a = agg[agg.variable.str.endswith("_area_ha") & agg.year.between(1998, 2022)].copy()
    a["slug"] = a.variable.str.replace("_area_ha", "", regex=False)
    s = a.groupby("slug")["value"].sum()
    return (s / s.sum()).to_dict()


if __name__ == "__main__":
    sys.exit(main())
