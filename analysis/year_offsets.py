"""Year conventions and level offsets of the national record against ICRISAT and FAOSTAT.

WHAT THIS PRODUCES
------------------
One table, per crop, answering the two questions a user joining this record to
either reference has to settle first:

  1. WHICH YEAR LINES UP. ICRISAT keys its rows on the agricultural start year
     (July-June, written "2012-13" and stored as 2012). FAOSTAT keys on the
     calendar year in which the bulk of the harvest fell. Our `year` is the
     harvest year: Kharif, Autumn, Winter and Whole Year at the agricultural
     start year, Rabi and Summer one year later. So an ICRISAT row for 2012 is
     our Kharif 2012 plus our Rabi/Summer 2013; and a FAOSTAT row for 2013 is,
     for a Rabi crop, our Rabi 2013 = agricultural 2012-13. The table tests
     that empirically for every crop the references carry: which offset gives
     the smaller year-to-year scatter.

  2. HOW FAR THE LEVELS SIT APART. Coverage and definition differ (planted vs
     harvested area, milled vs paddy rice, district tables vs national
     estimates), so each crop carries a structural offset. The median offset
     and its interquartile range are reported at the alignment that fits.

The FAOSTAT alignment test mirrors `analysis/faostat_year_alignment.py`
(same windows, same paired bootstrap, same seed) so the two agree; that
notebook draws the evidence, this script tabulates it.

OUTPUTS  out/cross_validation/year_offsets.csv
         out/year_offset_table.tex          (\\input-able tabular body)
         out/cross_validation/year_offsets_summary.json

    python analysis/year_offsets.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
for sub in ("analysis", "pipeline"):
    sys.path.insert(0, str(REPO / sub))
import national_cross_validation as X  # noqa: E402
from _paths import record, require, resolve_root  # noqa: E402
from _window import ANALYSIS_END, ANALYSIS_START  # noqa: E402

#: The empirical windows used by the alignment test. EARLY ends before any
#: plausible change in FAOSTAT's practice; LATE starts after every candidate.
EARLY, LATE = (1998, 2010), (2018, 2022)
#: The ICRISAT overlap: their record ends at agricultural 2017.
ICRISAT_WINDOW = (1998, 2017)
#: Below this national area a percentage comparison is noise.
FLOOR_HA = 5e4
RNG_SEED = 20260831
#: Long-duration crops cut Dec-Mar: harvested in y+1 despite the Whole Year label.
LATE_PERENNIAL = {"Sugarcane", "Banana", "Coconut", "Tapioca", "Arecanut", "Ginger",
                  "Sweet potato"}
#: Our seasons and the offset from the agricultural start year to our harvest year.
SEASON_OFFSET = {"Kharif": 0, "Autumn": 0, "Winter": 0, "Whole Year": 0, "Rabi": 1, "Summer": 1}


def national_by_ag(ours: pd.DataFrame, crop: str, measure: str = "area") -> pd.Series:
    s = ours[ours["Source crop"] == crop].groupby("ag")[measure].sum()
    return s[s > 0]


def offset_stats(mine: pd.Series, ref: pd.Series, offset: int, lo: int, hi: int,
                 floor: float = FLOOR_HA) -> dict:
    """Median % difference and IQR of ours vs a reference shifted by ``offset``.

    ``offset`` = 1 means the reference's year y+1 is compared with our year y.
    """
    shifted = ref.copy()
    shifted.index = shifted.index - offset
    joined = pd.DataFrame({"m": mine, "r": shifted}).dropna()
    joined = joined[(joined.index >= lo) & (joined.index <= hi)
                    & (joined["m"] > floor) & (joined["r"] > floor)]
    if len(joined) < 4:
        return {"n": int(len(joined)), "median_pct": np.nan, "iqr_pp": np.nan}
    pct = 100 * (joined["m"] / joined["r"] - 1)
    return {"n": int(len(joined)), "median_pct": round(float(pct.median()), 1),
            "iqr_pp": round(float(pct.quantile(.75) - pct.quantile(.25)), 1)}


def paired_alignment(mine: pd.Series, ref: pd.Series, lo: int, hi: int,
                     rng: np.random.Generator) -> str:
    """'y', 'y+1' or 'cannot tell': which FAOSTAT year fits ours, by paired bootstrap."""
    e0 = (100 * (mine / ref.reindex(mine.index) - 1)).dropna()
    e1 = (100 * (mine / ref.shift(-1).reindex(mine.index) - 1)).dropna()
    idx = e0.index.intersection(e1.index)
    idx = idx[(idx >= lo) & (idx <= hi)]
    if len(idx) < 4:
        return "cannot tell"
    a, b = e0[idx].values, e1[idx].values
    diffs = [np.median(np.abs(a[d])) - np.median(np.abs(b[d]))
             for d in rng.integers(0, len(a), size=(4000, len(a)))]
    lo_ci, hi_ci = np.percentile(diffs, [2.5, 97.5])
    return "y+1" if lo_ci > 0 else ("y" if hi_ci < 0 else "cannot tell")


def join_rule(early: str, late: str) -> str:
    if early == "y" and late == "y+1":
        return "y early, y+1 late"
    if early == "y+1" and late == "y":
        return "y+1 early, y late"
    if early == late == "y+1":
        return "y+1"
    if early == late == "y":
        return "y"
    if early != "cannot tell":
        return f"{early} early; late n.d."
    if late != "cannot tell":
        return f"{late} late; early n.d."
    return "n.d."


def tex_escape(s: str) -> str:
    return str(s).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")


def fmt(v, suffix="") -> str:
    return "--" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:+.1f}{suffix}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root")
    ap.add_argument("--stats", default=str(REPO / "out" / "02_crop_stats_merged.csv"))
    ap.add_argument("--out-dir", default=str(REPO / "out" / "cross_validation"))
    ap.add_argument("--tex", default=str(REPO / "out" / "year_offset_table.tex"))
    ap.add_argument("--manifest", default=str(REPO / "out" / "manifest.json"))
    args = ap.parse_args()

    root, layout = resolve_root(args.data_root)
    ours = X.load_ours(Path(args.stats))
    # The release window, on both keys: harvest years past ANALYSIS_END are
    # excluded from the product, and agricultural years past it are partial.
    ours = ours[(ours["ag"] >= ANALYSIS_START) & (ours["ag"] <= ANALYSIS_END)
                & (ours["Year"] <= ANALYSIS_END)]
    fao = X.load_faostat(require("faostat_qcl", root, layout))
    icr, ic_map = X.load_icrisat(require("icrisat_stats", root, layout),
                                 require("icrisat_cropkey", root, layout))
    rng = np.random.default_rng(RNG_SEED)

    # Season mix per crop: the share planted in Kharif-harvest seasons decides
    # what FAO's harvest-year rule prescribes.
    mix = ours.pivot_table(index="Source crop", columns="Season", values="area",
                           aggfunc="sum").fillna(0)
    kharif_pct = (mix[[c for c in ("Kharif", "Autumn", "Winter") if c in mix]].sum(axis=1)
                  / mix.sum(axis=1) * 100)

    crops = sorted(set(ours["Source crop"]) & (set(fao["crop"]) | set(ic_map)),
                   key=lambda c: -kharif_pct.get(c, 0))
    rows = []
    for crop in crops:
        mine_area = national_by_ag(ours, crop, "area")
        mine_prod = national_by_ag(ours, crop, "prod")
        k = float(kharif_pct.get(crop, np.nan))
        rule = "y+1" if (crop in LATE_PERENNIAL or k < 70) else "y"
        row = {"crop": crop, "kharif_share_pct": round(k, 0) if np.isfinite(k) else np.nan,
               "fao_rule": rule}

        # --- ICRISAT: agricultural-year keyed; test offsets 0 and +1 on area.
        if crop in ic_map:
            ref_area = icr[icr["crop"] == crop].set_index("ag")["area"]
            ref_prod = icr[icr["crop"] == crop].set_index("ag")["prod"]
            s0 = offset_stats(mine_area, ref_area, 0, *ICRISAT_WINDOW)
            s1 = offset_stats(mine_area, ref_area, 1, *ICRISAT_WINDOW)
            best = 0 if (np.isnan(s1["iqr_pp"]) or
                         (not np.isnan(s0["iqr_pp"]) and s0["iqr_pp"] <= s1["iqr_pp"])) else 1
            row.update({
                "icrisat_n_years": s0["n"],
                "icrisat_area_offset_pct_ag": s0["median_pct"],
                "icrisat_area_iqr_pp_ag": s0["iqr_pp"],
                "icrisat_area_iqr_pp_agplus1": s1["iqr_pp"],
                "icrisat_best_year_key": "agricultural year" if best == 0 else "ag year + 1",
                "icrisat_prod_offset_pct_ag": (
                    offset_stats(mine_prod, ref_prod, 0, *ICRISAT_WINDOW)["median_pct"]
                    if ("ICRISAT", crop, "prod") not in X.INCOMPARABLE else np.nan),
            })
        else:
            row.update({k2: np.nan for k2 in ("icrisat_n_years", "icrisat_area_offset_pct_ag",
                                              "icrisat_area_iqr_pp_ag", "icrisat_area_iqr_pp_agplus1",
                                              "icrisat_prod_offset_pct_ag")})
            row["icrisat_best_year_key"] = ""

        # --- FAOSTAT: harvest-year keyed; the paired alignment test per window,
        # and the level at the offset FAO's rule prescribes.
        if crop in set(fao["crop"]):
            f_area = fao[fao["crop"] == crop].set_index("ag")["area"].dropna()
            f_prod = fao[fao["crop"] == crop].set_index("ag")["prod"].dropna()
            f_area = f_area[f_area > FLOOR_HA]
            early = paired_alignment(mine_area, f_area, *EARLY, rng) if len(f_area) else "cannot tell"
            late = paired_alignment(mine_area, f_area, *LATE, rng) if len(f_area) else "cannot tell"
            off = 1 if rule == "y+1" else 0
            lvl_e = offset_stats(mine_area, f_area, off, *EARLY) if len(f_area) else {"median_pct": np.nan}
            lvl_l = offset_stats(mine_area, f_area, off, *LATE) if len(f_area) else {"median_pct": np.nan}
            prod_lvl = offset_stats(mine_prod, f_prod, off, EARLY[0], ANALYSIS_END,
                                    floor=X.MIN_PROD_MT)
            row.update({
                "fao_area_offset_pct_early": lvl_e["median_pct"],
                "fao_area_offset_pct_late": lvl_l["median_pct"],
                "fao_prod_offset_pct": prod_lvl["median_pct"],
                "fao_align_early": early, "fao_align_late": late,
                "fao_join_rule": join_rule(early, late),
                "fao_matches_rule": ("yes" if join_rule(early, late) == rule
                                     else ("n.d." if "n.d." in join_rule(early, late) else "no")),
            })
        else:
            row.update({"fao_area_offset_pct_early": np.nan, "fao_area_offset_pct_late": np.nan,
                        "fao_prod_offset_pct": np.nan, "fao_align_early": "", "fao_align_late": "",
                        "fao_join_rule": "", "fao_matches_rule": ""})
        rows.append(row)

    table = pd.DataFrame(rows)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "year_offsets.csv"
    table.to_csv(csv_path, index=False)

    # --- the LaTeX body: one row per crop, booktabs-ready.
    lines = [
        "% Generated by analysis/year_offsets.py -- do not edit by hand.",
        "% Columns: crop; share of area in Kharif-harvest seasons; ICRISAT median",
        "% offset of our area (agricultural-year join, 1998-2017) and its IQR;",
        "% FAOSTAT median area offset early (1998-2010) and late (2018-2022) at the",
        "% offset FAO's harvest-year rule prescribes; FAOSTAT production offset",
        "% (1998-2022); the FAOSTAT year that fits ours (early / late window);",
        "% FAO's rule. '--' = not comparable or fewer than four usable years;",
        "% n.d. = the paired bootstrap cannot tell. Crops with no comparison at",
        "% all are omitted from the table but kept in year_offsets.csv.",
    ]
    for _, r in table.iterrows():
        if (np.isnan(r["icrisat_area_offset_pct_ag"]) and np.isnan(r["fao_area_offset_pct_early"])
                and np.isnan(r["fao_area_offset_pct_late"]) and np.isnan(r["fao_prod_offset_pct"])):
            # Nothing to compare (Gram: the DES district tables carry it only
            # from 2021, outside both windows). Kept in the CSV, not the table.
            continue
        icr_txt = ("--" if np.isnan(r["icrisat_area_offset_pct_ag"])
                   else f"{r['icrisat_area_offset_pct_ag']:+.1f} ({r['icrisat_area_iqr_pp_ag']:.1f})")
        lines.append(" & ".join([
            tex_escape(r["crop"]),
            "--" if np.isnan(r["kharif_share_pct"]) else f"{r['kharif_share_pct']:.0f}",
            icr_txt,
            fmt(r["fao_area_offset_pct_early"]),
            fmt(r["fao_area_offset_pct_late"]),
            fmt(r["fao_prod_offset_pct"]),
            tex_escape((r["fao_align_early"] or "--").replace("cannot tell", "n.d.")),
            tex_escape((r["fao_align_late"] or "--").replace("cannot tell", "n.d.")),
            tex_escape(r["fao_rule"] if r["fao_join_rule"] else "--"),
        ]) + r" \\")
    tex_path = Path(args.tex)
    tex_path.write_text("\n".join(lines) + "\n")

    summary = {
        "windows": {"early": EARLY, "late": LATE, "icrisat": ICRISAT_WINDOW},
        "season_offset_to_harvest_year": SEASON_OFFSET,
        "n_crops": int(len(table)),
        "n_with_icrisat": int(table["icrisat_n_years"].notna().sum()),
        "n_with_faostat": int((table["fao_join_rule"] != "").sum()),
        "icrisat_best_key_counts": table["icrisat_best_year_key"].value_counts().to_dict(),
        "fao_join_rule_counts": table.loc[table["fao_join_rule"] != "", "fao_join_rule"]
                                     .value_counts().to_dict(),
        "fao_matches_rule_counts": table.loc[table["fao_matches_rule"] != "", "fao_matches_rule"]
                                        .value_counts().to_dict(),
        "rice_fao_prod_offset_pct": (float(table.loc[table.crop == "Rice", "fao_prod_offset_pct"].iloc[0])
                                     if (table.crop == "Rice").any() else None),
    }
    (out_dir / "year_offsets_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for p in (csv_path, tex_path, out_dir / "year_offsets_summary.json"):
        record(p, args.manifest, stage="year_offsets")

    pd.set_option("display.width", 220)
    print(table[["crop", "kharif_share_pct", "icrisat_area_offset_pct_ag", "icrisat_best_year_key",
                 "fao_area_offset_pct_early", "fao_area_offset_pct_late", "fao_prod_offset_pct",
                 "fao_align_early", "fao_align_late", "fao_join_rule", "fao_rule"]].to_string(index=False))
    print(json.dumps(summary, indent=2))
    print(f"\nwrote {csv_path}, {tex_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
