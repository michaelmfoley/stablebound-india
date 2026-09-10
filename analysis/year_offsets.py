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

  3. HOW WELL THE SERIES AGREE, crop by crop, in the paper's main table: the
     signed median offset of area and of production, the correlation of
     year-to-year changes (delta-r, on log area, immune to a constant offset
     and to shared trend), and against ICRISAT the district-level R^2. Each
     cell is coloured by an agreement bin so the table can be read by colour.
OUTPUTS  out/cross_validation/year_offsets.csv
         out/national_table.tex             (main table body: offsets, delta-r, R^2, coloured)
         out/year_offset_table.tex          (supplementary body: the year-alignment verdicts)
         out/cross_validation/year_offsets_summary.json
         out/figures/_national_table_preview.png   (a rendering of the main table, for checking)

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
sys.path.insert(0, str(REPO / "figures"))
from _crops import SOURCE_TO_SLUG, display  # noqa: E402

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

# --- The main table --------------------------------------------------------------
#: Agreement bins: (agree, partial) boundaries; beyond the second is "disagree".
BINS_OFFSET = (5.0, 15.0)      # |median offset| in %, area or production
BINS_DELTA_R = (0.8, 0.5)      # correlation of year-to-year changes of log area (higher is better)
BINS_R2 = (0.9, 0.7)           # district-level R^2 against ICRISAT (higher is better)
#: From this agricultural year of ours, FAOSTAT's matching label is one year later than
#: its rule prescribes (the label shift the FAOSTAT notebook documents). Chosen from the
#: year-by-year scan written to year_offsets_summary.json: the first year in which
#: nearly every Kharif crop fits FAOSTAT's next label better (88% in 2017; 50% in 2015-16).
SHIFT_FROM_AG_YEAR = 2017
BOOT_N = 4000                  # bootstrap draws for the "shift helps" test
#: Colour names used in the tabular body; the manuscript preamble defines them
#: (\definecolor{cvAgree}{HTML}{DDEFD9} etc.). Light tints, black text on all.
COLOR_HEX = {"cvAgree": "DDEFD9", "cvPartial": "F7DFA4", "cvDisagree": "F2A99F"}
#: Cells where the two sides measure different things: footnote marker, no colour.
CONVENTIONS = {("FAOSTAT", "Rice", "prod"): "a", ("FAOSTAT", "Coconut", "prod"): "b"}
#: ICRISAT reports sugarcane production as gur (jaggery), about a tenth of cane: its
#: production is compared multiplied by this, and the implied ratio is written to the summary.
ICRISAT_PROD_FACTOR = {"Sugarcane": 10}
#: Missing cells that deserve a word: ICRISAT publishes no production for these crops.
NO_SERIES_NOTES = {("ICRISAT", "Potato", "prod"): "f", ("ICRISAT", "Onion", "prod"): "f"}
#: Cells that compare like with like after a stated adjustment: letter, colour kept.
#: FAOSTAT's single millet item pools the millets, so its cells for pearl millet compare
#: our three millets summed (MILLETS) with it.
CELL_NOTES = {("FAOSTAT", "Bajra", "area"): "c", ("FAOSTAT", "Bajra", "prod"): "c",
              ("ICRISAT", "Sugarcane", "prod"): "d"}
MILLET_FAO_CROP = "Bajra"      # the row whose FAOSTAT cells carry the summed comparison
#: Agricultural years dropped from delta-r for a crop: documented source defects that a
#: single year's spike would otherwise let dominate a correlation of changes. The values
#: stay in the product and in every level statistic; only the year-to-year test skips them.
EXCLUDE_FROM_DELTA_R = {"Rice": {2012}}     # Odisha Summer rice 2012-13, ~32x inflated (usage notes)
#: Our crops that FAOSTAT's "Millet" item pools (convention letter c).
MILLETS = ["Bajra", "Ragi", "Small millets"]
#: A crop with excluded years gets a second row, "<name>, as published", with the
#: correlations computed on every year, so the effect of the defect is visible.
AS_PUBLISHED = "as published"
CONVENTION_NOTES = {"a": "DES reports milled rice, FAOSTAT paddy",
                    "b": "nut counts converted at 5000 nuts per tonne here, fresh weight in FAOSTAT",
                    "c": "FAOSTAT's single millet item pools pearl, finger and small millets; these cells compare "
                         "our three summed (Maharashtra's 2010-11 total row filed as small millets is in the sum)",
                    "d": "ICRISAT reports sugarcane as gur (jaggery); this cell compares its production multiplied by ten",
                    "f": "ICRISAT publishes no production for potato and onion"}
#: Row order of the main table: the groups the prose names (analysis/national_verdicts.py),
#: and the label of the group row printed above each block (single-reference crops share one).
GROUP_ORDER = ["agree_both", "icrisat_not_fao", "fao_not_icrisat", "disagree_both",
               "icrisat_only_agree", "icrisat_only_disagree", "fao_only_agree", "fao_only_disagree",
               "untestable"]
GROUP_LABEL = {"agree_both": "Agree with both", "icrisat_not_fao": "Agree with ICRISAT, not FAOSTAT",
               "fao_not_icrisat": "Agree with FAOSTAT, not ICRISAT", "disagree_both": "Agree with neither",
               "icrisat_only_agree": "ICRISAT only", "icrisat_only_disagree": "ICRISAT only",
               "fao_only_agree": "FAOSTAT only", "fao_only_disagree": "FAOSTAT only", "untestable": "Not testable"}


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


def _drop_excluded(d: pd.DataFrame, exclude: set[int]) -> pd.DataFrame:
    """Remove the differences whose either endpoint is an excluded agricultural year.
    ``d`` is indexed by the later year of each change."""
    if not exclude:
        return d
    bad = [y for y in d.index if y in exclude or (y - 1) in exclude]
    return d.drop(index=bad)


def delta_r(mine: pd.Series, ref: pd.Series, offset: int, lo: int, hi: int,
            floor: float = FLOOR_HA, exclude: set[int] = frozenset()) -> float:
    """Pearson r between year-to-year changes of log(ours) and log(reference).

    Consecutive shared years only, at the given join. Immune to a constant
    offset and to a shared trend, which level correlation is not; falls when
    the two records are joined a year apart.
    """
    shifted = ref.copy()
    shifted.index = shifted.index - offset
    joined = pd.DataFrame({"m": mine, "r": shifted}).dropna()
    joined = joined[(joined.index >= lo) & (joined.index <= hi)
                    & (joined["m"] > floor) & (joined["r"] > floor)].sort_index()
    if len(joined) < 5:
        return np.nan
    consecutive = pd.Series(joined.index, index=joined.index).diff().eq(1)
    d = _drop_excluded(np.log(joined).diff()[consecutive.values].dropna(), set(exclude))
    if len(d) < 4 or d["m"].std() == 0 or d["r"].std() == 0:
        return np.nan
    return round(float(d["m"].corr(d["r"])), 2)


def shifted_reference(ref: pd.Series, offset: int, shift_from: int) -> pd.Series:
    """The reference re-keyed to OUR years at the rule's join, with FAOSTAT's label taken
    one year later from ``shift_from`` on: value at our year y is ref[y + offset (+1)]."""
    out = pd.Series(ref.values, index=ref.index - offset, dtype=float)
    shifted = pd.Series(ref.values, index=ref.index - offset - 1, dtype=float)
    return pd.concat([out[out.index < shift_from], shifted[shifted.index >= shift_from]]).sort_index()


def delta_r_with_shift(mine: pd.Series, ref: pd.Series, offset: int, lo: int, hi: int,
                       shift_from: int, rng: np.random.Generator, floor: float = FLOOR_HA,
                       exclude: set[int] = frozenset()) -> dict:
    """delta-r at the rule's join (face value), delta-r with the label shift applied from
    ``shift_from``, and whether the shift helps: a paired bootstrap over the differenced
    years of (r_shift - r_face), significant when its 95% interval excludes zero."""
    empty = {"face": np.nan, "shifted": np.nan, "gain_ci_lo": np.nan, "significant": False}
    face = pd.Series(ref.values, index=ref.index - offset, dtype=float)
    shift = shifted_reference(ref, offset, shift_from)
    j = pd.DataFrame({"m": mine, "f": face, "s": shift}).dropna()
    j = j[(j.index >= lo) & (j.index <= hi) & (j["m"] > floor) & (j["f"] > floor) & (j["s"] > floor)].sort_index()
    if len(j) < 5:
        return empty
    consecutive = pd.Series(j.index, index=j.index).diff().eq(1)
    d = _drop_excluded(np.log(j).diff()[consecutive.values].dropna(), set(exclude))
    if len(d) < 4:
        return empty
    corr = lambda a, b: float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else np.nan
    r_face, r_shift = corr(d["m"].values, d["f"].values), corr(d["m"].values, d["s"].values)
    gains = []
    for draw in rng.integers(0, len(d), size=(BOOT_N, len(d))):
        a, f, sh = d["m"].values[draw], d["f"].values[draw], d["s"].values[draw]
        if a.std() == 0 or f.std() == 0 or sh.std() == 0:
            continue
        gains.append(corr(a, sh) - corr(a, f))
    lo_ci = float(np.percentile(gains, 2.5)) if gains else np.nan
    return {"face": round(r_face, 2), "shifted": round(r_shift, 2), "gain_ci_lo": round(lo_ci, 2),
            "significant": bool(np.isfinite(lo_ci) and lo_ci > 0)}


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


def _isnan(v) -> bool:
    return v is None or (isinstance(v, float) and np.isnan(v))


def agreement_bin(v, kind: str) -> str | None:
    """'cvAgree' / 'cvPartial' / 'cvDisagree' for a value of the given kind, None for missing."""
    if _isnan(v):
        return None
    if kind == "offset":
        a, b = BINS_OFFSET
        return "cvAgree" if abs(v) <= a else ("cvPartial" if abs(v) <= b else "cvDisagree")
    a, b = BINS_DELTA_R if kind == "delta_r" else BINS_R2
    return "cvAgree" if v >= a else ("cvPartial" if v >= b else "cvDisagree")


def fmt_offset(v, percent: str = "\\%") -> str:
    """A median offset as a whole percentage: '+3%', '-20%', and a clean '0%' when it rounds to zero."""
    if _isnan(v):
        return "--"
    n = int(round(v))
    return f"0{percent}" if n == 0 else f"{n:+d}{percent}"


def cell(v, kind: str, marker: str | None = None, starred: bool = False, note: str | None = None,
         missing_note: str | None = None) -> str:
    """One coloured table cell, one number. A convention marker suppresses the colour; an
    asterisk marks a FAOSTAT correlation that the label shift raises significantly (the
    raised values are macros for the caption); a note letter keeps the colour; a
    missing_note letter goes on the dash of a cell that has no series."""
    txt = fmt_offset(v) if kind == "offset" else ("--" if _isnan(v) else f"{v:.2f}")
    if _isnan(v):
        return txt + (f"$^{{{missing_note}}}$" if missing_note else "")
    colour = None if marker else agreement_bin(v, kind)
    if marker:
        txt += f"$^{{{marker}}}$"
    if starred:
        txt += "$^{*}$"
    if note:
        txt += f"$^{{{note}}}$"
    return f"\\cellcolor{{{colour}}}{txt}" if colour else txt


def write_national_table(table: pd.DataFrame, path: Path) -> list[dict]:
    """The main table body: crop; ICRISAT area, production, delta-r, district R^2;
    FAOSTAT area, production, delta-r. Rows in the prose's group order.
    Returns the rows drawn, for the preview."""
    lines = [
        "% Generated by analysis/year_offsets.py -- do not edit by hand.",
        "% Columns: crop; ICRISAT median offset of our national area and production",
        "% (%, agricultural-year join, 1998-2017), correlation of year-to-year changes of",
        "% log area, district-level R^2 of area; FAOSTAT median offset of area and",
        "% production (%, at the year FAO's rule prescribes, 1998-2022) and the same",
        "% correlation at face value over 1998-2022, starred where joining FAOSTAT one year later"
        f"% from agricultural {SHIFT_FROM_AG_YEAR} raises it significantly (paired bootstrap; the raised"
        "% values are the \\FaoShiftHelps macro). Offsets are whole percent. A group row precedes"
        "% each block; the column spec is  l rrrr|rrr  (a rule between the two references)."
        " Cell colour = agreement bin: |offset| <= "
        f"{BINS_OFFSET[0]:g} / {BINS_OFFSET[1]:g}%; delta-r >= {BINS_DELTA_R[0]} / {BINS_DELTA_R[1]}; "
        f"R^2 >= {BINS_R2[0]} / {BINS_R2[1]}.",
        "% Letters mark unit conventions (no colour): " + "; ".join(f"{k}: {v}" for k, v in CONVENTION_NOTES.items()),
        "% A crop with years excluded from its correlation (EXCLUDE_FROM_DELTA_R) gets a second,"
        f"% italic row '<name>, {AS_PUBLISHED}' with the correlations on every year.",
        "% '--' = no series, or fewer than four (five for delta-r) usable shared years.",
        "% Preamble needs \\usepackage[table]{xcolor} (or colortbl) and:",
    ] + [f"%   \\definecolor{{{name}}}{{HTML}}{{{hexv}}}" for name, hexv in COLOR_HEX.items()]
    drawn, last_label = [], None
    for _, r in table.iterrows():
        vals = [("icrisat_area_offset_pct_ag", "offset", ("ICRISAT", r["crop"], "area")),
                ("icrisat_prod_offset_pct_ag", "offset", ("ICRISAT", r["crop"], "prod")),
                ("icrisat_delta_r", "delta_r", None),
                ("icrisat_district_r2", "r2", None),
                ("fao_area_offset_pct", "offset", ("FAOSTAT", r["crop"], "area")),
                ("fao_prod_offset_pct", "offset", ("FAOSTAT", r["crop"], "prod")),
                ("fao_delta_r", "delta_r", None)]
        if all(_isnan(r[col]) for col, _, _ in vals):
            continue
        label = GROUP_LABEL.get(r["group"], r["group"] or "")
        if label and label != last_label:
            lines.append(f"\\addlinespace[2pt]\\multicolumn{{{1 + len(vals)}}}{{@{{}}l}}{{\\textit{{{tex_escape(label)}}}}} \\\\")
            drawn.append({"group_row": label})
            last_label = label
        def row_cells(values, is_starred):
            return [cell(values[col], kind, CONVENTIONS.get(key) if key else None, is_starred and col == "fao_delta_r",
                         CELL_NOTES.get(key) if key else None, NO_SERIES_NOTES.get(key) if key else None)
                    for col, kind, key in vals]

        def row_values(values):
            return [(values[col], kind, CONVENTIONS.get(key) if key else None,
                     CELL_NOTES.get(key) if key else None, NO_SERIES_NOTES.get(key) if key else None)
                    for col, kind, key in vals]

        starred = bool(r.get("fao_delta_r_shift_significant", False))
        lines.append(" & ".join([tex_escape(r["name"])] + row_cells(r, starred)) + r" \\")
        drawn.append({"name": r["name"], "group": r["group"], "starred": starred, "values": row_values(r)})
        if r["crop"] in EXCLUDE_FROM_DELTA_R:
            # The same crop with nothing excluded: the correlations on every year.
            ap = dict(r)
            ap["icrisat_delta_r"] = r["icrisat_delta_r_as_published"]
            ap["fao_delta_r"] = r["fao_delta_r_as_published"]
            ap_starred = bool(r.get("fao_delta_r_shift_significant_as_published", False))
            label = f"\\textit{{{tex_escape(r['name'])}, {AS_PUBLISHED}}}"
            lines.append(" & ".join([label] + row_cells(ap, ap_starred)) + r" \\")
            drawn.append({"name": f"{r['name']}, {AS_PUBLISHED}", "group": r["group"], "starred": ap_starred,
                          "italic": True, "values": row_values(ap)})
    path.write_text("\n".join(lines) + "\n")
    return drawn


def write_preview(drawn: list[dict], path: Path) -> None:
    """Render the main table as the manuscript will show it (colours, group rows, the rule
    between the references) to a PNG, for a visual check."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover
        return
    header = ["", "Area", "Prod.", "Year-to-\nyear r", "District\nR\u00b2", "Area", "Prod.", "Year-to-\nyear r"]
    widths = [0.34] + [0.088] * 7
    text, colours = [], []
    for row in drawn:
        if "group_row" in row:
            text.append([row["group_row"]] + [""] * 7); colours.append(["#efefef"] * 8); continue
        t, c = [row["name"]], ["white"]
        for v, kind, marker, cnote, mnote in row["values"]:
            txt = fmt_offset(v, "%") if kind == "offset" else ("--" if _isnan(v) else f"{v:.2f}")
            if _isnan(v):
                txt += mnote or ""
            else:
                txt += (marker or "") + (cnote or "")
            if kind == "delta_r" and len(t) == 7 and row.get("starred") and not _isnan(v):
                txt += "*"
            t.append(txt)
            b = None if marker else agreement_bin(v, kind)
            c.append("#" + COLOR_HEX[b] if b else "white")
        text.append(t); colours.append(c)
    fig, ax = plt.subplots(figsize=(7.4, 0.235 * len(text) + 1.2))
    ax.axis("off")
    tab = ax.table(cellText=text, colLabels=header, cellColours=colours, loc="center", cellLoc="center",
                   colWidths=widths)
    tab.auto_set_font_size(False); tab.set_fontsize(7); tab.scale(1, 1.12)
    cells = tab.get_celld()
    for (ri, ci), c in cells.items():
        c.set_linewidth(0.3)
        if ri == 0:
            c.set_height(c.get_height() * 1.9); c.set_text_props(weight="bold")
        elif text[ri - 1][1] == "":                       # a group row: label may run past its cell
            if ci == 0:
                c.set_text_props(ha="left", style="italic", weight="bold")
                c.get_text().set_clip_on(False)
        elif ci == 0:
            c.set_text_props(ha="left", style="italic" if drawn[ri - 1].get("italic") else "normal")
    fig.canvas.draw()
    bb = tab.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transAxes.inverted())
    x_rule = bb.x0 + bb.width * sum(widths[:5]) / sum(widths)
    ax.plot([x_rule, x_rule], [bb.y0, bb.y1], color="black", lw=1.2, transform=ax.transAxes, clip_on=False)
    for label, lo, hi in (("ICRISAT (1998\u20132017)", 1, 5), ("FAOSTAT (1998\u20132022)", 5, 8)):
        x = bb.x0 + bb.width * (sum(widths[:lo]) + sum(widths[lo:hi]) / 2) / sum(widths)
        ax.text(x, bb.y1 + 0.006, label, ha="center", va="bottom", transform=ax.transAxes, fontsize=7.5, weight="bold")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root")
    ap.add_argument("--stats", default=str(REPO / "out" / "02_crop_stats_merged.csv"))
    ap.add_argument("--out-dir", default=str(REPO / "out" / "cross_validation"))
    ap.add_argument("--tex", default=str(REPO / "out" / "year_offset_table.tex"),
                    help="supplementary table body: the year-alignment verdicts")
    ap.add_argument("--tex-main", default=str(REPO / "out" / "national_table.tex"),
                    help="main table body: offsets, delta-r, R^2, coloured by agreement")
    ap.add_argument("--metrics", default=str(REPO / "out" / "figures" / "fig06_icrisat" / "metrics_by_crop.csv"),
                    help="district-level metrics against ICRISAT (figures/fig06_icrisat_comparison.py)")
    ap.add_argument("--verdicts", default=str(REPO / "out" / "cross_validation" / "national_verdicts.csv"),
                    help="the prose's groups (analysis/national_verdicts.py), for row order")
    ap.add_argument("--preview", default=str(REPO / "out" / "figures" / "_national_table_preview.png"))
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
    metrics_path = Path(args.metrics)
    district_r2 = {}
    if metrics_path.exists():
        m = pd.read_csv(metrics_path)
        m = m[(m["source"] == "stable") & (m["var_type"] == "area")]
        district_r2 = dict(zip(m["crop"], m["R2"]))
    else:
        print(f"note: {metrics_path} absent; district R^2 column will be empty")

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
                "icrisat_prod_offset_pct_ag": offset_stats(
                    mine_prod, ref_prod * ICRISAT_PROD_FACTOR.get(crop, 1), 0, *ICRISAT_WINDOW)["median_pct"],
                "icrisat_delta_r": delta_r(mine_area, ref_area, 0, *ICRISAT_WINDOW,
                                           exclude=EXCLUDE_FROM_DELTA_R.get(crop, set())),
                "icrisat_district_r2": (round(float(district_r2[SOURCE_TO_SLUG[crop]]), 2)
                                        if crop in SOURCE_TO_SLUG and SOURCE_TO_SLUG[crop] in district_r2 else np.nan),
            })
        else:
            row.update({k2: np.nan for k2 in ("icrisat_n_years", "icrisat_area_offset_pct_ag",
                                              "icrisat_area_iqr_pp_ag", "icrisat_area_iqr_pp_agplus1",
                                              "icrisat_prod_offset_pct_ag", "icrisat_delta_r",
                                              "icrisat_district_r2")})
            row["icrisat_best_year_key"] = ""

        # --- The same correlations on every year, for the "as published" row.
        excluded = EXCLUDE_FROM_DELTA_R.get(crop, set())
        row["icrisat_delta_r_as_published"] = (delta_r(mine_area, ref_area, 0, *ICRISAT_WINDOW)
                                               if excluded and crop in ic_map else np.nan)
        # --- FAOSTAT: harvest-year keyed; the paired alignment test per window,
        # and the level at the offset FAO's rule prescribes.
        if crop in set(fao["crop"]):
            if crop == MILLET_FAO_CROP:
                # FAOSTAT's item pools the millets: compare the sum of ours with it.
                millets = ours[ours["Source crop"].isin(MILLETS)]
                mine_area = millets.groupby("ag")["area"].sum()
                mine_prod = millets.groupby("ag")["prod"].sum()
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
            area_lvl = offset_stats(mine_area, f_area, off, EARLY[0], ANALYSIS_END) if len(f_area) else {"median_pct": np.nan}
            if excluded:
                t = (delta_r_with_shift(mine_area, f_area, off, EARLY[0], ANALYSIS_END, SHIFT_FROM_AG_YEAR, rng)
                     if len(f_area) else {"face": np.nan, "shifted": np.nan, "significant": False})
                row.update({"fao_delta_r_as_published": t["face"], "fao_delta_r_shifted_as_published": t["shifted"],
                            "fao_delta_r_shift_significant_as_published": t["significant"]})
            row.update({
                "fao_area_offset_pct": area_lvl["median_pct"],
                # At face value over the whole record: what a user joining the two files at
                # FAO's rule experiences. The shift test says whether joining FAOSTAT one
                # year later from SHIFT_FROM_AG_YEAR raises the correlation significantly.
                **dict(zip(("fao_delta_r", "fao_delta_r_shifted", "fao_delta_r_shift_gain_ci_lo",
                            "fao_delta_r_shift_significant"),
                           (lambda t: (t["face"], t["shifted"], t["gain_ci_lo"], t["significant"]))(
                               delta_r_with_shift(mine_area, f_area, off, EARLY[0], ANALYSIS_END,
                                                  SHIFT_FROM_AG_YEAR, rng,
                                                  exclude=EXCLUDE_FROM_DELTA_R.get(crop, set())) if len(f_area)
                               else {"face": np.nan, "shifted": np.nan, "gain_ci_lo": np.nan, "significant": False}))),
                "fao_area_offset_pct_early": lvl_e["median_pct"],
                "fao_area_offset_pct_late": lvl_l["median_pct"],
                "fao_prod_offset_pct": prod_lvl["median_pct"],
                "fao_align_early": early, "fao_align_late": late,
                "fao_join_rule": join_rule(early, late),
                "fao_matches_rule": ("yes" if join_rule(early, late) == rule
                                     else ("n.d." if "n.d." in join_rule(early, late) else "no")),
            })
        else:
            row.update({"fao_area_offset_pct": np.nan, "fao_delta_r": np.nan, "fao_delta_r_shifted": np.nan,
                        "fao_delta_r_shift_gain_ci_lo": np.nan, "fao_delta_r_shift_significant": False,
                        "fao_area_offset_pct_early": np.nan, "fao_area_offset_pct_late": np.nan,
                        "fao_prod_offset_pct": np.nan, "fao_align_early": "", "fao_align_late": "",
                        "fao_join_rule": "", "fao_matches_rule": ""})
        rows.append(row)

    # FAOSTAT's single millet item against our three millets summed: the check behind
    # convention letter c (pearl millet alone sits a fifth below it).
    millet_sum = {}
    if "Bajra" in set(fao["crop"]):
        fm = fao[fao["crop"] == "Bajra"].set_index("ag")
        for measure in ("area", "prod"):
            summed = ours[ours["Source crop"].isin(MILLETS)].groupby("ag")[measure].sum()
            alone = national_by_ag(ours, "Bajra", measure)
            for label, series in (("", summed), ("_bajra_alone", alone)):
                j = pd.DataFrame({"m": series, "f": fm[measure]}).dropna()
                j = j[(j.index >= EARLY[0]) & (j.index <= ANALYSIS_END)]
                pct = 100 * (j["m"] / j["f"] - 1)
                millet_sum[measure + label] = round(float(pct.median()), 1)
    # The cane-to-gur ratio ICRISAT's sugarcane implies, year by year over the overlap.
    gur = {}
    if "Sugarcane" in ic_map:
        ours_cane = national_by_ag(ours, "Sugarcane", "prod")
        icr_gur = icr[icr["crop"] == "Sugarcane"].set_index("ag")["prod"]
        ratio = (ours_cane / icr_gur).dropna()
        ratio = ratio[(ratio.index >= ICRISAT_WINDOW[0]) & (ratio.index <= ICRISAT_WINDOW[1])]
        gur = {"factor": ICRISAT_PROD_FACTOR["Sugarcane"], "ratio_min": round(float(ratio.min()), 1),
               "ratio_max": round(float(ratio.max()), 1), "ratio_median": round(float(ratio.median()), 1)}
    table = pd.DataFrame(rows)
    # The scan behind SHIFT_FROM_AG_YEAR: per agricultural year, the share of Kharif crops
    # (rule y) whose national area sits closer to FAOSTAT's next label than to its own.
    kharif_crops = [r["crop"] for r in rows if r["fao_rule"] == "y" and r["fao_join_rule"] != ""]
    shift_scan = {}
    for y in range(2006, ANALYSIS_END):
        hits = n = 0
        for crop in kharif_crops:
            m = national_by_ag(ours, crop, "area"); fa = fao[fao["crop"] == crop].set_index("ag")["area"]
            if y in m.index and y in fa.index and (y + 1) in fa.index:
                n += 1; hits += abs(m[y] / fa[y + 1] - 1) < abs(m[y] / fa[y] - 1)
        shift_scan[str(y)] = {"share_fitting_next_label": round(hits / n, 2) if n else None, "n_crops": n}
    # Printed names, and the prose's groups for the main table's row order.
    table["name"] = [display(SOURCE_TO_SLUG[c]) if c in SOURCE_TO_SLUG else c for c in table["crop"]]
    verdicts_path = Path(args.verdicts)
    if verdicts_path.exists():
        v = pd.read_csv(verdicts_path).set_index("crop")
        table["group"] = table["crop"].map(v["group"]).fillna("")
        table["area_share_pct"] = table["crop"].map(v["area_share_pct"]).fillna(0.0)
        rank = {g: i for i, g in enumerate(GROUP_ORDER)}
        table = (table.assign(_g=table["group"].map(rank).fillna(len(rank)))
                      .sort_values(["_g", "area_share_pct"], ascending=[True, False]).drop(columns="_g"))
    else:
        print(f"note: {verdicts_path} absent (run analysis/national_verdicts.py); rows ordered by Kharif share")
        table["group"] = ""; table["area_share_pct"] = np.nan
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
    drawn = write_national_table(table, Path(args.tex_main))
    write_preview(drawn, Path(args.preview))
    print(f"main table: {args.tex_main} ({len(drawn)} rows); preview: {args.preview}")

    summary = {
        "windows": {"early": EARLY, "late": LATE, "icrisat": ICRISAT_WINDOW},
        "main_table_bins": {"offset_pct": BINS_OFFSET, "delta_r": BINS_DELTA_R, "district_r2": BINS_R2},
        "shift_from_ag_year": SHIFT_FROM_AG_YEAR,
        "kharif_shift_scan": shift_scan,
        "fao_shift_helps": {r["crop"]: {"delta_r_face": r["fao_delta_r"], "delta_r_shifted": r["fao_delta_r_shifted"],
                                         "gain_ci_lo": r["fao_delta_r_shift_gain_ci_lo"]}
                            for r in rows if r.get("fao_delta_r_shift_significant")},
        "conventions": CONVENTION_NOTES,
        "delta_r_excluded_years": {k: sorted(v) for k, v in EXCLUDE_FROM_DELTA_R.items()},
        "millet_sum_vs_faostat_pct": millet_sum,
        "sugarcane_gur": gur,
        "as_published_rows": sorted(EXCLUDE_FROM_DELTA_R),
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
