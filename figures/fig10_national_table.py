# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: stablebound-india
#     language: python
#     name: python3
# ---

# %% [markdown]
# # The national comparison table, drawn as a figure
#
# Produces `NationalComparisonTable.{png,pdf}` (`fig:national_comparison`): one row
# per crop, in the groups the text names, coloured by agreement with ICRISAT and
# FAOSTAT. Nothing here is computed: the numbers come from
# `analysis/year_offsets.py` (median offsets, the year-to-year correlation, the
# district-level $R^2$, the label-shift test) and the groups from
# `analysis/national_verdicts.py`; `make paper-stats` regenerates both. The same
# script writes a LaTeX body (`out/national_table.tex`) for a `tabular` version;
# this notebook is the version that needs no `colortbl`, and the one to edit
# when a label, a colour or a column should change.
#
# ## Sections
# 1. Setup
# 2. Parameters you may want to change
# 3. Load the numbers
# 4. Build the rows
# 5. Draw and save

# %% [markdown]
# ## 1. Setup

# %%
# %matplotlib inline
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Find the repo without depending on the working directory (see fig09 for why).
try:
    _START = Path(__file__).resolve().parent
except NameError:                                  # notebook: no __file__
    _START = Path.cwd().resolve()
REPO = next(p for p in (_START, *_START.parents)
                  if (p / "pipeline" / "_paths.py").exists())
for sub in ("pipeline", "figures", "analysis"):
    sys.path.insert(0, str(REPO / sub))
import _plot_config as pc   # noqa: E402  (applies the shared figure style on import)
import year_offsets as Y    # noqa: E402  (the definitions the table shares with the LaTeX body)

XV = REPO / "out" / "cross_validation"
YEAR_OFFSETS = XV / "year_offsets.csv"            # the metrics, one row per crop
VERDICTS = XV / "national_verdicts.csv"           # the groups and area shares
SUMMARY = XV / "year_offsets_summary.json"        # bins, conventions, the shift test
for path in (YEAR_OFFSETS, VERDICTS, SUMMARY):
    if not path.exists():
        raise SystemExit(f"{path} is missing: run `make paper-stats` first.")

OUT_DIR = REPO / "out" / "figures" / "fig10_national_table"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## Parameters you may want to change
#
# Style (font, sizes) comes from `figures/_plot_config.py`; nothing here sets
# rcParams. The definitions that must agree with the LaTeX table (bins, group
# order, convention letters, the exclusion) are imported from
# `analysis/year_offsets.py` and copied into names you can override below.

# %%
# --- The columns. key: column of year_offsets.csv; kind: 'offset' (whole percent),
#     'corr' or 'r2' (two decimals) -- decides the format and the colour bins;
#     ref: the block the column sits in. A rule is drawn between the blocks.
COLUMNS = [
    dict(key="icrisat_area_offset_pct_ag", header="Area",            kind="offset", ref="ICRISAT"),
    dict(key="icrisat_prod_offset_pct_ag", header="Prod.",           kind="offset", ref="ICRISAT"),
    dict(key="icrisat_delta_r",            header="Year-to-\nyear $r$", kind="corr", ref="ICRISAT"),
    dict(key="icrisat_district_r2",        header="District\n$R^2$", kind="r2",     ref="ICRISAT"),
    dict(key="fao_area_offset_pct",        header="Area",            kind="offset", ref="FAOSTAT"),
    dict(key="fao_prod_offset_pct",        header="Prod.",           kind="offset", ref="FAOSTAT"),
    dict(key="fao_delta_r",                header="Year-to-\nyear $r$", kind="corr", ref="FAOSTAT"),
]
BLOCK_TITLE = {"ICRISAT": "ICRISAT (1998–2017)", "FAOSTAT": "FAOSTAT (1998–2022)"}   # EDIT
STAR_COLUMN = "fao_delta_r"          # the column that carries the label-shift asterisk
EXCLUSION_COLUMNS = {"icrisat_delta_r", "fao_delta_r"}   # the columns the exclusion letter applies to

# --- Rows: the groups in order, and the label printed above each block.
GROUP_ORDER = list(Y.GROUP_ORDER)                                     # EDIT
GROUP_LABEL = dict(Y.GROUP_LABEL)                                     # EDIT: the printed labels
CROP_NAMES = {}                                                       # EDIT: {'Rice': 'Paddy'} overrides the printed name

# --- Agreement bins and colours. BINS = None reads the bins the LaTeX table uses
#     (year_offsets_summary.json); set a dict to experiment, e.g.
#     {'offset': (5, 15), 'corr': (0.8, 0.5), 'r2': (0.9, 0.7)}.
BINS = None                                                           # EDIT
COLORS = {"agree": "#" + Y.COLOR_HEX["cvAgree"], "partial": "#" + Y.COLOR_HEX["cvPartial"],
          "disagree": "#" + Y.COLOR_HEX["cvDisagree"], "group": "#EFEFEF", "none": "white"}   # EDIT

# --- Marks. Convention letters: no colour. Exclusion letter: colour kept. The
#     asterisk marks a FAOSTAT correlation the 2017 label shift raises significantly.
CONVENTIONS = dict(Y.CONVENTIONS)                                     # (reference, crop, 'area'|'prod') -> letter, no colour
CELL_NOTES = dict(Y.CELL_NOTES)                                       # the same, colour kept (the summed millets)
EXCLUDED = dict(Y.EXCLUDE_FROM_DELTA_R)                               # crop -> years dropped from the correlation
EXCLUSION_LETTER = Y.EXCLUSION_NOTE[0]
DASH = "–"                                                       # no series, or too few shared years
MINUS = "−"                                                      # a typographic minus in the cells

# --- Layout. The figure is placed at full text width (17 cm) in the manuscript.
FIG_WIDTH = pc.W_FULL
ROW_H_CM = 0.42                 # height of a crop row                                    # EDIT
HEADER_H_CM = 0.80              # the two-line column headings                             # EDIT
GROUP_H_CM = 0.36               # a group row                                              # EDIT
TITLE_H_CM = 0.45               # the block titles above the headings                      # EDIT
CROP_COL_FRAC = 0.28            # share of the width for the crop column                   # EDIT
FONT = pc.TICK_SIZE             # 7 pt in the cells and headings
EDGE = "0.7"                    # cell border colour
# --- Lines: the one drawn line, the rule between the two reference blocks.
LINES = {
    "divider": pc.Line(None, color="black", lw=1.0),                 # show=False removes the rule
}
pc.lines_table(LINES)

# %% [markdown]
# ## 3. Load the numbers

# %%
yo = pd.read_csv(YEAR_OFFSETS)
verdicts = pd.read_csv(VERDICTS).set_index("crop")
summary = json.loads(SUMMARY.read_text())
bins = BINS or {"offset": tuple(summary["main_table_bins"]["offset_pct"]),
                "corr": tuple(summary["main_table_bins"]["delta_r"]),
                "r2": tuple(summary["main_table_bins"]["district_r2"])}
starred = set(summary.get("fao_shift_helps", {}))
yo["group"] = yo["crop"].map(verdicts["group"]).fillna("")
yo["area_share_pct"] = yo["crop"].map(verdicts["area_share_pct"]).fillna(0.0)
yo["name"] = [CROP_NAMES.get(c, n) for c, n in zip(yo["crop"], yo["name"])]
rank = {g: i for i, g in enumerate(GROUP_ORDER)}
yo = (yo.assign(_g=yo["group"].map(rank).fillna(len(rank)))
        .sort_values(["_g", "area_share_pct"], ascending=[True, False]).drop(columns="_g"))
print(f"{len(yo)} crops; bins {bins}; starred {sorted(starred)}; excluded {EXCLUDED}")

# %% [markdown]
# ## 4. Build the rows
#
# One list of cell texts and one of cell colours, a group row before each block.
# The rows are also written to `fig10_national_table_rows.csv` so the figure can
# be checked against the LaTeX body without reading either.

# %%
def isnan(v):
    return v is None or (isinstance(v, float) and np.isnan(v))


def agreement(v, kind):
    """'agree' / 'partial' / 'disagree', or None for a missing value."""
    if isnan(v):
        return None
    a, b = bins[kind]
    if kind == "offset":
        return "agree" if abs(v) <= a else ("partial" if abs(v) <= b else "disagree")
    return "agree" if v >= a else ("partial" if v >= b else "disagree")


def fmt(v, kind):
    if isnan(v):
        return DASH
    if kind == "offset":
        n = int(round(v))
        return "0%" if n == 0 else (f"+{n}%" if n > 0 else f"{MINUS}{-n}%")
    return f"{v:.2f}".replace("-", MINUS)


text, colours, last_label = [], [], None
records = []
for _, r in yo.iterrows():
    if all(isnan(r[c["key"]]) for c in COLUMNS):
        continue                                             # nothing to compare (gram)
    label = GROUP_LABEL.get(r["group"], r["group"])
    if label and label != last_label:
        text.append([label] + [""] * len(COLUMNS)); colours.append([COLORS["group"]] * (len(COLUMNS) + 1))
        last_label = label
    row, cc, rec = [r["name"]], [COLORS["none"]], {"crop": r["crop"], "name": r["name"], "group": label}
    for c in COLUMNS:
        v = r[c["key"]]
        s = fmt(v, c["kind"])
        measure = "prod" if "prod" in c["key"] else "area"
        conv = CONVENTIONS.get((c["ref"], r["crop"], measure)) if c["kind"] == "offset" else None
        cnote = CELL_NOTES.get((c["ref"], r["crop"], measure)) if c["kind"] == "offset" else None
        if conv and not isnan(v):
            s += f"$^{{{conv}}}$"
        if cnote and not isnan(v):
            s += f"$^{{{cnote}}}$"
        if c["key"] == STAR_COLUMN and r["crop"] in starred and not isnan(v):
            s += "$^{*}$"
        if c["key"] in EXCLUSION_COLUMNS and r["crop"] in EXCLUDED and not isnan(v):
            s += f"$^{{{EXCLUSION_LETTER}}}$"
        bin_ = None if conv else agreement(v, c["kind"])
        row.append(s); cc.append(COLORS[bin_] if bin_ else COLORS["none"])
        rec[c["key"]] = s
    text.append(row); colours.append(cc); records.append(rec)
pd.DataFrame(records).to_csv(OUT_DIR / "fig10_national_table_rows.csv", index=False)
print(f"{sum(1 for t in text if t[1] != '')} crop rows, {sum(1 for t in text if t[1] == '')} group rows")

# %% [markdown]
# ## 5. Draw and save
#
# Reads the layout knobs and `LINES`. The table fills the figure's width exactly,
# so the PNG is at the width the manuscript places it (tests/test_figure_dims.py).

# %%
n_group = sum(1 for t in text if t[1] == "")
n_crop = len(text) - n_group
CM = 1 / 2.54
table_h = (HEADER_H_CM + n_group * GROUP_H_CM + n_crop * ROW_H_CM) * CM
fig_h = table_h + TITLE_H_CM * CM
fig = plt.figure(figsize=(FIG_WIDTH, fig_h))
ax = fig.add_axes([0, 0, 1, table_h / fig_h])
ax.axis("off")

n_col = len(COLUMNS)
widths = [CROP_COL_FRAC] + [(1 - CROP_COL_FRAC) / n_col] * n_col
header = [""] + [c["header"] for c in COLUMNS]
tab = ax.table(cellText=text, colLabels=header, cellColours=colours, colWidths=widths,
               loc="upper center", cellLoc="center")
tab.auto_set_font_size(False)
tab.set_fontsize(FONT)
h_header, h_group, h_row = (HEADER_H_CM * CM / table_h, GROUP_H_CM * CM / table_h, ROW_H_CM * CM / table_h)
for (ri, ci), cell in tab.get_celld().items():
    cell.set_edgecolor(EDGE); cell.set_linewidth(0.4)
    if ri == 0:
        cell.set_height(h_header); cell.set_text_props(weight="bold")
    elif text[ri - 1][1] == "":                              # a group row
        cell.set_height(h_group)
        if ci == 0:
            cell.set_text_props(ha="left", style="italic", weight="bold")
            cell.get_text().set_clip_on(False)
            cell.PAD = 0.02
    else:
        cell.set_height(h_row)
        if ci == 0:
            cell.set_text_props(ha="left"); cell.PAD = 0.02

# The rule between the two reference blocks, and the block titles above the headings.
n_first = sum(1 for c in COLUMNS if c["ref"] == COLUMNS[0]["ref"])
x_rule = sum(widths[:1 + n_first])
fig.canvas.draw()                                                # lay the table out, then measure it
bb = tab.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transAxes.inverted())
LINES["divider"].plot(ax, [x_rule, x_rule], [bb.y0, bb.y1], transform=ax.transAxes, clip_on=False,
                      solid_capstyle="butt")
for ref in dict.fromkeys(c["ref"] for c in COLUMNS):
    idx = [i for i, c in enumerate(COLUMNS) if c["ref"] == ref]
    x = sum(widths[:1 + idx[0]]) + sum(widths[1 + idx[0]:2 + idx[-1]]) / 2
    ax.text(x, 1.02, BLOCK_TITLE.get(ref, ref), ha="center", va="bottom", transform=ax.transAxes,
            fontsize=pc.FONT_SIZE, fontweight="bold")

pc.save_figure(fig, "fig10_national_table", fig_dir=OUT_DIR, lines=LINES)   # + the paper copy NationalComparisonTable.*
plt.show()
