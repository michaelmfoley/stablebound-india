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
# **What this makes.** `NationalComparisonTable.png` and `.pdf`, the table of the
# section *National, ICRISAT, and FAOSTAT Comparison*: one row per crop, sorted
# into the groups the text names ("Agree with both", "ICRISAT only", ...), and
# every cell coloured by how well our national total agrees with the reference.
#
# **Where the numbers come from.** Nothing is computed here. Three files under
# `out/cross_validation/`, all written by `make paper-stats`, carry everything:
#
# | file | written by | what this notebook takes from it |
# |---|---|---|
# | `year_offsets.csv` | `analysis/year_offsets.py` | one row per crop: the median offsets, the year-to-year correlations, the district $R^2$, the label-shift test |
# | `national_verdicts.csv` | `analysis/national_verdicts.py` | which group each crop belongs to, and its share of planted area (the row order) |
# | `year_offsets_summary.json` | `analysis/year_offsets.py` | the agreement bins, and which crops the label shift helps (the asterisks) |
#
# The same script also writes a LaTeX `tabular` body (`out/national_table.tex`)
# with the same numbers, bins and letters, for the version of the table that is
# typeset rather than drawn. The two cannot disagree because they read the same
# files; if you change a *definition* (a bin, a convention letter), change it in
# `analysis/year_offsets.py` so both versions move together.
#
# **What to edit here.** Anything about how the table *looks*: column headings,
# the block titles, group labels, a crop's printed name, the colours, row
# heights, the font. All of it is in the "Parameters you may want to change"
# cell. Run the notebook (or `make notebooks`) afterwards; the PNG and PDF land
# in `out/figures/` and, through `_plot_config.PAPER_FIGURES`, under the
# manuscript's file name.
#
# **How to read a cell.** An offset is the median over the shared years of
# (ours − reference) / reference, to the nearest percent, negative when our total
# is below the reference. *Year-to-year r* is the correlation between the
# year-to-year changes of log area in the two records: near 1 they rise and fall
# together whatever their levels. *District R²* is the fit of our district-level
# area to ICRISAT's. Colour is the agreement bin. Superscript letters are
# explained in the caption: a and b are unit conventions (no colour); c says the
# FAOSTAT cells for pearl millet compare our three millets summed, and d that
# ICRISAT's sugarcane (gur) is compared multiplied by ten (colour kept); f sits
# on a dash where ICRISAT publishes no production. An asterisk marks a FAOSTAT
# correlation that rises significantly when the 2017 label shift is undone. A
# crop whose correlation leaves out a defective year (rice: Odisha 2012-13) gets
# a second, italic row, "as published", with the correlations on every year.
#
# ## Sections
# 1. Setup: find the repo, the inputs, the output folder
# 2. Parameters you may want to change
# 3. Load the three files and put the crops in group order
# 4. Turn each crop into a row of texts and colours
# 5. Draw the table, the divider and the block titles; save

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

# Find the repo without depending on the working directory: `__file__` exists
# when this runs as a script, a notebook cell has none, so fall back to the cwd
# and walk up until the pipeline is found.
try:
    _START = Path(__file__).resolve().parent
except NameError:                                  # notebook: no __file__
    _START = Path.cwd().resolve()
REPO = next(p for p in (_START, *_START.parents)
                  if (p / "pipeline" / "_paths.py").exists())
for sub in ("pipeline", "figures", "analysis"):
    sys.path.insert(0, str(REPO / sub))

import _plot_config as pc   # noqa: E402  the shared figure style; importing it applies the style
import year_offsets as Y    # noqa: E402  the definitions this table shares with the LaTeX body

# The three inputs (see the table at the top) and where the figure goes.
XV = REPO / "out" / "cross_validation"
YEAR_OFFSETS = XV / "year_offsets.csv"
VERDICTS = XV / "national_verdicts.csv"
SUMMARY = XV / "year_offsets_summary.json"
for path in (YEAR_OFFSETS, VERDICTS, SUMMARY):
    if not path.exists():
        raise SystemExit(f"{path} is missing: run `make paper-stats` first.")

OUT_DIR = REPO / "out" / "figures" / "fig10_national_table"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 2. Parameters you may want to change
#
# Style (font, sizes) comes from `figures/_plot_config.py`; nothing here sets
# rcParams. Everything that must agree with the LaTeX version of the table (the
# group order, the letters, which years the correlation skips) is imported from
# `analysis/year_offsets.py` and copied into a name you can override.

# %%
# ---------------------------------------------------------------------------
# The columns, left to right. Each entry says:
#   key     the column of year_offsets.csv it shows
#   header  the heading text; "\n" breaks it over two lines
#   kind    how to format and colour it: "offset" (whole percent) or
#           "corr" / "r2" (two decimals; higher is better)
#   ref     the reference block it belongs to; a vertical rule separates blocks
# ---------------------------------------------------------------------------
COLUMNS = [
    dict(key="icrisat_area_offset_pct_ag", header="Area",               kind="offset", ref="ICRISAT"),
    dict(key="icrisat_prod_offset_pct_ag", header="Prod.",              kind="offset", ref="ICRISAT"),
    dict(key="icrisat_delta_r",            header="Year-to-\nyear $r$", kind="corr",   ref="ICRISAT"),
    dict(key="icrisat_district_r2",        header="District\n$R^2$",    kind="r2",     ref="ICRISAT"),
    dict(key="fao_area_offset_pct",        header="Area",               kind="offset", ref="FAOSTAT"),
    dict(key="fao_prod_offset_pct",        header="Prod.",              kind="offset", ref="FAOSTAT"),
    dict(key="fao_delta_r",                header="Year-to-\nyear $r$", kind="corr",   ref="FAOSTAT"),
]
# The title printed above each block of columns.
BLOCK_TITLE = {"ICRISAT": "ICRISAT (1998–2017)", "FAOSTAT": "FAOSTAT (1998–2022)"}   # EDIT

# ---------------------------------------------------------------------------
# The rows. GROUP_ORDER is the order of the blocks (the text's order);
# GROUP_LABEL the italic label printed above each block. Within a block, crops
# are ordered by their share of planted area. CROP_NAMES overrides a printed
# crop name, e.g. {"Rice": "Paddy"}; the default names come from figures/_crops.py.
# ---------------------------------------------------------------------------
GROUP_ORDER = list(Y.GROUP_ORDER)                                     # EDIT
GROUP_LABEL = dict(Y.GROUP_LABEL)                                     # EDIT
CROP_NAMES = {}                                                       # EDIT

# ---------------------------------------------------------------------------
# Colours. One per agreement bin, plus the group-row fill and "no colour".
# The bins themselves (5% / 15% for offsets, 0.8 / 0.5 for r, 0.9 / 0.7 for R^2)
# are read from year_offsets_summary.json so this figure and the LaTeX table
# cannot drift apart; to experiment, set BINS to a dict such as
#   {"offset": (5, 15), "corr": (0.8, 0.5), "r2": (0.9, 0.7)}
# and remember that the LaTeX body will not follow.
# ---------------------------------------------------------------------------
COLORS = {                                                            # EDIT
    "agree":    "#" + Y.COLOR_HEX["cvAgree"],
    "partial":  "#" + Y.COLOR_HEX["cvPartial"],
    "disagree": "#" + Y.COLOR_HEX["cvDisagree"],
    "group":    "#EFEFEF",                                            # the group rows
    "none":     "white",                                              # crop names, dashes, conventions
}
BINS = None                                                           # EDIT: None = the summary's bins

# ---------------------------------------------------------------------------
# Marks on a cell. All come from analysis/year_offsets.py so the letters mean
# the same thing in both versions of the table:
#   CONVENTIONS      (reference, crop, "area"|"prod") -> letter; the two sides measure
#                    different things, so the cell gets the letter and NO colour
#   CELL_NOTES       same shape; a stated adjustment (the summed millets, gur x10),
#                    letter and colour both kept
#   NO_SERIES_NOTES  same shape; a letter on the dash of a cell with no series
#   EXCLUDED         crop -> years left out of its year-to-year correlation; such a
#                    crop gets a second, italic row "as published" with every year in
#   the asterisk     goes on STAR_COLUMN for the crops the summary lists under
#                    fao_shift_helps (the 2017 label shift raises the correlation)
# ---------------------------------------------------------------------------
CONVENTIONS = dict(Y.CONVENTIONS)
CELL_NOTES = dict(Y.CELL_NOTES)
NO_SERIES_NOTES = dict(Y.NO_SERIES_NOTES)
EXCLUDED = dict(Y.EXCLUDE_FROM_DELTA_R)
AS_PUBLISHED = Y.AS_PUBLISHED                                         # the second row's suffix
STAR_COLUMN = "fao_delta_r"
DASH = "–"           # printed when there is no series, or too few shared years
MINUS = "−"          # a typographic minus, so "−20%" does not read as a hyphen

# ---------------------------------------------------------------------------
# Layout. The figure is placed at full text width (17 cm) in the manuscript and
# is never scaled there, so the heights below are real centimetres on the page.
# ---------------------------------------------------------------------------
FIG_WIDTH = pc.W_FULL
ROW_H_CM = 0.42                 # a crop row                                              # EDIT
GROUP_H_CM = 0.36               # a group row                                             # EDIT
HEADER_H_CM = 0.80              # the two-line column headings                            # EDIT
TITLE_H_CM = 0.45               # the strip above the headings that holds the block titles # EDIT
CROP_COL_FRAC = 0.28            # share of the width given to the crop-name column        # EDIT
FONT = pc.TICK_SIZE             # 7 pt in cells and headings
EDGE = "0.7"                    # cell border grey
CELL_PAD = 0.02                 # inset of left-aligned text from the cell edge

# The one drawn line: the rule between the two reference blocks.
LINES = {
    "divider": pc.Line(None, color="black", lw=1.0),                 # show=False removes it
}
pc.lines_table(LINES)

# %% [markdown]
# ## 3. Load the three files and put the crops in group order

# %%
metrics = pd.read_csv(YEAR_OFFSETS)
verdicts = pd.read_csv(VERDICTS).set_index("crop")
summary = json.loads(SUMMARY.read_text())

# The agreement bins: (agree, partial) boundaries, beyond which is "disagree".
bins = BINS or {
    "offset": tuple(summary["main_table_bins"]["offset_pct"]),
    "corr":   tuple(summary["main_table_bins"]["delta_r"]),
    "r2":     tuple(summary["main_table_bins"]["district_r2"]),
}
# The crops whose FAOSTAT correlation the label shift raises significantly.
starred = set(summary.get("fao_shift_helps", {}))

# Attach each crop's group and area share, apply any name overrides, and sort:
# blocks in GROUP_ORDER, then the largest crops first within a block.
metrics["group"] = metrics["crop"].map(verdicts["group"]).fillna("")
metrics["area_share_pct"] = metrics["crop"].map(verdicts["area_share_pct"]).fillna(0.0)
metrics["name"] = [CROP_NAMES.get(crop, name) for crop, name in zip(metrics["crop"], metrics["name"])]
group_rank = {group: i for i, group in enumerate(GROUP_ORDER)}
metrics = (metrics
           .assign(_rank=metrics["group"].map(group_rank).fillna(len(group_rank)))
           .sort_values(["_rank", "area_share_pct"], ascending=[True, False])
           .drop(columns="_rank"))

print(f"{len(metrics)} crops; bins {bins}; starred {sorted(starred)}; excluded {EXCLUDED}")

# %% [markdown]
# ## 4. Turn each crop into a row of texts and colours
#
# A row is a list of cell texts (the crop name, then one per column) and a
# matching list of cell colours. A group row is a label followed by empty cells.
# The rows are also written to `fig10_national_table_rows.csv`, so the figure
# can be checked against the LaTeX body without reading either.

# %%
def is_missing(value):
    """True for a NaN or None cell (no series, or too few shared years)."""
    return value is None or (isinstance(value, float) and np.isnan(value))


def agreement(value, kind):
    """The bin a value falls in: 'agree', 'partial' or 'disagree'; None if missing.

    Offsets are judged by their size in either direction; correlations and R^2
    by their value, higher being better.
    """
    if is_missing(value):
        return None
    agree_edge, partial_edge = bins[kind]
    if kind == "offset":
        size = abs(value)
        return "agree" if size <= agree_edge else ("partial" if size <= partial_edge else "disagree")
    return "agree" if value >= agree_edge else ("partial" if value >= partial_edge else "disagree")


def number_text(value, kind):
    """The number as printed: '+3%', '−20%', a clean '0%', or '0.75'; a dash if missing."""
    if is_missing(value):
        return DASH
    if kind == "offset":
        whole = int(round(value))
        if whole == 0:
            return "0%"
        return f"+{whole}%" if whole > 0 else f"{MINUS}{-whole}%"
    return f"{value:.2f}".replace("-", MINUS)


def marks(crop, column, is_starred):
    """The superscript letters and asterisk a cell carries, and whether it keeps its colour.

    Returns (suffix, coloured, missing_suffix). A unit-convention letter removes
    the colour; a note letter and the asterisk do not; missing_suffix is the
    letter printed on the dash when the cell has no series.
    """
    measure = "prod" if "prod" in column["key"] else "area"
    where = (column["ref"], crop, measure)
    suffix, coloured = "", True
    if column["kind"] == "offset":
        if where in CONVENTIONS:
            suffix += f"$^{{{CONVENTIONS[where]}}}$"
            coloured = False
        if where in CELL_NOTES:
            suffix += f"$^{{{CELL_NOTES[where]}}}$"
    if column["key"] == STAR_COLUMN and is_starred:
        suffix += "$^{*}$"
    missing_suffix = f"$^{{{NO_SERIES_NOTES[where]}}}$" if where in NO_SERIES_NOTES else ""
    return suffix, coloured, missing_suffix


def crop_row(record, name, is_starred):
    """One row of the table: (texts, colours, csv_record) for the values in ``record``."""
    texts, colours = [name], [COLORS["none"]]
    csv_record = {"crop": record["crop"], "name": name}
    for column in COLUMNS:
        value = record[column["key"]]
        text = number_text(value, column["kind"])
        suffix, coloured, missing_suffix = marks(record["crop"], column, is_starred)
        text += missing_suffix if is_missing(value) else suffix
        bin_name = agreement(value, column["kind"]) if coloured else None
        texts.append(text)
        colours.append(COLORS[bin_name] if bin_name else COLORS["none"])
        csv_record[column["key"]] = text
    return texts, colours, csv_record


def as_published(record):
    """The record with the correlations on every year, for the second row of a crop
    that leaves defective years out (rice: Odisha 2012-13)."""
    copy = dict(record)
    copy["icrisat_delta_r"] = record["icrisat_delta_r_as_published"]
    copy["fao_delta_r"] = record["fao_delta_r_as_published"]
    return copy


def group_row(label):
    """A group row: the label in the first cell, the rest empty and grey."""
    return [label] + [""] * len(COLUMNS), [COLORS["group"]] * (len(COLUMNS) + 1)


def is_group_row(texts):
    """Group rows are the only rows whose second cell is empty."""
    return texts[1] == ""


cell_texts, cell_colours, italic_rows, csv_records = [], [], set(), []
current_label = None


def add_row(texts, colours, csv_record=None, label=None, italic=False):
    if italic:
        italic_rows.add(len(cell_texts))
    cell_texts.append(texts); cell_colours.append(colours)
    if csv_record is not None:
        csv_records.append({"crop": csv_record["crop"], "name": csv_record["name"], "group": label,
                            **{key: text for key, text in csv_record.items() if key not in ("crop", "name")}})


for _, record in metrics.iterrows():
    if all(is_missing(record[column["key"]]) for column in COLUMNS):
        continue                                   # nothing to compare (gram: one shared year)
    label = GROUP_LABEL.get(record["group"], record["group"])
    if label and label != current_label:           # first crop of a block: its group row
        add_row(*group_row(label))
        current_label = label
    starred_here = record["crop"] in starred
    add_row(*crop_row(record, record["name"], starred_here), label=label)
    if record["crop"] in EXCLUDED:                 # the same crop with nothing left out
        second = as_published(record)
        add_row(*crop_row(second, f"{record['name']}, {AS_PUBLISHED}",
                          bool(record.get("fao_delta_r_shift_significant_as_published", False))),
                label=label, italic=True)

pd.DataFrame(csv_records).to_csv(OUT_DIR / "fig10_national_table_rows.csv", index=False)
n_group_rows = sum(1 for t in cell_texts if is_group_row(t))
print(f"{len(cell_texts) - n_group_rows} crop rows, {n_group_rows} group rows")

# %% [markdown]
# ## 5. Draw the table, the divider and the block titles; save
#
# The table fills the figure's width exactly, so the PNG is at the width the
# manuscript places it at (`tests/test_figure_dims.py` checks this). Heights are
# set per row from the centimetre knobs above; the axes leaves a strip at the
# top for the block titles.

# %%
CM = 1 / 2.54
n_crop_rows = len(cell_texts) - n_group_rows
table_height = (HEADER_H_CM + n_group_rows * GROUP_H_CM + n_crop_rows * ROW_H_CM) * CM
figure_height = table_height + TITLE_H_CM * CM

fig = plt.figure(figsize=(FIG_WIDTH, figure_height))
ax = fig.add_axes([0, 0, 1, table_height / figure_height])   # the table's box; the titles sit above it
ax.axis("off")

# Column widths as fractions of the axes: the crop column, then equal shares.
n_columns = len(COLUMNS)
widths = [CROP_COL_FRAC] + [(1 - CROP_COL_FRAC) / n_columns] * n_columns
headings = [""] + [column["header"] for column in COLUMNS]

table = ax.table(cellText=cell_texts, colLabels=headings, cellColours=cell_colours,
                 colWidths=widths, loc="upper center", cellLoc="center")
table.auto_set_font_size(False)
table.set_fontsize(FONT)

# Row heights as fractions of the axes, and the per-row typography.
height_of = {"header": HEADER_H_CM * CM / table_height,
             "group":  GROUP_H_CM * CM / table_height,
             "crop":   ROW_H_CM * CM / table_height}
for (row, col), cell in table.get_celld().items():
    cell.set_edgecolor(EDGE)
    cell.set_linewidth(0.4)
    if row == 0:                                          # the headings
        cell.set_height(height_of["header"])
        cell.set_text_props(weight="bold")
    elif is_group_row(cell_texts[row - 1]):               # a group row
        cell.set_height(height_of["group"])
        if col == 0:
            cell.set_text_props(ha="left", style="italic", weight="bold")
            cell.get_text().set_clip_on(False)            # the label may run past its cell
            cell.PAD = CELL_PAD
    else:                                                 # a crop row
        cell.set_height(height_of["crop"])
        if col == 0:
            cell.set_text_props(ha="left", style="italic" if (row - 1) in italic_rows else "normal")
            cell.PAD = CELL_PAD

# The vertical rule between the two reference blocks: at the right edge of the
# first block's last column, spanning exactly the drawn table (measure it after
# a draw, since the table's height is the sum of the row heights above).
n_first_block = sum(1 for column in COLUMNS if column["ref"] == COLUMNS[0]["ref"])
x_rule = sum(widths[:1 + n_first_block])
fig.canvas.draw()
table_box = table.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transAxes.inverted())
LINES["divider"].plot(ax, [x_rule, x_rule], [table_box.y0, table_box.y1],
                      transform=ax.transAxes, clip_on=False, solid_capstyle="butt")

# The block titles, centred over their columns, just above the headings.
for ref in dict.fromkeys(column["ref"] for column in COLUMNS):
    members = [i for i, column in enumerate(COLUMNS) if column["ref"] == ref]
    left = sum(widths[:1 + members[0]])
    span = sum(widths[1 + members[0]:2 + members[-1]])
    ax.text(left + span / 2, 1.02, BLOCK_TITLE.get(ref, ref), ha="center", va="bottom",
            transform=ax.transAxes, fontsize=pc.FONT_SIZE, fontweight="bold")

pc.save_figure(fig, "fig10_national_table", fig_dir=OUT_DIR, lines=LINES)   # + the manuscript copy
plt.show()
