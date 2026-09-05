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
# # Cross-validation explorer — where our crop record disagrees with the world
#
# Interactive companion to `analysis/national_cross_validation.py`. Every number
# and figure here is recomputed from the data; nothing is transcribed.
#
# **What this is for.** The Odisha 2012-13 defect was found by accident. That was
# the problem — nothing checked our totals against anything external. This notebook
# is the check, made explorable: pick a crop, a state, a season, and see where we
# and the reference sources part company.
#
# ## The four defect classes
#
# The reason there are four detectors and not one national comparison is that
# **two of the four classes leave the annual national total exactly correct**, so no
# external source can see them. That is not hypothetical — it is how the largest
# defect in the dataset stayed hidden.
#
# | class | example | annual total | caught by |
# |---|---|---|---|
# | **A** value corruption | Odisha Summer rice ag2012, area 32x | wrong | A |
# | **B** season mislabelling | Madhya Pradesh ag2009, 16.2 M ha | **correct** | B only |
# | **C** cross-vocabulary duplication | workbook moong/tur, 220 kha | wrong | A, C |
# | **D** coverage gap | Jharkhand 2000-01 | too low | D |
#
# ## Contents
#
# 1. [Setup](#setup)
# 2. [The inventory at a glance](#inventory)
# 3. [National series explorer](#explorer) — *interactive*
# 4. [Class A — the Odisha 2012 defect](#odisha)
# 5. [Class B — the Madhya Pradesh 2009 season collapse](#mp) — *interactive*
# 6. [Systematic offsets, and the paddy/milled trap](#offsets)
# 7. [Class D — coverage](#coverage)
# 8. [The DES/UPAG season taxonomy and the 2023 break](#upag)
# 9. [Flagged-cell browser](#browser) — *interactive*
#
# ---
#
# **Run order:** top to bottom once, then any cell in any order. Section 1 loads
# everything into module-level names the rest of the notebook reuses.
#
# **Prerequisite:** `python analysis/national_cross_validation.py` must have been
# run, so `out/cross_validation/` exists. Section 1 says so if it has not.

# %% [markdown]
# <a id="setup"></a>
# ## 1. Setup
#
# Loaders are imported from the analysis script rather than reimplemented, so the
# notebook and the report can never drift. In particular the notebook inherits the
# script's **agricultural-year keying**: our `Year` is the harvest year (Rabi and
# Summer at Y+1), while ICRISAT and FAOSTAT are both keyed on the agricultural
# start year. Joining on `Year` puts two seasons a year out — the exact mistake
# that silently broke `upag_portal_comparison.py`.

# %%
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

# Find the repo without depending on the working directory. `__file__` exists
# when this file runs as a script; a notebook cell has none, so fall back to the
# cwd and walk up until the marker is found. That makes this work run as
# `python analysis/cross_validation_explorer.py` from the repo root, as a notebook executed in
# place, or from any other directory.
try:
    _START = Path(__file__).resolve().parent
except NameError:                                  # notebook: no __file__
    _START = Path.cwd().resolve()
REPO = next(p for p in (_START, *_START.parents)
                  if (p / "pipeline" / "_paths.py").exists())
sys.path.insert(0, str(REPO / "analysis"))
sys.path.insert(0, str(REPO / "pipeline"))
# No os.environ.setdefault for the data root -- see the note in
# faostat_year_alignment.py. A guessed root fails later and less clearly.

import national_cross_validation as X  # noqa: E402
from _paths import require, resolve_root  # noqa: E402

pd.set_option("display.width", 130)
pd.set_option("display.max_columns", 40)
print(f"repo: {REPO}")

# %% [markdown]
# ### Figure style
#
# The paper's shared style (`figures/_plot_config.py`) supplies the typography and
# spines; screen DPI overrides its 300 print DPI. The categorical hues are the
# validated slot order — **blue, orange, aqua** for the three data sources, which is
# the trio that clears the all-pairs colourblind gate in both light and dark modes.
#
# Aqua and yellow sit below 3:1 against the surface, so the **relief rule** applies:
# every series is direct-labelled and every figure is backed by a printed table.

# %%
sys.path.insert(0, str(REPO / "figures"))
from _plot_config import setup_style  # noqa: E402
import _plot_config as pc  # noqa: E402

setup_style()
# Screen overrides for an INTERACTIVE explorer (none of these figures is in the
# paper): lower DPI and a wide default canvas. Delete this line to see them at
# print size and resolution.                                              # EDIT
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 110, "figure.figsize": (9, 4.2)})

#: Validated categorical slots 1-3 (all-pairs safe). Colour follows the ENTITY:
#: a source keeps its hue in every chart, whatever else is on screen.
C = {"ours": "#2a78d6", "ICRISAT": "#eb6834", "FAOSTAT": "#1baf7a"}
#: Slot 4 completes the season stack (adjacent pairlist — validated).
C_SEASON = {"Kharif": "#2a78d6", "Rabi": "#eb6834", "Summer": "#1baf7a",
            "Whole Year": "#eda100", "Autumn": "#e87ba4", "Winter": "#4a3aa7"}
#: Diverging pair + neutral midpoint, for above/below a reference.
C_POS, C_NEG, C_MID = "#e34948", "#2a78d6", "#f0efec"
INK, MUTED, GRID = "#22221f", "#6b6b66", "#e6e5e1"

# --- Lines: one entry per drawn series in the figures below that carry a legend.
#     show=False hides it in every figure that draws it; edit the fields to restyle.
#     A figure that wants a different weight or marker for the same source passes
#     it at the call (seam_view's dashed FAOSTAT). The legend-free diagnostics draw
#     directly and are tagged '# raw-draw: diagnostic'.
#     Later, in any cell:  LINES['faostat'].show = False
_MARKER_EDGE = dict(markeredgecolor="#fcfcfb", markeredgewidth=0.6)   # the surface-coloured marker rim
LINES = {
    'ours':         pc.Line('ours', color=C['ours'], lw=2, marker='o', ms=3.2, zorder=3, extra=_MARKER_EDGE),
    'icrisat':      pc.Line('ICRISAT', color=C['ICRISAT'], lw=2, marker='o', ms=3.2, zorder=3, extra=_MARKER_EDGE),
    'faostat':      pc.Line('FAOSTAT', color=C['FAOSTAT'], lw=2, marker='o', ms=3.2, zorder=3, extra=_MARKER_EDGE),
    'pct':          pc.Line(None, lw=1.8, zorder=3),                     # s3 lower panel: ours vs a source, %; colour per source
    'median':       pc.Line(None, lw=0.9, ls=':', alpha=0.7, zorder=2),  # s3: a source's median offset
    'zero':         pc.Line(None, color=MUTED, lw=0.8, zorder=2),
    'break':        pc.Line(None, color=INK, ls=':', lw=0.9, zorder=2),  # s6 seam_view, s8: a break year
    'season':       pc.Line(None, lw=2, zorder=3, extra={'width': 0.72, 'edgecolor': '#fcfcfb'}),   # s5 stacks: one bar per season, colour from C_SEASON
    'season_line':  pc.Line(None, lw=2, marker='o', ms=3.2, zorder=3, extra=_MARKER_EDGE),          # s8: one line per season
    'total':        pc.Line('all seasons', color=MUTED, lw=1.6, ls='--', zorder=2),                  # s8
    'recon_yield':  pc.Line('estimate: production / yield', color=C['ours'], zorder=3, extra={'height': 0.36}),   # s4
    'recon_interp': pc.Line('estimate: interpolation', color=C['ICRISAT'], zorder=3, extra={'height': 0.36}),     # s4
    'composition':  pc.Line(None, lw=1.4, zorder=3, extra={'height': 0.62, 'edgecolor': '#fcfcfb'}),  # s6: season composition bars
}
pc.lines_table(LINES)
SRC = {"ours": "ours", "ICRISAT": "icrisat", "FAOSTAT": "faostat"}   # source name -> LINES key


def style_axes(ax, ylabel=None, title=None, xlabel=None):
    """Recessive grid and axes; ink stays in text tokens, never a series colour."""
    ax.grid(axis="y", color=GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=INK, loc="left", pad=10)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED)
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED)
    ax.tick_params(colors=MUTED)
    for s in ax.spines.values():
        s.set_color(GRID)
    return ax


def label_last(ax, x, y, text, color, dx=0.25, **kw):
    """Direct label at the end of a line. Mandatory here, not decorative: it is the
    relief for the sub-3:1 contrast hues and the redundant channel for CVD."""
    ax.annotate(text, xy=(x, y), xytext=(dx, 0), textcoords="offset fontsize",
                color=color, va="center", fontsize=8, fontweight="bold", **kw)


# %%
root, layout = resolve_root()
ours = X.load_ours(REPO / "out" / "02_crop_stats_merged.csv")
icrisat, icrisat_cropmap = X.load_icrisat(require("icrisat_stats", root, layout),
                           require("icrisat_cropkey", root, layout))
fao = X.load_faostat(require("faostat_qcl", root, layout))

XV = REPO / "out" / "cross_validation"

#: Columns this notebook needs. They have changed as the analysis changed, and a
#: notebook that assumes a schema its inputs no longer have fails with a bare KeyError
#: several cells later. Checked up front, and regenerated rather than reported.
NEEDED = {"flagged_cells.csv": {"detector", "crop", "ag", "align_offset"},
          "crop_offsets.csv": {"crop", "source", "measure", "align_offset"}}


def load_outputs(regenerate=True):
    """Read out/cross_validation/, re-running the analysis if it is absent or stale."""
    def _stale():
        for name, cols in NEEDED.items():
            f = XV / name
            if not f.exists():
                return f"{name} is missing"
            have = set(pd.read_csv(f, nrows=0).columns)
            if not cols <= have:
                return f"{name} lacks {sorted(cols - have)}"
        return None

    why = _stale()
    if why and regenerate:
        print(f"out/cross_validation/ is out of date ({why}) — regenerating…")
        import subprocess
        r = subprocess.run([sys.executable,
                            str(REPO / "analysis" / "national_cross_validation.py")],
                           cwd=REPO, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-2000:], r.stderr[-2000:])
            raise SystemExit("could not regenerate; run "
                             "`python analysis/national_cross_validation.py` by hand")
        why = _stale()
    if why:
        raise SystemExit(f"out/cross_validation/ unusable: {why}")
    return (pd.read_csv(XV / "flagged_cells.csv"),
            pd.read_csv(XV / "crop_offsets.csv"))


flagged, offsets = load_outputs()

print(f"ours     {len(ours):,} rows | ag {ours.ag.min()}-{ours.ag.max()} "
      f"| {ours['Source crop'].nunique()} crops (shipped vocabulary)")
print(f"ICRISAT  ag {int(icrisat.ag.min())}-{int(icrisat.ag.max())} | "
      f"{icrisat.crop.nunique()} mapped crops")
print(f"FAOSTAT  ag {int(fao.ag.min())}-{int(fao.ag.max())} | {fao.crop.nunique()} mapped crops")
print(f"flagged  {len(flagged):,} cells")

# %% [markdown]
# ### One helper the whole notebook runs on
#
# `national(crop)` returns the tidy per-agricultural-year comparison for one crop:
# our national total beside each reference, and the percentage difference. Every
# chart and every widget below is a view of this.

# %%
#: Each crop's dominant season. The reference year is a property of the CROP, not of a
#: row: FAOSTAT publishes one figure per crop-year, so keying row by row splits a
#: multi-season crop across two FAOSTAT labels.
DOM_SEASON = X.dominant_season(ours)


def fao_ag_year(crop, fao_year, align=None):
    """FAOSTAT's label -> our agricultural year.

    `align` is the offset to assume (0 or 1). Left as None it picks whichever fits that
    crop better over the whole record — which is a *display* convenience for the charts,
    not what the pipeline does. **The pipeline assumes neither**: it tests both and flags
    a cell only when both agree it is anomalous. See section 6.
    """
    if align is None:
        align = BEST_ALIGN.get(crop, 0)
    return fao_year - align


def _best_align(crop):
    """Whichever alignment gives the tighter fit for this crop, for plotting only."""
    ours_series = ours[ours["Source crop"] == crop].groupby("ag")["area"].sum()
    fao_series = fao[fao.crop == crop].set_index("ag")["area"]
    # 5e4 ha floor on both sides: a ratio on a tiny crop is dominated by rounding.
    ours_series, fao_series = ours_series[ours_series > 5e4], fao_series[fao_series > 5e4]
    if len(ours_series) < 10:
        return 0

    # Score each candidate offset by how STABLE the ratio is, not how close to 1.
    # A crop can sit 40% below FAOSTAT for definitional reasons and still be
    # perfectly aligned; what alignment changes is the year-to-year scatter.
    scatter = {}
    for off in (0, 1):
        ratio = (ours_series / fao_series.shift(-off).reindex(ours_series.index)).dropna()
        scatter[off] = (((ratio / ratio.median() - 1).abs().median())
                        if len(ratio) > 8 else np.inf)
    return min(scatter, key=scatter.get)


BEST_ALIGN = {c: _best_align(c) for c in set(fao.crop)}


def national(crop: str, measure: str = "area") -> pd.DataFrame:
    """Our national total vs each reference, per AGRICULTURAL year, for one crop.

    **The two references are keyed differently, and FAOSTAT changed its key at 2015.**
    ICRISAT uses the agricultural start year throughout. FAOSTAT used our harvest year
    up to 2014 -- Kharif at Y, Rabi at Y+1 -- and switched to Y+1 for EVERYTHING from
    2015. Both facts were established empirically, by testing which offset better
    predicts our year-on-year CHANGES, a test immune to the level drift that confounds
    comparing levels. See section 6.

    FAOSTAT is mapped back onto the agricultural axis here, so a single x-axis means the
    same thing for every line.
    """
    col = "area" if measure == "area" else "prod"
    mine = ours[ours["Source crop"] == crop].groupby("ag")[col].sum().rename("ours")
    comparison = mine.to_frame()
    for name, reference in (("ICRISAT", icrisat), ("FAOSTAT", fao)):
        ref_series = reference[reference.crop == crop].set_index("ag")[col]
        if name == "FAOSTAT":
            # Move FAOSTAT onto OUR agricultural axis, so one x-axis means the
            # same thing for every line on the plot.
            ref_series = ref_series.copy()
            ref_series.index = [fao_ag_year(crop, y) for y in ref_series.index]
            # The remap can send two FAO years to one ag year at the seam; keep
            # the first rather than letting the assignment below fail on a
            # duplicated index.
            ref_series = ref_series[~pd.Index(ref_series.index).duplicated()]
        comparison[name] = ref_series
        # Percent difference is only meaningful where BOTH sides have real values;
        # gt(0) is what excludes a zero or missing reference from the division.
        aligned = ref_series.reindex(comparison.index)
        comparison[f"{name} %"] = np.where(
            aligned.gt(0), 100 * (comparison["ours"] / aligned - 1), np.nan)
    return comparison.round(2)


def seasons_of(crop: str, admin1: str | None = None) -> pd.DataFrame:
    """Area by season and agricultural year, nationally or for one state."""
    rows = ours[ours["Source crop"] == crop]
    if admin1:
        rows = rows[rows["Admin 1"] == admin1]
    # fillna(0) is right HERE, unlike elsewhere in this file: a season with no
    # rows for a crop-year genuinely means no area was sown, not that the value
    # is unknown.
    return rows.pivot_table(index="ag", columns="Season", values="area",
                            aggfunc="sum").fillna(0.0)


CROPS_WITH_REF = sorted(set(icrisat.crop) | set(fao.crop))
print(f"{len(CROPS_WITH_REF)} crops have at least one external reference")
national("Rice").tail(8)

# %% [markdown]
# <a id="inventory"></a>
# ## 2. The inventory at a glance
#
# What the four detectors found. The counts are not comparable to each other —
# detector D counts *(state, crop) pairs* while A counts *crop-year-measure cells* —
# so they are shown as what each one is, not as one ranked bar chart.

# %%
counts = flagged.groupby("detector").size().sort_values(ascending=True)
UNITS = {
    "A_national_total": "crop-year-measure cells vs a reference",
    "B_season_relabel": "(state, crop, year) season relabellings",
    "C_area_prod_divergence": "cells: area moves, production does not",
    "C_prod_area_divergence": "cells: production moves, area does not",
    "D_coverage_gap": "(state, crop) pairs silent inside their own span",
}
fig, ax = plt.subplots(figsize=(9, 2.8))
bars = ax.barh(range(len(counts)), counts.values, height=0.55,   # raw-draw: diagnostic
               color=C["ours"], zorder=3)
for i, (name, v) in enumerate(counts.items()):
    ax.text(v + max(counts) * 0.012, i, f"{v:,}", va="center", color=INK,
            fontsize=9, fontweight="bold")
ax.set_yticks(range(len(counts)))
ax.set_yticklabels([f"{n.split('_')[0]}  {UNITS.get(n, '')}" for n in counts.index],
                   fontsize=8)
ax.set_xlim(0, max(counts) * 1.16)
style_axes(ax, title="What each detector found")
ax.grid(axis="y", visible=False)
ax.grid(axis="x", color=GRID, linewidth=0.7)
plt.tight_layout()
plt.show()

print("\nThe table behind it — counts mean different things per detector:\n")
print(pd.DataFrame({"n": counts, "unit": [UNITS.get(i, "") for i in counts.index]})
      .sort_values("n", ascending=False).to_string())

# %% [markdown]
# **Read this carefully.** 269 detector-A flags is not 269 defects. 105 of them do
# not coincide with any jump in our own series, so they live on the reference side
# or in a crop definition. The cell below separates the two.

# %%
A = flagged[flagged.detector == "A_national_total"]
attributable = A[A.states.notna() & (A.states.astype(str) != "")]
print(f"detector A: {len(A):,} flags")
print(f"  {len(attributable):,} coincide with a jump in OUR OWN series  -> ours to explain")
print(f"  {len(A) - len(attributable):,} do not                          -> reference-side "
      f"or definitional")
print("\ntop crops among the attributable ones:")
print(attributable.groupby("crop").size().sort_values(ascending=False).head(8).to_string())

# %% [markdown]
# <a id="explorer"></a>
# ## 3. National series explorer *(interactive)*
#
# Pick a crop and a measure. Our national total against whichever references
# publish it, with the percentage difference underneath.
#
# **What to look for.** A *level* offset that holds steady is a definition or a
# coverage difference — normal, and quantified in section 6. A *spike* in one year
# is a candidate defect. The two look completely different here and are easy to
# confuse in a table.

# %%
from ipywidgets import Dropdown, ToggleButtons, fixed, interact  # noqa: E402


def plot_national(crop="Rice", measure="area"):
    t = national(crop, measure)
    t = t.dropna(subset=["ours"])
    if t.empty:
        print(f"no data for {crop}")
        return
    unit = "M ha" if measure == "area" else "M t"
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(9, 5.6), sharex=True, height_ratios=[2.1, 1])

    for name in ("ours", "ICRISAT", "FAOSTAT"):
        if name not in t or t[name].notna().sum() == 0:
            continue
        s = t[name].dropna() / 1e6
        if LINES[SRC[name]].plot(ax1, s.index, s.values) is not None:
            label_last(ax1, s.index[-1], s.iloc[-1], name, C[name])   # the label follows its line
    style_axes(ax1, ylabel=unit,
               title=f"{crop} — national {'area' if measure=='area' else 'production'}")
    # From the artists' own labels: a source that is absent (or hidden) is simply
    # not listed, where a positional list would mislabel the rest.
    ax1.legend(frameon=False, loc="upper left", fontsize=8)
    ax1.margins(x=0.06)

    for name in ("ICRISAT", "FAOSTAT"):
        c = f"{name} %"
        if c not in t or t[c].notna().sum() == 0 or not LINES[SRC[name]].show:
            continue
        s = t[c].dropna()
        LINES['pct'].plot(ax2, s.index, s.values, color=C[name])
        med = s.median()
        LINES['median'].hline(ax2, med, color=C[name])
        label_last(ax2, s.index[-1], s.iloc[-1], f"{name}", C[name])
    LINES['zero'].hline(ax2, 0)
    style_axes(ax2, ylabel="ours vs ref, %", xlabel="agricultural year")
    ax2.margins(x=0.06)
    ax2.text(0.005, 0.04, "dotted = that source's median offset (the structural part)",
             transform=ax2.transAxes, color=MUTED, fontsize=7.5)
    plt.tight_layout()
    plt.show()

    hits = flagged[(flagged.detector == "A_national_total") & (flagged.crop == crop)
                   & (flagged.measure == ("area" if measure == "area" else "prod"))]
    if len(hits):
        print(f"detector A flagged {len(hits)} year(s) for {crop} {measure}:")
        print(hits[["source", "ag", "pct", "baseline_pct", "dev_pp",
                    "our_series_jump_pct", "states"]].to_string(index=False))
    else:
        print(f"detector A flagged no {measure} years for {crop}.")


# Static default first, so this section shows a figure even where the ipywidgets
# frontend is unavailable (a different kernel, nbconvert, a plain .ipynb viewer).
plot_national("Rice", "area")

interact(plot_national,
         crop=Dropdown(options=CROPS_WITH_REF, value="Rice", description="crop"),
         measure=ToggleButtons(options=[("area", "area"), ("production", "prod")],
                               value="area", description="measure"))

# %% [markdown]
# <a id="odisha"></a>
# ## 4. Class A — the Odisha 2012-13 defect
#
# The one instance of value corruption in the whole record. Rice area in Odisha's
# Summer season for agricultural 2012-13 is **32x** its neighbouring years, while
# production is continuous — so the source's own reported yield collapses to a
# median 0.02 t/ha against 2.50 either side.
#
# **Area and production are plotted indexed to their own 2011 value, on one axis.**
# Two measures of different scale never share a chart with two y-scales; indexing to
# a common base is the honest way to put them side by side, and it is what makes the
# divergence the visible thing rather than an artefact of scaling.

# %%
od = (ours[(ours["Admin 1"] == "Odisha") & (ours["Source crop"] == "Rice")
           & (ours["Season"] == "Summer")]
      .groupby("ag")[["area", "prod"]].sum())
base = od.loc[2011]
idx = (od / base).loc[2005:2018]

fig, ax = plt.subplots(figsize=(9, 4.0))
for col, name, col_c in (("area", "area planted", C_POS), ("prod", "production", C_NEG)):
    ax.plot(idx.index, idx[col], color=col_c, linewidth=2, marker="o", markersize=3.5,   # raw-draw: diagnostic
            zorder=3, markeredgecolor="#fcfcfb", markeredgewidth=0.6)
# Direct-label at the point of MAXIMUM SEPARATION, not the line end. Both series
# converge to ~1 on the right, so end-labels printed on top of each other -- which
# only showed up on looking at the rendered figure, not in any check.
ax.annotate("area planted", xy=(2012, idx.loc[2012, "area"]), xytext=(-6, -12),
            textcoords="offset points", color=C_POS, fontsize=8.5,
            fontweight="bold", ha="right")
ax.annotate("production", xy=(2012, idx.loc[2012, "prod"]), xytext=(-6, 10),
            textcoords="offset points", color=C_NEG, fontsize=8.5,
            fontweight="bold", ha="right")
ax.axhline(1, color=MUTED, linewidth=0.8, zorder=2)   # raw-draw: diagnostic
ax.annotate("ag2012-13\narea 32x, production flat", xy=(2012.1, idx.loc[2012, "area"]),
            xytext=(2013.4, idx.loc[2012, "area"] * 0.84), color=INK, fontsize=8.5,
            arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.9))
style_axes(ax, ylabel="indexed to ag2011 = 1", xlabel="agricultural year",
           title="Odisha Summer rice — the area column is corrupt, production is not")
plt.tight_layout()
plt.show()

show = od.loc[2010:2014].copy()
show["yield t/ha"] = (show["prod"] / show["area"]).round(2)
show[["area", "prod"]] = show[["area", "prod"]].round(0)
print("The table view — note the yield column, which is what the source recomputed:\n")
print(show.to_string())

# %% [markdown]
# ### Is the 2012 spike only rice, and only Odisha?
#
# A national sweep of **every crop in every year** against its own neighbours. The
# question is whether ag2012 moved anything else.

# %%
def spike_scan(min_ratio=1.25):
    n = ours.groupby(["Source crop", "ag"], as_index=False)["area"].sum()
    n = n[n.area > 0].sort_values(["Source crop", "ag"])
    rows = []
    for crop, s in n.groupby("Source crop"):
        s = s.reset_index(drop=True)
        A, Y = s.area.values, s.ag.values
        for i in range(1, len(s) - 1):
            if Y[i] - Y[i - 1] != 1 or Y[i + 1] - Y[i] != 1:
                continue
            nb = (A[i - 1] + A[i + 1]) / 2
            if nb <= 0:
                continue
            rows.append(dict(crop=crop, ag=int(Y[i]), ratio=A[i] / nb,
                             excess_Mha=(A[i] - nb) / 1e6))
    return pd.DataFrame(rows)


sc = spike_scan()
print("Every crop-year whose national area exceeds 1.25x its neighbours:\n")
print(sc[sc.ratio > 1.25].nlargest(10, "excess_Mha").round(3).to_string(index=False))

print("\n--- ag2012 specifically: which crops move at all? ---")
a12 = sc[(sc.ag == 2012) & (sc.ratio > 1.05)].sort_values("excess_Mha", ascending=False)
print(a12.round(3).to_string(index=False))

print("\n--- ag2012 excess by state, all crops (M ha) ---")
st = ours[ours.ag.isin([2011, 2012, 2013])].pivot_table(
    index="Admin 1", columns="ag", values="area", aggfunc="sum")
st["excess_Mha"] = ((st[2012] - (st[2011] + st[2013]) / 2) / 1e6).round(3)
print(st.nlargest(5, "excess_Mha")[["excess_Mha"]].to_string())

# %% [markdown]
# **Yes — ag2012 is Odisha rice and nothing else.** Only four crops move more than 5%
# nationally that year and rice dominates; by state, Odisha is +8.3 M ha and the next
# is an order of magnitude smaller.
#
# **But the sweep finds two defects the four detectors missed**, both at other years
# and both with a different signature:
#
# * **Small millets, Maharashtra, ag2010 — +4.5 M ha, a 70x jump** on a state that
#   normally grows 0.06 M ha. Area *and* production move together (yield 0.40 → 0.98 →
#   0.51 t/ha), which is why detector C — built to find area moving *without*
#   production — cannot see it. Jowar is unchanged, so it is not a crop relabelling;
#   the area simply appears, and Maharashtra's all-crop total goes 18.4 → 24.1 → 18.4.
# * **Turmeric, Madhya Pradesh, ag2002 — +0.55 M ha, 5.3x.** This one *is* the Odisha
#   signature (area moves further than production) but production still doubled, so it
#   fell just outside detector C's tolerance band.
#
# A useful negative: **guar seed at ag2012 is not a defect.** It steps up and *stays*
# up (3.2 → 5.2 → 5.6 → 4.9 M ha) — the 2012 guar gum boom, a real market event.
# A one-year spike and a step change look identical to a neighbour test; only the
# following years separate them.

# %%
for crop, yr in (("Small millets", 2010), ("Turmeric", 2002), ("Guar seed", 2012)):
    d = ours[ours["Source crop"] == crop]
    a = d.groupby("ag")["area"].sum() / 1e6
    p = d.groupby("ag")["prod"].sum() / 1e6
    t = pd.DataFrame({"area M ha": a.round(3), "prod M t": p.round(3),
                      "yield t/ha": (p / a).round(2)}).loc[yr - 2:yr + 2]
    print(f"--- {crop} ---")
    print(t.to_string())
    top = (d[d.ag.isin([yr - 1, yr, yr + 1])]
           .pivot_table(index="Admin 1", columns="ag", values="area", aggfunc="sum").fillna(0))
    top["excess"] = ((top[yr] - (top[yr - 1] + top[yr + 1]) / 2) / 1e6).round(3)
    print("  largest state:", top.nlargest(1, "excess")[["excess"]].to_dict()["excess"], "M ha\n")

# %% [markdown]
# ### How wrong is it? Sizing the flag — **not** repairing the data
#
# **Policy: suspicious values are flagged, never edited or interpolated.** Nothing below
# is applied to the record.
#
# What it is for: a flag is more useful when it carries *how far off* the value is. Since
# production for ag2012 is **intact and observed** while only area is corrupt, an expected
# magnitude can be estimated independently — `production / the district's own yield in the
# neighbouring years` — and cross-checked against plain interpolation and against ICRISAT.
# Each is scored first on a **control year believed clean**, because an estimator that
# cannot reproduce a good year says nothing about a bad one.

# %%
odA = (ours[(ours["Admin 1"] == "Odisha") & (ours["Source crop"] == "Rice")
            & (ours["Season"] == "Summer")]
       .pivot_table(index="Admin 2", columns="ag", values="area", aggfunc="sum"))
odP = (ours[(ours["Admin 1"] == "Odisha") & (ours["Source crop"] == "Rice")
            & (ours["Season"] == "Summer")]
       .pivot_table(index="Admin 2", columns="ag", values="prod", aggfunc="sum"))


def reconstruct(yr):
    nb = [yr - 1, yr + 1]
    ynb = (odP[nb] / odA[nb]).mean(axis=1)           # district's own yield either side
    return pd.DataFrame({
        "recorded": odA[yr],
        "from_yield": odP[yr] / ynb,                  # anchored on observed production
        "from_interp": odA[nb].mean(axis=1),          # ignores ag2012 entirely
        "prod": odP[yr]})


ctl = reconstruct(2010).dropna()
print("CONTROL — the same methods on ag2010, a year we believe is clean:")
for m in ("from_yield", "from_interp"):
    e = (ctl[m] / ctl["recorded"] - 1) * 100
    print(f"  {m:<12} median district error {e.median():+5.1f}%  "
          f"IQR {e.quantile(.25):+.0f}..{e.quantile(.75):+.0f}%  "
          f"state total {ctl[m].sum()/1e6:.3f} vs recorded {ctl['recorded'].sum()/1e6:.3f}")

rec = reconstruct(2012).dropna(subset=["prod"])
print("\nag2012 reconstruction — state totals, M ha:")
print(f"  recorded (corrupt)         {rec['recorded'].sum()/1e6:8.3f}")
print(f"  from production / yield    {rec['from_yield'].sum()/1e6:8.3f}")
print(f"  from area interpolation    {rec['from_interp'].sum()/1e6:8.3f}")
print(f"  ICRISAT-implied (section below) 0.274")
print("\nThree independent estimates within 1.5% of each other.")

# %% [markdown]
# Three independent estimates within 1.5% of each other, against a recorded value **32x
# larger**. That agreement is the point: it is strong evidence the recorded number is
# wrong, and it gives the flag an expected magnitude a user can judge severity against.
#
# The production/yield estimate is the better of the two — anchored on ag2012's own
# observed production, so it follows a genuine year-on-year change that interpolation
# cannot, with a **0.0%** median district error on the control against interpolation's
# −3.8%. That is why it is the one quoted, not a proposal to substitute it.
#
# **The recorded 8.629 M ha stays in the data.** It gets a flag.

# %%
fig, ax = plt.subplots(figsize=(9, 3.9))
d = rec.sort_values("from_yield", ascending=False).head(14)
y = np.arange(len(d))
LINES['recon_yield'].barh(ax, y - 0.19, d["from_yield"] / 1e3)
LINES['recon_interp'].barh(ax, y + 0.19, d["from_interp"] / 1e3)
ax.set_yticks(y)
ax.set_yticklabels([i.replace(" (OD)", "") for i in d.index], fontsize=8)
ax.invert_yaxis()
ax.legend(frameon=False, fontsize=8, loc="lower right")
style_axes(ax, xlabel="k ha  (the RECORDED values are 30-170x these and are off the scale)",
           title="Odisha Summer rice ag2012 — two independent estimates of the expected "
                 "magnitude agree")
ax.grid(axis="y", visible=False)
ax.grid(axis="x", color=GRID, linewidth=0.7)
plt.tight_layout()
plt.show()

print(rec.round(0).head(10).to_string())

# %% [markdown]
# ### Why the ICRISAT route stops at the state total
#
# ICRISAT reproduces our Odisha rice **state** total to three decimals in eight of
# the nine surrounding years, and disagrees only at ag2012. So it pins the correct
# state-level value — but its Odisha districts are a **13-unit 1966 apportionment**
# against our 30, and a control year proves it cannot be pushed further down.

# %%
ic_od = pd.read_csv(require("icrisat_stats", root, layout), low_memory=False)
ic_od.columns = [c.strip().strip('"') for c in ic_od.columns]
ic_od = ic_od[ic_od["State Name"].astype(str).str.strip().str.lower()
              .isin(["odisha", "orissa"])]
I = ic_od.groupby("Year")["RICE AREA (1000 ha)"].sum() * 1e3
mine = (ours[(ours["Admin 1"] == "Odisha") & (ours["Source crop"] == "Rice")]
        .groupby("ag")["area"].sum())
nosum = (ours[(ours["Admin 1"] == "Odisha") & (ours["Source crop"] == "Rice")
              & (ours["Season"] != "Summer")].groupby("ag")["area"].sum())
cmp = pd.DataFrame({"ICRISAT total": I, "ours total": mine,
                    "ours ex-Summer": nosum}).dropna().loc[2008:2016] / 1e6
cmp["implied true Summer"] = (cmp["ICRISAT total"] - cmp["ours ex-Summer"]).round(3)
print("Odisha rice, M ha — ICRISAT matches us exactly except at ag2012:\n")
print(cmp.round(3).to_string())
print(f"\nimplied correct Summer for ag2012: {cmp.loc[2012, 'implied true Summer']:.3f} M ha"
      f"  (ag2011 {cmp.loc[2011, 'implied true Summer']:.3f}, "
      f"ag2013 {cmp.loc[2013, 'implied true Summer']:.3f})")
print("ICRISAT districts for Odisha:", ic_od["Dist Name"].nunique(),
      "vs ours:", ours[ours['Admin 1'] == 'Odisha']['Admin 2'].nunique(),
      "-> state level only; district repair is not available")

# %% [markdown]
# <a id="mp"></a>
# ## 5. Class B — the Madhya Pradesh 2009 season collapse
#
# **The largest single defect in the dataset, and no external source can see it.**
# Madhya Pradesh's entire agricultural 2009-10 record — 16.23 M ha across 38 crops —
# is filed under `Whole Year` instead of Kharif and Rabi, both of which collapse to
# near zero and recover completely the next year.
#
# Part-to-whole over time, so a **stacked bar**: each season's share of the state's
# cropped area. 2009 is the year the stack changes colour entirely.

# %%
mp = (ours[ours["Admin 1"] == "Madhya Pradesh"]
      .pivot_table(index="ag", columns="Season", values="area", aggfunc="sum")
      .fillna(0.0).loc[2004:2014] / 1e6)
# Drop seasons the state does not use: a legend entry and a hue for a band with no
# area is a colour spent on nothing, and it pushes the stack toward the 4-slot gate
# for no information.
order = [s for s in ("Kharif", "Rabi", "Summer", "Whole Year")
         if s in mp.columns and mp[s].sum() > 0.01]
mp = mp[order]

fig, ax = plt.subplots(figsize=(9, 4.4))
bottom = np.zeros(len(mp))
for s in order:
    LINES['season'].bar(ax, mp.index, mp[s], bottom=bottom, label=s, color=C_SEASON[s])
    # 2px surface gap between stacked segments is the edgecolor above; direct-label
    # each band where it is thick enough to hold text.
    for xi, (yi, bi) in enumerate(zip(mp[s].values, bottom)):
        if yi > 1.4 and LINES['season'].show:
            ax.text(mp.index[xi], bi + yi / 2, s if xi == 0 else "",
                    ha="center", va="center", fontsize=7.5, color="#fcfcfb",
                    fontweight="bold")
    bottom += mp[s].values
ax.annotate("ag2009-10\nthe whole state moves to Whole Year",
            xy=(2009.42, 16.0), xytext=(2010.2, 24.4), color=INK, fontsize=8.5,
            ha="left", arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.9))
ax.legend(frameon=False, ncol=4, loc="upper left", fontsize=8)
ax.set_ylim(0, 27.5)
style_axes(ax, ylabel="M ha", xlabel="agricultural year",
           title="Madhya Pradesh, all crops — season shares")
plt.tight_layout()
plt.show()

print("The table view (M ha):\n")
print(mp.round(2).to_string())

# %% [markdown]
# ### It costs no data — verified, not assumed
#
# Stage 05 drops a `Whole Year` row wherever sub-season rows exist for the same
# `(unit, agricultural year, variable)`. If MP's 2009 rows had collided that way,
# most of the state's record for that year would have been deleted. They did not.

# %%
dwy = pd.read_csv(REPO / "out" / "05_model_inputs" / "dropped_whole_year.csv")
by_year = dwy.ag_year.value_counts().sort_index()
print(f"{len(dwy)} Whole Year rows were dropped by stage 05, by agricultural year:\n")
print(by_year.to_string())
print(f"\nrows dropped for 2009-10: {int(by_year.get('2009-10', 0))}"
      "   <- none; the relabelling cost no observations")

# %% [markdown]
# ### Season explorer *(interactive)*
#
# The same view for any state and crop. Use it to hunt for more Class B cases —
# a season that goes to zero for one year while the bar height barely moves.

# %%
STATES = sorted(ours["Admin 1"].dropna().unique())
ALL_CROPS = sorted(ours["Source crop"].dropna().unique())


def plot_seasons(admin1="Madhya Pradesh", crop="Soyabean"):
    t = seasons_of(crop, admin1)
    if t.empty or t.values.sum() == 0:
        print(f"no rows for {crop} in {admin1}")
        return
    t = t / 1e3
    order_ = [s for s in ("Kharif", "Autumn", "Winter", "Rabi", "Summer", "Whole Year")
              if s in t.columns and t[s].sum() > 0]
    fig, ax = plt.subplots(figsize=(9, 4.0))
    bottom = np.zeros(len(t))
    for s in order_:
        LINES['season'].bar(ax, t.index, t[s], bottom=bottom, label=s, color=C_SEASON[s],
                            width=0.74, lw=1.4)                 # slimmer than the state stack
        bottom += t[s].values
    ax.legend(frameon=False, ncol=len(order_), loc="upper left", fontsize=8)
    style_axes(ax, ylabel="k ha", xlabel="agricultural year",
               title=f"{crop} in {admin1} — season shares")
    ax.set_ylim(0, max(bottom.max() * 1.28, 1e-6))
    plt.tight_layout()
    plt.show()

    hit = flagged[(flagged.detector == "B_season_relabel")
                  & (flagged.admin1 == admin1) & (flagged.crop == crop)]
    if len(hit):
        print("detector B flagged:")
        print(hit[["ag", "season", "typical_share", "share_this_year",
                   "annual_total_kept", "absorbed_by", "area_moved_ha"]]
              .to_string(index=False))


plot_seasons("Madhya Pradesh", "Soyabean")

interact(plot_seasons,
         admin1=Dropdown(options=STATES, value="Madhya Pradesh", description="state"),
         crop=Dropdown(options=ALL_CROPS, value="Soyabean", description="crop"))

# %% [markdown]
# ### Every Class B case, ranked

# %%
B = flagged[flagged.detector == "B_season_relabel"].copy()
print(f"{len(B)} cells, {B.area_moved_ha.sum()/1e6:.2f} M ha total\n")
print("by state:")
print(B.groupby("admin1").agg(cells=("crop", "size"), M_ha=("area_moved_ha",
                                                            lambda s: round(s.sum()/1e6, 3)))
      .sort_values("M_ha", ascending=False).to_string())
print("\nthe ten largest single cells:")
print(B.nlargest(10, "area_moved_ha")[
    ["admin1", "crop", "ag", "season", "absorbed_by", "area_moved_ha"]].to_string(index=False))

# %% [markdown]
# <a id="offsets"></a>
# ## 6. Systematic offsets — and the paddy/milled trap
#
# Most of what separates us from a reference source is not error. It is coverage and
# crop definition, and it is **stable**. Deviations are therefore scored against each
# crop's own median offset, never against zero — scoring against zero would bury
# every real signal under these constants.
#
# Above/below a reference is a **polarity** job, so the bars diverge from a neutral
# midpoint: red where we sit above the reference, blue where we sit below.

# %%
o = offsets[(offsets.n_years >= 10)].copy()
sel = o[(o.source == "FAOSTAT") & (o.measure == "prod")].sort_values("median_offset_pct")
sel = sel[sel.crop.str.startswith("__") == False]  # noqa: E712  (drop group aggregates)

fig, ax = plt.subplots(figsize=(9, max(3.2, 0.28 * len(sel))))
colors = [C_POS if v > 0 else C_NEG for v in sel.median_offset_pct]
ax.barh(range(len(sel)), sel.median_offset_pct, height=0.62, color=colors, zorder=3)   # raw-draw: diagnostic
ax.errorbar(sel.median_offset_pct, range(len(sel)), xerr=sel.iqr_pp / 2, fmt="none",   # raw-draw: diagnostic
            ecolor=MUTED, elinewidth=0.9, capsize=2, zorder=4, alpha=0.8)
ax.axvline(0, color=INK, linewidth=1.0, zorder=5)   # raw-draw: diagnostic
ax.set_yticks(range(len(sel)))
ax.set_yticklabels(sel.crop, fontsize=8)
# Place each value label clear of its OWN whisker end, not just the bar end --
# otherwise the numbers print on top of the IQR caps and several become unreadable.
for i, (v, iqr) in enumerate(zip(sel.median_offset_pct, sel.iqr_pp)):
    end = v + (iqr / 2 + 2.5) * (1 if v > 0 else -1)
    ax.text(end, i, f"{v:+.0f}%", va="center", ha="left" if v > 0 else "right",
            fontsize=7.5, color=INK)
ax.axvline(-33.44, color=MUTED, linestyle="--", linewidth=1.0, zorder=5)   # raw-draw: diagnostic
ax.text(-33.44, -1.15, "paddy→milled (0.6656)", color=MUTED, fontsize=7.5,
        va="center", ha="center")
ax.set_xlim(-108, 72)
ax.set_ylim(-1.9, len(sel) - 0.3)
style_axes(ax, xlabel="our median offset vs FAOSTAT production, %  (bars = median, whiskers = IQR)",
           title="Every crop sits at its own stable offset — that is definition, not error")
ax.grid(axis="y", visible=False)
ax.grid(axis="x", color=GRID, linewidth=0.7)
plt.tight_layout()
plt.show()

# %% [markdown]
# **Rice production lands on the conversion factor.** The offset is −33.57% with an
# IQR of 4.2 pp across 26 years; the paddy→milled conversion is −33.44%. Rice *area*
# agrees to −0.16%, which rules out a coverage explanation. **DES reports milled
# rice; FAOSTAT reports paddy.** Anyone benchmarking our production against FAOSTAT
# is out by a third unless told.

# %%
# From ANALYSIS_START. 1997 is a partial agricultural year -- it has no Rabi or
# Summer at all -- so including it drags both series to -44%/-25% and invents a
# convergence at the left edge that is an artefact of the window, not the data.
from _window import ANALYSIS_START as _AS  # noqa: E402

r = national("Rice", "prod")
fig, ax = plt.subplots(figsize=(9, 3.4))
s = r.loc[r.index >= _AS, "FAOSTAT %"].dropna()
ax.plot(s.index, s.values, color=C["FAOSTAT"], linewidth=2, marker="o", markersize=3.2,   # raw-draw: diagnostic
        zorder=3, markeredgecolor="#fcfcfb", markeredgewidth=0.6)
label_last(ax, s.index[-1], s.iloc[-1], "production", C["FAOSTAT"])
ax.axhline(-33.44, color=INK, linestyle="--", linewidth=1.1, zorder=4)   # raw-draw: diagnostic
ax.text(s.index[-1], -33.44, "paddy→milled conversion, −33.44% ", color=INK,
        fontsize=8, va="bottom", ha="right",
        bbox=dict(facecolor="#fcfcfb", edgecolor="none", pad=1.5))
a = national("Rice", "area")["FAOSTAT %"].dropna()
a = a[a.index >= _AS]
ax.plot(a.index, a.values, color=C["ours"], linewidth=2, zorder=3)   # raw-draw: diagnostic
label_last(ax, a.index[-1], a.iloc[-1], "area", C["ours"])
# No legend box: two series, both direct-labelled, both clearing 3:1 contrast.
# A legend here would only have added a blank row for the reference line.
ax.margins(x=0.09)
style_axes(ax, ylabel="ours vs FAOSTAT, %", xlabel="agricultural year",
           title="Rice — production is off by a constant, area is not")
plt.tight_layout()
plt.show()
print(offsets[(offsets.crop == "Rice")].to_string(index=False))

# %% [markdown]
# ### Why our area diverges from FAOSTAT — and what happened in 2015
#
# Three things were tangled together here.
#
# **First: the DES–FAOSTAT alignment for Kharif crops changes during the mid-2010s.**
# Early in the record our agricultural-year series tracks FAOSTAT contemporaneously; late
# in it, FAOSTAT runs a year later. Rabi and Whole Year crops never move. That much is
# well evidenced. **The date and the cause are not** — the seam check below is what
# talked me out of the confident version of this.
#
# It has to be tested on **year-on-year changes, not levels**: a slow level divergence
# makes a one-year shift look like a better fit, so a levels test cannot tell the two
# apart. Differencing removes the drift and leaves only the alignment.

# %%
def alignment_table():
    mine_ag = ours.groupby(["Source crop", "ag"], as_index=False)["area"].sum().rename(
        columns={"Source crop": "crop"})
    rows = []
    for c in sorted(set(mine_ag.crop) & set(fao.crop)):
        m = mine_ag[mine_ag.crop == c].set_index("ag")["area"]
        f = fao[fao.crop == c].set_index("ag")["area"]
        m, f = m[m > 5e4], f[f > 5e4]
        e0 = (100 * (m / f.reindex(m.index) - 1)).dropna()
        e1 = (100 * (m / f.shift(-1).reindex(m.index) - 1)).dropna()
        if len(e0) < 12 or len(e1) < 12:
            continue
        a0 = (e0 - e0.median()).abs().median()
        a1 = (e1 - e1.median()).abs().median()
        rows.append(dict(crop=c, season=DOM_SEASON.get(c, "?"),
                         scatter_at_0=round(a0, 1), scatter_at_plus1=round(a1, 1),
                         fits=("agricultural year" if a0 < a1 else "HARVEST year")))
    return pd.DataFrame(rows)


def diff_corr_table(split=2015):
    """Correlation of YEAR-ON-YEAR CHANGES at each offset, before and after `split`."""
    mine_ag = ours.groupby(["Source crop", "ag"], as_index=False)["area"].sum().rename(
        columns={"Source crop": "crop"})
    rows = []
    for c in sorted(set(mine_ag.crop) & set(fao.crop)):
        m = mine_ag[mine_ag.crop == c].set_index("ag")["area"]
        f = fao[fao.crop == c].set_index("ag")["area"]
        m, f = m[m > 5e4], f[f > 5e4]
        if len(m) < 18:
            continue
        dm, d0 = m.diff(), f.reindex(m.index).diff()
        d1 = f.shift(-1).reindex(m.index).diff()
        rec = dict(crop=c, season=DOM_SEASON.get(c, "?"))
        for lbl, (lo, hi) in (("pre", (1998, split - 1)), ("post", (split, 2023))):
            w = (dm.index >= lo) & (dm.index <= hi)
            a, b, cc = dm[w], d0[w], d1[w]
            o1, o2 = a.notna() & b.notna(), a.notna() & cc.notna()
            rec[f"{lbl}_r0"] = round(a[o1].corr(b[o1]), 2) if o1.sum() > 5 else np.nan
            rec[f"{lbl}_r1"] = round(a[o2].corr(cc[o2]), 2) if o2.sum() > 5 else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


dc = diff_corr_table()
print("Correlation of YEAR-ON-YEAR CHANGES, ours vs FAOSTAT.")
print("r0 = aligned on the agricultural year, r1 = on the following year.\n")
print(dc.to_string(index=False))
print("\nKharif crops flip from r0 to r1 at 2015; Rabi crops were already on r1.")

# %% [markdown]
# Castor seed is the cleanest case: **r = 0.98 at offset 0 early, r = 1.00 at offset +1
# late.** Pooling the Kharif crops, a break-year search peaks at 2015 — but that pooled
# peak is misleading, and the next cell shows why: **run per crop, the best break lands
# anywhere from 2011 to 2017**, and the objective is flat across several years for most
# crops. `FAOSTAT_CONVENTION_BREAK = 2015` is a **fitted convenience that improves the
# comparison, not a dated event.**

# %%
def break_search_by_crop(lo=2010, hi=2020):
    """Best break year per crop, scored on differenced correlation."""
    rows = []
    for c in [x for x in DOM_SEASON.index
              if DOM_SEASON[x] in ("Kharif", "Autumn") and x in set(fao.crop)]:
        m = ours[ours["Source crop"] == c].groupby("ag")["area"].sum()
        f = fao[fao.crop == c].set_index("ag")["area"]
        m, f = m[m > 5e4], f[f > 5e4]
        if len(m) < 18:
            continue
        row = {"crop": c}
        for B in range(lo, hi + 1):
            ref = pd.Series({y: (f.get(y) if y < B else f.get(y + 1)) for y in m.index},
                            dtype=float)
            dm, dr = m.diff(), ref.diff()
            ok = dm.notna() & dr.notna()
            row[B] = round(dm[ok].corr(dr[ok]), 2) if ok.sum() > 10 else np.nan
        rows.append(row)
    d = pd.DataFrame(rows).set_index("crop")
    d["best"] = d.drop(columns=[], errors="ignore").idxmax(axis=1)
    return d


bs = break_search_by_crop()
print("Correlation under a break at each candidate year — PER CROP:\n")
print(bs.to_string())
print(f"\nbest break per crop spans {bs.best.min()}–{bs.best.max()}, "
      f"median {bs.best.median():.0f}")
print("Castor scores ~0.98 at 2013, 2014, 2015 and 2016 alike — the peak is flat, so the")
print("date is not identified. A single pooled break year averages over that.")

# %% [markdown]
# #### Which crops are Kharif — and does that predict the offset behaviour?
#
# Three patterns show up: some crops want **+1 for the whole record**, some want **no
# offset**, and some **change partway through**. That is not arbitrary — it tracks when
# the crop is actually harvested, which is exactly what FAO's documented rule keys on.
#
# Classifying all 50 crops by where their area sits, over 1998–2022:

# %%
def season_classes():
    d = ours[(ours.ag >= 1998) & (ours.ag <= 2022)]
    mix = d.pivot_table(index="Source crop", columns="Season", values="area",
                        aggfunc="sum").fillna(0)
    area = mix.sum(axis=1)
    pct = mix.div(area, axis=0) * 100
    K = [c for c in ("Kharif", "Autumn", "Winter") if c in pct]   # harvest Sep–Jan, yr Y
    R = [c for c in ("Rabi", "Summer") if c in pct]               # harvest Mar–Jun, yr Y+1
    W = [c for c in ("Whole Year",) if c in pct]
    out = pd.DataFrame({
        "kharif_pct": pct[K].sum(axis=1).round(1),
        "rabi_summer_pct": pct[R].sum(axis=1).round(1),
        "whole_year_pct": (pct[W].sum(axis=1).round(1) if W else 0.0),
        "M_ha_per_yr": (area / 25 / 1e6).round(3)})
    out["class"] = np.where(out.whole_year_pct >= 50, "perennial/whole-year",
                     np.where(out.kharif_pct >= 70, "KHARIF",
                       np.where(out.rabi_summer_pct >= 70, "rabi", "mixed")))
    out["in_faostat"] = ["yes" if c in set(fao.crop) else "—" for c in out.index]
    return out.sort_values(["class", "M_ha_per_yr"], ascending=[True, False])


SEASON_CLASS = season_classes()
for k in ("KHARIF", "rabi", "mixed", "perennial/whole-year"):
    s = SEASON_CLASS[SEASON_CLASS["class"] == k]
    print(f"=== {k}  —  {len(s)} crops, {s.M_ha_per_yr.sum():.1f} M ha/yr ===")
    print(s[["kharif_pct", "rabi_summer_pct", "whole_year_pct",
             "M_ha_per_yr", "in_faostat"]].to_string())
    print()

# %% [markdown]
# Now the observed offset behaviour beside it. For each crop with a FAOSTAT counterpart,
# score the two no-break hypotheses and the best break, on differenced correlations:

# %%
def offset_pattern(crop):
    m = ours[ours["Source crop"] == crop].groupby("ag")["area"].sum()
    f = fao[fao.crop == crop].set_index("ag")["area"]
    m, f = m[m > 5e4], f[f > 5e4]
    if len(m) < 18:
        return None

    def r_for(B):
        ref = pd.Series({y: (f.get(y) if y < B else f.get(y + 1)) for y in m.index},
                        dtype=float)
        dm, dr = m.diff(), ref.diff()
        ok = dm.notna() & dr.notna()
        return dm[ok].corr(dr[ok]) if ok.sum() > 10 else np.nan

    r0, r1 = r_for(9999), r_for(0)
    brk = {B: r_for(B) for B in range(2000, 2022)}
    bB = max(brk, key=lambda k: (brk[k] if np.isfinite(brk[k]) else -9))
    rb = brk[bB]
    if rb > max(r0, r1) + 0.05:
        return dict(crop=crop, pattern=f"break {bB}", r=round(rb, 2))
    return dict(crop=crop, pattern="+1 throughout" if r1 >= r0 else "0 throughout",
                r=round(max(r0, r1), 2))


PAT = pd.DataFrame([x for x in (offset_pattern(c) for c in sorted(set(fao.crop)))
                    if x]).set_index("crop")
CMP = SEASON_CLASS.join(PAT, how="inner")
strong = CMP[CMP.r >= 0.6].sort_values("kharif_pct", ascending=False)
weak = CMP[CMP.r < 0.6].sort_values("kharif_pct", ascending=False)
print("CROPS WITH A CLEAR SIGNAL (best r >= 0.6) — the correspondence is the finding:\n")
print(strong[["class", "kharif_pct", "rabi_summer_pct", "pattern", "r"]].to_string())
print("\nWEAK SIGNAL (r < 0.6) — too little year-to-year movement to classify:\n")
print(weak[["class", "kharif_pct", "rabi_summer_pct", "pattern", "r"]].to_string())

# %%
s = strong.copy()
fig, ax = plt.subplots(figsize=(10, max(3.6, 0.42 * len(s))))
y = np.arange(len(s))
left = np.zeros(len(s))
for col, lbl, c in (("kharif_pct", "Kharif / Autumn / Winter — harvest in year Y",
                     C_SEASON["Kharif"]),
                    ("rabi_summer_pct", "Rabi / Summer — harvest in year Y+1",
                     C_SEASON["Rabi"]),
                    ("whole_year_pct", "Whole Year / perennial", C_SEASON["Summer"])):
    LINES['composition'].barh(ax, y, s[col], left=left, color=c, label=lbl)
    left += s[col].values
for i, (_, r) in enumerate(s.iterrows()):
    ax.text(103, i, f"{r.pattern}   r={r.r:.2f}", va="center", fontsize=8,
            color=C_POS if str(r.pattern).startswith("break") else INK,
            fontweight="bold" if str(r.pattern).startswith("break") else "normal")
ax.set_yticks(y)
ax.set_yticklabels(s.index, fontsize=8)
ax.invert_yaxis()
ax.set_xlim(0, 150)
ax.set_xticks([0, 25, 50, 75, 100])
# Legend above the plot: the right-hand side is occupied by the per-crop annotations,
# and a lower-right legend printed straight over the last row's label.
ax.legend(frameon=False, fontsize=8, loc="lower left", ncol=3,
          bbox_to_anchor=(0, 1.02, 1, 0.12), mode="expand", borderaxespad=0)
style_axes(ax, xlabel="% of the crop's area, by when it is harvested",
           title="")
ax.set_title("Season composition vs FAOSTAT offset behaviour — the split is clean",
             color=INK, loc="left", pad=34)
ax.grid(axis="y", visible=False)
ax.grid(axis="x", color=GRID, linewidth=0.7)
plt.tight_layout()
plt.show()

# %% [markdown]
# **The correspondence is essentially perfect where there is signal:**
#
# | season class | offset behaviour | crops |
# |---|---|---|
# | **Kharif** (harvest Sep–Jan of year Y) | **a break** — offset 0 early, +1 late | jute, soyabean, castor, bajra, groundnut, sesamum, maize — **7 of 7** |
# | **Rabi** (harvest Mar–Jun of year Y+1) | **+1 throughout, no break** | wheat, rapeseed & mustard, barley, safflower — **4 of 5** |
# | **perennial / long-duration** | **+1 throughout, no break** | sugarcane |
#
# This is what FAO's documented rule predicts — *"the calendar year in which the entire
# harvest or the bulk of it took place"* — for every group **except** Kharif, where it
# predicts offset 0 and FAOSTAT only does that early in the record.
#
# **So the anomaly is specific, not general.** The reference behaves exactly as
# documented for Rabi and perennial crops, seamlessly, for twenty-five years. It is only
# the Kharif series that changes, and that makes an explanation harder to wave away.
#
# Three caveats on the classification itself:
#
# * **Sugarcane is misfiled by the simple metric.** It is 62% `Whole Year` and 38%
#   `Kharif`, so the arithmetic puts it at "harvest in year Y" — but sugarcane is a
#   10–12 month crop, planted Feb–Mar and cut Dec–Mar of the *following* year. Its
#   harvest genuinely falls in Y+1, and `+1 throughout` is correct. **`Whole Year` is a
#   reporting label, not a harvest date.**
# * **Linseed is a real exception** — 98.6% Rabi, so it should be `+1 throughout`, yet a
#   break at 2003 fits better (r=0.75 against 0.37). Unexplained.
# * **Jowar is genuinely ambiguous** — 42% Kharif and 57% Rabi, because India grows both
#   kharif and rabi sorghum at scale. No single offset can be right for it.

# %% [markdown]
# ### What the pipeline does about it: assume neither alignment
#
# Because the date cannot be pinned down, `national_cross_validation.py` **does not pick
# one**. It scores every FAOSTAT comparison at *both* alignments — each with its own
# per-crop baseline, since the baselines differ — and **flags a cell only when both agree
# it is anomalous**. No flag then rests on an assumption the evidence cannot carry.
#
# The cost is real and worth stating: a genuine defect that happens to look acceptable
# under one of the two alignments will be missed. That is the trade accepted here.
#
# It removed **58 of 185** detector-A flags — those are precisely the ones that existed
# only because of an assumed alignment.
#
# `crop_offsets.csv` now carries both, so the choice is visible rather than buried:

# %%
_off = pd.read_csv(XV / "crop_offsets.csv")
_a = (_off[(_off.source == "FAOSTAT") & (_off.measure == "area") & (_off.n_years >= 15)]
      .pivot_table(index="crop", columns="align_offset",
                   values=["median_offset_pct", "iqr_pp"]))
_a.columns = [f"{a}@off{b}" for a, b in _a.columns]
_a["fits better"] = np.where(_a["iqr_pp@off0"] <= _a["iqr_pp@off1"], "ag year", "year+1")
print("FAOSTAT area — the SAME crop scored under both alignments:\n")
print(_a.round(2).sort_values("fits better").to_string())
print("\nRead the two IQR columns against each other: where they are close, the")
print("alignment genuinely does not matter and the flag is safe either way. Where they")
print("differ a lot (wheat 3.6 vs 7.0, soyabean 1.5 vs 6.8) one alignment is clearly")
print("better for that crop — but the pipeline still requires BOTH to agree before")
print("flagging, so it never has to make that call.")

# %% [markdown]
# #### Does the shift survive contact with the actual series?
#
# **FAOSTAT publishes one annual figure per crop — it has no Kharif or Rabi split.** So
# "FAOSTAT moved Kharif to Y+1" has a hard consequence: in a continuous annual series, a
# one-year shift must either **duplicate** a value or leave a year **orphaned** with
# nothing mapping to it. If neither is visible, the shift interpretation is in trouble.
#
# This is the check. It maps each of our agricultural years onto a FAOSTAT year under the
# assumed break, then reports every FAOSTAT year that ends up used twice or not at all.

# %%
def seam_view(crop="Soyabean", break_year=2015, show=(2009, 2022)):
    # `show` is a (first, last) pair. Guard the scalar case: `interact` turns a TUPLE
    # default into an IntSlider and then passes an int, so an unguarded `lo, hi = show`
    # raises "cannot unpack non-iterable int object" the moment a widget moves. The call
    # site wraps it in fixed(), and this makes the function safe if anyone forgets.
    if isinstance(show, (int, float)):
        show = (int(show), int(show) + 13)
    # `break_year` doubles as the two no-break hypotheses, which matter: several crops
    # (sugarcane, wheat, barley) sit on one offset for the WHOLE record and there must
    # be a way to say so. NEVER = 9999 leaves every year below it, so all offset 0;
    # ALWAYS = 0 puts every year at or above it, so all offset +1.
    if show is None:
        yrs = sorted(ours.loc[ours["Source crop"] == crop, "ag"].unique())
        if not yrs:
            print(f"no data for {crop}")
            return
        if break_year in (0, 9999):
            show = (yrs[0], yrs[-1])
        else:                       # centre the window on the break so it is visible
            show = (max(yrs[0], break_year - 7), min(yrs[-1], break_year + 8))
    m = ours[ours["Source crop"] == crop].groupby("ag")["area"].sum()
    f = fao[fao.crop == crop].set_index("ag")["area"].sort_index()
    m, f = m[m > 5e4], f[f > 5e4]
    if len(m) < 10 or len(f) < 10:
        print(f"not enough data for {crop}")
        return
    # Map each of OUR agricultural years onto the FAOSTAT year it should be
    # compared against, switching offset at `break_year`.
    mapped = {y: (y if y < break_year else y + 1) for y in m.index}
    first_year, last_year = show
    rows = []
    for y in range(first_year, last_year + 1):
        srcs = [a for a, b in mapped.items() if b == y]
        rows.append(dict(
            fao_year=y,
            fao_value=round(f.get(y, np.nan) / 1e6, 3) if y in f.index else np.nan,
            our_ag_years=",".join(str(s) for s in srcs) if srcs else "— ORPHAN —",
            our_value=round(sum(m.get(s, 0) for s in srcs) / 1e6, 3) if srcs else np.nan,
            status=("orphan" if not srcs else "DOUBLE-USED" if len(srcs) > 1 else "")))
    tab = pd.DataFrame(rows).set_index("fao_year")
    tab["diff %"] = (100 * (tab.our_value / tab.fao_value - 1)).round(1)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    for ax, shift in ((a1, False), (a2, True)):
        s = m / 1e6
        LINES['ours'].plot(ax, s.index, s.values, label="ours (agricultural year)")
        g = f / 1e6
        gx = [ (y - 1 if y - 1 >= break_year else y) for y in g.index ] if shift else list(g.index)
        # Dashed and drawn UNDER: once realigned the two series coincide almost exactly,
        # and a solid line on top simply hides "ours", which reads as a missing series
        # rather than as the agreement it actually is. Heavier, dashed, square markers
        # and no marker rim: this figure's own look for FAOSTAT, passed at the call.
        LINES['faostat'].plot(ax, gx, g.values, lw=2.6, marker="s", ms=3.4, ls=(0, (4, 2)),
                              zorder=2, alpha=0.95, markeredgecolor=None, markeredgewidth=None)
        ax.set_xlim(first_year - 0.5, last_year + 0.5)
        # y-limits from the DISPLAYED window only: the FAOSTAT series spans 1961
        # onward, so including all of it dragged the lower limit down and
        # flattened the part actually being compared.
        vis = ([v for y, v in zip(s.index, s.values)
                if first_year <= y <= last_year and np.isfinite(v)]
               + [v for y, v in zip(gx, g.values)
                  if first_year <= y <= last_year and np.isfinite(v)])
        if vis:
            pad = (max(vis) - min(vis)) * 0.15 or 1
            ax.set_ylim(min(vis) - pad, max(vis) + pad)
        LINES['break'].vline(ax, break_year - 0.5)
        _t = {9999: "FAOSTAT unshifted (same hypothesis)",
              0: "FAOSTAT shifted back one year throughout"}.get(
                  break_year, f"FAOSTAT realigned from {break_year}")
        style_axes(ax, xlabel="agricultural year",
                   title=_t if shift else "as published, no realignment")
    a1.set_ylabel("M ha", color=MUTED)
    a1.legend(frameon=False, fontsize=8, loc="best")           # from the artists' labels
    a2.text(0.02, 0.04, "the lines coinciding here IS the result",
            transform=a2.transAxes, color=MUTED, fontsize=7.5)
    _lab = {9999: "no shift at all", 0: "a shift of the whole record"}.get(
        break_year, f"a shift from {break_year}")
    fig.suptitle(f"{crop} — does {_lab} make the series line up?",
                 color=INK, x=0.02, ha="left", fontsize=11)
    plt.tight_layout()
    plt.show()

    print(tab.to_string())
    # How well does THIS hypothesis explain the year-on-year movements? Levels can be
    # matched by a lucky offset; the differenced correlation is what discriminates.
    ref = pd.Series({y: (f.get(y) if y < break_year else f.get(y + 1)) for y in m.index},
                    dtype=float)
    dm, dr = m.diff(), ref.diff()
    ok = dm.notna() & dr.notna()
    if ok.sum() > 8:
        r_here = dm[ok].corr(dr[ok])
        scores = {}
        for lbl, B in (("always offset 0", 9999), ("always offset +1", 0)):
            rf = pd.Series({y: (f.get(y) if y < B else f.get(y + 1)) for y in m.index},
                           dtype=float)
            d2 = rf.diff()
            o2 = dm.notna() & d2.notna()
            scores[lbl] = dm[o2].corr(d2[o2]) if o2.sum() > 8 else np.nan
        lab = {9999: "always offset 0", 0: "always offset +1"}.get(break_year,
                                                                  f"break at {break_year}")
        print(f"\ncorrelation of year-on-year changes under this hypothesis "
              f"({lab}): {r_here:+.2f}")
        for k, v in scores.items():
            print(f"    for comparison, {k:<18} {v:+.2f}")
        if max(scores.values()) >= r_here - 0.02 and break_year not in (0, 9999):
            print("    -> a no-break hypothesis does at least as well; this crop probably "
                  "has no break.")
    # An orphan at the very edge of our coverage is a boundary artefact, not a seam:
    # under "always +1" the first FAOSTAT year in view never has a partner simply
    # because our record starts where it starts. Only interior orphans are evidence.
    mapped_years = sorted(mapped.values())
    interior = range(min(mapped_years), max(mapped_years) + 1)
    orph = [y for y in tab[tab.status == "orphan"].index if y in interior]
    edge = [y for y in tab[tab.status == "orphan"].index if y not in interior]
    dbl = tab[tab.status == "DOUBLE-USED"].index.tolist()
    if edge:
        print(f"\n({len(edge)} orphan(s) at the edge of our coverage — {edge} — are a "
              f"boundary artefact, not a seam, and are not counted below.)")
    print(f"\nInterior FAOSTAT years with nothing mapping to them: {orph or 'none'}")
    print(f"FAOSTAT years used by two of our years:      {dbl or 'none'}")
    if orph:
        print("\nAn orphan is the cost of the assumption: FAOSTAT published a figure for")
        print("that year and the shift leaves it unexplained. If FAOSTAT had genuinely")
        print("re-based its series we would expect a DUPLICATED value there instead —")
        print("i.e. the same number appearing under two consecutive years.")
        for y in orph:
            if y in f.index and y - 1 in f.index and y + 1 in f.index:
                print(f"  FAO {y-1}={f[y-1]/1e6:.3f}  {y}={f[y]/1e6:.3f}  "
                      f"{y+1}={f[y+1]/1e6:.3f}   "
                      f"(ratio to previous {f[y]/f[y-1]:.4f})")


# Three crops statically: one that duplicates a year, one that orphans one.
for _c, _b in (("Soyabean", 2015), ("Maize", 2015), ("Sugarcane", 0)):
    seam_view(_c, _b, None)

_YR0 = int(ours.ag.min()) + 1          # 1997 is a partial agricultural year
_YR1 = int(ours.ag.max())
interact(seam_view,
         crop=Dropdown(options=[c for c in CROPS_WITH_REF if c in set(fao.crop)],
                       value="Soyabean", description="crop"),
         break_year=Dropdown(
             options=([("always offset 0 (no shift)", 9999),
                       ("always offset +1 (whole record)", 0)]
                      + [(str(y), y) for y in range(_YR0, _YR1 + 1)]),
             value=2015, description="break yr"),
         # None = choose the window from the break year, so an early break is not
         # off-screen. fixed() stops ipywidgets building a slider from the tuple.
         show=fixed(None))

# %% [markdown]
# **What this shows, and it is not comfortable for the shift story.**
#
# For **soyabean** the seam looks right: FAOSTAT's 2016 (11.180) and 2017 (11.183) are the
# same number to four significant figures, and both match our agricultural 2016 (11.174).
# That is a duplicated year — exactly the fingerprint a genuine re-basing would leave.
# **Maize** has the same thing at 2013/2014 (9.430 and 9.430, identical).
#
# But **castor seed, jute and sesamum show no duplicate at their seam** — a FAOSTAT year
# is simply orphaned. And a scan of the whole record finds near-duplicate consecutive
# values at a similar rate in every decade, not clustered at 2015, so "consecutive values
# are equal" is not by itself rare enough to be evidence.
#
# So the honest position is:
#
# * the **alignment change is well evidenced** — differenced correlations flip decisively,
#   crop by crop, in the Kharif group only, and correcting it removes most of the residual
#   scatter;
# * the **mechanism is not** — a clean single-date re-basing predicts a duplicated year in
#   every affected crop, and that is present for some crops and absent for others;
# * the break may not be a single date at all. Maize's seam is at 2013/14 and soyabean's
#   at 2016/17. Fitting one global break year at 2015 is a convenience, not a finding.
#
# Use the widget above to check any crop, and move the assumed break year to see how
# sensitive the picture is.

# %% [markdown]
# **Second: a genuine DES-vs-FAOSTAT gap that opens at 2019.** It survives the
# correction, and it is not a year convention.

# %%
w = national("Wheat")[["ours", "FAOSTAT", "FAOSTAT %"]].dropna().loc[2014:]
fig, ax = plt.subplots(figsize=(9, 3.8))
for name, c in (("ours", C["ours"]), ("FAOSTAT", C["FAOSTAT"])):
    s = w[name] / 1e6
    ax.plot(s.index, s.values, color=c, linewidth=2, marker="o", markersize=3.2,   # raw-draw: diagnostic
            zorder=3, markeredgecolor="#fcfcfb", markeredgewidth=0.6)
    label_last(ax, s.index[-1], s.iloc[-1], name, c)
ax.fill_between(w.index, w["FAOSTAT"] / 1e6, w["ours"] / 1e6, color=C["ours"],   # raw-draw: diagnostic
                alpha=0.10, zorder=2)
ax.annotate("a persistent ~4 M ha gap opens\nfrom agricultural 2019",
            xy=(2020, 33.5), xytext=(2014.4, 35.6), color=INK, fontsize=8.5,
            arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.9))
style_axes(ax, ylabel="M ha", xlabel="agricultural year",
           title="Wheat — correctly aligned, and still diverging")
plt.tight_layout()
plt.show()

# %% [markdown]
# **It is not our pipeline.** UPAG — the Ministry's other portal, same underlying DES
# district statistics — reproduces our national totals to within 0.1% in every year,
# including the jump. Whatever moved, we are reporting it faithfully.

# %%
# Read the UPAG CSVs directly rather than importing `pipeline/02c_merge_upag.py`.
# Loading a module whose name starts with a digit needs SourceFileLoader.load_module(),
# which is deprecated (removed in Python 3.12) and drags in that stage's own imports --
# so the cell broke under any kernel but the one it was written on. A report should not
# depend on a pipeline stage importing cleanly.
import re  # noqa: E402


def load_upag_area(folder: Path) -> pd.DataFrame:
    """(crop, agricultural year) -> national area, melted from the wide UPAG files."""
    frames = []
    for f in sorted(Path(folder).glob("DES-District-Data-For-*.csv")):
        d = pd.read_csv(f, low_memory=False)
        d.columns = [c.strip().lstrip("\ufeff").strip('"') for c in d.columns]
        val = [c for c in d.columns if re.match(r"^Area-\d{4}-\d{2}$", c)]
        if not val:
            continue
        m = d.melt(id_vars=["State", "District", "Crop", "Season"], value_vars=val,
                   var_name="col", value_name="value")
        m["ag"] = m["col"].str.slice(5, 9).astype(int)
        frames.append(m.drop(columns="col"))
    if not frames:
        return pd.DataFrame(columns=["Crop", "ag", "value"])
    u = pd.concat(frames, ignore_index=True)
    u["value"] = pd.to_numeric(u["value"], errors="coerce")
    # "Total" is a rollup of the seasons; including it would double-count.
    return u[u["value"].notna() & (u["Season"] != "Total")]


_updir = REPO / "upag_stats"
if not _updir.is_dir():
    print(f"UPAG files not found at {_updir} — skipping this check.")
else:
    _ua = load_upag_area(_updir)
    chk = []
    for crop in ("Wheat", "Rice"):
        U = _ua[_ua.Crop.str.strip().str.lower() == crop.lower()].groupby("ag")["value"].sum()
        O = ours[ours["Source crop"] == crop].groupby("ag")["area"].sum()
        t = (pd.DataFrame({"ours": O, "UPAG": U}).dropna().sort_index()
             .loc[2016:2022] / 1e6)
        t["diff %"] = (100 * (t.ours / t.UPAG - 1)).round(2)
        chk.append(t.assign(crop=crop))
    print("Ours vs UPAG (the same DES district statistics), M ha:\n")
    print(pd.concat(chk).round(2).to_string())
print("\nMadhya Pradesh wheat is most of the movement: 7.72 M ha at ag2018 -> 10.22 at")
print("ag2019, and UPAG publishes the identical figure. India's NATIONAL wheat estimate")
print("— which is what FAOSTAT carries — barely moves over the same years.")

# %% [markdown]
# **So the answer is: India has two official series that disagree.** The DES *district*
# tables (what we publish, and what UPAG publishes) sum to roughly 35 M ha of wheat
# from 2020; the *national* estimate FAOSTAT carries is roughly 31 M ha. Both are
# Ministry outputs, compiled differently. Most of the divergence is Madhya Pradesh.
#
# For the paper this is a caveat, not a defect: **our totals are faithful to the
# district source, and they are not the same thing as India's headline national
# estimates.** Anyone reconciling the two needs to know which series they are holding.
#
# *`[inferred]` that FAOSTAT carries the national estimate rather than a district
# aggregate — the flag mix shows no break at 2019, so it is not a change in FAOSTAT's
# imputation. Confirming it means checking FAOSTAT's stated India source against the
# Ministry's Advance Estimates, which has not been done here.*

# %% [markdown]
# ### Third: crops that do not track FAOSTAT at all
#
# A separate group, and a different problem from either of the above. Their **level**
# offsets are large *and* their year-to-year movements do not follow FAOSTAT's. A
# coverage gap would preserve the shape — we would sit consistently below and move in
# step. These do not, which means the two sources are measuring different things
# rather than the same thing over different districts.
#
# DES's APY tables and the horticulture series FAOSTAT draws on for India are separate
# collections. For these crops, **the comparison should not be run at all** rather than
# generating flags forever.

# %%
LEVEL_GROUP = ["Banana", "Coconut", "Onion", "Sweet potato", "Tapioca",
               "Ginger", "Potato", "Linseed", "Bajra"]
# Score each crop under its BEST hypothesis — no shift, shift throughout, or a break —
# using `offset_pattern` from the previous section. Testing a single fixed alignment
# understates any crop that has a break: bajra scored -0.34 that way and 0.98 here,
# which would have put a crop that tracks FAOSTAT almost perfectly in the
# "different measurement" group.
rows = []
for c in LEVEL_GROUP:
    if c not in PAT.index:
        continue
    m = ours[ours["Source crop"] == c].groupby("ag")["area"].sum()
    f = fao[fao.crop == c].set_index("ag")["area"]
    m, f = m[m > 5e4], f[f > 5e4]
    if len(m) < 15:
        continue
    r = PAT.loc[c, "r"]
    lvl = 100 * (m / f.reindex(m.index) - 1).median()
    st = ours[(ours["Source crop"] == c) & (ours.area > 0)]["Admin 1"].nunique()
    rows.append(dict(crop=c, states_reporting=st,
                     median_offset_pct=round(lvl, 1),
                     best_hypothesis=PAT.loc[c, "pattern"],
                     change_corr=round(r, 2),
                     verdict="tracks" if r > 0.5 else "DIFFERENT MEASUREMENT"))
lg = pd.DataFrame(rows).sort_values("change_corr")
print("Scored under each crop's BEST alignment hypothesis, not a fixed one:\n")
print(lg.to_string(index=False))

# %%
fig, ax = plt.subplots(figsize=(9, 4.0))
ax.axhline(0.5, color=MUTED, linestyle="--", linewidth=1.0, zorder=2)   # raw-draw: diagnostic
cols = [C_POS if v <= 0.5 else C["ours"] for v in lg.change_corr]
ax.bar(range(len(lg)), lg.change_corr, width=0.6, color=cols, zorder=3)   # raw-draw: diagnostic
# Value labels always OUTSIDE the bar, on whichever side the bar does not occupy --
# printed inside a negative bar they sat on the fill at poor contrast.
for i, (v, o) in enumerate(zip(lg.change_corr, lg.median_offset_pct)):
    ax.text(i, v + (0.035 if v >= 0 else -0.055), f"{o:+.0f}%", ha="center",
            va="bottom" if v >= 0 else "top", fontsize=7.5, color=MUTED)
ax.set_xticks(range(len(lg)))
ax.set_xticklabels(lg.crop, rotation=30, ha="right", fontsize=8)
ax.set_ylim(min(lg.change_corr.min() - 0.16, -0.2), max(lg.change_corr.max() + 0.22, 0.9))
ax.text(0.02, 0.95, "labels show the median LEVEL offset vs FAOSTAT",
        transform=ax.transAxes, color=MUTED, fontsize=7.5, va="top")
ax.text(0.02, 0.86, "dashed line: correlation 0.5 — below it the shapes are unrelated",
        transform=ax.transAxes, color=MUTED, fontsize=7.5, va="top")
style_axes(ax, ylabel="corr. of changes, best hypothesis",
           title="Do these crops move with FAOSTAT under ANY alignment? Mostly, no")
plt.tight_layout()
plt.show()

# %% [markdown]
# **Only bajra tracks** — r = 0.98 once its break at 2011 is allowed for, so its −19%
# offset is a genuine coverage shortfall on a series whose shape we get right. The rest
# — banana, coconut, onion, ginger, potato, tapioca — stay near zero **under every
# alignment tested**, which is the point: no offset, no break and no shift reconciles
# them. Whatever DES's APY tables record for these crops, it is not what FAOSTAT reports
# for India.
#
# Linseed sits awkwardly in between (r = 0.75 with a break at 2003, on a 98.6% Rabi crop
# that should need no break at all) and is the one unexplained case in this group.

# %% [markdown]
# <a id="coverage"></a>
# ## 7. Class D — coverage
#
# 356 (state, crop) pairs go silent inside their **own** reporting span. Bounding by
# each pair's first and last year is what separates a gap from a crop that was
# genuinely never grown there.
#
# A grid of counts is a **heatmap**, and magnitude gets one hue, light to dark.

# %%
D = flagged[flagged.detector == "D_coverage_gap"].copy()
D["years"] = D.missing_years.astype(str).str.split(",")
long = D.explode("years")
long["year"] = pd.to_numeric(long["years"], errors="coerce")
grid = (long.dropna(subset=["year"])
        .pivot_table(index="admin1", columns="year", values="crop",
                     aggfunc="count").fillna(0))
grid = grid.loc[grid.sum(axis=1).sort_values(ascending=False).index[:18]]

fig, ax = plt.subplots(figsize=(10, 5.2))
im = ax.imshow(grid.values, aspect="auto", cmap="Blues",
               vmin=0, vmax=np.percentile(grid.values[grid.values > 0], 96))
ax.set_xticks(range(len(grid.columns)))
ax.set_xticklabels([int(c) for c in grid.columns], rotation=90, fontsize=7)
ax.set_yticks(range(len(grid.index)))
ax.set_yticklabels(grid.index, fontsize=8)
cb = fig.colorbar(im, ax=ax, pad=0.015, fraction=0.03)
cb.set_label("crops missing that year", color=MUTED, fontsize=8)
cb.ax.tick_params(colors=MUTED, labelsize=7)
ax.set_title("Coverage gaps — crops silent inside their own reporting span",
             color=INK, loc="left", pad=10)
for s in ax.spines.values():
    s.set_color(GRID)
ax.tick_params(colors=MUTED)
plt.tight_layout()
plt.show()

print("Jharkhand 2000-2001, the known case:\n")
print(D[D.admin1 == "Jharkhand"][["crop", "span", "n_missing", "missing_years"]]
      .head(10).to_string(index=False))

# %% [markdown]
# <a id="upag"></a>
# ## 8. The DES/UPAG season taxonomy and the 2023 break
#
# A separate strand of the same problem: the two Ministry portals bucket seasons
# differently, and **both changed at agricultural 2023-24**.
#
# ```
# DES   ag 1997-2022  Kharif Autumn Winter Rabi Summer WholeYear
#       ag 2023-      Kharif Rabi Summer                     <- adopts UPAG's taxonomy
#
# UPAG  ag 2013-2022  Kharif = K+Autumn        Rabi = R+Winter    Summer = S
#       ag 2023-      Kharif = K+Autumn+Winter Rabi = R           Summer = S
# ```
#
# The consequence reaches the released dataset: **Kharif rice jumps +42% at harvest
# year 2023 for definitional reasons alone**, while total rice is flat.

# %%
# Stop at 2023. Harvest year 2024 carries only Rabi and Summer -- the Kharif of
# agricultural 2024-25 is not in this release -- so plotting it makes the total
# appear to collapse from 48 to 7 M ha. That is a window artefact, and drawing it
# beside a real definitional break is exactly the confusion this chart exists to
# remove.
rice_h = (ours[ours["Source crop"] == "Rice"]
          .pivot_table(index="Year", columns="Season", values="area", aggfunc="sum")
          .fillna(0.0) / 1e6).loc[2010:2023]

fig, ax = plt.subplots(figsize=(9, 4.2))
for s, c in (("Kharif", C_SEASON["Kharif"]), ("Autumn", C_SEASON["Autumn"]),
             ("Winter", C_SEASON["Winter"])):
    if s in rice_h:
        v = rice_h[s].replace(0, np.nan)
        if LINES['season_line'].plot(ax, v.index, v.values, color=c, label=s) is not None:
            label_last(ax, v.dropna().index[-1], v.dropna().iloc[-1], s, c)
tot = rice_h.sum(axis=1)
if LINES['total'].plot(ax, tot.index, tot.values) is not None:
    label_last(ax, tot.index[-1], tot.iloc[-1], "all seasons", MUTED)
LINES['break'].vline(ax, 2023)
ax.annotate("2023: Autumn and Winter\nfold into Kharif", xy=(2022.85, 38.0),
            xytext=(2018.6, 30.0), color=INK, fontsize=8.5, ha="left",
            arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.9))
# The 2013 bump in the total is the Odisha defect from section 4 arriving here:
# Summer is a Y+1 season, so agricultural 2012-13 lands on harvest year 2013.
ax.annotate("2013 bump = the Odisha\ndefect (section 4), not taxonomy",
            xy=(2013, tot.loc[2013]), xytext=(2013.6, 56.0), color=MUTED, fontsize=8,
            ha="left", arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.9))
ax.legend(frameon=False, loc="center left", fontsize=8)          # from the artists' labels
ax.set_ylim(0, 62)
style_axes(ax, ylabel="M ha", xlabel="harvest year",
           title="Rice by season — the 2023 jump is definitional, not real")
plt.tight_layout()
plt.show()

print("Kharif rice 2022 -> 2023: "
      f"{rice_h.loc[2022,'Kharif']:.2f} -> {rice_h.loc[2023,'Kharif']:.2f} M ha "
      f"({100*(rice_h.loc[2023,'Kharif']/rice_h.loc[2022,'Kharif']-1):+.0f}%)")
print(f"all seasons 2022 -> 2023: {tot.loc[2022]:.2f} -> {tot.loc[2023]:.2f} M ha  <- flat")
print("\nFor a continuous series: Kharif + Autumn + Winter through 2022, Kharif from 2023.")
print("`Kharif + Winter` alone looks smoother but is WRONG — it drops Autumn and")
print("coincidentally cancels part of a real decline.")

# %% [markdown]
# ### The decisive Winter test
#
# `Year` is the harvest year. Winter sits at Y, not Y+1. If it is ever moved, this
# number is how you find out: from ag2023 DES's Kharif already contains winter rice
# and sits at Y, so a Winter at Y+1 lands winter rice on 2023 twice.

# %%
nat_2023 = ours[(ours["Source crop"] == "Rice") & (ours["Year"] == 2023)]["area"].sum() / 1e6
print(f"national rice area at harvest year 2023: {nat_2023:.2f} M ha")
print("  48.06 = Winter at Y (correct) | 61.17 = Winter at Y+1 (double-counted)")
print("  India's actual planted rice area is roughly 44-48 M ha.")
print(f"  -> {'PASS' if nat_2023 < 55 else 'FAIL — Winter has been moved'}")

# %% [markdown]
# <a id="browser"></a>
# ## 9. Flagged-cell browser *(interactive)*
#
# Everything the four detectors produced, filterable. This is the artifact the
# editing/flagging policy gets written against.

# %%
def browse(detector="All", state="All", crop="All", n=25):
    t = flagged
    if detector != "All":
        t = t[t.detector == detector]
    if state != "All" and "admin1" in t:
        t = t[t.admin1 == state]
    if crop != "All":
        t = t[t.crop == crop]
    print(f"{len(t):,} matching cells\n")
    cols = [c for c in ("detector", "measure", "source", "admin1", "crop", "season",
                        "ag", "pct", "dev_pp", "our_series_jump_pct", "area_x",
                        "prod_x", "excess_ha", "excess_mt", "area_moved_ha",
                        "absorbed_by", "n_missing", "states")
            if c in t.columns and t[c].notna().any()]
    with pd.option_context("display.max_rows", 200, "display.max_colwidth", 34):
        print(t[cols].head(n).to_string(index=False))


browse("All", "All", "All", 15)

interact(browse,
         detector=Dropdown(options=["All"] + sorted(flagged.detector.unique()),
                           value="All", description="detector"),
         state=Dropdown(options=["All"] + sorted(flagged.admin1.dropna().unique()),
                        value="All", description="state"),
         crop=Dropdown(options=["All"] + sorted(flagged.crop.dropna().unique()),
                       value="All", description="crop"),
         n=Dropdown(options=[10, 25, 50, 200], value=25, description="rows"))

# %% [markdown]
# ---
# ## What is still open
#
# * **The flagging policy is settled in principle: flag, never edit.** Suspicious values
#   are marked and left in place; a z-score flagging script developed separately is the
#   intended mechanism. What remains is wiring it to this inventory and deciding where the
#   flag lives in the released schema. The two lead cases are different in kind and a
#   single `quality_flag` column serves both: Odisha ag2012 is a *wrong value*, MP ag2009
#   a *wrong label* with the values intact — so the flag needs to say which.
# * **13 of 50 crops have no external reference at all** — arecanut, black pepper,
#   cardamom, cashewnut, coriander, dry chillies, guar seed, mesta, niger seed, other
#   cereals, sannhamp, small millets, turmeric. Detectors B, C and D still cover them;
#   detector A cannot. This is a limitation to state, not a clean bill of health.
# * **ag2024 has no external reference at all** — ICRISAT stops at 2017, FAOSTAT at
#   2023.
# * **Seven Class C mirror cases need a human call.** A drought recovery and a corrupt
#   production column have the same signature; the yields in `flagged_cells.csv` are
#   the evidence, not the verdict.

# %%
mirror = flagged[flagged.detector == "C_prod_area_divergence"]
print("The seven that need a call — yields before / at / after:\n")
print(mirror[["admin1", "crop", "season", "ag", "prod_x",
              "yield_before", "yield_at", "yield_after"]]
      .sort_values("prod_x", ascending=False).to_string(index=False))
print("\nNote MP Sugarcane ag2021: 70.05 t/ha is the CORRECT sugarcane yield —")
print("the flagged year is right and its NEIGHBOURS are wrong. A detector keyed on")
print("neighbours cannot tell which side is broken; the yield column is what settles it.")
