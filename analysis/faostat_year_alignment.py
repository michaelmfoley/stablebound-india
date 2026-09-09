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
# # Matching our crop record to FAOSTAT, step by step
#
# **Nothing is shifted until Step 3.** Steps 0–2 look at the data as published and
# measure three *separate* things. Conflating them is what made earlier versions of this
# analysis unreadable, so they are kept apart deliberately:
#
# | | question | what it really is |
# |---|---|---|
# | **Q1 LEVEL** | do our totals sit above or below FAOSTAT's? | coverage / crop definition |
# | **Q2 FIT** | do the two series move together year to year? | whether they measure the same thing |
# | **Q3 ALIGNMENT** | is our agricultural year *y* FAOSTAT's *y* or *y+1*? | a join instruction |
#
# A crop can be 50% below FAOSTAT and perfectly aligned. Another can match in level and
# be a year out. **These are independent and are never combined into one verdict here.**
#
# ### Every number carries a bootstrap confidence interval
#
# Where an interval spans zero the answer is reported as **"cannot tell"**, not as the
# point estimate's direction. Several crops end up there, and that is the honest result.
#
# ### One thing to settle before reading further
#
# **Needing `+1` is not, by itself, evidence of a problem.** FAO's published rule
# allocates a crop to *"the calendar year in which the entire harvest or the bulk of it
# took place"*. Wheat sown Oct 2015 is harvested Apr 2016, so our agricultural year 2015
# *should* be matched to FAOSTAT 2016. For every Rabi crop, `+1` is the rule working.
# The anomaly, if there is one, is a **Kharif** crop needing `+1` — those are harvested
# Sep–Oct of the same year, so the rule says `y`.

# %%
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# Find the repo without depending on the working directory. `__file__` exists
# when this file runs as a script; a notebook cell has none, so fall back to the
# cwd and walk up until the marker is found. That makes this work run as
# `python analysis/faostat_year_alignment.py` from the repo root, as a notebook executed in
# place, or from any other directory.
try:
    _START = Path(__file__).resolve().parent
except NameError:                                  # notebook: no __file__
    _START = Path.cwd().resolve()
REPO = next(p for p in (_START, *_START.parents)
                  if (p / "pipeline" / "_paths.py").exists())
for sub in ("analysis", "pipeline", "figures"):
    sys.path.insert(0, str(REPO / sub))
# No os.environ.setdefault for the data root. Inventing one that happens to
# point at the repo's parent hides a missing configuration and produces a
# confusing "file not found" deep in the run; _paths.resolve_root raises a
# DataRootError naming the variables to set instead.

import national_cross_validation as X  # noqa: E402
from _paths import require, resolve_root  # noqa: E402
import _plot_config as pc  # noqa: E402  (applies the shared figure style on import)
from _crops import SOURCE_TO_SLUG, comparison_grid_order, display as crop_label  # noqa: E402
from _national import ours_national_harvest_year  # noqa: E402

pd.set_option("display.width", 200)

# %% [markdown]
# ## Parameters you may want to change
#
# Style (font, sizes, widths) comes from `figures/_plot_config.py` and is shared
# with every figure; nothing here sets rcParams. Lines elsewhere that are meant to
# be edited by hand carry an `# EDIT:` tag.

# %%
# --- Windows -------------------------------------------------------------------
# The EARLY window must end BEFORE any plausible change, or it is contaminated by
# the very thing being tested. Earlier drafts used 1998-2017 and jute and sesamum
# then read "+1 early" because their post-change years were inside the window.
# LATE starts at 2018, after every candidate change year.
EARLY, LATE = (1998, 2010), (2018, 2022)                      # EDIT
YR0, YR1 = 1998, 2022               # years drawn in the final figure
#: Where a crop changes alignment, the figure needs a year to draw the switch at.
#: The break is NOT identified to better than a few years; this is a drawing
#: convention and the caption says so.
DRAW_BREAK = 2016                                             # EDIT

# --- Which crops count ---------------------------------------------------------
AREA_FLOOR_HA = 5e4          # crops/years below this are too small for a % comparison
# FAO's year rule (Kharif share threshold, long-duration crops) lives in
# figures/_national.py, shared with the paper's comparison grids in fig06.
from _national import KHARIF_RULE_PCT, LATE_PERENNIAL  # noqa: E402

# --- The national grid (Step 0), drawn with the ICRISAT notebook's helper ------
GRID_NCOL = 4                 # panels per row                                   # EDIT
GRID_WIDTH = pc.W_FULL        # full text width
GRID_PANEL_H = 1.15           # inches per row                                   # EDIT
SCALE_BAR = dict(frac=0.10, loc='lower left')   # grey bar = 10% of the FAOSTAT mean over REF_WINDOW
REF_WINDOW = (1998, 2017)     # years the scale bar's reference mean is taken over (ICRISAT's overlap, for comparability)
LEGEND_LOC = 'lower right'
# --- The supplement grids (Step 4b): FAOSTAT at face value, by harvest year ------
SUPP_LEGEND_LOC = 'outside upper center'   # one legend above the grid
DAGGER = '\u2020'             # marks crops whose FAOSTAT label is a year later than our harvest year (late window)
STATS_AGG = REPO / "out" / "06_stabilized" / "stats_aggregated.csv"   # the product, for harvest-year totals
SHIFT_FLAGS_JSON = REPO / "out" / "cross_validation" / "faostat_label_shift.json"   # read by figures/fig06

# --- Colours of this notebook's own diagnostics ---------------------------------
# The paper roles come from _plot_config: ours black, references blue. The
# alignment figures need two more: "needs y" and "needs y+1".
C_OURS, C_FAO = pc.C_OURS, pc.C_REF
C_NO, C_YES, C_UND, C_BAD = "#2a78d6", "#eb6834", "#c9c9c4", "#e34948"   # y / y+1 / undetermined / departs
INK, MUTED, GRIDC = "#22221f", "#6b6b66", "#e6e5e1"
RNG = np.random.default_rng(20260831)   # bootstrap seed; every interval below is reproducible
# --- Lines: one entry per drawn series. show=False hides it everywhere this
#     notebook draws it; edit the fields to restyle. Later, in any cell:
#     LINES['fao_shifted'].show = False
LINES = {
    # Step 0 national grid (agricultural year, no shift)
    'ours':          pc.Line('this record', color=C_OURS, lw=pc.LINE_OURS, zorder=4),
    'faostat':       pc.Line('FAOSTAT', color=C_FAO, marker='o', ms=pc.MARKER_REF, lw=pc.LINE_REF, zorder=3),
    'scale':         pc.Line(None, color=pc.C_SEAM),                  # the 10% bar in both grids; frac/loc in SCALE_BAR
    # Step 1 dossier (diagnostic): the two joins side by side
    'ours_ag':       pc.Line('ours (ag year)', color=INK, lw=2.2, zorder=5),
    'fao_y':         pc.Line('FAOSTAT at y', color=C_NO, lw=1.8, ls=(0, (3, 2)), zorder=3),
    'fao_y1':        pc.Line('FAOSTAT at y+1', color=C_YES, lw=1.8, ls=(0, (1, 1.6)), zorder=4),
    'diff_y':        pc.Line(None, color=C_NO, lw=1.8, marker='o', ms=3, zorder=3),
    'diff_y1':       pc.Line(None, color=C_YES, lw=1.8, marker='s', ms=3, zorder=3),
    'zero':          pc.Line(None, color=INK, lw=0.9, zorder=4),
    'early_window':  pc.Line(None, color='#2a78d6', alpha=0.07, zorder=0),
    'late_window':   pc.Line(None, color='#e34948', alpha=0.07, zorder=0),
    # Step 4b supplement grids (harvest year, FAOSTAT at face value)
    'fao_published': pc.Line('FAOSTAT, year as published', color=pc.C_REF2, marker='s', ms=pc.MARKER_REF - 0.5, lw=pc.LINE_REF, zorder=3),
    'fao_shifted':   pc.Line('FAOSTAT moved one year earlier (marked crops only)', color='#004D3A', ls=(0, (2, 1.2)), lw=pc.LINE_REF + 0.2, zorder=4),
    'ours_hy':       pc.Line('this record (harvest year)', color=pc.C_OURS, lw=pc.LINE_OURS, zorder=5),
}
pc.lines_table(LINES)

# %%

root, layout = resolve_root()
ours = X.load_ours(REPO / "out" / "02_crop_stats_merged.csv")
fao = X.load_faostat(require("faostat_qcl", root, layout))

_d = ours[(ours.ag >= 1998) & (ours.ag <= 2022)]
_mix = _d.pivot_table(index="Source crop", columns="Season", values="area",
                      aggfunc="sum").fillna(0)
_pct = _mix.div(_mix.sum(axis=1), axis=0) * 100
KHARIF_PCT = _pct[[c for c in ("Kharif", "Autumn", "Winter") if c in _pct]].sum(axis=1)


def rule_says(crop):
    """The offset FAO's published rule implies, from when the crop is harvested."""
    if crop in LATE_PERENNIAL:
        return 1
    return 0 if KHARIF_PCT.get(crop, 0) >= KHARIF_RULE_PCT else 1


CROPS = sorted(set(ours["Source crop"]) & set(fao.crop),
               key=lambda c: -KHARIF_PCT.get(c, 0))
print(f"{len(CROPS)} crops have both our data and a FAOSTAT counterpart")


def pair(crop, lo=1998, hi=2022):
    """Our national area series and FAOSTAT's for one crop, both by ag year.

    The 5e4 ha floor drops crops too small for a percentage comparison to mean
    anything -- on a 10,000 ha crop a rounding difference reads as a large
    relative error. Applied to BOTH sides so neither can carry a year the other
    has filtered out.
    """
    ours_series = ours[ours["Source crop"] == crop].groupby("ag")["area"].sum()
    fao_series = fao[fao.crop == crop].set_index("ag")["area"]
    ours_series = ours_series[(ours_series > AREA_FLOOR_HA)
                              & (ours_series.index >= lo)
                              & (ours_series.index <= hi)]
    return ours_series, fao_series[fao_series > AREA_FLOOR_HA]


def boot_ci(values, fn=np.median, n=4000):
    """Point estimate and a 95% bootstrap CI. Returns (estimate, low, high).

    Fewer than 4 usable points gives NaN rather than a number: an interval from
    three observations is not worth reporting, and returning one invites it being
    quoted. RNG is seeded at the top of the file, so the interval is reproducible.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 4:
        return np.nan, np.nan, np.nan
    # Each row of the integers() draw is one resample of the same length, taken
    # with replacement; fn is applied per row to build the bootstrap distribution.
    resampled = [fn(values[draw])
                 for draw in RNG.integers(0, len(values), size=(n, len(values)))]
    return fn(values), np.percentile(resampled, 2.5), np.percentile(resampled, 97.5)


# %% [markdown]
# ## Step 0 — Everything unshifted
#
# Our agricultural-year totals against FAOSTAT exactly as published. No transformation of
# any kind. Sorted by how Kharif the crop is. **Read this before anything else.**
#
# What to look for, and these are three different things: pairs sitting on top of each
# other; pairs that are parallel but separated in level; pairs that visibly lag one
# another; and pairs that are simply unrelated.

# %%
# Same helper, same crop order and same rules as the ICRISAT grids in
# figures/fig06_icrisat_comparison.py: zero-based y-axis, a grey bar showing a
# 10% discrepancy, ours in black and the reference in blue with markers. Crops
# ICRISAT carries take the first panels, in the same positions as there.
from matplotlib.ticker import MaxNLocator

slug_of = {c: SOURCE_TO_SLUG[c] for c in CROPS}
crop_of = {v: k for k, v in slug_of.items()}
grid_slugs = comparison_grid_order(slug_of.values())
fig, axes = pc.crop_grid(grid_slugs, ncol=GRID_NCOL, width=GRID_WIDTH,
                         panel_h=GRID_PANEL_H, ylabel="Area (Mha)", title_fn=crop_label)
for slug, ax in axes.items():
    c = crop_of[slug]
    m, f = pair(c)
    f = f[(f.index >= YR0) & (f.index <= YR1 + 1)]
    # Reindex to every year so a year the floor removed breaks the line rather
    # than being bridged by a straight segment.
    m = m.reindex(range(YR0, YR1 + 1)); f = f.reindex(range(YR0, YR1 + 2))
    drawn = [LINES['faostat'].plot(ax, f.index, f.values / 1e6),
             LINES['ours'].plot(ax, m.index, m.values / 1e6)]
    pc.comparison_ylim(ax, *drawn)                              # hidden lines (None) are skipped
    # The bar is keyed to FAOSTAT's mean (data), whether or not that line is drawn.
    ref_mean = f[(f.index >= REF_WINDOW[0]) & (f.index <= REF_WINDOW[1])].mean() / 1e6
    pc.discrepancy_scale_bar(ax, ref_mean, line=LINES['scale'], **SCALE_BAR)
    ax.set_xlim(YR0 - 0.5, YR1 + 1.5)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=4))
next(iter(axes.values())).legend(loc=LEGEND_LOC)               # EDIT: which panel carries the legend
pc.save_figure(fig, "fig_faostat_national_grid", lines=LINES)   # out/figures; not in the paper yet
plt.show()

# %% [markdown]
# ## Step 1 — The three questions, measured separately
#
# Two periods, because the answers differ between them and pooling hides that. The split
# at 2018 comes from a *different* finding — our totals begin running above FAOSTAT's
# from ag2019 (the DES-district vs India-national divergence) — so the late window is
# exactly where a level problem can mask an alignment answer.

# %%
# EARLY and LATE are set in the parameters cell at the top.


def diagnose(crop, lo, hi):
    ours_series, fao_series = pair(crop, lo, hi)
    if len(ours_series) < 4:
        return None
    # The same series compared against FAOSTAT at TWO alignments: its own year,
    # and the following year. shift(-1) pulls FAO's y+1 value onto year y.
    err_at_y = (100 * (ours_series / fao_series.reindex(ours_series.index) - 1)).dropna()
    err_at_y_plus_1 = (100 * (ours_series
                              / fao_series.shift(-1).reindex(ours_series.index)
                              - 1)).dropna()
    # Compare only years present under BOTH alignments, so the two error sets are
    # paired and the bootstrap below is a paired test.
    idx = err_at_y.index.intersection(err_at_y_plus_1.index)
    if len(idx) < 4:
        return None
    errors_y, errors_y1 = err_at_y[idx].values, err_at_y_plus_1[idx].values

    # Q1 LEVEL: how far our totals sit from FAOSTAT's, measured at whichever
    # offset FAO's own published rule implies for this crop.
    lvl = boot_ci(errors_y1 if rule_says(crop) == 1 else errors_y)

    # Q3 ALIGNMENT: is |error| smaller at y or at y+1? PAIRED -- the same resampled
    # years are used for both, so a year that is noisy under one alignment is
    # noisy under the other and the difference isolates the alignment.
    median_abs_diff = [
        np.median(np.abs(errors_y[draw])) - np.median(np.abs(errors_y1[draw]))
        for draw in RNG.integers(0, len(errors_y), size=(4000, len(errors_y)))]
    diff_lo, diff_hi = np.percentile(median_abs_diff, [2.5, 97.5])
    # A CI spanning zero is "cannot tell", not a coin-flip guess -- see the
    # module docstring on why that is an acceptable and often correct answer.
    align = "+1" if diff_lo > 0 else ("0" if diff_hi < 0 else "cannot tell")
    return dict(n=len(idx), level=round(lvl[0], 1),
                level_ci=(round(lvl[1], 1), round(lvl[2], 1)),
                # fit0/fit1: typical |error| under each alignment. The SMALLER
                # one is the better fit; `d` is fit0 - fit1, so d > 0 favours y+1.
                fit0=round(float(np.median(np.abs(errors_y))), 1),
                fit1=round(float(np.median(np.abs(errors_y1))), 1),
                d=round(float(np.median(median_abs_diff)), 1),
                d_ci=(round(diff_lo, 1), round(diff_hi, 1)),
                align=align)


rows = []
for c in CROPS:
    e, l = diagnose(c, *EARLY), diagnose(c, *LATE)
    if not e or not l:
        continue
    rows.append(dict(crop=c, kharif=round(KHARIF_PCT.get(c, np.nan)),
                     rule="y" if rule_says(c) == 0 else "y+1",
                     E_level=e["level"], E_level_ci=str(e["level_ci"]),
                     E_fit0=e["fit0"], E_fit1=e["fit1"], E_d=e["d"],
                     E_d_ci=str(e["d_ci"]), E_align=e["align"],
                     L_level=l["level"], L_level_ci=str(l["level_ci"]),
                     L_fit0=l["fit0"], L_fit1=l["fit1"], L_d=l["d"],
                     L_d_ci=str(l["d_ci"]), L_align=l["align"]))
D = pd.DataFrame(rows).set_index("crop")

print("Q1 — LEVEL: median signed % difference under the offset FAO's RULE prescribes.")
print("     A large value is a coverage or definition problem, NOT an alignment problem.\n")
print(D[["kharif", "rule", "E_level", "E_level_ci", "L_level", "L_level_ci"]]
      .rename(columns={"E_level": "1998-2017 %", "E_level_ci": "CI",
                       "L_level": "2018-2022 %", "L_level_ci": "CI "}).to_string())

# %%
print("Q3 — ALIGNMENT: does offset +1 fit better than offset 0?")
print("     d = median|diff|@0  minus  median|diff|@+1.   d > 0 favours +1.")
print("     An answer is given ONLY where the bootstrap CI excludes zero.\n")
print(D[["kharif", "rule", "E_fit0", "E_fit1", "E_d", "E_d_ci", "E_align",
         "L_fit0", "L_fit1", "L_d", "L_d_ci", "L_align"]].to_string())

# %% [markdown]
# ### Reading this for wheat — the case that caused the confusion
#
# ```
#             median |diff| @0   @+1     d (= @0 − @+1)            verdict
# 1998–2017        2.7%         0.9%    +1.9 pp  CI [+0.3, +3.6]   +1 fits better
# 2018–2022       12.3%        13.2%    −0.8 pp  CI [−2.4, +7.9]   cannot tell
# ```
#
# * Wheat is **99.4% Rabi and 0.0% Kharif** — it is not mislabelled as anything.
# * In 1998–2017 the answer is decisive: **`+1` fits at 0.9% against 2.7%**. That is
#   exactly what FAO's rule prescribes for a crop harvested in April of *y+1*. There is
#   nothing anomalous about it.
# * In 2018–2022 **we cannot tell**, because our wheat sits **+13.2% above** FAOSTAT
#   (CI +8.9 to +14.2) and that level gap is larger than the alignment signal. The
#   "shift every year" verdict rests on 1998–2017 alone; the late years are silent.
#
# Rapeseed & mustard is the same shape. **Masoor carries a second, unrelated problem**,
# visible in Step 0: our series jumps 0.88 → 1.47 M ha at ag2006 while FAOSTAT's does
# not move. Before 2006 we sit 34–48% below FAOSTAT; after, within a few percent. That
# is a coverage break in our record and has nothing to do with year alignment.

# %%
for c in ("Masoor", "Rapeseed &Mustard"):
    m, f = pair(c)
    t = pd.DataFrame({"ours": m / 1e6, "FAO @y": f.reindex(m.index) / 1e6,
                      "FAO @y+1": f.shift(-1).reindex(m.index) / 1e6})
    t["% vs @y+1"] = (100 * (t["ours"] / t["FAO @y+1"] - 1)).round(1)
    print(f"===== {c} (M ha) =====")
    print(t.loc[2002:2010].round(2).to_string())
    print()

# %% [markdown]
# ### Step 1b — See it, per crop
#
# The tables above are hard to check by eye, so here is the same evidence drawn. For each
# crop, two panels:
#
# * **Left — the three series.** Ours in black; FAOSTAT plotted *twice*, once at year `y`
#   (blue dashed) and once at `y+1` (orange dotted). **Whichever coloured line the black
#   one sits on top of is the alignment that crop needs.**
# * **Right — the percentage difference under each alignment.** The line closer to zero
#   is the better join. A line that hugs zero and then departs is a change; two lines
#   that move together are telling you the alignment does not matter for that crop.
#
# Shaded blue = the early window, shaded red = the late window. The verdicts printed
# above each right-hand panel are the same bootstrap tests as the tables.

# %%
def dossier(crop, ax1, ax2):
    m, f = pair(crop)
    a = 100 * (m / f.reindex(m.index) - 1)
    b = 100 * (m / f.shift(-1).reindex(m.index) - 1)
    LINES['ours_ag'].plot(ax1, m.index, m.values / 1e6)
    LINES['fao_y'].plot(ax1, m.index, f.reindex(m.index).values / 1e6)
    LINES['fao_y1'].plot(ax1, m.index, f.shift(-1).reindex(m.index).values / 1e6)
    LINES['zero'].hline(ax2, 0)
    LINES['diff_y'].plot(ax2, a.index, a.values)
    LINES['diff_y1'].plot(ax2, b.index, b.values)
    for ax in (ax1, ax2):
        LINES['early_window'].vspan(ax, EARLY[0] - .5, EARLY[1] + .5)
        LINES['late_window'].vspan(ax, LATE[0] - .5, LATE[1] + .5)
        ax.tick_params(colors=MUTED)
    r = D.loc[crop]
    return (f"early: |diff| y {r.E_fit0}% vs y+1 {r.E_fit1}% -> {r.E_align} {r.E_d_ci}"
            f"   |   late: y {r.L_fit0}% vs y+1 {r.L_fit1}% -> {r.L_align} {r.L_d_ci}")


# Ordered by season only: `verdict` is not computed until Step 2, and this section
# deliberately sits BEFORE any verdict is formed.
ORDER = list(D.sort_values("kharif", ascending=False).index)
fig, axes = plt.subplots(len(ORDER), 2, figsize=(pc.W_FULL, 1.5 * len(ORDER)),
                         layout='constrained')   # diagnostic; long, one crop per row
for i, c in enumerate(ORDER):
    txt = dossier(c, axes[i, 0], axes[i, 1])
    axes[i, 0].set_title(f"{c}   ({int(D.loc[c,'kharif'])}% kharif · rule says "
                         f"{D.loc[c,'rule']})", loc="left", color=INK, fontweight="bold")
    axes[i, 0].set_ylabel("M ha", color=MUTED)
    axes[i, 1].set_ylabel("% diff", color=MUTED)
    axes[i, 1].set_title(txt, fontsize=pc.TICK_SIZE - 0.5, loc="left", color=INK)
axes[0, 0].legend(loc="best")
for ax in axes[-1]:
    ax.set_xlabel("our agricultural year", color=MUTED)
fig.suptitle("Left: black on blue = needs y; black on orange = needs y+1.   "
             "Right: the line nearer zero is the better join.", x=0.005, ha="left", color=INK)
plt.show()

# %% [markdown]
# **How to read four representative cases:**
#
# * **Castor seed** (99% kharif) — the clearest. On the left, black sits on the blue line
#   until about 2011, then on the orange one. On the right the two swap sides: blue hugs
#   zero early and blows out to ±30% late, orange does the reverse. Both windows are
#   decisive and they disagree. **This is a change.**
# * **Wheat** (0% kharif) — orange sits nearer zero for the whole early period and blue
#   is the noisy one; there is no crossover anywhere. After 2018 *both* lines climb to
#   +12–22% together, which is a level gap, not an alignment signal — that is why the
#   late window says "cannot tell". **Wheat needs `y+1` throughout, which is the rule.**
# * **Masoor** — both lines sit at −35 to −50% before 2006 and are indistinguishable from
#   each other, then jump to ~0 when our series steps up from 0.88 to 1.47 M ha. That
#   step is a **coverage break in our record**, and it makes the early window useless for
#   testing alignment. Nothing to do with years.
# * **Banana** — the two lines lie on top of each other at −50 to −70% throughout. The
#   alignment makes no difference because the two sources are not measuring the same
#   thing. **Undetermined here means "the question does not apply", not "we need more
#   data".**

# %% [markdown]
# ## Step 2 — Does the required alignment CHANGE within a crop?
#
# Only now, and only from the two windows already computed. A change is claimed when
# **both windows are decisive and they disagree**. Anything else is "no evidence of a
# change", which is not the same as evidence of no change.

# %%
def verdict(r):
    if r.E_align == "+1" and r.L_align == "0":
        return "CHANGES (+1 to 0)"
    if r.E_align == "0" and r.L_align == "+1":
        return "CHANGES (0 to +1)"
    if r.E_align == r.L_align == "+1":
        return "+1 in both windows"
    if r.E_align == r.L_align == "0":
        return "0 in both windows"
    known = [a for a in (r.E_align, r.L_align) if a != "cannot tell"]
    return f"only one window decisive ({known[0]})" if known else "no window decisive"


D["verdict"] = D.apply(verdict, axis=1)
D["matches_rule"] = np.where(
    D.verdict.str.startswith("CHANGES"), "changes - no single rule can match",
    np.where(D.verdict == "+1 in both windows",
             np.where(D.rule == "y+1", "yes", "NO - rule says y"),
             np.where(D.verdict == "0 in both windows",
                      np.where(D.rule == "y", "yes", "NO - rule says y+1"), "-")))
print(D[["kharif", "rule", "E_align", "L_align", "verdict", "matches_rule"]]
      .sort_values(["verdict", "kharif"], ascending=[True, False]).to_string())

# %% [markdown]
# ## Step 3 — Only now, the join instruction

# %%
def instruction(r):
    """A crop with ONE decisive window is not the same as a crop with none. Saying
    'undetermined' for both throws away the wheat result, which is decisive in
    1998-2017 and merely silent afterwards."""
    if r.verdict == "CHANGES (0 to +1)":
        return "y early, y+1 late"
    if r.verdict == "+1 in both windows":
        return "y+1 every year"
    if r.verdict == "0 in both windows":
        return "y every year"
    # Say WHICH window is silent. Asserting "late years untestable" when it is the
    # EARLY window that is silent is simply wrong, and sesamum is exactly that case.
    if r.verdict.startswith("only one window decisive"):
        if r.E_align != "cannot tell":
            return f"{'y+1' if r.E_align == '+1' else 'y'} early; late untestable"
        return f"{'y+1' if r.L_align == '+1' else 'y'} late; early untestable"
    return "undetermined"


# NB: the column is read as D["join_rule"], never D.join -- `.join` is a
# DataFrame METHOD, and attribute access returns the method, not the column.
D["join_rule"] = D.apply(instruction, axis=1)
print(D[["kharif", "rule", "verdict", "join_rule", "matches_rule"]]
      .sort_values(["join_rule", "kharif"], ascending=[True, False]).to_string())
print("\n\nCOUNTS")
print(D["join_rule"].value_counts().to_string())
# A crop that CHANGES departs from the rule in whichever window disagrees with it.
# Counting only never-changing crops as departures would hide the entire finding.
dep_rows = []
for c, r in D.iterrows():
    exp = 0 if r.rule == "y" else 1
    for lbl, al, win in (("early", r.E_align, EARLY), ("late", r.L_align, LATE)):
        if al == "cannot tell":
            continue
        need = 1 if al == "+1" else 0
        if need != exp:
            dep_rows.append(dict(crop=c, kharif=r.kharif,
                                 window=f"{lbl} {win[0]}-{win[1]}",
                                 rule_says=r.rule, data_needs="y+1" if need else "y"))
print("\nWINDOWS where the required join DEPARTS from FAO's published rule:")
print("   none" if not dep_rows
      else pd.DataFrame(dep_rows).set_index("crop").to_string())
ch = D[D.verdict.str.startswith("CHANGES")]
print("\nCrops where the alignment CHANGES within the record:")
print("   none" if ch.empty else ch[["kharif", "rule", "E_align", "L_align"]].to_string())

# %% [markdown]
# ## Step 4 — The figure
#
# Left: the join instruction. Right: whether it agrees with FAO's rule. **A Rabi crop
# needing `y+1` is the rule working and is not highlighted.**

# %%
# YR0, YR1 and DRAW_BREAK are set in the parameters cell at the top.
ORD = {"y early, y+1 late": 0, "y+1 every year": 1, "y every year": 2}   # row order: changers first
P = D.copy()
P["_o"] = P["join_rule"].map(lambda j: ORD.get(j, 3))
P = P.sort_values(["_o", "kharif"], ascending=[True, False])

fig, (a1, a2) = plt.subplots(1, 2, figsize=(pc.W_FULL, max(3.0, 0.22 * len(P)) + 0.6),
                             gridspec_kw={"width_ratios": [1.4, 1]}, sharey=True,
                             layout='constrained')
for i, (crop, r) in enumerate(P.iterrows()):
    exp = 0 if r.rule == "y" else 1
    if r.join_rule == "y early, y+1 late":
        need = {y: (1 if y >= DRAW_BREAK else 0) for y in range(YR0, YR1 + 1)}
    elif r.join_rule == "y+1 every year":
        need = {y: 1 for y in range(YR0, YR1 + 1)}
    elif r.join_rule == "y every year":
        need = {y: 0 for y in range(YR0, YR1 + 1)}
    elif r.join_rule.startswith("y+1 early"):
        need = {y: (1 if y <= EARLY[1] else None) for y in range(YR0, YR1 + 1)}
    elif r.join_rule.startswith("y early"):
        need = {y: (0 if y <= EARLY[1] else None) for y in range(YR0, YR1 + 1)}
    elif r.join_rule.startswith("y+1 late"):
        need = {y: (1 if y >= LATE[0] else None) for y in range(YR0, YR1 + 1)}
    elif r.join_rule.startswith("y late"):
        need = {y: (0 if y >= LATE[0] else None) for y in range(YR0, YR1 + 1)}
    else:
        need = None
    for y in range(YR0, YR1 + 1):
        v = None if need is None else need.get(y)
        a1.add_patch(plt.Rectangle(
            (y - 0.5, i - 0.40), 1, 0.80, edgecolor="#fcfcfb", lw=0.7, zorder=3,
            facecolor=C_UND if v is None else (C_YES if v else C_NO)))
        a2.add_patch(plt.Rectangle(
            (y - 0.5, i - 0.40), 1, 0.80, edgecolor="#fcfcfb", lw=0.7, zorder=3,
            facecolor=C_UND if v is None else (C_BAD if v != exp else "#dfe7f2")))
    a1.text(YR1 + 1.2, i, r.join_rule, va="center", fontsize=pc.TICK_SIZE - 0.5,
            color=INK if r.join_rule != "undetermined" else MUTED)
    a2.text(YR1 + 1.2, i, f"rule says {r.rule}", va="center", fontsize=pc.TICK_SIZE - 0.5, color=MUTED)
for ax, ttl in ((a1, "Join instruction: which FAOSTAT year matches ours"),
                (a2, "Does that agree with FAO's published rule?")):
    ax.set_xlim(YR0 - 0.5, YR1 + 10)
    ax.set_ylim(len(P) - 0.4, -0.8)
    ax.set_xticks(range(YR0, YR1 + 1, 4))
    ax.grid(False)
    ax.tick_params(colors=MUTED)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("our agricultural year", color=MUTED)
    ax.set_title(ttl, color=INK, loc="left", pad=26)
a1.set_yticks(range(len(P)))
a1.set_yticklabels([f"{crop_label(SOURCE_TO_SLUG[c])}  ({int(P.loc[c, 'kharif'])}% kharif)"
                    for c in P.index])
a1.legend([plt.Rectangle((0, 0), 1, 1, facecolor=C_NO),
           plt.Rectangle((0, 0), 1, 1, facecolor=C_YES),
           plt.Rectangle((0, 0), 1, 1, facecolor=C_UND)],
          ["match to FAOSTAT y", "match to FAOSTAT y+1", "not determined by the data"],
          ncol=3, loc="lower left",
          bbox_to_anchor=(0, 1.01, 1, 0.1), mode="expand", borderaxespad=0)
a2.legend([plt.Rectangle((0, 0), 1, 1, facecolor="#dfe7f2"),
           plt.Rectangle((0, 0), 1, 1, facecolor=C_BAD),
           plt.Rectangle((0, 0), 1, 1, facecolor=C_UND)],
          ["matches the rule", "DEPARTS from the rule", "not determined"],
          ncol=3, loc="lower left",
          bbox_to_anchor=(0, 1.01, 1, 0.1), mode="expand", borderaxespad=0)
pc.save_figure(fig, "fig_faostat_year_alignment")
print("NOTE: crops that change are drawn switching at "
      f"{DRAW_BREAK}, a DRAWING CONVENTION. The break year is not identified to better "
      "than a few years and no single date is claimed.")
plt.show()

# %% [markdown]
# ## Step 4b — Supplement: FAOSTAT taken at face value, and the marks the main grids carry
#
# A user of the released product and of FAOSTAT's file would join the two on
# year, since both say they give the harvest year. These grids draw exactly that:
# this record by harvest year (black) against FAOSTAT at its published label
# (green). For the crops the test below marks, a dark dotted copy of FAOSTAT
# moved one year earlier is added; where it sits on the black line, FAOSTAT's
# label is a year later than the harvest this record dates. Note the axis: this
# record's year is the harvest year, so a crop's Rabi and Summer harvests fall
# one year later here than on the agricultural-year axis of the main grids, and
# mixed-season crops (sorghum, sesamum) look different from there for that
# reason, not because of the data.
#
# The dagger in a panel title marks a crop for which, in the late window, the
# one-year-earlier copy fits our series better than the label itself (paired
# bootstrap on |% error|, interval excluding zero; area only, applied to both
# grids). The same marks go to a JSON sidecar that the paper's national
# comparison grids (`figures/fig06_icrisat_comparison.py`) read, so the two
# figures cannot disagree. Nothing is corrected here; the point is to show where
# a face-value join is a year off.

# %%
import json  # noqa: E402

_agg = pd.read_csv(STATS_AGG, usecols=["year", "season", "variable", "value"])
OURS_HY = ours_national_harvest_year(_agg).set_index(["crop", "year"]).sort_index()
FAO_SLUG = {c: SOURCE_TO_SLUG[c] for c in sorted(set(fao.crop)) if c in SOURCE_TO_SLUG}
SLUG_SRC = {v: k for k, v in FAO_SLUG.items()}
FAO_COL = {"area": "area", "production": "prod"}      # the FAOSTAT frame's column for each variable


def face_value_test(slug, lo, hi, var="area"):
    """In HARVEST-year terms: does FAOSTAT(Y+1) fit our year Y better than FAOSTAT(Y)?

    Returns 'shifted' (FAOSTAT's label runs a year later than our harvest year),
    'aligned', or 'undetermined' (interval spans zero, or fewer than 4 paired
    years). Same paired bootstrap as diagnose(), on the product's totals.
    """
    if slug not in OURS_HY.index.get_level_values("crop"):
        return "undetermined"
    o = OURS_HY.loc[slug][var].dropna()
    o = o[(o.index >= lo) & (o.index <= hi) & (o > AREA_FLOOR_HA)]
    f = fao[fao.crop == SLUG_SRC[slug]].set_index("ag")[FAO_COL[var]].dropna().sort_index()
    f = f[f > AREA_FLOOR_HA]
    e0 = (100 * (o / f.reindex(o.index) - 1)).dropna()               # FAOSTAT(Y) against our Y
    e1 = (100 * (o / f.shift(-1).reindex(o.index) - 1)).dropna()     # FAOSTAT(Y+1) against our Y
    idx = e0.index.intersection(e1.index)
    if len(idx) < 4:
        return "undetermined"
    a, b = np.abs(e0[idx].values), np.abs(e1[idx].values)
    diffs = [np.median(a[draw]) - np.median(b[draw])
             for draw in RNG.integers(0, len(idx), size=(4000, len(idx)))]
    lo_ci, hi_ci = np.percentile(diffs, [2.5, 97.5])
    return "shifted" if lo_ci > 0 else ("aligned" if hi_ci < 0 else "undetermined")


FLAGS = {}
for src_name, slug in sorted(FAO_SLUG.items(), key=lambda kv: kv[1]):
    early, late = face_value_test(slug, *EARLY), face_value_test(slug, *LATE)
    if late == "shifted":
        kind = ("throughout" if early == "shifted"
                else "since about 2016" if early == "aligned"
                else "late window only; early undetermined")
    else:
        kind = None
    FLAGS[slug] = {"crop": src_name, "early": early, "late": late, "mark": late == "shifted", "kind": kind}

SHIFT_FLAGS_JSON.parent.mkdir(parents=True, exist_ok=True)
SHIFT_FLAGS_JSON.write_text(json.dumps({
    "meaning": "mark = in the LATE window FAOSTAT's year label is one year later than this record's "
               "harvest year (FAOSTAT(Y+1) fits our harvest year Y better than FAOSTAT(Y); paired "
               "bootstrap on |% area error|, 95% interval excluding zero)",
    "windows": {"early": list(EARLY), "late": list(LATE)},
    "crops": FLAGS}, indent=2) + "\n")
print(f"wrote {SHIFT_FLAGS_JSON}")
print(pd.DataFrame(FLAGS).T[["crop", "early", "late", "mark", "kind"]].to_string())


def plot_face_value_grid(var, name, ylabel, scale=1e6):
    """This record by harvest year (black) vs FAOSTAT at its own label (green), no shift,
    with FAOSTAT moved one year earlier drawn faint and dotted. Same panels and order as
    the paper's national grids; daggers from FLAGS."""
    lo, hi = 1998, int(OURS_HY.index.get_level_values("year").max())
    slugs = comparison_grid_order(FAO_SLUG.values())
    mark_fao = LINES['fao_published'].show                     # the daggers belong to the FAOSTAT line
    fig, axes = pc.crop_grid(slugs, ncol=GRID_NCOL, width=GRID_WIDTH, panel_h=GRID_PANEL_H,
                             ylabel=ylabel,
                             title_fn=lambda s: crop_label(s) + (DAGGER if mark_fao and FLAGS[s]["mark"] else ""))
    for slug, ax in axes.items():
        drawn = []
        f = fao[fao.crop == SLUG_SRC[slug]].set_index("ag")[FAO_COL[var]].dropna().sort_index()
        f_in = f[(f.index >= lo) & (f.index <= hi)]
        if len(f_in):
            drawn.append(LINES['fao_published'].plot(ax, f_in.index, f_in.values / scale))
        fs = f.copy(); fs.index = fs.index - 1                      # FAOSTAT's Y+1 value drawn at Y
        fs = fs[(fs.index >= lo) & (fs.index <= hi)]
        if len(fs) and FLAGS[slug]["mark"]:                        # only where the shift is claimed
            LINES['fao_shifted'].plot(ax, fs.index, fs.values / scale)   # not in `drawn`: the axis fits the published series
        if slug in OURS_HY.index.get_level_values("crop"):
            o = OURS_HY.loc[slug][var].dropna()
            o = o[(o.index >= lo) & (o.index <= hi)]
            drawn.append(LINES['ours_hy'].plot(ax, o.index, o.values / scale))
            ref = o[(o.index >= REF_WINDOW[0]) & (o.index <= REF_WINDOW[1])]
            level = (ref.mean() if len(ref) else o.mean()) / scale
        else:
            level = f_in.mean() / scale if len(f_in) else 1.0   # data, not what is drawn
        pc.comparison_ylim(ax, *drawn)                          # hidden lines (None) are skipped
        pc.discrepancy_scale_bar(ax, level, line=LINES['scale'], **SCALE_BAR)
        ax.set_xlim(lo - 0.5, hi + 0.5)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=4))
    note = [(pc.Line(None).handle(ls="none"),
             f"{DAGGER} FAOSTAT's label is one year later than this record's harvest year "
             f"in {LATE[0]}\u2013{LATE[1]}")] if mark_fao else []
    pc.figure_legend(fig, axes.values(), LINES, extra=note, loc=SUPP_LEGEND_LOC, ncol=2)   # all panels: the shifted line is on a few
    pc.save_figure(fig, name, lines=LINES)                          # + the manuscript copy (PAPER_FIGURES)
    plt.show()


plot_face_value_grid("area", "fig_faostat_face_value_area", "Area (Mha)")
plot_face_value_grid("production", "fig_faostat_face_value_production", "Production (Mt)")

# %% [markdown]
# ## Step 5 — What can and cannot be said
#
# **Can be said:**
#
# * The required join is **not the same for every crop**, and for some Kharif crops it is
#   not the same across the record. Anyone joining this dataset to FAOSTAT on year needs
#   the map in Step 4.
# * For **Rabi and long-duration crops, `y+1` is what FAO's own rule prescribes**, and
#   where the data is decisive it confirms the rule. This is not an anomaly.
# * **Level and alignment are different problems.** Several crops have level differences
#   of 30–70% that make their alignment untestable, and masoor has a coverage break at
#   ag2006 that is nothing to do with years.
#
# **Cannot be said, and is not claimed anywhere above:**
#
# * Any single break year, to better than a few years.
# * That a common change happened in one particular year.
# * Any mechanism. No FAO documentation records a change; FAOSTAT's flags stay
#   "official" across the record and its item codes are stable.
# * Anything at all about the crops marked undetermined.
#
# **The one test that would settle the mechanism**, not run here: whether other July–June
# reporting countries (Bangladesh, Pakistan, Nepal) show the same behaviour in FAOSTAT.
