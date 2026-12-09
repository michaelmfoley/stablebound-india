"""Shared style for every figure: one font, one set of sizes, one palette, one set of widths.

WHY THIS IS A MODULE AND NOT COPIED INTO EACH FIGURE
-----------------------------------------------------
Several of these figures sit side by side on a printed page. If each script set
its own fonts and canvas size, two figures of the same quantity would print at
different font sizes, and a reader would reasonably assume the difference meant
something. Keeping the values in one file makes that impossible. Importing this
module APPLIES the style as a side effect (``setup_style()`` runs at the bottom).
Import it before creating any figure; never call ``plt.rcParams.update`` in a
notebook.

THE ONE RULE ABOUT SIZE
-----------------------
A figure is drawn at the width it is placed at in the manuscript and the
manuscript never scales it. Copernicus columns are 8.3 cm (single), 12 cm
(mid) and 17 cm (full text width, 17.7 cm available). ``W_SINGLE``, ``W_MID``
and ``W_FULL`` below are those widths in inches; every ``figsize`` uses one of
them, and ``\\includegraphics[width=...]`` in the .tex names the same width. That
is what makes an 8 pt label print at 8 pt in every figure.
``tests/test_figure_dims.py`` checks the rendered PNGs against ``PAPER_FIGURES``.

THE COLOUR ROLES, WHICH CARRY MEANING
-------------------------------------
    C_OURS   black  this record (the stable-boundary product), in every figure
    C_NAIVE  red    naive name matching, the approach the paper critiques
    C_REF    blue   an external reference: ICRISAT, FAOSTAT
    C_SEAM   grey   guides: seams, thresholds, the 10% scale bar
The orange-to-dark-red ramp (``C_NEWCHILD`` .. ``C_NAMEKEEP3``) shades districts
by how many splits they have been through; ``CROP_COLORS`` is the categorical
palette for lines keyed by crop; ``SEASON_COLORS`` for seasons.

======================================================================
KNOBS -- the numbers a user might change, and what moves when they do
======================================================================
FONT_FAMILY      first choice is Avenir Next (the manuscript's face); the chain falls
                 back to Avenir, Helvetica, Arial, DejaVu Sans on machines that
                 lack it, and save_figure() warns when that happens.
FONT_WEIGHT      'normal' or 'medium'. Medium reads better at 7 pt on 300 dpi
                 PNG; normal is lighter on the vector PDF. Applies to all text.
FONT_SIZE        8 pt base: axis labels, legend titles. Raising it above 8 makes
                 the 4-column crop grids' panel titles collide.
TICK_SIZE        7 pt tick labels and legend entries.
TITLE_SIZE       8 pt panel/crop titles (there are no figure titles: captions
                 carry them).
PANEL_LABEL_SIZE 9 pt bold a), b), c).
GRID             'none', 'y' or 'xy': light guide lines behind the data.
LINE_OURS etc.   line widths; markers on the reference line are 2.5 pt.
DPI              300 for PNG. The PDF is vector; the journal gets the PDF.
FONT_DIR         where per-face .ttf files live (see setup_fonts()).

ONE SWITCH PER LINE
-------------------
Every notebook declares a ``LINES`` dict of ``Line`` objects in its parameters
cell and draws through them (``LINES[key].plot(ax, x, y)``). ``show=False``
hides a line everywhere that notebook draws it; the other fields restyle it.
``figure_legend`` builds one legend from what was actually drawn;
``lines_table`` prints what a notebook can toggle. See ``Line``.
"""

from __future__ import annotations

import math
import shutil
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib import font_manager as fm
from matplotlib import transforms as mtransforms

# ── Widths (inches) ─────────────────────────────────────────────────────────
CM = 1 / 2.54
W_SINGLE = 8.3 * CM    # one column
W_MID = 12.0 * CM      # the width most paper figures are placed at
W_FULL = 17.0 * CM     # full text width (Copernicus allows 17.7)
# Old names, kept so nothing outside this module breaks; new code uses W_*.
SINGLE_COL = W_SINGLE
DOUBLE_COL = W_FULL
DPI = 300

# ── Fonts ───────────────────────────────────────────────────────────────────
FONT_FAMILY = ['Avenir Next', 'Avenir', 'Helvetica', 'Arial', 'DejaVu Sans']
FONT_WEIGHT = 'medium'      # 'normal' | 'medium'   (see KNOBS)
FONT_SIZE = 8
TICK_SIZE = 7
TITLE_SIZE = 8
PANEL_LABEL_SIZE = 9
GRID = 'none'               # 'none' | 'y' | 'xy'   (the manuscript's setting: none)
#: Per-face font files. macOS ships Avenir Next as one .ttc collection and
#: matplotlib can only read the first face of a collection (Bold), so the faces
#: are split into single .ttf files here (gitignored, machine-local). To
#: (re)create them:  python figures/_plot_config.py --split-fonts
FONT_DIR = Path(__file__).resolve().parent / "_fonts"

# ── Line weights ────────────────────────────────────────────────────────────
LINE_OURS = 1.4
LINE_REF = 1.2
LINE_NAIVE = 1.4
LINE_GUIDE = 0.8
MARKER_REF = 2.5

# ── Colour roles ────────────────────────────────────────────────────────────
C_OURS = "black"        # this record (stable boundary)
C_NAIVE = "#d62728"     # red — naive name matching
C_REF = "#1f77b4"       # blue — the first external reference on a panel (ICRISAT)
C_REF2 = "#009E73"      # green — a second reference on the same panel (FAOSTAT)
C_SEAM = "0.55"         # grey — seams, thresholds, scale bars
LINE_FRAME = 0.8        # thin dashed black: this record restricted to a reference's footprint
C_STABLE = C_OURS       # old name; the stable product is now drawn in black
C_SPLIT = "#d62728"     # red — vertical marker at a split year
C_FILL = "#d62728"      # red — fill between the naive and stable series
C_GREY = "#cccccc"      # light grey — districts unaffected by any split

# Sequential ramp: how many splits a district has been through.
C_NEWCHILD = "#fdd49e"   # light orange — new child district, no prior history
C_NAMEKEEP1 = "#ef6548"  # orange-red — one split, kept the parent's name
C_NAMEKEEP2 = "#d7301f"  # dark red — two splits, kept the name
C_NAMEKEEP3 = "#990000"  # very dark red — three or more splits

#: Categorical palette for lines keyed by crop (Okabe–Ito, colour-blind safe).
CROP_COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9",
               "#D55E00", "#F0E442", "#000000"]
#: One colour per season, used wherever seasons are drawn.
SEASON_COLORS = {
    "Kharif": "#D55E00", "Rabi": "#009E73", "Summer": "#E69F00",
    "Autumn": "#B07C2A", "Winter": "#56B4E9", "Whole Year": "#7570B3",
    "Total Year": "#7570B3",
}

# ── Paper figures: source name -> (manuscript file name, width) ─────────────
#: Every figure that appears in the manuscript, keyed by the name the notebook
#: saves it under. save_figure() copies the PNG and PDF to the manuscript name
#: inside out/figures; the width is what tests/test_figure_dims.py checks.
PAPER_FIGURES = {
    "part1_case_study_amritsar":         ("part1_case_study_amritsar", W_MID),
    "fig04_temporal_coverage":           ("DistrictReporting", W_MID),
    "fig03b_top_crops_seasons":          ("SeasonalBreakdown", W_MID),
    "chhattisgarh_network":              ("chhattisgarh_network", W_FULL),
    "part0_split_overview_map":          ("Split_overview_map", W_MID),
    "fig_national_area":                 ("ICRISAT_area_comparison", W_FULL),
    "fig_national_production":           ("ICRISAT_production_comparison", W_FULL),
    "fig_national_yield":                ("ICRISAT_yield_comparison", W_FULL),      # Supplement
    "breakpoint_enrichment_sensitivity": ("breakpoint_enrichment_sensitivity", W_MID),
    "BreakpointRate":                    ("BreakpointRate", W_SINGLE),
    # Supplement: FAOSTAT at the year it publishes, on the harvest year (analysis/national_comparison.py)
    "fig_faostat_area":                  ("FAOSTAT_area", W_FULL),
    "fig_faostat_production":            ("FAOSTAT_production", W_FULL),
    "fig_faostat_yield":                 ("FAOSTAT_yield", W_FULL),
    # --- comparison split (begin, 2026-11-22) --- the ICRISAT district comparison and the appendix
    # grids that overlay ICRISAT and FAOSTAT (analysis/icrisat_comparison.py, analysis/national_comparison.py)
    "ICRISAT_ECDF":                      ("ICRISAT_ECDF", W_SINGLE),
    "fig_comparison_area":               ("Comparison_area", W_FULL),
    "fig_comparison_production":         ("Comparison_production", W_FULL),
    "fig_faostat_year_tiles":            ("FAOSTAT_year_tiles", W_FULL),
    # --- comparison split (end) ---
    # The stable boundary product on the map (figures/fig11_stable_boundary_map.py)
    "fig11_stable_boundary_map":         ("StableBoundaryMap", W_MID),     # placed at 0.7 of the text width
    # Data points and polygons for every base year (figures/fig12_base_year_tradeoff.py)
    "fig12_base_year_tradeoff":          ("BaseYearTradeoff", W_MID),
    # One state close up: present-day districts beside the stable polygons that unite them (figures/fig13_rajasthan_merge_schematic.py)
    "fig13_rajasthan_merge_schematic":   ("StableBoundaryRajasthan", W_MID),
}

#: Where figures land: out/figures under the repo root.
FIG_DIR = Path(__file__).resolve().parents[1] / "out" / "figures"


# ── Fonts ───────────────────────────────────────────────────────────────────
def setup_fonts() -> None:
    """Register the per-face font files in FONT_DIR, if any, with matplotlib."""
    if FONT_DIR.is_dir():
        for path in sorted(FONT_DIR.glob("*.[ot]tf")):
            fm.fontManager.addfont(str(path))


def resolved_font() -> str:
    """The font file matplotlib will actually use for body text."""
    return fm.findfont(fm.FontProperties(family=FONT_FAMILY, weight=FONT_WEIGHT))


_warned_font = False


def _warn_if_fallback() -> None:
    global _warned_font
    if _warned_font:
        return
    _warned_font = True
    path = resolved_font()
    want = FONT_FAMILY[0].replace(" ", "")
    if want.lower() not in Path(path).name.replace(" ", "").lower():
        warnings.warn(
            f"figures are rendering with {Path(path).name}, not {FONT_FAMILY[0]}: "
            f"label widths will differ from the manuscript's renders. Run "
            f"`python figures/_plot_config.py --split-fonts` on a Mac, or install "
            f"the font.", UserWarning, stacklevel=3)


def split_fonts(source: str | Path = "/System/Library/Fonts/Avenir Next.ttc") -> list[Path]:
    """Split a .ttc collection into per-face .ttf files under FONT_DIR (macOS)."""
    from fontTools.ttLib import TTCollection  # dependency of matplotlib
    FONT_DIR.mkdir(exist_ok=True)
    written = []
    for face in TTCollection(str(source)).fonts:
        ps_name = face["name"].getDebugName(6)
        target = FONT_DIR / f"{ps_name}.ttf"
        face.save(str(target))
        written.append(target)
    return written


# ── Style ───────────────────────────────────────────────────────────────────
def setup_style() -> None:
    """Apply the paper's matplotlib style globally.

    Called automatically on import. Exposed so a notebook that has reset
    rcParams (or called ``plt.style.use``) can restore it without reimporting.
    """
    setup_fonts()
    mpl.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': FONT_FAMILY,
        'font.weight': FONT_WEIGHT,
        'font.size': FONT_SIZE,
        'axes.titlesize': TITLE_SIZE,
        'axes.titleweight': FONT_WEIGHT,
        'axes.labelsize': FONT_SIZE,
        'axes.labelweight': FONT_WEIGHT,
        'xtick.labelsize': TICK_SIZE,
        'ytick.labelsize': TICK_SIZE,
        'legend.fontsize': TICK_SIZE,
        'legend.title_fontsize': FONT_SIZE,
        'legend.frameon': False,
        'figure.titlesize': FONT_SIZE,
        'figure.titleweight': FONT_WEIGHT,
        # Math text in the same face where it has the glyph (numbers, R^2), with
        # STIX Sans filling in the Greek Avenir lacks (tau in fig08).
        'mathtext.fontset': 'custom',
        'mathtext.rm': FONT_FAMILY[0],
        'mathtext.it': f'{FONT_FAMILY[0]}:italic',
        'mathtext.bf': f'{FONT_FAMILY[0]}:bold',
        'mathtext.fallback': 'stixsans',
        # Axes: no top/right spines; thin lines; light grid behind the data.
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.linewidth': 0.6,
        'axes.grid': GRID != 'none',
        'axes.grid.axis': 'both' if GRID == 'xy' else 'y',
        'axes.axisbelow': True,
        'grid.linewidth': 0.4,
        'grid.alpha': 0.3,
        'grid.color': '0.5',
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
        'xtick.major.size': 2.5,
        'ytick.major.size': 2.5,
        'xtick.direction': 'out',
        'ytick.direction': 'out',
        'lines.linewidth': LINE_OURS,
        'lines.markersize': MARKER_REF,
        # Output. Type 42 embeds real TrueType text in the PDF (editable, and
        # what the journal wants); the default Type 3 turns text into outlines.
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'figure.dpi': DPI,
        'savefig.dpi': DPI,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.02,
    })


# ── Helpers used by more than one figure ────────────────────────────────────
def panel_label(ax, letter: str, x: float = -0.12, y: float = 1.02) -> None:
    """Bold panel letter ('a', 'b', ...) at the same offset in every figure."""
    ax.text(x, y, f"{letter})", transform=ax.transAxes, fontsize=PANEL_LABEL_SIZE,
            fontweight='bold', va='bottom', ha='left')


# ── One switch per drawn series ─────────────────────────────────────────────
#: Line2D properties a Line carries; Patch (fill/bar/span) properties are the
#: subset without marker fields.
_LINE_KEYS = ('color', 'lw', 'ls', 'marker', 'ms', 'alpha', 'zorder')
_PATCH_KEYS = ('color', 'lw', 'ls', 'alpha', 'zorder')


@dataclass
class Line:
    """Style and on/off switch for one drawn series or guide.

    Every notebook declares one ``LINES`` dict of these in its parameters cell
    and draws through them::

        LINES = {'ours': Line('this record', color=C_OURS, lw=LINE_OURS),
                 'seam': Line(None, color=C_SEAM, ls=':')}          # None: no legend entry
        LINES['ours'].plot(ax, years, values)                       # a series
        LINES['seam'].vline(ax, 2017.5)                             # a guide

    Set ``show = False`` to hide a line everywhere the notebook draws it; edit
    the other fields to restyle it. The geometry (plot, scatter, fill, bar,
    vline, ...) is chosen by the method called, so nothing typed here can send
    data to the wrong call. Fields left ``None`` are not passed to matplotlib
    and fall back to rcParams (a ``color=None`` line takes the colour cycle).
    ``extra`` is the escape hatch for any other matplotlib keyword
    (``markeredgecolor``, ``hatch``, ``width`` for bars, ...).

    The drawing methods return the y-values they plotted, as a float array, or
    ``None`` when hidden, so a call site can keep a list of what is on the axes
    for ``comparison_ylim``; test the result with ``is not None``, never for
    truth. ``vline``/``hline``/``vspan`` return nothing: guides never set an axis.
    Anything that refers to a line (a label at its end, a note beside it) must be
    gated by the caller on that return value: hiding a line hides the artist,
    not its dependants.
    """
    label: str | None
    color: str | None = None
    lw: float | None = None
    ls: str | tuple | None = None
    marker: str | None = None
    ms: float | None = None
    alpha: float | None = None
    zorder: float | None = None
    show: bool = True
    extra: dict = field(default_factory=dict)

    def _kw(self, keys, over: dict) -> dict:
        over = dict(over)
        label = over.pop('label', self.label)
        kw = {k: getattr(self, k) for k in keys}
        kw.update(self.extra)
        kw.update(over)
        kw = {k: v for k, v in kw.items() if v is not None}
        kw['label'] = label if label is not None else '_nolegend_'
        return kw

    def plot(self, ax, x, y, **over):
        """Draw ``y`` against ``x`` as a line. Returns y as plotted, or None when hidden."""
        if not self.show:
            return None
        ax.plot(x, y, **self._kw(_LINE_KEYS, over))
        return np.asarray(y, dtype=float)

    def scatter(self, ax, x, y, **over):
        """Points only. ``ms`` (pt) becomes scatter's ``s`` (pt²); ``lw`` its edge width."""
        if not self.show:
            return None
        kw = self._kw(_LINE_KEYS, over)
        kw.pop('ls', None)
        ms = kw.pop('ms', None)
        kw.setdefault('s', (ms if ms is not None else MARKER_REF) ** 2)
        if 'lw' in kw:
            kw['linewidths'] = kw.pop('lw')
        ax.scatter(x, y, **kw)
        return np.asarray(y, dtype=float)

    def fill(self, ax, x, y1, y2=0, **over):
        """A band between ``y1`` and ``y2`` (fill_between). Returns both edges, concatenated."""
        if not self.show:
            return None
        ax.fill_between(x, y1, y2, **self._kw(_PATCH_KEYS, over))
        return np.concatenate([np.ravel(np.asarray(y1, dtype=float)),
                               np.ravel(np.asarray(y2, dtype=float))])

    def bar(self, ax, x, height, **over):
        if not self.show:
            return None
        ax.bar(x, height, **self._kw(_PATCH_KEYS, over))
        return np.asarray(height, dtype=float)

    def barh(self, ax, y, width, **over):
        if not self.show:
            return None
        ax.barh(y, width, **self._kw(_PATCH_KEYS, over))
        return np.asarray(width, dtype=float)

    def vline(self, ax, x, **over) -> None:
        if self.show:
            ax.axvline(x, **self._kw(_LINE_KEYS, over))

    def hline(self, ax, y, **over) -> None:
        if self.show:
            ax.axhline(y, **self._kw(_LINE_KEYS, over))

    def vspan(self, ax, x0, x1, **over) -> None:
        if self.show:
            ax.axvspan(x0, x1, **self._kw(_PATCH_KEYS, over))

    def handle(self, **over):
        """A legend proxy in this style, for the few legends that are built by hand."""
        from matplotlib.lines import Line2D
        return Line2D([], [], **self._kw(_LINE_KEYS, over))


def figure_legend(target, axes, lines: dict, extra=(), **kw):
    """One legend from the artist labels on several axes.

    Labels are collected from every axes in ``axes`` and de-duplicated, ordered
    as the ``lines`` dict is ordered (then any other label in draw order, e.g. a
    per-crop family), then the ``(handle, label)`` pairs in ``extra`` (a
    footnote proxy). Hidden lines drew nothing, so they cannot appear.
    ``target`` is the Figure (legend outside the panels) or an Axes.
    """
    found = {}
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            found.setdefault(label, handle)
    first = [ln.label for ln in lines.values() if ln.label in found]
    ordered = list(dict.fromkeys(first + [l for l in found if l not in first]))
    handles = [found[l] for l in ordered] + [h for h, _ in extra]
    labels = ordered + [l for _, l in extra]
    return target.legend(handles, labels, **kw)


def lines_table(lines: dict) -> None:
    """Print what a notebook can toggle: one row per Line, with its switch and style."""
    header = ('key', 'label', 'show', 'color', 'lw', 'ls', 'marker')
    rows = [(k, ln.label or '-', 'on' if ln.show else 'OFF', str(ln.color), str(ln.lw),
             str(ln.ls), ln.marker or '-') for k, ln in lines.items()]
    widths = [max(len(str(r[i])) for r in rows + [header]) for i in range(len(header))]
    fmt = '  '.join(f'{{:<{w}}}' for w in widths)
    print("Lines in this notebook -- LINES[key].show = False hides one; edit the fields to restyle:")
    print('  ' + fmt.format(*header))
    for row in rows:
        print('  ' + fmt.format(*row))


def comparison_ylim(ax, *series, pad: float = 0.10) -> tuple[float, float]:
    """Data-ranged y-axis: the extent of every series given, with ``pad`` of that
    range added above and below (the lower limit never goes below zero).

    This is the rule behind every comparison grid. Each panel shows its own
    variance structure, which a zero-based axis flattens for a large, steady
    crop; the price is that a gap between two lines no longer reads as a share
    of the level, which is what the 10% bar (``discrepancy_scale_bar``) is for.
    Returns (min, max) of the data. ``None`` entries (what a hidden ``Line``
    returns) are skipped, so the axis fits what is shown.
    """
    vals = [float(v) for s in series if s is not None for v in getattr(s, "values", s)
            if v is not None and math.isfinite(float(v))]
    if not vals:
        ax.set_ylim(0, 1.1)
        return 0.0, 1.0
    lo, hi = min(vals), max(vals)
    span = (hi - lo) or abs(hi) or 1.0
    ax.set_ylim(max(0.0, lo - pad * span), hi + pad * span)
    return lo, hi


def discrepancy_scale_bar(ax, level: float, frac: float = 0.10, loc: str = 'right strip',
                          label: str | None = None, color: str = C_SEAM,
                          line: 'Line | None' = None) -> None:
    """A short vertical bar showing what a ``frac`` discrepancy looks like.

    ``level`` is the reference series' mean (ICRISAT or FAOSTAT over the overlap);
    the bar is ``frac * level`` tall in data units, so a reader can compare any
    visible gap with it at a glance. Anchored in axes fraction (``loc``), so it
    sits in the same place in every panel. Call AFTER setting the y-limits.
    The default, ``'right strip'``, centres the bar vertically near the right
    edge, with its label on its left: the caller extends the x-axis by a few
    empty years beyond the data so the bar never sits on a line, and with a
    data-ranged axis the bar may run past the top or bottom of the panel, which
    is the honest reading (the whole panel is then less than one bar). The
    corner placements (``'lower left'`` etc.) remain for zero-based panels.
    ``line`` is the notebook's ``Line`` for the bar: its ``show`` switch and its
    colour apply; ``frac`` and ``loc`` are placement and stay with the caller.
    """
    if line is not None:
        if not line.show:
            return
        if line.color is not None:
            color = line.color
    strip = loc == 'right strip'
    x_frac = 0.955 if strip else (0.05 if 'left' in loc else 0.95)
    y_frac = 0.5 if strip else (0.82 if 'upper' in loc else 0.16)
    height = frac * level
    ylo, yhi = ax.get_ylim()
    y0 = ylo + y_frac * (yhi - ylo) - height / 2
    trans = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
    cap = 0.012
    ax.plot([x_frac, x_frac], [y0, y0 + height], color=color, lw=1.0,
            transform=trans, solid_capstyle='butt', zorder=4, clip_on=False)
    for yy in (y0, y0 + height):
        ax.plot([x_frac - cap, x_frac + cap], [yy, yy], color=color, lw=0.8,
                transform=trans, zorder=4, clip_on=False)
    text = f"{frac:.0%}" if label is None else label
    if strip:
        # The label sits above the bar's top cap, centred on it, so it never reaches
        # back into the data; the strip is only a few years wide.
        ax.text(x_frac, y0 + height, text, transform=trans, color=color, fontsize=TICK_SIZE - 0.5,
                va='bottom', ha='center', zorder=4, clip_on=False)
        return
    on_left = 'left' in loc
    dx = 0.03 if on_left else -0.03
    ax.text(x_frac + dx, y0 + height / 2, text, transform=trans, color=color,
            fontsize=TICK_SIZE - 0.5, va='center',
            ha='left' if on_left else 'right', zorder=4, clip_on=False)


def crop_grid(slugs, ncol: int = 4, width: float = W_FULL, panel_h: float = 1.15,
              ylabel: str | None = None, title_fn=None):
    """A grid of one panel per crop, in the given order, titled with printed names.

    Returns ``(fig, axes)`` where ``axes`` is a dict slug -> Axes. Unused panels
    are hidden. Panel titles come from ``_crops.display`` unless ``title_fn`` is
    given. Both ICRISAT grids and the FAOSTAT grid go through here, so the same
    crop lands in the same panel of every comparison figure.
    """
    import matplotlib.pyplot as plt
    from _crops import display
    slugs = list(slugs)
    nrow = math.ceil(len(slugs) / ncol)
    fig, ax_arr = plt.subplots(nrow, ncol, figsize=(width, panel_h * nrow + 0.3),
                               squeeze=False, layout='constrained')
    axes = {}
    for ax, slug in zip(ax_arr.flat, slugs):
        ax.set_title((title_fn or display)(slug), loc='left', pad=2)
        axes[slug] = ax
    for ax in ax_arr.flat[len(slugs):]:
        ax.set_visible(False)
    if ylabel:
        fig.supylabel(ylabel, fontsize=FONT_SIZE)
    return fig, axes


def save_figure(fig, name: str, formats=('pdf', 'png'), fig_dir=None,
                paper_name: str | None = None, lines: dict | None = None) -> None:
    """Save a figure into out/figures, once per format, and copy it to its paper name.

    Both formats are wanted: the PDF is vector and goes to the journal, the PNG
    previews in a notebook or a README. If ``name`` is in PAPER_FIGURES (or
    ``paper_name`` is given) the files are also written under the manuscript's
    file name, replacing the ad-hoc copy steps notebooks used to carry. Pass the
    notebook's ``lines`` and any hidden ``Line`` is named in the output, so a saved
    figure never silently omits a series.
    """
    _warn_if_fallback()
    hidden = [key for key, ln in (lines or {}).items() if not ln.show]
    if hidden:
        print(f"  hidden lines: {', '.join(hidden)}")
    directory = Path(fig_dir) if fig_dir else FIG_DIR
    directory.mkdir(parents=True, exist_ok=True)
    target = paper_name or (PAPER_FIGURES[name][0] if name in PAPER_FIGURES else None)
    for image_format in formats:
        path = directory / f"{name}.{image_format}"
        fig.savefig(path, format=image_format)
        print(f"  saved: {path}")
        paper_path = FIG_DIR / f"{target}.{image_format}" if target else None
        if paper_path and paper_path.resolve() != path.resolve():
            FIG_DIR.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, paper_path)
            print(f"  copied to paper name: {paper_path}")


def format_thousands(x, pos):
    """Axis tick formatter: 1000 -> '1,000' (``pos`` is required by FuncFormatter)."""
    return f'{int(x):,}'


# Apply the style at import time, so importing this module is all a figure script
# has to do to be consistent with the others.
setup_style()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Font tooling for the paper figures.")
    parser.add_argument("--split-fonts", action="store_true",
                        help="split macOS's Avenir Next.ttc into per-face files under figures/_fonts")
    args = parser.parse_args()
    if args.split_fonts:
        for p in split_fonts():
            print("wrote", p)
    print("resolved body font:", resolved_font())
