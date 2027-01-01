"""LaTeX cell macros shared by the comparison tables.

WHY THIS IS A MODULE
--------------------
`analysis/icrisat_comparison.py` (the ICRISAT table) and `analysis/national_comparison.py` (the
FAOSTAT table) write table bodies whose cells carry each value in a macro (`\\binOne{81}`,
`\\binOff{-6}{6}`, ...). The paper's preamble carries `PREAMBLE_BLOCK` once: it defines those
macros and the thresholds that colour them, so the thresholds are set on Overleaf and changed
without rerunning anything. One block serves both tables, so it lives here.

The paper already defines the three colours (`essd_current.tex`, lines 4-7):
cvAgree DDEFD9, cvPartial F7DFA4, cvDisagree F2A99F.
"""

from __future__ import annotations

import numpy as np

PREAMBLE_BLOCK = r"""% --- comparison tables: thresholds and cell macros (edit the thresholds here) ---
% needs \usepackage[table]{xcolor} and the colours cvAgree, cvPartial, cvDisagree (defined at the top)
% ICRISAT table (analysis/icrisat_comparison.py)
\newcommand{\ThrOneGood}{75}\newcommand{\ThrOneFair}{50}    % share of cells within 1% (%), higher is better
\newcommand{\ThrTenGood}{90}\newcommand{\ThrTenFair}{75}    % share of cells within 10% (%), higher is better
\newcommand{\ThrBiasGood}{1}\newcommand{\ThrBiasFair}{5}    % |relative bias| (%), lower is better
% FAOSTAT table (analysis/national_comparison.py)
\newcommand{\ThrOffGood}{5}\newcommand{\ThrOffFair}{15}     % |median offset| of national totals (%), lower is better
\newcommand{\ThrRGood}{0.80}\newcommand{\ThrRFair}{0.50}    % year-to-year r of national totals, higher is better
% the cell macros
\newcommand{\binHigh}[3]{\ifdim #1pt<#3pt\cellcolor{cvDisagree}\else\ifdim #1pt<#2pt\cellcolor{cvPartial}\else\cellcolor{cvAgree}\fi\fi}
\newcommand{\binLow}[3]{\ifdim #1pt>#3pt\cellcolor{cvDisagree}\else\ifdim #1pt>#2pt\cellcolor{cvPartial}\else\cellcolor{cvAgree}\fi\fi}
\newcommand{\binOne}[1]{\binHigh{#1}{\ThrOneGood}{\ThrOneFair}#1\%}
\newcommand{\binTen}[1]{\binHigh{#1}{\ThrTenGood}{\ThrTenFair}#1\%}
\newcommand{\binBias}[2]{\binLow{#2}{\ThrBiasGood}{\ThrBiasFair}#1\%}   % #1 signed (printed), #2 absolute (coloured)
\newcommand{\binOff}[2]{\binLow{#2}{\ThrOffGood}{\ThrOffFair}#1\%}     % #1 signed (printed), #2 absolute (coloured)
\newcommand{\binR}[1]{\binHigh{#1}{\ThrRGood}{\ThrRFair}#1}
% --- end comparison tables ---"""


def header_lines():
    """The preamble block as LaTeX comment lines, for a table body's header."""
    return ["% Cell colours come from the paper's preamble; it must carry this block (analysis/_table_macros.py):"] + \
           ["%   " + line for line in PREAMBLE_BLOCK.splitlines()]


def tex_escape(text):
    return str(text).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")


def is_missing(value):
    return value is None or value == "" or (isinstance(value, float) and np.isnan(value))


def dash(mark=""):
    """A missing cell, carrying its letter if it has one."""
    return "--" + (f"$^{{{mark}}}$" if mark else "")


def _mark(mark):
    return f"$^{{{mark}}}$" if mark else ""


def share_one(value, mark=""):
    """A share (0-1) of cells within 1%, as a whole percent."""
    return dash(mark) if is_missing(value) else f"\\binOne{{{100 * value:.0f}}}" + _mark(mark)


def share_ten(value, mark=""):
    """A share (0-1) of cells within 10%, as a whole percent."""
    return dash(mark) if is_missing(value) else f"\\binTen{{{100 * value:.0f}}}" + _mark(mark)


def bias(value, mark=""):
    """A relative bias (a fraction), as a signed percent with one decimal."""
    if is_missing(value):
        return dash(mark)
    signed = "0.0" if round(100 * value, 1) == 0 else f"{100 * value:+.1f}"
    return f"\\binBias{{{signed}}}{{{abs(100 * value):.1f}}}" + _mark(mark)


def offset(value, mark="", exact=None):
    """A median offset (already in percent), as a signed whole percent.

    `value` is rounded to one decimal; `exact` is the same offset unrounded. The printed
    whole percent is rounded once, from `exact`, so -12.549 prints as -13, not -12."""
    if is_missing(value):
        return dash(mark)
    whole = int(round(value if exact is None else exact))
    signed = "0" if whole == 0 else f"{whole:+d}"
    # Coloured by the one-decimal value, as the agree/disagree verdict uses it.
    return f"\\binOff{{{signed}}}{{{abs(value):.1f}}}" + _mark(mark)


def corr(value, mark=""):
    """A correlation, two decimals."""
    return dash(mark) if is_missing(value) else f"\\binR{{{value:.2f}}}" + _mark(mark)
