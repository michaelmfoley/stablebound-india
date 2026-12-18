"""Every notebook draws its data through a `LINES` dict of _plot_config.Line.

WHY
---
A line drawn with a bare ``ax.plot(x, y, color='#1f77b4', lw=1.2)`` can only be
hidden or restyled by editing the plotting code. The convention (docs/REFERENCE.md,
"Turning lines on and off") is that each notebook declares its drawn series once,
in its parameters cell, and every data-drawing call goes through
``LINES[key].plot / .fill / .bar / .vline ...``. This test keeps the convention
from eroding: it parses each notebook and fails on a raw drawing call.

What is exempt, and why:
- a call with ``ax=`` as a keyword: that is ``GeoDataFrame.plot(ax=...)`` or
  ``DataFrame.plot(ax=...)``, i.e. a map or a table plot, not a series;
- a call whose line (or the line above) carries ``# raw-draw: <reason>``: maps,
  heatmaps, networkx draws, and the diagnostics left deliberately;
- ``ax.text``, ``annotate``, ``set_*``, ``legend``, ``imshow``, ``add_patch``:
  furniture and image layers, not series;
- a call on a Line itself (``LINES['ours'].plot(...)``, ``ln.plot(...)``): that is
  the convention.
"""

import ast
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
#: The figure notebooks and the analysis notebooks that draw (cross_validation_explorer.py
#: and case_audit.py were archived on 2026-12-16). Every figures/*.py except the helpers
#: (leading underscore); until 2026-12-16 they were found as fig*.py.
NOTEBOOKS = sorted(p for p in (REPO / "figures").glob("*.py") if not p.name.startswith("_")) + [
    REPO / "analysis" / name for name in
    ("national_comparison.py", "breakpoint_attribution.py")]
DRAW = {"plot", "scatter", "fill_between", "fill_betweenx", "bar", "barh", "step", "errorbar",
        "axvline", "axhline", "axvspan", "axhspan", "hlines", "vlines", "stackplot"}
TAG = "# raw-draw:"
#: Notebooks already on the convention. Grows by one per migration step; the set
#: and the skip go away once every notebook is migrated.
MIGRATED = {p.name for p in NOTEBOOKS}          # every notebook is on the convention


def _require_migrated(path: Path) -> None:
    if path.name not in MIGRATED:
        pytest.skip(f"{path.name}: not yet migrated to LINES")


def raw_draws(path: Path):
    src = path.read_text().splitlines()
    tree = ast.parse("\n".join(src))
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in DRAW):
            continue
        if any(k.arg == "ax" for k in node.keywords):
            continue
        receiver = node.func.value                       # LINES['x'].plot(...) or ln.plot(...) IS the convention
        if isinstance(receiver, ast.Subscript) and getattr(receiver.value, "id", None) == "LINES":
            continue
        if isinstance(receiver, ast.Name) and receiver.id in ("ln", "line"):
            continue
        line = node.lineno
        if TAG in src[line - 1] or (line >= 2 and TAG in src[line - 2]):
            continue
        yield line, src[line - 1].strip()


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_draws_through_lines(path):
    _require_migrated(path)
    hits = list(raw_draws(path))
    assert not hits, "raw drawing calls (route through LINES or tag '# raw-draw: <reason>'):\n" + \
        "\n".join(f"  {path.name}:{n}: {s}" for n, s in hits)


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_declares_lines_and_prints_the_table(path):
    _require_migrated(path)
    text = path.read_text()
    assert re.search(r"^LINES\s*=\s*\{", text, re.M), f"{path.name}: no LINES dict"
    assert "pc.lines_table(LINES)" in text, f"{path.name}: parameters cell does not print the lines table"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_every_referenced_line_is_declared(path):
    _require_migrated(path)
    text = path.read_text()
    block = re.search(r"^LINES\s*=\s*\{(.*?)^\}", text, re.M | re.S)
    assert block, f"{path.name}: LINES dict not found or not closed at column 0"
    declared = set(re.findall(r"^\s*['\"]([A-Za-z0-9_]+)['\"]\s*:", block.group(1), re.M))
    # A notebook may also declare a line by assignment in its parameters cell, before
    # pc.lines_table(LINES), as adaptive_coarsening_rate's additive ICRISAT block does:
    # LINES['icrisat'] = pc.Line(...). That is a declaration, not a use.
    params = text[:text.index("pc.lines_table(LINES)")] if "pc.lines_table(LINES)" in text else ""
    declared |= set(re.findall(r"^LINES\[['\"]([A-Za-z0-9_]+)['\"]\]\s*=\s*pc\.Line\(", params,
                           re.MULTILINE))
    referenced = set(re.findall(r"LINES\[['\"]([A-Za-z0-9_]+)['\"]\]", text))
    missing = referenced - declared
    assert not missing, f"{path.name}: LINES keys used but not declared: {sorted(missing)}"
