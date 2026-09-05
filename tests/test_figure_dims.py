"""Every paper figure is rendered at the width it is placed at, at 300 dpi.

The manuscript never scales a figure, so an 8 pt label prints at 8 pt only if
the PNG's physical width equals the placement width. This reads the PNGs
`make notebooks` wrote and checks them against PAPER_FIGURES. Skips (does not
fail) for figures that have not been rendered yet.
"""

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "figures"))
import _plot_config as pc  # noqa: E402

PIL = pytest.importorskip("PIL.Image")

#: bbox='tight' trims a little whitespace, so allow 6% under and 2% over.
LOW, HIGH = 0.94, 1.02


@pytest.mark.parametrize("source,target", sorted(pc.PAPER_FIGURES.items()))
def test_paper_png_is_at_placement_width(source, target):
    name, width_in = target
    path = pc.FIG_DIR / f"{name}.png"
    if not path.exists():
        pytest.skip(f"{path.name} not rendered yet")
    im = PIL.open(path)
    dpi = im.info.get("dpi", (None,))[0]
    assert dpi and abs(dpi - pc.DPI) < 1, f"{path.name}: dpi {dpi}, expected {pc.DPI}"
    width = im.size[0] / dpi
    assert LOW * width_in <= width <= HIGH * width_in, (
        f"{path.name}: {width:.2f} in wide, expected {width_in:.2f} in "
        f"({width_in * 2.54:.1f} cm); the notebook's figsize has drifted")


@pytest.mark.parametrize("source,target", sorted(pc.PAPER_FIGURES.items()))
def test_paper_pdf_exists_beside_png(source, target):
    name, _ = target
    png = pc.FIG_DIR / f"{name}.png"
    if not png.exists():
        pytest.skip(f"{png.name} not rendered yet")
    assert (pc.FIG_DIR / f"{name}.pdf").exists()


def test_body_font_resolves_to_first_choice_on_this_machine():
    path = Path(pc.resolved_font()).name.replace(" ", "").lower()
    want = pc.FONT_FAMILY[0].replace(" ", "").lower()
    if want not in path:
        pytest.skip(f"{pc.FONT_FAMILY[0]} not installed here (got {path}); see _plot_config.split_fonts")
    assert want in path
