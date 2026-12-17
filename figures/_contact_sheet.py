"""Lay every paper figure out at print scale on one page, for an eye check.

    python figures/_contact_sheet.py            # writes out/figures/_contact_sheet/contact_sheet.png

Each PNG is drawn at the width it is placed at in the manuscript (from
_plot_config.PAPER_FIGURES), so relative font sizes across figures are what a
reader of the printed page will see. This is the acceptance test the dimension
test cannot do: numbers can match while a legend still looks wrong.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plot_config as pc  # noqa: E402

from PIL import Image, ImageDraw  # noqa: E402

PAGE_W_IN, PAGE_H_IN = 8.27, 11.69          # A4, two pages
DPI = 150                                    # screen-check resolution; print scale is preserved
MARGIN = int(0.4 * DPI)
GAP = int(0.25 * DPI)


def main() -> int:
    items = []
    for name, (_, width_in) in pc.PAPER_FIGURES.items():
        path = pc.paper_figure_path(name)
        if not path.exists():
            print(f"missing: {path.name}")
            continue
        im = Image.open(path)
        scale = (width_in * DPI) / im.size[0]
        items.append((name, width_in, im.resize((int(im.size[0] * scale), int(im.size[1] * scale)),
                                                 Image.LANCZOS)))

    page_w, page_h = int(PAGE_W_IN * DPI), int(PAGE_H_IN * DPI)
    pages, page, draw = [], None, None
    x = y = MARGIN
    row_h = 0
    for name, width_in, im in sorted(items, key=lambda t: -t[1]):
        if page is None or y + im.size[1] + GAP > page_h - MARGIN:
            if page is not None:
                pages.append(page)
            page = Image.new("RGB", (page_w, page_h), "white")
            draw = ImageDraw.Draw(page)
            x, y, row_h = MARGIN, MARGIN, 0
        if x + im.size[0] > page_w - MARGIN:
            x, y, row_h = MARGIN, y + row_h + GAP, 0
        if y + im.size[1] > page_h - MARGIN:      # a tall figure that needs its own page
            pages.append(page)
            page = Image.new("RGB", (page_w, page_h), "white")
            draw = ImageDraw.Draw(page)
            x, y, row_h = MARGIN, MARGIN, 0
        page.paste(im, (x, y))
        draw.text((x, y - 14), f"{name}  ({width_in * 2.54:.1f} cm)", fill="gray")
        x += im.size[0] + GAP
        row_h = max(row_h, im.size[1])
    if page is not None:
        pages.append(page)

    out = pc.FIG_DIR / "_contact_sheet" / "contact_sheet.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet = Image.new("RGB", (page_w, page_h * len(pages)), "white")
    for i, pg in enumerate(pages):
        sheet.paste(pg, (0, i * page_h))
    sheet.save(out)
    print(f"wrote {out} ({len(pages)} page(s), {len(items)} figures at print scale)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
