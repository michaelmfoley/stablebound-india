"""figures/_plot_config.py: the Line switch and the helpers the notebooks draw through."""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "figures"))
import _plot_config as pc  # noqa: E402


@pytest.fixture
def ax():
    fig, ax = plt.subplots()
    yield ax
    plt.close(fig)


def test_hidden_line_draws_nothing_and_returns_none(ax):
    ln = pc.Line("x", color="k", show=False)
    assert ln.plot(ax, [0, 1], [1, 2]) is None
    assert ln.fill(ax, [0, 1], [1, 2], [0, 0]) is None
    assert ln.bar(ax, [0, 1], [1, 2]) is None
    ln.vline(ax, 0.5); ln.hline(ax, 0.5); ln.vspan(ax, 0, 1)
    assert not ax.lines and not ax.patches and not ax.collections


def test_shown_line_returns_plotted_values_as_floats(ax):
    y = pc.Line("x", color="k").plot(ax, [0, 1], [1, 2])
    assert y.dtype == float and list(y) == [1.0, 2.0]
    assert len(ax.lines) == 1 and ax.lines[0].get_label() == "x"


def test_label_none_keeps_the_line_out_of_the_legend(ax):
    pc.Line(None, color="k").plot(ax, [0, 1], [0, 1])
    handles, labels = ax.get_legend_handles_labels()
    assert labels == []


def test_none_fields_fall_back_to_the_colour_cycle(ax):
    pc.Line("a").plot(ax, [0, 1], [0, 1])
    pc.Line("b").plot(ax, [0, 1], [1, 2])
    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    assert [l.get_color() for l in ax.lines] == cycle[:2]


def test_per_call_override_wins_over_the_declared_style(ax):
    ln = pc.Line("family", color="k", marker="o")
    ln.plot(ax, [0, 1], [0, 1], color="r", label="rice")
    assert ax.lines[0].get_color() == "r" and ax.lines[0].get_label() == "rice"
    assert ax.lines[0].get_marker() == "o"


def test_scatter_translates_markersize_to_area(ax):
    pc.Line("pts", color="k", ms=3, lw=0).scatter(ax, [0, 1], [0, 1])
    coll = ax.collections[0]
    assert coll.get_sizes()[0] == 9
    assert coll.get_linewidths()[0] == 0


def test_extra_kwargs_reach_matplotlib(ax):
    pc.Line("b", color="k", extra={"hatch": "//"}).bar(ax, [0], [1])
    assert ax.patches[0].get_hatch() == "//"


def test_handle_is_a_proxy_in_the_same_style():
    h = pc.Line("statehood", color="g", ls="--", lw=0.8).handle(label="Statehood (2000)")
    assert h.get_color() == "g" and h.get_linestyle() == "--" and h.get_label() == "Statehood (2000)"


def test_comparison_ylim_fits_the_data_with_a_margin_and_ignores_hidden_series(ax):
    lo, hi = pc.comparison_ylim(ax, np.array([1.0, 2.0]), None, np.array([5.0]))
    assert (lo, hi) == (1.0, 5.0)
    assert ax.get_ylim() == pytest.approx((0.6, 5.4))       # 10% of the range (4.0) either side
    pc.comparison_ylim(ax, np.array([0.01, 0.2]))          # 0.01 - 10% of 0.19 would be negative
    assert ax.get_ylim()[0] == 0.0                          # the lower limit never goes below zero


def test_scale_bar_follows_its_line_switch(ax):
    ax.set_ylim(0, 10)
    pc.discrepancy_scale_bar(ax, 5.0, line=pc.Line(None, show=False))
    assert not ax.lines and not ax.texts
    pc.discrepancy_scale_bar(ax, 5.0, line=pc.Line(None, color="r"))
    assert ax.lines and ax.lines[0].get_color() == "r"


def test_figure_legend_orders_by_lines_then_draw_order_then_extra():
    fig, (a1, a2) = plt.subplots(1, 2)
    lines = {"ours": pc.Line("ours", color="k"), "ref": pc.Line("ref", color="b"),
             "hidden": pc.Line("hidden", show=False)}
    lines["ref"].plot(a1, [0, 1], [0, 1])
    lines["ours"].plot(a2, [0, 1], [0, 1])
    lines["ours"].plot(a1, [0, 1], [1, 1])               # duplicate label, one entry
    a2.plot([0, 1], [2, 2], label="ICRISAT x10")         # a family/extra label, after LINES order
    lines["hidden"].plot(a1, [0, 1], [3, 3])
    note = (pc.Line(None).handle(ls="none"), "note")
    leg = pc.figure_legend(fig, [a1, a2], lines, extra=[note], loc="upper center")
    assert [t.get_text() for t in leg.get_texts()] == ["ours", "ref", "ICRISAT x10", "note"]
    plt.close(fig)


def test_lines_table_prints_the_switch(capsys):
    pc.lines_table({"ours": pc.Line("this record", color="k"), "seam": pc.Line(None, show=False)})
    out = capsys.readouterr().out
    assert "ours" in out and "OFF" in out and "this record" in out
