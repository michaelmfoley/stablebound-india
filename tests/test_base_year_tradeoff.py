"""analysis/base_year_tradeoff.py: the data-point count, and the outputs base_year_tradeoff_plot reads.

The count is checked on a toy product written the way stage 06 writes it; the
outputs are checked when the runner has been run (they are skipped otherwise).
"""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "analysis"))
import base_year_tradeoff as byt  # noqa: E402


def _toy_product() -> pd.DataFrame:
    rows = []
    # Two polygons; one pools three districts. Rice area+production every year,
    # wheat area only in the merged polygon, and one late-reporting-only polygon.
    for year in (2010, 2011):
        for pid, n_const in (("IN.ADM2.00001", 1), ("IN.ADM2.00002", 3)):
            rows += [
                dict(year=year, variable="rice_area_ha", stable_id=pid, n_constituents=n_const, late_reporting=False),
                dict(year=year, variable="rice_production_mt", stable_id=pid, n_constituents=n_const, late_reporting=False),
                dict(year=year, variable="rice_yield_mt_ha", stable_id=pid, n_constituents=n_const, late_reporting=False),
            ]
        rows.append(dict(year=year, variable="wheat_area_ha", stable_id="IN.ADM2.00002", n_constituents=3, late_reporting=False))
    rows.append(dict(year=2011, variable="rice_area_ha", stable_id="IN.ADM2.00009", n_constituents=1, late_reporting=True))
    return pd.DataFrame(rows)


def test_count_product_counts_area_and_production_only():
    counted = byt.count_product(_toy_product())
    assert counted["n_area_rows"] == 2 * 2 + 2 + 1          # rice both polygons, wheat merged, one late
    assert counted["n_production_rows"] == 4
    assert counted["n_yield_rows"] == 4
    assert counted["n_data_points"] == counted["n_area_rows"] + counted["n_production_rows"]
    assert counted["n_rows_total"] == 15
    assert counted["n_late_rows"] == 1
    assert counted["n_polygons_with_stats"] == 3
    assert counted["n_polygons_ordinary"] == 2               # the late-only polygon drops out
    assert counted["n_merged_polygons"] == 1


def test_count_product_matches_stage07_definition_on_shipped_product():
    shipped = REPO / "out" / "06_stabilized" / "stats_aggregated.csv"
    if not shipped.exists():
        pytest.skip("shipped product not built")
    stats = pd.read_csv(shipped, usecols=["year", "variable", "stable_id", "n_constituents", "late_reporting"],
                        low_memory=False)
    counted = byt.count_product(stats)
    is_yield = stats["variable"].str.endswith("_yield_mt_ha")
    assert counted["n_data_points"] == int((~is_yield).sum())     # NstabilizedRows
    assert counted["n_yield_rows"] == int(is_yield.sum())          # NyieldRows


def test_summary_outputs_agree():
    if not byt.SUMMARY_CSV.exists():
        pytest.skip("analysis/base_year_tradeoff.py has not been run")
    table = pd.read_csv(byt.SUMMARY_CSV)
    payload = json.loads(byt.SUMMARY_JSON.read_text())
    assert list(table.columns) == byt.COUNT_COLUMNS
    assert table["base_year"].is_monotonic_increasing and table["base_year"].is_unique
    assert (table["n_years"] == payload["end_year"] - table["base_year"] + 1).all()
    assert table["n_stable_groups_at_base"].is_monotonic_increasing     # the geometry; the data-bearing count may dip
    assert (table["n_polygons_with_stats"] <= table["n_matched_units"]).all()
    assert (table["n_matched_units"] <= table["n_modern_units"]).all()
    # The first base year's product restricted to its own first year is the product itself.
    assert table["n_data_points_base_mesh"].iloc[0] == table["n_data_points"].iloc[0]
    assert (table["n_data_points_base_mesh"] <= table["n_data_points"].iloc[0]).all()
    assert payload["n_data_points_first"] == table["n_data_points"].iloc[0]
    assert payload["by_base_year"][str(table["base_year"].iloc[-1])]["n_data_points"] == table["n_data_points"].iloc[-1]
