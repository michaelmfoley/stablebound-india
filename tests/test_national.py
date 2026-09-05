"""figures/_national.py: the year rules the comparison grids and the FAOSTAT notebook share."""

import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "figures"))
import _national as N  # noqa: E402


def _toy_stats():
    # One district, one crop, two agricultural years. Rabi of harvest year 2001
    # belongs to agricultural year 2000; Whole Year stays in its harvest year.
    return pd.DataFrame({
        "year":     [2000, 2001, 2000, 2001, 2000],
        "season":   ["Kharif", "Rabi", "Whole Year", "Kharif", "Kharif"],
        "variable": ["rice_area_ha"] * 4 + ["rice_production_mt"],
        "value":    [100.0, 50.0, 10.0, 120.0, 300.0],
    })


def test_ours_national_moves_rabi_back_one_year_and_keeps_whole_year():
    out = N.ours_national(_toy_stats()).set_index(["crop", "ag"])
    assert out.loc[("rice", 2000), "area"] == 100 + 50 + 10
    assert out.loc[("rice", 2001), "area"] == 120
    assert out.loc[("rice", 2000), "production"] == 300


def test_kharif_share_counts_the_kharif_cycle_only():
    share = N.kharif_share(_toy_stats(), years=(2000, 2001))
    # Kharif 100 + 120 out of 280 total area (Rabi 50, Whole Year 10 excluded from the cycle)
    assert abs(share["rice"] - 100 * 220 / 280) < 1e-9


def test_fao_join_offset_follows_the_published_rule():
    assert N.fao_join_offset("rice", 90) == 0            # Kharif crop: FAO year y
    assert N.fao_join_offset("wheat", 0) == 1            # Rabi crop: FAO year y+1
    assert N.fao_join_offset("sugarcane", 40) == 1       # long-duration: y+1 whatever the share
    assert N.fao_join_offset("jowar", N.KHARIF_RULE_PCT) == 0   # threshold is inclusive


def test_faostat_on_ag_axis_shifts_by_the_offset():
    fao = pd.DataFrame({"crop": ["wheat", "wheat", "rice"], "fao_year": [2001, 2002, 2001],
                        "area": [1.0, 2.0, 3.0], "production": [10.0, 20.0, 30.0]})
    on_ag = N.faostat_on_ag_axis(fao, {"wheat": 1, "rice": 0})
    assert list(on_ag["wheat"].index) == [2000, 2001]     # FAO 2001 is our agricultural year 2000
    assert list(on_ag["rice"].index) == [2001]


def test_harvest_year_totals_keep_the_product_year():
    out = N.ours_national_harvest_year(_toy_stats()).set_index(["crop", "year"])
    assert out.loc[("rice", 2000), "area"] == 100 + 10      # Kharif + Whole Year of harvest year 2000
    assert out.loc[("rice", 2001), "area"] == 50 + 120      # Rabi 2001 stays in 2001 here
