"""analysis/national_comparison.py: the year conventions and the outputs the paper reads.

The notebook is linear and loads the two reference files, so these tests check
two things: the two year sums on a toy long form, written here the way the
notebook writes them (a change to the convention must change this file too), and
the OUTPUTS the table figure and the paper-stats script read, when they exist
(`make paper-stats` writes them; the tests skip otherwise).
"""

import json
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
XV = REPO / "out" / "cross_validation"
TABLE_CSV, TABLE_JSON = XV / "national_comparison.csv", XV / "national_comparison.json"

#: The columns figures/fig10_national_table.py reads (its COLUMNS, letters and row logic).
FIG10_COLUMNS = [
    "crop", "name", "group", "area_share_pct",
    "icrisat_area_offset_pct", "icrisat_prod_offset_pct", "icrisat_r", "icrisat_r_all_years",
    "icrisat_district_r2", "icrisat_prod_letter",
    "faostat_area_offset_pct", "faostat_prod_offset_pct", "faostat_r", "faostat_r_all_years",
    "faostat_shift_helps", "faostat_area_letter", "faostat_prod_letter", "as_published_row",
]
#: The columns pipeline/07_paper_stats.py reads.
STATS_COLUMNS = ["faostat_area_offset_pct_late", "icrisat_prod_offset_pct"]
STATS_KEYS = ["shift_from", "fao_shift_helps", "millet_sum_vs_faostat_pct", "sugarcane_gur", "groups",
              "area_share_pct", "agree_pct", "validated_area_share_pct", "n_unvalidated", "unvalidated"]


# --- the two year sums ----------------------------------------------------------------

def _toy_product():
    # One crop, harvest years 2000-2001. Rabi of harvest year 2001 belongs to
    # agricultural year 2000; Whole Year stays at its own year.
    return pd.DataFrame({
        "year":     [2000, 2001, 2000, 2001, 2000],
        "season":   ["Kharif", "Rabi", "Whole Year", "Kharif", "Kharif"],
        "variable": ["rice_area_ha"] * 4 + ["rice_production_mt"],
        "value":    [100.0, 50.0, 10.0, 120.0, 300.0],
    })


def _totals(product, second_year_seasons=("Rabi", "Summer")):
    """The notebook's section 3, verbatim in miniature: both axes from one long form."""
    parts = product["variable"].str.extract(r"^(?P<crop>.+)_(?P<measure>area_ha|production_mt)$")
    product = product.assign(crop=parts["crop"], measure=parts["measure"].map({"area_ha": "area", "production_mt": "prod"}))
    product["harvest_year"] = product["year"].astype(int)
    product["agricultural_year"] = product["harvest_year"] - product["season"].isin(second_year_seasons).astype(int)
    harvest = product.groupby(["crop", "harvest_year", "measure"])["value"].sum(min_count=1).unstack("measure")
    agricultural = product.groupby(["crop", "agricultural_year", "measure"])["value"].sum(min_count=1).unstack("measure")
    return harvest, agricultural


def test_harvest_year_sum_keeps_the_product_year():
    harvest, _ = _totals(_toy_product())
    assert harvest.loc[("rice", 2000), "area"] == 100 + 10       # Kharif + Whole Year of 2000
    assert harvest.loc[("rice", 2001), "area"] == 50 + 120       # Rabi 2001 stays at 2001


def test_agricultural_year_sum_moves_rabi_and_summer_back_one_year():
    _, agricultural = _totals(_toy_product())
    assert agricultural.loc[("rice", 2000), "area"] == 100 + 50 + 10
    assert agricultural.loc[("rice", 2001), "area"] == 120
    assert agricultural.loc[("rice", 2000), "prod"] == 300


# --- the outputs ----------------------------------------------------------------------

@pytest.fixture(scope="module")
def table():
    if not TABLE_CSV.exists():
        pytest.skip(f"{TABLE_CSV.name} not written yet (make paper-stats)")
    return pd.read_csv(TABLE_CSV)


@pytest.fixture(scope="module")
def summary():
    if not TABLE_JSON.exists():
        pytest.skip(f"{TABLE_JSON.name} not written yet (make paper-stats)")
    return json.loads(TABLE_JSON.read_text())


def test_csv_has_the_columns_the_table_figure_and_paper_stats_read(table, summary):
    missing = [c for c in FIG10_COLUMNS + STATS_COLUMNS if c not in table.columns]
    assert not missing, f"national_comparison.csv lacks {missing}"
    assert not [k for k in STATS_KEYS if k not in summary], "national_comparison.json lacks keys paper-stats reads"


def test_groups_follow_the_agreement_rule_on_the_csv_own_offsets(table, summary):
    agree = summary["agree_pct"]
    for _, r in table.iterrows():
        icr, fao = r["icrisat_area_offset_pct"], r["faostat_area_offset_pct"]
        icr_ok = None if pd.isna(icr) else abs(icr) <= agree
        fao_ok = None if pd.isna(fao) else abs(fao) <= agree
        if icr_ok is None and fao_ok is None:
            expected = "untestable"
        elif fao_ok is None:
            expected = "icrisat_only_agree" if icr_ok else "icrisat_only_disagree"
        elif icr_ok is None:
            expected = "fao_only_agree" if fao_ok else "fao_only_disagree"
        else:
            expected = {(True, True): "agree_both", (True, False): "icrisat_not_fao",
                        (False, True): "fao_not_icrisat", (False, False): "disagree_both"}[(icr_ok, fao_ok)]
        assert r["group"] == expected, f"{r['name']}: group {r['group']}, offsets say {expected}"


def test_rows_are_in_group_order_then_by_area(table, summary):
    order = list(summary["groups"])                      # the notebook's GROUP_ORDER, then the label groups
    rank = table["group"].map({g: i for i, g in enumerate(order)})
    assert rank.is_monotonic_increasing, "rows are not in the text's group order"
    for _, block in table.groupby("group", sort=False):
        assert block["area_share_pct"].is_monotonic_decreasing, "a group is not sorted by area share"


def test_dagger_is_the_late_window_verdict(table):
    with_fao = table[table["faostat_n_years"] > 0]
    assert (with_fao["faostat_dagger"] == (with_fao["faostat_next_label_late"] == "later")).all()
    assert (with_fao.loc[with_fao["faostat_dagger"], "faostat_label"] != "").all()


def test_as_published_rows_only_for_crops_with_excluded_years(table, summary):
    assert sorted(table.loc[table["as_published_row"], "crop"]) == summary["as_published_rows"]


def test_letters_sit_where_the_caption_says(table):
    letters = table.set_index("crop")
    assert letters.loc["rice", "faostat_prod_letter"] == "a"
    assert letters.loc["coconut", "faostat_prod_letter"] == "b"
    assert letters.loc["bajra", "faostat_area_letter"] == "c" and letters.loc["bajra", "faostat_prod_letter"] == "c"
    assert letters.loc["sugarcane", "icrisat_prod_letter"] == "d"
    assert letters.loc["potato", "icrisat_prod_letter"] == "f" and pd.isna(letters.loc["potato", "icrisat_prod_offset_pct"])


def test_shift_helps_means_the_later_join_raised_the_correlation(table):
    starred = table[table["faostat_shift_helps"]]
    assert (starred["faostat_r_shifted"] > starred["faostat_r"]).all()
    assert (starred["faostat_r_shift_gain_ci_lo"] > 0).all()
