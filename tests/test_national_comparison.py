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
    "icrisat_area_offset_pct", "icrisat_prod_offset_pct", "icrisat_r", "icrisat_r_area", "icrisat_r_letter",
    "icrisat_district_r", "icrisat_district_r_area", "icrisat_district_r_prod", "icrisat_prod_letter",
    "faostat_area_offset_pct", "faostat_prod_offset_pct", "faostat_r", "faostat_r_area", "faostat_r_letter",
    "faostat_shift_helps", "faostat_area_letter", "faostat_prod_letter", "faostat_next_label_join",
    "excluded_years",
]
#: The columns pipeline/07_paper_stats.py reads.
STATS_COLUMNS = ["faostat_area_offset_pct_late", "icrisat_prod_offset_pct", "icrisat_district_r"]
STATS_KEYS = ["label_test", "fao_shift_helps", "millet_sum_vs_faostat_pct", "sugarcane_gur", "groups",
              "area_share_pct", "agree_pct", "validated_area_share_pct", "n_unvalidated", "unvalidated",
              "faostat_next_label_names", "district_r", "excluded_years", "suspected_defects"]


# --- the year sums --------------------------------------------------------------------

def _toy_product():
    # Two crops, harvest years 2000-2001. Rabi of harvest year 2001 belongs to
    # agricultural year 2000; Whole Year stays at its own year on the harvest axis.
    # Coconut is a Whole Year crop: on the FAOSTAT axis its whole series moves one
    # label later; rice's does not.
    return pd.DataFrame({
        "year":     [2000, 2001, 2000, 2001, 2000, 2000, 2001],
        "season":   ["Kharif", "Rabi", "Whole Year", "Kharif", "Kharif", "Whole Year", "Whole Year"],
        "variable": ["rice_area_ha"] * 4 + ["rice_production_mt"] + ["coconut_area_ha"] * 2,
        "value":    [100.0, 50.0, 10.0, 120.0, 300.0, 7.0, 8.0],
    })


def _totals(product, second_year_seasons=("Rabi", "Summer"), next_label_crops=("coconut",)):
    """The notebook's section 3, verbatim in miniature: the three axes from one long form."""
    parts = product["variable"].str.extract(r"^(?P<crop>.+)_(?P<measure>area_ha|production_mt)$")
    product = product.assign(crop=parts["crop"], measure=parts["measure"].map({"area_ha": "area", "production_mt": "prod"}))
    product["harvest_year"] = product["year"].astype(int)
    product["agricultural_year"] = product["harvest_year"] - product["season"].isin(second_year_seasons).astype(int)
    harvest = product.groupby(["crop", "harvest_year", "measure"])["value"].sum(min_count=1).unstack("measure")
    agricultural = product.groupby(["crop", "agricultural_year", "measure"])["value"].sum(min_count=1).unstack("measure")
    # The FAOSTAT axis: the harvest series, moved one label later for the listed crops only.
    faostat = harvest.reset_index()
    faostat["harvest_year"] += faostat["crop"].isin(next_label_crops).astype(int)
    faostat = faostat.set_index(["crop", "harvest_year"])
    return harvest, agricultural, faostat


def test_harvest_year_sum_keeps_the_product_year():
    harvest, _, _ = _totals(_toy_product())
    assert harvest.loc[("rice", 2000), "area"] == 100 + 10       # Kharif + Whole Year of 2000
    assert harvest.loc[("rice", 2001), "area"] == 50 + 120       # Rabi 2001 stays at 2001


def test_agricultural_year_sum_moves_rabi_and_summer_back_one_year():
    _, agricultural, _ = _totals(_toy_product())
    assert agricultural.loc[("rice", 2000), "area"] == 100 + 50 + 10
    assert agricultural.loc[("rice", 2001), "area"] == 120
    assert agricultural.loc[("rice", 2000), "prod"] == 300


def test_faostat_axis_moves_only_the_next_label_crops_and_moves_the_whole_series():
    harvest, _, faostat = _totals(_toy_product())
    assert faostat.loc[("rice", 2000), "area"] == harvest.loc[("rice", 2000), "area"]     # rice as published
    assert faostat.loc[("coconut", 2001), "area"] == 7.0                                  # coconut 2000 meets label 2001
    assert faostat.loc[("coconut", 2002), "area"] == 8.0
    assert ("coconut", 2000) not in faostat.index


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


def test_dagger_and_star_are_the_one_label_test_finding(table):
    with_fao = table[table["faostat_n_years"] > 0]
    assert (with_fao["faostat_dagger"] == with_fao["faostat_shift_helps"]).all()
    found = with_fao[with_fao["faostat_dagger"]]
    assert found["faostat_label"].str.match(r"^(throughout|from \d{4})$").all()
    assert found["faostat_change_year"].notna().all()
    rest = with_fao[~with_fao["faostat_dagger"]]
    assert rest["faostat_change_year"].isna().all() and rest["faostat_label"].fillna("").eq("").all()


def test_excluded_years_follow_the_suspected_defect_flags(table, summary):
    excluded = summary["excluded_years"]
    # Odisha's Summer rice area of 2012-13: harvest 2013, agricultural 2012, area only.
    assert excluded["rice"]["agricultural_area"] == [2012] and excluded["rice"]["faostat_area"] == [2013]
    assert "agricultural_prod" not in excluded["rice"]
    # Madhya Pradesh's 2009-10 filing: wheat loses 2009 and 2010 on the FAOSTAT axis, nothing on ICRISAT's.
    assert excluded["wheat"]["faostat_area"] == [2009, 2010] and "agricultural_area" not in excluded["wheat"]
    # Maharashtra's small-millets total row reaches the millet sum on the bajra row, in area and production.
    assert 2011 in excluded["bajra"]["faostat_area"] and 2011 in excluded["bajra"]["faostat_prod"]
    # The CSV carries the same lists, per crop.
    rice = table.set_index("crop").loc["rice", "excluded_years"]
    assert "agricultural area [2012]" in rice and "faostat area [2013]" in rice


def test_next_label_join_is_per_crop_and_names_sugarcane(table, summary):
    joined = set(table.loc[table["faostat_next_label_join"], "crop"])
    assert "sugarcane" in joined and "coconut" in joined and "wheat" not in joined and "rice" not in joined
    assert sorted(summary["faostat_next_label_names"]) == sorted(table.loc[table["faostat_next_label_join"], "name"])


def test_letters_sit_where_the_caption_says(table):
    letters = table.set_index("crop")
    assert letters.loc["rice", "faostat_prod_letter"] == "a"
    assert letters.loc["coconut", "faostat_prod_letter"] == "b"
    assert letters.loc["bajra", "faostat_area_letter"] == "c" and letters.loc["bajra", "faostat_prod_letter"] == "c"
    assert letters.loc["bajra", "faostat_r_letter"] == "c"
    assert letters.loc["sugarcane", "icrisat_prod_letter"] == "d" and letters.loc["sugarcane", "icrisat_r_letter"] == "d"
    for crop in ("potato", "onion"):                  # ICRISAT publishes no production: a dash with letter e
        assert letters.loc[crop, "icrisat_prod_letter"] == "e" and pd.isna(letters.loc[crop, "icrisat_prod_offset_pct"])
        assert letters.loc[crop, "icrisat_r_letter"] == "e" and pd.isna(letters.loc[crop, "icrisat_r"])
        assert pd.isna(letters.loc[crop, "icrisat_district_r"]) and pd.notna(letters.loc[crop, "icrisat_district_r_area"])


def test_shift_helps_means_the_composed_series_fits_better(table):
    starred = table[table["faostat_shift_helps"]]
    assert (starred["faostat_r_shifted"] > starred["faostat_r"]).all()
    assert (starred["faostat_r_shifted"] >= 0.5).all()
    assert (starred["faostat_reduction_ci_lo"] > 0).all()
    assert (starred["faostat_n_changes_after"] >= 4).all()
    # The finding the author checked by eye: pigeon pea throughout, maize and pearl millet from the early 2010s.
    labels = starred.set_index("crop")["faostat_label"]
    assert labels.get("arhartur") == "throughout"
    assert labels.get("maize", "").startswith("from 20") and labels.get("bajra", "").startswith("from 20")
