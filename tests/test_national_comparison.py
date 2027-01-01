"""analysis/national_comparison.py: the year conventions and the outputs the paper reads.

The notebook is linear and loads the two reference files, so these tests check
three things: the agricultural-year sum on a toy long form, written here the way the
notebook writes it (a change to the convention must change this file too), the
FAOSTAT years in analysis/faostat_years.csv, and the OUTPUTS analysis/paper_macros.py reads, when they exist
(`make paper` writes them; the tests skip otherwise).
"""

import json
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
XV = REPO / "out" / "analysis" / "national_comparison"
FAOSTAT_YEARS_CSV = REPO / "analysis" / "faostat_years.csv"
TABLE_CSV, TABLE_JSON = XV / "national_comparison.csv", XV / "national_comparison.json"

#: The columns the tests below read: every number, mark and group of a crop's row.
#: The hand-set FAOSTAT_SWITCH gives faostat_switch_year and faostat_r_corrected.
TABLE_COLUMNS = [
    "crop", "name", "group", "area_share_pct",
    "icrisat_area_offset_pct", "icrisat_prod_offset_pct", "icrisat_r", "icrisat_r_area",
    "faostat_n_years", "faostat_area_offset_pct", "faostat_prod_offset_pct", "faostat_r", "faostat_r_area",
    "faostat_switch_year", "faostat_r_corrected", "faostat_r_area_corrected",
    "faostat_area_letter", "faostat_prod_letter", "faostat_r_letter",
    "excluded_years",
]
#: The columns analysis/paper_macros.py reads (its reads of icrisat_district_r sit behind
#: `if district:`, which the JSON does not trigger).
STATS_COLUMNS = ["name", "faostat_n_years", "faostat_area_offset_pct_late", "icrisat_prod_offset_pct", "icrisat_r"]
#: The JSON keys paper_macros.py reads (label_test, fao_shift_helps and district_r are
#: read with .get and a default, and are not written).
STATS_KEYS = ["millet_sum_vs_faostat_pct", "sugarcane_gur", "groups",
              "area_share_pct", "agree_pct", "validated_area_share_pct", "n_unvalidated", "unvalidated",
              "excluded_years", "suspected_defects", "faostat_switch"]


# --- the year sums --------------------------------------------------------------------

#: The release's code for a Whole Year row dated at its second year (pipeline/_whole_year_rule.py).
DATED = "whole_year_dated_as_rabi"


def _toy_product():
    # Three crops, harvest years 2000-2002. Rabi of harvest year 2001 belongs to
    # agricultural year 2000. Wheat's Whole Year row of agricultural year 2000 is dated
    # 2001 and marked (a Rabi-only state): back to 2000, like Rabi. Garlic: one state files
    # it as Whole Year (marked, harvest 2001) and then as Rabi (harvest 2002), like Uttar
    # Pradesh in 2005-06 and 2006-07: the two rows land in consecutive agricultural years.
    return pd.DataFrame({
        "year":     [2000, 2001, 2000, 2001, 2000, 2000, 2001, 2001, 2001, 2000, 2001, 2002],
        "season":   ["Kharif", "Rabi", "Whole Year", "Kharif", "Kharif", "Whole Year", "Whole Year",
                     "Whole Year", "Rabi", "Whole Year", "Whole Year", "Rabi"],
        "variable": ["rice_area_ha"] * 4 + ["rice_production_mt"] + ["coconut_area_ha"] * 2
                    + ["wheat_area_ha"] * 2 + ["garlic_area_ha"] * 3,
        "value":    [100.0, 50.0, 10.0, 120.0, 300.0, 7.0, 8.0, 40.0, 60.0, 5.0, 6.0, 7.0],
        "notes":    [""] * 7 + [DATED, "", "", DATED, ""],
    })


def _totals(product, second_year_seasons=("Rabi", "Summer")):
    """The notebook's section 3, verbatim in miniature: the agricultural-year sum from one long form."""
    parts = product["variable"].str.extract(r"^(?P<crop>.+)_(?P<measure>area_ha|production_mt)$")
    product = product.assign(crop=parts["crop"], measure=parts["measure"].map({"area_ha": "area", "production_mt": "prod"}))
    dated = product["notes"].fillna("").astype(str).str.split(";").map(lambda c: DATED in c)
    product["agricultural_year"] = (product["year"].astype(int)
                                    - (product["season"].isin(second_year_seasons) | dated).astype(int))
    return product.groupby(["crop", "agricultural_year", "measure"])["value"].sum(min_count=1).unstack("measure")


def test_agricultural_year_sum_moves_rabi_and_summer_back_one_year():
    agricultural = _totals(_toy_product())
    assert agricultural.loc[("rice", 2000), "area"] == 100 + 50 + 10
    assert agricultural.loc[("rice", 2001), "area"] == 120
    assert agricultural.loc[("rice", 2000), "prod"] == 300


def test_unmarked_whole_year_rows_stay_at_their_own_year():
    agricultural = _totals(_toy_product())
    assert agricultural.loc[("coconut", 2000), "area"] == 7
    assert agricultural.loc[("coconut", 2001), "area"] == 8


def test_marked_whole_year_row_moves_back_like_rabi():
    agricultural = _totals(_toy_product())
    assert agricultural.loc[("wheat", 2000), "area"] == 40 + 60     # the marked row goes back with the Rabi row
    assert ("wheat", 2001) not in agricultural.index
    assert agricultural.loc[("garlic", 2000), "area"] == 5 + 6      # Whole Year 2000 and the marked row of harvest 2001
    assert agricultural.loc[("garlic", 2001), "area"] == 7


# --- the FAOSTAT years ----------------------------------------------------------------

def test_faostat_years_cover_every_crop_measure_and_year_once():
    years = pd.read_csv(FAOSTAT_YEARS_CSV)
    assert not years.duplicated(["crop", "measure", "agricultural_year"]).any()
    assert set(years["measure"]) == {"area", "production"}
    for key, block in years.groupby(["crop", "measure"]):
        assert sorted(block["agricultural_year"]) == list(range(1998, 2022)), key


def test_faostat_year_is_one_of_the_two_calendar_years():
    years = pd.read_csv(FAOSTAT_YEARS_CSV)
    assert (years["faostat_year"] - years["agricultural_year"]).isin([0, 1]).all()


def test_faostat_years_name_a_source_exactly_where_one_matches():
    years = pd.read_csv(FAOSTAT_YEARS_CSV)
    from_a_total = years["basis"].isin(["matched", "editions differ", "both years match", "other year matches"])
    assert set(years.loc[~from_a_total, "basis"]) <= {"yearly changes", "no match", "no published total"}
    assert (years["sources"].notna() == from_a_total).all()


# --- the outputs ----------------------------------------------------------------------

@pytest.fixture(scope="module")
def table():
    if not TABLE_CSV.exists():
        pytest.skip(f"{TABLE_CSV.name} not written yet (make paper)")
    return pd.read_csv(TABLE_CSV)


@pytest.fixture(scope="module")
def summary():
    if not TABLE_JSON.exists():
        pytest.skip(f"{TABLE_JSON.name} not written yet (make paper)")
    return json.loads(TABLE_JSON.read_text())


def test_csv_has_the_columns_the_tests_and_paper_macros_read(table, summary):
    missing = [c for c in TABLE_COLUMNS + STATS_COLUMNS if c not in table.columns]
    assert not missing, f"national_comparison.csv lacks {missing}"
    assert not [k for k in STATS_KEYS if k not in summary], "national_comparison.json lacks keys paper_macros reads"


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


def test_switch_year_is_the_hand_set_table(table, summary):
    # faostat_switch_year is filled exactly for the crops in FAOSTAT_SWITCH (the JSON's copy), with
    # its "from" year; the corrected r exists only there. Vacuous while the table is empty.
    switch = {crop: int(entry["from"]) for crop, entry in summary["faostat_switch"].items()}
    rows = table.set_index("crop")
    assert set(rows.index[rows["faostat_switch_year"].notna()]) == set(switch)
    for crop, year in switch.items():
        assert int(rows.loc[crop, "faostat_switch_year"]) == year
    rest = rows[rows["faostat_switch_year"].isna()]
    assert rest["faostat_r_corrected"].isna().all() and rest["faostat_r_area_corrected"].isna().all()


def test_excluded_years_follow_the_suspected_defect_flags(table, summary):
    excluded = summary["excluded_years"]
    # Odisha's Summer rice area of 2012-13: agricultural year 2012, area only.
    assert excluded["rice"]["agricultural_area"] == [2012] and excluded["rice"]["faostat_area"] == [2012]
    assert "agricultural_prod" not in excluded["rice"]
    # Madhya Pradesh's 2009-10 filing leaves nothing out: every row is in its own agricultural year.
    assert "barley" not in excluded and "wheat" not in excluded
    # Maharashtra's small-millets total row reaches the millet sum on the bajra row, in area and production.
    assert 2010 in excluded["bajra"]["faostat_area"] and 2010 in excluded["bajra"]["faostat_prod"]
    # The CSV carries the same lists, per crop.
    rice = table.set_index("crop").loc["rice", "excluded_years"]
    assert "agricultural area [2012]" in rice and "faostat area [2012]" in rice


def test_letters_sit_where_the_caption_says(table):
    letters = table.set_index("crop")
    assert letters.loc["rice", "faostat_prod_letter"] == "a"
    assert letters.loc["coconut", "faostat_prod_letter"] == "b"
    assert letters.loc["bajra", "faostat_area_letter"] == "c" and letters.loc["bajra", "faostat_prod_letter"] == "c"
    assert letters.loc["bajra", "faostat_r_letter"] == "c"
    assert letters.loc["cottonlint", "faostat_prod_letter"] == "d"   # lint to seed cotton at FAO's 33%
    # Every other FAOSTAT cell carries no letter (the table has no ICRISAT letters).
    marked = {("rice", "prod"), ("coconut", "prod"), ("bajra", "area"), ("bajra", "prod"), ("bajra", "r"), ("cottonlint", "prod")}
    for crop, r in letters.iterrows():
        for measure in ("area", "prod", "r"):
            if (crop, measure) not in marked:
                assert pd.isna(r[f"faostat_{measure}_letter"]) or r[f"faostat_{measure}_letter"] == "", (crop, measure)

