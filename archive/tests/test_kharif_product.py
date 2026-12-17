"""pipeline/10_kharif_product.py: the fold, and the product's invariants once built.

The fold is checked on a toy frame shaped like stage 04's output. The product checks
run only when `make kharif-product` has been run (they skip otherwise), and then also
check the fold arithmetic on real cells against the unfolded stage-04 file.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "pipeline"))
_spec = importlib.util.spec_from_file_location("kharif", REPO / "pipeline" / "10_kharif_product.py")
kp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kp)

PRODUCT = kp.PRODUCT / kp.PRODUCT_FILE


def _toy_with_ids() -> pd.DataFrame:
    rows = [
        # one district, one crop, one year: Kharif + Autumn + Winter, all with both values
        ("IN.ADM2.00001", 2010, "Kharif", "Rice", 100.0, 200.0, "DES"),
        ("IN.ADM2.00001", 2010, "Autumn", "Rice", 10.0, 15.0, "DES"),
        ("IN.ADM2.00001", 2010, "Winter", "Rice", 50.0, 90.0, "DES"),
        # a Winter row with area but no production
        ("IN.ADM2.00002", 2010, "Kharif", "Rice", 30.0, 40.0, "DES"),
        ("IN.ADM2.00002", 2010, "Winter", "Rice", 5.0, None, "DES"),
        # seasons that must leave
        ("IN.ADM2.00001", 2010, "Rabi", "Wheat", 70.0, 200.0, "DES"),
        ("IN.ADM2.00001", 2010, "Whole Year", "Coconut", 3.0, 9.0, "DES"),
        # a year before the start
        ("IN.ADM2.00001", 1997, "Kharif", "Rice", 1.0, 1.0, "DES"),
        # a UPAG row, and the workbook's row for the same district under another spelling
        ("IN.ADM2.00001", 2023, "Kharif", "Rice", 120.0, 250.0, "UPAG"),
        ("IN.ADM2.00001", 2023, "Kharif", "Rice", 120.0, 250.0, "DES"),
        # a 2023 workbook row for a crop UPAG does not carry: kept
        ("IN.ADM2.00001", 2023, "Kharif", "Potato", 7.0, 70.0, "DES"),
    ]
    return pd.DataFrame(rows, columns=["ADM2_ID", "Year", "Season", "Source crop",
                                       "Area Planted: ha", "Quantity Produced: MT",
                                       "Publication Name"])


def test_fold_keeps_family_relabels_and_reports():
    folded, report, n_dropped = kp.fold_kharif(_toy_with_ids())
    assert set(folded["Season"]) == {"Kharif"}
    assert len(folded) == 7                                  # 3 + 2 + UPAG rice + workbook potato
    assert n_dropped == 1                                    # the workbook's duplicate of UPAG's rice row
    assert folded["Year"].min() == 2010
    r = report.set_index(["ADM2_ID", "Year", "Source crop"])
    assert r.loc[("IN.ADM2.00001", 2010, "Rice"), "seasons_area"] == "Autumn+Kharif+Winter"
    assert not r.loc[("IN.ADM2.00001", 2010, "Rice"), "seasons_differ"]
    assert r.loc[("IN.ADM2.00002", 2010, "Rice"), "seasons_area"] == "Kharif+Winter"
    assert r.loc[("IN.ADM2.00002", 2010, "Rice"), "seasons_production"] == "Kharif"
    assert r.loc[("IN.ADM2.00002", 2010, "Rice"), "seasons_differ"]
    assert r.loc[("IN.ADM2.00001", 2023, "Rice"), "source"] == "UPAG"
    assert r.loc[("IN.ADM2.00001", 2023, "Potato"), "source"] == "DES"
    assert r.loc[("IN.ADM2.00001", 2010, "Rice"), "source"] == "DES"


@pytest.fixture(scope="module")
def product() -> pd.DataFrame:
    if not PRODUCT.exists():
        pytest.skip("run `make kharif-product` first")
    return pd.read_csv(PRODUCT, low_memory=False)


def test_product_shape(product):
    # a late-reporting row keeps its district id, which can coincide with a group's id
    assert not product.duplicated(["stable_id", "year", "crop", "late_reporting"]).any()
    assert not product[~product["late_reporting"]].duplicated(["stable_id", "year", "crop"]).any()
    assert set(product["season"]) == {"Kharif"}
    assert product["year"].min() == kp.START_YEAR and product["year"].max() == kp.LAST_AG_YEAR
    assert (product["base_year"] == kp.BASE_YEAR).all()
    assert (product["ag_year"] == product["year"].map(lambda y: f"{y}-{(y + 1) % 100:02d}")).all()


def test_product_sources(product):
    des = product[product["year"] <= 2022]
    assert (des["source"] == "DES").all()
    upag_years = product[product["year"] >= 2023]
    assert upag_years["source"].str.contains("UPAG").all()      # every 2023-24 cell has a UPAG constituent
    assert upag_years.loc[upag_years["crop"] == "Rice", "source"].eq("UPAG").all()


def test_product_completeness_and_yield(product):
    live = product[~product["late_reporting"]]
    for ind in ("area", "production", "yield"):
        c = live[f"{ind}_completeness"].dropna()
        assert c.between(0, 1).all()
        # n_constituents can exceed n_in_group in a split year (the package accepts a
        # district's report one year before the lineage counts it); completeness is capped
        assert (live[f"{ind}_n_constituents"].dropna() >= 1).all()
    # Where area, production and yield were computed over the same districts, yield is
    # exactly production over area. (`complete_all` alone is not enough: in a split year
    # the area can carry one more accepted district than the production does.)
    same_units = ((live["area_constituent_ids"] == live["yield_constituent_ids"])
                  & (live["production_constituent_ids"] == live["yield_constituent_ids"]))
    full = live[same_units & live["yield_mt_ha"].notna() & (live["area_ha"] > 0)]
    assert len(full) > 100_000
    ratio = full["production_mt"] / full["area_ha"]
    assert ((ratio - full["yield_mt_ha"]).abs() <= 1e-6 * ratio.abs().clip(lower=1)).all()


def test_product_joins_to_boundary(product):
    with open(kp.PRODUCT / f"stable_{kp.BASE_YEAR}.geojson") as fh:
        ids = {f["properties"]["stable_id"] for f in json.load(fh)["features"]}
    live = product[~product["late_reporting"]]
    assert set(live["stable_id"]) <= ids
    gpd = pytest.importorskip("geopandas")
    gpkg = gpd.read_file(kp.PRODUCT / f"stable_{kp.BASE_YEAR}.gpkg")
    assert len(gpkg) == len(ids)


def test_fold_arithmetic_on_real_cells(product):
    """Twenty group cells: the product's area equals the K+A+W sum over its constituents.

    Summed from the folded district file (the fold's own output, after the one-source
    rule for 2023), so this checks stages 05 and 06 did nothing but sum.
    """
    folded = pd.read_csv(kp.BUILD / "04_kharif_folded.csv", low_memory=False,
                         usecols=["ADM2_ID", "Year", "Source crop", "Area Planted: ha"])
    by_unit = folded.groupby(["ADM2_ID", "Year", "Source crop"])["Area Planted: ha"].sum()
    sample = product[~product["late_reporting"] & product["area_constituent_ids"].notna()]
    sample = sample[sample["crop"] == "Rice"].sample(20, random_state=0)
    for _, row in sample.iterrows():
        units = row["area_constituent_ids"].split(",")
        expected = sum(by_unit.get((u, row["year"], row["crop"]), 0.0) for u in units)
        assert abs(expected - row["area_ha"]) <= 1e-6 * max(1.0, expected), (row["stable_id"], row["year"])
