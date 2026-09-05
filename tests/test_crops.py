"""figures/_crops.py: the names and order every figure shares."""

import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "figures"))
import _crops  # noqa: E402


def test_every_slug_has_a_printed_name_and_a_group():
    missing_name = [s for s in _crops.SOURCE_TO_SLUG.values() if s not in _crops.CROP_DISPLAY]
    missing_group = [s for s in _crops.SOURCE_TO_SLUG.values() if s not in _crops.CROP_GROUP_OF]
    assert not missing_name and not missing_group


def test_order_has_no_duplicates_and_covers_the_display_names():
    assert len(_crops.CROP_ORDER) == len(set(_crops.CROP_ORDER))
    assert set(_crops.CROP_ORDER) == set(_crops.CROP_DISPLAY)


def test_icrisat_crops_are_known():
    assert set(_crops.ICRISAT_CROPS) <= set(_crops.CROP_ORDER)


def test_comparison_grid_puts_shared_crops_first_in_canonical_order():
    order = _crops.comparison_grid_order(["banana", "wheat", "sesamum", "rice", "jute"])
    assert order == ["rice", "wheat", "sesamum", "jute", "banana"]


def test_source_to_slug_matches_stage_05_lookup():
    lookup = REPO / "out" / "05_model_inputs" / "crop_lookup.csv"
    if not lookup.exists():
        pytest.skip("run `make all` first")
    d = pd.read_csv(lookup).drop_duplicates("slug")
    from_pipeline = dict(zip(d["crop"], d["slug"]))
    assert from_pipeline == _crops.SOURCE_TO_SLUG
