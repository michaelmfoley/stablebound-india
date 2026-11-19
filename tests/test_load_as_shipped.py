"""India's lineage master loads as shipped, and is the India the pipeline always had.

``lineage/`` holds the master tables under their own names and headers, and a
``stablebound.json`` that tells the stablebound package how to read them
(``pipeline/_lineage.py``). These tests load that folder exactly as it sits in
the repository — nothing converted — and check it against numbers recorded
BEFORE the change, on 18 Nov 2026, from ``Lineage("IN")`` (the copy then
bundled inside stablebound 0.1.5; run B0 of the unbundle plan,
[a local plan file]). They come from
that run, not from the code under test, so a wrong mapping, fact or rule shows
up here as a changed number.

Also here, moved from the stablebound package with India's name rules: the
checks that India's names are tidied the India way.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "pipeline"))

import _lineage  # noqa: E402
from _lineage import (  # noqa: E402
    deposit_description,
    description_path,
    india_facts,
    india_lineage,
    india_tables,
)
from _paths import resolve_root  # noqa: E402

# --- the B0 anchors (18 Nov 2026, Lineage("IN") on stablebound 0.1.5) -----------

UNITS_BY_YEAR = {1991: 467, 1997: 523, 2000: 592, 2001: 592, 2011: 641, 2014: 674,
                 2019: 723, 2022: 745, 2024: 785, 2025: 778}
NORMALIZED = {
    "Bijapur Dist.": "bijapur",
    "Dr. B.R. Ambedkar Konaseema": "br ambedkar konaseema",
    "Hamirpur District": "hamirpur",
    "Shri Ganganagar": "ganganagar",
    "Sri Potti Sriramulu Nellore": "potti sriramulu nellore",
    "Villupuram (TN)": "villupuram",
}


@pytest.fixture(scope="module")
def ln():
    """India as shipped, with nothing taken from any list built into the package."""
    mp = pytest.MonkeyPatch()
    try:
        import stablebound.data as builtin  # gone once the package ships no country data
    except ImportError:
        builtin = None
    if builtin is not None and "IN" in getattr(builtin, "BUNDLED_COUNTRIES", {}):
        mp.delitem(builtin.BUNDLED_COUNTRIES, "IN")
    try:
        lineage = india_lineage()
        _ = lineage.relationship_table, lineage.baseline, lineage.graph(level=1)
        yield lineage
    finally:
        mp.undo()


def test_the_facts(ln):
    assert (ln.admin_level, ln.validity_start_year, ln.coverage_end_year, ln.min_year) == \
        (2, 1991, 2025, 1991)
    assert "1991" in ln.notes


def test_the_tables_as_loaded(ln):
    assert len(ln.lineage.events) == 1019
    assert len(ln.relationship_table) == 1019
    assert len(ln.baseline) == 467
    assert len(ln.name_change_log) == 50
    assert set(ln.baseline.columns) >= {"unit_id", "name", "coarse_id", "coarse_name"}


@pytest.mark.parametrize("year, n", sorted(UNITS_BY_YEAR.items()))
def test_districts_per_year(ln, year, n):
    assert len(ln.snapshot(year=year)) == n


def test_states_in_1991(ln):
    from stablebound.snapshot import build_snapshot
    from stablebound.validate import coarse_universe

    adm1 = ln.graph(level=1)
    universe = coarse_universe(ln.lineage, adm1, baseline=ln.baseline)
    assert len(set(build_snapshot(adm1, 1991, additional_units=universe))) == 32


def test_validation_findings(ln):
    issues = list(ln.validation_issues)
    assert len(issues) == 45
    assert {i.severity for i in issues} == {"info"}


@pytest.mark.parametrize("raw, expected", sorted(NORMALIZED.items()))
def test_names_are_tidied_the_india_way(ln, raw, expected):
    assert ln.default_normalizer(raw) == expected


def test_desagri_state_suffix_is_stripped_narrowly(ln):
    """Moved from stablebound's tests/test_match.py with India's rules.

    DESAGRI writes "Villupuram (TN)". Stripping it took statistics-name
    matching from 79% to 97.5% (13,503 -> 16,616 of 17,049 combinations).
    Only 2-3 capitals in trailing parentheses, so a genuine parenthetical
    in a unit name survives.
    """
    norm = ln.default_normalizer
    assert norm("Beed (MH)") == "beed"
    assert norm("Saran (BR)") == "saran"
    assert norm("Bilaspur") == "bilaspur"
    assert norm("North And Middle Andaman") == "north and middle andaman"
    assert "kanpur" in norm("Kanpur (Rural)")


def test_a_normalizer_passed_to_a_call_still_wins(ln):
    def custom(s):
        return s.upper()

    assert ln._resolve_normalizer(custom) is custom


# --- the description and the rest of the pipeline agree --------------------------


def test_description_and_paths_name_the_same_files():
    root, layout = resolve_root()
    assert description_path(root, layout).name == "stablebound.json"  # raises if they disagree


def test_a_disagreement_with_paths_is_caught(monkeypatch):
    """Positive control for the check above."""
    swapped = dict(_lineage.TABLE_KEYS, relationship_table="lineage_adm1",
                   coarse_lineage="lineage_adm2")
    monkeypatch.setattr(_lineage, "TABLE_KEYS", swapped)
    with pytest.raises(RuntimeError, match="disagree"):
        description_path()


def test_india_tables_are_the_unmerged_tables():
    t = india_tables()
    assert len(t["relationship_table"]) == 969  # 1019 events less the 50 name changes
    assert len(t["coarse_lineage"]) == 12
    assert len(t["name_change_log"]) == 50 and "level" in t["name_change_log"].columns
    assert len(t["baseline"]) == 467


def test_india_facts_carry_everything_but_the_files():
    f = india_facts()
    assert set(f) == {"admin_level", "coarse_lineage_path", "validity_start_year",
                      "coverage_end_year", "notes", "normalizer"}
    assert f["admin_level"] == 2 and f["normalizer"]("Villupuram (TN)") == "villupuram"


def test_the_deposit_description_differs_only_in_file_names():
    root, layout = resolve_root()
    master = json.loads(description_path(root, layout).read_text())
    deposit = deposit_description(root, layout, {
        "lineage_adm2": "intermediates/lineage_adm2.xlsx",
        "lineage_adm1": "intermediates/lineage_adm1.xlsx",
        "name_change_log": "intermediates/name_changes.xlsx",
        "baseline_1991": "intermediates/baseline_1991.csv",
    })
    same = {k for k in master if k not in ("files", "_about")}
    assert {k: deposit[k] for k in same} == {k: master[k] for k in same}
    assert deposit["files"] == {
        "relationship_table": "lineage_adm2.xlsx",
        "coarse_lineage": "lineage_adm1.xlsx",
        "baseline": "baseline_1991.csv",
        "name_change_log": "name_changes.xlsx",
    }
