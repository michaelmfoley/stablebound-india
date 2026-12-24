"""The paper's macros — generate the manuscript's numbers from the data, and check the typed ones.

(Until 2026-12-16 this was pipeline/07_paper_stats.py, "stage 07". It makes paper evidence, not
the product, so it lives in analysis/.)

This stage generates every number reported in the paper. It computes what the pipeline can compute, writes
LaTeX macros, and reports each value against what the manuscript currently claims.

    \\input{stats.tex}  in the preamble, then write
    \\NterritorialChanges territorial changes

It reports values but does not edit the paper.

WHAT IT CANNOT YET COMPUTE
--------------------------
Everything in the paper has been fully resolved, but checks exist for if this changes in the future.

OUTPUTS
-------
  out/analysis/paper_macros/stats.tex       the macros
  out/analysis/paper_macros/crop_table.tex  the appendix crop table, generated from the crosswalk

    python analysis/paper_macros.py
    python analysis/paper_macros.py --strict    # stop if any input in PAPER_INPUTS is missing
"""

from __future__ import annotations

import argparse
import json
import math  # 2026-12-24: the pooled background-rate test (BreakpointExpectedPooled)
import re   # 2026-12-17: the decimal-claim comparison in compute()
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "pipeline"))
from _paths import record, require, reset_stage, resolve_root  # noqa: E402
from _window import (BASE_YEAR, PUB_END, PUB_START, RELEASE_END, RELEASE_START,  # noqa: E402
                     in_window, label,
                     ANALYSIS_START, ANALYSIS_END)

#: Event types that move LAND between districts, as opposed to renaming one or
#: changing where it sits in the hierarchy. The manuscript counts these separately.
TERRITORIAL = {"Split", "Merge", "Redistribute"}

#: The shapefile's vintage window. NOT the publication window, and the difference
#: is deliberate — see the note at the counting site in compute(). It starts at the base
#: year (a typed 1997 until 2026-12-17): an event dated Y first appears in the snapshot of
#: Y+1, so splits dated before the base year are already inside the base-year boundary.
#: Same rule as split_overview_map's WINDOW_START.
SHAPEFILE_VINTAGE = (BASE_YEAR, 2023)

#: stats.tex is written in sections, one per part of the work, in the paper's order, so a
#: reader can see which macros come from which analysis. compute() tags each quantity by
#: placing a section marker before it (section(...)); a section may be added to from
#: several places in compute() and is still written as one block.
S_LINEAGE = "Relationship table and administrative snapshots (lineage master, stage 03)"
S_STATS = "Source crop statistics and their processing (stages 01-05)"
S_MATCH = "Name matching, misattribution and shapefile dating (stages 04 and 08, shapefile_vintage, split_overview_map)"
S_STABLE = "Stable boundary product (stages 06 and 06b, base-year trade-off, stable_boundary_map, base_year_tradeoff_plot)"
S_CASE = "Case study: Amritsar (case_study_amritsar)"
S_BREAK = "Breakpoint analysis (breakpoint_attribution, breakpoint_enrichment, breakpoint_sensitivity)"
S_ADAPT = "Adaptive coarsening (adaptive_coarsening_rate)"
S_ICR = "ICRISAT comparison (icrisat_comparison, matched_event_breakpoints)"
S_NAT = "National comparison with the FAOSTAT and ICRISAT series (national_comparison)"
SECTION_ORDER = [S_LINEAGE, S_STATS, S_MATCH, S_STABLE, S_CASE, S_BREAK, S_ADAPT, S_ICR, S_NAT]
_MARK = "__section__"


def section(title: str) -> tuple:
    """A marker row: every quantity after it, until the next marker, belongs to this section."""
    assert title in SECTION_ORDER, title
    return (_MARK, title, "", "")


#: Settings the paper states as typed numbers (they are choices, not results, so they get
#: no macro). Each is read from the code that uses it and checked here, so the text cannot
#: drift from the code: (where it is typed, file, setting name, value the paper states).
PAPER_SETTINGS = [
    ("essd: 0.17 for cotton bales", "pipeline/_standardize.py", "conversion_map.cotton.factor", 0.17),
    ("essd: 0.18 for jute and mesta bales", "pipeline/_standardize.py", "conversion_map.jute.factor", 0.18),
    ("essd: 0.18 for jute and mesta bales", "pipeline/_standardize.py", "conversion_map.mesta.factor", 0.18),
    ("essd: dividing by 1,563 for coconut nuts", "pipeline/_standardize.py", "COCONUT_NUTS_PER_TONNE", 1563),
    ("essd fig:DistrictReporting caption: the seven crops", "figures/data_coverage.py", "TOP_N_COVERAGE", 7),
    ("essd abstract: the three largest crops by area in each district", "analysis/breakpoint_attribution.py",
     "TOP_N_HEADLINE", 3),
]


def _setting(path: Path, name: str):
    """A literal setting from a script, read from its source without running the script.

    `name` is a variable name, optionally reaching into dict literals with dots
    (conversion_map.cotton.factor). The first assignment to that name anywhere in the file
    is used. Returns None when the name, a key, or a literal value is not found, which the
    check treats as a failure rather than a pass.
    """
    import ast
    head, *keys = name.split(".")
    for node in ast.walk(ast.parse(path.read_text())):
        targets = node.targets if isinstance(node, ast.Assign) else (
            [node.target] if isinstance(node, ast.AnnAssign) else [])
        if not any(isinstance(t, ast.Name) and t.id == head for t in targets) or node.value is None:
            continue
        value = node.value
        for key in keys:
            if not isinstance(value, ast.Dict):
                return None
            matches = [v for k, v in zip(value.keys, value.values)
                       if isinstance(k, ast.Constant) and k.value == key]
            if not matches:
                return None
            value = matches[0]
        try:
            return ast.literal_eval(value)
        except ValueError:
            return None
    return None


def _fmt(value) -> str:
    r"""Format a number for console display, with thousands separators.

    Years are excluded: \NstatYearFirst should read 1998, not 1,998. The range
    test is how a year is told apart from a count, since both are plain ints.
    """
    if isinstance(value, int) and not (1900 <= value <= 2100):
        return f"{value:,}"
    return str(value)


#: Quantities the pipeline cannot yet produce, and why. Listed so the coverage
#: report shows the gap instead of implying full coverage [FULLY RESOLVED].
UNRESOLVED: list[tuple[str, str, str, str]] = []

#: Sentences that assert a pattern, checked against the outputs: (the claim, holds?). Filled
#: by compute(); main() prints them and exits non-zero if one fails, after writing stats.tex.
CLAIM_CHECKS: list[tuple[str, bool]] = []


# --- every file under out/ that feeds a macro or table (begin, 2026-12-16) --- why: compute()
# skips the macros of an absent input (so 07 can run before the analyses), which on a fresh
# build would silently drop paper numbers. `--strict` (used by `make paper`) stops instead.
# Keep in step with the reads in compute() and main().
PAPER_INPUTS = (
    "02b_crop_stats_coded.csv", "03_admin_snapshots.csv", "04_crop_stats_with_ids.csv",
    "04_matching/match_log.csv",
    "05_model_inputs/crop_stats_long.csv", "05_model_inputs/dropped_whole_year.csv",
    "02_diagnostics/whole_year_rabi_dating.csv", "05_model_inputs/whole_year_rabi_dated.csv",
    f"06_stabilized/stable_{BASE_YEAR}.geojson", "06_stabilized/crop_stats_stabilized.csv",
    "analysis/base_year_tradeoff/base_year_tradeoff.json",
    "08_misattribution/numbers.json",
    "analysis/breakpoint_attribution/numbers.json", "analysis/matched_event_breakpoints/numbers.json",
    "analysis/breakpoint_sensitivity/summary.json", "analysis/breakpoint_sensitivity/production/numbers.json",
    "analysis/breakpoint_sensitivity/production/breakpoint_enrichment_numbers.json",
    "analysis/icrisat_comparison/numbers.json",
    "analysis/national_comparison/national_comparison.csv", "analysis/national_comparison/national_comparison.json",
    "tools/shapefile_vintage/geolocet_2024.json", "tools/shapefile_vintage/gadm_4.1.json",
    "tools/shapefile_vintage/gaul_2025.json",
    "figures/case_study_amritsar/numbers.json", "figures/split_overview_map/numbers.json",
    "figures/breakpoint_enrichment/numbers.json",
    "figures/adaptive_coarsening_rate/numbers.json",
    "figures/stable_boundary_map/numbers.json",
)
# --- every file under out/ that feeds a macro or table (end) ---


def compute(root: Path, layout: str, out: Path) -> list[dict]:
    """Return one row per quantity: macro name, computed value, paper's claim, how."""
    # Read the administrative sources and this pipeline's own outputs. dtype=str on
    # the lineage ids keeps their leading zeros.
    lineage = pd.read_excel(require("lineage_adm2", root, layout),
                            dtype={"PARENT_ID": str, "CHILD_ID": str})
    state_lineage = pd.read_excel(require("lineage_adm1", root, layout))
    name_changes = pd.read_excel(require("name_change_log", root, layout))
    snapshots = pd.read_csv(out / "03_admin_snapshots.csv", dtype=str)
    stats = pd.read_csv(out / "04_crop_stats_with_ids.csv", low_memory=False)
    long_form = pd.read_csv(out / "05_model_inputs/crop_stats_long.csv")

    # Stages 08 and 09 are analyses rather than products, so they run separately
    # and may not have been executed. Absent is not the same as zero: skip their
    # macros rather than emit a wrong number, exactly as the crop table does.
    def _numbers(rel: str) -> dict:
        path = out / rel / "numbers.json"
        return json.loads(path.read_text()) if path.exists() else {}

    misattrib = _numbers("08_misattribution")
    breakpoints = _numbers("analysis/breakpoint_attribution")

    # split_overview_map writes its own count. Read it rather than re-walking the name-keeper
    # chains here: two implementations of the same definition is how they drift.
    split_map = _numbers("figures/split_overview_map")
    amritsar = _numbers("figures/case_study_amritsar").get("Amritsar", {})
    enrichment = _numbers("figures/breakpoint_enrichment")
    bp_rate = _numbers("figures/adaptive_coarsening_rate")

    # The released product: the package's long form from stage 06, trimmed to the
    # release window by construction. Late-reporting rows are excluded from the
    # completeness share because their completeness columns are NA by design.
    stabilized = pd.read_csv(out / "06_stabilized/stats_aggregated.csv", low_memory=False)
    late = stabilized["late_reporting"].astype(str).str.lower().eq("true")
    is_yield = stabilized["variable"].str.endswith("_yield_mt_ha")
    live_extensive = stabilized[~late & ~is_yield]
    incomplete_share = round(
        100 * (~live_extensive["complete"].astype(str).str.lower().eq("true")).mean(), 2)
    
    # How much of the record sits in merged stable polygons, which affects the breakpoint analysis.
    constituents = stabilized.groupby("stable_id")["n_constituents"].max()
    # --- merged-group size from the boundaries (begin, 2026-12-22, Michael) --- why:
    # n_constituents is the most districts that reported in any one row, so a group whose
    # districts never reported side by side (DES kept reporting the parent, or the split
    # came after the window) counted as one district: 123 merged groups where the base-year
    # boundaries hold 139. The adaptive experiment counts present-day districts from the
    # same file, so the two sides of the paper's comparison now count the same thing.
    # Groups with statistics only, as before. SharePointsSingleDistrict keeps the old count.
    _features = json.loads((out / "06_stabilized" / f"stable_{BASE_YEAR}.geojson").read_text())["features"]
    districts = pd.Series({f["properties"]["stable_id"]: int(f["properties"]["n_modern"])
                           for f in _features}).reindex(constituents.index)
    if districts.isna().any():
        raise SystemExit(f"stable groups with statistics missing from stable_{BASE_YEAR}.geojson: "
                         f"{list(districts[districts.isna()].index)[:5]}")
    n_merged_polygons = int((districts > 1).sum())
    merged_median_constituents = int(districts[districts > 1].median())
    merged_mean_constituents = round(float(districts[districts > 1].mean()), 1)
    # --- merged-group size from the boundaries (end) ---
    area_rows = stabilized[stabilized["variable"].str.endswith("_area_ha")]
    share_points_single = int(round(100 * (area_rows["stable_id"].map(constituents) <= 1).mean()))
    stable_geojson = out / "06_stabilized" / f"stable_{BASE_YEAR}.geojson"
    n_stable_polygons = (len(json.loads(stable_geojson.read_text())["features"])
                         if stable_geojson.exists() else None)

    # The relationship-table validator's findings on the India lineage master,
    # loaded as shipped (lineage/stablebound.json; see pipeline/_lineage.py).
    # Only a missing package is tolerated: a broken description or table must
    # stop the stage, not silently blank the paper's numbers.
    try:
        from _lineage import india_lineage
        lineage_findings = list(india_lineage(root, layout).validation_issues)
        n_findings = len(lineage_findings)
        n_findings_error = sum(1 for i in lineage_findings if i.severity == "error")
        n_findings_warning = sum(1 for i in lineage_findings if i.severity == "warning")
    except ImportError:  # pragma: no cover - package absent
        n_findings = n_findings_error = n_findings_warning = None

    released = long_form[long_form.year.between(RELEASE_START, RELEASE_END)]

    # The manuscript's headline "1030 changes" is the sum of four different things,
    # counted from three different files. Keeping them as separate variables is
    # what makes that sum auditable.
    n_district_territorial = int(lineage.EVENT_TYPE.isin(TERRITORIAL).sum())
    n_state_territorial = int(state_lineage.EVENT_TYPE.isin(TERRITORIAL).sum())
    n_hierarchy_changes = int((lineage.EVENT_TYPE == "Coarse").sum())
    n_renames = len(name_changes)

    units_per_year = snapshots.groupby("YEAR").ADM2_ID.nunique()
    long_form_in_window = long_form[in_window(long_form.year)]

    # Districts where a split produced a child that kept the parent's name — the
    # case that makes naive name-matching silently wrong.
    splits = lineage[lineage.EVENT_TYPE == "Split"]
    kept_parent_name = splits[
        splits.PARENT_NAME.astype(str).str.strip().str.lower()
        == splits.CHILD_NAME.astype(str).str.strip().str.lower()]
    # NOT the publication window. This counts LINEAGE EVENTS against the shipped
    # shapefile's 2023/24 vintage, so it is pinned to the shapefile, not to which
    # years of statistics we release. Same distinction as split_overview_map's WINDOW_END.
    kept_name_in_vintage = kept_parent_name[
        (kept_parent_name.EVENT_YEAR >= SHAPEFILE_VINTAGE[0])
        & (kept_parent_name.EVENT_YEAR <= SHAPEFILE_VINTAGE[1])]

    # (macro name, computed value, what the paper says, how it was derived).
    # "-" as the claim means the paper does not state it, so nothing is compared.
    # The "paper says" column records what the submitted manuscript states.
    # Against an earlier draft every one of these read NO, which is the point. "-" means the paper
    # states the quantity only through its macro, so there is nothing to compare.
    quantities = [
        section(S_LINEAGE),
        ("NterritorialChanges", n_district_territorial + n_state_territorial, "734",
         "ADM2 territorial + ADM1 territorial"),
        ("NhierarchyChanges", n_hierarchy_changes, "247", "ADM2 Coarse events"),
        ("NnameChanges", n_renames, "50", "rows in the name-change log"),
        ("NtotalChanges",
         n_district_territorial + n_state_territorial + n_hierarchy_changes + n_renames,
         "1031", "sum of the above"),
        section(S_STATS),
        # --- crop count (2026-12-09) --- Michael on Overleaf: Other Pulses of Kharif and of Rabi are
        # different crops, so it counts once per CPCv2 code it carries (was distinct Source crop, 50).
        # max(..., 0): since 2026-12-15 Other Pulses is excluded, and "- 1" alone undercounted by one.
        ("Ncrops", int(stats["Source crop"].nunique())
         + max(int(stats.loc[stats["Source crop"] == "Other Pulses", "Crop"].nunique()) - 1, 0), "48",
         "distinct Source crop - other kharif pulses and other rabi pulses are distinct"),
        ("NcropCodes", int(stats["Crop"].nunique()), "48",
         "distinct CPCv2 codes (Other Pulses carries one per season)"),
        # Three different quantities; the manuscript uses the first two. The
        # release is trimmed to RELEASE_START-RELEASE_END; the analysis window is
        # what the figures and validation numbers are computed over; stage 05's
        # long form is internal and carries every published year.
        ("NstatRecords", len(released), "-",
         f"district-level area+production records as reported, before aggregation to stable groups, "
         f"{RELEASE_START}-{RELEASE_END}"),
        ("NstatRecordsAnalysis", len(long_form_in_window), "-",
         f"long-form rows in the ANALYSIS window, {label()}"),
        ("NstatRecordsInternal", len(long_form), "-",
         f"stage 05's internal long form, {int(long_form.year.min())}-"
         f"{int(long_form.year.max())} (not released)"),
        section(S_STABLE),
        ("NstabilizedRows", int((~is_yield).sum()), "-",
         "area+production rows in the stabilized product (stats_aggregated.csv)"),
        ("NyieldRows", int(is_yield.sum()), "-",
         "yield rows in the stabilized product, one per cell where at least one "
         "district reported both production and area"),
        ("NareaRows", int(stabilized["variable"].str.endswith("_area_ha").sum()), "-",
         "area rows in the stabilized product (stats_aggregated.csv)"),
        ("NproductionRows", int(stabilized["variable"].str.endswith("_production_mt").sum()), "-",
         "production rows in the stabilized product (stats_aggregated.csv)"),
        ("NlateReportingRows", int(late.sum()), "-",
         "stabilized rows flagged late_reporting (filed under the reporting unit)"),
        ("NlateReportingUnits", int(stabilized.loc[late, "stable_id"].nunique()), "-",
         "distinct reporting units behind the late_reporting rows"),
        ("PctIncomplete", incomplete_share, "-",
         "share of non-late area/production rows with complete = False"),
        ("NstableGroupsWithData", int(stabilized.loc[~late, "stable_id"].nunique()), "-",
         f"stable polygons carrying statistics on the {BASE_YEAR} product"),
        ("NstablePolygonsBase", n_stable_polygons, "-",
         f"polygons in stable_{BASE_YEAR}.geojson (matched + unmatched sentinels)"),
        section(S_LINEAGE),
        ("NbaselineUnits", int(units_per_year.get("1991", 0)), "467",
         "districts in the 1991 baseline (the 1991 snapshot)"),
        # The snapshot AFTER the 1991 events, per the year+1 convention: a change
        # dated 1991 is in force from 1992.
        ("NdistrictsAfterNinetyOne", int(units_per_year.get("1992", 0)), "478",
         "snapshot AFTER the 1991 events (year+1 convention)"),
        ("NdistrictsTwoThousandOne", int(units_per_year.get("2001", 0)), "592",
         "districts in the 2001 snapshot (as of 1 January 2001)"),
        ("NdistrictsTwoThousandTwo", int(units_per_year.get("2002", 0)), "599",
         "districts in the 2002 snapshot (after the 2001 events)"),
        ("NdistrictsTwentyEleven", int(units_per_year.get("2011", 0)), "641",
         "districts in the 2011 snapshot"),
        ("NdistrictsTwentyTwelve", int(units_per_year.get("2012", 0)), "646",
         "districts in the 2012 snapshot (after the 2011 events)"),
        ("NdistrictsTwentyTwentyOne", int(units_per_year.get("2021", 0)), "736",
         "districts in the 2021 snapshot"),
        ("NdistrictsTwentyTwentyFour", int(units_per_year.get("2024", 0)), "785",
         "districts in the 2024 snapshot (the shapefile's vintage)"),
        ("NdistrictsTwentyTwentyFive", int(units_per_year.get("2025", 0)), "778",
         "districts in the 2025 snapshot"),
        ("NsameNameSplits", int(kept_name_in_vintage.CHILD_ID.nunique()), "-",
         f"splits {SHAPEFILE_VINTAGE[0]}-{SHAPEFILE_VINTAGE[1]} whose child kept the parent name; counted on LINEAGE "
         "events, so it differs from NsplitKeepingParentName, which counts modern "
         "districts in the shipped shapefile"),
        section(S_STATS),
        ("NdataYearFirst", RELEASE_START, str(RELEASE_START),
         "first year of the released dataset"),
        ("NdataYearLast", RELEASE_END, str(RELEASE_END),
         "last year of the released dataset"),
        ("NsourceYearLast", int(stats.Year.max()), "-",
         "last harvest year the sources publish (excluded from the release)"),
        ("NstatYearFirst", PUB_START, str(PUB_START),
         "first year of the analysis window"),
        ("NstatYearLast", PUB_END, str(PUB_END), "last year of the analysis window"),
        section(S_LINEAGE),
        ("NlineageYearFirst", int(lineage.EVENT_YEAR.min()), "1991",
         "first lineage event year"),
        # The paper's "1991-2025" is the relationship table's COVERAGE window, not
        # its event range: the last recorded event is 2024 and 2025 is the state
        # carried forward. Different quantities, so this one is not compared.
        ("NlineageEventYearLast", int(lineage.EVENT_YEAR.max()), "-",
         "last lineage event year"),
        ("NlineageCoverageLast", 2025, "2025", "relationship table coverage end"),
    ]

    if n_findings is not None:
        quantities += [
            section(S_LINEAGE),
            ("NlineageFindings", n_findings, "45",
             "validate_lineage findings on the India lineage master (all informational)"),
            ("NlineageErrors", n_findings_error, "0", "of which error severity"),
            ("NlineageWarnings", n_findings_warning, "0", "of which warning severity"),
        ]

    # Name matches filed under an ancestor district (2026-12-24, Michael): Sect. 2 and Appendix C
    # typed "413 of the 16,314", which no longer reproduced. Stage 04's match log has one row per
    # (state, district, year) name; rows tagged "+ancestor_walk" are names the statistics report
    # before the district's official creation, filed under the parent that still covered the area.
    # The 'filter' rows (Delhi's state total, 2008-2020) are dropped, not matched, so they are not
    # counted as name matches.
    match_log_path = out / "04_matching" / "match_log.csv"
    if match_log_path.exists():
        match_log = pd.read_csv(match_log_path, usecols=["method"])
        matched = match_log[match_log["method"] != "filter"]
        quantities += [
            section(S_LINEAGE),
            ("NnameMatches", len(matched), "-",
             "stage 04 match log: (state, district, year) names matched to a district (Delhi's filtered state total excluded)"),
            ("NmatchMovedToParent", int(matched["method"].str.contains("ancestor_walk", regex=False).sum()), "-",
             "stage 04 match log: of those, names filed under the parent district (reported before official creation)"),
        ]

    # Stage 08 -- naive name-matching against a modern shapefile. The figures
    # moved when the duplicate-id gate was enforced: with two features sharing
    # one id, one district's area was counted against another's lineage.
    if misattrib:
        quantities += [
            section(S_MATCH),
            ("MisattributedArea", misattrib["pct_headline"], "24.47%",
             f"stage 08: (misattributed + unmatchable) share of land area at {BASE_YEAR}"),
            ("MisattributedOnly", misattrib["pct_misattributed"], "21.43%",
             f"stage 08: misattributed share of land area at {BASE_YEAR}"),
            ("UnmatchedArea", misattrib["pct_unmatched"], "3.03%",
             f"stage 08: unmatchable share of land area at {BASE_YEAR}"),
        ]

    # case_study_amritsar -- the Amritsar case study: log-detrended residual sigma of the
    # name-matched and stable series, and the inflation the split causes.
    if amritsar:
        m = amritsar["metrics"]
        quantities += [
            section(S_CASE),
            ("AmritsarAreaInflationPct", round(m["area"]["inflation_pct"]), "-",
             "case_study_amritsar: area residual sigma inflation, name-matched vs stable (%)"),
            ("AmritsarProductionInflationPct", round(m["production"]["inflation_pct"]), "-",
             "case_study_amritsar: production residual sigma inflation (%)"),
            ("AmritsarYieldInflationPct", round(m["yield"]["inflation_pct"], 1), "-",
             "case_study_amritsar: yield residual sigma inflation (%)"),
            ("AmritsarSigmaAreaNaive", m["area"]["sigma_naive"], "-", "case_study_amritsar"),
            ("AmritsarSigmaAreaStable", m["area"]["sigma_stable"], "-", "case_study_amritsar"),
            ("AmritsarSigmaProdNaive", m["production"]["sigma_naive"], "-", "case_study_amritsar"),
            ("AmritsarSigmaProdStable", m["production"]["sigma_stable"], "-", "case_study_amritsar"),
        ]

    # split_overview_map -- modern districts whose name survived a split, so name-matching
    # silently attaches a parent's statistics to a smaller successor.
    if split_map:
        quantities += [
            section(S_MATCH),
            ("NsplitKeepingParentName", split_map["kept_parent_name"], "175",
             "split_overview_map: modern districts that kept a parent name through a split, "
             f"{split_map['window'][0]}-{split_map['window'][1]}"),
            ("NsplitKeepingParentNameSerial", split_map["kept_parent_name_serial"], "-",
             "split_overview_map: of those, districts that did it more than once"),
        ]

    # Stage 09 -- BEAST breakpoints, naive vs stable. Only meaningful from
    # SEEDED posteriors: unseeded, every count here is one draw of many.
    if breakpoints and breakpoints.get("posteriors_seeded"):
        quantities += [
            section(S_BREAK),
            ("BreakpointReduction", breakpoints["pct_fixed"], "-",
             "stage 09: share of naive-flagged breakpoints removed by stabilization"),
            ("BreakpointsFound", breakpoints["naive_flagged"], "-",
             "stage 09: high-confidence breakpoints under naive name-matching"),
            ("BreakpointsRemaining", breakpoints["still_flagged_under_stable"], "-",
             "stage 09: breakpoints still flagged after stabilization"),
            ("BreakpointsFixed", breakpoints["fixed_by_stable"], "-",
             "stage 09: naive-flagged breakpoints absent under stabilization"),
            ("BreakpointEventCropPairs", breakpoints["n_event_crop_pairs"], "-",
             "stage 09: (event, crop) pairs evaluated"),
            ("BreakpointPnaive", breakpoints["p_naive_flagged_pct"], "-",
             "stage 09: share of event-crop pairs flagged under name matching (%)"),
            ("BreakpointPstable", breakpoints["p_stable_flagged_pct"], "-",
             "stage 09: share of event-crop pairs flagged under stabilization (%)"),
            ("BreakpointSeed", breakpoints["posteriors_mcmc_seed"], "-",
             "BEAST MCMC seed the posteriors were generated with"),
        ]

    # breakpoint_enrichment -- breakpoint-rate enrichment at boundary changes vs background.
    if enrichment:
        quantities += [
            section(S_BREAK),
            ("EnrichmentNaive", round(enrichment["naive_enrichment_at_0_9"], 2), "-",
             "breakpoint_enrichment: breakpoint rate at events / background, name matching, tau=0.9"),
            ("EnrichmentStable", round(enrichment["stable_enrichment_at_0_9"], 2), "-",
             "breakpoint_enrichment: same under the stable boundary, tau=0.9"),
            ("EnrichmentNaiveMaxTau", round(enrichment["naive_enrichment_at_max_tau"], 2), "-",
             f"breakpoint_enrichment: name matching at tau={enrichment['thresholds'][-1]}"),
        ]
        if "naive_rate_bg_at_0_9" in enrichment:
            quantities += [
                ("BgRateNaive", enrichment["naive_rate_bg_at_0_9"], "-",
                 "breakpoint_enrichment: breakpoints per data point outside event windows, name matching, tau=0.9"),
                ("BgRateStable", enrichment["stable_rate_bg_at_0_9"], "-",
                 "breakpoint_enrichment: same under the stable boundary (the smoothing gauge)"),
                ("EventRateNaive", enrichment["naive_rate_event_at_0_9"], "-",
                 "breakpoint_enrichment: breakpoints per data point within +-1 year of an event, name matching, tau=0.9"),
                ("EventRateStable", enrichment["stable_rate_event_at_0_9"], "-",
                 "breakpoint_enrichment: same under the stable boundary"),
                ("EnrichmentNaiveLo", round(enrichment["naive_ci_at_0_9"][0], 1), "-",
                 "breakpoint_enrichment: 95% bootstrap interval of the name-matching enrichment at tau=0.9, low"),
                ("EnrichmentNaiveHi", round(enrichment["naive_ci_at_0_9"][1], 1), "-", "breakpoint_enrichment: same, high"),
                ("EnrichmentStableLo", round(enrichment["stable_ci_at_0_9"][0], 1), "-",
                 "breakpoint_enrichment: 95% bootstrap interval of the stable-boundary enrichment at tau=0.9, low"),
                ("EnrichmentStableHi", round(enrichment["stable_ci_at_0_9"][1], 1), "-", "breakpoint_enrichment: same, high"),
            ]
        # The share of (event, crop) pairs that would be flagged by chance, for the abstract
        # (2026-12-24, Michael and coauthor): it sets BreakpointPnaive / BreakpointPstable against
        # what the background rate alone predicts. Expected flagged data points = background rate
        # x the data points inside the +-1 year windows of the pairs, as a share of the pairs.
        # The rates count each stable series once (Fig 7); the window counts, like the observed
        # shares, count a series shared by several pairs once per pair.
        if "naive_rate_bg_at_0_9" in enrichment and breakpoints and "naive_window_years" in breakpoints:
            pairs = breakpoints["n_event_crop_pairs"]
            quantities += [
                ("BreakpointExpectedNaive",
                 round(100 * enrichment["naive_rate_bg_at_0_9"] * breakpoints["naive_window_years"] / pairs, 2), "-",
                 "share of event-crop pairs expected flagged from the background rate alone, name matching (%)"),
                ("BreakpointExpectedStable",
                 round(100 * enrichment["stable_rate_bg_at_0_9"] * breakpoints["stable_window_years"] / pairs, 2), "-",
                 "same under the stable boundary (%)"),
            ]
            # One baseline for both records (2026-12-24, Michael): the two background rates do not
            # differ beyond sampling noise (two-proportion z-test below, years treated as independent;
            # within-series correlation only widens the noise), so the abstract states one expected
            # share from the pooled rate. Pooled rate = all flagged background data points / all
            # background data points; window = the mean of the two records' window data points.
            # Rounding the two separate shares instead would not work: 2.69 -> 3 but 2.45 -> 2.
            # The flagged counts are recovered as round(rate x n). numbers.json stores the rates to 4
            # decimals, so rate x n is off by at most n x 0.00005; below 0.5 the rounding is exact.
            n_bg = (enrichment["naive"]["n_bg"], enrichment["stable"]["n_bg"])
            if max(n_bg) * 0.00005 >= 0.5:
                raise SystemExit("BreakpointExpectedPooled: background counts too large to recover "
                                 "flagged counts from 4-decimal rates; write the counts to numbers.json")
            k_bg = (round(enrichment["naive_rate_bg_at_0_9"] * n_bg[0]),
                    round(enrichment["stable_rate_bg_at_0_9"] * n_bg[1]))
            pooled_rate = sum(k_bg) / sum(n_bg)
            z = ((k_bg[0] / n_bg[0] - k_bg[1] / n_bg[1])
                 / math.sqrt(pooled_rate * (1 - pooled_rate) * (1 / n_bg[0] + 1 / n_bg[1])))
            p_value = math.erfc(abs(z) / math.sqrt(2))
            window = (breakpoints["naive_window_years"] + breakpoints["stable_window_years"]) / 2
            quantities += [
                ("BreakpointExpectedPooled", round(100 * pooled_rate * window / pairs, 2), "-",
                 "share of event-crop pairs expected flagged from the pooled background rate of both "
                 f"records (%); the two rates differ by z={z:.2f}, p={p_value:.2f}"),
            ]

    # Stable polygons that pool more than one district, and the share of the record in them.
    quantities += [
        section(S_STABLE),
        ("NstablePolygonsMerged", n_merged_polygons, "-",
         "stage 06: stable groups with statistics that unite two or more present-day districts (base-year boundaries)"),
        ("MergedMedianConstituents", merged_median_constituents, "-",
         "stage 06: median present-day districts per merged stable group"),
        ("MergedMeanConstituents", merged_mean_constituents, "-",
         "stage 06: mean present-day districts per merged stable group (like-for-like with AdaptiveGroupSize*)"),
        ("SharePointsSingleDistrict", share_points_single, "-",
         "stage 06: share of area data points (polygon-crop-years) in single-district stable polygons (%)"),
    ]

    # The national comparison (analysis/national_comparison.py, run by `make paper`):
    # one CSV with a row per crop and one JSON with the scalars. Every macro of the
    # validation section's national part comes from these two files.
    nc_csv = out / "analysis" / "national_comparison" / "national_comparison.csv"
    nc_json = out / "analysis" / "national_comparison" / "national_comparison.json"
    if nc_csv.exists() and nc_json.exists():
        nc = pd.read_csv(nc_csv).set_index("crop")
        national = json.loads(nc_json.read_text())
        quantities.append(section(S_NAT))

        # Wheat's late-window area gap: the one FAOSTAT offset the text quotes as a number.
        if "wheat" in nc.index:
            quantities.append(("WheatFaoAreaLate", round(float(nc.loc["wheat", "faostat_area_offset_pct_late"]), 1), "-",
                               "national comparison: wheat area vs FAOSTAT, 2018-2022, harvest year as published (%)"))

        # The label test's findings: the crops for which FAOSTAT's label is one year later
        # than ours (throughout, or from a change year), with the year-to-year correlation
        # as published and with FAOSTAT composed at the change year. The table stars them,
        # the grids dagger them, the text names them through these macros.
        helps = national.get("fao_shift_helps", {})
        test = national.get("label_test", {})
        def _lower_name(name):
            return name[0].lower() + name[1:]
        parts = [f"{_lower_name(v['name'])} ({v['label']}; {v['r_face']:.2f} to {v['r_shifted']:.2f})" for v in helps.values()]
        helps_text = (", ".join(parts[:-1]) + (" and " if len(parts) > 1 else "") + parts[-1]) if parts else "none"
        first, last = test.get("change_years_first"), test.get("change_years_last")
        span = "none" if first is None else (str(first) if first == last else f"{first} to {last}")
        quantities += [
            ("FaoShiftFrom", span, "-",
             "national comparison: the range of change years among the crops whose FAOSTAT label moved (label test)"),
            ("NcropsFaoShiftHelps", len(helps), "-",
             "national comparison: FAOSTAT crops for which the label test finds FAOSTAT's label one year later than ours"),
            ("FaoShiftHelps", _escape_tex(helps_text), "-",
             "national comparison: those crops, with the finding and the correlation as published and composed at the change year"),
            ("FaoLabelMinR", test.get("min_r", ""), "-",
             "national comparison: the composed correlation a label finding must reach"),
        ]
        # The unit conversions on the FAOSTAT axis (letters a and b of the table).
        units = national.get("faostat_unit_factors", {})
        quantities += [
            ("RiceMillingRate", units.get("rice_milling_rate", ""), "-",
             "national comparison: the Ministry's cleaned rice share of paddy (Agricultural Statistics at a Glance, Table 21); our milled rice is divided by it to meet FAOSTAT's paddy"),
            ("CottonLintRate", units.get("cotton_lint_rate", ""), "-",
             "national comparison: the Ministry's lint share of kapas (same Table 21); our lint is divided by it to meet FAOSTAT's seed cotton"),
            ("FaoCoconutStepPct", national.get("faostat_coconut_step_2018_pct", ""), "-",
             "national comparison: FAOSTAT's India coconut production, 2017 to 2018, percent (it adopts the Ministry's tonnage)"),
        ]

        # FAOSTAT's millet item against our three millets summed (the table's letter c).
        ms = national["millet_sum_vs_faostat_pct"]
        quantities += [
            ("MilletSumAreaOffset", ms["area"], "-", "national comparison: bajra+ragi+small millets vs FAOSTAT millet, area, median % offset"),
            ("MilletSumProdOffset", ms["prod"], "-", "national comparison: same, production"),
            ("BajraAloneAreaOffset", ms["area_bajra_alone"], "-", "national comparison: bajra alone vs FAOSTAT millet, area, median % offset"),
        ]

        # ICRISAT's sugarcane (gur) compared at ten times: the agreement and the implied ratio.
        gur = national["sugarcane_gur"]
        if "sugarcane" in nc.index:
            quantities += [
                ("SugarcaneGurOffset", round(float(nc.loc["sugarcane", "icrisat_prod_offset_pct"]), 1), "-",
                 f"national comparison: our sugarcane production vs ICRISAT gur x{gur['factor']}, median % offset, 1998-2017"),
                ("GurRatioMin", gur["ratio_min"], "-", "national comparison: smallest yearly cane-to-gur ratio the two records imply"),
                ("GurRatioMax", gur["ratio_max"], "-", "national comparison: largest yearly cane-to-gur ratio the two records imply"),
            ]

        # The groups the text names: counts, area shares and crop lists. FaoLabelShifted is
        # the daggered set (the label test finds FAOSTAT's label a year later than ours);
        # its two halves say whether that holds throughout or from a change year.
        names = {"agree_both": "AgreeBoth", "icrisat_not_fao": "IcrisatNotFao", "fao_not_icrisat": "FaoNotIcrisat",
                 "disagree_both": "DisagreeBoth", "icrisat_only_agree": "IcrisatOnlyAgree",
                 "icrisat_only_disagree": "IcrisatOnlyDisagree", "fao_only_agree": "FaoOnlyAgree",
                 "fao_only_disagree": "FaoOnlyDisagree", "untestable": "Untestable",
                 "fao_label_later": "FaoLabelShifted", "fao_label_later_throughout": "FaoLabelLaterThroughout",
                 "fao_label_later_recent": "FaoLabelLaterRecent"}
        for key, stem in names.items():
            crops = national["groups"].get(key, [])
            quantities += [
                (f"Ncrops{stem}", len(crops), "-", f"national comparison: number of crops in group {key}"),
                (f"Crops{stem}", ", ".join(_escape_tex(c) for c in crops) or "none", "-",
                 f"national comparison: the crops in group {key}, by planted area"),
                (f"ShareArea{stem}", national["area_share_pct"].get(key, 0), "-",
                 f"national comparison: share of the record's planted area in group {key} (%)"),
            ]
        quantities += [
            ("AgreePct", int(national["agree_pct"]), "-", "national comparison: |median area offset| threshold for agreement (%)"),
            ("ShareAreaValidated", national["validated_area_share_pct"], "-",
             "national comparison: share of planted area in crops compared with at least one reference (%)"),
            ("NcropsUnvalidated", national["n_unvalidated"], "-", "national comparison: crops with no national reference series"),
            ("CropsUnvalidated", ", ".join(_escape_tex(c) for c in national["unvalidated"]), "-",
             "national comparison: the crops with no national reference series"),
        ]

        # The crops joined to FAOSTAT's next label (Whole Year crops and sugarcane), and the
        # district-level agreement (mean over ICRISAT districts of the year-to-year r of log yield).
        joined = national.get("faostat_next_label_names", [])
        district = national.get("district_r", {})
        quantities += [
            ("NcropsFaoNextLabel", len(joined), "-",
             "national comparison: crops whose series is joined to FAOSTAT's next label (Whole Year crops and sugarcane)"),
            ("CropsFaoNextLabel", ", ".join(_escape_tex(c) for c in joined) or "none", "-",
             "national comparison: those crops"),
            ("WholeYearShareMin", int(round(100 * national.get("whole_year_share_min", 0))), "-",
             "national comparison: Whole Year share of planted area at which a crop is joined to FAOSTAT's next label (%)"),
            ("SeasonLabelMaterialityPct", int(round(100 * national.get("season_label_materiality", 0))), "-",
             "national comparison: share of a national total the season-label rows must reach for the year to be left out (%)"),
        ]
        if district:
            quantities += [
                ("DistrictYieldRMedian", district["median_over_crops"]["yield"], "-",
                 "national comparison: median over crops of the mean district-level r of yield changes vs ICRISAT"),
                ("DistrictAreaRMedian", district["median_over_crops"]["area"], "-",
                 "national comparison: same for area"),
                ("DistrictProdRMedian", district["median_over_crops"]["production"], "-",
                 "national comparison: same for production"),
                ("NcropsDistrictYieldR", district["n_crops_with_yield_r"], "-",
                 "national comparison: crops with a district-level yield r"),
                ("NcropsDistrictYieldRAgree", district["n_crops_yield_r_at_least_agree_bin"], "-",
                 "national comparison: crops whose mean district-level yield r reaches the agree bin (0.8)"),
            ]
            for crop, stem in (("rice", "Rice"), ("wheat", "Wheat"), ("sesamum", "Sesame"), ("sugarcane", "Sugarcane")):
                if crop in nc.index and pd.notna(nc.loc[crop, "icrisat_district_r"]):
                    quantities.append((f"{stem}DistrictYieldR", round(float(nc.loc[crop, "icrisat_district_r"]), 2), "-",
                                       f"national comparison: {crop} mean district-level r of yield changes vs ICRISAT"))
        # The weakest national year-to-year r of production against ICRISAT, and the crops
        # whose FAOSTAT-axis 2009 and 2010 the Madhya Pradesh season-label flag leaves out.
        icrisat_r = nc["icrisat_r"].dropna()
        if len(icrisat_r):
            quantities.append(("IcrisatProdRMin", round(float(icrisat_r.min()), 2), "-",
                               "national comparison: smallest year-to-year r of production vs ICRISAT over the crops both carry"))
        excluded = national.get("excluded_years", {})
        with_fao = set(nc.index[nc["faostat_n_years"] > 0])
        season_label_crops = [nc.loc[c, "name"] for c in nc.index
                              if c in with_fao and c in excluded
                              and any(k.startswith("faostat") and 2009 in v for k, v in excluded[c].items())]
        quantities.append(("CropsSeasonLabelExcluded", ", ".join(_escape_tex(c) for c in season_label_crops) or "none", "-",
                           "national comparison: crops whose FAOSTAT-axis 2009 and 2010 are left out (Madhya Pradesh's "
                           "2009-10 Whole Year filing at or above the materiality share)"))
        # The crops the Madhya Pradesh season-label flag covers, counted from the release itself.
        release_flags = pd.read_csv(out / "06_stabilized" / "crop_stats_stabilized.csv",
                                    usecols=["crop", "notes"], low_memory=False)
        mp_crops = release_flags.loc[release_flags["notes"].astype(str).str.contains("suspected_defect:mp_2009"), "crop"].nunique()
        quantities.append(("NcropsMpSeasonLabel", int(mp_crops), "-",
                           "stage 06b: crops the mp_2009_whole_year_filing flag covers (Madhya Pradesh files them seasonally in 2008-09 and 2010-11)"))
    else:
        print(f"note: {nc_csv.name} / {nc_json.name} absent; run analysis/national_comparison.py or `make paper` (the national macros are skipped)")

    # --- Quantities the review of 2026-09-10 asked to be macros rather than literals -------
    # Territorial events as opposed to parent-to-child rows: the connected components of the
    # parent-child graph within each event year (a split with three children is one event and
    # three rows). Union-find, so no graph library is needed here.
    quantities.append(section(S_LINEAGE))
    territorial_rows = lineage[lineage.EVENT_TYPE.isin(TERRITORIAL)]
    n_events = 0
    for _, g in territorial_rows.groupby("EVENT_YEAR"):
        parent = {}

        def _find(x):
            while parent.setdefault(x, x) != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for p, c in zip(g.PARENT_ID, g.CHILD_ID):
            parent[_find(p)] = _find(c)
        n_events += len({_find(x) for x in list(parent)})
    quantities.append(("NterritorialEvents", n_events, "-",
                       "lineage: distinct district-level territorial events (connected parent-child components per event year)"))

    # Annual rows dropped because seasonal rows replace them (stage 05 lists every one).
    dropped_path = out / "05_model_inputs" / "dropped_whole_year.csv"
    if dropped_path.exists():
        quantities.append(section(S_STATS))
        quantities.append(("NwholeYearRowsDropped", len(pd.read_csv(dropped_path)), "-",
                           "stage 05: Whole Year rows dropped in favour of seasonal rows for the same cell"))

    # The Whole Year rule (2026-12-23, pipeline/_whole_year_rule.py): its settings, the state-crops
    # it moves (stage 02's evidence table) and the district records it re-dates, counted as
    # NstatRecords is (stage 05's long form, release window), from stage 05's list of them.
    import _whole_year_rule as WY
    rule_table_path = out / "02_diagnostics" / "whole_year_rabi_dating.csv"
    moved_rows_path = out / WY.MOVED_ROWS_FILE
    if rule_table_path.exists() and moved_rows_path.exists():
        moved_rows = pd.read_csv(moved_rows_path)
        quantities += [
            ("WholeYearRabiMinSharePct", int(round(100 * WY.MIN_SHARE)), "-",
             "Whole Year rule: Rabi+Summer share of a state-crop's seasonal area required in every year (%)"),
            ("WholeYearRabiMinYears", WY.MIN_YEARS, "-",
             "Whole Year rule: years of seasonal filing a state-crop needs"),
            ("NwholeYearRabiStateCrops", len(pd.read_csv(rule_table_path)), "-",
             "Whole Year rule: state-crops whose Whole Year rows are dated at the second year"),
            ("NwholeYearRabiRows", int(moved_rows["year"].between(RELEASE_START, RELEASE_END).sum()), "-",
             f"Whole Year rule: district-level area+production records it dates at the second year, "
             f"{RELEASE_START}-{RELEASE_END} (counted as NstatRecords)"),
        ]

    # The released tidy file: late rows by indicator, yield rows resting on fewer districts
    # than their area row, and the value that the completeness filter removes.
    tidy_path = out / "06_stabilized" / "crop_stats_stabilized.csv"
    if tidy_path.exists():
        quantities.append(section(S_STABLE))
        tidy = pd.read_csv(tidy_path, low_memory=False)
        # The release has no late_reporting column since 2026-12-16 (stage 06 refuses late
        # rows); the count comes from the package file, which still carries the flag.
        late = stabilized[stabilized["late_reporting"].astype(str).str.lower().eq("true")]
        late_indicator = late["variable"].str.extract(r"_(area|production|yield)_[a-z_]+$")[0]
        for indicator, stem in (("area", "Area"), ("production", "Prod"), ("yield", "Yield")):
            quantities.append((f"NlateReporting{stem}", int((late_indicator == indicator).sum()), "-",
                               f"06: late-reporting {indicator} rows on the {BASE_YEAR} product (stage 06 refuses any)"))
        # How many districts each row rests on, counted from its constituent_ids (the
        # release dropped the n_constituents count column, 2026-12-16).
        keys = ["stable_id", "year", "season", "crop"]
        n_ids = tidy["constituent_ids"].fillna("").astype(str).map(lambda v: len([i for i in v.split(",") if i]))
        area_n = n_ids[tidy["indicator"] == "area"].set_axis(pd.MultiIndex.from_frame(tidy.loc[tidy["indicator"] == "area", keys]))
        yield_n = n_ids[tidy["indicator"] == "yield"].set_axis(pd.MultiIndex.from_frame(tidy.loc[tidy["indicator"] == "yield", keys]))
        both = pd.concat([area_n.rename("area"), yield_n.rename("yield")], axis=1, join="inner")
        quantities.append(("NyieldRowsNarrower", int((both["yield"] < both["area"]).sum()), "-",
                           "06b: yield rows resting on fewer districts than the matching area row"))
        window = tidy[tidy["year"].between(ANALYSIS_START, ANALYSIS_END)]
        for indicator, stem in (("area", "Area"), ("production", "Prod")):
            sub = window[window["indicator"] == indicator]
            incomplete = ~sub["complete"].astype(str).str.lower().eq("true")
            quantities.append((f"ShareValueIncomplete{stem}", round(100 * float(sub.loc[incomplete, "value"].sum() / sub["value"].sum()), 2), "-",
                               f"06b: share of {indicator} value in rows that fail the complete filter, {ANALYSIS_START}-{ANALYSIS_END} (%)"))
        # (Until 2026-12-18 the parent-and-child overlap measures, OverlapRows ... OverlapCleanSharePct and
        # NterritorialEventsRelease, were computed here; the paragraph that used them was deleted 2026-12-17.)


    # (Until 2026-12-16 a block here wrote NstableLowCoverage and ShareAreaLowCoverage from fig06's
    # outputs; the paper used neither, and fig06 is archived with the ICRISAT extension.)

    # stable_boundary_map: the stable boundary map's counts, so its caption types none.
    map_numbers_path = out / "figures" / "stable_boundary_map" / "numbers.json"
    if map_numbers_path.exists():
        mp = json.loads(map_numbers_path.read_text())
        quantities += [
            section(S_STABLE),
            ("NdistrictsUnitedInBase", int(mp["n_districts_merged"]), "-",
             f"stable_boundary_map: present-day districts that the {BASE_YEAR} stable boundary unites with a neighbour"),
            ("NstablePolygonsMergedAll", int(mp["n_merged_polygons"]), "-",
             f"stable_boundary_map: {BASE_YEAR} stable polygons uniting two or more present-day districts, by geometry (NstablePolygonsMerged counts those carrying statistics)"),
        ]

    # breakpoint_enrichment's stable universe (the polygons the enrichment test scores on the stable side).
    universe = enrichment.get("stable_universe", {})
    if universe:
        counts = universe.get("n_modern_counts", {})
        quantities += [
            section(S_BREAK),
            ("FigEightPolygons", universe["n_polygons"], "-", "breakpoint_enrichment: stable polygons scored on the stable side (those that absorbed a name-preserving split)"),
            ("FigEightSingletons", universe["n_singletons"], "-", "breakpoint_enrichment: of those, single-district polygons"),
            ("FigEightPolygonsTwo", int(counts.get("2", 0)), "-", "breakpoint_enrichment: of those, polygons uniting two present-day districts"),
            ("FigEightPolygonsThree", int(counts.get("3", 0)), "-", "breakpoint_enrichment: uniting three"),
            ("FigEightPolygonsFourPlus", int(sum(v for k, v in counts.items() if int(k) >= 4)), "-", "breakpoint_enrichment: uniting four or more"),
        ]

    # Stage 09's accounting rows (posterior years and flagged years in the windows).
    bp_numbers_path = out / "analysis" / "breakpoint_attribution" / "numbers.json"
    if bp_numbers_path.exists():
        bpn = json.loads(bp_numbers_path.read_text())
        quantities.append(section(S_BREAK))
        for key, stem in (("naive_window_years", "BreakpointWindowYearsNaive"), ("stable_window_years", "BreakpointWindowYearsStable"),
                          ("naive_flagged_years", "BreakpointFlaggedYearsNaive"), ("stable_flagged_years", "BreakpointFlaggedYearsStable"),
                          ("new_under_stable", "BreakpointsNewUnderStable")):
            if key in bpn:
                quantities.append((stem, int(bpn[key]), "-", f"stage 09: {key.replace('_', ' ')} over the headline pairs"))

    # Maize against FAOSTAT, and the crops the national comparison leaves out.
    if nc_csv.exists() and nc_json.exists():
        quantities.append(section(S_NAT))
        if "maize" in nc.index:
            quantities += [
                ("MaizeFaoR", round(float(nc.loc["maize", "faostat_r"]), 2), "-", "national comparison: maize year-to-year r of production against FAOSTAT"),
                ("MaizeIcrisatR", round(float(nc.loc["maize", "icrisat_r"]), 2), "-", "national comparison: maize year-to-year r of production against ICRISAT"),
            ]
            # --- label-test columns (2026-12-09) --- Stage B (11-22) dropped the fitted label test and its
            # columns; these two are written only while the CSV still carries them (the paper does not use them).
            if {"faostat_r_shifted", "faostat_label"} <= set(nc.columns):
                quantities += [
                    ("MaizeFaoRShifted", round(float(nc.loc["maize", "faostat_r_shifted"]), 2), "-", "national comparison: same with FAOSTAT composed at the label test's change year"),
                    ("MaizeFaoLabel", str(nc.loc["maize", "faostat_label"]) if isinstance(nc.loc["maize", "faostat_label"], str) else "as published", "-", "national comparison: the label test's finding for maize"),
                ]
        quantities += [
            ("NcropsCompared", int(national["n_crops"]), "-", "national comparison: crops compared with at least one reference"),
            ("NcropsNotCompared", int(national.get("n_not_compared", 0)), "-", "national comparison: crops FAOSTAT carries only inside a pooled item"),
            ("CropsNotCompared", ", ".join(_escape_tex(c) for c in national.get("not_compared", [])) or "none", "-",
             "national comparison: those crops"),
        ]

    # The breakpoint sensitivity runner (analysis/breakpoint_sensitivity.py): BEAST's
    # native missing-value handling at the shipped seed, and a sweep of seeds with the
    # shipped handling. Absent until it has been run; then the text can report both.
    sensitivity_path = out / "analysis" / "breakpoint_sensitivity" / "summary.json"
    if sensitivity_path.exists():
        sens = json.loads(sensitivity_path.read_text())
        quantities.append(section(S_BREAK))
        if sens.get("native"):
            nat = sens["native"]
            quantities += [
                ("BreakpointReductionNaNNative", round(float(nat["pct_fixed"]), 2), "-",
                 "breakpoint sensitivity: reduction with BEAST's native missing-value handling, shipped seed (%)"),
                ("BreakpointsFoundNaNNative", int(nat["naive_flagged"]), "-",
                 "breakpoint sensitivity: name-matched pairs flagged under native missing-value handling"),
                ("BreakpointsRemainingNaNNative", int(nat["still_flagged_under_stable"]), "-",
                 "breakpoint sensitivity: of those, still flagged on the stable boundary"),
                ("EnrichmentNaiveNaNNative", round(float(nat["enrichment_naive_at_0_9"]), 1), "-",
                 "breakpoint sensitivity: name-matched enrichment at 0.9 under native handling"),
                ("EnrichmentStableNaNNative", round(float(nat["enrichment_stable_at_0_9"]), 1), "-",
                 "breakpoint sensitivity: stable-boundary enrichment at 0.9 under native handling"),
            ]
        if sens.get("n_seeds_swept"):
            quantities += [
                ("NseedsSwept", int(sens["n_seeds_swept"]), "-", "breakpoint sensitivity: MCMC seeds swept besides the shipped one"),
                ("BreakpointReductionSeedMin", round(float(sens["pct_fixed_seed_min"]), 2), "-", "breakpoint sensitivity: smallest reduction over the swept seeds (%)"),
                ("BreakpointReductionSeedMax", round(float(sens["pct_fixed_seed_max"]), 2), "-", "breakpoint sensitivity: largest reduction over the swept seeds (%)"),
                ("BreakpointsFoundSeedMin", int(sens["naive_flagged_seed_min"]), "-", "breakpoint sensitivity: fewest name-matched pairs flagged over the swept seeds"),
                ("BreakpointsFoundSeedMax", int(sens["naive_flagged_seed_max"]), "-", "breakpoint sensitivity: most name-matched pairs flagged over the swept seeds"),
                ("EnrichmentNaiveSeedMin", round(float(sens["enrichment_naive_seed_min"]), 1), "-", "breakpoint sensitivity: smallest name-matched enrichment over the swept seeds"),
                ("EnrichmentNaiveSeedMax", round(float(sens["enrichment_naive_seed_max"]), 1), "-", "breakpoint sensitivity: largest name-matched enrichment over the swept seeds"),
                ("EnrichmentStableSeedMin", round(float(sens["enrichment_stable_seed_min"]), 1), "-", "breakpoint sensitivity: smallest stable-boundary enrichment over the swept seeds"),
                ("EnrichmentStableSeedMax", round(float(sens["enrichment_stable_seed_max"]), 1), "-", "breakpoint sensitivity: largest stable-boundary enrichment over the swept seeds"),
            ]

    # --- ICRISAT reference (begin) ---------------------------------------------
    # Why: the paper's sentence on name matching, StableBound-India and ICRISAT scored on one
    # matched sample (analysis/matched_event_breakpoints.py section 2b, 2026-11-22). Every block is
    # skipped when its file is absent.
    #   out/analysis/matched_event_breakpoints/numbers.json: [variable]["event_ratio_matched"].
    #   out/analysis/breakpoint_sensitivity/ (analysis/breakpoint_sensitivity.py, `production` variant):
    #     the attribution 2x2 and breakpoint_enrichment's event-to-background ratio scored on production.
    # Until 2026-12-16 this block also wrote macros for breakpoint rates against ICRISAT, ICRISAT's
    # event-to-background ratio, the extension seam, the overlay counts and production on adaptive_coarsening_rate's
    # adaptive polygons. The paper used none of them; their sections of breakpoint_comparisons (now matched_event_breakpoints) were
    # removed with the ICRISAT extension (archive/README.md).
    comparisons = _numbers("analysis/matched_event_breakpoints")

    def with_interval(stem, entry, key, description):
        """Three macros: a value, rounded to one decimal, and its 95% interval (Lo, Hi)."""
        return [(stem, round(entry[key], 1), "-", description),
                (f"{stem}Lo", round(entry["ci"][0], 1), "-", f"{description}: lower 95% bound"),
                (f"{stem}Hi", round(entry["ci"][1], 1), "-", f"{description}: upper 95% bound")]

    if comparisons:
        quantities.append(section(S_ICR))
        for variable, suffix in (("area", ""), ("production", "Production")):
            matched = comparisons[variable].get("event_ratio_matched")
            if matched:
                for stem, key, who in (("MatchedEventRatioNameMatched", "name_matched", "name-matched series"),
                                       ("MatchedEventRatioStable", "stable_boundary", "StableBound-India's stable groups"),
                                       ("MatchedEventRatioIcrisat", "icrisat", "ICRISAT")):
                    quantities += with_interval(f"{stem}{suffix}", matched[key], "ratio",
                                                f"matched event ratio, {variable}: {who}, same events, crops and agricultural years 1998-2017")
                quantities += with_interval(f"MatchedNameOverStable{suffix}", matched["name_matched_over_stable"], "ratio",
                                            f"matched event ratio, {variable}: name-matched over stable groups, paired by stable group")
                quantities += [
                    (f"NmatchedEvents{suffix}", matched["n_events"], "-",
                     f"matched event ratio, {variable}: name-preserving events in the matched sample"),
                    (f"NmatchedPairs{suffix}", matched["n_event_crop_pairs"], "-",
                     f"matched event ratio, {variable}: (event, crop) pairs in the matched sample"),
                ]

    # The attribution 2x2 and breakpoint_enrichment's ratio scored on production, from the sensitivity runner.
    production_dir = out / "analysis" / "breakpoint_sensitivity" / "production"
    if (production_dir / "numbers.json").exists() and (production_dir / "breakpoint_enrichment_numbers.json").exists():
        attribution = json.loads((production_dir / "numbers.json").read_text())
        enrichment_p = json.loads((production_dir / "breakpoint_enrichment_numbers.json").read_text())
        quantities.append(section(S_BREAK))
        quantities += [
            ("BreakpointEventCropPairsProduction", int(attribution["n_event_crop_pairs"]), "-",
             "production: (event, crop) pairs scored, the same pairs as area"),
            ("BreakpointsFoundProduction", int(attribution["naive_flagged"]), "-",
             "production: name-matched pairs flagged within one year of the event"),
            ("BreakpointsRemainingProduction", int(attribution["still_flagged_under_stable"]), "-",
             "production: of those, still flagged on the stable boundary"),
            ("BreakpointReductionProduction", round(float(attribution["pct_fixed"]), 2), "-",
             "production: share of name-matched flags removed by the stable boundary (%)"),
            ("BgRateNaiveProduction", enrichment_p["naive_rate_bg_at_0_9"], "-",
             "production: name-matched background breakpoint rate at 0.9"),
            ("BgRateStableProduction", enrichment_p["stable_rate_bg_at_0_9"], "-",
             "production: stable-boundary background breakpoint rate at 0.9"),
        ]
        for stem, side in (("EnrichmentNaiveProduction", "naive"), ("EnrichmentStableProduction", "stable")):
            entry = {"ratio": enrichment_p[f"{side}_enrichment_at_0_9"], "ci": enrichment_p[f"{side}_ci_at_0_9"]}
            quantities += with_interval(stem, entry, "ratio", f"production: {side} event-to-background ratio at 0.9")
    # --- ICRISAT reference (end) -----------------------------------------------

    # The base-year trade-off (analysis/base_year_tradeoff.py, base_year_tradeoff_plot): data points and
    # polygons in the product built at every base year. Absent until it has been run.
    tradeoff_path = out / "analysis" / "base_year_tradeoff" / "base_year_tradeoff.json"
    if tradeoff_path.exists():
        tr = json.loads(tradeoff_path.read_text())
        quantities.append(section(S_STABLE))
        by_year = tr["by_base_year"]
        mid = str(2010)
        quantities += [
            ("DataPointsBaseFirst", int(tr["n_data_points_first"]), "-",
             f"base_year_tradeoff_plot: area+production values in the product built at base year {tr['first_base_year']}"),
            ("DataPointsBaseLast", int(tr["n_data_points_last"]), "-",
             f"base_year_tradeoff_plot: the same at base year {tr['last_base_year']}"),
            ("PolygonsBaseFirst", int(tr["n_polygons_first"]), "-",
             f"base_year_tradeoff_plot: stable polygons carrying statistics at base year {tr['first_base_year']}"),
            ("PolygonsBaseLast", int(tr["n_polygons_last"]), "-",
             f"base_year_tradeoff_plot: the same at base year {tr['last_base_year']}"),
            ("BaseYearPeakDataPoints", int(tr["peak_base_year"]), "-",
             "base_year_tradeoff_plot: base year whose product carries the most data points"),
            ("DataPointsBasePeak", int(tr["n_data_points_peak"]), "-",
             "base_year_tradeoff_plot: area+production values in that product"),
            ("BaseYearHalfDataPoints", tr["base_year_half_data_points"], "-",
             "base_year_tradeoff_plot: first base year whose product carries at most half the data points of the first base year's"),
        ]
        if mid in by_year:
            quantities += [
                ("DataPointsBaseTwentyTen", int(by_year[mid]["n_data_points"]), "-",
                 "base_year_tradeoff_plot: area+production values in the product built at base year 2010"),
                ("PolygonsBaseTwentyTen", int(by_year[mid]["n_polygons_with_stats"]), "-",
                 "base_year_tradeoff_plot: stable polygons carrying statistics at base year 2010"),
                ("DataPointsBaseMeshTwentyTen", int(by_year[mid]["n_data_points_base_mesh"]), "-",
                 f"base_year_tradeoff_plot: area+production values in the base-{tr['first_base_year']} product restricted to 2010 onward"),
            ]

    # adaptive_coarsening_rate -- composition vs smoothing in the adaptive-coarsening experiment.
    paired = bp_rate.get("paired_same_territory", {})
    if paired:
        quantities.append(section(S_ADAPT))
        words = {"0.3": "Three", "0.7": "Seven"}
        for crop, by_q in paired.items():
            for q, row in by_q.items():
                quantities.append((f"Paired{crop.capitalize()}Q{words[q]}", f"{row['change_pct']:+.0f}", "-",
                                   f"adaptive_coarsening_rate: merged groups' breakpoint rate vs their own constituents at q=0, {crop}, q={q} (% change)"))
        quantities.append(("SingletonIdenticalMin",
                           int(min(v for by_q in bp_rate["singleton_identical_pct"].values() for v in by_q.values())),
                           "-", "adaptive_coarsening_rate: least share of unmerged polygons whose count is identical to q=0 (%)"))
        for q, size in bp_rate["merged_group_mean_constituents"].items():
            quantities.append((f"AdaptiveGroupSizeQ{words[q]}", size, "-",
                               f"adaptive_coarsening_rate: mean present-day districts per merged polygon, all crops, q={q}"))
        # The like-for-like number for the text: the stable product reports a MEDIAN
        # (MergedMedianConstituents), so the adaptive meshes report one too.
        for q, size in bp_rate.get("merged_group_median_constituents", {}).items():
            if size is not None:
                value = int(size) if float(size).is_integer() else round(float(size), 1)
                quantities.append((f"AdaptiveGroupMedianQ{words[q]}", value, "-",
                                   f"adaptive_coarsening_rate: median present-day districts per merged polygon, all crops, q={q}"))

    # --- ICRISAT size marker on the adaptive figure (begin, 2026-12-17) --- why: the caption
    # states where the marker sits and the size it stands for; generated, never typed.
    marker = bp_rate.get("icrisat_size_marker")
    if marker:
        quantities.append(("IcrisatSizeQ", f"{marker['q_at_icrisat_size']:.2f}", "-",
                           "adaptive_coarsening_rate: q at which merged polygons' mean area equals ICRISAT's mean district area"))
        quantities.append(("IcrisatMeanDistrictKm", f"{marker['icrisat_mean_km2']:,.0f}", "-",
                           "adaptive_coarsening_rate: mean area of ICRISAT's 1966 districts (km2, equal-area)"))
    # --- ICRISAT size marker on the adaptive figure (end) ---

    # --- ICRISAT comparison macros (begin, 2026-12-09) --- why: the paper's \Icr... macros were pasted
    # into Overleaf's stats.tex by hand on 11-22 (STAGE_A_REPORT.md section 6), so a copy of the generated stats.tex
    # would have removed them. Same names; values from analysis/icrisat_comparison.py's numbers.json,
    # formatted from its "unrounded" key so nothing is rounded twice. Strings, so 88.0 and 0.10 keep
    # their digits.
    icr_path = out / "analysis" / "icrisat_comparison" / "numbers.json"
    if icr_path.exists():
        icr = json.loads(icr_path.read_text())
        quantities.append(section(S_ICR))
        U = icr["unrounded"]
        pct = lambda x, nd: f"{100 * x:.{nd}f}"
        icr_q = [("IcrNcrops", str(len(icr["by_crop"]["area"])), "crops both records carry"),
                 ("IcrMinChanges", str(icr["settings"]["min_changes"]), "changes a series needs to enter the change r"),
                 ("IcrFloor", str(int(round(1000 * icr["settings"]["floor_1000_units"]))), "ha (area) or t (production) ICRISAT must report"),
                 ("IcrChangeRSugarcaneYield", f"{U['sugarcane_yield']['change_r']:.2f}", "sugarcane yield change r (gur conversion)")]
        for N, v in (("Area", "area"), ("Production", "production"), ("Yield", "yield")):
            h = U["headline"][v]
            icr_q += [(f"IcrWithinOne{N}", pct(h["within_1pct"], 1), f"% of scored cells within 1% of ICRISAT, {v}"),
                      (f"IcrWithinTen{N}", pct(h["within_10pct"], 1), f"% of scored cells within 10% of ICRISAT, {v}"),
                      (f"IcrChangeR{N}", f"{h['change_r']:.2f}", f"median per-series r of year-to-year log changes, {v}")]
        for N, v in (("Area", "area"), ("Production", "production")):
            h, x = U["headline"][v], U["headline_excluding_orissa"][v]
            icr_q += [(f"IcrNcells{N}", str(icr["headline"][v]["n"]), f"scored district-crop-years, {v}"),
                      (f"IcrBias{N}", pct(h["rel_bias"], 1), f"relative bias sum(ours-ICRISAT)/sum(ICRISAT), {v} (%)"),
                      (f"IcrWithinOne{N}ExclOrissa", pct(x["within_1pct"], 1), f"within 1%, {v}, excluding Odisha"),
                      (f"IcrWithinTen{N}ExclOrissa", pct(x["within_10pct"], 1), f"within 10%, {v}, excluding Odisha"),
                      (f"IcrBias{N}ExclOrissa", pct(x["rel_bias"], 1), f"relative bias, {v}, excluding Odisha (%)"),
                      (f"IcrChangeRLow{N}", pct(h["change_r_share_below_0_5"], 0), f"% of series with change r below 0.5, {v}"),
                      (f"IcrFloorShareCells{N}", pct(U["floor"][v]["share_of_paired_cells"], 1), f"% of paired cells below the floor, {v}"),
                      (f"IcrFloorShareTotal{N}", pct(U["floor"][v]["share_of_icrisat_total"], 2), f"% of ICRISAT's total those cells hold, {v}"),
                      # paired cells dropped for suspected defects: paired - below the floor - scored
                      (f"IcrDefectCells{N}", str(icr["paired_all"][v]["n"] - icr["floor"][v]["cells_below_floor"] - icr["headline"][v]["n"]),
                       f"paired cells dropped for suspected defects, {v}"),
                      (f"IcrOursOnlyCells{N}", str(icr["one_sided"][v]["ours_only"]["cells"]), f"cells only we report (above the floor), {v}"),
                      (f"IcrOursOnlyShare{N}", pct(U["one_sided"][v]["ours_only"], 2), f"% of our total in them, {v}"),
                      (f"IcrIcrisatOnlyCells{N}", str(icr["one_sided"][v]["icrisat_only"]["cells"]), f"cells only ICRISAT reports, {v}"),
                      (f"IcrIcrisatOnlyShare{N}", pct(U["one_sided"][v]["icrisat_only"], 2), f"% of ICRISAT's total in them, {v}"),
                      (f"IcrLeftOut{N}", pct(U["coverage"][v]["share_left_out"], 1), f"% of our {v} outside ICRISAT's districts")]
        route = U["coverage"]["area"]["by_route"]
        icr_q += [("IcrRouteNameShare", pct(route["icrisat_1966_name"], 1), "% of our area routed by 1966 name"),
                  ("IcrRouteTableShare", pct(route["icrisat_table"], 1), "% of our area routed by Appendix 3 percentages"),
                  ("IcrRouteGeometryShare", pct(route["geometry_whole"], 1), "% of our area routed whole, by geometry")]
        # Where ICRISAT's figures depart from its own Appendix 3 (2026-12-16): typed by hand in
        # appendix_comparisons.tex until their only source, extension_apportioning, was archived.
        F = icr["findings"]
        icr_q += [("IcrTamilNaduAsPrinted", pct(F["tamil_nadu"]["within_0_5pct_as_printed"], 0),
                   "% of Tamil Nadu parent-district cells within 0.5%, Appendix 3 rows as printed"),
                  ("IcrTamilNaduSwappedBack", pct(F["tamil_nadu"]["within_0_5pct_swapped_back"], 0),
                   "% within 0.5% with Periyar's and Pudukkottai's parents swapped back"),
                  ("IcrGujaratParents", str(len(F["gujarat"]["parent_codes"])),
                   "parent districts of the three Gujarat districts formed in 2013"),
                  ("IcrGujaratAsPrinted", pct(F["gujarat"]["within_1pct_as_printed"], 0),
                   "% of their cells within 1% in 2014-17, printed shares"),
                  ("IcrGujaratRecovered", pct(F["gujarat"]["within_1pct_recovered"], 0),
                   "% within 1% in 2014-17, shares recovered from ICRISAT's values"),
                  ("IcrAssamChirangShare", pct(F["assam"]["median_shortfall_share_of_chirang"], 0),
                   "median share of Chirang's area ICRISAT's Goalpara leaves out, from 2005")]
        quantities += [(m, val.replace("-0.0", "0.0") if val.startswith("-0.0") and float(val) == 0 else val, "-",
                        f"ICRISAT comparison: {how}") for m, val, how in icr_q]
    # --- ICRISAT comparison macros (end) ---

    # --- headline tables as macros (begin, 2026-12-17) --- why: every cell of the ICRISAT and FAOSTAT
    # headline tables (tab:icrisat_headline, tab:faostat_headline) was typed by hand and went stale with
    # the 2026-12-15/16 data fixes. The third field is the number typed in the paper on 2026-12-17, so
    # this run reports each cell against it (updated 2026-12-18 to the macros the paper now prints). "Table" macros are whole percents rounded once, from the
    # unrounded values, for the cells the table prints without decimals.
    if icr_path.exists():
        typed = {"Area": ((81, 83), (89, 92), (0.98,)), "Production": ((79, 81), (88, 91), (0.98,)),
                 "Yield": ((81, 84), (93, 95), (1.00,))}
        head = []
        for N, v in (("Area", "area"), ("Production", "production"), ("Yield", "yield")):
            h, x = U["headline"][v], U["headline_excluding_orissa"][v]
            (one, one_x), (ten, ten_x), (r_x,) = typed[N]
            head += [(f"IcrWithinOne{N}Table", pct(h["within_1pct"], 0), f"{one}%", f"within 1%, {v}, whole percent (headline table)"),
                     (f"IcrWithinOne{N}ExclOrissaTable", pct(x["within_1pct"], 0), f"{one_x}%", f"within 1%, {v}, excluding Odisha, whole percent"),
                     (f"IcrWithinTen{N}Table", pct(h["within_10pct"], 0), f"{ten}%", f"within 10%, {v}, whole percent (headline table)"),
                     (f"IcrWithinTen{N}ExclOrissaTable", pct(x["within_10pct"], 0), f"{ten_x}%", f"within 10%, {v}, excluding Odisha, whole percent"),
                     (f"IcrChangeR{N}ExclOrissa", f"{x['change_r']:.2f}", f"{r_x:.2f}", f"median per-series change r, {v}, excluding Odisha")]
        hy, xy = U["headline"]["yield"], U["headline_excluding_orissa"]["yield"]
        head += [("IcrBiasYield", pct(hy["rel_bias"], 1), "0.5", "relative bias, yield (%)"),
                 ("IcrBiasYieldExclOrissa", pct(xy["rel_bias"], 1), "1.0", "relative bias, yield, excluding Odisha (%)"),
                 ("IcrWithinOneYieldExclOrissa", pct(xy["within_1pct"], 1), "-", "within 1%, yield, excluding Odisha"),
                 ("IcrWithinTenYieldExclOrissa", pct(xy["within_10pct"], 1), "-", "within 10%, yield, excluding Odisha")]
        quantities += [(m, val.replace("-0.0", "0.0") if val.startswith("-0.0") and float(val) == 0 else val, said,
                        f"ICRISAT headline table: {how}") for m, val, said, how in head]
    nc_head = out / "analysis" / "national_comparison" / "national_comparison.json"
    if nc_head.exists():
        ncj = json.loads(nc_head.read_text())
        HB, HU, H0 = ncj["faostat_headline_by_variable"], ncj["faostat_headline_unrounded"], ncj["faostat_headline"]
        quantities.append(section(S_NAT))
        fao = [("FaoHeadNcrops", int(H0["n_crops_compared"]), "31", "crops compared with FAOSTAT (caption)"),
               ("FaoHeadComparedShare", f"{HU['compared_area_share_pct']:.1f}", "91.5%", "% of planted area those crops hold (caption)"),
               ("FaoHeadAgreePct", int(ncj["agree_pct"]), "5", "a crop agrees when its median yearly offset is within this (%)"),
               ("FaoHeadR", f"{H0['headline_r']:.1f}", "0.8", "the year-to-year r the last row counts from")]
        typed_fao = {"Area": (16, 82, 0.4, 33), "Production": (17, 79, 0.8, 74), "Yield": (21, 83, 0.9, 77)}
        for N, v in (("Area", "area"), ("Production", "production"), ("Yield", "yield")):
            b, u = HB[v], HU["by_variable"][v]
            n_agree, share, offset, r_share = typed_fao[N]
            fao += [(f"FaoHeadAgreeCrops{N}", int(b["n_agree"]), str(n_agree), f"crops agreeing within FaoHeadAgreePct, {v}"),
                    (f"FaoHeadAgreeShare{N}", f"{u['agree_area_share_pct_of_record']:.0f}", f"{share}%", f"% of the record's planted area in them, {v}"),
                    (f"FaoHeadMedianOffset{N}", f"{b['weighted_median_abs_offset_pct']:.1f}", f"{offset:.1f}", f"area-weighted median absolute offset, {v} (%)"),
                    (f"FaoHeadRGoodShare{N}", f"{u['r_good_area_share_pct_of_compared']:.0f}", f"{r_share}%", f"% of compared area with year-to-year r at least FaoHeadR, {v}")]
        quantities += [(m, val, said, f"FAOSTAT headline table: {how}") for m, val, said, how in fao]
    # --- headline tables as macros (end) ---

    # --- Typed numbers made macros, part 1: abstract to Released Data Products (2026-12-15) ---
    # Why: every number the paper takes from the statistics or the stabilization is a macro, so a
    # rerun cannot leave a stale value in the text. The "paper says" column holds the number that
    # was typed before the change, so this run reports each new macro against it. Sentences that
    # assert a pattern get a check in CLAIM_CHECKS instead (or as well): a macro keeps a number
    # current, not the claim around it.
    # Source statistics: the number of flagged defects, the Odisha 2012-13 defect at state and
    # national scale, and the crops with the most reporting rows.
    quantities.append(section(S_STATS))
    defects = pd.read_csv(REPO / "pipeline" / "suspected_defects.csv")
    quantities.append(("NsuspectedDefects", len(defects), "-",
                       "pipeline/suspected_defects.csv: suspected source defects flagged in the release"))
    odisha = defects.set_index("code").loc["odisha_2013_summer_rice_area"]
    # Harvest-year rule: Rabi and Summer of agricultural year Y-(Y+1) are dated Y+1.
    defect_year = int(str(odisha["source_year"])[:4]) + (1 if odisha["season"] in ("Rabi", "Summer") else 0)
    state_of = stats.drop_duplicates("ADM2_ID").set_index("ADM2_ID")["Admin 1"]
    rice_area = long_form[long_form["variable"] == "rice_area_ha"]
    od_rice = (rice_area[(rice_area["season"] == odisha["season"])
                         & (rice_area["unit_id"].map(state_of) == odisha["admin1"])]
               .groupby("year")["value"].sum())
    national_rice = rice_area.groupby("year")["value"].sum()

    def _over_neighbours(series, year):
        return float(series[year] / ((series[year - 1] + series[year + 1]) / 2))
    quantities += [
        ("OdishaRiceAreaRatio", round(_over_neighbours(od_rice, defect_year)), "32",
         f"stage 05 long form: Odisha {odisha['season']} rice area, harvest year {defect_year}, over the mean of the years either side"),
        ("OdishaRiceNationalExcessPct", round(100 * (_over_neighbours(national_rice, defect_year) - 1)), "19%",
         f"stage 05 long form: national rice area, harvest year {defect_year}, above the mean of the years either side (%)"),
    ]
    area_rows_released = long_form[long_form["variable"].str.endswith("_area_ha") & long_form["value"].notna()
                                   & long_form["year"].between(RELEASE_START, RELEASE_END)]
    top_slugs = (area_rows_released.groupby("variable").size().sort_values(ascending=False)
                 .head(3).index.str.replace("_area_ha", "", regex=False).tolist())
    sys.path.insert(0, str(REPO / "figures"))
    from _crops import display  # noqa: E402  the printed crop names the figures use
    import re
    top_names = [re.sub(r"\s*\(.*\)$", "", display(s)).lower() for s in top_slugs]
    quantities.append(("CropsMostRecords", ", ".join(top_names[:-1]) + ", and " + top_names[-1], "-",
                       f"stage 05 long form: the three crops with the most area reporting rows (all seasons), "
                       f"{RELEASE_START}-{RELEASE_END} (fig:season_breakdown orders crops by district-years instead)"))

    # Name matching and shapefile dating: the reference shapefile and the two global layers,
    # as dated by InferYear (tools/shapefile_vintage.py), and the split window of split_overview_map.
    quantities.append(section(S_MATCH))
    for stem, file_stem, polygons_typed, year_typed in (("Geolocet", "geolocet_2024", "786", "2024"),
                                                         ("Gadm", "gadm_4.1", "676", "2015"),
                                                         ("Gaul", "gaul_2025", "701", "2020")):
        vintage_path = out / "tools" / "shapefile_vintage" / f"{file_stem}.json"
        if not vintage_path.exists():
            print(f"note: {vintage_path} absent; run tools/shapefile_vintage.py (its macros are skipped)")
            continue
        vintage = json.loads(vintage_path.read_text())
        quantities += [
            (f"{stem}Polygons", int(vintage["n_features"]), polygons_typed, f"shapefile_vintage: features in the {file_stem} layer"),
            (f"{stem}Year", int(vintage["inferred_year"]), year_typed,
             f"shapefile_vintage: InferYear's year for {file_stem} (mismatch {vintage['mismatch_at_inferred_year']})"),
        ]
        if stem == "Geolocet":
            CLAIM_CHECKS.append(("essd:220 the Geolocet layer dates 'with no residual mismatch'",
                                 vintage["mismatch_at_inferred_year"] == 0))
    if split_map:
        quantities += [
            ("SplitWindowFirst", int(split_map["window"][0]), "1998", "split_overview_map: first year of the name-keeping split window"),
            ("SplitWindowLast", int(split_map["window"][1]), "2023", "split_overview_map: last year of the name-keeping split window"),
        ]

    # Stable boundary product: the base year, the range of base years released, the groups in the
    # first and last base-year products, and the share of event-year cells handed over cleanly.
    quantities.append(section(S_STABLE))
    quantities.append(("BaseYear", BASE_YEAR, "1998", "pipeline/_window.py: base year of the released stable product"))
    if misattrib:
        CLAIM_CHECKS.append(("stage 08 (\\MisattributedArea, 'by \\BaseYear') is computed at the base year",
                             misattrib.get("base_year") == BASE_YEAR))
    base_files = {int(p.stem.split("_")[1]): p for p in (out / "06_stabilized").glob("stable_*.geojson")}
    if base_files:
        def _matched_groups(path):
            return sum(1 for f in json.loads(path.read_text())["features"] if f["properties"].get("is_matched"))
        first_base, last_base = min(base_files), max(base_files)
        quantities += [
            ("BaseYearRangeFirst", first_base, "1998", "06_stabilized: first base year with a released stable boundary set"),
            ("BaseYearRangeLast", last_base, "2022", "06_stabilized: last base year with a released stable boundary set"),
            ("NstableGroupsBase", _matched_groups(base_files[BASE_YEAR]), "-",
             f"06_stabilized: stable groups in stable_{BASE_YEAR}.geojson (matched polygons; the unmatched sentinel left out)"),
            ("NstableGroupsLastBase", _matched_groups(base_files[last_base]), "732",
             f"06_stabilized: stable groups in stable_{last_base}.geojson (matched polygons)"),
        ]
        # 2026-12-18: the Records section quotes the 2005 base year as a midpoint ("reaching ... groups
        # for 2005"); it was typed by hand until now.
        if 2005 in base_files:
            quantities.append(("NstableGroupsTwoThousandFive", _matched_groups(base_files[2005]), "580",
                               "06_stabilized: stable groups in stable_2005.geojson (matched polygons)"))

    # Case study: the shifts the text quotes, from case_study_amritsar's numbers JSON.
    shifts = amritsar.get("shifts", {}) if amritsar else {}
    if shifts:
        quantities.append(section(S_CASE))
        quantities += [
            ("AmritsarAreaDropPct", round(abs(shifts["naive_area_change_pct"])), "48",
             f"case_study_amritsar: name-matched Kharif rice area change at the {shifts['split_year']} split (%, magnitude)"),
            ("AmritsarProdDropPct", round(abs(shifts["naive_production_change_pct"])), "46",
             "case_study_amritsar: name-matched Kharif rice production change at the split (%, magnitude)"),
            ("AmritsarYieldGapSplitPct", round(abs(shifts["yield_gap_at_split_pct"]), 1), "-",
             "case_study_amritsar: gap between the name-matched and stable yield in the split year (%, magnitude)"),
            ("AmritsarYieldChangeSplitPct", round(abs(shifts["naive_yield_change_pct"]), 1), "-",
             "case_study_amritsar: name-matched yield change from the year before the split (%, magnitude)"),
            ("AmritsarYieldGapLastPct", round(abs(shifts["yield_gap_last_year_pct"])), "9",
             "case_study_amritsar: gap between the name-matched and stable yield in the last year (%, magnitude)"),
            ("AmritsarYieldGapLastYear", int(shifts["last_year"]), "2022", "case_study_amritsar: last year of the case-study series"),
        ]
        CLAIM_CHECKS.extend([
            ("essd:143 the area drop is 'a step larger than any other year-to-year change in the record'",
             abs(shifts["largest_other_area_change_pct"]) < abs(shifts["naive_area_change_pct"])),
            ("essd:143 name matching 'drops' area and production at the split",
             shifts["naive_area_change_pct"] < 0 and shifts["naive_production_change_pct"] < 0),
            ("essd:143 the case study runs to the end of the analysis window", int(shifts["last_year"]) == ANALYSIS_END),
        ])

    reported = []
    current_section = None
    for macro, value, claimed, how in quantities:
        if macro == _MARK:
            current_section = value
            continue
        # Strip the thousands separator before comparing: the paper writes
        # "726,077" and the computed value is an int.
        claimed_digits = claimed.replace(",", "")
        if claimed.endswith("%"):
            # Compare at the precision the paper states: it writes 31.3%, we
            # compute 28.55%, and that disagreement is the entire point of this
            # file. Treating a percentage as "not comparable" would hide it.
            try:
                claimed_pct = float(claimed.rstrip("%"))
                decimals = len(claimed.rstrip("%").partition(".")[2])
                agrees = round(float(value), decimals) == claimed_pct
            except ValueError:
                agrees = None
        # --- decimal claims (begin, 2026-12-17) --- why: the headline-table macros state r and bias
        # as plain decimals (0.98, -0.7); compared at the precision the paper writes, like a percent.
        # No claim before this date was a plain decimal, so no earlier comparison changes.
        elif re.fullmatch(r"-?\d+\.\d+", claimed):
            agrees = round(float(value), len(claimed.partition(".")[2])) == float(claimed)
        # --- decimal claims (end) ---
        else:
            agrees = (claimed_digits.isdigit() and int(claimed_digits) == value)
        reported.append({"macro": macro, "value": value, "claimed": claimed,
                         # None, not False, where the paper states nothing —
                         # "not compared" and "disagrees" must not look alike.
                         "agrees": (agrees if (claimed_digits.isdigit() or claimed.endswith("%")
                                               or re.fullmatch(r"-?\d+\.\d+", claimed)) else None),
                         "how": how, "section": current_section})
    names = [row["macro"] for row in reported]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise SystemExit(f"paper_macros: macros defined twice: {duplicates}")
    return reported


def write_tex(rows: list[dict], path: Path) -> None:
    """Write the macro definitions, one per computed quantity."""
    lines = [
        "% Generated by analysis/paper_macros.py -- do not edit by hand.",
        "% Every number here comes from the pipeline outputs. Use the macros in",
        "% the manuscript so a value cannot drift between the text and the data.",
        "%",
        "% \\input{stats.tex} in the preamble, then write e.g.",
        "%   \\NterritorialChanges territorial changes",
        "",
    ]
    # Raw digits, no thousands separators. The manuscript uses both styles --
    # "1030 individual boundary changes" in the text, "726,077" in the abstract -- so
    # no single rendering is right for every site, and a comma inside a macro
    # breaks \num{} if siunitx is ever used. Formatting stays the author's choice.
    # One block per part of the work, in the paper's order (SECTION_ORDER); within a block,
    # the order compute() produced them in.
    order = {title: i for i, title in enumerate(SECTION_ORDER)}
    rows = sorted(rows, key=lambda row: order.get(row.get("section"), len(order)))
    current = object()
    for row in rows:
        if row.get("section") != current:
            current = row.get("section")
            number = order.get(current, len(order)) + 1
            lines += ["", "% " + "=" * 78, f"% {number}. {current or 'Other'}", "% " + "=" * 78]
        value = row["value"]
        # Percentages and ratios are written with the precision the paper needs;
        # counts and years as plain integers.
        if isinstance(value, float):
            value = f"{value:.2f}".rstrip("0").rstrip(".") if abs(value) >= 1 else f"{value:.4g}"
        lines.append(f"\\newcommand{{\\{row['macro']}}}{{{value}}}%  {row['how']}")

    # Emit the gaps as LaTeX comments in the same file, so someone reading
    # stats.tex sees what it does NOT cover without going back to the source.
    lines += ["", "% Not yet derivable from this pipeline:"]
    for macro, claimed, where, why in UNRESOLVED:
        lines.append(f"%   \\{macro:<24} paper says {claimed:<8} ({where}) -- {why}")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


#: LaTeX special characters that appear in DES crop names ("Rapeseed &Mustard").
_TEX_ESCAPES = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_"}


def _escape_tex(value: object) -> str:
    """Escape the characters LaTeX would otherwise interpret as markup."""
    return "".join(_TEX_ESCAPES.get(character, character) for character in str(value))


def write_crop_table(root: Path, layout: str, out: Path, coded_stats: Path) -> int:
    """Generate `tab:crop_names` from the crosswalk, for \\input into the appendix.

    The manuscript's table is currently maintained by hand, and
    `india_temp/apply_cpcv2.py` builds its code mapping by PARSING that table — a
    dependency that runs backwards, since the paper should follow the data. This
    generates the table from the pinned crosswalk instead, restricted to crops the
    shipped statistics actually contain, so it cannot drift from the product.

    Returns the number of rows written.
    """
    crosswalk = pd.read_csv(require("crop_codes", root, layout, what="CPCv2 crosswalk"))
    # Restrict to crops actually present, so the appendix cannot advertise a crop
    # the dataset does not carry.
    crops_present = set(pd.read_csv(coded_stats, low_memory=False,
                                    usecols=["Source crop"])["Source crop"])

    # One row per CODE actually used. Other Pulses contributes two — Kharif and
    # Rabi carry different codes — which is why the row count exceeds the crop count.
    table_rows = (crosswalk[crosswalk["Source crop"].isin(crops_present)]
                  .drop_duplicates("Crop")
                  .sort_values(["db_name", "Crop"]))
    body = [
        f"{_escape_tex(row.db_name)} & {_escape_tex(row.english)} & "
        f"\\texttt{{{_escape_tex(row.Crop)}}} & {_escape_tex(row.cpcv2_name)} \\\\"
        for row in table_rows.itertuples()
    ]

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "% Generated by analysis/paper_macros.py from the pinned CPCv2 crosswalk.\n"
        "% Do not edit by hand. \\input this between the longtable header and \\end{longtable}\n"
        # --- crop count (2026-12-09) --- Other Pulses of Kharif and Rabi counted as two crops (Overleaf wording)
        f"% {len(table_rows)} rows covering {len(crops_present) + max(int(table_rows['Source crop'].eq('Other Pulses').sum()) - 1, 0)} crops"
        + ("; 'Other Pulses' carries a\n% separate code per season and represents different crops in\n"
           "% Kharif and Rabi\n" if table_rows["Source crop"].eq("Other Pulses").any() else "\n")
        + "\n".join(body) + "\n")
    return len(table_rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root")
    parser.add_argument("--out-dir", default="out")
    parser.add_argument("--tex", default="out/analysis/paper_macros/stats.tex")
    parser.add_argument("--manifest", default="out/manifest.json")
    parser.add_argument("--crop-table", default="out/analysis/paper_macros/crop_table.tex")
    parser.add_argument("--strict", action="store_true",
                        help="stop if any input in PAPER_INPUTS is missing, instead of skipping its macros")
    args = parser.parse_args()
    reset_stage(args.manifest, "paper_macros")

    root, layout = resolve_root(args.data_root)
    out_dir = Path(args.out_dir)
    if args.strict:
        missing = [rel for rel in PAPER_INPUTS if not (out_dir / rel).exists()]
        if missing:
            print(f"--strict: {len(missing)} input(s) missing under {out_dir}:\n  " + "\n  ".join(missing))
            return 2
    rows = compute(root, layout, out_dir)

    # Print the comparison table. This is the part a person reads: three columns,
    # so a disagreement is visible next to both values rather than as a diff.
    print(f"{'macro':<30}{'pipeline':>12}   {'paper':<14} agrees")
    print("-" * 74)
    n_disagreeing = 0
    for row in rows:
        if row["agrees"] is None:
            verdict = "n/a"          # the paper does not state this one
        elif row["agrees"]:
            verdict = "yes"
        else:
            verdict = "NO"
            n_disagreeing += 1
        print(f"{row['macro']:<30}{_fmt(row['value']):>12}   {row['claimed']:<14} {verdict}")

    print()
    print(f"{len(rows)} quantities computed, {n_disagreeing} disagree with the manuscript.")
    if UNRESOLVED:
        print(f"{len(UNRESOLVED)} further quantities are not yet derivable:")
        for macro, claimed, _where, why in UNRESOLVED:
            print(f"  {macro:<24} paper says {claimed:<8} — {why}")
    else:
        print("Every quantity the manuscript states is derived from pipeline output.")

    tex_path = Path(args.tex)
    write_tex(rows, tex_path)
    record(tex_path, args.manifest, stage="paper_macros")
    print(f"\nwrote {tex_path}")

    # The crop table needs stage 02b's output. Skip rather than fail if it is
    # absent — the macros above are still worth having on their own.
    coded_stats = out_dir / "02b_crop_stats_coded.csv"
    if coded_stats.exists():
        crop_table_path = Path(args.crop_table)
        n_table_rows = write_crop_table(root, layout, crop_table_path, coded_stats)
        record(crop_table_path, args.manifest, stage="paper_macros")
        print(f"wrote {crop_table_path}  ({n_table_rows} rows)")
    else:
        print(f"skipped the crop table: {coded_stats} not found (run stage 02b)")

    # The typed settings and the asserted patterns. Printed every run; a failure exits non-zero
    # (after the outputs are written) so a stale sentence stops `make`, not just a stale number.
    checks = [(f"{where} = {typed} ({file}: {name} = {_setting(REPO / file, name)})",
               _setting(REPO / file, name) == typed) for where, file, name, typed in PAPER_SETTINGS]
    checks += CLAIM_CHECKS
    print(f"\n{len(checks)} typed settings and asserted claims checked:")
    for claim, holds in checks:
        print(f"  {'ok  ' if holds else 'FAIL'} {claim}")
    failed = [claim for claim, holds in checks if not holds]
    if failed:
        print(f"\n{len(failed)} check(s) FAILED: the paper's text no longer matches the code or data.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
