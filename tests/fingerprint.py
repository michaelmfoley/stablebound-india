"""Check that the pipeline still produces the numbers it produced before.

WHY THIS EXISTS
---------------
The published dataset's credibility rests on a handful of quantities: how many
records ship, how many crops survive the CPCv2 merge, and what India's national
rice area comes to in particular years. Any edit to the pipeline -- including an
edit that only meant to rename a variable or reword a comment -- can move one of
those without raising an error. A CSV with a wrong number in it looks exactly
like a CSV with a right number in it.

This script pins them down. Run it before you change anything, change what you
were going to change, then run it again. If it prints OK, the edit was cosmetic.
If it prints a failure, the edit was not cosmetic, and the failure names which
quantity moved and what that would mean.

It is deliberately NOT a unit test of the pipeline's internals. It is a smoke
alarm for the outputs.

TWO LAYERS
----------
1. FILE CHECKSUMS answer "are the bytes identical?" -- exact, but a failure only
   tells you that something moved, not what.
2. SCIENTIFIC INVARIANTS answer "is the science still right?" -- each one is a
   named quantity with a plain-English note saying what its moving would imply.

Layer 1 is the stricter test and will fail first. Layer 2 is the one that tells
you whether the failure matters. A run that fails layer 1 but passes layer 2 is
usually a harmless formatting change (column order, float repr); a run that
fails layer 2 has changed the dataset.

USAGE
-----
    # once, on known-good outputs, to record what "correct" currently means
    python tests/fingerprint.py --capture

    # thereafter, to check nothing has drifted
    python tests/fingerprint.py

The baseline lives in tests/fingerprint_baseline.json and IS committed to git --
that is the whole point, since an uncommitted baseline cannot testify about the
past. Re-capture ONLY when you have deliberately changed a number and can say
why in the commit message.

Requires the pipeline outputs in out/. It reads them; it never writes to them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
BASELINE_PATH = REPO_ROOT / "tests" / "fingerprint_baseline.json"
OUTPUT_DIR = REPO_ROOT / "out"

# Outputs whose bytes we checksum. These are the files a user of the dataset
# actually receives, plus the two upstream stages whose numbers the manuscript
# quotes. The very large intermediates (01, 02b, 04 -- ~100 MB each) are included
# because hashing them costs a few seconds and catches an upstream change before
# it propagates into everything downstream.
CHECKSUMMED_OUTPUTS = [
    "01_crop_stats_parsed.csv",
    "02_crop_stats_merged.csv",
    "02b_crop_stats_coded.csv",
    "03_admin_snapshots.csv",
    "04_crop_stats_with_ids.csv",
    "04_matching/match_log.csv",
    "05_model_inputs/crop_stats_long.csv",
    "05_model_inputs/crop_lookup.csv",
    "05_model_inputs/dropped_whole_year.csv",
    # The Whole Year rule's evidence table (stage 02) and stage 05's list of the rows it moves
    # (2026-12-23); the first ships in the deposit's supplementary/.
    "02_diagnostics/whole_year_rabi_dating.csv",
    "05_model_inputs/whole_year_rabi_dated.csv",
    "06_stabilized/stats_aggregated.csv",
    "06_stabilized/crop_stats_stabilized.csv",
    "06_stabilized/crop_stats_stabilized_wide.csv",
    "04_matching/unmatched.csv",
]

# --- the paper's generated files (begin, 2026-12-16) --- why: `make paper` (Phase 3 of the
# 2026-12 cleanup) regenerates every number, table and figure the manuscript uses, and the
# checks above stopped at the product. Two more layers:
#  - PAPER_FILES join the checksums: the four LaTeX files the manuscript \inputs or pastes, and
#    every numbers file analysis/paper_macros.py reads (its PAPER_INPUTS .json files).
#  - every macro in the generated stats.tex is an invariant, compared by value, so a failure names the
#    macro. All 315 are pinned, not only the ones the live text uses: which ones it uses is
#    known only with the paper checkout, and an unused macro moving still means its source moved.
# After a fast-path build without `make paper` they are reported as not built, not as failures.
PAPER_TABLES = ["analysis/paper_macros/stats.tex", "analysis/paper_macros/crop_table.tex",
                "analysis/icrisat_comparison/icrisat_table.tex", "analysis/national_comparison/faostat_table.tex"]
PAPER_NUMBERS = [
    "08_misattribution/numbers.json", "analysis/breakpoint_attribution/numbers.json",
    "analysis/matched_event_breakpoints/numbers.json", "analysis/breakpoint_sensitivity/summary.json",
    "analysis/breakpoint_sensitivity/production/numbers.json",
    "analysis/breakpoint_sensitivity/production/breakpoint_enrichment_numbers.json",
    "analysis/icrisat_comparison/numbers.json", "analysis/base_year_tradeoff/base_year_tradeoff.json",
    "analysis/national_comparison/national_comparison.json", "analysis/national_comparison/national_comparison.csv",
    "tools/shapefile_vintage/geolocet_2024.json", "tools/shapefile_vintage/gadm_4.1.json",
    "tools/shapefile_vintage/gaul_2025.json",
    "figures/case_study_amritsar/numbers.json", "figures/split_overview_map/numbers.json",
    "figures/breakpoint_enrichment/numbers.json",
    "figures/adaptive_coarsening_rate/numbers.json",
    "figures/stable_boundary_map/numbers.json",
]
PAPER_FILES = PAPER_TABLES + PAPER_NUMBERS
CHECKSUMMED_OUTPUTS += PAPER_FILES
MACRO_PREFIX = "paper_macro_"


def paper_macros() -> dict[str, str] | None:
    """Every macro the generated stats.tex defines, name -> value; None when it is not built."""
    import re
    path = OUTPUT_DIR / "analysis" / "paper_macros" / "stats.tex"
    if not path.exists():
        return None
    return dict(re.findall(r"^\\newcommand\{\\([A-Za-z]+)\}\{(.*?)\}(?:%|\s*$)",
                           path.read_text(), re.M))
# --- the paper's generated files (end) ---

#: Stage 09's summary, which only `make check-geometry` produces. The two
#: geometry invariants below read it; on a `make all` run it is legitimately
#: absent and they report as not-built rather than failing.
GEOMETRY_SUMMARY = "09_geometry_ids/summary.json"

#: Outputs that only `make all-from-raw` builds. `make all` starts from the
#: deposit's archived intermediates, so these are legitimately absent after a
#: fast-path run and must not be reported as a failure -- a deposit user running
#: the documented `make all` would otherwise see "MISSING" and reasonably assume
#: something was wrong.
FROM_RAW_ONLY = {"01_crop_stats_parsed.csv", "02_crop_stats_merged.csv",
                 "02_diagnostics/whole_year_rabi_dating.csv"}   # stage 02's, 2026-12-23

# Relative tolerance for the float-valued invariants. Area totals are sums over
# hundreds of thousands of rows, so the last decimal place can move with pandas'
# summation order. 1e-6 is far tighter than any real change we care about
# (the smallest defect in the record is a 0.2% shift) and far looser than
# floating-point noise.
FLOAT_TOLERANCE = 1e-6

# The agricultural year whose national rice area decides whether the Winter
# season has been left at its correct harvest year (Winter stays at harvest year
# Y; see pipeline/_standardize.py::get_period_dates for the reasoning).
WINTER_TEST_YEAR = 2023


def sha256_of(path: Path) -> str:
    """Hash a file in 1 MB chunks, so a 100 MB CSV does not go into memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def national_area_by_year(long_form: pd.DataFrame, crop: str,
                          season: str | None = None) -> pd.Series:
    """Sum one crop's planted area across every district, by harvest year.

    The long-form file encodes the crop in its `variable` column as
    "<crop>_area_ha" (e.g. "rice_area_ha"), so there is no separate crop column
    to group on -- selecting the crop means selecting the variable name.

    Returns a Series indexed by year, in MILLIONS of hectares.
    """
    rows = long_form[long_form["variable"] == f"{crop}_area_ha"]
    if season is not None:
        rows = rows[rows["season"] == season]
    return rows.groupby("year")["value"].sum() / 1e6


def compute_invariants() -> dict[str, dict]:
    """Recompute every pinned quantity from the current outputs.

    Each entry carries a `means` note: what it would tell you if this number
    moved. That note is the reason this file exists rather than a bare list of
    expected values -- a failing assertion is only useful if the reader knows
    what it implies.
    """
    sys.path.insert(0, str(REPO_ROOT / "pipeline"))
    from _window import PUB_END, PUB_START, RELEASE_END, RELEASE_START  # noqa: E402

    long_form = pd.read_csv(OUTPUT_DIR / "05_model_inputs" / "crop_stats_long.csv")
    # The package's long form, not the tidy release file: the invariants below are
    # about the aggregation, and this file is what every figure reads.
    stabilized = pd.read_csv(OUTPUT_DIR / "06_stabilized" / "stats_aggregated.csv",
                             low_memory=False)
    unmatched = pd.read_csv(OUTPUT_DIR / "04_matching" / "unmatched.csv")
    # The release's suspected-defect flags (stage 06b): rows per code. Read from the
    # tidy release file's `notes` (was `suspected_defect` until 2026-12-16).
    release_tidy = pd.read_csv(OUTPUT_DIR / "06_stabilized" / "crop_stats_stabilized.csv",
                               usecols=["notes", "year", "season"], low_memory=False)   # year: 2026-12-17; season: 2026-12-23
    release_notes = release_tidy["notes"]
    note_codes = release_notes.dropna().astype(str).str.split(";").explode()
    flagged_rows_by_code = (note_codes[note_codes.str.startswith("suspected_defect:")]
                            .str.removeprefix("suspected_defect:").value_counts().to_dict())

    in_release_window = long_form["year"].between(RELEASE_START, RELEASE_END)
    in_analysis_window = long_form["year"].between(PUB_START, PUB_END)
    # Stage 05's variables are `<crop>_area_ha` / `<crop>_production_mt` only;
    # yield exists from stage 06 onward, so the two-token split is safe here.
    crop_names = {variable.rsplit("_", 2)[0] for variable in long_form["variable"].unique()}

    rice_all_seasons = national_area_by_year(long_form, "rice")
    rice_kharif = national_area_by_year(long_form, "rice", season="Kharif")

    is_yield = stabilized["variable"].str.endswith("_yield_mt_ha")
    not_late = ~stabilized["late_reporting"].astype(str).str.lower().eq("true")
    rice_yield_2022 = stabilized[(stabilized["variable"] == "rice_yield_mt_ha")
                                 & (stabilized["year"] == RELEASE_END) & not_late]
    # National yield from the same matched-constituent rule: the sum of the
    # production the yield rows rest on over the area they rest on, recovered
    # from value * area is not available, so use the median cell yield instead.
    # It is a guard against the rule silently changing, not a headline number.
    rice_yield_2022_median = float(rice_yield_2022["value"].median()) if len(rice_yield_2022) else float("nan")

    # Stage 09's referential-integrity result. Absent after a fast-path build,
    # which is not a failure -- see GEOMETRY_SUMMARY.
    geometry_summary_path = OUTPUT_DIR / GEOMETRY_SUMMARY
    geometry = (json.loads(geometry_summary_path.read_text())
                if geometry_summary_path.exists() else None)

    # --- the release window and the partial years (begin, 2026-12-17) --- why: the release moved
    # to 1998-2022 and the incomplete years outside it ship separately, flagged. These guard
    # both: no released row outside the window, and the partial file holding exactly the
    # stage-05 rows outside it (compared on the five stage-05 columns, row for row).
    partial_path = OUTPUT_DIR / "05_model_inputs" / "crop_stats_partial_years.csv"
    partial = pd.read_csv(partial_path) if partial_path.exists() else None
    stage05_columns = ["unit_id", "year", "season", "variable", "value"]
    outside = long_form.loc[~in_release_window, stage05_columns]
    partial_matches = (partial is not None and len(partial) == len(outside)
                       and partial[stage05_columns].sort_values(stage05_columns).reset_index(drop=True)
                       .equals(outside.sort_values(stage05_columns).reset_index(drop=True)))
    # --- the release window and the partial years (end) ---

    invariants = {
        "release_year_range": {
            "value": f"{int(release_tidy['year'].min())}-{int(release_tidy['year'].max())}",
            "means": "the released tidy file holds a year outside RELEASE_START..RELEASE_END, "
                     "or the window itself moved (pipeline/_window.py)",
        },
        "partial_years_rows": {
            "value": None if partial is None else int(len(partial)),
            "means": "stage 05's flagged file of the harvest years outside the release changed "
                     "size, or was not written",
        },
        "partial_years_match_stage05": {
            "value": bool(partial_matches),
            "means": "the partial-years file no longer holds exactly the stage-05 rows outside "
                     "the release window",
        },
        "released_records": {
            "value": int(in_release_window.sum()),
            "means": f"the size of the released dataset ({RELEASE_START}-{RELEASE_END}) "
                     "changed; the manuscript quotes this number (NstatRecords) in "
                     "the abstract",
        },
        "internal_long_form_records": {
            "value": len(long_form),
            "means": "stage 05's internal long form (all published harvest years, "
                     "including the excluded 2023-24) changed size",
        },
        "yield_rows": {
            "value": int(is_yield.sum()),
            "means": "the number of stable-polygon yield rows changed; yield is "
                     "computed from districts reporting both production and area "
                     "(stablebound v0.1.4), so this moves only when that pairing does",
        },
        "median_rice_yield_2022_mt_ha": {
            "value": rice_yield_2022_median,
            "means": "the matched-constituent yield rule changed, or the rice "
                     "production/area pairing did; ~3 MT/ha is milled rice",
        },
        "analysis_window_records": {
            "value": int(in_analysis_window.sum()),
            "means": f"the {PUB_START}-{PUB_END} analysis window changed size; "
                     "every validation figure is computed over this subset",
        },
        "distinct_crops": {
            "value": len(crop_names),
            "means": "the CPCv2 merge in stage 02b now keeps a different number "
                     "of crops; check 02b_crop_codes/conflicts.csv",
        },
        "distinct_unit_ids": {
            "value": int(long_form["unit_id"].nunique()),
            "means": "stage 04 resolved a different set of districts; check "
                     "04_matching/unmatched.csv for newly-dropped names",
        },
        "stable_ids": {
            "value": int(stabilized["stable_id"].nunique()),
            "means": "the harmonization in stage 06 built a different number of "
                     "stable groups; every map figure depends on these",
        },
        "stabilized_records": {
            "value": len(stabilized),
            "means": "the harmonized long-form product changed size",
        },
        "unmatched_triples": {
            "value": len(unmatched),
            "means": "stage 04 failed to resolve a different number of "
                     "(state, district, year) triples -- if this ROSE, district "
                     "data is being dropped that was previously kept",
        },
        # Pinned at zero since the stablebound v0.1.3 fixes (issues #4, #5, #7) landed.
        # These were 11,738 km2 and 13 ids before the fix; holding them at zero
        # turns that fix into a permanent regression guard rather than a
        # one-off measurement.
        "area_in_wrong_stable_group_km2": {
            "value": (geometry.get("area_in_wrong_stable_group_km2")
                      if geometry else None),
            "means": "geometry regression: polygons are dissolving into the WRONG "
                     "stable group again. Was 11,738 km2 (0.37%) before "
                     "stablebound issue #7 was fixed; anything above 0 undoes that fix",
        },
        "n_violating_ids": {
            "value": geometry.get("n_violating_ids") if geometry else None,
            "means": "shapefile ids the lineage disagrees with. Was 13 before "
                     "stablebound issue #4 was fixed; above 0 means a homonym or a vintage "
                     "mismatch has returned",
        },
        # The decisive test for the Winter season convention. Winter is late
        # kharif -- sown Jun-Sep, harvested Nov-Jan -- so it belongs at harvest
        # year Y. Filing it at Y+1 lands winter rice on 2023 twice and inflates
        # national rice to ~61 M ha against India's actual 44-48. Anything near
        # 61 here means Winter has been moved by mistake.
        "national_rice_area_2023_Mha": {
            "value": float(rice_all_seasons.get(WINTER_TEST_YEAR, float("nan"))),
            "means": "THE WINTER CONVENTION TEST. ~48 is correct. Near 61 means "
                     "the Winter season has been shifted to harvest year Y+1 in "
                     "pipeline/_standardize.py::get_period_dates",
        },
        # The known, unrepaired source defect: Odisha's Summer rice area for
        # agricultural 2012-13 is inflated 32x, which pushes national rice for
        # harvest year 2013 to ~51.6 against ~43-44 either side. Policy is to
        # FLAG it, never to repair it, so this number is pinned to make sure a
        # well-meaning edit does not quietly "fix" the data.
        "national_rice_area_2013_Mha": {
            "value": float(rice_all_seasons.get(2013, float("nan"))),
            "means": "the Odisha ag2012 defect must remain VISIBLE at ~51.6. If "
                     "this dropped to ~44, someone has silently repaired source "
                     "data, which the no-imputation policy forbids",
        },
        # The 2023 definitional break: DES adopts UPAG's taxonomy at ag 2023-24
        # and most states report their Autumn and Winter crops as Kharif (Tamil Nadu
        # and Kerala report Winter rice as Rabi), so Kharif rice jumps ~43% for
        # reasons that have nothing to do with agriculture.
        "national_kharif_rice_2022_Mha": {
            "value": float(rice_kharif.get(2022, float("nan"))),
            "means": "the pre-break Kharif rice level; paired with the 2023 value "
                     "it documents the definitional jump users must be warned about",
        },
        "national_kharif_rice_2023_Mha": {
            "value": float(rice_kharif.get(2023, float("nan"))),
            "means": "the post-break Kharif rice level. The 2022->2023 jump is "
                     "DEFINITIONAL, not agronomic -- see the 2023 season break note",
        },
    }
    # The suspected-defect flags. The values behind them stay as published (the
    # rice 2013 pin above guards that); these count the rows the flag reaches, so
    # a change to pipeline/suspected_defects.csv or to the resolver shows up here.
    # Every code in the list is pinned (was three named codes until 2026-12-15, which left
    # the Rajgarh defect and any later one unpinned); a code that reaches no row pins 0.
    # The released layout (2026-12-16): one coverage record (`complete` and the two id
    # lists), one `notes` column, no late_reporting. A column added, dropped or renamed in
    # the long or wide file, or in the district file, shows up here by name.
    for label, path in (("release_long_columns", "06_stabilized/crop_stats_stabilized.csv"),
                        ("release_wide_columns", "06_stabilized/crop_stats_stabilized_wide.csv"),
                        ("district_file_columns", "04_crop_stats_with_ids.csv")):
        invariants[label] = {
            "value": ",".join(pd.read_csv(OUTPUT_DIR / path, nrows=0).columns),
            "means": f"the columns of {path} changed; the README's column lists and Data notes "
                     "describe them",
        }
    district_notes = pd.read_csv(OUTPUT_DIR / "04_crop_stats_with_ids.csv", usecols=["notes"],
                                 low_memory=False)["notes"].fillna("").astype(str)
    invariants["district_rows_shared_id"] = {
        "value": int(district_notes.str.split(";").map(lambda c: "shared_id" in c).sum()),
        "means": "the number of district-file rows whose id carries more than one source district "
                 "name that year changed: the matcher filed a district differently",
    }
    # The Whole Year rule (2026-12-23, pipeline/_whole_year_rule.py). The state-crops it moves and
    # the records it re-dates are pinned through their macros (NwholeYearRabiStateCrops,
    # NwholeYearRabiRows); these pin the code in both files and check it against the years.
    from _whole_year_rule import MARKER  # noqa: E402
    release_dated = release_notes.fillna("").astype(str).str.split(";").map(lambda c: MARKER in c)
    district_dated = district_notes.str.split(";").map(lambda c: MARKER in c)
    invariants["release_rows_whole_year_dated_as_rabi"] = {
        "value": int(release_dated.sum()),
        "means": f"the number of released rows marked {MARKER} changed: the Whole Year rule moved "
                 "different rows, or the marking in stage 06b changed",
    }
    invariants["release_rows_dated_as_rabi_not_whole_year"] = {
        "value": int((release_dated & release_tidy["season"].ne("Whole Year")).sum()),
        "means": f"must be 0: a released row marked {MARKER} is not a Whole Year row",
    }
    district_years = pd.read_csv(OUTPUT_DIR / "04_crop_stats_with_ids.csv",
                                 usecols=["Year", "Source Year", "Season"], low_memory=False)
    one_year_after = (district_years["Season"].eq("Whole Year")
                      & (district_years["Year"] == district_years["Source Year"].astype(str).str.slice(0, 4)
                         .astype(int) + 1))
    invariants["district_rows_whole_year_dated_as_rabi"] = {
        "value": int(district_dated.sum()),
        "means": f"the number of district-file rows marked {MARKER} changed: the Whole Year rule "
                 "moved different rows, or the marking in stage 04 changed",
    }
    invariants["district_rows_dated_as_rabi_mismatch"] = {
        "value": int((district_dated != one_year_after).sum()),
        "means": f"must be 0: a district-file row's {MARKER} code disagrees with its years (marked "
                 "but not a Whole Year row dated a year after its Source Year, or the reverse)",
    }
    defect_codes = pd.read_csv(REPO_ROOT / "pipeline" / "suspected_defects.csv")["code"]
    for code in defect_codes:
        invariants[f"flagged_rows_{code}"] = {
            "value": int(flagged_rows_by_code.get(code, 0)),
            "means": f"the number of released rows stage 06b flags as {code} changed: the defect list "
                     "(pipeline/suspected_defects.csv), the resolver, or the cells themselves moved",
        }
    macros = paper_macros()
    if macros is not None:
        for name, value in macros.items():
            invariants[MACRO_PREFIX + name] = {
                "value": value,
                "means": f"the paper macro \\{name} changed (out/analysis/paper_macros/stats.tex); the manuscript prints it",
            }
    return invariants


def collect_checksums() -> dict[str, dict]:
    """Hash every tracked output that is present, and note any that are missing."""
    checksums = {}
    for relative_path in CHECKSUMMED_OUTPUTS:
        path = OUTPUT_DIR / relative_path
        if path.exists():
            checksums[relative_path] = {"sha256": sha256_of(path),
                                        "bytes": path.stat().st_size}
        else:
            checksums[relative_path] = {"sha256": None, "bytes": None}
    return checksums


def capture() -> int:
    """Record the current outputs as the baseline everything else is judged against."""
    baseline = {"checksums": collect_checksums(), "invariants": compute_invariants()}
    BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
    BASELINE_PATH.write_text(json.dumps(baseline, indent=2, sort_keys=True) + "\n")

    print(f"captured baseline -> {BASELINE_PATH.relative_to(REPO_ROOT)}")
    print(f"  {len(baseline['checksums'])} file checksums")
    print(f"  {len(baseline['invariants'])} scientific invariants\n")
    for name, entry in baseline["invariants"].items():
        print(f"  {name:<34} {entry['value']}")
    print("\nCommit this file. It is the record of what 'correct' currently means.")
    return 0


def values_match(recorded, current) -> bool:
    """Compare exactly for counts, within FLOAT_TOLERANCE for area totals."""
    if isinstance(recorded, float) or isinstance(current, float):
        if recorded == 0:
            return abs(current) < FLOAT_TOLERANCE
        return abs(current - recorded) / abs(recorded) < FLOAT_TOLERANCE
    return recorded == current


def check() -> int:
    """Compare the current outputs against the baseline. Non-zero exit on drift."""
    if not BASELINE_PATH.exists():
        print(f"no baseline at {BASELINE_PATH.relative_to(REPO_ROOT)}")
        print("run: python tests/fingerprint.py --capture")
        return 2
    baseline = json.loads(BASELINE_PATH.read_text())

    # --- layer 1: are the bytes identical? ---------------------------------
    print("FILE CHECKSUMS")
    current_checksums = collect_checksums()
    changed_files = []
    for relative_path, recorded in baseline["checksums"].items():
        current = current_checksums.get(relative_path, {"sha256": None})
        if current["sha256"] is None:
            if relative_path in FROM_RAW_ONLY:
                print(f"  not built  {relative_path}  (fast path; `make all-from-raw` "
                      f"builds it)")
            elif relative_path in PAPER_FILES:
                print(f"  not built  {relative_path}  (`make paper` builds it)")
            else:
                print(f"  MISSING  {relative_path}")
                changed_files.append(relative_path)
        elif current["sha256"] != recorded["sha256"]:
            delta = current["bytes"] - (recorded["bytes"] or 0)
            print(f"  CHANGED  {relative_path}  ({delta:+,} bytes)")
            changed_files.append(relative_path)
        else:
            print(f"  same     {relative_path}")

    # --- layer 2: is the science still right? ------------------------------
    print("\nSCIENTIFIC INVARIANTS")
    current_invariants = compute_invariants()
    broken = []
    macros_built = paper_macros() is not None
    for name, recorded in baseline["invariants"].items():
        if name.startswith(MACRO_PREFIX) and not macros_built:
            continue                      # reported once, below
        if name not in current_invariants:
            # A macro the baseline has and stats.tex no longer defines.
            print(f"  FAIL  {name:<34} {recorded['value']} -> (no longer defined)")
            broken.append(name)
            continue
        current_value = current_invariants[name]["value"]
        if current_value is None and recorded["value"] is not None:
            # Only the geometry invariants can be None, and only because stage 09
            # was not run in this build. Not a regression.
            print(f"  not built  {name:<32} (run `make check-geometry`)")
        elif values_match(recorded["value"], current_value):
            # The column-list invariants (2026-12-16) hold a string.
            shown = (f"{current_value:,.4f}" if isinstance(current_value, float)
                     else f"{current_value:,}" if isinstance(current_value, int)
                     else str(current_value))
            print(f"  ok    {name:<34} {shown}")
        else:
            print(f"  FAIL  {name:<34} {recorded['value']} -> {current_value}")
            print(f"        {current_invariants[name]['means']}")
            broken.append(name)

    if not macros_built:
        print("  not built  the paper macros (out/analysis/paper_macros/stats.tex; `make paper` builds it)")
    new_macros = [n for n in current_invariants if n.startswith(MACRO_PREFIX) and n not in baseline["invariants"]]
    if new_macros:
        names = ", ".join(n.removeprefix(MACRO_PREFIX) for n in new_macros)
        print(f"  new   {len(new_macros)} macro(s) not in the baseline"
              + (f": {names}" if len(new_macros) <= 10 else " (re-capture after an intended change)"))

    print()
    if broken:
        print(f"{len(broken)} INVARIANT(S) BROKEN: {', '.join(broken)}")
        print("The dataset changed. Read the notes above before committing.")
        return 1
    if changed_files:
        print(f"{len(changed_files)} file(s) changed but every invariant holds.")
        print("Usually a formatting-only change (column order, float repr).")
        print("Confirm that is what you intended, then re-capture the baseline.")
        return 0
    print("OK — bytes identical and every invariant holds.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--capture", action="store_true",
                        help="record the current outputs as the baseline")
    args = parser.parse_args()
    return capture() if args.capture else check()


if __name__ == "__main__":
    sys.exit(main())
