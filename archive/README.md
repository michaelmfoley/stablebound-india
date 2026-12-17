# archive/

Scripts and notebooks that are no longer on the paper or build path. They are kept, not
deleted, so the history of what was used stays readable; nothing here is run by the
Makefile or the tests.

- `fig10_national_table.py` (retired 2026-12-09): the combined national comparison table
  drawn as a figure (`NationalComparisonTable.png`), ICRISAT and FAOSTAT side by side, read
  from `out/cross_validation/national_comparison.csv`. Retired because the 2026-11-22
  comparison split replaced it with two typeset tables (`out/icrisat_table.tex` from
  `analysis/icrisat_comparison.py`, `out/faostat_table.tex` from
  `analysis/national_comparison.py`), and the CSV no longer carries the columns it drew
  (`icrisat_district_r`, the ICRISAT letters, `faostat_shift_helps`). Its headers carry the
  edits made in Jupyter on 2026-11-06, ported before the move.

## Retired in the 2026-12 repository cleanup

Files below keep their original folder under `archive/` (for example `analysis/case_audit.py`
is now `archive/analysis/case_audit.py`). None of them produces a number, table or figure in
the paper; the reason column says what each did instead. "Last changed" is the last commit
that edited the file at its original path. To bring one back, move it home, for example
`git mv archive/analysis/case_audit.py analysis/`; it may then need the outputs or paths it
read at that commit.

| original path | retired | what it did, and why it is retired | read | last changed |
|---|---|---|---|---|
| `analysis/state_source_comparison.py` | 2026-12-16 | compared our state totals with the Ministry's state tables (ASG PDFs) and state-government figures; diagnostic, not in the paper. Cannot be rerun as kept: the state-government figures' saved source files lived in a session's temporary folder and are gone. Its four candidate source defects are now in `pipeline/suspected_defects.csv` | stage 04, `data/ministry_state_estimates/raw/`, `out/state_sources/state_gov/results*.json` | `2093c18` (2026-12-09) |
| `analysis/case_audit.py` | 2026-12-16 | 33 hand-picked viewer cases, each with a hand-written verdict; diagnostic, not in the paper. Reads columns the release dropped on 2026-12-16 (`n_constituents`, `completeness`, `late_reporting`), so it would need adapting to run | stages 01-06, ICRISAT, FAOSTAT, UPAG, `national_cross_validation` loaders | `8c96308` (2026-09-05) |
| `analysis/adaptive/_build_adaptive_notebook.py` | 2026-12-16 | generated the notebook that built the adaptive-coarsening polygons and `analysis/adaptive/breakpoint_counts_1997_2022.csv`; could not run (paths into the old package, a retired kernel). Replaced by `analysis/adaptive_coarsening.py` (seeded) | the old package's India outputs | `37a87de` (2026-10-28) |
| `figures/icrisat_seam_maps.py` | 2026-12-16 | diagnostic maps of the ICRISAT extension's seam; not paper figures. The extension itself is retired with it (Michael, 2026-12-09) | `out/09_extension_apportioning/numbers.json`, `breakpoint_comparisons` outputs, ICRISAT shapefile | `2093c18` (2026-12-09) |
| `tools/prepare_inputs.py` | 2026-12-16 | an older duplicate of stage 05 that reads the February 2025 statistics file; nothing reads its output (`tools/_prepared/`), and its Whole Year de-duplication keys on calendar year, the error stage 05 corrects | `data/upag_des_full/ag_stats_combined_fnid.csv`, the lineage | `0e72fd9` (2026-11-19) |
| `lineage/lineage_files/` (16 workbooks) | 2026-12-16 | working records from building the lineage; nothing in this repository or in stablebound reads them. The three tables the lineage is loaded from stay in `lineage/lineage_files/` (`ADM2_LINEAGE_NEW_IDS_complete.xlsx`, `ADM1_LINEAGE.xlsx`, `NAME_CHANGE_LOG.xlsx`). Archived: `ADM1_ID_MAPPING`, `ADM2_ID_MAPPING`, `ADM2_LINEAGE`, `ADM2_LINEAGE_FINAL`, `ADM2_LINEAGE_NEW_IDS_` 2000, 2003, 2007, 2011, 2013, 2014, 2018, 2019, 2022, 2024 and `_staging`, `ALIAS_LIST` (all `.xlsx`) | — | `abf665d` (2026-11-05) |
| `lineage/admin_snapshots/` (69 files) | 2026-12-16 | district lists per year written before stage 03 rebuilt the series from the corrected lineage (February 2026): `admin_snapshot_1992.csv`, `admin_snapshot_<year>_test.csv` and `snapshot_update_<year>.csv` for 1992-2025 (34 each). They predate the lineage fixes in `lineage/fixes/` and disagree with it (2025: 776 districts against 778). The published snapshots are stage 03's `out/03_admin_snapshots.csv`. The 1991 baseline the lineage starts from is not archived | — | `abf665d` (2026-11-05) |
