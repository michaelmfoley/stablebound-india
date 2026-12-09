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
