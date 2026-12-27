# StableBound India — reproduction pipeline.
#
#   make all            from the archived intermediates (fast path, default)
#   make all-from-raw   the full chain from the raw Ministry downloads
#   make paper          every paper number, table and figure, from raw (about 50 min)
#   make verify         re-run every stage's diff against its reference
#   make check-geometry shapefile ids vs the lineage -- run before any map figure
#   make viewer         the two interactive pages: crop explorer (every base year; about 20 min the first time) and lineage explorer
#   make pages          publish the landing page and both viewers to the gh-pages branch for GitHub Pages
#
# Data location is resolved by pipeline/_paths.py, in this order:
#   --data-root  >  $STABLEBOUND_INDIA_DATA  >  .data_root
# Record it once per clone with `make data-root DATA=/path/to/deposit`; that is
# what lets a notebook opened in Jupyter find the data without any export.
#
# One environment runs everything -- see environment.yml. PY_RAW is retained
# only so a caller can still point stage 01 at a different interpreter; it
# defaults to the same one.
#
#   conda env create -f environment.yml && conda activate stablebound-india
#   make verify

#: The .py files that are jupytext-paired notebooks. Selected by the presence of
#: a `jupytext:` block in their header, so a new notebook is picked up
#: automatically and a plain CLI script is never converted.
NOTEBOOK_SOURCES := $(shell grep -l 'jupytext:' analysis/*.py figures/*.py 2>/dev/null)
#: Their .ipynb twins. Derived rather than globbed, so a stray notebook left in
#: the tree is never executed as if it were part of the build.
NOTEBOOKS       := $(NOTEBOOK_SOURCES:.py=.ipynb)

PY      ?= python
PY_RAW  ?= $(PY)
OUT     ?= out
#: The manuscript checkout (gitignored; its own repository, synced with Overleaf).
PAPER   ?= paper
PREP    := $(OUT)/05_model_inputs
AGG     := $(OUT)/06_stabilized

.PHONY: all figures all-from-raw verify check-geometry viewer pages notebooks misattribution paper fingerprint fingerprint-capture reference-capture clean clean-raw help data-root figures-check fonts

help:
	@grep -E '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) | sed 's/:.*## /\t/'

all: figures ## default: reproduce from archived intermediates

## --- setup -------------------------------------------------------------------

# Writes .data_root (gitignored). Every stage, every make target and every
# notebook kernel reads it when neither environment variable is set, so this is
# the one-time step after cloning and downloading the deposit.
data-root: ## record the data root for this clone: make data-root DATA=/path/to/deposit
	@test -n "$(DATA)" || { echo "usage: make data-root DATA=/path/to/deposit"; exit 2; }
	$(PY) pipeline/_paths.py --set "$(DATA)"

## --- fast path: from the archived intermediates -----------------------------

figures: $(AGG)/crop_stats_stabilized.csv ## harmonized statistics from intermediates

$(OUT)/03_admin_snapshots.csv: pipeline/03_build_snapshots.py
	$(PY) pipeline/03_build_snapshots.py --out $@

# Stage 02b assigns the CPCv2 codes and merges the crops that share one. It reads
# the canonical combined statistics when stage 02 has not been run, so `make all`
# and `make all-from-raw` both get coded crops.
$(OUT)/02b_crop_stats_coded.csv: pipeline/02b_apply_crop_codes.py
	$(PY) pipeline/02b_apply_crop_codes.py --out $@

$(OUT)/04_crop_stats_with_ids.csv: pipeline/04_attach_ids.py pipeline/_whole_year_rule.py $(OUT)/03_admin_snapshots.csv $(OUT)/02b_crop_stats_coded.csv
	$(PY) pipeline/04_attach_ids.py --snapshots $(OUT)/03_admin_snapshots.csv \
	      --stats $(OUT)/02b_crop_stats_coded.csv --out-dir $(OUT)

$(PREP)/crop_stats_long.csv: pipeline/05_prepare_model_inputs.py pipeline/_whole_year_rule.py $(OUT)/04_crop_stats_with_ids.csv
	$(PY) pipeline/05_prepare_model_inputs.py --stats $(OUT)/04_crop_stats_with_ids.csv --out-dir $(PREP)

# Stage 06 writes the package's long form (stats_aggregated.csv) and the stable
# boundaries; stage 06b turns the long form into the user-facing release file
# with crop / crop_code / indicator / unit columns, plus a wide convenience file.
$(AGG)/stats_aggregated.csv: pipeline/06_harmonize.py pipeline/_window.py $(PREP)/crop_stats_long.csv
	$(PY) pipeline/06_harmonize.py --prepared $(PREP) --out-dir $(AGG)

$(AGG)/crop_stats_stabilized.csv: pipeline/06b_release_format.py pipeline/_whole_year_rule.py $(AGG)/stats_aggregated.csv $(PREP)/crop_lookup.csv
	$(PY) pipeline/06b_release_format.py --agg-dir $(AGG) --lookup $(PREP)/crop_lookup.csv

$(PREP)/crop_lookup.csv: $(PREP)/crop_stats_long.csv
# Stage 05's list of the Whole Year rows dated at the second year, read by the ICRISAT and
# matched-event analyses (pipeline/_whole_year_rule.py, 2026-12-23).
$(PREP)/whole_year_rabi_dated.csv: $(PREP)/crop_stats_long.csv

## --- full path: from the raw Ministry downloads ------------------------------

all-from-raw: $(OUT)/02_crop_stats_merged.csv ## re-derive the statistics from raw, then harmonize
	$(MAKE) figures

$(OUT)/01_crop_stats_parsed.csv: pipeline/01_parse_raw_tables.py pipeline/_standardize.py
	$(PY_RAW) pipeline/01_parse_raw_tables.py --out $@

# _des_workbook.py, _combine.py, _standardize.py and _whole_year_rule.py are listed because
# stage 02 imports them (the last two added 2026-12-23), and
# an undeclared dependency is worse than a slow rebuild: editing the workbook's
# DISTRICT_MAPPING and re-running `make all-from-raw` silently produced the OLD
# output, because make saw nothing newer than the target.
$(OUT)/02_crop_stats_merged.csv: pipeline/02_merge_des_update.py pipeline/_des_workbook.py pipeline/_combine.py pipeline/_standardize.py pipeline/_whole_year_rule.py $(OUT)/01_crop_stats_parsed.csv
	$(PY) pipeline/02_merge_des_update.py --stats $(OUT)/01_crop_stats_parsed.csv --out-dir $(OUT)

## --- analyses ----------------------------------------------------------------

# Deliberately NOT part of `make all`: it answers a motivating question about
# the data rather than producing part of the product. It runs without
# --allow-duplicate-ids (stablebound issues #4/#5 are fixed) and its number is
# not provisional.
misattribution: ## naive-name-match misattribution (share of land area at the base year)
	$(PY) pipeline/08_misattribution.py

# Everything the paper's numbers, tables and figures come from, in dependency order, every step
# rerun unconditionally (the file prerequisites above do not list every input, so only an
# unconditional run is trustworthy). Steps that cache results (the BEAST posteriors) reuse them
# only when the stamped input hashes match the current data. Each notebook's .py runs as a
# script: the .ipynb twins are never converted or executed here, so edits made in Jupyter are
# never overwritten. 07 runs --strict: a missing input stops the build instead of dropping
# macros. Nothing is written into the paper checkout; the last step only reports which
# generated files differ from $(PAPER)/section_tex/ (copy them by hand, through Overleaf).
#
# Each analysis/<name>.py writes to out/analysis/<name>/, each figures/<name>.py to
# out/figures/<name>/ and tools/shapefile_vintage.py to out/tools/shapefile_vintage/; the four
# tables are in their scripts' folders (PAPER_TABLES below). README.md's figure map says which
# script makes which paper figure.
#
# adaptive_coarsening rebuilds the adaptive-coarsening counts, seeded, on the 1998 window and
# base (2026-12-17, base-1998 branch; until then the figure read a frozen 1997-2022 table,
# now archive/analysis/adaptive/breakpoint_counts_1997_2022.csv). The Rajasthan figure is a Keynote composite of
# stable_boundary_map and rajasthan_merge_schematic, and the viewer figure a screenshot;
# both are assembled by hand.
#
# About 50 minutes from an empty out/ (measured 2026-12-16; most of it BEAST in breakpoint_sensitivity and the
# 26 stage-06 runs of base_year_tradeoff).
#: Each generated table, as its path under out/ (the paper keeps them in section_tex/ by file name).
PAPER_TABLES := analysis/paper_macros/stats.tex analysis/paper_macros/crop_table.tex \
                analysis/icrisat_comparison/icrisat_table.tex analysis/national_comparison/faostat_table.tex

paper: export MPLBACKEND = Agg
paper: ## rebuild every paper number, table and figure from the raw downloads (about 50 min)
	@$(PY) -c "import stablebound" 2>/dev/null || { echo "make paper: '$(PY)' cannot import stablebound; activate the stablebound-india environment or pass PY=..."; exit 2; }
	@# --- the product (stages 01-06b) and the checks and analyses that read it ---
	$(PY_RAW) pipeline/01_parse_raw_tables.py --out $(OUT)/01_crop_stats_parsed.csv
	$(PY)     pipeline/02_merge_des_update.py --stats $(OUT)/01_crop_stats_parsed.csv --out-dir $(OUT)
	$(PY)     pipeline/02b_apply_crop_codes.py --out $(OUT)/02b_crop_stats_coded.csv
	$(PY)     pipeline/03_build_snapshots.py --out $(OUT)/03_admin_snapshots.csv
	$(PY)     pipeline/04_attach_ids.py --snapshots $(OUT)/03_admin_snapshots.csv \
	          --stats $(OUT)/02b_crop_stats_coded.csv --out-dir $(OUT)
	$(PY)     pipeline/05_prepare_model_inputs.py --stats $(OUT)/04_crop_stats_with_ids.csv --out-dir $(PREP)
	$(PY)     pipeline/06_harmonize.py --prepared $(PREP) --out-dir $(AGG)
	$(PY)     pipeline/06b_release_format.py --agg-dir $(AGG) --lookup $(PREP)/crop_lookup.csv
	$(PY)     pipeline/09_check_geometry_ids.py --out-dir $(OUT)/09_geometry_ids --strict
	$(PY)     pipeline/08_misattribution.py
	@# --- the analyses ---
	$(PY) tools/shapefile_vintage.py --preset geolocet
	$(PY) tools/shapefile_vintage.py --preset gadm41
	$(PY) tools/shapefile_vintage.py --preset gaul2025
	$(PY) analysis/icrisat_comparison.py
	$(PY) analysis/national_comparison.py
	$(PY) analysis/breakpoint_attribution.py
	$(PY) figures/breakpoint_enrichment.py
	$(PY) analysis/breakpoint_sensitivity.py
	$(PY) analysis/matched_event_breakpoints.py
	$(PY) analysis/base_year_tradeoff.py
	$(PY) analysis/adaptive_coarsening.py
	@# --- the figures ---
	$(PY) figures/case_study_amritsar.py
	$(PY) figures/data_coverage.py
	$(PY) figures/chhattisgarh_lineage_network.py
	$(PY) figures/split_overview_map.py
	$(PY) figures/adaptive_coarsening_rate.py
	$(PY) figures/stable_boundary_map.py
	$(PY) figures/base_year_tradeoff_plot.py
	$(PY) figures/rajasthan_merge_schematic.py
	@# --- the macros and the crop table, then what differs from the paper checkout ---
	$(PY) analysis/paper_macros.py --strict
	@if [ -d "$(PAPER)/section_tex" ]; then \
	  for f in $(PAPER_TABLES); do \
	    name=$$(basename $$f); \
	    if cmp -s "$(OUT)/$$f" "$(PAPER)/section_tex/$$name"; then echo "  same     $$name"; \
	    else echo "  DIFFERS  $$name  ($(OUT)/$$f vs $(PAPER)/section_tex/$$name)"; fi; \
	  done; \
	else echo "make paper: no $(PAPER)/section_tex/ to compare with"; fi

notebooks: ## regenerate the .ipynb twins one-way and execute them headless
	@# Only the jupytext-PAIRED files. analysis/national_cross_validation.py (a module of
	@# loaders) and upag_portal_comparison.py (an argparse CLI) are not notebooks; converting them
	@# produces a notebook whose first cell dies on the kernel's own -f argument.
	$(PY) -m jupytext --to ipynb $(NOTEBOOK_SOURCES)
	MPLBACKEND=Agg $(PY) -m nbconvert --to notebook --execute --ExecutePreprocessor.timeout=1800 \
	  --output-dir out/executed $(NOTEBOOKS)

# The .py files are the committed source and the .ipynb are GENERATED from them,
# one way. `--to ipynb`, never `--sync`.
#
# `jupytext --sync` is bidirectional: it takes whichever twin has the newer
# mtime as the source. An .ipynb left open in Jupyter is almost always newer
# than the .py, so `--sync` silently overwrites the source with the notebook --
# which once reintroduced a hard-coded, wrong start year that _window.py exists
# to make impossible.
#
# The .ipynb are gitignored, so regenerating them loses nothing.

## --- verification ------------------------------------------------------------

# The explorer offers every base year from BASE_YEAR to RELEASE_END (pipeline/_window.py).
# The release base year is $(AGG) itself; every later base year needs its own stage 06
# run, into $(VBASES)/<year>/ (about 50 s each, about 20 minutes for all 24 when none is
# current; about 150 MB each on disk). A base year is rerun when its output is missing
# or older than stage 06's inputs, the same ones the $(AGG) rule above depends on. The
# explorer itself then builds in seconds.
VBASES  := $(OUT)/viewer/bases
viewer: ## build the self-contained interactive crop explorer (every base year)
	@for b in $$($(PY) -c 'import sys; sys.path.insert(0, "pipeline"); from _window import BASE_YEAR, RELEASE_END; print(*range(BASE_YEAR + 1, RELEASE_END + 1))'); do \
	  f=$(VBASES)/$$b/stats_aggregated.csv; \
	  if [ ! -f $$f ] || [ $(PREP)/crop_stats_long.csv -nt $$f ] || [ pipeline/06_harmonize.py -nt $$f ] || [ pipeline/_window.py -nt $$f ]; then \
	    echo "stage 06, base year $$b"; mkdir -p $(VBASES)/$$b; \
	    $(PY) pipeline/06_harmonize.py --prepared $(PREP) --base-year $$b --out-dir $(VBASES)/$$b \
	          --manifest $(VBASES)/$$b/manifest.json > $(VBASES)/$$b.log 2>&1 \
	      || { echo "stage 06 failed for base year $$b; see $(VBASES)/$$b.log"; exit 1; }; \
	  fi; \
	done
	$(PY) viewer/build_viewer.py --bases-dir $(VBASES)
	$(PY) viewer/build_lineage_explorer.py --out $(OUT)/viewer/lineage_explorer.html

# GitHub Pages serves the gh-pages branch as a static site. The site is
# the landing page (index.html), crops.html, lineage.html and .nojekyll, rebuilt as a
# single parentless commit each time (see viewer/publish_pages.sh). Pushing is
# a separate, deliberate step.
pages: viewer ## write the landing page and both viewers to the gh-pages branch (then: git push --force origin gh-pages)
	PY=$(PY) viewer/publish_pages.sh out/viewer/stable_boundary_viewer.html gh-pages

# Every paper figure at the width it is placed at, at 300 dpi, plus a contact
# sheet at print scale for an eye check (out/figures/_contact_sheet/contact_sheet.png).
figures-check: ## check rendered figure widths/dpi and build the contact sheet
	$(PY) -m pytest tests/test_figure_dims.py -q
	$(PY) figures/_contact_sheet.py

# macOS ships Avenir Next as one .ttc that matplotlib reads as Bold only; this
# splits it into per-face files under figures/_fonts (gitignored). Once per machine.
fonts: ## split the system Avenir Next collection so matplotlib can pick weights (macOS)
	$(PY) figures/_plot_config.py --split-fonts

# --strict: every referential-integrity check passes (0 violating ids, 0 orphaned
# lineage units, 0 km2 in the wrong stable group), so a regression should FAIL
# the build rather than print and continue.
check-geometry: ## referential integrity: shapefile ids vs the lineage (strict)
	$(PY) pipeline/09_check_geometry_ids.py --out-dir $(OUT)/09_geometry_ids --strict

# A fast check that the outputs still hold the numbers they held before. Run it
# before and after any edit -- including an edit meant to be purely cosmetic,
# since a rename that lands on a column string moves data without erroring.
# `make fingerprint-capture` re-records the baseline; only do that when a number
# was MEANT to change, and say why in the commit message.
fingerprint: ## check the outputs against tests/fingerprint_baseline.json
	$(PY) tests/fingerprint.py

fingerprint-capture: ## re-record the baseline (only after an intended change)
	$(PY) tests/fingerprint.py --capture

reference-capture: ## rebuild data/deposit/, the published copy --compare reads (after an accepted change)
	rm -rf data/deposit
	$(PY) package_deposit.py --out data/deposit --skip-raw

# What `verify` asserts: the final `fingerprint` fails on any change to the
# checksummed outputs or the named quantities in tests/fingerprint_baseline.json.
# That is the gate.
#
# What the `--compare` steps do (stages 02, 03, 04, 06): diff each stage's output
# against the published copy of it in the deposit, years <= RELEASE_END. In the
# working tree that is the local build in data/deposit/ (`make reference-capture`).
# With unchanged code and inputs every count is zero; a nonzero count says what
# moved. They PRINT and always exit 0, so read them.
verify: check-geometry ## rebuild every stage, compare with the published copy, then fingerprint
	$(PY_RAW) pipeline/01_parse_raw_tables.py --out $(OUT)/01_crop_stats_parsed.csv
	$(PY)     pipeline/02_merge_des_update.py --stats $(OUT)/01_crop_stats_parsed.csv --out-dir $(OUT) --compare
	$(PY)     pipeline/02b_apply_crop_codes.py --out $(OUT)/02b_crop_stats_coded.csv
	$(PY)     pipeline/03_build_snapshots.py --out $(OUT)/03_admin_snapshots.csv --compare-legacy
	$(PY)     pipeline/04_attach_ids.py --snapshots $(OUT)/03_admin_snapshots.csv \
	          --stats $(OUT)/02b_crop_stats_coded.csv --out-dir $(OUT) --compare
	$(PY)     pipeline/05_prepare_model_inputs.py --stats $(OUT)/04_crop_stats_with_ids.csv --out-dir $(PREP)
	$(PY)     pipeline/06_harmonize.py --prepared $(PREP) --out-dir $(AGG) --compare
	$(PY)     pipeline/06b_release_format.py --agg-dir $(AGG) --lookup $(PREP)/crop_lookup.csv
	$(PY)     pipeline/09_check_geometry_ids.py --out-dir $(OUT)/09_geometry_ids
	$(PY)     tests/fingerprint.py

clean: ## remove derived outputs, keeping the expensive raw parse
	rm -rf $(PREP) $(AGG) $(OUT)/03_admin_snapshots.csv $(OUT)/04_crop_stats_with_ids.csv $(OUT)/02b_crop_stats_coded.csv \
	       $(OUT)/04_matching $(OUT)/manifest.json

clean-raw: clean ## also remove the raw parse (~2.5 min to rebuild)
	rm -f $(OUT)/01_crop_stats_parsed.csv $(OUT)/02_crop_stats_merged.csv
