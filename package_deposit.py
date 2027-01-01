"""Assemble the Zenodo deposit: everything a reproduction run needs, and nothing else.

The repository holds code; the deposit holds data. A researcher clones the repo,
downloads the deposit, records it with ``make data-root DATA=<deposit>``, and runs ``make``.

In the authors' working tree those inputs are distributed across several
directories (the hand-authored lineage, the raw statistics downloads, the prepared
shapefile, the cached posteriors). This script copies them into the flat layout that
``pipeline/_paths.py`` calls ``deposit`` and writes a checksum manifest.

**This script only copies and never moves or deletes.** The working tree is untouched.

    python package_deposit.py --out ~/zenodo_stablebound_india
    python package_deposit.py --out /tmp/dep --skip-raw     # intermediates only

Verify a deposit someone else built:

    python package_deposit.py --out /path/to/deposit --verify-only
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "pipeline"))
from _paths import path_for, resolve_root, sha256  # noqa: E402
from _paths import OUTSIDE_FILES, SHIPPED_RESULTS  # noqa: E402

#: (logical name, destination, required). Destination mirrors _DEPOSIT in _paths.py.
ITEMS = [
    ("lineage_adm2",     "intermediates/lineage_adm2.xlsx",                 True),
    ("lineage_adm1",     "intermediates/lineage_adm1.xlsx",                 True),
    ("name_change_log",  "intermediates/name_changes.xlsx",                 True),
    ("baseline_1991",    "intermediates/baseline_1991.csv",                 True),

    ("crop_codes",       "intermediates/cpcv2_crosswalk_IN.csv",          True),
    # The modern boundary shapefile ships as a PRODUCT, under products/ rather
    # than intermediates/, because the manuscript names it among the boundary
    # products archived at the DOI. It is deliberately NOT added to _DEPOSIT in
    # pipeline/_paths.py: `path_for("modern_shapefile")` keeps resolving to the
    # repo copy (_IN_REPO), so the pipeline and the figures still read exactly
    # one canonical file and cannot drift from a second. The deposit copy is for
    # a reader who wants the data without running anything.
    ("modern_shapefile",  "products/India_modern_with_ids.geojson",         True),
    # The two external reference tables the cross-validation analyses read. They
    # are NOT inputs to the product -- nothing in pipeline/ touches them -- but
    # analysis/national_comparison.py require()s them, and without them it cannot
    # run from the deposit at all.
    ("icrisat_cropkey",  "intermediates/harveststat_to_icrisat_cropkey.csv", False),
    ("faostat_qcl",      "intermediates/faostat_qcl_IN.csv",                 False),
]
#: Intermediates produced by THIS pipeline, copied from out/ rather than resolved
#: through _paths.
#:
#: The logical names `stats_combined` and `stats_fnid` resolve, under the working-tree
#: layout, to the LEGACY files in data/india/statistics/, which do not carry the
#: Source Year column that stage 05 of `make all` reads; the files below are stage 02's
#: and stage 04's real outputs.
#:
#: These are YEAR-FILTERED on copy (see pipeline/_window.py), on the column named in
#: the fourth field. "Year" is the harvest year: rows after RELEASE_END are dropped.
#: "Source Year" is the agricultural year ("2022-23"): rows whose agricultural year
#: starts after RELEASE_END are dropped, so the two statistics files keep all of
#: 2022-23, including its Rabi and Summer rows, whose harvest year is 2023. Stage 05
#: needs them: it drops a Whole Year row that duplicates the seasonal rows of the same
#: agricultural year, and with those rows cut it cannot see the duplicate.
PIPELINE_OUTPUTS = [
    ("out/02_crop_stats_merged.csv",   "intermediates/02_crop_stats_merged.csv",   True,  "Source Year"),
    ("out/04_crop_stats_with_ids.csv", "intermediates/04_crop_stats_with_ids.csv", True,  "Source Year"),
    # The relationship-table products the manuscript's Data Records table lists:
    # the per-year administrative snapshots and the name-to-id crosswalk with
    # the match rule that resolved each name.
    ("out/03_admin_snapshots.csv",     "intermediates/03_admin_snapshots.csv",     True,  None),
    ("out/04_matching/match_log.csv",  "intermediates/04_matching/match_log.csv",  True,  None),
    ("out/04_matching/unmatched.csv",  "intermediates/04_matching/unmatched.csv",  True,  None),
    ("out/04_matching/code_map.csv",   "intermediates/04_matching/code_map.csv",   True,  None),
    # The partial harvest years. The release is RELEASE_START..RELEASE_END (1998-2022); the
    # incomplete years outside it (1997, 2023, 2024) ship as reported, flagged, under
    # supplementary/ and outside products/. Copied whole: no year filter, since these rows are
    # the years outside the window.
    ("out/05_model_inputs/crop_stats_partial_years.csv", "supplementary/crop_stats_partial_years.csv", True, None),
    # The Whole Year rule's evidence: the state-crops whose Whole Year rows are dated at the second year of their agricultural year,
    # with the filings behind each. Copied whole. It documents the `whole_year_dated_as_rabi`
    # code in the products' `notes` column.
    ("out/02_diagnostics/whole_year_rabi_dating.csv", "supplementary/whole_year_rabi_dating.csv", True, None),
    ("out/05_model_inputs/dropped_whole_year.csv", "supplementary/dropped_whole_year.csv", True, None),
    # The adaptive-coarsening counts.
    # The appendix figure and its macros read these; analysis/adaptive_coarsening.py writes them,
    # seeded, on the 1998-2022 window. provenance.json carries the
    # seed, settings and the sha256 of each input, and no paths.
    ("out/analysis/adaptive_coarsening/breakpoint_counts.csv", "adaptive/breakpoint_counts.csv", True, None),
    ("out/analysis/adaptive_coarsening/provenance.json",      "adaptive/provenance.json",      True, None),
]

#: What external/README.txt says: the five files that do not ship, and what a run
#: does without them. Filled in from pipeline/_paths.py's OUTSIDE_FILES and SHIPPED_RESULTS.
EXTERNAL_README = """\
Files this deposit does not contain, and how a run works without them.

Five inputs to the paper's comparisons do not ship here. Three are public downloads (ICRISAT's
statistics, GADM 4.1 and GAUL 2025); ICRISAT's 1966 district boundaries and its documentation
of the apportioned data are not publicly distributed. To recompute the steps that use them,
put the files in this folder under the names below. A file whose sha256 differs from the one
listed still runs, with a warning: its results may differ from the paper's.
A shapefile (.shp) needs its companion files (.shx, .dbf, .prj, .cpg) beside it here.

{files}
Without them, `make paper` runs every other step and, for each step that needs a missing file,
uses that step's results as shipped in results/ (checked against MANIFEST.json), and says so at
the end. The steps, and the results each uses:

{steps}"""

#: The documentation that ships in docs/: frozen copies of the
#: repository's own files, so the deposit carries the documentation that matches its data.
#: (source in this repo, destination in the deposit)
DOCS = [
    ("README.md",                      "docs/README.md"),
    ("docs/REFERENCE.md",              "docs/REFERENCE.md"),
    ("docs/GETTING_STARTED.md",        "docs/GETTING_STARTED.md"),
    ("pipeline/suspected_defects.csv", "docs/suspected_defects.csv"),
]
#: docs/LICENSE.txt. The data licence; the code's MIT licence is in the repository. The wording
#: on the boundary file follows the manuscript's Data availability statement.
DATA_LICENSE = """\
The data in this deposit are released under the Creative Commons Attribution 4.0 International
licence (CC BY 4.0): https://creativecommons.org/licenses/by/4.0/

The district boundary file (products/India_modern_with_ids.geojson) is primarily derived from
Geolocet (https://geolocet.com) and is redistributed with the company's permission. India's
northern national boundary in that file is taken from geoBoundaries.

The code that produced these files is released under the MIT License, in the repository:
https://github.com/michaelmfoley/stablebound-india
"""

#: What supplementary/README.txt says. Written beside the file so it travels with it.
SUPPLEMENTARY_README = """\
crop_stats_partial_years.csv -- Not part of the StableBound-India dataset.

The district statistics for the harvest years outside the released window ({start}-{end}),
which are incomplete in the source. 1997 has no Rabi or Summer (agricultural year 1996-97 is
not covered), and the years after {end} lack seasons the source does not yet reach. Each row's
`notes` lists the seasons with no rows in that year.

The rows are as reported, by district id (unit_id), and are not stabilized. They are not on
any stable boundary, and a district id here refers to that year's district. Columns: unit_id,
year (harvest year), season, variable, value, notes. 

whole_year_rabi_dating.csv -- documents how the dataset dates some Whole Year rows.

A Whole Year row has no season and is dated at the first calendar year of its agricultural
year, except where its state files the crop almost only as Rabi or Summer. Those rows are dated at
the second year, the harvest year, like the state's Rabi rows, and carry the code
`whole_year_dated_as_rabi` in the `notes` column of the files in products/ and of the
district file. This file lists every such state-crop, one row each: Admin 1 (state, as
reported), Source crop, whole_year_rows and whole_year_area_ha (its Whole Year rows, all
years), n_years (agricultural years with seasonal planted area whose harvest year is in
{start}-{end}) and min_share (the lowest yearly share of that seasonal area in Rabi or
Summer).

dropped_whole_year.csv -- the only source values the dataset removes.

Where a district reports a crop both for the whole year and by season in the same agricultural
year, the seasonal rows are kept and the Whole Year row is dropped. This file lists every dropped
row, one row per district, crop, agricultural year and variable: unit_id (district id), year
(harvest year), season (always Whole Year), ag_year, variable, whole_year_value (the dropped
value), sub_season_total (the sum of the seasonal rows kept instead) and agrees_within_1pct
(whether the two agree within 1%). The column _has_sub is true on every row (seasonal rows exist).
"""


def copy_year_filtered(src: Path, dst: Path, year_column: str, last_year: int, dry: bool) -> int:
    """Copy a CSV keeping only rows with ``year_column <= last_year``.

    For ``Source Year`` (an agricultural year such as "2022-23") the year compared is
    the one the agricultural year starts in.

    Returns the size written (0 on a dry run). Reads in chunks: two of these
    files are over 100 MB.
    """
    import pandas as pd  # local import: the deposit builder is otherwise pandas-free

    if dry:
        return src.stat().st_size
    dst.parent.mkdir(parents=True, exist_ok=True)
    first = True
    kept = dropped = 0
    for chunk in pd.read_csv(src, chunksize=200_000, low_memory=False, dtype=str):
        values = chunk[year_column]
        if year_column == "Source Year":
            values = values.str[:4]
        years = pd.to_numeric(values, errors="coerce")
        keep = years <= last_year
        kept += int(keep.sum()); dropped += int((~keep).sum())
        chunk[keep].to_csv(dst, index=False, mode="w" if first else "a", header=first)
        first = False
    print(f"          ({kept:,} rows kept, {dropped:,} rows after {last_year} dropped)")
    return dst.stat().st_size

#: The published PRODUCTS, copied wholesale from this pipeline's out/.
#:
#: The manuscript's availability statement says the stabilized crop dataset and
#: the precomputed stable boundaries are archived at the DOI; these are those files.
#:
#: The whole directory ships rather than a curated list. Everything in it is
#: derived from the released dataset and describes it -- the stable boundaries,
#: the stabilized statistics (tidy and wide), the package's long form, the
#: unit_id -> stable_id remap, the completeness report, the name history -- and
#: a hand-kept subset would drift the first time a stage gained an output.
PIPELINE_OUTPUT_TREES = [
    ("out/06_stabilized", "products", True),
]
#: Files under a shipped tree that are analysis by-products, not products.
#: stats_aggregated.csv is the package's own long form, which stage 06b rewrites into the
#: released long and wide files, so it does not ship.
TREE_EXCLUDE = {"crop_stats_long_release_window.csv", "stats_aggregated.csv"}
#: The stable boundaries, one file per base year 1998-2022, go to their own folder,
#: products/stable_boundaries/, so the statistics and the other product files are not
#: lost among 25 geometry files. Matched by name: stable_<four-digit year>.geojson.
TREE_SUBFOLDERS = [(re.compile(r"^stable_\d{4}\.geojson$"), "stable_boundaries")]


def tree_destination(rel: Path) -> Path:
    """Where a file at `rel` inside a shipped tree goes, relative to the tree's destination."""
    for pattern, folder in TREE_SUBFOLDERS:
        if pattern.match(rel.name):
            return Path(folder) / rel
    return rel

#: Directories copied wholesale.
TREES = [
]
#: Files taken from a directory by name.
TREE_FILES = [
    ("beast_posteriors", "posteriors", [
        "breakpoints_naive_area_per_crop.csv",
        "breakpoints_stable_seasonal_area_per_crop.csv",
        "_provenance.json",          # the seed and missing-value mode behind them; without it a
                                     # deposit-layout run reports the posteriors as unseeded
    ]),
]
#: Shapefile sidecars — a .shp alone is useless.
SHP_SIDECARS = (".dbf", ".shx", ".prj", ".cpg", ".qix", ".sbn", ".sbx")


def copy_one(src: Path, dst: Path, dry: bool) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dry:
        shutil.copy2(src, dst)
    return src.stat().st_size


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", help="source tree; defaults to the usual resolution")
    ap.add_argument("--out", required=True, help="deposit directory to build")
    ap.add_argument("--skip-raw", action="store_true",
                    help="omit the raw .xls tables (~360 MB). The deposit then "
                         "supports `make all` but not `make all-from-raw`.")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verify-only", action="store_true",
                    help="check an existing deposit against its own MANIFEST.json")
    args = ap.parse_args()

    out = Path(args.out).expanduser().resolve()
    man_path = out / "MANIFEST.json"

    if args.verify_only:
        if not man_path.exists():
            raise SystemExit(f"no MANIFEST.json in {out}")
        man = json.loads(man_path.read_text())
        bad, missing = [], []
        for rel, rec in man["files"].items():
            p = out / rel
            if not p.exists():
                missing.append(rel)
            elif sha256(p) != rec["sha256"]:
                bad.append(rel)
        print(f"deposit {out}\n  {len(man['files'])} files in manifest")
        print(f"  missing:  {len(missing)}"); [print(f"    {m}") for m in missing[:10]]
        print(f"  modified: {len(bad)}");     [print(f"    {b}") for b in bad[:10]]
        if missing or bad:
            return 1
        print("  all files present and unmodified")
        return 0

    root, layout = resolve_root(args.data_root)
    if layout != "crops":
        raise SystemExit(f"source must be the working tree, not a deposit (got {layout})")
    print(f"source: {root}\ntarget: {out}{'  (dry run)' if args.dry_run else ''}\n")

    files: dict[str, dict] = {}
    total = 0
    for name, rel, required in ITEMS:
        src = path_for(name, root, layout)
        if not src.exists():
            print(f"  {'MISSING ' if required else 'skip    '}{name}: {src}")
            if required:
                raise SystemExit(f"required input absent: {name} -> {src}")
            continue
        total += copy_one(src, out / rel, args.dry_run)
        print(f"  copied  {rel}")
        if src.suffix == ".shp":
            for ext in SHP_SIDECARS:
                side = src.with_suffix(ext)
                if side.exists():
                    total += copy_one(side, (out / rel).with_suffix(ext), args.dry_run)
                    print(f"  copied  {Path(rel).with_suffix(ext)}  (sidecar)")

    # The description that lets stablebound load the four lineage files above as
    # published (Lineage.from_folder). Derived from the master's
    # lineage/stablebound.json with the deposit's file names, so it can never
    # state different facts about India than the master does.
    from _lineage import deposit_description  # noqa: E402  (imports stablebound lazily)
    desc = deposit_description(root, layout, {name: rel for name, rel, _req in ITEMS})
    desc_rel = "intermediates/stablebound.json"
    if not args.dry_run:
        (out / desc_rel).parent.mkdir(parents=True, exist_ok=True)
        (out / desc_rel).write_text(json.dumps(desc, indent=2, ensure_ascii=False) + "\n",
                                    encoding="utf-8")
    print(f"  wrote   {desc_rel}  (from lineage/stablebound.json)")

    # This pipeline's own outputs, from out/. See PIPELINE_OUTPUTS on why these
    # cannot go through path_for.
    repo_root = Path(__file__).resolve().parent
    sys.path.insert(0, str(repo_root / "pipeline"))
    from _window import RELEASE_END  # noqa: E402
    for rel_src, rel_dst, required, year_column in PIPELINE_OUTPUTS:
        src = repo_root / rel_src
        if not src.exists():
            print(f"  {'MISSING ' if required else 'skip    '}{rel_src}: {src}")
            if required:
                raise SystemExit(
                    f"required pipeline output absent: {src}\n"
                    "  run `make all-from-raw` and `make notebooks` before packaging.")
            continue
        if year_column:
            total += copy_year_filtered(src, out / rel_dst, year_column, RELEASE_END, args.dry_run)
            limit = (f"agricultural years up to {RELEASE_END}-{(RELEASE_END + 1) % 100:02d}"
                     if year_column == "Source Year" else f"harvest years up to {RELEASE_END}")
            print(f"  copied  {rel_dst}  (from this pipeline's out/, {limit})")
        else:
            total += copy_one(src, out / rel_dst, args.dry_run)
            print(f"  copied  {rel_dst}  (from this pipeline's out/)")
    from _window import RELEASE_START  # noqa: E402
    if not args.dry_run:
        (out / "supplementary").mkdir(parents=True, exist_ok=True)
        (out / "supplementary" / "README.txt").write_text(
            SUPPLEMENTARY_README.format(start=RELEASE_START, end=RELEASE_END), encoding="utf-8")
    print("  wrote   supplementary/README.txt")

    # Documentation: see DOCS and DATA_LICENSE above.
    for rel_src, rel_dst in DOCS:
        total += copy_one(repo_root / rel_src, out / rel_dst, args.dry_run)
        print(f"  copied  {rel_dst}")
    if not args.dry_run:
        (out / "docs").mkdir(parents=True, exist_ok=True)
        (out / "docs" / "LICENSE.txt").write_text(DATA_LICENSE, encoding="utf-8")
    print("  wrote   docs/LICENSE.txt")

    # Shipped results: the outputs of the steps that need a file this deposit does not
    # contain, so `make paper` runs from the deposit alone. Copied from out/ to
    # results/<same path>; listed in pipeline/_paths.py.
    for step, rels in SHIPPED_RESULTS.items():
        for rel in rels:
            src = repo_root / "out" / rel
            if not src.exists():
                raise SystemExit(f"shipped result absent: {src}\n  run `make paper` before packaging.")
            total += copy_one(src, out / "results" / rel, args.dry_run)
        print(f"  copied  results/  ({len(rels)} files of {step})")
    if not args.dry_run:
        (out / "external").mkdir(parents=True, exist_ok=True)
        files_text = "".join(
            f"{path_for(name, out, 'deposit').relative_to(out)}\n  {info['what']}\n"
            f"  source: {info['source']}\n  sha256: {info['sha256']}\n\n"
            for name, info in OUTSIDE_FILES.items())
        steps_text = "".join(f"{step}\n" + "".join(f"  results/{rel}\n" for rel in rels)
                             for step, rels in SHIPPED_RESULTS.items())
        (out / "external" / "README.txt").write_text(
            EXTERNAL_README.format(files=files_text, steps=steps_text), encoding="utf-8")
    print("  wrote   external/README.txt")

    for name, rel, wanted in TREE_FILES:
        src = path_for(name, root, layout)
        for fn in wanted:
            f = src / fn
            if not f.exists():
                print(f"  skip    {rel}/{fn}: not found")
                continue
            total += copy_one(f, out / rel / fn, args.dry_run)
            print(f"  copied  {rel}/{fn}")

    for rel_src, rel_dst, required in PIPELINE_OUTPUT_TREES:
        src = repo_root / rel_src
        if not src.is_dir():
            print(f"  {'MISSING ' if required else 'skip    '}{rel_src}: {src}")
            if required:
                raise SystemExit(
                    f"required product directory absent: {src}\n"
                    "  run `make all` before packaging the deposit.")
            continue
        n = 0
        for f in sorted(src.rglob("*")):
            if f.is_file() and not f.name.startswith(".") and f.name not in TREE_EXCLUDE:
                total += copy_one(f, out / rel_dst / tree_destination(f.relative_to(src)),
                                  args.dry_run)
                n += 1
        print(f"  copied  {rel_dst}/  ({n} files, the published products)")

    for name, rel, _req in TREES:
        src = path_for(name, root, layout)
        if not src.is_dir():
            print(f"  skip    {name}: {src}")
            continue
        n = 0
        for f in sorted(src.rglob("*")):
            if f.is_file() and not f.name.startswith("."):
                total += copy_one(f, out / rel / f.relative_to(src), args.dry_run)
                n += 1
        print(f"  copied  {rel}/  ({n} files)")

    if not args.skip_raw:
        raw = path_for("stats_raw_dir", root, layout)
        if raw.is_dir():
            n = 0
            for f in sorted(raw.glob("*.xls")):
                total += copy_one(f, out / "raw" / f.name, args.dry_run)
                n += 1
            # The 2021-24 DES workbook is .xlsx, so the glob above misses it.
            # Without it stage 02 cannot run from the deposit and
            # `make all-from-raw` stops after stage 01.
            workbook = path_for("des_workbook", root, layout)
            if workbook.exists():
                total += copy_one(workbook, out / "raw" / workbook.name, args.dry_run)
                n += 1
            else:
                print(f"  WARNING des_workbook not found at {workbook}; "
                      "the deposit will not support `make all-from-raw`")
            print(f"  copied  raw/  ({n} files: .xls families + the 2021-24 workbook)")
        else:
            print(f"  skip    raw: {raw} not found")
    else:
        print("  skip    raw/ (--skip-raw): deposit supports `make all`, not `make all-from-raw`")

    if args.dry_run:
        print(f"\ndry run: {total/1e6:.1f} MB would be copied")
        return 0

    for f in sorted(out.rglob("*")):
        if f.is_file() and f.name != "MANIFEST.json":
            rel = str(f.relative_to(out))
            files[rel] = {"bytes": f.stat().st_size, "sha256": sha256(f)}

    man_path.write_text(json.dumps({
        "layout": "deposit",
        "note": ("Record this directory with: make data-root DATA=<this directory>. "
                 "Verify with: python package_deposit.py --out . --verify-only"),
        "n_files": len(files),
        "total_bytes": sum(v["bytes"] for v in files.values()),
        "files": files,
    }, indent=2, sort_keys=True) + "\n")

    print(f"\n{len(files)} files, {total/1e6:.1f} MB")
    print(f"wrote {man_path}")
    print(f"\nUse it with:\n  make data-root DATA={out}\n  make all")
    return 0


if __name__ == "__main__":
    sys.exit(main())
