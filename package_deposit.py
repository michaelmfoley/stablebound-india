"""Assemble the Zenodo deposit: everything a reproduction run needs, and nothing else.

The repository holds code; the deposit holds data. A researcher clones the repo,
downloads the deposit, points ``STABLEBOUND_INDIA_DATA`` at it, and runs ``make``.
That path has to work with no sibling checkouts, no Drive mount, and no credentials.

In the authors' working tree those inputs are scattered across several
directories (the hand-authored lineage, the raw statistics downloads, the prepared
shapefile, the cached posteriors). This script copies them into the flat layout that
``pipeline/_paths.py`` calls ``deposit`` and writes a checksum manifest.

**It copies; it never moves or deletes.** The working tree is untouched.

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
    ("icrisat_stats",    "intermediates/icrisat_district_apportioned.csv",  False),
    ("icrisat_shapefile","intermediates/icrisat_boundary_match.shp",        False),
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
#: This distinction is load-bearing and was got wrong once. The logical
#: names `stats_combined` and `stats_fnid` resolve, under the working-tree layout, to
#: the LEGACY files in data/india/statistics/ -- which predate the Source Year work and
#: do not carry that column. Shipping those under our filenames gave deposit users a
#: stale file masquerading as stage 02's output, and `make all` (the DEFAULT target)
#: died at stage 05 with "Usecols do not match columns ... ['Source Year']".
#:
#: It never showed up locally because the working tree already has out/, so stage 02b
#: reads the real thing there.
#: These are YEAR-FILTERED on copy (see pipeline/_window.py), on the column named in
#: the fourth field. "Year" is the harvest year: rows after RELEASE_END are dropped.
#: "Source Year" is the agricultural year ("2022-23"): rows whose agricultural year
#: starts after RELEASE_END are dropped, so the two statistics files keep all of
#: 2022-23, including its Rabi and Summer rows, whose harvest year is 2023. Stage 05
#: needs them: it drops a Whole Year row that duplicates the seasonal rows of the same
#: agricultural year, and with those rows cut it cannot see the duplicate. Cut at
#: harvest year 2022, `make all` from the deposit kept 9 Manipur wheat cells for 2022
#: (27 rows) that the full build drops (found by a fresh-clone run, 2026-12-17).
PIPELINE_OUTPUTS = [
    ("out/02_crop_stats_merged.csv",   "intermediates/02_crop_stats_merged.csv",   True,  "Source Year"),
    ("out/04_crop_stats_with_ids.csv", "intermediates/04_crop_stats_with_ids.csv", True,  "Source Year"),
    # The relationship-table products the manuscript's Data Records table lists:
    # the per-year administrative snapshots and the name-to-id crosswalk with
    # the match rule that resolved each name.
    ("out/03_admin_snapshots.csv",     "intermediates/03_admin_snapshots.csv",     True,  None),
    ("out/04_matching/match_log.csv",  "intermediates/04_matching/match_log.csv",  True,  "Year"),
    ("out/04_matching/unmatched.csv",  "intermediates/04_matching/unmatched.csv",  True,  None),
    ("out/04_matching/code_map.csv",   "intermediates/04_matching/code_map.csv",   True,  None),
    # The ICRISAT extension (products/icrisat_extension/) was dropped from the deposit on
    # 2026-12-16 with the code that built it (figures/fig06_icrisat_comparison.py,
    # archived); the paper does not release it.
    # --- the partial harvest years (begin, 2026-12-17) --- why: the release is
    # RELEASE_START..RELEASE_END (1998-2022); the incomplete years outside it (1997, 2023, 2024)
    # ship as reported, flagged, under supplementary/ and outside products/ (decision 2026-12-17,
    # Michael). Copied whole: no year filter, since these rows are the years outside the window.
    ("out/05_model_inputs/crop_stats_partial_years.csv", "supplementary/crop_stats_partial_years.csv", True, None),
    # --- the partial harvest years (end) ---
    # The Whole Year rule's evidence (2026-12-23, Michael; pipeline/_whole_year_rule.py): the
    # state-crops whose Whole Year rows are dated at the second year of their agricultural year,
    # with the filings behind each. Copied whole. It documents the `whole_year_dated_as_rabi`
    # code in the products' `notes` column.
    ("out/02_diagnostics/whole_year_rabi_dating.csv", "supplementary/whole_year_rabi_dating.csv", True, None),
    # --- the adaptive-coarsening counts (begin, 2026-12-17) --- why: they replace the frozen
    # 1997-2022 table (analysis/adaptive/breakpoint_counts_1997_2022.csv) that TREES used to ship.
    # The appendix figure and its macros read these; analysis/adaptive_coarsening.py writes them,
    # seeded, on the 1998-2022 window (decision 2026-12-17, Michael). provenance.json carries the
    # seed, settings and the sha256 of each input, and no paths.
    ("out/analysis/adaptive_coarsening/breakpoint_counts.csv", "adaptive/breakpoint_counts.csv", True, None),
    ("out/analysis/adaptive_coarsening/provenance.json",      "adaptive/provenance.json",      True, None),
    # --- the adaptive-coarsening counts (end) ---
]

#: What supplementary/README.txt says. Written beside the file so it travels with it.
SUPPLEMENTARY_README = """\
crop_stats_partial_years.csv -- NOT part of the StableBound-India dataset.

The district statistics for the harvest years outside the released window ({start}-{end}),
which are incomplete in the source: 1997 has no Rabi or Summer (agricultural year 1996-97 is
not covered), and the years after {end} lack seasons the source does not yet reach. Each row's
`notes` lists the seasons with no rows in that year.

The rows are as reported, by district id (unit_id), and are NOT stabilized: they are not on
any stable boundary, and a district id here refers to that year's district. Columns: unit_id,
year (harvest year), season, variable, value, notes. Use them with care, and never pool them
with the stabilized files in products/.

whole_year_rabi_dating.csv -- documents how the dataset dates some Whole Year rows.

A Whole Year row has no season and is dated at the first calendar year of its agricultural
year, except where its state files the crop only as Rabi or Summer: those rows are dated at
the second year, the harvest year, like the state's Rabi rows, and carry the code
`whole_year_dated_as_rabi` in the `notes` column of the files in products/ and of the
district file. This file lists every such state-crop, one row each: Admin 1 (state, as
reported), Source crop, whole_year_rows and whole_year_area_ha (its Whole Year rows, all
years), n_years (agricultural years with seasonal planted area whose harvest year is in
{start}-{end}) and min_share (the lowest yearly share of that seasonal area in Rabi or
Summer). A state-crop is listed when it is not perennial, n_years is at least 5 and
min_share at least 0.99.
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
#: The deposit was first built as a reproduction kit -- "everything a
#: reproduction run needs, and nothing else" -- which is the wrong shape for a
#: data paper. The manuscript's availability statement says the stabilized crop
#: dataset and the precomputed stable boundaries are archived at the DOI, and
#: they were not: a reader citing it would have downloaded 663 MB and found the
#: inputs to regenerate them instead. Products are what a data paper archives;
#: the recipe is the repository.
#:
#: The whole directory ships rather than a curated list. Everything in it is
#: derived from the released dataset and describes it -- the stable boundaries,
#: the stabilized statistics (tidy and wide), the package's long form, the
#: unit_id -> stable_id remap, the completeness report, the name history -- and
#: a hand-kept subset would drift the first time a stage gained an output.
#: (Until 2026-12-16 analysis/breakpoint_attribution.py also wrote three by-products
#: there and they were excluded below; it now writes them to out/analysis/breakpoint_attribution/.)
PIPELINE_OUTPUT_TREES = [
    ("out/06_stabilized", "products", True),
]
#: Files under a shipped tree that are analysis by-products, not products.
#: stats_aggregated.csv is the package's own long form, which stage 06b rewrites into the
#: released long and wide files: shipping it too gave users the same numbers three times,
#: with the coverage columns the release consolidates (decision 2026-12-16, Michael).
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
#: 2026-12-17: emptied. Its one entry shipped analysis/adaptive/ (the frozen 1997-2022
#: adaptive-coarsening table, which nothing reads any more); the seeded 1998-2022 counts now
#: ship from out/ through PIPELINE_OUTPUTS above, to the same adaptive/ folder.
TREES = [
]
#: Files taken from a directory by name. The BEAST output directory is 1.4 GB
#: across 72 entries, almost all of it per-series diagnostic plots; the figures
#: read exactly two files from it. Copying the tree would multiply the deposit
#: by ten for nothing.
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
    from _window import RELEASE_START  # noqa: E402  (2026-12-17)
    if not args.dry_run:
        (out / "supplementary").mkdir(parents=True, exist_ok=True)
        (out / "supplementary" / "README.txt").write_text(
            SUPPLEMENTARY_README.format(start=RELEASE_START, end=RELEASE_END), encoding="utf-8")
    print("  wrote   supplementary/README.txt")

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
        "note": ("Point STABLEBOUND_INDIA_DATA at this directory. "
                 "Verify with: python package_deposit.py --out . --verify-only"),
        "n_files": len(files),
        "total_bytes": sum(v["bytes"] for v in files.values()),
        "files": files,
    }, indent=2, sort_keys=True) + "\n")

    print(f"\n{len(files)} files, {total/1e6:.1f} MB")
    print(f"wrote {man_path}")
    print(f"\nUse it with:\n  export STABLEBOUND_INDIA_DATA={out}\n  make all")
    return 0


if __name__ == "__main__":
    sys.exit(main())
