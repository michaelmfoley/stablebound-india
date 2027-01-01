"""This file stores all of the paths to all of the files necessary to run
the pipeline for the results of the manuscript. Check here to ensure
the pipeline is looking for inputs in the correct places in case you would like
to run the pipeline on your own machine.

Priority order for finding the data root path:

    1. ``--data-root`` on the command line
    2. ``$STABLEBOUND_INDIA_DATA``   — this repo's own deposit layout
    3. ``.data_root`` at the repo root — written once by ``make data-root``
    4. error
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path


#: This repository's own root. Used for inputs that ship inside the repo rather
#: than in the downloadable data root from Zenodo -- see _IN_REPO below.
REPO_ROOT = Path(__file__).resolve().parent.parent

#: Optional per-clone record of the data root, written by ``make data-root``
#: (or ``python pipeline/_paths.py --set PATH``). One path on one line; blank
#: lines and ``#`` comments are ignored. Gitignored, because it holds one
#: machine's path. Read only when neither environment variable is set.
DATA_ROOT_FILE = REPO_ROOT / ".data_root"

#: A locally built copy of the Zenodo deposit, used as the --compare reference
#: when running in the working tree. Built by `make reference-capture`; under
#: data/, so gitignored.
LOCAL_DEPOSIT = REPO_ROOT / "data" / "deposit"

#: For each stage with a published equivalent, the _DEPOSIT name of that file.
#: Stages 01 and 05 have none: the deposit does not publish their outputs.
REFERENCE_NAMES = {
    "02": "stats_combined",    # intermediates/02_crop_stats_merged.csv (years <= RELEASE_END)
    "03": "snapshots",         # intermediates/03_admin_snapshots.csv
    "04": "stats_fnid",        # intermediates/04_crop_stats_with_ids.csv (years <= RELEASE_END)
    "06": "stabilized_long",   # products/crop_stats_stabilized.csv
}

#: Inputs that live in this repository, not in the data root.
#:
#: The modern boundary shapefile is 6.9 MB and Geolocet permits its
#: redistribution, so it ships here rather than in the Zenodo deposit. That is
#: what lets every figure that draws a map run with no configuration at all --
#: clone, `make figures`, done. 

#: Anything listed here is resolved from the repo and ignores the data-root
#: layout entirely. Override with --shapefile or $SBI_MODERN_SHP.
_IN_REPO = {
    "modern_shapefile": "data/India_modern_with_ids.geojson",
}


class MissingDataError(FileNotFoundError):
    """An input is absent. Names the environment variable, not the frame."""


class DataRootError(RuntimeError):
    """No data root could be resolved."""


# Relative paths under each layout. Keyed by the logical name a stage asks for.
_DEPOSIT = {
    "stats_raw_dir": "raw",
    #: The 2021-24 DES workbook. A raw input like the .xls families beside it, but
    #: .xlsx, so package_deposit copies it explicitly rather than by the .xls glob.
    "des_workbook": "raw/DES-District-Data-For-2021-22-to-2023-24.xlsx",
    "stats_combined": "intermediates/02_crop_stats_merged.csv",
    "stats_fnid": "intermediates/04_crop_stats_with_ids.csv",
    "lineage_adm2": "intermediates/lineage_adm2.xlsx",
    "lineage_adm1": "intermediates/lineage_adm1.xlsx",
    "name_change_log": "intermediates/name_changes.xlsx",
    "baseline_1991": "intermediates/baseline_1991.csv",
    # Describes the four lineage files above for stablebound's
    # Lineage.from_folder(); written by package_deposit.py from the master's.
    "lineage_description": "intermediates/stablebound.json",
    "snapshots": "intermediates/03_admin_snapshots.csv",
    # Inputs the figures need. In the deposit they sit beside the statistics so a
    # reproduction run needs one download and no sibling checkouts.
    # (modern_shapefile is NOT here -- it ships in the repo; see _IN_REPO.)
    "crop_codes": "intermediates/cpcv2_crosswalk_IN.csv",
    # --- Outside files: these five do not ship in the deposit ---
    # ICRISAT's statistics, GADM 4.1 and GAUL 2025 are
    # public downloads; ICRISAT's 1966 district shapefile and its documentation PDF are not
    # publicly distributed. A reader who has them puts them in external/ under these names;
    # without them the steps that need them use the results shipped in results/
    # (see OUTSIDE_FILES and use_shipped_results below).
    "icrisat_stats": "external/ICRISAT-District Level Data_Apportioned.csv",
    "icrisat_shapefile": "external/icrisat_boundary_match.shp",
    "icrisat_doc": "external/DLD-Apportioned-Data-Documentation.pdf",
    "gadm41_shapefile": "external/gadm41_IND_2.json.zip",
    "gaul2025_shapefile": "external/GAUL_2025_L2.zip",
    # External reference statistics, for the national comparisons only.
    # Never inputs to the product.
    "icrisat_cropkey": "intermediates/harveststat_to_icrisat_cropkey.csv",
    "faostat_qcl": "intermediates/faostat_qcl_IN.csv",
    "beast_posteriors": "posteriors",

    # The published long file, which carries stage 06's rows and its `variable`.
    # Used only as stage 06's --compare reference (see reference_for); the pipeline
    # itself never reads it.
    "stabilized_long": "products/crop_stats_stabilized.csv",
}

_CROPS = {
    "stats_raw_dir": "data/raw_statistics",
    "des_workbook": ("data/raw_statistics/DES-District-Data-For-2021-22-to-2023-24.xlsx"),
    "stats_combined": "data/upag_des_full/ag_stats_combined.csv",
    "stats_fnid": "data/upag_des_full/ag_stats_combined_fnid.csv",
    # The India lineage master, tracked in this repo under lineage/.
    "lineage_adm2": (
        "lineage/lineage_files/ADM2_LINEAGE_NEW_IDS_complete.xlsx"
    ),
    "lineage_adm1": (
        "lineage/lineage_files/ADM1_LINEAGE.xlsx"
    ),
    "name_change_log": (
        "lineage/lineage_files/NAME_CHANGE_LOG.xlsx"
    ),
    "baseline_1991": (
        "lineage/lineage_files/baseline_1991.csv"
    ),
    # Describes the four files above for stablebound's Lineage.from_folder():
    # which file is which, the header mapping, India's facts and name rules.
    "lineage_description": "lineage/stablebound.json",

    "crop_codes": "lineage/cpcv2_crosswalk_IN.csv",
    "icrisat_stats": "data/icrisat/ICRISAT-District Level Data_Apportioned.csv",
    "icrisat_shapefile": (
        "data/icrisat_apportioned/icrisat_boundary_match.shp"
    ),
    # Named here so a deposit run can find it in external/ (see _DEPOSIT). It is
    # the file analysis/icrisat_comparison.py reads, beside the shapefile.
    "icrisat_doc": "data/icrisat_apportioned/DLD-Apportioned-Data-Documentation.pdf",
    # The GADM and GAUL layers tools/shapefile_vintage.py dates (paper Sect. 2.4).
    "gadm41_shapefile": "data/shapefiles/gadm41_IND_2.json.zip",
    "gaul2025_shapefile": "data/shapefiles/GAUL_2025_L2.zip",
    # External reference statistics, for the national comparisons only.
    # Never inputs to the data product.
    "icrisat_cropkey": "data/icrisat/harveststat_to_icrisat_cropkey.csv",
    "faostat_qcl": "data/faostat/FAOSTAT_data_en_9-3-2025.csv",

    "beast_posteriors": "analysis/posteriors",
}


def read_data_root_file(path: Path | None = None) -> str | None:
    """The path recorded in ``.data_root``, or None if the file is absent or blank."""
    path = DATA_ROOT_FILE if path is None else path
    if not path.exists():
        return None
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            return line
    return None


def write_data_root_file(value: str | Path, path: Path | None = None) -> Path:
    """Record ``value`` as this clone's data root. Refuses a directory that does not exist."""
    path = DATA_ROOT_FILE if path is None else path
    root = Path(value).expanduser().resolve()
    if not root.is_dir():
        raise DataRootError(f"not a directory: {root}")
    path.write_text(
        "# Data root for this clone, read by pipeline/_paths.py when STABLEBOUND_INDIA_DATA is not set.\n"
        "# Written by `make data-root DATA=...`; gitignored. One path, one line.\n"
        f"{root}\n"
    )
    return root


def _layout_of(root: Path) -> str:
    """'deposit' if the root has an ``intermediates/`` directory, else 'crops'."""
    return "deposit" if (root / "intermediates").is_dir() else "crops"


def resolve_root(cli_value: str | None = None) -> tuple[Path, str]:
    """Return ``(data_root, layout)`` where layout is 'deposit or 'crops'.

    A root is 'deposit' if it has an ``intermediates/`` directory, else 'crops'.

    The ``.data_root`` file is consulted last, so an exported variable always
    overrides what was recorded for the clone.
    """
    for value in (cli_value, os.environ.get("STABLEBOUND_INDIA_DATA"), read_data_root_file()):
        if value:
            root = Path(value).expanduser().resolve()
            return root, _layout_of(root)
    raise DataRootError(
        "no data root found. Record it once for this clone with\n"
        "  make data-root DATA=/path/to/deposit\n"
        f"(writes {DATA_ROOT_FILE}), or pass --data-root, or set STABLEBOUND_INDIA_DATA "
        "(this repo's Zenodo layout)."
    )


def repo_path(name: str) -> Path:
    """Resolve an input that ships inside this repository. No data root needed.

    Use this instead of ``path_for`` when a repo-resident input is all a script
    needs — it lets that script run on a bare clone, with no environment variable
    and no need for the full Zenodo download. ``path_for`` also resolves these names, for callers
    that already hold a root for other reasons.
    """
    if name not in _IN_REPO:
        raise KeyError(f"{name!r} does not ship in the repo; known: {sorted(_IN_REPO)}")
    return REPO_ROOT / _IN_REPO[name]


def path_for(name: str, root: Path, layout: str) -> Path:
    """Resolve a logical input name under the given root. Existence not checked."""

    # Repo-resident inputs short-circuit the layout entirely: they are in the
    # clone the caller already has, so neither data root is consulted.
    if name in _IN_REPO:
        return REPO_ROOT / _IN_REPO[name]

    # The two layouts arrange their files differently; this is the ONLY place
    # that difference is encoded. Every stage asks for a logical name.
    relative_paths = _DEPOSIT if layout == "deposit" else _CROPS
    if name not in relative_paths:
        raise KeyError(f"unknown input {name!r}; "
                       f"known: {sorted(set(relative_paths) | set(_IN_REPO))}")
    return root / relative_paths[name]


def require(name: str, root: Path, layout: str, *, what: str = "") -> Path:
    """Resolve a logical input that must exist.

    The error names the environment variable and the layout that was inferred,
    so a fresh checkout learns what to set rather than which line crashed.
    """
    path = path_for(name, root, layout)
    if not path.exists():
        raise MissingDataError(
            f"required input not found: {path}\n"
            f"  logical name: {name}{'  (' + what + ')' if what else ''}\n"
            f"  data root:    {root}  (layout inferred: {layout})\n"
            f"  set STABLEBOUND_INDIA_DATA, or pass --data-root"
        )
    return path


# --- Outside files and shipped results ---
# `make paper` runs from the deposit alone. Five inputs do not ship (see _DEPOSIT):
# ICRISAT's statistics, GADM 4.1 and GAUL 2025 are public downloads, and ICRISAT's 1966 district
# shapefile and documentation PDF are not publicly distributed. A step that needs one of them and
# does not find it stops computing and copies its own outputs, as shipped in the deposit's
# results/ folder, into out/, after checking each file against the deposit's MANIFEST.json. It
# never computes half a step. The working tree has every file, so there nothing changes.

#: Each outside file: what it is, where a reader gets it, and the sha256 of the copy the
#: published results were computed from (a different download still runs, with a warning).
OUTSIDE_FILES = {
    "icrisat_stats": dict(
        what="ICRISAT District Level Database, apportioned crop statistics",
        source="http://data.icrisat.org/dld/src/crops.html (public download)",
        sha256="7c516cc28cc7fc91eab155826979dbc553c1740c823967b52bbf864156081747"),
    "icrisat_shapefile": dict(
        what="ICRISAT's 1966 district boundaries with ICRISAT district codes",
        source="not publicly distributed; available from the authors on request",
        sha256="2309e096b1e047e31749c8c31acb99a87952b3b41a459cf0ca324e944df73d83"),
    "icrisat_doc": dict(
        what="ICRISAT's documentation of the apportioned data (its Appendix 3 parent table)",
        source="not publicly distributed; available from the authors on request",
        sha256="d5c53bb2ca90f224e0298b88de958973a9fc7b1ca3671d3e479055c3e155061d"),
    "gadm41_shapefile": dict(
        what="GADM 4.1 India level 2",
        source="https://geodata.ucdavis.edu/gadm/gadm4.1/json/gadm41_IND_2.json.zip (public download)",
        sha256="4b2aa08c7adec0475282bb9ada1dfcb7c10074eff410b5f476656260d03fc5ab"),
    "gaul2025_shapefile": dict(
        what="FAO GAUL 2025 level 2",
        source="https://storage.googleapis.com/fao-maps-catalog-data/boundaries/GAUL_2025_L2.zip (public download; FAO catalogue: https://data.apps.fao.org/catalog/iso/b261410b-5e03-40e8-834f-1dab67aa2f8a)",
        sha256="b0681222885c61140ba81a20b0f9e27fc5d32c32f948f8e2321757ad92bd07fa"),
}

#: For each step that needs an outside file, the outputs it writes, as paths under out/. These
#: ship in the deposit under results/<same path> (package_deposit.py reads this list), and
#: use_shipped_results copies them back. Keep in step with what each step writes.
SHIPPED_RESULTS = {
    "icrisat_comparison": [
        "analysis/icrisat_comparison/icrisat_ecdf.pdf",
        "analysis/icrisat_comparison/icrisat_ecdf.png",
        "analysis/icrisat_comparison/icrisat_table.tex",
        "analysis/icrisat_comparison/numbers.json",
    ],
    "matched_event_breakpoints": [
        "analysis/matched_event_breakpoints/numbers.json",
    ],
    "national_comparison": [
        "analysis/national_comparison/faostat_table.tex",
        "analysis/national_comparison/faostat_year_tiles.csv",
        "analysis/national_comparison/faostat_year_tiles.pdf",
        "analysis/national_comparison/faostat_year_tiles.png",
        "analysis/national_comparison/national_comparison.csv",
        "analysis/national_comparison/national_comparison.json",
        "analysis/national_comparison/national_comparison_area.pdf",
        "analysis/national_comparison/national_comparison_area.png",
        "analysis/national_comparison/national_comparison_production.pdf",
        "analysis/national_comparison/national_comparison_production.png",
    ],
    "adaptive_coarsening_rate": [
        "figures/adaptive_coarsening_rate/adaptive_coarsening_rate.pdf",
        "figures/adaptive_coarsening_rate/adaptive_coarsening_rate.png",
        "figures/adaptive_coarsening_rate/numbers.json",
    ],
    "shapefile_vintage_gadm41": [
        "tools/shapefile_vintage/gadm_4.1.json",
        "tools/shapefile_vintage/gadm_4.1.md",
    ],
    "shapefile_vintage_gaul2025": [
        "tools/shapefile_vintage/gaul_2025.json",
        "tools/shapefile_vintage/gaul_2025.md",
    ],
}

#: The list `make paper` prints at the end: one line per step that used shipped results.
SHIPPED_LOG = REPO_ROOT / "out" / "used_shipped_results.txt"


def missing_outside_files(names, root: Path, layout: str) -> list[str]:
    """The outside files among ``names`` that are absent under this root.

    A present file whose sha256 differs from the published one is reported as a warning: the
    step runs, but its results may differ from the paper's.
    """
    missing = []
    for name in names:
        path = path_for(name, root, layout)
        if not path.exists():
            missing.append(name)
        elif sha256(path) != OUTSIDE_FILES[name]["sha256"]:
            print(f"WARNING: {path} is not the copy the published results used "
                  f"(sha256 differs); results may differ from the paper's.")
    return missing


def use_shipped_results(step: str, missing: list[str], root: Path, layout: str, *,
                        manifest: str | Path | None = None, stage: str | None = None,
                        recorded: tuple[str, ...] = ()) -> None:
    """Copy ``step``'s outputs from the deposit's results/ into out/, checked against its MANIFEST.

    Called by a step whose outside files are ``missing``. Refuses outside the deposit layout (the
    working tree must have every file) and stops on any file that is absent or altered, so a
    shipped result is used exactly as published or not at all. ``manifest``, ``stage``,
    ``recorded``: record those copied files (paths under out/) in the run manifest under the
    step's own stage, exactly the ones the step itself records.
    """
    names = ", ".join(f"{n} ({OUTSIDE_FILES[n]['what']})" for n in missing)
    if layout != "deposit":
        raise MissingDataError(f"{step}: outside file(s) missing from the working tree: {names}")
    manifest_files = json.loads((root / "MANIFEST.json").read_text())["files"]
    for rel in SHIPPED_RESULTS[step]:
        src = root / "results" / rel
        expected = manifest_files.get(f"results/{rel}", {}).get("sha256")
        if expected is None or not src.exists() or sha256(src) != expected:
            raise MissingDataError(
                f"{step}: cannot use the shipped results: results/{rel} is absent, "
                f"not in MANIFEST.json, or altered (needed because missing: {names})")
    for rel in SHIPPED_RESULTS[step]:
        dst = REPO_ROOT / "out" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / "results" / rel, dst)
        if manifest is not None and rel in recorded:
            record(dst, manifest, stage=stage or step)
    SHIPPED_LOG.parent.mkdir(parents=True, exist_ok=True)
    with SHIPPED_LOG.open("a") as log:
        log.write(f"{step}: {len(SHIPPED_RESULTS[step])} files from results/ (missing: {', '.join(missing)})\n")
    print(f"{step}: skipped, because these files are absent: {names}.\n"
          f"  Used its results as shipped in the deposit ({len(SHIPPED_RESULTS[step])} files, "
          f"checked against MANIFEST.json). See docs/RUNNING_PIPELINE.md, section 2, for where to get them.")


def reference_for(stage: str, root: Path, layout: str) -> Path:
    """The published copy of a stage's output, for that stage's --compare.

    Running from the deposit, it is read from the deposit itself. Running from
    the working tree, it is read from LOCAL_DEPOSIT, a local build of the same
    deposit. Either way the reference is exactly what was published.
    """
    deposit_root = root if layout == "deposit" else LOCAL_DEPOSIT
    return path_for(REFERENCE_NAMES[stage], deposit_root, "deposit")


def ensure_proj() -> None:
    """Point PROJ at the running interpreter's own database.

    Without this, geopandas in a conda env can pick up a different PROJ
    installation's ``proj.db`` and fail with

        proj_create_from_database: ... DATABASE.LAYOUT.VERSION.MINOR = 4
        whereas a number >= 5 is expected. It comes from another PROJ installation.

    """
    interpreter_proj_dir = Path(sys.prefix) / "share" / "proj"
    if (interpreter_proj_dir / "proj.db").exists():
        # Both variables are set: PROJ_LIB is the older name and some builds still
        # read only that one.
        os.environ["PROJ_DATA"] = str(interpreter_proj_dir)
        os.environ["PROJ_LIB"] = str(interpreter_proj_dir)
    # If the interpreter has no proj.db there is nothing better to offer, so any
    # inherited PROJ_DATA is left alone and PROJ falls back to its own default.


def sha256(path: str | Path, *, chunk: int = 1 << 20) -> str:
    """Hash a file, reading it in 1 MB chunks.

    Chunked because several pipeline outputs are ~100 MB and reading one whole
    into memory to hash it is avoidable.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def _read_manifest(manifest: Path) -> dict:
    """Load the manifest, treating an absent or corrupt one as empty.

    A half-written manifest (an interrupted run) should not stop the next run —
    the stage is about to rewrite its own entries anyway.
    """
    if manifest.exists():
        try:
            return json.loads(manifest.read_text())
        except json.JSONDecodeError:
            pass
    return {}


def reset_stage(manifest: str | Path, stage: str) -> None:
    """Drop every entry this stage previously recorded.

    Call once at the start of a stage, before any ``record``, to reset the run manifest for that stage. 
    Without it the manifest only ever grows: an output that a stage stops producing -- because
    it was renamed, split, or dropped -- keeps its old entry and goes on looking
    like a current, checksummed artifact.
    """
    manifest = Path(manifest)
    entries = _read_manifest(manifest)
    entries_from_other_stages = {key: entry for key, entry in entries.items()
                                 if entry.get("stage") != stage}
    # Only rewrite when something was actually dropped, so a no-op run does not
    # touch the file's mtime.
    if len(entries_from_other_stages) != len(entries):
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(
            json.dumps(entries_from_other_stages, indent=2, sort_keys=True) + "\n")


def record(out_path: str | Path, manifest: str | Path, *, stage: str) -> None:
    """Append an output's sha256 to the run manifest.

    Every stage calls this for every file it writes, so ``out/manifest.json``
    answers "did this run produce the same bytes as the published one" without
    re-running anything.
    """
    out_path, manifest = Path(out_path), Path(manifest)
    entries = _read_manifest(manifest)
    # Key on the path relative to the manifest, not the basename: several stages
    # write a `baseline.csv` or `lineage.csv`, and a basename key would have one
    # silently overwrite another's checksum.
    try:
        key = str(out_path.resolve().relative_to(manifest.resolve().parent))
    except ValueError:
        key = out_path.name
    entries[key] = {
        "stage": stage,
        "sha256": sha256(out_path),
        "bytes": out_path.stat().st_size,
    }
    manifest.parent.mkdir(parents=True, exist_ok=True)
    # sort_keys so the manifest's own bytes do not depend on write order.
    manifest.write_text(json.dumps(entries, indent=2, sort_keys=True) + "\n")


def _main(argv: list[str] | None = None) -> int:
    """``python pipeline/_paths.py [--set PATH | --clear]``: show or record the data root."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Show where this clone will look for the data, or record it.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--set", metavar="PATH",
                       help="record PATH in .data_root (used when no env var is set)")
    group.add_argument("--clear", action="store_true", help="delete .data_root")
    # `make paper` resets the list of steps that used shipped results at its start
    # and prints it at its end (see use_shipped_results).
    group.add_argument("--shipped-log", choices=("reset", "print"),
                       help="reset or print out/used_shipped_results.txt")
    args = parser.parse_args(argv)

    if args.shipped_log == "reset":
        SHIPPED_LOG.unlink(missing_ok=True)
        return 0
    if args.shipped_log == "print":
        if SHIPPED_LOG.exists():
            print("make paper: these steps used the results shipped in the deposit, not recomputed:")
            print("".join(f"  {line}" for line in SHIPPED_LOG.read_text().splitlines(True)), end="")
        else:
            print("make paper: every step was recomputed (no shipped results used)")
        return 0

    if args.set:
        root = write_data_root_file(args.set)
        print(f"recorded {root}  (layout: {_layout_of(root)})  in {DATA_ROOT_FILE}")

        if os.environ.get("STABLEBOUND_INDIA_DATA"):
            print(f"note: $STABLEBOUND_INDIA_DATA is set in this shell "
                  f"({os.environ['STABLEBOUND_INDIA_DATA']}); the file is what notebooks will use.")
            
        return 0
    if args.clear:
        if DATA_ROOT_FILE.exists():
            DATA_ROOT_FILE.unlink()
            print(f"removed {DATA_ROOT_FILE}")
        else:
            print(f"nothing to remove: {DATA_ROOT_FILE} does not exist")
        return 0

    try:
        root, layout = resolve_root()
    except DataRootError as exc:
        print(exc)
        return 1
    source = ("$STABLEBOUND_INDIA_DATA" if os.environ.get("STABLEBOUND_INDIA_DATA")
              else str(DATA_ROOT_FILE))
    print(f"data root: {root}  (layout: {layout}; from {source})")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
