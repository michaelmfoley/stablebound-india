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
    "06": "stabilized_long",   # products/crop_stats_stabilized.csv (was stats_aggregated, 2026-12-16)
}

#: Inputs that live in this repository, not in the data root.
#:
#: The modern boundary shapefile is 6.9 MB and Geolocet redistribution was
#: granted (2026-08), so it ships here rather than in the Zenodo deposit. That is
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
    "icrisat_stats": "intermediates/icrisat_district_apportioned.csv",
    "icrisat_shapefile": "intermediates/icrisat_boundary_match.shp",
    # External reference statistics, for the national cross-validation only.
    # Never inputs to the product -- see analysis/national_cross_validation.py.
    "icrisat_cropkey": "intermediates/harveststat_to_icrisat_cropkey.csv",
    "faostat_qcl": "intermediates/faostat_qcl_IN.csv",
    "beast_posteriors": "posteriors",
    "adaptive_out": "adaptive",

    # The published long file, which carries stage 06's rows and its `variable`.
    # Used only as stage 06's --compare reference (see reference_for); the pipeline
    # itself never reads it. Until 2026-12-16 the reference was the package's
    # stats_aggregated.csv, which no longer ships (package_deposit.TREE_EXCLUDE).
    "stabilized_long": "products/crop_stats_stabilized.csv",
}

_CROPS = {
    "stats_raw_dir": "data/raw_statistics",
    "des_workbook": ("data/raw_statistics/DES-District-Data-For-2021-22-to-2023-24.xlsx"),
    "stats_combined": "data/upag_des_full/ag_stats_combined.csv",
    "stats_fnid": "data/upag_des_full/ag_stats_combined_fnid.csv",
    # The India lineage master, tracked in this repo under lineage/ (moved from
    # Crops/data/india, the stablebound-india-data repo, on 2026-11-05).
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
        "lineage/admin_snapshots/admin_snapshot_1991.csv"
    ),
    # Describes the four files above for stablebound's Lineage.from_folder():
    # which file is which, the header mapping, India's facts and name rules.
    "lineage_description": "lineage/stablebound.json",

    "crop_codes": "lineage/cpcv2_crosswalk_IN.csv",
    "icrisat_stats": "data/icrisat/ICRISAT-District Level Data_Apportioned.csv",
    "icrisat_shapefile": (
        "data/icrisat_apportioned/icrisat_boundary_match.shp"
    ),
    # External reference statistics, for the national cross-validation only.
    # Never inputs to the data product -- see analysis/national_cross_validation.py.
    "icrisat_cropkey": "data/icrisat/harveststat_to_icrisat_cropkey.csv",
    "faostat_qcl": "data/faostat/FAOSTAT_data_en_9-3-2025.csv",

    "beast_posteriors": "analysis/posteriors",
    "adaptive_out": "analysis/adaptive",
    # CROPGRIDS v1.08 crop maps (Tang et al. 2024, doi 10.6084/m9.figshare.22491997), one NetCDF per
    # crop, for analysis/extension_apportioning.py only. Public; not shipped in the deposit.
    "cropgrids": "data/cropgrids",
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
    # (An explicit no-op branch used to sit here; it did nothing and is removed.)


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
    args = parser.parse_args(argv)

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
