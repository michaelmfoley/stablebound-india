"""India's lineage, loaded as it is kept: one place every script gets it from.

The India relationship tables are maintained in this repository under
``lineage/`` (and published in the Zenodo deposit under ``intermediates/``)
with their own file names and headers. A ``stablebound.json`` beside them
tells the stablebound package which file is which, how the headers map to its
columns, and India's facts — district level (admin level 2), the state
lineage, valid 1991-2025 — and its name-tidying rules. So the package loads
the folder exactly as shipped, with nothing converted or copied::

    from _lineage import india_lineage
    ln = india_lineage()            # a stablebound.Lineage

Before 2026-11 the scripts called ``Lineage("IN")``, which read a second copy
of these tables bundled inside the package. That copy could fall behind the
master here — and did (PATH_FIXES.md M14: one run read two versions of the
name-change log). The package no longer ships it; this module replaces it.

Scripts in other repositories (HarvestStat-Asia, crop_migration_india) use
the same function: put this repository's ``pipeline/`` folder on ``sys.path``
and import it, exactly as the scripts here import ``_paths``. The data root
resolves the usual way (``--data-root`` > ``$STABLEBOUND_INDIA_DATA`` >
``.data_root``), so the deposit layout works too.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from _paths import REPO_ROOT, DataRootError, path_for, require, resolve_root

#: Which logical input in _paths.py holds each table the description names.
#: The description and _paths.py must agree; ``description_path`` checks it.
TABLE_KEYS = {
    "relationship_table": "lineage_adm2",
    "coarse_lineage": "lineage_adm1",
    "baseline": "baseline_1991",
    "name_change_log": "name_change_log",
}


def _root(root: Path | str | None, layout: str | None) -> tuple[Path, str]:
    """``(root, layout)`` as given, else resolved the usual way.

    ``root`` may be a resolved root (with ``layout``) or a ``--data-root``
    value (without). If no data root is configured at all, the lineage is
    read from this repository's own ``lineage/`` — it is tracked here, like the
    modern shapefile, so a bare clone can still load India. A configured root
    (``--data-root``, ``$STABLEBOUND_INDIA_DATA``, ``.data_root``) always wins.
    """
    if root is not None and layout is not None:
        return Path(root), layout
    try:
        return resolve_root(str(root) if root is not None else None)
    except DataRootError:
        return REPO_ROOT, "crops"


def description_path(root: Path | str | None = None, layout: str | None = None) -> Path:
    """The ``stablebound.json`` for this data root, checked against _paths.py.

    Every file the description names must be the very file _paths.py resolves
    for that table. Two lists of the same four paths would otherwise drift
    apart the first time a file moved, and the pipeline would quietly read one
    set of tables while the stages that use ``_paths`` read another — the
    split this module exists to end.
    """
    from stablebound import read_country_description

    root, layout = _root(root, layout)
    path = require("lineage_description", root, layout, what="India lineage description")
    desc = read_country_description(path)
    for table, key in TABLE_KEYS.items():
        expected = path_for(key, root, layout).resolve()
        got = desc.files.get(table)
        if got is None or got.resolve() != expected:
            raise RuntimeError(
                f"{path} and pipeline/_paths.py disagree about the {table}:\n"
                f"  description: {got}\n  _paths.py ({key}): {expected}\n"
                "Fix whichever is wrong so both name the same file."
            )
    return path


def india_lineage(
    root: Path | str | None = None, layout: str | None = None, *, max_year: int | None = None
):
    """India's :class:`stablebound.Lineage`, loaded from the master as shipped."""
    from stablebound import Lineage

    return Lineage.from_folder(description_path(root, layout), max_year=max_year)


def india_facts(root: Path | str | None = None, layout: str | None = None) -> dict[str, Any]:
    """India's facts as ``Lineage`` keywords, for a stage that brings its own files.

    Stages 03 and 06 build their ``Lineage`` from tables they have already
    converted or prepared; they pass these alongside so the lineage still
    knows it is district level, has a state lineage, is valid from 1991 and
    tidies names India's way. Returns ``admin_level``, ``coarse_lineage_path``,
    ``validity_start_year``, ``coverage_end_year``, ``notes`` and
    ``normalizer``. No column mapping: those stages' files are already in the
    package's columns.
    """
    from stablebound import read_country_description

    desc = read_country_description(description_path(root, layout))
    kw = desc.lineage_kwargs()
    return {k: kw[k] for k in ("admin_level", "coarse_lineage_path", "validity_start_year",
                               "coverage_end_year", "notes", "normalizer")}


def india_tables(root: Path | str | None = None, layout: str | None = None) -> dict[str, Any]:
    """The four India tables as read, in the package's columns, before any merging.

    For a caller that builds its own graphs (HarvestStat-Asia's FDW list
    builder keeps each level's renames apart). Keys: ``relationship_table``,
    ``coarse_lineage``, ``name_change_log`` (with ``level``) and ``baseline``
    (filtered to ``validity_start_year``). Each is read by the package's own
    reader through the description's column mapping — exactly what
    ``Lineage.from_folder`` reads, minus the name-change merge.
    """
    from stablebound import read_country_description
    from stablebound.io import read_baseline, read_name_change_log, read_relationship_table

    desc = read_country_description(description_path(root, layout))
    cols = desc.columns
    return {
        "relationship_table": read_relationship_table(
            desc.files["relationship_table"], columns=cols.get("relationship_table")),
        "coarse_lineage": read_relationship_table(
            desc.files["coarse_lineage"], columns=cols.get("coarse_lineage")),
        "name_change_log": read_name_change_log(
            desc.files["name_change_log"], columns=cols.get("name_change_log")),
        "baseline": read_baseline(
            desc.files["baseline"], base_year=desc.validity_start_year,
            columns=cols.get("baseline")),
    }


def deposit_description(root: Path, layout: str, deposit_files: dict[str, str]) -> dict[str, Any]:
    """The deposit's ``intermediates/stablebound.json``, derived from the master's.

    ``deposit_files`` maps each logical name in :data:`TABLE_KEYS` to its path
    in the deposit (package_deposit.ITEMS). Only the file names change; every
    fact, mapping and rule is taken from the master, so the two descriptions
    cannot disagree about India.
    """
    master = json.loads(description_path(root, layout).read_text(encoding="utf-8"))
    out = dict(master)
    out["_about"] = (
        "Describes this folder (India's lineage tables in the StableBound-India "
        "deposit) for stablebound's Lineage.from_folder(), so the tables load "
        "exactly as published: Lineage.from_folder('intermediates'). Generated by "
        "package_deposit.py from the master's lineage/stablebound.json; only the "
        "file names differ."
    )
    files = {}
    for table, key in TABLE_KEYS.items():
        rel = Path(deposit_files[key])
        if rel.parts[0] != "intermediates":
            raise RuntimeError(f"{key} is not under intermediates/ in the deposit: {rel}")
        files[table] = Path(*rel.parts[1:]).as_posix()
    out["files"] = files
    return out
