"""Stage 06b — write the released statistics in a user-friendly schema.

WHY A SEPARATE STAGE
--------------------
The stablebound package writes `stats_aggregated.csv` in its own long form, with
the crop and the measure packed into one string: `rice_area_ha`,
`rice_production_mt`, `rice_yield_mt_ha`. That is convenient for the package and
awkward for a user, who has to split the string to filter on a crop or a measure,
and who never sees the DES crop name or the CPCv2 code at all.

This stage turns that file into the two files the deposit publishes:

    crop_stats_stabilized.csv        tidy: one row per (stable polygon, year,
                                     season, crop, indicator). The canonical
                                     product; the completeness columns are
                                     indicator-specific and survive intact.
    crop_stats_stabilized_wide.csv   convenience: one row per (stable polygon,
                                     year, season, crop) with area_ha,
                                     production_mt, yield_mt_ha side by side.
                                     Drops the per-indicator provenance except
                                     the yield row's constituent list and one
                                     `complete_all` flag. The tidy file is
                                     authoritative.

WHAT THE COLUMNS MEAN
---------------------
    crop        the DES database name, e.g. "Rice", "Rapeseed &Mustard"
    crop_code   the FEWS NET-adapted CPCv2 code, e.g. R01112AA. "Other Pulses"
                carries a different code in Kharif (R01709XA) and Rabi (R01709XB),
                which is why the code is joined on (crop, season).
    indicator   area | production | yield
    unit        ha | MT | MT/ha
    value       the number
    variable    the package's original name, kept so a row can be traced back to
                `stats_aggregated.csv` and so the figures, which still read the
                package file, describe the same quantity.

The yield rows are the package's (v0.1.4): for each cell the ratio is computed
from only the districts that reported BOTH production and area in that year and
season, and the yield row's `constituent_ids` names exactly those districts. The
area implied by a yield row can therefore be smaller than the cell's area row.

INPUTS   out/06_stabilized/stats_aggregated.csv, out/05_model_inputs/crop_lookup.csv
OUTPUTS  out/06_stabilized/crop_stats_stabilized.csv, crop_stats_stabilized_wide.csv

    python pipeline/06b_release_format.py
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import record, reset_stage  # noqa: E402
from _window import BASE_YEAR  # noqa: E402

#: The package packs crop and measure into one string. Split on the SUFFIX, not
#: on underscores: crop slugs contain underscores ("rapeseed_mustard",
#: "peas__beans_pulses"), so `split('_')` would cut them apart.
VARIABLE_RE = re.compile(r"^(?P<slug>.+)_(?P<indicator>area|production|yield)_(?P<unit>ha|mt|mt_ha)$")

UNIT_LABEL = {"ha": "ha", "mt": "MT", "mt_ha": "MT/ha"}

COMPLETENESS_COLUMNS = ["n_constituents", "n_in_group", "completeness", "complete",
                        "missing_unit_ids", "constituent_ids"]

TIDY_COLUMNS = ["stable_id", "year", "season", "crop", "crop_code", "indicator", "unit",
                "value", *COMPLETENESS_COLUMNS, "late_reporting", "variable"]


def split_variable(variable: pd.Series) -> pd.DataFrame:
    """Return slug / indicator / unit columns for every variable string."""
    parts = variable.astype(str).str.extract(VARIABLE_RE)
    unparsed = parts["slug"].isna()
    if unparsed.any():
        raise SystemExit(
            "variable strings that do not match <slug>_<indicator>_<unit>: "
            f"{sorted(variable[unparsed].unique())[:10]}")
    parts["unit"] = parts["unit"].map(UNIT_LABEL)
    return parts


def build_tidy(aggregated: pd.DataFrame, lookup: pd.DataFrame) -> pd.DataFrame:
    """Attach crop name and code, and split the variable string."""
    parts = split_variable(aggregated["variable"])
    tidy = pd.concat([aggregated, parts], axis=1)

    # The lookup is one row per (slug, season): the DES name is season-independent
    # but the CPCv2 code is not for Other Pulses. Join on both; a slug/season pair
    # the lookup does not carry (a season the crop never reported) gets the
    # season-independent name and a blank code rather than being dropped.
    by_slug_season = lookup[["slug", "season", "crop", "crop_code"]].drop_duplicates()
    tidy = tidy.merge(by_slug_season, on=["slug", "season"], how="left")
    name_by_slug = lookup.drop_duplicates("slug").set_index("slug")["crop"]
    tidy["crop"] = tidy["crop"].fillna(tidy["slug"].map(name_by_slug))
    if tidy["crop"].isna().any():
        missing = sorted(tidy.loc[tidy["crop"].isna(), "slug"].unique())
        raise SystemExit(f"no DES crop name for slug(s) {missing}; regenerate stage 05")
    tidy["crop_code"] = tidy["crop_code"].fillna("")

    tidy = tidy[TIDY_COLUMNS].sort_values(
        ["crop", "indicator", "year", "season", "stable_id"], kind="mergesort"
    ).reset_index(drop=True)
    return tidy


def build_wide(tidy: pd.DataFrame) -> pd.DataFrame:
    """One row per (stable_id, year, season, crop) with the three indicators."""
    keys = ["stable_id", "year", "season", "crop", "crop_code", "late_reporting"]
    live = tidy.copy()
    live["column"] = live["indicator"].map(
        {"area": "area_ha", "production": "production_mt", "yield": "yield_mt_ha"})
    values = live.pivot_table(index=keys, columns="column", values="value",
                              aggfunc="first").reset_index()
    for column in ("area_ha", "production_mt", "yield_mt_ha"):
        if column not in values.columns:
            values[column] = float("nan")

    # `complete_all`: every indicator present for the cell was complete. The
    # yield row's completeness is the strictest (it needs both inputs from every
    # alive district), so its constituent list is the one worth carrying.
    complete = (live.assign(_c=live["complete"].map(lambda v: v is True or str(v) == "True"))
                .groupby(keys)["_c"].all().rename("complete_all").reset_index())
    yield_ids = (live[live["indicator"] == "yield"][keys + ["constituent_ids", "n_in_group"]]
                 .rename(columns={"constituent_ids": "yield_constituent_ids"}))
    wide = (values.merge(complete, on=keys, how="left")
                  .merge(yield_ids, on=keys, how="left"))
    columns = ["stable_id", "year", "season", "crop", "crop_code",
               "area_ha", "production_mt", "yield_mt_ha",
               "complete_all", "n_in_group", "yield_constituent_ids", "late_reporting"]
    return wide[columns].sort_values(["crop", "year", "season", "stable_id"],
                                     kind="mergesort").reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--agg-dir", default="out/06_stabilized")
    parser.add_argument("--lookup", default="out/05_model_inputs/crop_lookup.csv")
    parser.add_argument("--manifest", default="out/manifest.json")
    parser.add_argument("--base-year", type=int, default=BASE_YEAR,
                        help="base year of the stable boundary the aggregated statistics were built on; "
                             "written as the first column of both files so that a join to another year's "
                             "boundary set can be detected")
    args = parser.parse_args()
    reset_stage(args.manifest, "06b_release_format")

    agg_dir = Path(args.agg_dir)
    source = agg_dir / "stats_aggregated.csv"
    for path in (source, Path(args.lookup)):
        if not path.exists():
            raise SystemExit(f"missing {path}\n  run stages 05 and 06 first")

    aggregated = pd.read_csv(source, low_memory=False)
    lookup = pd.read_csv(args.lookup, dtype=str)
    print(f"  {len(aggregated):,} package rows, {aggregated['variable'].nunique()} variables")

    tidy = build_tidy(aggregated, lookup)
    tidy.insert(0, "base_year", args.base_year)   # the boundary set these rows belong to
    tidy_path = agg_dir / "crop_stats_stabilized.csv"
    tidy.to_csv(tidy_path, index=False)
    record(tidy_path, args.manifest, stage="06b_release_format")
    counts = tidy["indicator"].value_counts().to_dict()
    print(f"  wrote {tidy_path.name}: {len(tidy):,} rows; "
          f"{tidy['crop'].nunique()} crops; by indicator {counts}")

    wide = build_wide(tidy)
    wide.insert(0, "base_year", args.base_year)
    wide_path = agg_dir / "crop_stats_stabilized_wide.csv"
    wide.to_csv(wide_path, index=False)
    record(wide_path, args.manifest, stage="06b_release_format")
    print(f"  wrote {wide_path.name}: {len(wide):,} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
