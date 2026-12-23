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
                                     `complete_all` flag; `notes` is the union of
                                     the three rows' codes. The tidy file is
                                     authoritative.

WHAT THE COLUMNS MEAN
---------------------
    crop        the DES database name, e.g. "Rice", "Rapeseed &Mustard"
    crop_code   the FEWS NET-adapted CPCv2 code, e.g. R01112AA. The code is joined
                on (crop, season) because a crop's code can differ by season
                ("Other Pulses" did, R01709XA/XB, until stage 02b left it out on
                2026-12-15).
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

THE COVERAGE COLUMNS (2026-12-16)
--------------------------------
    complete           True when every district of the stable group that was on
                       that year's list reported this indicator
    constituent_ids    the districts whose rows were summed into the value
    missing_unit_ids   the districts on that year's list that did not report

The package's count columns (n_constituents, n_in_group, completeness) are left out:
they are counts of these two lists. So is late_reporting: stage 06 refuses to build
if any row would come out late, and finish_tidy() checks again.

THE `notes` COLUMN (2026-12-16; was `suspected_defect`)
-------------------------------------------------------
    notes              empty for most rows. Otherwise short codes joined with ";",
                       each listed in the README's "Data notes". In this file the
                       codes are `suspected_defect:<code>` and (since 2026-12-23)
                       `whole_year_dated_as_rabi`; stage 04 writes the same codes,
                       plus `shared_id`, into the district file.

    whole_year_dated_as_rabi
                       the cell holds a Whole Year row that stage 02 dated at the
                       second year of its agricultural year, because its state files
                       the crop only as Rabi or Summer (pipeline/_whole_year_rule.py).
                       Its agricultural year is therefore `year` - 1, as for Rabi.

    suspected_defect:<code>
                       the cells that contain a
                       source value this project has identified as a suspected
                       defect in the Ministry's tables. A short code names the
                       defect (several are joined with ";"). The values are
                       published as reported, never corrected: the policy is to
                       flag, not to repair, and the flag lets a user or the
                       comparison in analysis/national_comparison.py leave the
                       cell out. The closed list is `pipeline/suspected_defects.csv`,
                       one row per defect, keyed by state, DES source year, season
                       and crop as the source tables label them, and optionally by
                       district (`admin2`, as stage 04's `Admin 2` spells it; blank
                       means every district of the state); this stage resolves
                       each to the reporting districts of that state and year (stage
                       04 carries the state on every row) and flags every stable cell
                       whose `constituent_ids` include one of them. A yield row is
                       flagged when the area or production row it was computed from
                       is. Two classes: `value` (the number is wrong) and
                       `season_label` (the number is right, its season is not), which
                       the comparison treats differently. This is not a quality
                       audit of the record: only the defects large enough to show in a
                       national series are listed.

INPUTS   out/06_stabilized/stats_aggregated.csv, out/05_model_inputs/crop_lookup.csv,
         out/04_crop_stats_with_ids.csv (to resolve a state to its reporting districts),
         pipeline/suspected_defects.csv
OUTPUTS  out/06_stabilized/crop_stats_stabilized.csv, crop_stats_stabilized_wide.csv,
         suspected_defect_cells.csv (the flagged cells keyed as stats_aggregated.csv is,
         for the scripts that read the package file rather than the release)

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

# --- One coverage record and one notes column (2026-12-16, Michael) ---
# Why: the release carried eight flag-type columns (three counts derived from the two ID
# lists, a late_reporting column that the 12-15 matcher fix left always empty, and a
# suspected_defect column), and a user had to look in many places to learn what a row
# means. Coverage is now `complete` plus the two ID lists the counts were derived from;
# `notes` holds short codes, each listed in the README's "Data notes"; stage 06 refuses
# to build if any row would come out late.
COMPLETENESS_COLUMNS = ["complete", "missing_unit_ids", "constituent_ids"]

TIDY_COLUMNS = ["stable_id", "year", "season", "crop", "crop_code", "indicator", "unit",
                "value", *COMPLETENESS_COLUMNS, "notes", "variable"]

#: The prefix a suspected-defect code carries in `notes`, in this file and in stage 04's.
DEFECT_NOTE_PREFIX = "suspected_defect:"


def defect_notes(codes: pd.Series) -> pd.Series:
    """'a;b' -> 'suspected_defect:a;suspected_defect:b'; '' stays ''."""
    return codes.fillna("").astype(str).map(
        lambda v: ";".join(DEFECT_NOTE_PREFIX + c for c in v.split(";") if c))


def defect_codes_from_notes(notes: pd.Series) -> pd.Series:
    """The inverse, for readers that need the bare codes: notes -> 'a;b' (other codes dropped)."""
    return notes.fillna("").astype(str).map(
        lambda v: ";".join(c[len(DEFECT_NOTE_PREFIX):] for c in v.split(";")
                           if c.startswith(DEFECT_NOTE_PREFIX)))

DEFECTS_DEFAULT = Path(__file__).resolve().parent / "suspected_defects.csv"

#: The season_label rule. A `season_label` defect with crop "*" covers only the
#: crops the state normally files by season: those whose Whole Year share of
#: planted area is below this in BOTH neighbouring source years. A crop the state
#: always files as Whole Year (sugarcane, garlic, onion in Madhya Pradesh) is not a
#: defect in the year everything was filed that way.
NEIGHBOUR_WHOLE_YEAR_SHARE = 0.10

#: Stage 04's column names, renamed once here.
WITH_IDS_COLUMNS = {"Admin 1": "admin1", "Admin 2": "admin2", "Year": "year", "Source Year": "source_year",
                    "Season": "season", "Source crop": "crop", "ADM2_ID": "unit_id",
                    "Area Planted: ha": "area"}


def neighbouring_source_years(source_year: str) -> tuple[str, str]:
    """'2009-10' -> ('2008-09', '2010-11'): the DES label of the years either side."""
    start = int(source_year.split("-")[0])
    return (f"{start - 1}-{str(start)[-2:]}", f"{start + 1}-{str(start + 2)[-2:]}")


def resolve_defects(defects: pd.DataFrame, with_ids: pd.DataFrame,
                    keep_rows: bool = False) -> pd.DataFrame:
    """One row per (code, class, unit_id, harvest year, season, crop, indicator) a defect covers.

    `with_ids` is stage 04 after `WITH_IDS_COLUMNS`: every reported row with its
    state, DES source year, season, source crop, harvest year and unit id. A
    defect names a state, source year, season and crop as the source tables label
    them; its harvest year comes from stage 04's own rows, so the season-to-year
    convention is never restated here.

    With `keep_rows=True` the result instead has one row per (stage-04 row, code,
    indicator), with that row's index in `row`: stage 04 uses it to write the same
    codes into the district file's `notes` (2026-12-16).
    """
    out = []
    for defect in defects.to_dict("records"):
        rows = with_ids[(with_ids["admin1"] == defect["admin1"])
                        & (with_ids["source_year"] == defect["source_year"])
                        & (with_ids["season"] == defect["season"])]
        # --- district-level defects (begin) --- why: a defect in one district (Rajgarh soybean
        # 1999-00, 2026-11-22) must not flag the whole state. An optional `admin2` names the
        # district as stage 04's `Admin 2` spells it; blank keeps the state-wide rule.
        admin2 = defect.get("admin2")
        if isinstance(admin2, str) and admin2.strip():
            rows = rows[rows["admin2"] == admin2.strip()]
        # --- district-level defects (end) ---
        if defect["crop"] == "*":
            if defect["season"] != "Whole Year" or defect["class"] != "season_label":
                raise SystemExit(f"{defect['code']}: crop '*' is only defined for a season_label "
                                 "defect on Whole Year rows")
            before, after = neighbouring_source_years(defect["source_year"])
            state = with_ids[(with_ids["admin1"] == defect["admin1"])
                             & (with_ids["source_year"].isin([before, after]))]
            totals = state.groupby(["crop", "source_year"])["area"].sum()
            whole = state[state["season"] == "Whole Year"].groupby(["crop", "source_year"])["area"].sum()
            share = (whole.reindex(totals.index).fillna(0.0) / totals.replace(0, float("nan"))).fillna(0.0)
            share = share.unstack("source_year").reindex(columns=[before, after]).fillna(0.0)
            crops = sorted(set(share.index[(share < NEIGHBOUR_WHOLE_YEAR_SHARE).all(axis=1)])
                           & set(rows["crop"].unique()))
            skipped = sorted(set(rows["crop"].unique()) - set(crops))
            print(f"  {defect['code']}: covers {len(crops)} crops {defect['admin1']} files seasonally "
                  f"in {before} and {after}: {crops}\n    not covered (filed Whole Year in those "
                  f"years too): {skipped}")
            rows = rows[rows["crop"].isin(crops)]
        else:
            rows = rows[rows["crop"] == defect["crop"]]
        if rows.empty:
            raise SystemExit(f"{defect['code']}: no stage-04 rows for {defect['admin1']} "
                             f"{defect['source_year']} {defect['season']} {defect['crop']}; "
                             "the defect list and the record disagree")
        for indicator in str(defect["indicators"]).split(";"):
            if keep_rows:
                out.append(rows[["unit_id", "year", "season", "crop"]]
                           .assign(row=rows.index, indicator=indicator.strip(),
                                   code=defect["code"], defect_class=defect["class"]))
                continue
            out.append(rows[["unit_id", "year", "season", "crop"]].drop_duplicates()
                       .assign(indicator=indicator.strip(), code=defect["code"],
                               defect_class=defect["class"]))
    return pd.concat(out, ignore_index=True)


def attach_defects(tidy: pd.DataFrame, resolved: pd.DataFrame) -> pd.DataFrame:
    """Add `suspected_defect` to the tidy frame from the resolved defect units.

    A cell (stable_id, year, season, crop, indicator) is flagged when any id in its
    `constituent_ids` is a unit the defect covers for that year, season, crop and
    indicator. A yield row is flagged when the area or production row of the same
    cell is. Codes are joined with ";" in the rare case a cell carries two.
    """
    keys = ["year", "season", "crop", "indicator"]
    candidates = tidy.merge(resolved[keys].drop_duplicates(), on=keys, how="inner")
    exploded = (candidates[["stable_id", *keys, "constituent_ids"]]
                .assign(unit_id=lambda d: d["constituent_ids"].astype(str).str.split(","))
                .explode("unit_id"))
    exploded["unit_id"] = exploded["unit_id"].str.strip()
    hits = (exploded.merge(resolved[[*keys, "unit_id", "code"]], on=[*keys, "unit_id"], how="inner")
                    .groupby(["stable_id", *keys])["code"]
                    .agg(lambda s: ";".join(sorted(set(s)))).rename("suspected_defect").reset_index())

    # The yield row of a flagged area or production cell carries the same code.
    cell = ["stable_id", "year", "season", "crop"]
    derived = (hits.groupby(cell)["suspected_defect"]
                   .agg(lambda s: ";".join(sorted(set(";".join(s).split(";"))))).reset_index()
                   .assign(indicator="yield"))
    flags = pd.concat([hits, derived], ignore_index=True).drop_duplicates(["stable_id", *keys])

    out = tidy.merge(flags, on=["stable_id", *keys], how="left")
    out["suspected_defect"] = out["suspected_defect"].fillna("")
    return out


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
    return tidy


def attach_dating(tidy: pd.DataFrame, with_ids: pd.DataFrame) -> pd.DataFrame:
    """Mark the cells holding a Whole Year row stage 02 dated at the second year (its year is
    its agricultural start year + 1; pipeline/_whole_year_rule.py, 2026-12-23).

    Same cell logic as attach_defects, which it reuses: a cell is marked when any constituent
    district carries such a row, and the yield row follows its area and production rows.
    Stage 04 marks the same rows in the district file with the same test."""
    from _whole_year_rule import MARKER
    w = with_ids[with_ids["season"].astype(str).eq("Whole Year")]
    w = w[w["year"] == pd.to_numeric(w["source_year"].astype(str).str.slice(0, 4)) + 1]
    resolved = pd.concat([w[["unit_id", "year", "season", "crop"]].drop_duplicates().assign(indicator=i, code=MARKER)
                          for i in ("area", "production")], ignore_index=True)
    marked = attach_defects(tidy.drop(columns=["suspected_defect"]), resolved)
    return tidy.assign(dated_as_rabi=marked["suspected_defect"].ne("").to_numpy())


def finish_tidy(tidy: pd.DataFrame) -> pd.DataFrame:
    """Column order and row order of the released tidy file.

    Expects `suspected_defect` (bare codes, from attach_defects) and turns it into
    `notes`. Refuses a late-reporting row: stage 06 already stops on one, and this
    file no longer has a column to mark it.
    """
    late = tidy["late_reporting"].astype(str).str.lower().eq("true") if "late_reporting" in tidy else None
    if late is not None and late.any():
        raise SystemExit(f"{int(late.sum()):,} late-reporting rows reached stage 06b; "
                         "stage 06 should have refused them (see its late-reporting check)")
    tidy = tidy.assign(notes=defect_notes(tidy["suspected_defect"]))
    if "dated_as_rabi" in tidy:   # the Whole Year dating code, after any defect codes (2026-12-23)
        from _whole_year_rule import MARKER
        tidy["notes"] = [";".join(x for x in (n, MARKER if d else "") if x)
                         for n, d in zip(tidy["notes"], tidy["dated_as_rabi"])]
    return tidy[TIDY_COLUMNS].sort_values(
        ["crop", "indicator", "year", "season", "stable_id"], kind="mergesort"
    ).reset_index(drop=True)


def build_wide(tidy: pd.DataFrame) -> pd.DataFrame:
    """One row per (stable_id, year, season, crop) with the three indicators."""
    keys = ["stable_id", "year", "season", "crop", "crop_code"]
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
    yield_ids = (live[live["indicator"] == "yield"][keys + ["constituent_ids"]]
                 .rename(columns={"constituent_ids": "yield_constituent_ids"}))
    # `notes`: the union of the codes on the cell's indicator rows, so a cell whose
    # area is flagged and whose production is not still shows the flag.
    notes = (live.groupby(keys)["notes"]
                 .agg(lambda s: ";".join(sorted({c for v in s for c in str(v).split(";")
                                                 if c and c != "nan"})))
                 .reset_index())
    wide = (values.merge(complete, on=keys, how="left")
                  .merge(yield_ids, on=keys, how="left")
                  .merge(notes, on=keys, how="left"))
    columns = ["stable_id", "year", "season", "crop", "crop_code",
               "area_ha", "production_mt", "yield_mt_ha",
               "complete_all", "yield_constituent_ids", "notes"]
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
    parser.add_argument("--with-ids", default="out/04_crop_stats_with_ids.csv",
                        help="stage 04 output, used to resolve a suspected defect's state to the "
                             "districts that reported under it that year")
    parser.add_argument("--defects", default=str(DEFECTS_DEFAULT),
                        help="the closed list of suspected source defects (see the module docstring)")
    args = parser.parse_args()
    reset_stage(args.manifest, "06b_release_format")

    agg_dir = Path(args.agg_dir)
    source = agg_dir / "stats_aggregated.csv"
    for path in (source, Path(args.lookup), Path(args.with_ids), Path(args.defects)):
        if not path.exists():
            raise SystemExit(f"missing {path}\n  run stages 04, 05 and 06 first")

    aggregated = pd.read_csv(source, low_memory=False)
    lookup = pd.read_csv(args.lookup, dtype=str)
    print(f"  {len(aggregated):,} package rows, {aggregated['variable'].nunique()} variables")

    tidy = build_tidy(aggregated, lookup)

    defects = pd.read_csv(args.defects, dtype=str)
    with_ids = (pd.read_csv(args.with_ids, low_memory=False, usecols=list(WITH_IDS_COLUMNS))
                  .rename(columns=WITH_IDS_COLUMNS))
    with_ids["year"] = with_ids["year"].astype(int)
    resolved = resolve_defects(defects, with_ids)
    tidy = finish_tidy(attach_dating(attach_defects(tidy, resolved), with_ids))
    # The bare codes again, for the log and for suspected_defect_cells.csv (read by the
    # figure scripts, keyed as stats_aggregated.csv is).
    bare_codes = defect_codes_from_notes(tidy["notes"])
    flagged = tidy[bare_codes != ""].assign(suspected_defect=bare_codes[bare_codes != ""])
    for code, group in flagged.groupby(flagged["suspected_defect"].str.split(";").explode()):
        by_indicator = group["indicator"].value_counts().to_dict()
        print(f"  {code}: {len(group):,} rows flagged, {by_indicator}")
    cells_path = agg_dir / "suspected_defect_cells.csv"
    cells = (flagged[["stable_id", "year", "season", "variable", "suspected_defect"]]
             .merge(defects[["code", "class"]].rename(columns={"code": "suspected_defect",
                                                                 "class": "defect_class"}),
                    on="suspected_defect", how="left"))
    cells["defect_class"] = cells["defect_class"].fillna("value;season_label")   # a cell with two codes
    cells.to_csv(cells_path, index=False)
    record(cells_path, args.manifest, stage="06b_release_format")

    tidy.insert(0, "base_year", args.base_year)   # the boundary set these rows belong to
    tidy_path = agg_dir / "crop_stats_stabilized.csv"
    tidy.to_csv(tidy_path, index=False)
    record(tidy_path, args.manifest, stage="06b_release_format")
    counts = tidy["indicator"].value_counts().to_dict()
    print(f"  wrote {tidy_path.name}: {len(tidy):,} rows; "
          f"{tidy['crop'].nunique()} crops; by indicator {counts}; "
          f"{len(flagged):,} rows carry a suspected_defect code")

    wide = build_wide(tidy)
    wide.insert(0, "base_year", args.base_year)
    wide_path = agg_dir / "crop_stats_stabilized_wide.csv"
    wide.to_csv(wide_path, index=False)
    record(wide_path, args.manifest, stage="06b_release_format")
    print(f"  wrote {wide_path.name}: {len(wide):,} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
