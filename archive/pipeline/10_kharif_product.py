"""Stage 10 — a Kharif-only stabilized product on the 1997 boundary, extended with UPAG.

WHAT THIS BUILDS
----------------
One deliverable for a collaborator, under ``out/products/kharif_1997/``:

  kharif_stabilized_1997.csv      one row per (stable group, harvest year, crop): area,
                                  production and yield with every completeness column
                                  per indicator, the late_reporting and suspected_defect
                                  flags, and the source (DES or UPAG) of the cell
  kharif_stabilized_1997_tidy.csv the stage-06b tidy file the wide one was built from
  stable_1997.geojson / .gpkg     the boundary the statistics join to on `stable_id`
  stable_groups_lookup.csv        readable names for each group (its present-day districts)
  coverage_by_state_year.csv      Kharif area by state and year, so gaps are visible
  crosscheck_*.csv/json           the product against UPAG's own Kharif figures (2013-24)
  fold_report.csv, seam_report.csv, boundary_delta.csv   diagnostics, described in README.md
  README.md, MANIFEST.json        what the files mean; a sha256 per file

Plus ``out/products/kharif_1997.zip`` of that folder, and ``kharif_1997_lean/`` (+ .zip): the
four files a collaborator needs (statistics, GeoPackage, group names, coverage table) with a
short README. The full folder is our audit trail; the lean one is what gets sent.

WHAT "KHARIF" MEANS HERE
------------------------
The DES tables file the monsoon harvest under three labels: Kharif, and for the eastern
rice states Autumn (aus) and Winter (aman). All three are harvested in the first calendar
year of the agricultural year (harvest offset 0 in `_standardize.py`), and from
agricultural year 2023-24 the Ministry folds Autumn and Winter into Kharif. This product
sums the three per district BEFORE aggregation, so "Kharif" means the same thing in
Punjab and in Odisha, and on both sides of the 2023 seam. Whole Year, Rabi and Summer
rows are left out entirely.

WHERE THE YEARS COME FROM
-------------------------
  1998-2022   the released record (stage 04's district rows, DES tables + the 2021-24
              workbook), folded and re-aggregated
  2023-2024   UPAG Kharif rows (agricultural years 2023-24 and 2024-25) admitted by stage
              02c, which replaces the workbook's 2023 Kharif with UPAG's (identical where
              both exist) and adds 2024. 2024-25 covers 29 of 34 states.

HOW IT RUNS
-----------
Everything goes into ``out/kharif_build/`` with its own manifest. Nothing under the
default ``out/`` tree is touched, so ``make fingerprint`` still holds.

    02 merged  -> 02c (UPAG, ag <= 2024-25) -> 02b -> 04 -> fold -> 05 -> 06 (--max-year 2024)
               -> 06b -> product files -> cross-check

    python pipeline/10_kharif_product.py              # the whole thing, about 3 minutes
    python pipeline/10_kharif_product.py --from fold  # re-run from the fold step on
    python pipeline/10_kharif_product.py --from product

Stage 06 is asked for boundaries through 2024, so the 1997 grouping is rebuilt with the
lineage events of 2023-24 included. Where a district created then was carved from two
1997 groups, those groups merge. ``boundary_delta.csv`` lists every such change against
the released ``out/06_stabilized/stable_1997.geojson``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
PIPELINE = REPO / "pipeline"
sys.path.insert(0, str(PIPELINE))
from _paths import ensure_proj, record, reset_stage, sha256  # noqa: E402
from _window import BASE_YEAR  # noqa: E402

STAGE = "10_kharif_product"
START_YEAR = 1998            # agricultural year 1998-99; 1997 Kharif is thinner (490 districts)
LAST_AG_YEAR = 2024          # 2024-25, the last UPAG file; harvest year 2024 for Kharif
KHARIF_FAMILY = ("Kharif", "Autumn", "Winter")
STEPS = ("extend", "fold", "harmonize", "product", "crosscheck")

BUILD = REPO / "out" / "kharif_build"
PRODUCT = REPO / "out" / "products" / "kharif_1997"
SHIPPED_BOUNDARY = REPO / "out" / "06_stabilized" / "stable_1997.geojson"

PRODUCT_FILE = "kharif_stabilized_1997.csv"
INDICATORS = ("area", "production", "yield")
VALUE_COLUMN = {"area": "area_ha", "production": "production_mt", "yield": "yield_mt_ha"}
PROVENANCE = ("n_constituents", "completeness", "complete", "missing_unit_ids", "constituent_ids")


# ---------------------------------------------------------------------------
# running the existing stages
# ---------------------------------------------------------------------------

def run(script: str, *args: str, log: Path, python: str) -> None:
    """Run one pipeline stage from the repo root, teeing its output to a log."""
    cmd = [python, str(PIPELINE / script), *args]
    print(f"\n$ {' '.join(Path(c).name if c.startswith(str(REPO)) else c for c in cmd)}")
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as handle:
        proc = subprocess.run(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True)
        handle.write(proc.stdout)
    tail = proc.stdout.strip().splitlines()[-12:]
    print(textwrap.indent("\n".join(tail), "    "))
    if proc.returncode:
        raise SystemExit(f"{script} failed (exit {proc.returncode}); full log in {log}")


def stats_source() -> Path:
    """Stage 02's output when it exists, else the canonical combined file."""
    stage02 = REPO / "out" / "02_crop_stats_merged.csv"
    if stage02.exists():
        return stage02
    from _paths import require, resolve_root
    root, layout = resolve_root(None)
    return require("stats_combined", root, layout, what="standardized DES statistics")


def step_extend(python: str, manifest: Path, max_ag_year: int) -> None:
    """02c -> 02b -> 04 on the UPAG-extended record."""
    run("02c_merge_upag.py", "--stats", str(stats_source()),
        "--max-ag-year", str(max_ag_year),
        "--out", str(BUILD / "02c_crop_stats_extended.csv"),
        "--out-dir", str(BUILD / "02c_upag"), "--manifest", str(manifest),
        log=BUILD / "logs" / "02c.log", python=python)
    run("02b_apply_crop_codes.py", "--stats", str(BUILD / "02c_crop_stats_extended.csv"),
        "--out", str(BUILD / "02b_crop_stats_coded.csv"),
        "--out-dir", str(BUILD / "02b_crop_codes"), "--manifest", str(manifest),
        log=BUILD / "logs" / "02b.log", python=python)
    run("04_attach_ids.py", "--snapshots", str(REPO / "out" / "03_admin_snapshots.csv"),
        "--stats", str(BUILD / "02b_crop_stats_coded.csv"),
        "--out-dir", str(BUILD), "--manifest", str(manifest),
        log=BUILD / "logs" / "04.log", python=python)
    unmatched = pd.read_csv(BUILD / "04_matching" / "unmatched.csv")
    recent = unmatched[unmatched["Year"] >= 2023]
    if len(recent):
        print(f"  WARNING: {len(recent)} (state, district, year) triples from 2023 on are "
              f"unmatched; see {BUILD / '04_matching' / 'unmatched.csv'}")
        print(textwrap.indent(recent.to_string(index=False), "    "))


# ---------------------------------------------------------------------------
# the fold
# ---------------------------------------------------------------------------

def drop_des_where_upag_exists(kept: pd.DataFrame, upag_from: int) -> tuple[pd.DataFrame, int]:
    """In the UPAG years, one source per (district id, year, season, crop): UPAG.

    Stage 02c already replaces the workbook's Kharif rows with UPAG's, but it keys on the
    district NAME, before ids exist. The 2021-24 workbook spells 24 districts differently
    from the record's usual form ("Muzzafarpur (BR)" against "Muzaffarpur (BR)"), so both
    spellings survived 02c, stage 04 matched both to the same id, and stage 05 would have
    summed them: 160 double-counted (district, crop) cells in 2023, found by the product
    tests. Resolved here, on the id, with the same precedence 02c states.
    """
    is_upag = kept["Publication Name"].astype(str).eq("UPAG")
    year = pd.to_numeric(kept["Year"], errors="coerce")
    key = ["ADM2_ID", "Year", "Season", "Source crop"]
    upag_cells = kept.loc[is_upag & (year >= upag_from), key].drop_duplicates()
    flagged = kept[key].merge(upag_cells.assign(_u=True), on=key, how="left")["_u"].notna().to_numpy()
    drop = flagged & ~is_upag.to_numpy() & (year >= upag_from).to_numpy()
    return kept.loc[~drop], int(drop.sum())


def fold_kharif(with_ids: pd.DataFrame, start_year: int = START_YEAR,
                last_year: int = LAST_AG_YEAR, upag_from: int = 2023
                ) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Keep the Kharif family, relabel it Kharif, and report what each cell was built from.

    Rows are NOT summed here: stage 05 groups on (unit, year, season, variable) and sums,
    which is the same arithmetic in one place. The report is per (district, year, crop):
    which of the three seasons carried area and which carried production. A cell where
    the two sets differ has a production figure that covers fewer seasons than its area
    (or the reverse); the yield stage 06 computes for it is then a ratio of unlike sums.
    Returns the folded rows, the report, and the number of DES rows dropped in favour of
    a UPAG row for the same district id (see `drop_des_where_upag_exists`).
    """
    season = with_ids["Season"].astype(str)
    year = pd.to_numeric(with_ids["Year"], errors="coerce")
    keep = season.isin(KHARIF_FAMILY) & (year >= start_year) & (year <= last_year)
    kept, n_dropped = drop_des_where_upag_exists(with_ids.loc[keep], upag_from)
    folded = kept.copy()
    folded["Season"] = "Kharif"
    season = kept["Season"].astype(str)
    area = pd.to_numeric(kept["Area Planted: ha"], errors="coerce")
    prod = pd.to_numeric(kept["Quantity Produced: MT"], errors="coerce")
    key = ["ADM2_ID", "Year", "Source crop"]
    seasons = (kept.assign(_a=season.where(area.notna()),
                           _p=season.where(prod.notna()))
                   .groupby(key)
                   .agg(seasons_area=("_a", lambda s: "+".join(sorted(s.dropna().unique()))),
                        seasons_production=("_p", lambda s: "+".join(sorted(s.dropna().unique()))),
                        n_rows=("_a", "size"),
                        source=("Publication Name",
                                lambda s: "UPAG" if (s.astype(str) == "UPAG").all()
                                else ("DES" if (s.astype(str) != "UPAG").all() else "DES;UPAG")))
                   .reset_index())
    # A cell with area but no production at all is an ordinary area-only report, not a
    # fold problem; `seasons_differ` is reserved for cells where both were reported
    # and from different label sets.
    both = (seasons["seasons_area"] != "") & (seasons["seasons_production"] != "")
    seasons["area_only"] = seasons["seasons_production"] == ""
    seasons["seasons_differ"] = both & (seasons["seasons_area"] != seasons["seasons_production"])
    return folded, seasons, n_dropped


def step_fold(manifest: Path) -> None:
    with_ids = pd.read_csv(BUILD / "04_crop_stats_with_ids.csv", low_memory=False)
    folded, report, n_dropped = fold_kharif(with_ids)
    n_by_season = with_ids.loc[with_ids["Season"].isin(KHARIF_FAMILY), "Season"].value_counts()
    print(f"  {len(with_ids):,} district rows -> {len(folded):,} Kharif-family rows "
          f"{START_YEAR}-{LAST_AG_YEAR} ({n_by_season.to_dict()} across all years)")
    print(f"  {n_dropped:,} workbook rows dropped where UPAG reports the same district id, "
          f"year and crop under another spelling")
    (BUILD / "fold_counts.json").write_text(json.dumps({"n_des_rows_dropped_for_upag": n_dropped}) + "\n")
    print(f"  {len(report):,} (district, year, crop) cells; "
          f"{int(report['seasons_differ'].sum()):,} where area and production come from "
          f"different season sets; {int(report['area_only'].sum()):,} report area only")
    folded_path = BUILD / "04_kharif_folded.csv"
    folded.to_csv(folded_path, index=False)
    record(folded_path, manifest, stage=STAGE)
    report_path = BUILD / "fold_report.csv"
    report.to_csv(report_path, index=False)
    record(report_path, manifest, stage=STAGE)


# ---------------------------------------------------------------------------
# stages 05, 06, 06b
# ---------------------------------------------------------------------------

def step_harmonize(python: str, manifest: Path) -> None:
    prep, agg = BUILD / "05_model_inputs", BUILD / "06_stabilized"
    run("05_prepare_model_inputs.py", "--stats", str(BUILD / "04_kharif_folded.csv"),
        "--out-dir", str(prep), "--manifest", str(manifest),
        log=BUILD / "logs" / "05.log", python=python)
    run("06_harmonize.py", "--prepared", str(prep), "--out-dir", str(agg),
        "--base-year", str(BASE_YEAR), "--max-year", str(LAST_AG_YEAR),
        "--manifest", str(manifest),
        log=BUILD / "logs" / "06.log", python=python)
    # --with-ids is the UNFOLDED file on purpose: 06b resolves the suspected-defect list
    # against it and exits if a defect matches no row. The three defects sit in Summer,
    # Rabi and Whole Year, none of which the folded file carries.
    run("06b_release_format.py", "--agg-dir", str(agg),
        "--lookup", str(prep / "crop_lookup.csv"),
        "--with-ids", str(BUILD / "04_crop_stats_with_ids.csv"),
        "--base-year", str(BASE_YEAR), "--manifest", str(manifest),
        log=BUILD / "logs" / "06b.log", python=python)


# ---------------------------------------------------------------------------
# the product
# ---------------------------------------------------------------------------

def read_groups(geojson: Path) -> pd.DataFrame:
    """stable_id, source_ids (the group's present-day districts) from a boundary file."""
    with open(geojson) as handle:
        features = json.load(handle)["features"]
    groups = pd.DataFrame([f["properties"] for f in features])
    return groups[groups["stable_id"].astype(str).str.startswith("IN.")].reset_index(drop=True)


def boundary_delta(shipped: Path, built: Path) -> pd.DataFrame:
    """Which released 1997 groups the rebuilt grouping merged, and which it split."""
    old = read_groups(shipped).set_index("stable_id")["source_ids"].str.split(",")
    new = read_groups(built).set_index("stable_id")["source_ids"].str.split(",")
    old_of_unit = {u: g for g, units in old.items() for u in units}
    rows = []
    for new_id, units in new.items():
        spanned = sorted({old_of_unit.get(u, "not in released file") for u in units})
        if len(spanned) > 1 or spanned[0] != new_id:
            rows.append({"built_stable_id": new_id, "n_units": len(units),
                         "released_groups_spanned": ";".join(spanned),
                         "kind": "merge" if len(spanned) > 1 else "renamed_or_split"})
    return pd.DataFrame(rows, columns=["built_stable_id", "n_units", "released_groups_spanned", "kind"])


def as_bool(series: pd.Series) -> pd.Series:
    return series.map(lambda v: v is True or str(v) == "True")


def with_package_provenance(tidy: pd.DataFrame, aggregated: pd.DataFrame) -> pd.DataFrame:
    """Give the released tidy file back the columns this product's schema uses.

    Since 2026-12-16 the released files carry `complete`, the two id lists and `notes`
    only; the package's counts and `late_reporting` stay in stats_aggregated.csv, and
    the defect codes moved into `notes`. This product was delivered with the earlier
    schema, so it takes the counts from the package file (same rows, joined on the
    package's `variable`) and the bare codes from `notes`.
    """
    keys = ["stable_id", "year", "season", "variable"]
    counts = aggregated[keys + ["n_constituents", "n_in_group", "completeness", "late_reporting"]]
    out = tidy.merge(counts, on=keys, how="left", validate="one_to_one")
    out["suspected_defect"] = out["notes"].fillna("").astype(str).map(
        lambda v: ";".join(c.removeprefix("suspected_defect:") for c in v.split(";")
                           if c.startswith("suspected_defect:")))
    return out


def build_product(tidy: pd.DataFrame, sources: pd.DataFrame) -> pd.DataFrame:
    """One row per (stable_id, year, crop) with every indicator's provenance."""
    keys = ["stable_id", "year", "crop", "crop_code", "late_reporting"]
    tidy = tidy.copy()
    tidy["late_reporting"] = as_bool(tidy["late_reporting"])
    tidy["complete"] = as_bool(tidy["complete"]).where(tidy["complete"].notna())
    tidy["suspected_defect"] = tidy["suspected_defect"].fillna("")

    wide = tidy[keys].drop_duplicates().reset_index(drop=True)
    for indicator in INDICATORS:
        part = tidy[tidy["indicator"] == indicator]
        renamed = {"value": VALUE_COLUMN[indicator],
                   **{c: f"{indicator}_{c}" for c in PROVENANCE}}
        wide = wide.merge(part[keys + list(renamed)].rename(columns=renamed), on=keys, how="left")

    n_in_group = tidy.groupby(keys)["n_in_group"].max().rename("n_in_group").reset_index()
    complete_all = (tidy.groupby(keys)["complete"].apply(lambda s: bool(s.dropna().all()))
                        .rename("complete_all").reset_index())
    defects = (tidy.groupby(keys)["suspected_defect"]
                   .agg(lambda s: ";".join(sorted({c for v in s for c in str(v).split(";") if c})))
                   .reset_index())
    wide = (wide.merge(n_in_group, on=keys, how="left")
                .merge(complete_all, on=keys, how="left")
                .merge(defects, on=keys, how="left"))

    # `source`: the publication(s) the cell's area came from, via its constituent
    # districts. UPAG from 2023 for the crops it publishes; the DES workbook keeps
    # the 2023 rows of the crops UPAG does not carry.
    source_of = {(u, y, c): s for u, y, c, s in
                 zip(sources["ADM2_ID"], sources["Year"], sources["Source crop"], sources["source"])}
    ids = wide["area_constituent_ids"].fillna(wide["stable_id"]).astype(str).str.split(",")
    wide["source"] = [";".join(sorted({p for u in units
                                       for p in str(source_of.get((u, y, c), "DES")).split(";")}))
                      for units, y, c in zip(ids, wide["year"], wide["crop"])]

    wide.insert(0, "base_year", BASE_YEAR)
    wide.insert(3, "ag_year", [f"{y}-{(y + 1) % 100:02d}" for y in wide["year"]])
    wide.insert(4, "season", "Kharif")
    wide["n_in_group"] = wide["n_in_group"].astype("Int64")
    for indicator in INDICATORS:
        wide[f"{indicator}_n_constituents"] = wide[f"{indicator}_n_constituents"].astype("Int64")
    columns = (["base_year", "stable_id", "year", "ag_year", "season", "crop", "crop_code",
                "area_ha", "production_mt", "yield_mt_ha", "n_in_group"]
               + [f"{i}_{c}" for i in INDICATORS for c in PROVENANCE]
               + ["complete_all", "late_reporting", "suspected_defect", "source"])
    return wide[columns].sort_values(["crop", "year", "stable_id"], kind="mergesort").reset_index(drop=True)


def group_lookup(groups: pd.DataFrame, snapshots: pd.DataFrame) -> pd.DataFrame:
    """stable_id -> state(s), member count, present-day member district names."""
    latest = (snapshots.sort_values("YEAR").drop_duplicates("ADM2_ID", keep="last")
                       .set_index("ADM2_ID"))
    rows = []
    for stable_id, source_ids in zip(groups["stable_id"], groups["source_ids"]):
        units = str(source_ids).split(",")
        names = [latest["ADM2_NAME"].get(u, u) for u in units]
        states = sorted({latest["ADM1_NAME"].get(u, "?") for u in units})
        rows.append({"stable_id": stable_id, "state": ";".join(states), "n_members": len(units),
                     "member_names": ", ".join(names), "member_ids": source_ids})
    return pd.DataFrame(rows).sort_values("stable_id").reset_index(drop=True)


def coverage_table(product: pd.DataFrame, lookup: pd.DataFrame) -> pd.DataFrame:
    state = lookup.set_index("stable_id")["state"]
    live = product[~product["late_reporting"]].assign(state=lambda d: d["stable_id"].map(state))
    rice = live[live["crop"] == "Rice"].groupby(["state", "year"])["area_ha"].sum().rename("rice_area_ha")
    total = live.groupby(["state", "year"]).agg(kharif_area_ha=("area_ha", "sum"),
                                                 n_groups=("stable_id", "nunique"),
                                                 n_crops=("crop", "nunique"))
    return total.join(rice).reset_index().sort_values(["state", "year"]).reset_index(drop=True)


def upag_states_by_ag_year() -> dict[int, set[str]]:
    """Which states UPAG reports any Kharif area for, per agricultural year."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("s02c", PIPELINE / "02c_merge_upag.py")
    s02c = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s02c)
    upag = s02c.load_upag(REPO / "upag_stats")
    kharif = upag[(upag["metric"] == "Area") & (upag["Season"] == "Kharif")]
    return {int(y): set(g["State"]) for y, g in kharif.groupby("ag_start")}


def write_readme(path: Path, facts: dict) -> None:
    text = f"""# Kharif-only stabilized crop statistics for India, 1997 stable boundary

Built {facts['built']} by `pipeline/10_kharif_product.py` of the stablebound-india repository
(commit {facts['commit']}). One row per stable group, harvest year and crop, for the Kharif
season only, on boundaries that do not move between {facts['first_year']} and {facts['last_year']}.

| | |
|---|---|
| rows | {facts['n_rows']:,} |
| stable groups with data | {facts['n_groups']:,} (of {facts['n_polygons']} polygons in the boundary file) |
| crops | {facts['n_crops']} |
| harvest years | {facts['first_year']}–{facts['last_year']} |
| source | DES district tables (through 2022), UPAG portal (2023–2024) |

## Files

| file | what it is |
|---|---|
| `{PRODUCT_FILE}` | **the product.** One row per (`stable_id`, `year`, `crop`); area, production and yield with the completeness columns of each |
| `stable_1997.geojson`, `stable_1997.gpkg` | the boundary. Join on `stable_id`. Same features in both formats |
| `stable_groups_lookup.csv` | readable names: each group's state and its present-day member districts |
| `coverage_by_state_year.csv` | Kharif area, rice area, groups and crops reporting, per state and year. Read this before calling a drop a decline |
| `kharif_stabilized_1997_tidy.csv` | the same statistics one indicator per row, as the pipeline's stage 06b writes them |
| `crosscheck_upag_kharif_cells.csv`, `crosscheck_upag_kharif_summary.json` | this product's inputs against UPAG's own Kharif figures, district by district, 2013-14 to 2022-23, and the 2023-24 seam |
| `crosscheck_seam_2023_unpaired.csv` | 2023 Kharif (district, crop) cells present in only one of UPAG and the DES workbook |
| `kharif_series_seam.csv` | national and state Kharif area and production per crop, 2019–2024, across the DES→UPAG seam |
| `fold_report.csv` | per (district, year, crop): which seasons the area and the production were summed from |
| `seam_report.csv` | stage 02c's list of district series whose step at the DES→UPAG join is out of character |
| `boundary_delta.csv` | how this boundary differs from the released 1997 boundary (see below) |
| `MANIFEST.json` | sha256 of every file here |

## Reading a row

```python
import pandas as pd, geopandas as gpd

stats = pd.read_csv("{PRODUCT_FILE}", low_memory=False)
groups = gpd.read_file("stable_1997.gpkg")

rice_2015 = stats[(stats.crop == "Rice") & (stats.year == 2015) & ~stats.late_reporting]
m = groups.merge(rice_2015, on="stable_id", how="left")
m.plot(column="production_mt", legend=True)
```

| column | meaning |
|---|---|
| `base_year` | 1997: the boundary set these rows belong to |
| `stable_id` | the stable group. Usually the id of one of its member districts; `stable_groups_lookup.csv` names them |
| `year` | **harvest year**. Kharif is sown and harvested in the first calendar year of the agricultural year, so `year` 2013 is agricultural year 2013-14 (`ag_year`) |
| `season` | always `Kharif`; see "What Kharif means here" |
| `crop`, `crop_code` | the Ministry's crop name and its CPCv2 code |
| `area_ha`, `production_mt`, `yield_mt_ha` | hectares, tonnes, tonnes per hectare. Rice production is **milled rice**, not paddy |
| `n_in_group` | districts the group contained that year |
| `<indicator>_n_constituents`, `_completeness`, `_complete` | how many of those districts reported that indicator, their share, whether all did |
| `<indicator>_missing_unit_ids`, `_constituent_ids` | which districts did not, and did, report it |
| `complete_all` | every indicator present for the cell was complete |
| `late_reporting` | the row is filed under a single district id, not a group, because the district reported outside the years the lineage says it existed. It has no completeness columns, and its id can coincide with a group's, so a (`stable_id`, `year`, `crop`) key is unique only after these rows are removed. {facts['n_late']:,} rows; filter them out unless you want them |
| `suspected_defect` | empty on every row of this product (see below); kept so the schema matches the released dataset |
| `source` | `DES` (the district tables and the 2021-24 workbook), `UPAG` (the portal), or `DES;UPAG` where a group's districts came from both in one year |

**Yield is not area divided by production.** It is computed only from the districts that reported both, so
`yield_constituent_ids` can be a subset of `area_constituent_ids` and the ratio of the two summed columns
can differ from `yield_mt_ha` when the group is incomplete.

**Completeness.** A group of six districts of which four reported has `area_completeness` 0.67 and an area that
is a sum over four. That looks like a decline. Filter on `area_complete` or a completeness threshold and say which.
In the year a district splits, `n_constituents` can exceed `n_in_group`: the new district's first report is
accepted a year before the lineage counts it, and completeness is then 1. The released dataset does the same.

**One source per district in 2023.** The Ministry's 2021-24 workbook spells some districts differently from
the older tables ("Muzzafarpur"), so its 2023 Kharif rows survived beside UPAG's for the same district id.
{facts['n_des_dropped']:,} such workbook rows were dropped in favour of UPAG's; without that step 24 districts
would have been counted twice in 2023.

## What Kharif means here

The DES tables file the monsoon harvest under three season labels: Kharif everywhere, and Autumn (aus) and
Winter (aman) in the eastern rice states, where those two are 88–99% of the Kharif-family area (Odisha,
Bihar, Assam, West Bengal, Kerala). All three are harvested in the same calendar year. From agricultural year
2023-24 the Ministry reports only Kharif, with Autumn and Winter folded in. **This product sums Kharif, Autumn
and Winter per district before aggregation**, for every year, so the series means the same thing in every
state and across the 2023 seam. `fold_report.csv` records which labels each district-crop-year was built
from; {facts['n_fold_differ']:,} of {facts['n_fold_cells']:,} cells have area and production from different
label sets (a production figure covering fewer seasons than its area, or the reverse), and the yield for those
is a ratio of unlike sums. A further {facts['n_area_only']:,} cells report area with no production under any
label, as the source does.

Whole Year, Rabi and Summer rows are not in this product. One consequence: Madhya Pradesh filed its whole
2009-10 record under Whole Year, so **Madhya Pradesh has no 2009 Kharif rows** rather than flagged ones.

## The two sources and the seam

Through harvest year 2022 the rows are the released record's (the DES district tables plus the Ministry's
2021-24 workbook). Harvest years 2023 and 2024 are the Kharif rows of the Unified Portal for Agricultural
Statistics (UPAG), agricultural years 2023-24 and 2024-25. Where both the workbook and UPAG carry a 2023
Kharif cell the values are identical; the `source` column says which each cell came from.

UPAG carries Kharif rows for {facts['n_upag_crops']} of this record's {facts['n_crops']} crops, so those run to
{facts['last_year']}: {facts['crops_to_last']}. The rest end at 2022, the last year of the released
record: {facts['crops_stop_2022']}. {facts['crops_earlier_note']} UPAG's sunflower, absent from 1997–2022,
is not added.

**2024 (agricultural year 2024-25) is incomplete at the source**: UPAG reports Kharif for {facts['n_states_2024']} states
against {facts['n_states_2023']} in 2023-24. Missing: {facts['missing_2024']}. Those states simply have no 2024 rows,
which the completeness columns cannot show; `coverage_by_state_year.csv` can.

UPAG district names were mapped to the record's with `pipeline/upag_district_aliases.csv` (50 renames and
spellings, each checked against the boundary lineage). {facts['unmatched_note']}

`seam_report.csv` lists the district series whose 2022→2023 step is out of character with their own history.
The largest cluster is small millets in Chhattisgarh and Tamil Nadu, where UPAG's 2023-24 district values are
three orders of magnitude below 2022-23 while the national total holds; treat that crop's 2023–24 district
rows as suspect.

## Cross-check against UPAG

`crosscheck_upag_kharif_summary.json` compares this product's district inputs with UPAG's own figures on the
agricultural year, 2013-14 to 2022-23. UPAG's Kharif then excludes Winter (it sits in UPAG's Rabi), so the
like-for-like tests are our Kharif+Autumn against UPAG Kharif and our Rabi+Winter against UPAG Rabi:

{facts['crosscheck_lines']}

Of the two disagreements the released dataset's own comparison found, the Northeast rice one (Meghalaya,
Mizoram, Tripura) disappears once Autumn is added to Kharif: it was season aggregation. The moong (green
gram) difference across the northwest persists, {facts['n_moong_cells']} cells, and is tagged in the cells file.

## The boundary

`stable_1997.geojson` is the 1997 stable boundary rebuilt with lineage events through 2024, so that the
districts created in 2023–24 (Rajasthan's and Madhya Pradesh's, and NT Rama Rao, Khairagarh-Chhuikhadan-Gandai,
Eastern West Khasi Hills) have a group to land in. {facts['delta_note']} The one polygon with a non-`IN.` id
is the shapefile feature the lineage could not match; it carries no statistics.

## Known gaps in the source, none introduced here

Jharkhand reports nothing in 2000–2001; in 1999 the Autumn rice rows of Bihar and Jharkhand are absent;
Delhi is absent for 1997–2007 and 2021 onward; Jammu & Kashmir's rice series has gaps. A blank polygon is
usually missing data, not zero planting.

## Citation

Foley et al., *StableBound: Stabilizing Administrative Statistics Across Changing Boundaries, with a District
Crop Record and Administrative Lineage for India*, Earth System Science Data (in review); dataset
https://doi.org/10.5281/zenodo.21653283. Boundaries derived from Geolocet district boundaries
(https://geolocet.com), redistributed with permission; attribution to Geolocet is required in onward use.
"""
    path.write_text(text)


def step_product(manifest: Path) -> None:
    ensure_proj()
    import geopandas as gpd

    agg = BUILD / "06_stabilized"
    PRODUCT.mkdir(parents=True, exist_ok=True)
    for stale in PRODUCT.iterdir():
        if stale.is_file():
            stale.unlink()

    tidy = with_package_provenance(pd.read_csv(agg / "crop_stats_stabilized.csv", low_memory=False),
                                   pd.read_csv(agg / "stats_aggregated.csv", low_memory=False))
    fold_report = pd.read_csv(BUILD / "fold_report.csv")
    product = build_product(tidy, fold_report)
    product.to_csv(PRODUCT / PRODUCT_FILE, index=False)
    shutil.copy(agg / "crop_stats_stabilized.csv", PRODUCT / "kharif_stabilized_1997_tidy.csv")
    print(f"  {PRODUCT_FILE}: {len(product):,} rows, {product['stable_id'].nunique()} stable ids, "
          f"{product['crop'].nunique()} crops, {product['year'].min()}-{product['year'].max()}")

    built_boundary = agg / f"stable_{BASE_YEAR}.geojson"
    shutil.copy(built_boundary, PRODUCT / built_boundary.name)
    gdf = gpd.read_file(built_boundary)
    gdf.to_file(PRODUCT / f"stable_{BASE_YEAR}.gpkg", driver="GPKG")

    snapshots = pd.read_csv(REPO / "out" / "03_admin_snapshots.csv", low_memory=False)
    groups = read_groups(built_boundary)
    lookup = group_lookup(groups, snapshots)
    lookup.to_csv(PRODUCT / "stable_groups_lookup.csv", index=False)
    coverage = coverage_table(product, lookup)
    coverage.to_csv(PRODUCT / "coverage_by_state_year.csv", index=False)

    delta = boundary_delta(SHIPPED_BOUNDARY, built_boundary) if SHIPPED_BOUNDARY.exists() else None
    if delta is not None:
        delta.to_csv(PRODUCT / "boundary_delta.csv", index=False)
        n_old = len(read_groups(SHIPPED_BOUNDARY))
        merges = delta[delta["kind"] == "merge"]
        print(f"  boundary: {n_old} released groups -> {len(groups)} built; "
              f"{len(merges)} built groups span more than one released group")
        for _, row in merges.iterrows():
            print(f"    {row['built_stable_id']} <- {row['released_groups_spanned']}")
    for name in ("fold_report.csv",):
        shutil.copy(BUILD / name, PRODUCT / name)
    seam = BUILD / "02c_upag" / "seam_report.csv"
    if seam.exists():
        shutil.copy(seam, PRODUCT / "seam_report.csv")
    print("  product files written; README and manifest follow the cross-check")


def step_crosscheck(python: str) -> None:
    script = REPO / "analysis" / "upag_kharif_crosscheck.py"
    cmd = [python, str(script), "--build", str(BUILD), "--product", str(PRODUCT)]
    print(f"\n$ {' '.join(Path(c).name if c.startswith(str(REPO)) else c for c in cmd)}")
    proc = subprocess.run(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (BUILD / "logs" / "crosscheck.log").write_text(proc.stdout)
    print(textwrap.indent("\n".join(proc.stdout.strip().splitlines()[-14:]), "    "))
    if proc.returncode:
        raise SystemExit(f"cross-check failed (exit {proc.returncode}); log in {BUILD / 'logs'}")


def gather_facts() -> dict:
    """The measured numbers both READMEs quote, from the product files on disk."""
    product = pd.read_csv(PRODUCT / PRODUCT_FILE, low_memory=False)
    fold_report = pd.read_csv(PRODUCT / "fold_report.csv")
    groups = read_groups(PRODUCT / f"stable_{BASE_YEAR}.geojson")
    states = upag_states_by_ag_year()
    missing_2024 = sorted(states.get(2023, set()) - states.get(2024, set()))
    summary_path = PRODUCT / "crosscheck_upag_kharif_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    lines = []
    for test, r in summary.get("tests", {}).items():
        lines.append(f"- **{test}**: {r['n_matched']:,} district-crop-year cells matched, "
                     f"{r['pct_within_tol']:.2f}% within {r['tol_pct']:.1f}%, total area differs by "
                     f"{r['total_area_diff_pct']:+.2f}%")
    if "seam_2023" in summary:
        s = summary["seam_2023"]
        lines.append(f"- **2023-24 seam**, our folded Kharif against the workbook's Kharif rows: "
                     f"{s['n_matched']:,} cells, {s['pct_identical']:.2f}% identical")
    unmatched = pd.read_csv(BUILD / "04_matching" / "unmatched.csv")
    recent = unmatched[unmatched["Year"] >= 2023]
    unmatched_note = ("Every 2023–24 UPAG district matched a lineage id." if recent.empty else
                      f"{len(recent)} (state, district, year) triples from 2023 on did not match a "
                      f"lineage id and are absent: " +
                      "; ".join(f"{r['Admin 2']} {r['Year']}" for _, r in recent.iterrows()) + ".")
    delta_path = PRODUCT / "boundary_delta.csv"
    if delta_path.exists():
        delta = pd.read_csv(delta_path)
        merges = delta[delta["kind"] == "merge"]
        n_old = len(read_groups(SHIPPED_BOUNDARY))
        delta_note = (f"Against the released 1997 boundary ({n_old} groups) this one has {len(groups)}; "
                      f"{len(merges)} of its groups pool districts that the released file keeps in "
                      f"separate groups, each listed in `boundary_delta.csv`."
                      if len(merges) else
                      f"It has the same {len(groups)} groups as the released 1997 boundary.")
    else:
        delta_note = "The released 1997 boundary was not on disk to compare against."
    live = product[~product["late_reporting"]]
    last_year = int(product["year"].max())
    last_by_crop = product.groupby("crop")["year"].max()
    earlier = last_by_crop[last_by_crop < 2022]
    crops_earlier_note = ("" if earlier.empty else
                          f"{len(earlier)} end earlier because the source stopped filing them under a "
                          "Kharif-family label: "
                          + "; ".join(f"{c} ({y})" for c, y in earlier.sort_values().items()) + ".")
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO,
                            capture_output=True, text=True).stdout.strip() or "unknown"
    facts = dict(
        built=pd.Timestamp.now().strftime("%Y-%m-%d"), commit=commit,
        n_rows=len(product), n_groups=live["stable_id"].nunique(), n_polygons=len(groups) + 1,
        n_crops=product["crop"].nunique(), first_year=int(product["year"].min()),
        last_year=int(product["year"].max()), n_late=int(product["late_reporting"].sum()),
        n_fold_cells=len(fold_report), n_fold_differ=int(fold_report["seasons_differ"].sum()),
        n_area_only=int(fold_report["area_only"].sum()),
        n_des_dropped=json.loads((BUILD / "fold_counts.json").read_text())["n_des_rows_dropped_for_upag"],
        n_upag_crops=int((last_by_crop == last_year).sum()),
        crops_to_last=", ".join(sorted(last_by_crop[last_by_crop == last_year].index)),
        crops_stop_2022=", ".join(sorted(last_by_crop[last_by_crop == 2022].index)),
        crops_earlier_note=crops_earlier_note,
        n_states_2024=len(states.get(2024, ())), n_states_2023=len(states.get(2023, ())),
        missing_2024=", ".join(missing_2024) or "none",
        unmatched_note=unmatched_note, delta_note=delta_note,
        crosscheck_lines="\n".join(lines) or "- (cross-check not run)",
        n_moong_cells=sum(t["n_differ_by_cluster"].get("northwest_moong", 0)
                          for t in summary.get("tests", {}).values()),
    )
    return facts


#: What the collaborator gets: the statistics, the boundary, the names, one coverage
#: table, and a short README. Everything else in PRODUCT is our audit trail.
LEAN_FILES = (PRODUCT_FILE, f"stable_{BASE_YEAR}.gpkg", "stable_groups_lookup.csv",
              "coverage_by_state_year.csv")
LEAN = PRODUCT.parent / "kharif_1997_lean"


def write_lean_readme(path: Path, facts: dict) -> None:
    text = f"""# Kharif crop statistics for India on a stable 1997 district boundary

Built {facts['built']} from the StableBound India dataset (Foley et al., ESSD, in review;
https://doi.org/10.5281/zenodo.21653283). {facts['n_rows']:,} rows: one per stable group, harvest
year and crop, Kharif season only, {facts['first_year']}–{facts['last_year']}, {facts['n_crops']} crops.

## Files

- `{PRODUCT_FILE}` — the statistics
- `stable_{BASE_YEAR}.gpkg` — the boundary; join on `stable_id` (one polygon per stable group)
- `stable_groups_lookup.csv` — each group's state and present-day member districts
- `coverage_by_state_year.csv` — Kharif area by state and year; read it before calling a drop a decline

```python
import pandas as pd, geopandas as gpd
stats = pd.read_csv("{PRODUCT_FILE}", low_memory=False)
stats = stats[~stats.late_reporting]                      # {facts['n_late']} rows filed under a bare district id; drop them
groups = gpd.read_file("stable_{BASE_YEAR}.gpkg")
m = groups.merge(stats[(stats.crop == "Rice") & (stats.year == 2015)], on="stable_id", how="left")
```

## Columns

`stable_id`, `year` (harvest year; Kharif's harvest year equals the agricultural year's first year,
also given as `ag_year`), `crop`, `crop_code` (CPCv2), `area_ha`, `production_mt`, `yield_mt_ha`.
Rice production is milled rice, not paddy. `n_in_group` is the districts the group contained that
year; for each of area, production and yield, `<indicator>_n_constituents`, `_completeness`,
`_complete`, `_missing_unit_ids` and `_constituent_ids` say how many of them reported it and which.
A group of six districts of which four reported has completeness 0.67 and a sum over four, which
looks like a decline; filter on `area_complete` or a threshold and say which. Yield is computed only
from districts reporting both area and production. `source` is DES (through 2022) or UPAG (2023 on).

## Four things to know

1. **Kharif here is the Ministry's Kharif + Autumn + Winter summed per district.** Autumn and Winter
   are the eastern states' monsoon rice labels (88–99% of Odisha's, Bihar's, Assam's and West Bengal's
   Kharif-family area) and the Ministry itself folded them into Kharif from 2023-24. Summing them is
   the only definition that means the same thing in every state and across the 2023 seam.
2. **2023 and 2024 come from the UPAG portal**, the rest from the DES district tables. Where both
   carry a 2023 cell they are identical. UPAG publishes Kharif rows for {facts['n_upag_crops']} of the
   {facts['n_crops']} crops; the others end at 2022.
3. **2024 is incomplete at the source**: {facts['n_states_2024']} of {facts['n_states_2023']} states.
   Missing: {facts['missing_2024']}. Those states have no 2024 rows, which the completeness columns
   cannot show. Small millets' 2023–24 district values are also suspect at the source.
4. **Gaps are real, not boundary artefacts.** Jharkhand reports nothing in 2000–2001; Madhya Pradesh
   filed all of 2009-10 without seasons and so has no 2009 Kharif rows; Delhi is absent for 1997–2007
   and from 2021. A blank polygon is usually missing data, not zero planting.

Boundaries derived from Geolocet district boundaries (https://geolocet.com), redistributed with
permission; attribution to Geolocet is required in onward use.
"""
    path.write_text(text)


def lean_package(facts: dict, zip_it: bool) -> None:
    """The four data files and a short README, zipped separately."""
    LEAN.mkdir(parents=True, exist_ok=True)
    for stale in LEAN.iterdir():
        stale.unlink()
    for name in LEAN_FILES:
        shutil.copy(PRODUCT / name, LEAN / name)
    write_lean_readme(LEAN / "README.md", facts)
    size = sum(p.stat().st_size for p in LEAN.iterdir()) / 1e6
    print(f"  lean package: {len(LEAN_FILES) + 1} files, {size:.1f} MB in {LEAN}")
    if zip_it:
        archive = shutil.make_archive(str(LEAN), "zip", root_dir=LEAN.parent, base_dir=LEAN.name)
        print(f"  {archive}: {Path(archive).stat().st_size / 1e6:.1f} MB")


def finish(manifest: Path, zip_it: bool) -> None:
    """README with the measured facts, MANIFEST.json, the zips."""
    facts = gather_facts()
    commit = facts["commit"]
    write_readme(PRODUCT / "README.md", facts)

    files = sorted(p for p in PRODUCT.iterdir() if p.is_file() and p.name != "MANIFEST.json")
    manifest_payload = {
        "product": "kharif_1997", "built": facts["built"], "commit": commit,
        "n_files": len(files), "total_bytes": sum(p.stat().st_size for p in files),
        "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in files},
    }
    (PRODUCT / "MANIFEST.json").write_text(json.dumps(manifest_payload, indent=2) + "\n")
    for p in files:
        record(p, manifest, stage=STAGE)
    if zip_it:
        archive = shutil.make_archive(str(PRODUCT), "zip", root_dir=PRODUCT.parent,
                                      base_dir=PRODUCT.name)
        print(f"  {archive}: {Path(archive).stat().st_size / 1e6:.1f} MB")
    print(f"  README.md and MANIFEST.json written to {PRODUCT}")
    lean_package(facts, zip_it)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--from", dest="start", choices=STEPS, default="extend",
                    help="resume from this step, reusing the build dir's earlier outputs")
    ap.add_argument("--max-ag-year", type=int, default=LAST_AG_YEAR,
                    help="last UPAG agricultural year to admit (2024 = 2024-25)")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--no-zip", action="store_true")
    ap.add_argument("--lean-only", action="store_true",
                    help="rewrite only the lean package (and its zip) from the full build on disk")
    args = ap.parse_args()
    if args.max_ag_year != LAST_AG_YEAR:
        raise SystemExit("LAST_AG_YEAR is a module constant read by the fold and the README; "
                         "change it there rather than on the command line.")
    if args.lean_only:
        if not (PRODUCT / PRODUCT_FILE).exists():
            raise SystemExit(f"no full build at {PRODUCT}; run without --lean-only first")
        lean_package(gather_facts(), zip_it=not args.no_zip)
        return 0

    manifest = BUILD / "manifest.json"
    BUILD.mkdir(parents=True, exist_ok=True)
    if args.start == "extend":
        reset_stage(manifest, STAGE)
    todo = STEPS[STEPS.index(args.start):]
    if "extend" in todo:
        step_extend(args.python, manifest, args.max_ag_year)
    if "fold" in todo:
        print("\n== fold: Kharif + Autumn + Winter -> Kharif ==")
        step_fold(manifest)
    if "harmonize" in todo:
        step_harmonize(args.python, manifest)
    if "product" in todo:
        print("\n== product ==")
        step_product(manifest)
    if "crosscheck" in todo:
        step_crosscheck(args.python)
    print("\n== finish ==")
    finish(manifest, zip_it=not args.no_zip)
    return 0


if __name__ == "__main__":
    sys.exit(main())
