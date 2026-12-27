"""Build the interactive stable-boundary crop explorer as one self-contained HTML file.

The explorer is the manuscript's `fig:stable_boundary_viewer` and the interactive
viewer named in its data-availability statement.

**Base year.** A stable boundary belongs to a base year t0: its polygons are the
groups of districts that stay comparable from t0 on, and it is valid only for years
from t0 on (paper, `alg:BuildStableGroups`). The release's statistics use base year
1998 (`BASE_YEAR` in pipeline/_window.py). The explorer offers every base year from
1998 to 2022 on a slider: choosing t0 draws the t0 boundary, shows statistics
harmonised onto it, and limits the year slider to t0-2022. A later base year gives
finer polygons and a shorter record; the slider shows that trade-off directly.

Each base year's statistics come from stage 06 run with that base year:

    python pipeline/06_harmonize.py --base-year 2010 --out-dir out/viewer/bases/2010 \
           --manifest out/viewer/bases/2010/manifest.json

`make viewer` does this for 1999-2022 (base year 1998 is the release itself,
out/06_stabilized/) and then runs this script. The boundary files these runs write
are the released ones (`products/stable_boundaries/stable_<year>.geojson` in the deposit); the
statistics for base years other than 1998 are computed by the released code but are
not themselves released, and the explorer says so when such a base year is shown.

**Polygons shared between base years are stored once, and only when identical.**
Most groups are the same under neighbouring base years. A polygon of a later base
year reuses one stored for an earlier base year only when (a) its outline, as drawn,
is the same path string, and (b) its statistics from the later base year on are the
same cells with the same values, after the rounding the explorer uses. Anything else
is stored separately. Names and district counts are kept per base year. The build
log reports how many polygons were reused and how many candidates were refused.

**Refuses to build** when a base year's statistics carry stable ids that its boundary
lacks: on a map, a missing unit looks like a reporting gap. `--allow-partial`
overrides this, for diagnosis only.

**No basemap, no Leaflet, no CDN.** Geometry is inline SVG, so the file works offline,
from `file://`. Size is kept down by simplifying geometry to ``--simplify`` degrees,
projecting every base year to one shared 1000-unit SVG viewBox rounded to 0.1 unit
(``to_paths``), and embedding the payload gzipped and base64-encoded, inflated in the
browser with `DecompressionStream`.

URL parameters select a view, so a figure can be regenerated headlessly:
?base=2010&crop=rice&year=2016&var=p&season=-1&scale=fixed&norm=log&panel=0

    python viewer/build_viewer.py                       # every base year, 1998-2022
    python viewer/build_viewer.py --bases 1998          # the release base year only
    python viewer/build_viewer.py --simplify 0.005 --out out/viewer/viewer.html
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from _paths import ensure_proj, path_for, record, reset_stage, resolve_root  # noqa: E402

ensure_proj()

import geopandas as gpd  # noqa: E402

VAR_RE = re.compile(r"^(?P<crop>.+)_(?P<kind>area_ha|production_mt)$")
# --- Season overlap, recounted at base 1998 after the Whole Year rule (2026-12-23) ---
# Why: the earlier note said seasonal and "Whole Year" rows never coexist for the same
# (id, year). That holds for rice (0 of 12,098 (id, year) area cells) but not for every
# crop: 453 of 244,381 (id, crop, year) area cells carry both, in 16 crops. In 441 the
# same district has both, because it switched between season and Whole Year reporting:
# harvest year Y then holds Rabi or Summer of agricultural year Y-1 and Whole Year of Y
# (Adilabad dry chillies 1999: Rabi 1998-99 700 ha + Whole Year 1999-00 8,980 ha; stage
# 05 has 490 such district cells, none pairing Whole Year with Kharif, Autumn or Winter,
# and none with a Whole Year row the rule dated at the second year). The other 12 are
# different districts of one group. No source row is summed twice, but such an "All
# seasons" total spans two agricultural years. Recorded, not changed. The Whole Year rule
# (pipeline/_whole_year_rule.py) halved these: it dates a Rabi-only state's Whole Year rows
# with its Rabi rows (stage 05 had 941 such district cells before it).
TOTAL_SEASON = "Total (all seasons)"

#: Shown under the panel when the base year on screen is not the release's. {base} is
#: filled in the browser. Accurate because stage 06 writes the same stable_<year>.geojson
#: whatever its base year (all 325 files of the 25 base-year runs checked byte-identical
#: to out/06_stabilized/, 2026-12-17), and the deposit ships those in products/stable_boundaries/.
#: Shown under the panel when the season is "Total (all seasons)".
TOTAL_NOTE = ("All-season area, production and yield are computed here from the seasonal "
              "values; they are not published in the dataset.")

NOTE = ("The {base} boundary is in the released files "
        "(products/stable_boundaries/stable_{base}.geojson). Its "
        "statistics are computed from the released inputs by the released code; the "
        "released statistics use the {default_base} boundary only.")


def load_geometry(agg: Path, base_year: int, simplify: float):
    shp = agg / f"stable_{base_year}.geojson"
    if not shp.exists():
        raise SystemExit(f"stable boundary not found: {shp}")
    boundaries = gpd.read_file(shp)
    # preserve_topology=True so simplification cannot punch holes between
    # neighbours or collapse a small district to nothing -- the viewer is
    # interactive and a missing polygon is a missing district.
    boundaries["geometry"] = boundaries.geometry.simplify(
        simplify, preserve_topology=True)
    return boundaries


def to_paths(boundaries, bounds, precision: int = 1):
    """Project to a 1000-unit-wide viewBox and emit one SVG path per polygon.

    Equirectangular with a cos(mid-latitude) correction on x. Without a tile
    basemap to align to there is nothing to match, and this keeps India's shape
    close to a conventional map without pulling in a projection library.

    ``bounds`` (minx, miny, maxx, maxy) fixes the projection. Every base year is
    drawn with the same bounds, so one polygon projects to the same path string
    whichever base year it belongs to.
    """
    minx, miny, maxx, maxy = bounds
    import math
    # A degree of longitude is shorter than a degree of latitude everywhere but
    # the equator, by cos(latitude). Applying it at the map's mid-latitude keeps
    # India from looking stretched sideways.
    longitude_scale = math.cos(math.radians((miny + maxy) / 2))
    VIEWBOX_WIDTH = 1000.0
    units_per_degree = VIEWBOX_WIDTH / ((maxx - minx) * longitude_scale)
    viewbox_height = (maxy - miny) * units_per_degree

    def to_viewbox(lon, lat):
        """Longitude/latitude to SVG viewBox coordinates.

        y is flipped (maxy - lat) because SVG's origin is top-left and grows
        downward, while latitude grows upward.
        """
        return (round((lon - minx) * longitude_scale * units_per_degree, precision),
                round((maxy - lat) * units_per_degree, precision))

    def ring(coords):
        """One closed SVG subpath: moveto the first point, lineto the rest."""
        commands = []
        for position, (lon, lat) in enumerate(coords):
            x, y = to_viewbox(lon, lat)
            commands.append(f"{'M' if position == 0 else 'L'}{x} {y}")
        return "".join(commands) + "Z"

    def path(geom):
        """All rings of one geometry as a single SVG `d` string.

        Interior rings (holes) are emitted after the exterior; SVG's default
        fill rule then renders them as holes rather than as separate shapes.
        """
        if geom is None or geom.is_empty:
            return ""
        # A district can be a MultiPolygon (islands, exclaves); normalise so the
        # loop below handles one shape and many identically.
        polygons = geom.geoms if geom.geom_type == "MultiPolygon" else [geom]
        subpaths = []
        for polygon in polygons:
            subpaths.append(ring(list(polygon.exterior.coords)))
            for hole in polygon.interiors:
                subpaths.append(ring(list(hole.coords)))
        return "".join(subpaths)

    return [path(geom) for geom in boundaries.geometry], round(viewbox_height, 1)


#: Label for the polygon of the disputed northern area, which has no district id.
NO_DISTRICT_LABEL = "No district in the source statistics"


def load_names(root: Path, agg: Path, ids: list[str], nmod: list[int], base_year: int,
               shp_names: dict[str, str]) -> dict[str, str]:
    """The label shown for each stable polygon of one base year.

    A polygon pooling more than one district (n_modern > 1) is labelled with the
    base-year name of its own id: the district its stable_id names, as the base
    year's snapshot (out/03_admin_snapshots.csv) calls it. `name_history.csv` lists
    every member district for a year, so it cannot name a pooled group.

    A single-district polygon takes, in order of authority, each overriding the one
    before: the modern shapefile's name (only where nothing else names the id), the
    latest snapshot name, the base-year snapshot name, and the most recent name in
    that base year's `name_history.csv` (one name per year for these polygons, so
    the latest is well defined). A polygon with no district id (UNMATCHED_*) is
    labelled NO_DISTRICT_LABEL.
    """
    id_set = set(ids)
    names: dict[str, str] = {}
    snaps = root / "out" / "03_admin_snapshots.csv"
    if snaps.exists():
        snapshots = pd.read_csv(snaps, dtype=str)
        snapshots = snapshots[snapshots["ADM2_ID"].isin(id_set)].sort_values("YEAR")
        base_year_rows = snapshots[snapshots["YEAR"] == str(base_year)]
        # Latest name first, then the base-year name over the top: the base year
        # is what the stable groups are defined at.
        for source in (snapshots.drop_duplicates("ADM2_ID", keep="last"),
                       base_year_rows):
            names.update({unit_id: name
                          for unit_id, name in zip(source["ADM2_ID"],
                                                   source["ADM2_NAME"])
                          if isinstance(name, str) and name.strip()})
    names.update({unit_id: name for unit_id, name in shp_names.items()
                  if isinstance(name, str) and name.strip() and unit_id not in names})
    name_history_path = agg / "name_history.csv"
    if name_history_path.exists():
        name_history = pd.read_csv(name_history_path, dtype=str)
        name_history = name_history[name_history["stable_id"].isin(id_set)]
        name_history["year"] = pd.to_numeric(name_history["year"], errors="coerce")
        # Sorted by year, so the dict below keeps the most recent entry.
        name_history = name_history.sort_values("year").dropna(subset=["name"])
        names.update(dict(zip(name_history["stable_id"], name_history["name"])))
    base_names: dict[str, str] = {}
    if snaps.exists():
        base_names = dict(zip(base_year_rows["ADM2_ID"], base_year_rows["ADM2_NAME"]))
    for unit_id, n in zip(ids, nmod):
        if unit_id.startswith("UNMATCHED_"):
            names[unit_id] = NO_DISTRICT_LABEL
        elif n > 1:
            name = base_names.get(unit_id)
            if not (isinstance(name, str) and name.strip()):
                raise SystemExit(f"base {base_year}: pooled group {unit_id} has no name in the "
                                 f"{base_year} snapshot")
            names[unit_id] = name
    return names


YIELD_SUFFIX = "_yield_mt_ha"


def paired_sums(agg: Path, base_year: int) -> pd.DataFrame:
    """Area and production of the district rows that reported BOTH, per group and season.

    The dataset's yield pairs the two measures: a district counts in a cell's yield only
    if it reported both area and production in that (year, season). This rebuilds those
    paired sums from the district rows stage 06 aggregated for this base year
    (`crop_stats_long_release_window.csv`, stage 05's rows from the base year to the
    release end), routed to stable groups through the base year's `remap.json`.
    Returns columns year, season, crop, stable_id, area, production.
    """
    window = agg / "crop_stats_long_release_window.csv"
    remap_path = agg / "remap.json"
    for f in (window, remap_path):
        if not f.exists():
            raise SystemExit(f"base {base_year}: {f.name} not found in {agg}; rerun stage 06")
    rows = pd.read_csv(window)
    parts = rows["variable"].astype(str).str.extract(VAR_RE)
    rows = (rows.assign(crop=parts["crop"], kind=parts["kind"])
            .dropna(subset=["crop", "kind"]))
    rows = rows[rows["value"].notna() & (rows["year"] >= base_year)]
    keys = ["unit_id", "year", "season", "crop"]
    area = rows[rows["kind"] == "area_ha"]
    prod = rows[rows["kind"] == "production_mt"]
    both = area[keys].drop_duplicates().merge(prod[keys].drop_duplicates(), on=keys)
    remap = json.loads(remap_path.read_text())
    group = ["year", "season", "crop", "stable_id"]
    sums = {}
    for name, frame in (("area", area), ("production", prod)):
        frame = frame.merge(both, on=keys)
        # Routing as the package does it: a district outside the remap keeps its own id.
        frame = frame.assign(stable_id=frame["unit_id"].map(remap).fillna(frame["unit_id"]))
        sums[name] = frame.groupby(group)["value"].sum()
    return pd.concat(sums, axis=1).dropna().reset_index()


def load_cells(agg: Path, base_year: int, ids: list[str]):
    """One base year's statistics as cells, and its all-season yields.

    Cells are (crop, season, year, stable_id) with area and production (summed over the
    rows of a cell: a stable group is the sum of its member districts) and the
    dataset's own paired yield (`<crop>_yield_mt_ha`), null where it publishes none.
    Years before the base year are dropped: a stable boundary is valid only from its
    base year on (paper, `alg:BuildStableGroups`).

    All-season yields, per (crop, year, stable_id), follow the same pairing rule over
    every season at once: production over area, both summed over the district-season
    rows that reported both. The dataset publishes no all-season figure; this one is
    built from `paired_sums`, which is first checked to reproduce every published
    seasonal yield (relative difference below 1e-12; any other result stops the build).

    Returns the cells, the all-season yields, and counts for the build log.
    """
    stats = pd.read_csv(agg / "stats_aggregated.csv", low_memory=False)
    n_rows_all = len(stats)
    n_late = 0
    # Late-reporting rows sit under their own unit_id rather than a stable group and
    # have no polygon. Stage 06 refuses to build when one appears; this is a guard.
    if "late_reporting" in stats.columns:
        late = stats["late_reporting"].astype(bool)
        n_late = int(late.sum())
        stats = stats[~late]
    # The published seasonal yield, one value per cell.
    is_yield = stats["variable"].astype(str).str.endswith(YIELD_SUFFIX)
    yields = stats[is_yield & stats["stable_id"].isin(set(ids))]
    yields = (yields.assign(crop=yields["variable"].str[:-len(YIELD_SUFFIX)])
              .set_index(["crop", "season", "year", "stable_id"])["value"]
              .rename("yield_mt_ha"))
    if yields.index.duplicated().any():
        raise SystemExit(f"base {base_year}: more than one published yield in a cell")
    # `variable` packs crop and measure into one string ("rice_area_ha"). Rows the
    # pattern does not match (yield) are dropped, not passed on as a null crop.
    parts = stats["variable"].astype(str).str.extract(VAR_RE)
    stats = (stats.assign(crop=parts["crop"], kind=parts["kind"])
             .dropna(subset=["crop", "kind"]))
    n_stats_ids = stats["stable_id"].nunique()
    uncovered = sorted(set(stats["stable_id"]) - set(ids))
    stats = stats[stats["stable_id"].isin(set(ids))]
    wide = (stats.pivot_table(index=["crop", "season", "year", "stable_id"],
                              columns="kind", values="value", aggfunc="sum")
            .reset_index())
    # A measure absent everywhere leaves no column; create it as null.
    for c in ("area_ha", "production_mt"):
        if c not in wide.columns:
            wide[c] = pd.NA
    n_before = int((wide["year"] < base_year).sum())
    wide = wide[wide["year"] >= base_year].copy()
    wide["year"] = wide["year"].astype(int)
    # Every published yield must sit on an area/production cell.
    cell_index = pd.MultiIndex.from_frame(wide[["crop", "season", "year", "stable_id"]])
    yields = yields[yields.index.get_level_values("year") >= base_year]
    orphan = yields.index.difference(cell_index)
    if len(orphan):
        raise SystemExit(f"base {base_year}: {len(orphan)} published yields have no "
                         f"area/production cell, e.g. {list(orphan[:3])}")
    wide["yield_mt_ha"] = yields.reindex(cell_index).to_numpy()

    paired = paired_sums(agg, base_year)
    paired = paired[paired["stable_id"].isin(set(ids))]
    # Check: the seasonal paired yields rebuilt here equal the published ones.
    seasonal = (paired.set_index(["crop", "season", "year", "stable_id"])
                .pipe(lambda f: f["production"] / f["area"].where(f["area"] != 0)))
    published = yields.reindex(seasonal.index.union(yields.index))
    rebuilt = seasonal.reindex(published.index)
    same = ((published - rebuilt).abs() <= 1e-12 * published.abs()) | (published.isna() & rebuilt.isna())
    if not same.all():
        bad = published.index[~same.to_numpy()]
        raise SystemExit(f"base {base_year}: the paired sums do not reproduce {len(bad)} "
                         f"published seasonal yields, e.g. {list(bad[:3])}. Not building "
                         f"all-season yields from them.")
    total = paired.groupby(["crop", "year", "stable_id"])[["area", "production"]].sum()
    total_yield = (total["production"] / total["area"].where(total["area"] != 0)).dropna()
    total_yield = total_yield.rename("yield_mt_ha").reset_index()

    meta = {"n_rows_input": n_rows_all, "n_late_rows": n_late,
            "n_stats_ids": n_stats_ids, "n_uncovered_ids": len(uncovered),
            "uncovered_ids": uncovered[:20], "n_cells_before_base_year": n_before,
            "n_seasonal_yields": int(len(yields)), "n_all_season_yields": int(len(total_yield))}
    return wide, total_yield, meta


def _num(v):
    return None if pd.isna(v) else round(float(v), 3)


def _yld(v):
    """A yield to four significant digits, more than the explorer displays (it shows
    at most three decimals below 1 t/ha, two below 10 and one below 1,000)."""
    return None if pd.isna(v) else float(f"{float(v):.4g}")


def build_payload(root: Path, products: list[tuple[int, Path]], simplify: float,
                  default_base: int, data_root: Path | None = None,
                  layout: str = "crops", log=print) -> dict:
    """Every base year's polygons and statistics, with identical polygons stored once.

    ``products`` lists (base year, stage 06 output folder), in increasing base year.

    Storage is shared only between polygons that are the same on the map and in the
    numbers. A polygon of base year B reuses a stored polygon (first stored for an
    earlier base year B0) only when (a) its SVG path string is byte-identical, and
    (b) its cells equal the stored polygon's cells from year B on, exactly: the same
    (crop, season, year) cells, the same area and production values after rounding to
    3 decimals, the same seasonal and all-season yields after rounding to 4
    significant digits, and the same missing values. Any other polygon is stored on
    its own.
    Names and district counts are kept per base year, never shared.
    """
    products = sorted(products)
    # Shapefile names only fill gaps the snapshots leave (see load_names). Only a
    # missing file is tolerated; any other error stops the build.
    shp_names: dict[str, str] = {}
    if data_root is not None:
        mod_path = path_for("modern_shapefile", data_root, layout)
        if mod_path.exists():
            mod = gpd.read_file(mod_path)
            if "name" in mod.columns:
                shp_names = dict(zip(mod["unit_id"].astype(str), mod["name"]))
        else:
            log(f"  (modern shapefile absent; any id no snapshot names will show as a bare id: {mod_path.name})")

    geoms = {b: load_geometry(agg, b, simplify) for b, agg in products}
    # One projection for every base year, from the union of their bounds.
    bounds = [g.total_bounds for g in geoms.values()]
    union = (min(b[0] for b in bounds), min(b[1] for b in bounds),
             max(b[2] for b in bounds), max(b[3] for b in bounds))

    per_base, cell_tables, total_tables = [], {}, {}
    for b, agg in products:
        g = geoms[b]
        paths, height = to_paths(g, union)
        ids = list(g["stable_id"].astype(str))
        if len(set(ids)) != len(ids):
            raise SystemExit(f"base {b}: duplicate stable_id in stable_{b}.geojson")
        nmod = ([int(v) if pd.notna(v) else 1 for v in g["n_modern"]]
                if "n_modern" in g.columns else [1] * len(ids))
        members = (list(g["source_ids"].astype(str)) if "source_ids" in g.columns
                   else [""] * len(ids))
        names = load_names(root, agg, ids, nmod, b, shp_names)
        wide, total_yield, meta = load_cells(agg, b, ids)
        cell_tables[b] = wide
        total_tables[b] = total_yield
        per_base.append(dict(year=b, ids=ids, paths=paths, nmod=nmod, members=members,
                             names=[names.get(i, i) for i in ids], meta=meta))

    # Global crop, season and year lists: the union over base years.
    all_cells = pd.concat(cell_tables.values(), ignore_index=True)
    crops = sorted(all_cells["crop"].unique())
    seasons = sorted(all_cells["season"].dropna().unique())
    years = list(range(int(all_cells["year"].min()), int(all_cells["year"].max()) + 1))
    c_ix = {v: i for i, v in enumerate(crops)}
    s_ix = {v: i for i, v in enumerate(seasons)}
    del all_cells

    # Shared storage. Each unit: path, its cells (from the first base year that
    # stored it), and that base year.
    unit_paths: list[str] = []
    unit_cells: list[list[tuple]] = []
    unit_totals: list[list[tuple]] = []
    unit_first: list[int] = []
    unit_members: list[set[str]] = []
    by_path: dict[str, list[int]] = {}
    # For the report: every candidate pairing and why it was refused.
    stats_ = {"n_polygons": 0, "n_shared": 0, "refused_cells": [], "same_members_other_path": 0,
              "shared_with_other_members": 0}
    first_unit_by_members: dict[tuple, list[int]] = {}
    for entry in per_base:
        b = entry["year"]
        wide = cell_tables[b]
        wide = wide.assign(c=wide["crop"].map(c_ix), s=wide["season"].map(s_ix))
        wide = wide.sort_values(["stable_id", "c", "s", "year"])
        cells_by_id = {sid: [(int(c), int(s), int(y), _num(a), _num(p), _yld(q))
                             for c, s, y, a, p, q in zip(grp["c"], grp["s"], grp["year"],
                                                         grp["area_ha"], grp["production_mt"],
                                                         grp["yield_mt_ha"])]
                       for sid, grp in wide.groupby("stable_id", sort=False)}
        tot = total_tables[b].assign(c=total_tables[b]["crop"].map(c_ix))
        tot = tot.sort_values(["stable_id", "c", "year"])
        totals_by_id = {sid: [(int(c), int(y), _yld(v))
                              for c, y, v in zip(grp["c"], grp["year"], grp["yield_mt_ha"])]
                        for sid, grp in tot.groupby("stable_id", sort=False)}
        units = []
        for i, sid in enumerate(entry["ids"]):
            stats_["n_polygons"] += 1
            path, cells = entry["paths"][i], cells_by_id.get(sid, [])
            totals = totals_by_id.get(sid, [])
            mset = frozenset(entry["members"][i].split(","))
            match = None
            for u in by_path.get(path, []):
                stored = [cell for cell in unit_cells[u] if cell[2] >= b]
                stored_totals = [t for t in unit_totals[u] if t[1] >= b]
                if stored == cells and stored_totals == totals:
                    match = u
                    break
                stats_["refused_cells"].append((b, sid, unit_first[u], u))
            if match is None:
                if any(unit_paths[u] != path for u in first_unit_by_members.get(mset, [])):
                    stats_["same_members_other_path"] += 1
                match = len(unit_paths)
                unit_paths.append(path)
                unit_cells.append(cells)
                unit_totals.append(totals)
                unit_first.append(b)
                unit_members.append(mset)
                by_path.setdefault(path, []).append(match)
                first_unit_by_members.setdefault(mset, []).append(match)
            else:
                stats_["n_shared"] += 1
                if unit_members[match] != mset:
                    stats_["shared_with_other_members"] += 1
            units.append(match)
        entry["units"] = units

    y_ix = {y: i for i, y in enumerate(years)}
    flat = {"c": [], "s": [], "y": [], "a": [], "p": [], "q": []}
    offsets = [0]
    for cells in unit_cells:
        for c, s, y, a, p, q in cells:
            flat["c"].append(c); flat["s"].append(s); flat["y"].append(y_ix[y])
            flat["a"].append(a); flat["p"].append(p); flat["q"].append(q)
        offsets.append(len(flat["c"]))
    # All-season yields, per stored polygon: (crop, year, value), at tcells[toff[u]..toff[u+1]].
    tflat = {"c": [], "y": [], "v": []}
    toffsets = [0]
    for totals in unit_totals:
        for c, y, v in totals:
            tflat["c"].append(c); tflat["y"].append(y_ix[y]); tflat["v"].append(v)
        toffsets.append(len(tflat["c"]))

    for entry in per_base:
        b = entry["year"]
        present = sorted(cell_tables[b]["year"].unique())
        if present and (present[0] != b or present != list(range(b, present[-1] + 1))):
            log(f"  NOTE base {b}: its years are {present[0]}-{present[-1]}, not contiguous from {b}")

    log(f"  {len(per_base)} base years, {stats_['n_polygons']:,} polygons, "
        f"{len(unit_paths):,} stored once ({stats_['n_shared']:,} reused), "
        f"{offsets[-1]:,} stored cells")
    log(f"  reuse refused for {len(stats_['refused_cells'])} identical paths whose cells differ; "
        f"{stats_['same_members_other_path']} new polygons share a district set with a stored one "
        f"but not its path; {stats_['shared_with_other_members']} reused with a different district set")

    return {
        "defaultBase": default_base,
        "height": to_paths(geoms[products[0][0]].iloc[:0], union)[1],
        "crops": crops,
        "seasons": seasons,
        "years": years,
        "paths": unit_paths,
        "off": offsets,
        "cells": flat,
        "toff": toffsets,
        "tcells": tflat,
        "bases": [{"year": e["year"], "units": e["units"], "ids": e["ids"],
                   "names": e["names"], "nmod": e["nmod"],
                   "nUncovered": e["meta"]["n_uncovered_ids"]} for e in per_base],
        "meta": {"simplify_deg": simplify, "n_units": len(unit_paths),
                 "n_polygons": stats_["n_polygons"], "n_cells_stored": offsets[-1],
                 "dedupe": {k: (len(v) if isinstance(v, list) else v) for k, v in stats_.items()},
                 "refused_examples": stats_["refused_cells"][:20],
                 "per_base": {str(e["year"]): {k: v for k, v in e["meta"].items()} |
                              {"n_polygons": len(e["ids"]),
                               "n_cells": int(len(cell_tables[e["year"]]))}
                              for e in per_base}},
    }


HTML = r"""<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Stable Boundary Crop Explorer — India</title>
<style>
 /* --- light style, matching the lineage explorer (begin, 2026-12-24) --- why: Michael
    wanted one look for both pages: white ground, dark ink, square edges, the same text sizes.
    The panel and legend share the left column, clear of the map (2026-12-27). */
 :root{color-scheme:light;--bg:#fff;--panel:#fff;--line:#d9dcde;--txt:#22262a;--dim:#61686e;
       --accent:#22262a;--focus:#0b7d5d;--wash:#f4f5f5;--nodata:#e4e6e7}
 *{box-sizing:border-box}
 html,body{margin:0;height:100%;background:var(--bg);color:var(--txt);
   font:500 14px/1.45 "Avenir Next","Avenir","Nunito Sans","Helvetica Neue",Arial,sans-serif}
 button,input,select{font-family:inherit;font-weight:inherit}
 :focus-visible{outline:2px solid var(--focus);outline-offset:1px}
 #map{position:absolute;inset:10px 10px 10px 420px}   /* right of the panel and legend, which hide no district */
 svg{width:100%;height:100%;display:block;cursor:grab}
 svg.drag{cursor:grabbing}
 path.u{stroke:#4a4f54;stroke-width:.4;vector-effect:non-scaling-stroke}
 path.u:hover{stroke:#22262a;stroke-width:1.4}
 #panel{position:absolute;top:14px;left:14px;width:392px;background:var(--panel);
   border:1px solid var(--line);padding:16px 18px;
   max-height:calc(100% - 156px);overflow:auto}
 h1{font-size:17px;margin:0 0 12px;font-weight:700}
 .other{display:inline-block;margin:0 0 14px;padding:5px 10px;border:1px solid var(--line);color:inherit;text-decoration:none}
 .other:hover{background:var(--wash)}
 .row{display:grid;grid-template-columns:104px minmax(0,1fr);align-items:center;
   gap:10px;margin-bottom:10px}
 /* Grid and flex items default to min-width:auto, so a number input's intrinsic
    width (~150px) stops the row shrinking and pushes the reset button out of the
    panel. Both levels need an explicit 0. */
 .row > *{min-width:0}
 label{color:var(--txt)}
 select,input[type=range]{width:100%}
 select{appearance:none;-webkit-appearance:none;color:var(--txt);border:1px solid var(--line);
   border-radius:0;padding:6px 26px 6px 10px;font-size:14px;
   background:var(--bg) url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='10' height='6'%3E%3Cpath d='M0 0h10L5 6z' fill='%2322262a'/%3E%3C/svg%3E") right 10px center no-repeat}
 input[type=range]{appearance:none;-webkit-appearance:none;height:16px;margin:2px 0;border-radius:0;
   background:linear-gradient(var(--line),var(--line)) center/100% 3px no-repeat}
 input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:11px;height:16px;background:var(--txt)}
 input[type=range]::-moz-range-thumb{width:11px;height:16px;border:0;border-radius:0;background:var(--txt)}
 .seg{display:flex;border:1px solid var(--line);overflow:hidden}
 .seg button{flex:1;background:var(--bg);color:var(--txt);border:0;padding:6px 4px;
   font-size:14px;cursor:pointer}
 .seg button+button{box-shadow:inset 1px 0 var(--line)}
 .seg button[aria-pressed=true]{background:var(--txt);color:#fff;box-shadow:none}
 .seg button:not([aria-pressed=true]):hover,#play:hover,.mm button:not(:disabled):hover{background:var(--wash)}
 .mm{display:flex;gap:6px;align-items:center;min-width:0}
 .mm input{flex:1 1 0;width:100%;min-width:0;background:var(--bg);color:var(--txt);
   border:1px solid var(--line);border-radius:0;padding:5px 8px;font-size:13px}
 .mm button{flex:0 0 28px;background:var(--bg);border:1px solid var(--line);
   color:var(--txt);height:29px;cursor:pointer;padding:0}
 /* Shown at all times so the range in use is always visible, but only editable
    under Custom -- hiding the row entirely made Custom undiscoverable. */
 .mm input:disabled,.mm button:disabled{opacity:.45;cursor:not-allowed}
 .yr{display:flex;align-items:center;gap:10px}
 .yr b{font-size:17px;color:var(--accent);min-width:46px;text-align:right}
 #play{background:var(--bg);border:1px solid var(--line);color:var(--accent);
   width:32px;height:28px;cursor:pointer;font-size:11px}
 .ends{display:flex;justify-content:space-between;color:var(--dim);font-size:12px;
   margin:-6px 0 10px 114px}
 #status{border-top:1px solid var(--line);margin-top:14px;padding-top:12px;
   color:var(--dim);font-size:13px}
 #status b{color:var(--accent)}
 #status .note{margin-top:8px;font-size:12px;line-height:1.4}
 .chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:9px}
 .chip{background:var(--bg);border:1px solid var(--line);
   padding:3px 8px;font-size:12px;color:var(--dim)}
 #legend{position:absolute;left:14px;bottom:14px;width:392px;background:var(--panel);
   border:1px solid var(--line);padding:12px 18px}
 #legend h2{font-size:13px;margin:0 0 8px;font-weight:600}
 #bar{height:11px;margin-bottom:5px}
 .lends{display:flex;justify-content:space-between;color:var(--dim);font-size:12px}
 .nod{display:flex;align-items:center;gap:7px;margin-top:9px;color:var(--dim);font-size:12px}
 .sw{width:13px;height:13px;background:var(--nodata);
   border:1px solid var(--line)}
 #tip{position:absolute;pointer-events:none;background:var(--bg);border:1px solid var(--txt);
   padding:6px 9px;font-size:12.5px;line-height:1.35;display:none;max-width:270px}
 #tip .n{font-weight:600;margin-bottom:2px}
 #tip .v{color:var(--accent)}
 #tip .m{color:var(--dim);font-size:12px;margin-top:3px}
 #err{position:absolute;inset:0;display:none;place-items:center;padding:40px;text-align:center}
 /* Narrow screens: the map on top, kept in view while the controls scroll under it. */
 @media(max-width:820px){
   html,body{height:auto}
   #map{position:sticky;inset:0 0 auto 0;z-index:1;height:min(105vw,52vh);background:var(--bg);border-bottom:1px solid var(--line)}
   #panel,#legend{position:static;width:auto;max-height:none;border:0}
   #panel{padding:14px 16px 4px}
   #legend{padding:12px 16px 18px}
   #tip{position:fixed;z-index:2}}
 /* --- light style, matching the lineage explorer (end) --- */
</style>
<div id="map"><svg id="svg"><g id="g"></g></svg></div>
<div id="panel">
  <h1>Stable Boundary Crop Explorer</h1>
  <a class="other" href="./lineage.html">Lineage explorer</a>
  <div class="row"><label for="crop">Crop</label><select id="crop"></select></div>
  <div class="row"><label for="season">Season</label><select id="season"></select></div>
  <div class="row"><label for="vari">Variable</label><select id="vari">
    <option value="p">Production (MT)</option>
    <option value="a">Area (ha)</option>
    <option value="y">Yield (MT/ha)</option>
  </select></div>
  <div class="row"><label for="base">Base year</label>
    <div class="yr"><input type="range" id="base"><b id="blab"></b>
      <span style="flex:0 0 32px"></span></div></div>
  <div class="ends"><span id="b0"></span><span id="b1"></span></div>
  <div class="row"><label for="year">Year</label>
    <div class="yr"><input type="range" id="year"><b id="ylab"></b>
      <button id="play" title="Animate">&#9654;</button></div></div>
  <div class="ends"><span id="y0"></span><span id="y1"></span></div>
  <div class="row"><label>Color range</label>
    <div class="seg" id="scale">
      <button data-v="auto" aria-pressed="false" title="Scale to the year on screen. Best contrast within a year, but colors mean something different each year.">Auto</button>
      <button data-v="fixed" aria-pressed="true" title="Scale across every year for this crop, season and variable, so color means the same thing as the slider moves.">Fixed</button>
      <button data-v="custom" aria-pressed="false" title="Set the range by hand. Values outside it clamp to the end colors rather than dropping out.">Custom</button>
    </div></div>
  <div class="row" id="rngrow"><label>Min / max</label>
    <div class="mm"><input type="text" inputmode="decimal" id="cmin" placeholder="min">
      <input type="text" inputmode="decimal" id="cmax" placeholder="max">
      <button id="rreset" title="Reset to the data range">&#8635;</button></div></div>
  <div class="row"><label>Color scale</label>
    <div class="seg" id="norm">
      <button data-v="log" aria-pressed="true">Log</button>
      <button data-v="linear" aria-pressed="false">Linear</button>
    </div></div>
  <div id="status"></div>
</div>
<div id="legend"><h2 id="lt"></h2><div id="bar"></div>
  <div class="lends"><span id="l0"></span><span id="l1"></span></div>
  <div class="nod"><span class="sw"></span> No data</div></div>
<div id="tip"></div>
<div id="err"><div><h2>This browser cannot inflate the embedded data.</h2>
  <p style="color:var(--dim)">The viewer needs <code>DecompressionStream</code>
  (Chrome&nbsp;80+, Safari&nbsp;16.4+, Firefox&nbsp;113+).</p></div></div>
<script id="payload" type="application/octet-stream">__PAYLOAD__</script>
<script>
const RAMP=[[255,255,204],[254,217,118],[254,153,41],[236,112,20],[204,76,2],[153,52,4],[102,37,6]];
function ramp(t){ if(!(t>=0)) return null; t=Math.max(0,Math.min(1,t));
  const x=t*(RAMP.length-1), i=Math.min(RAMP.length-2,Math.floor(x)), f=x-i;
  const a=RAMP[i],b=RAMP[i+1];
  return `rgb(${Math.round(a[0]+(b[0]-a[0])*f)},${Math.round(a[1]+(b[1]-a[1])*f)},${Math.round(a[2]+(b[2]-a[2])*f)})`; }
const fmt=n=>n==null?"\u2014":n===0?"0":
  Math.abs(n)>=1000?Math.round(n).toLocaleString():
  Math.abs(n)>=10?n.toFixed(1):
  Math.abs(n)>=1?n.toFixed(2):n.toFixed(3);

async function inflate(b64){
  const raw=atob(b64), u=new Uint8Array(raw.length);
  for(let i=0;i<raw.length;i++) u[i]=raw.charCodeAt(i);
  const ds=new DecompressionStream("gzip");
  const buf=await new Response(new Blob([u]).stream().pipeThrough(ds)).arrayBuffer();
  return JSON.parse(new TextDecoder().decode(buf));
}

(async function(){
 if(typeof DecompressionStream==="undefined"){
   document.getElementById("err").style.display="grid"; return; }
 const D=await inflate(document.getElementById("payload").textContent.trim());
 // One stable boundary per base year. A polygon that is the same under several base
 // years -- same outline, same numbers from the later base year on -- is stored once
 // (D.paths, with its cells at D.cells[D.off[u] .. D.off[u+1]]), and each base year
 // lists the stored polygons it draws (D.bases[b].units). The build checks both
 // conditions before it shares anything; see build_payload in build_viewer.py.
 const {crops,seasons,height,bases,defaultBase}=D;
 const ALLY=D.years, UPATHS=D.paths, OFF=D.off, CELLS=D.cells, TOFF=D.toff, TCELLS=D.tcells;
 const NS=seasons.length, NOTE=D.note, TOTAL_NOTE=D.totalNote;
 // The state of the base year on screen; setBase() fills it.
 let baseYear, ids, names, nmod, N=0, NY=0, years=[], idx=new Map(), tidx=new Map(), nodes=[];
 const key=(c,s,y)=>(c*NS+s)*NY+y;

 // Controls
 const $=id=>document.getElementById(id);
 crops.forEach((c,i)=>$("crop").add(new Option(c.replace(/_/g," "),i)));
 $("season").add(new Option("Total (all seasons)","-1"));
 seasons.forEach((s,i)=>$("season").add(new Option(s,i)));
 const rice=crops.indexOf("rice"); if(rice>=0) $("crop").value=rice;
 $("season").value="-1";
 $("base").min=0; $("base").max=bases.length-1;
 $("b0").textContent=bases[0].year; $("b1").textContent=bases[bases.length-1].year;
 // URL parameters, so a specific view is a link and the manuscript figure can be
 // regenerated headlessly instead of being a hand-taken screenshot:
 //   ?crop=rice&year=2016&var=p&season=-1&scale=fixed&norm=log&panel=0
 const Q=new URLSearchParams(location.search);
 let scaleMode=Q.get("scale")||"fixed", normMode=Q.get("norm")||"log";
 [...$("scale").children].forEach(x=>x.setAttribute("aria-pressed",x.dataset.v===scaleMode));
 [...$("norm").children].forEach(x=>x.setAttribute("aria-pressed",x.dataset.v===normMode));
 
 if(Q.has("crop")){ const i=crops.indexOf(Q.get("crop")); if(i>=0) $("crop").value=i; }
 if(Q.has("var"))   $("vari").value=Q.get("var");
 if(Q.has("season")){ const v=Q.get("season");
   const i = v==="-1"||v.toLowerCase()==="total" ? "-1" : String(seasons.indexOf(v));
   if(i!=="-1"+"0") $("season").value=i; }
 if(Q.get("panel")==="0") $("panel").style.display="none";
 if(Q.has("min")||Q.has("max")){
   if(Q.has("min")) $("cmin").value=Q.get("min");
   if(Q.has("max")) $("cmax").value=Q.get("max");
   scaleMode="custom";
   [...$("scale").children].forEach(x=>x.setAttribute("aria-pressed",x.dataset.v==="custom"));
   $("rngrow").hidden=false;
 }

 $("scale").addEventListener("click",e=>{const b=e.target.closest("button"); if(!b)return;
   const prev=scaleMode; scaleMode=b.dataset.v;
   [...$("scale").children].forEach(x=>x.setAttribute("aria-pressed",x===b));
   setRangeEditable();
   // Seed the boxes from whatever was on screen, so switching to Custom starts
   // from the current view instead of an empty form.
   if(scaleMode==="custom" && prev!=="custom"){
     $("cmin").value=+(lastLo.toPrecision(4)); $("cmax").value=+(lastHi.toPrecision(4)); }
   draw();});
 $("rreset").addEventListener("click",()=>{
   const [lo,hi]=dataRange(); $("cmin").value=+(lo.toPrecision(4));
   $("cmax").value=+(hi.toPrecision(4)); draw();});
 // The boxes are always on screen so the range in use is visible, but only Custom
 // may edit them. Hiding the row made Custom undiscoverable -- a reader had no way
 // to know the range was adjustable at all.
 function setRangeEditable(){
   const on = scaleMode==="custom";
   ["cmin","cmax","rreset"].forEach(id=>{ $(id).disabled = !on; });
 }

 // Parse leniently. A type=number input returns "" for anything the browser
 // dislikes -- "800,000" among them -- which silently falls back to the full
 // range and looks exactly like the control doing nothing. Strip separators and
 // read the number ourselves.
 const num=v=>{ const t=String(v).replace(/[,\s_]/g,""); 
   return t==="" ? NaN : Number(t); };
 ["cmin","cmax"].forEach(id=>{
   const el=$(id);
   // Select on focus: the boxes are seeded with the current range, so clicking in
   // and typing would otherwise APPEND -- 7255000 + "800000" = 7255000800000, a
   // max so large the map does not visibly change. That is the other way this
   // control reads as broken.
   el.addEventListener("focus",()=>el.select());
   ["input","change"].forEach(ev=>el.addEventListener(ev,()=>{
     if(scaleMode==="custom") draw();}));
 });
 // Crop production is heavy-tailed -- a handful of units carry a large share of
 // national output, so on a linear ramp almost everything reads as the palest
 // colour. Log is the default for that reason, matching the convention used in
 // the grid-noise notebook's production maps.
 $("norm").addEventListener("click",e=>{const b=e.target.closest("button"); if(!b)return;
   normMode=b.dataset.v;
   [...$("norm").children].forEach(x=>x.setAttribute("aria-pressed",x===b));
   draw();});

 // SVG
 const svg=$("svg"), g=$("g");
 svg.setAttribute("viewBox",`0 0 1000 ${height}`);
 svg.setAttribute("preserveAspectRatio","xMidYMid meet");

 // pan / zoom
 let vx=0,vy=0,vs=1;
 const apply=()=>g.setAttribute("transform",`translate(${vx} ${vy}) scale(${vs})`);
 svg.addEventListener("wheel",e=>{e.preventDefault();
   const r=svg.getBoundingClientRect(), mx=e.clientX-r.left, my=e.clientY-r.top;
   const k=Math.exp(-e.deltaY*0.0016), ns=Math.max(1,Math.min(40,vs*k));
   vx=mx-(mx-vx)*(ns/vs); vy=my-(my-vy)*(ns/vs); vs=ns; apply();},{passive:false});
 let drag=null;
 svg.addEventListener("pointerdown",e=>{drag={x:e.clientX-vx,y:e.clientY-vy};
   svg.classList.add("drag"); svg.setPointerCapture(e.pointerId);});
 svg.addEventListener("pointerup",e=>{drag=null; svg.classList.remove("drag");});
 svg.addEventListener("pointermove",e=>{ if(drag){vx=e.clientX-drag.x; vy=e.clientY-drag.y; apply();}});

 // tooltip
 const tip=$("tip"); let cur=null;
 g.addEventListener("mousemove",e=>{
   const t=e.target.closest("path.u"); if(!t){tip.style.display="none";cur=null;return;}
   const i=+t.dataset.i;
   if(i!==cur){cur=i;
     const v=cur_vals[i], unit=$("vari").value==="a"?"ha":$("vari").value==="p"?"MT":"MT/ha";
     tip.innerHTML=`<div class="n">${names[i]}</div>`+
       `<div class="v">${v==null?"no data":fmt(v)+" "+unit}</div>`+
       `<div class="m">${ids[i]}${nmod[i]>1?"  ·  "+nmod[i]+" districts":""}</div>`;}
   tip.style.display="block";
   tip.style.left=Math.min(e.clientX+14,innerWidth-262)+"px";
   tip.style.top=(e.clientY+14)+"px";});
 g.addEventListener("mouseleave",()=>{tip.style.display="none";cur=null;});

 // draw
 let cur_vals=new Array(N).fill(null);
 let fixedMax=null, fixedMin=null, fixedKey=null, lastLo=0, lastHi=1;
 let dataRange=()=>[0,1];
 function gather(c,s,y){
   const a=new Array(N).fill(null), p=new Array(N).fill(null);
   const add=(k)=>{const e=idx.get(k); if(!e)return;
     for(let j=0;j<e[0].length;j++){const i=e[0][j];
       if(e[1][j]!=null) a[i]=(a[i]||0)+e[1][j];
       if(e[2][j]!=null) p[i]=(p[i]||0)+e[2][j];}};
   if(s<0){ for(let ss=0;ss<NS;ss++) add(key(c,ss,y)); } else add(key(c,s,y));
   return [a,p];
 }
 // Yield is the dataset's paired yield, never area and production divided here: a
 // season's published yield, or for "Total" the all-season paired yield computed at
 // build time (both count only districts that reported area AND production). A cell
 // without one is "no data".
 function valuesFor(c,s,y,v){
   if(v==="y"){
     const out=new Array(N).fill(null);
     const e = s<0 ? tidx.get(c*NY+y) : idx.get(key(c,s,y));
     if(e){ const vals = s<0 ? e[1] : e[3];
       for(let j=0;j<e[0].length;j++) out[e[0][j]]=vals[j]; }
     return out;
   }
   const [a,p]=gather(c,s,y);
   return v==="a" ? a : p;
 }
 function draw(){
   const c=+$("crop").value, s=+$("season").value, y=+$("year").value, v=$("vari").value;
   $("ylab").textContent=years[y];
   cur_vals=valuesFor(c,s,y,v);
   // Fixed scale: max over every year for this crop/season/variable, so colour
   // means the same thing as the slider moves. Auto: this year only.
   // Log needs a real lower bound, not 0: log1p(v)/log1p(max) puts a 1,000 t unit
   // at 44% of the ramp when the max is 7.2 Mt, which floods the map with one
   // colour. Take vmin as the 2nd percentile of positive values -- low enough to
   // keep the small units distinguishable, high enough that a single near-zero
   // outlier does not set the whole scale.
   const lowPct=(arr)=>{ const w=arr.filter(q=>q!=null&&q>0).sort((a,b)=>a-b);
     return w.length ? w[Math.floor(w.length*0.02)] : 1; };
   let mx, mn;
   const fk=`${c}|${s}|${v}`;
   if(scaleMode==="fixed"||scaleMode==="custom"){
     if(fk!==fixedKey){ fixedKey=fk; fixedMax=0; let pool=[];
       for(let yy=0;yy<NY;yy++){ const w=valuesFor(c,s,yy,v);
         for(const q of w){ if(q!=null&&q>fixedMax) fixedMax=q; if(q!=null&&q>0) pool.push(q); } }
       fixedMin=lowPct(pool); }
     mx=fixedMax; mn=fixedMin;
   } else { mx=0; for(const q of cur_vals) if(q!=null&&q>mx) mx=q; mn=lowPct(cur_vals); }
   dataRange=()=>[normMode==="log"?mn:0, mx];
   // Range in use. Custom overrides; otherwise linear starts at 0 and log at the
   // 2nd-percentile floor computed above.
   let lo = normMode==="log" ? Math.max(mn,1e-9) : 0, hi = mx;
   if(scaleMode==="custom"){
     const a=num($("cmin").value), b=num($("cmax").value);
     if(isFinite(a)) lo=a; if(isFinite(b)) hi=b;
     // Mark a box the parser could not use, instead of ignoring it in silence.
     $("cmin").style.borderColor = ($("cmin").value.trim()&&!isFinite(a))?"#d64":"";
     $("cmax").style.borderColor = ($("cmax").value.trim()&&!isFinite(b))?"#d64":"";
     if(normMode==="log") lo=Math.max(lo,1e-9);
   }
   if(!(hi>lo)) hi=lo+Math.abs(lo||1)*1e-6;
   lastLo=lo; lastHi=hi;
   const lr=Math.log(hi)-Math.log(Math.max(lo,1e-9));
   // Both ends CLAMP rather than drop out. A unit above the max stays the darkest
   // colour and one below the min stays the palest -- it never turns into "no
   // data", which would misread as a reporting gap.
   const clamp=t=>Math.max(0,Math.min(1,t));
   const norm = normMode==="log"
     ? (q)=> q<=0 ? 0 : clamp((Math.log(q)-Math.log(Math.max(lo,1e-9)))/lr)
     : (q)=> clamp((q-lo)/(hi-lo));
   let n=0;
   for(let i=0;i<N;i++){
     const q=cur_vals[i];
     if(q==null){ nodes[i].setAttribute("fill","var(--nodata)"); continue; }
     n++; nodes[i].setAttribute("fill", ramp(norm(q)));
   }
   const unit=v==="a"?"Area (ha)":v==="p"?"Production (MT)":"Yield (MT/ha)";
   $("lt").textContent=unit+(normMode==="log"?"  ·  log scale":"");
   if(scaleMode!=="custom"){            // mirror the live range into the boxes
     $("cmin").value = fmt(lo).replace(/,/g,"");
     $("cmax").value = fmt(hi).replace(/,/g,"");
     $("cmin").style.borderColor=""; $("cmax").style.borderColor="";
   }
   const nBelow=cur_vals.filter(q=>q!=null&&q<lo).length;
   const nAbove=cur_vals.filter(q=>q!=null&&q>hi).length;
   $("l0").textContent=(nBelow?"\u2264 ":"")+fmt(lo);
   $("l1").textContent=(nAbove?"\u2265 ":"")+fmt(hi);
   // Sample the ramp through the same transform so the bar shows the mapping in use.
   const stops=[]; for(let k=0;k<=10;k++){
     const q = normMode==="log" ? Math.exp(Math.log(Math.max(lo,1e-9))+lr*k/10)
                                : lo+(hi-lo)*k/10;
     stops.push(`${ramp(norm(q))} ${k*10}%`); }
   $("bar").style.background=`linear-gradient(90deg,${stops.join(",")})`;
   $("status").innerHTML=`<b>${n}</b> stable units with data / ${N} total`+
     // 2026-12-17 (Michael): only the boundary chip stays; the season, scale and log chips
     // repeated the controls above, and clamping already shows as the legend's <= / >= marks.
     // The no-geometry warning stays: it appears only in an --allow-partial diagnostic build.
     `<div class="chips"><span class="chip">Boundary: ${baseYear}</span>`+
     (bases[bi].nUncovered?`<span class="chip">${bases[bi].nUncovered} ids without geometry</span>`:"")+
     `</div>`+
     (s<0?`<div class="note">${TOTAL_NOTE}</div>`:"")+
     (baseYear!==defaultBase?`<div class="note">${NOTE.replace(/\{base\}/g,baseYear)}</div>`:"");
 }
 ["crop","season","vari","year"].forEach(id=>$(id).addEventListener("input",draw));

 // Switch to base year bases[b]: its polygons, its cells from its base year on, and
 // a year slider that starts at the base year (a stable boundary is valid only from
 // its base year on). The calendar year on screen is kept when the new base allows it.
 let bi=0;
 function setBase(b){
   const prev = years.length ? years[+$("year").value] : null;
   bi=b; const B=bases[b]; baseYear=B.year;
   ids=B.ids; names=B.names; nmod=B.nmod; N=ids.length;
   const y0=ALLY.indexOf(baseYear); years=ALLY.slice(y0); NY=years.length;
   idx=new Map(); tidx=new Map();
   B.units.forEach((u,i)=>{
     for(let r=OFF[u];r<OFF[u+1];r++){
       const yy=CELLS.y[r]-y0; if(yy<0) continue;   // stored from an earlier base year
       const k=key(CELLS.c[r],CELLS.s[r],yy);
       let e=idx.get(k); if(!e){e=[[],[],[],[]]; idx.set(k,e);}
       e[0].push(i); e[1].push(CELLS.a[r]); e[2].push(CELLS.p[r]); e[3].push(CELLS.q[r]); }
     for(let r=TOFF[u];r<TOFF[u+1];r++){
       const yy=TCELLS.y[r]-y0; if(yy<0) continue;
       const k=TCELLS.c[r]*NY+yy;
       let e=tidx.get(k); if(!e){e=[[],[]]; tidx.set(k,e);}
       e[0].push(i); e[1].push(TCELLS.v[r]); } });
   while(g.firstChild) g.removeChild(g.firstChild);
   nodes=B.units.map((u,i)=>{
     const p=document.createElementNS("http://www.w3.org/2000/svg","path");
     p.setAttribute("d",UPATHS[u]); p.setAttribute("class","u"); p.dataset.i=i;
     g.appendChild(p); return p;});
   cur=null; tip.style.display="none"; cur_vals=new Array(N).fill(null); fixedKey=null;
   $("base").value=b; $("blab").textContent=baseYear;
   $("year").min=0; $("year").max=NY-1;
   $("year").value = prev==null||prev>years[NY-1] ? NY-1 : Math.max(0,years.indexOf(Math.max(prev,baseYear)));
   $("y0").textContent=years[0]; $("y1").textContent=years[NY-1];
 }
 $("base").addEventListener("input",()=>{ setBase(+$("base").value); draw(); });

 // animation
 let timer=null;
 $("play").addEventListener("click",()=>{
   if(timer){clearInterval(timer);timer=null;$("play").innerHTML="&#9654;";return;}
   $("play").innerHTML="&#9632;";
   timer=setInterval(()=>{ $("year").value=(+$("year").value+1)%NY; draw(); },650);});
 setRangeEditable();
 { const want = Q.has("base") ? +Q.get("base") : defaultBase;
   const b = bases.findIndex(x=>x.year===want);
   setBase(b>=0 ? b : bases.findIndex(x=>x.year===defaultBase)); }
 if(Q.has("year")){ const i=years.indexOf(+Q.get("year")); if(i>=0) $("year").value=i; }
 draw();
})();
</script>
"""


def parse_bases(text: str) -> list[int]:
    """'1998-2022' or '1998,2010' to a sorted list of years."""
    years: set[int] = set()
    for part in text.split(","):
        if "-" in part:
            a, b = (int(x) for x in part.split("-"))
            years.update(range(a, b + 1))
        else:
            years.add(int(part))
    return sorted(years)


def main() -> int:
    from _window import BASE_YEAR, RELEASE_END
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--data-root")
    parser.add_argument("--bases", default=f"{BASE_YEAR}-{RELEASE_END}",
                        help="base years to offer, e.g. 1998-2022 or 1998,2010 "
                             f"(default {BASE_YEAR}-{RELEASE_END})")
    parser.add_argument("--agg-dir", default=None,
                        help=f"stage 06 output for the release base year {BASE_YEAR} "
                             "(default out/06_stabilized)")
    parser.add_argument("--bases-dir", default=None,
                        help="folder holding one stage 06 output per other base year, "
                             "in <year>/ subfolders (default out/viewer/bases; "
                             "`make viewer` builds them)")
    parser.add_argument("--simplify", type=float, default=0.01,
                        help="geometry simplification tolerance in degrees")
    parser.add_argument("--out", default=None)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--allow-partial", action="store_true",
                        help="build even when a base year's statistics carry ids its "
                             "boundary lacks. For diagnosis, not for publication.")
    args = parser.parse_args()

    root = Path(args.repo)
    out = Path(args.out) if args.out else root / "out" / "viewer" / "stable_boundary_viewer.html"
    manifest = args.manifest or str(root / "out" / "manifest.json")
    agg_dir = Path(args.agg_dir) if args.agg_dir else root / "out" / "06_stabilized"
    bases_dir = Path(args.bases_dir) if args.bases_dir else root / "out" / "viewer" / "bases"
    reset_stage(manifest, "viewer")

    base_years = parse_bases(args.bases)
    default_base = BASE_YEAR if BASE_YEAR in base_years else base_years[0]
    products = []
    for b in base_years:
        agg = agg_dir if b == BASE_YEAR else bases_dir / str(b)
        if not (agg / "stats_aggregated.csv").exists():
            raise SystemExit(
                f"no stage 06 output for base year {b} in {agg}.\n"
                f"  Build it with: python pipeline/06_harmonize.py --base-year {b} "
                f"--out-dir {agg} --manifest {agg}/manifest.json\n"
                f"  (`make viewer` builds every base year it needs.)")
        products.append((b, agg))

    print(f"base years {base_years[0]}-{base_years[-1]} ({len(base_years)}), "
          f"default {default_base}, simplify {args.simplify} deg")
    data_root, layout = resolve_root(args.data_root)
    payload = build_payload(root, products, args.simplify, default_base,
                            data_root=data_root, layout=layout)
    payload["note"] = NOTE.replace("{default_base}", str(default_base))
    payload["totalNote"] = TOTAL_NOTE

    # A base year whose statistics carry stable ids its boundary lacks would draw
    # those units as "no data", indistinguishable from a reporting gap. Each base
    # year's product comes from stage 06 run on that year, so this should never
    # fire; it is checked per base year, not assumed.
    refused = []
    for b, m in payload["meta"]["per_base"].items():
        frac = m["n_uncovered_ids"] / max(m["n_stats_ids"], 1)
        if m["n_late_rows"]:
            print(f"  base {b}: {m['n_late_rows']} late-reporting rows left out (no polygon)")
        if m["n_uncovered_ids"]:
            print(f"  base {b}: {m['n_uncovered_ids']} of {m['n_stats_ids']} stats ids "
                  f"({frac:.1%}) have no polygon: {m['uncovered_ids'][:8]}")
        if frac > 0.02:
            refused.append(b)
    if refused and not args.allow_partial:
        raise SystemExit(
            f"\nREFUSING TO BUILD: base years {refused} have statistics whose stable ids have "
            f"no polygon on that base year's boundary.\n  Rebuild those base years' stage 06 "
            f"output (each with --base-year set to its own year), or pass --allow-partial "
            f"to build anyway (diagnosis only).")

    raw = json.dumps(payload, separators=(",", ":")).encode()
    # mtime=0 so two builds from the same inputs give the same file (gzip otherwise
    # stamps the current time into its header). Level 9: the file is shipped as is.
    b64 = base64.b64encode(gzip.compress(raw, compresslevel=9, mtime=0)).decode()
    html = HTML.replace("__PAYLOAD__", b64)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)

    print(f"  payload {len(raw)/1e6:.1f} MB raw -> {len(b64)/1e6:.1f} MB embedded")
    print(f"wrote {out}  ({out.stat().st_size/1e6:.1f} MB)")
    record(out, manifest, stage="viewer")
    return 0


if __name__ == "__main__":
    sys.exit(main())
