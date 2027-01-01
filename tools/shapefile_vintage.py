"""Date a district shapefile against the relationship table (paper Algorithm 2).

WHAT THIS ANSWERS
-----------------
Given any India district layer, in what year were its boundaries valid? The
relationship table can say: match the layer's names to lineage identifiers,
then find the year whose snapshot of districts best matches the set of
identifiers on the map. The residual mismatches at that year are the
interesting part -- a district the map has that the lineage says did not yet
exist, or one the lineage says existed that the map lacks, is either a lag in
the map, a gap in the table, or a naming problem.

The manuscript reports this for three layers. The Geolocet product the
pipeline uses (2024 vintage) is also checked on every run by stage 09. This
script runs all three as one command.

    python tools/shapefile_vintage.py --preset geolocet
    python tools/shapefile_vintage.py --preset gadm41
    python tools/shapefile_vintage.py --preset gaul2025
    python tools/shapefile_vintage.py --shapefile any.shp --name-column NAME --state-column STATE --label mine

WHERE THE INPUTS COME FROM
--------------------------
The Geolocet layer ships in this repository. GADM 4.1 (2022) is a public
download (https://geodata.ucdavis.edu/gadm/gadm4.1/json/gadm41_IND_2.json.zip)
and GAUL 2025 level 2 is FAO's global layer; neither is a pipeline input, so
neither ships in the deposit. The presets name them by logical name
(gadm41_shapefile, gaul2025_shapefile), resolved by pipeline/_paths.py: under the
working tree in data/shapefiles/, under the deposit in external/. Absent from a
deposit, the preset uses its results as shipped in the deposit's results/ folder;
absent from the working tree, it stops. These are demonstrations of
the capability, not inputs to the product.

OUTPUTS  out/tools/shapefile_vintage/<label>.json and <label>.md
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from _paths import ensure_proj, record, repo_path, resolve_root  # noqa: E402
from _paths import missing_outside_files, path_for, use_shipped_results  # noqa: E402

ensure_proj()

import geopandas as gpd  # noqa: E402

from _lineage import india_lineage  # noqa: E402
from stablebound.lineage import name_of_unit_in_year  # noqa: E402
from stablebound.snapshot import build_snapshot, infer_year  # noqa: E402

#: Preset layers. Paths are relative to the data root (working-tree layout);
#: the Geolocet one is repo-resident. Column names are the layers' own.
PRESETS = {
    "geolocet": dict(
        label="geolocet_2024",
        description="Geolocet India districts (OpenStreetMap-derived), the pipeline's reference map",
        shapefile=None,               # repo_path("modern_shapefile")
        # The shipped file already carries the matched ids (tools/
        # prepare_shapefile.py attached them at the 2024 vintage), so the
        # matching step is skipped and the ids are dated directly.
        name_column="name", state_column=None, where=None, id_column="unit_id",
    ),
    "gadm41": dict(
        label="gadm_4.1",
        description="GADM 4.1 level 2 (released July 2022)",
        shapefile="gadm41_shapefile",   # a logical name (pipeline/_paths.py)
        layer="gadm41_IND_2.json",
        name_column="NAME_2", state_column="NAME_1", where=None,
    ),
    "gaul2025": dict(
        label="gaul_2025",
        description="FAO GAUL 2025 level 2, India subset",
        shapefile="gaul2025_shapefile",   # a logical name (pipeline/_paths.py)
        layer="gaul_2025_l2.shp",
        name_column="GAUL2_NAME", state_column="GAUL1_NAME",
        where="ISO3_CODE = 'IND'",
    ),
}

CANDIDATE_YEARS = range(1991, 2026)


def read_layer(path: Path, layer: str | None, where: str | None) -> gpd.GeoDataFrame:
    """Read a shapefile, GeoJSON or a member of a zip, optionally filtered."""
    target = f"zip://{path}!{layer}" if (path.suffix == ".zip" and layer) else str(path)
    kwargs = {"engine": "pyogrio"}
    if where:
        kwargs["where"] = where
    return gpd.read_file(target, **kwargs)


def date_layer(gdf: gpd.GeoDataFrame, name_column: str, state_column: str | None,
               label: str, lineage, id_column: str | None = None) -> dict:
    """Match names to ids (or read them), infer the vintage, list the residual mismatches.

    ``lineage`` is India's, from ``pipeline/_lineage.india_lineage``. Its name
    rules (stablebound.json) are what ``propose_shapefile_mapping`` tidies the
    layer's names with.
    """
    graph = lineage.lineage
    baseline_ids = set(lineage.baseline["unit_id"].astype(str))

    # Step 1: names -> ids through the package's matcher, with the state column
    # disambiguating homonyms where the layer carries one. A layer that already
    # carries lineage ids (the pipeline's own map) is dated directly.
    if id_column:
        ids = gdf[id_column].astype(str)
        proposals = pd.DataFrame({
            "source_idx": range(len(gdf)),
            "source_name": gdf[name_column].astype(str),
            "proposed_unit_id": ids.where(gdf[id_column].notna() & (ids != "None"), ""),
            "method": ["id_column" if v else "unmatched"
                       for v in ids.where(gdf[id_column].notna() & (ids != "None"), "")],
        })
    else:
        proposal = lineage.propose_shapefile_mapping(
            gdf, name_column=name_column, coarse_column=state_column)
        proposals = proposal.proposals
    matched = proposals[proposals["method"] != "unmatched"]
    unmatched = proposals[proposals["method"] == "unmatched"]
    by_method = proposals["method"].str.replace(r"\(.*\)", "", regex=True).value_counts().to_dict()

    # Step 2: the vintage. Symmetric difference between the map's id set and
    # each year's snapshot, seeded with the baseline so units that never
    # changed do not count as mismatches in every year.
    units = set(matched["proposed_unit_id"].astype(str))
    best_year, mismatches = infer_year(units, graph, CANDIDATE_YEARS,
                                       additional_units=baseline_ids)

    # Step 3: what is left over at the best year, named so a reader can judge it.
    snapshot = build_snapshot(graph, best_year, additional_units=baseline_ids)
    extra_on_map = sorted(units - snapshot)
    missing_from_map = sorted(snapshot - units)

    def _named(ids: list[str], year: int) -> list[dict]:
        return [{"unit_id": u, "name": name_of_unit_in_year(graph, u, year)
                 or lineage.baseline.set_index("unit_id")["name"].get(u, "")}
                for u in ids]

    # Step 4: the package's own referential-integrity checks at that vintage.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if id_column:
            lineage.attach_shapefile(gdf, id_column=id_column, on_unmatched="keep",
                                     validate=True)
        else:
            lineage.attach_shapefile(gdf, mapping=proposals, name_column=name_column,
                                     coarse_column=state_column, on_unmatched="keep",
                                     validate=True)
    report = lineage.shapefile_report()

    # Duplicate ids: two polygons matched to one district (a homonym the state
    # column could not separate, or a genuinely split polygon).
    dup = matched.groupby("proposed_unit_id").size()
    duplicates = sorted(dup[dup > 1].index.astype(str))

    curve = {int(y): int(m) for y, m in sorted(mismatches.items())}
    second = sorted(curve.items(), key=lambda kv: (kv[1], kv[0]))[1] if len(curve) > 1 else None
    return {
        "label": label,
        "n_features": int(len(gdf)),
        "n_matched": int(len(matched)),
        "n_unmatched": int(len(unmatched)),
        "unmatched_names": unmatched["source_name"].astype(str).tolist()[:25],
        "match_methods": by_method,
        "n_duplicate_ids": len(duplicates),
        "duplicate_ids": duplicates[:25],
        "inferred_year": int(best_year),
        "mismatch_at_inferred_year": curve[int(best_year)],
        "runner_up": {"year": second[0], "mismatch": second[1]} if second else None,
        "mismatch_by_year": curve,
        "extra_on_map": _named(extra_on_map, best_year),
        "missing_from_map": _named(missing_from_map, best_year),
        "package_report": report,
    }


def render_markdown(result: dict, description: str) -> str:
    lines = [f"# Shapefile vintage: {result['label']}", "", description, "",
             f"- features: {result['n_features']}; matched to a lineage id: "
             f"{result['n_matched']}; unmatched: {result['n_unmatched']}",
             f"- match methods: {result['match_methods']}",
             f"- ids on more than one polygon: {result['n_duplicate_ids']}",
             f"- **inferred vintage: {result['inferred_year']}** "
             f"(mismatch {result['mismatch_at_inferred_year']}; runner-up "
             f"{result['runner_up']})", ""]
    if result["unmatched_names"]:
        lines += ["Unmatched names (first 25): " + ", ".join(result["unmatched_names"]), ""]
    lines += ["## Mismatch by candidate year", "",
              " ".join(f"{y}:{m}" for y, m in result["mismatch_by_year"].items()), ""]
    lines += [f"## On the map but not in the {result['inferred_year']} snapshot "
              f"({len(result['extra_on_map'])})", ""]
    lines += [f"- {r['unit_id']} {r['name']}" for r in result["extra_on_map"][:60]] or ["- none"]
    lines += ["", f"## In the {result['inferred_year']} snapshot but not on the map "
              f"({len(result['missing_from_map'])})", ""]
    lines += [f"- {r['unit_id']} {r['name']}" for r in result["missing_from_map"][:60]] or ["- none"]
    lines += ["", "## Package report", "", "```", result["package_report"], "```", ""]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root")
    parser.add_argument("--preset", choices=sorted(PRESETS))
    parser.add_argument("--shapefile", help="any layer geopandas can read (zip://path!member ok)")
    parser.add_argument("--layer", help="member name inside a .zip")
    parser.add_argument("--name-column")
    parser.add_argument("--state-column")
    parser.add_argument("--id-column", help="column already holding lineage ids (skips matching)")
    parser.add_argument("--where", help="pyogrio attribute filter, e.g. \"ISO3_CODE = 'IND'\"")
    parser.add_argument("--label")
    parser.add_argument("--out-dir", default="out/tools/shapefile_vintage")
    parser.add_argument("--manifest", default="out/manifest.json")
    args = parser.parse_args()

    if args.preset:
        preset = PRESETS[args.preset]
        if preset["shapefile"] is None:
            path = repo_path("modern_shapefile")
        else:
            root, _layout = resolve_root(args.data_root)
            path = path_for(preset["shapefile"], root, _layout)
            # Outside files: GADM and GAUL do not ship in the deposit. Without the layer, a
            # deposit run uses this preset's results as shipped (pipeline/_paths.py,
            # use_shipped_results).
            missing = missing_outside_files([preset["shapefile"]], root, _layout)
            if missing and _layout == "deposit":
                outputs = [f"tools/shapefile_vintage/{preset['label']}.{ext}" for ext in ("json", "md")]
                use_shipped_results(f"shapefile_vintage_{args.preset}", missing, root, _layout,
                                    manifest=args.manifest, stage="shapefile_vintage",
                                    recorded=tuple(outputs))
                return 0
        layer, name_column = preset.get("layer"), preset["name_column"]
        state_column, where = preset["state_column"], preset["where"]
        label, description = preset["label"], preset["description"]
        id_column = preset.get("id_column")
    else:
        if not (args.shapefile and args.name_column and args.label):
            raise SystemExit("--shapefile, --name-column and --label are required without --preset")
        path, layer = Path(args.shapefile), args.layer
        name_column, state_column, where = args.name_column, args.state_column, args.where
        label, description = args.label, f"{path.name} ({name_column})"
        id_column = args.id_column

    if not path.exists():
        raise SystemExit(
            f"layer not found: {path}\n  this is a demonstration input, not a pipeline "
            "input; see the module docstring for where to download it")

    print(f"reading {path}" + (f" [{layer}]" if layer else "") + (f" where {where}" if where else ""))
    gdf = read_layer(path, layer, where)
    print(f"  {len(gdf)} features; name column {name_column!r}"
          + (f", state column {state_column!r}" if state_column else ""))
    # The India lineage master, loaded as shipped (pipeline/_lineage.py). With no
    # data root configured it is read from this repo's own lineage/.
    lineage = india_lineage(args.data_root)
    result = date_layer(gdf, name_column, state_column, label, lineage, id_column=id_column)
    print(f"  matched {result['n_matched']}, unmatched {result['n_unmatched']}, "
          f"duplicate ids {result['n_duplicate_ids']}")
    print(f"  inferred vintage {result['inferred_year']} "
          f"(mismatch {result['mismatch_at_inferred_year']}, runner-up {result['runner_up']})")
    print(f"  extra on map: {len(result['extra_on_map'])}; missing from map: "
          f"{len(result['missing_from_map'])}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{label}.json"
    json_path.write_text(json.dumps(result, indent=2) + "\n")
    md_path = out_dir / f"{label}.md"
    md_path.write_text(render_markdown(result, description))
    for p in (json_path, md_path):
        record(p, args.manifest, stage="shapefile_vintage")
    print(f"wrote {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
