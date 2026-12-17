# tools — rebuilding India's prepared boundary files

These scripts turn India's source boundary files into the shapefile the
pipeline uses. They are developer
tooling, not pipeline stages: the pipeline reads their committed outputs and
never runs them. Their inputs are in this repository's gitignored `data/`
(the working tree; not the Zenodo deposit), resolved the way the pipeline
resolves everything (`pipeline/_paths.py`).

```sh
python tools/paths.py                 # are the pinned inputs present and unchanged?
python tools/prepare_geolocet.py      # trim the Geolocet product; add the `state` column
python tools/prepare_shapefile.py     # match the districts to lineage ids -> tools/_prepared/
```

| script | produces |
|---|---|
| `prepare_geolocet.py` | `data/boundary_sources/India_districts_2024/` (or `--out-dir`): the publishable Geolocet-derived district layer with a `state` column |
| `prepare_shapefile.py` | `tools/_prepared/` (or `--out-dir`): `India_modern_with_ids.geojson` (ids attached at the map's 2024 vintage, then the geometry repaired and the northern outline added; see `repair_geometry`), `repair_log.json`, `match_log.csv`, `match_review.txt`. The pipeline's copy is `data/India_modern_with_ids.geojson`. |
| `india_overrides.py` | the hand-confirmed name aliases `prepare_shapefile.py` applies |
| `paths.py`, `sources.toml` | resolve and checksum-pin the inputs (`python tools/paths.py --pin` refreshes the pins after a deliberate update) |
| `shapefile_vintage.py` | `out/tools/shapefile_vintage/<label>.{json,md}`: the year a district shapefile depicts, inferred from its district names against the lineage (`stablebound.snapshot.infer_year`). Runs on any shapefile (`--shapefile ... --label ...`); `make paper` runs it on three presets (Geolocet 2024, GADM 4.1, GAUL 2025), whose results the paper prints. In `analysis/` until 2026-12-16. |

`tools/_prepared/` is gitignored.

The India lineage these scripts read is the master in `lineage/`, loaded as
shipped through `lineage/stablebound.json` (`pipeline/_lineage.py`).

History: these scripts lived in the stablebound package as `tools/india/` until
2026-11-19 (before v0.1.4, as `regression/india/`), where they also
regenerated a copy of the India tables bundled inside the package
(`bundle_data.py`). The package no longer ships country data, so that script
was retired and the rest moved here, with the data they read.

`prepare_inputs.py`, an older duplicate of stage 05, was archived on 2026-12-16
(`archive/tools/`, see `archive/README.md`).
