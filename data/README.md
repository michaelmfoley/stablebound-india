# data/

## `India_modern_with_ids.geojson`

The present-day district boundary file the pipeline and the figures read: 785 districts
as of the 2024 vintage, each carrying the canonical `unit_id` of the `stablebound` India
lineage and a `state` column.

**Source.** Geolocet India district boundaries, <https://geolocet.com>, 2024 vintage.

**Derivation.** `tools/india/prepare_geolocet.py` and `tools/india/prepare_shapefile.py`
in the `stablebound` repository: the raw Geolocet file is joined to the official 2021 state
boundaries to add the `state` column, then matched to the lineage on (name, state) to
attach `unit_id`, and reduced to the columns above (4.3 MB of geometry against the raw
file's 28 MB). `analysis/shapefile_vintage.py` dates the result against the lineage and
finds vintage 2024 with zero mismatches.

**Terms.** Redistributed with Geolocet's permission (cleared August 2026). The licence
under which this derived file may be reused is stated in the Zenodo record for the dataset;
attribution to Geolocet is required in any onward use.

<!-- TODO(author): confirm the exact attribution sentence and licence name Geolocet asked
     for, here, in README.md §Data, and in the paper's availability statement. -->
