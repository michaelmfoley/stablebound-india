# data/

## `India_modern_with_ids.geojson`

The present-day district boundary file the pipeline and the figures read: 785 districts
as of the 2024 vintage, each carrying the canonical `unit_id` of the `stablebound` India
lineage, plus one feature with no `unit_id` for the disputed northern areas (below). Columns:
`name`, `unit_id`, geometry. (Until 2026-12-17 this said the file also carries a `state`
column; it does not. The state is used during matching and not kept.)

**Source.** Geolocet India district boundaries, <https://geolocet.com>, 2024 vintage. The
northern outline (Aksai Chin, and the Pakistan-administered areas) comes from geoBoundaries
IND ADM2, representative of 2021, <https://www.geoboundaries.org> (sources: Pathways Data
Pvt. Ltd. and lgdirectory.gov.in; licence ODbL 1.0).

**Derivation.** `tools/prepare_geolocet.py` and `tools/prepare_shapefile.py` in this
repository: the raw Geolocet file is joined to the official 2021 state boundaries to add a
state, then matched to the lineage on (name, state) to attach `unit_id`. Since 2026-12-17
`prepare_shapefile.py` then repairs the geometry (`repair_geometry`, every change listed in
its `repair_log.json`):

- 35 self-intersecting district polygons are made valid (0.45 km2 of area in all);
- a stray 0.9 km2 feature with no district ("Security Men Path Way", 83.04 E 24.22 N) is
  removed;
- the northern areas India claims are added from geoBoundaries, the only geometry taken
  from it (Geolocet's districts and coastline stay as they were): Aksai Chin (32,708 km2)
  joins Leh, and the Pakistan-administered areas (82,882 km2) become one feature named
  "Disputed area, no statistics" with no `unit_id`, which no statistic refers to;
- every place inside the outline that no district covered (39 gaps in Geolocet, 1,190 km2,
  the largest 1,161 km2 around the Gir forest; and about 200 slivers between the two
  drawings of the Line of Control, 176 km2) goes to the district geoBoundaries puts it in,
  e.g. 1,097 km2 to Gir Somnath, 62 km2 to Junagadh.

733 of the 785 districts keep their exact geometry. `tools/shapefile_vintage.py` dates
the result against the lineage.

**Terms.** Geolocet's district boundaries are published here, edited as described above,
with Geolocet's written permission (August 2026), which covers this file and the stable
boundary sets derived from it. We gratefully acknowledge Geolocet (https://geolocet.com) as
the source of the district boundaries. The northern outline and the gap fills contain data
from geoBoundaries IND ADM2 (Runfola et al., 2020, https://www.geoboundaries.org; ODbL 1.0).
