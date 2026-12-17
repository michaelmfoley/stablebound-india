"""Build the interactive stable-boundary crop explorer as one self-contained HTML file.

Reproduces `fig:stable_boundary_viewer` and the "interactive viewer" promised in
the manuscript's data-availability statement.

**This is a rebuild, not a port.** An earlier explorer read a schema that no
longer exists, predating the package's `stats_aggregated.csv` and
`stable_<year>.geojson`; its generator was not preserved. This file builds the
viewer from the current outputs.

**Choosing the base year.** A stable boundary belongs to a base year, and the
statistics must be harmonised onto that same year -- ``stable_id`` means "stable
group at year t0". So the base year is not a viewer setting, it is a property of
the inputs, and both steps must agree:

    python pipeline/06_harmonize.py --base-year 2010 --out-dir out/06_stabilized_2010
    python viewer/build_viewer.py --base-year 2010 \
           --agg-dir out/06_stabilized_2010 --out out/viewer/viewer_2010.html

The second step **refuses to build** if the two disagree, rather than quietly
dropping the units they do not share -- on a map, a missing unit is
indistinguishable from a reporting gap, and this repo has documented real state-level
reporting gaps that it would be confused with. Asking for 2010 against
statistics harmonised on the default base year leaves units without a polygon (18.3% when
the base was 1997) and stops with the commands above. ``--allow-partial`` overrides it for diagnosis.

**The year range follows the base year.** A stable boundary is valid only forward
from t0 -- the paper says so (`alg:BuildStableGroups`) and the package enforces it
(``validate_stats`` rejects rows earlier than the base year). So a 2010 build offers
2010-2022 on the slider, not 1998-2022, and stage 06 trims its input to match.

**BOUNDARY (Dynamic/Fixed) and START YEAR are still not reproduced** as *in-viewer*
controls, because switching base year inside one file would need every year's
statistics harmonised separately and bundled together. Building one file per base
year, as above, is the honest version of the same capability.

**No basemap, no Leaflet, no CDN.** The original's dark tile basemap needs network
access, which defeats an offline Zenodo bundle. Geometry is rendered as inline SVG
with no external dependency, so the file works from `file://` on a plane.

Size: the inputs are one base year's ~6 MB `stable_<year>.geojson` (25 of them,
1998-2022, if every year were bundled) plus a 78 MB `stats_aggregated.csv`. Two
measures bring the output to about 2 MB:

  * geometry simplified to ``--simplify`` degrees, projected to a 1000-unit SVG
    viewBox and rounded to 0.1 unit (``to_paths``);
  * the whole payload gzipped and base64-embedded, inflated in-browser via
    `DecompressionStream`.

(2026-12-17. Why: this listed a third measure, identical polygons shared across years
and stored once, "retained for a future START YEAR control". Nothing in this file does
that: it reads one base year's geometry. Sizes rechecked: 78 MB stats, 1.9 MB output.)

    python viewer/build_viewer.py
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
# --- Season overlap, rechecked on current data (2026-12-17) ---
# Why: the earlier note said seasonal and "Whole Year" rows never coexist for the same
# (id, year). That holds for rice (0 of 11,437 (id, year) area cells) but not for every
# crop: 774 of 228,171 (id, crop, year) area cells carry both, in 24 crops. In 772 the
# same district has both, because it switched between season and Whole Year reporting:
# harvest year Y then holds Rabi or Summer of agricultural year Y-1 and Whole Year of Y
# (Adilabad dry chillies 1999: Rabi 1998-99 700 ha + Whole Year 1999-00 8,980 ha; stage
# 05 has 941 such district cells, none pairing Whole Year with Kharif, Autumn or
# Winter). The other 2 are different districts of one group. No source row is summed
# twice, but such an "All seasons" total spans two agricultural years. Recorded, not changed.
TOTAL_SEASON = "Total (all seasons)"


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


def to_paths(boundaries, precision: int = 1):
    """Project to a 1000-unit-wide viewBox and emit one SVG path per polygon.

    Equirectangular with a cos(mid-latitude) correction on x. Without a tile
    basemap to align to there is nothing to match, and this keeps India's shape
    close to a conventional map without pulling in a projection library.
    """
    minx, miny, maxx, maxy = boundaries.total_bounds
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


def build_payload(root: Path, base_year: int, simplify: float,
                  agg: Path | None = None,
                  data_root: Path | None = None, layout: str = "crops") -> dict:
    agg = agg or root / "out" / "06_stabilized"
    g = load_geometry(agg, base_year, simplify)
    paths, height = to_paths(g)
    ids = list(g["stable_id"].astype(str))
    id_ix = {v: i for i, v in enumerate(ids)}
    # How many modern districts each stable polygon dissolves. Already in the file
    # and worth surfacing: it is what distinguishes a stable unit from a district.
    n_mod = ([int(v) if pd.notna(v) else 1 for v in g["n_modern"]]
             if "n_modern" in g.columns else [1] * len(ids))

    # Names, in order of authority. `name_history.csv` records only groups whose
    # name CHANGED -- 250 of 479 here -- so on its own it leaves 48% of the map
    # showing a bare id on hover. The snapshot and the shapefile cover the rest.
    names: dict[str, str] = {}
    # The stable boundary file carries no name column, so the last resort is the
    # modern shapefile.
    # --- Name coverage, rechecked on current data (2026-12-17) ---
    # Why: this said 250 of 482, and that the shapefile names three Assam ids found in
    # no snapshot (stablebound issue #7). At base 1998 (rechecked 2026-12-17, after the
    # boundary repair) the file has 530 polygons, the 1998 snapshot names all 529 IN ids
    # and the shapefile fills none. The one polygon left as a bare id is UNMATCHED_785,
    # the sentinel for the disputed northern area, which has no district id (it was
    # UNMATCHED_784, a stray feature, before the repair). The fallback stays for other inputs.
    shp_names: dict[str, str] = {}
    if data_root is not None:
        mod_path = path_for("modern_shapefile", data_root, layout)
        # Only absence is tolerated. An earlier version caught every exception here
        # and silently degraded on a plain NameError, leaving 3 polygons unnamed
        # with no indication why -- the failure mode this repo keeps documenting.
        if mod_path.exists():
            mod = gpd.read_file(mod_path)
            if "name" in mod.columns:
                shp_names = dict(zip(mod["unit_id"].astype(str), mod["name"]))
        else:
            # 2026-12-17: no fixed count here -- why: the "3" was the Assam case above,
            # which the snapshots now cover.
            print(f"  (modern shapefile absent; any id no snapshot names will show as a bare id: {mod_path})")

    snaps = root / "out" / "03_admin_snapshots.csv"
    if snaps.exists():
        snapshots = pd.read_csv(snaps, dtype=str)
        snapshots = snapshots[snapshots["ADM2_ID"].isin(id_ix)].sort_values("YEAR")
        base_year_rows = snapshots[snapshots["YEAR"] == str(base_year)]
        # Latest name first, then the BASE-YEAR name over the top: the base year
        # is what the stable groups are defined at, so its label is the one the
        # viewer should show where both exist.
        for source in (snapshots.drop_duplicates("ADM2_ID", keep="last"),
                       base_year_rows):
            names.update({unit_id: name
                          for unit_id, name in zip(source["ADM2_ID"],
                                                   source["ADM2_NAME"])
                          if isinstance(name, str) and name.strip()})

    # Shapefile names only FILL GAPS (`k not in names`): the snapshots are the
    # authority, and the shapefile is a different vintage.
    names.update({unit_id: name for unit_id, name in shp_names.items()
                  if isinstance(name, str) and name.strip() and unit_id not in names})

    name_history_path = agg / "name_history.csv"
    if name_history_path.exists():
        name_history = pd.read_csv(name_history_path, dtype=str)
        name_history = name_history[name_history["stable_id"].isin(id_ix)]
        name_history["year"] = pd.to_numeric(name_history["year"], errors="coerce")
        # Sorted by year, so the dict below keeps the LAST (most recent) entry.
        name_history = name_history.sort_values("year").dropna(subset=["name"])
        # Unconditional update: this file is curated, so it outranks everything above.
        names.update(dict(zip(name_history["stable_id"], name_history["name"])))

    stats = pd.read_csv(agg / "stats_aggregated.csv", low_memory=False)
    n_rows_all = len(stats)
    # Late-reporting rows sit under their own unit_id rather than a stable group;
    # they are not part of the harmonised product and have no polygon.
    # --- Late-reporting filter kept as a guard (2026-12-17) ---
    # Why: since the 2026-12-15 matcher fix there are none (all 799,294 rows False) and
    # stage 06 refuses to build if one appears. The release dropped the column, but
    # stats_aggregated.csv, the package's own output read here, still carries it.
    if "late_reporting" in stats.columns:
        stats = stats[~stats["late_reporting"].astype(bool)]
    # `variable` packs crop and measure into one string ("rice_area_ha"); split it
    # back out. dropna discards anything the pattern did not match rather than
    # letting it through as a null crop.
    parts = stats["variable"].astype(str).str.extract(VAR_RE)
    stats = (stats.assign(crop=parts["crop"], kind=parts["kind"])
             .dropna(subset=["crop", "kind"]))

    n_stats_ids = stats["stable_id"].nunique()
    uncovered = sorted(set(stats["stable_id"]) - set(id_ix))
    # Keep only rows the viewer can actually draw -- `uncovered` above records
    # what this discards, so the drop is reported rather than silent.
    stats = stats[stats["stable_id"].isin(id_ix)]

    # Long to wide: area and production become columns, so the viewer can show
    # both for a cell without a second lookup. aggfunc="sum" because a stable
    # group is the sum of its member districts.
    wide = (stats.pivot_table(index=["crop", "season", "year", "stable_id"],
                              columns="kind", values="value", aggfunc="sum")
            .reset_index())
    # A measure absent everywhere leaves no column at all; create it as null so
    # downstream code can index it unconditionally.
    for c in ("area_ha", "production_mt"):
        if c not in wide.columns:
            wide[c] = pd.NA

    # A stable boundary built at t0 is valid only for study windows beginning at
    # t0 or later (paper, Algorithm `alg:BuildStableGroups`: "valid for any study
    # window that begins in year t0 or later"). 2026-12-17, why: this cited Algorithm 3,
    # but `alg:MatchNames` now comes before it in the appendix, making it the fourth.
    # Earlier years cannot be resolved onto it -- a pre-t0
    # unit may correspond to several t0 groups -- so they are dropped rather than
    # drawn on a boundary that does not apply to them.
    n_before = int((wide["year"] < base_year).sum())
    dropped_years = sorted({int(y) for y in wide.loc[wide["year"] < base_year, "year"]})
    wide = wide[wide["year"] >= base_year]

    crops = sorted(wide["crop"].unique())
    seasons = sorted(wide["season"].dropna().unique())
    years = sorted(int(y) for y in wide["year"].unique())
    c_ix = {v: i for i, v in enumerate(crops)}
    s_ix = {v: i for i, v in enumerate(seasons)}
    y_ix = {v: i for i, v in enumerate(years)}

    def num(series):
        return [None if pd.isna(v) else round(float(v), 3) for v in series]

    cols = {
        "c": [c_ix[v] for v in wide["crop"]],
        "s": [s_ix[v] for v in wide["season"]],
        "y": [y_ix[int(v)] for v in wide["year"]],
        "i": [id_ix[v] for v in wide["stable_id"]],
        "a": num(wide["area_ha"]),
        "p": num(wide["production_mt"]),
    }

    return {
        "baseYear": base_year,
        "height": height,
        "ids": ids,
        "names": [names.get(i, i) for i in ids],
        "nmod": n_mod,
        "paths": paths,
        "crops": crops,
        "seasons": seasons,
        "years": years,
        "cols": cols,
        "meta": {
            "n_polygons": len(ids),
            "n_cells": len(wide),
            "n_rows_input": n_rows_all,
            "n_uncovered_ids": len(uncovered),
            "uncovered_ids": uncovered[:20],
            "n_cells_before_base_year": n_before,
            "years_dropped_before_base": dropped_years,
            "n_stats_ids": n_stats_ids,
            "simplify_deg": simplify,
        },
    }


HTML = r"""<!doctype html>
<meta charset="utf-8">
<title>Stable Boundary Crop Explorer — India</title>
<style>
 :root{--bg:#0d1117;--panel:#161b22e6;--line:#30363d;--txt:#e6edf3;--dim:#8b949e;
       --accent:#2dd4bf;--nodata:#2a2f37}
 *{box-sizing:border-box}
 html,body{margin:0;height:100%;background:var(--bg);color:var(--txt);
   font:13px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}
 #map{position:absolute;inset:0}
 svg{width:100%;height:100%;display:block;cursor:grab}
 svg.drag{cursor:grabbing}
 path.u{stroke:#0d1117;stroke-width:.4;vector-effect:non-scaling-stroke}
 path.u:hover{stroke:#fff;stroke-width:1.4}
 #panel{position:absolute;top:14px;left:14px;width:392px;background:var(--panel);
   border:1px solid var(--line);border-radius:10px;padding:16px 18px;
   backdrop-filter:blur(8px);max-height:calc(100% - 28px);overflow:auto}
 h1{font-size:15px;margin:0 0 14px;font-weight:600}
 .row{display:grid;grid-template-columns:104px minmax(0,1fr);align-items:center;
   gap:10px;margin-bottom:10px}
 /* Grid and flex items default to min-width:auto, so a number input's intrinsic
    width (~150px) stops the row shrinking and pushes the reset button out of the
    panel. Both levels need an explicit 0. */
 .row > *{min-width:0}
 label{font-size:10.5px;letter-spacing:.09em;color:var(--dim);text-transform:uppercase}
 select,input[type=range]{width:100%}
 select{background:#0d1117;color:var(--txt);border:1px solid var(--line);
   border-radius:6px;padding:7px 9px;font-size:13px}
 .seg{display:flex;border:1px solid var(--line);border-radius:6px;overflow:hidden}
 .seg button{flex:1;background:#0d1117;color:var(--dim);border:0;padding:7px 4px;
   font-size:12px;cursor:pointer}
 .seg button[aria-pressed=true]{background:#1f6f68;color:#fff}
 .mm{display:flex;gap:6px;align-items:center;min-width:0}
 .mm input{flex:1 1 0;width:100%;min-width:0;background:#0d1117;color:var(--txt);
   border:1px solid var(--line);border-radius:6px;padding:6px 8px;font-size:12px}
 .mm button{flex:0 0 28px;background:#0d1117;border:1px solid var(--line);
   color:var(--dim);border-radius:6px;height:29px;cursor:pointer;padding:0}
 /* Shown at all times so the range in use is always visible, but only editable
    under Custom -- hiding the row entirely made Custom undiscoverable. */
 .mm input:disabled,.mm button:disabled{opacity:.45;cursor:not-allowed}
 .yr{display:flex;align-items:center;gap:10px}
 .yr b{font-size:17px;color:var(--accent);min-width:46px;text-align:right}
 #play{background:#0d1117;border:1px solid var(--line);color:var(--accent);
   border-radius:6px;width:32px;height:28px;cursor:pointer;font-size:11px}
 .ends{display:flex;justify-content:space-between;color:var(--dim);font-size:10px;
   margin:-6px 0 10px 114px}
 #status{border-top:1px solid var(--line);margin-top:14px;padding-top:12px;
   color:var(--dim);font-size:12px}
 #status b{color:var(--accent)}
 .chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:9px}
 .chip{background:#0d1117;border:1px solid var(--line);border-radius:5px;
   padding:3px 8px;font-size:10.5px;color:var(--dim)}
 #legend{position:absolute;right:16px;bottom:16px;background:var(--panel);
   border:1px solid var(--line);border-radius:10px;padding:12px 14px;min-width:250px}
 #legend h2{font-size:12px;margin:0 0 8px;font-weight:600}
 #bar{height:11px;border-radius:3px;margin-bottom:5px}
 .lends{display:flex;justify-content:space-between;color:var(--dim);font-size:10.5px}
 .nod{display:flex;align-items:center;gap:7px;margin-top:9px;color:var(--dim);font-size:10.5px}
 .sw{width:13px;height:13px;border-radius:3px;background:var(--nodata);
   border:1px solid var(--line)}
 #tip{position:absolute;pointer-events:none;background:#161b22f2;border:1px solid var(--line);
   border-radius:7px;padding:7px 10px;font-size:12px;display:none;max-width:250px}
 #tip .n{font-weight:600;margin-bottom:2px}
 #tip .v{color:var(--accent)}
 #tip .m{color:var(--dim);font-size:10.5px;margin-top:3px}
 #err{position:absolute;inset:0;display:none;place-items:center;padding:40px;text-align:center}
</style>
<div id="map"><svg id="svg"><g id="g"></g></svg></div>
<div id="panel">
  <h1>Stable Boundary Crop Explorer</h1>
  <div class="row"><label for="crop">Crop</label><select id="crop"></select></div>
  <div class="row"><label for="season">Season</label><select id="season"></select></div>
  <div class="row"><label for="vari">Variable</label><select id="vari">
    <option value="p">Production (MT)</option>
    <option value="a">Area (ha)</option>
    <option value="y">Yield (MT/ha)</option>
  </select></div>
  <div class="row"><label for="year">Year</label>
    <div class="yr"><input type="range" id="year"><b id="ylab"></b>
      <button id="play" title="Animate">&#9654;</button></div></div>
  <div class="ends"><span id="y0"></span><span id="y1"></span></div>
  <div class="row"><label>Colour range</label>
    <div class="seg" id="scale">
      <button data-v="auto" aria-pressed="false" title="Scale to the year on screen. Best contrast within a year, but colours mean something different each year.">Auto</button>
      <button data-v="fixed" aria-pressed="true" title="Scale across every year for this crop, season and variable, so colour means the same thing as the slider moves.">Fixed</button>
      <button data-v="custom" aria-pressed="false" title="Set the range by hand. Values outside it clamp to the end colours rather than dropping out.">Custom</button>
    </div></div>
  <div class="row" id="rngrow"><label>Min / max</label>
    <div class="mm"><input type="text" inputmode="decimal" id="cmin" placeholder="min">
      <input type="text" inputmode="decimal" id="cmax" placeholder="max">
      <button id="rreset" title="Reset to the data range">&#8635;</button></div></div>
  <div class="row"><label>Colour scale</label>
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
  <p style="color:#8b949e">The viewer needs <code>DecompressionStream</code>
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
 const {ids,names,paths,crops,seasons,years,cols,baseYear,height,meta}=D;
 const nmod=D.nmod||ids.map(()=>1);
 const N=ids.length, NY=years.length, NS=seasons.length;

 // Index cells by (crop,season,year) -> parallel arrays. Built once at load.
 const key=(c,s,y)=>(c*NS+s)*NY+y;
 const idx=new Map();
 for(let r=0;r<cols.i.length;r++){
   const k=key(cols.c[r],cols.s[r],cols.y[r]);
   let e=idx.get(k); if(!e){e=[[],[],[]]; idx.set(k,e);}
   e[0].push(cols.i[r]); e[1].push(cols.a[r]); e[2].push(cols.p[r]);
 }

 // Controls
 const $=id=>document.getElementById(id);
 crops.forEach((c,i)=>$("crop").add(new Option(c.replace(/_/g," "),i)));
 $("season").add(new Option("Total (all seasons)","-1"));
 seasons.forEach((s,i)=>$("season").add(new Option(s,i)));
 const rice=crops.indexOf("rice"); if(rice>=0) $("crop").value=rice;
 $("season").value="-1";
 $("year").min=0; $("year").max=NY-1; $("year").value=NY-1;
 // URL parameters, so a specific view is a link and the manuscript figure can be
 // regenerated headlessly instead of being a hand-taken screenshot:
 //   ?crop=rice&year=2016&var=p&season=-1&scale=fixed&norm=log&panel=0
 const Q=new URLSearchParams(location.search);
 let scaleMode=Q.get("scale")||"fixed", normMode=Q.get("norm")||"log";
 [...$("scale").children].forEach(x=>x.setAttribute("aria-pressed",x.dataset.v===scaleMode));
 [...$("norm").children].forEach(x=>x.setAttribute("aria-pressed",x.dataset.v===normMode));
 
 if(Q.has("crop")){ const i=crops.indexOf(Q.get("crop")); if(i>=0) $("crop").value=i; }
 if(Q.has("year")){ const i=years.indexOf(+Q.get("year")); if(i>=0) $("year").value=i; }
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
 $("y0").textContent=years[0]; $("y1").textContent=years[NY-1];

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
 const nodes=paths.map((d,i)=>{
   const p=document.createElementNS("http://www.w3.org/2000/svg","path");
   p.setAttribute("d",d); p.setAttribute("class","u"); p.dataset.i=i; g.appendChild(p); return p;});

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
 function valuesFor(c,s,y,v){
   const [a,p]=gather(c,s,y);
   if(v==="a") return a; if(v==="p") return p;
   return a.map((av,i)=>(av>0&&p[i]!=null)?p[i]/av:null);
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
     `<div class="chips"><span class="chip">Boundary: ${baseYear}</span>`+
     `<span class="chip">${s<0?"&Sigma; all seasons":seasons[s]}</span>`+
     `<span class="chip">${scaleMode==="fixed"?"Fixed scale":scaleMode==="custom"?"Custom range":"Auto scale"}</span>`+
     ((nBelow||nAbove)?`<span class="chip">${nBelow} below / ${nAbove} above, clamped</span>`:"")+
     `<span class="chip">${normMode==="log"?"Log":"Linear"}</span>`+
     (meta.n_uncovered_ids?`<span class="chip">${meta.n_uncovered_ids} ids without geometry</span>`:"")+
     `</div>`;
 }
 ["crop","season","vari","year"].forEach(id=>$(id).addEventListener("input",draw));

 // animation
 let timer=null;
 $("play").addEventListener("click",()=>{
   if(timer){clearInterval(timer);timer=null;$("play").innerHTML="&#9654;";return;}
   $("play").innerHTML="&#9632;";
   timer=setInterval(()=>{ $("year").value=(+$("year").value+1)%NY; draw(); },650);});
 setRangeEditable();
 draw();
})();
</script>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--data-root")
    from _window import BASE_YEAR   # 2026-12-17, base-1998 branch: was a typed 1997
    parser.add_argument("--base-year", type=int, default=BASE_YEAR,
                    help="must match the base year stage 06 harmonised onto; the "
                         "viewer renders that year's stable boundary")
    parser.add_argument("--agg-dir", default=None,
                    help="stage 06 output directory to read. Point this at an "
                         "alternative harmonisation to build a viewer on a "
                         "different base year without clobbering the default one.")
    parser.add_argument("--simplify", type=float, default=0.01,
                    help="geometry simplification tolerance in degrees")
    parser.add_argument("--out", default=None)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--allow-partial", action="store_true",
                    help="build even when the statistics were harmonised onto a "
                         "different base year. The map will be missing every unit "
                         "the two do not share. For diagnosis, not for publication.")
    args = parser.parse_args()

    root = Path(args.repo)
    out = Path(args.out) if args.out else root / "out" / "viewer" / "stable_boundary_viewer.html"
    manifest = args.manifest or str(root / "out" / "manifest.json")
    reset_stage(manifest, "viewer")

    print(f"base year {args.base_year}, simplify {args.simplify} deg")
    data_root, layout = resolve_root(args.data_root)
    payload = build_payload(root, args.base_year, args.simplify,
                            agg=Path(args.agg_dir) if args.agg_dir else None,
                            data_root=data_root, layout=layout)
    m = payload["meta"]
    print(f"  {m['n_polygons']} polygons, {m['n_cells']:,} (crop,season,year,unit) cells")
    print(f"  crops {len(payload['crops'])}  seasons {len(payload['seasons'])}  "
          f"years {payload['years'][0]}-{payload['years'][-1]}")
    if m["years_dropped_before_base"]:
        yy = m["years_dropped_before_base"]
        print(f"  year range clamped to >= {args.base_year}: dropped "
              f"{yy[0]}-{yy[-1]} ({m['n_cells_before_base_year']:,} cells). A stable "
              f"boundary is not valid before its base year.")

    # A base year that disagrees with the one stage 06 harmonised onto shows up as
    # statistics whose stable_id has no polygon. Measured, not taken on trust:
    # nothing in the pipeline records the base year the statistics were built with.
    frac = m["n_uncovered_ids"] / max(m["n_stats_ids"], 1)
    if m["n_uncovered_ids"]:
        print(f"  {m['n_uncovered_ids']} of {m['n_stats_ids']} stats ids "
              f"({frac:.1%}) have no polygon at {args.base_year}: {m['uncovered_ids'][:8]}")
    if frac > 0.02 and not args.allow_partial:
        raise SystemExit(
            f"\nREFUSING TO BUILD: {frac:.1%} of the statistics have no polygon at "
            f"base year {args.base_year}.\n"
            f"  The statistics were harmonised onto a DIFFERENT base year, so this "
            f"viewer would\n  silently omit those units -- indistinguishable, on the "
            f"map, from a reporting gap.\n\n"
            f"  To build a viewer on the {args.base_year} boundary, harmonise onto it "
            f"first:\n"
            f"    python pipeline/06_harmonize.py --base-year {args.base_year} "
            f"--out-dir out/06_stabilized_{args.base_year}\n"
            f"    python viewer/build_viewer.py --base-year {args.base_year} "
            f"--agg-dir out/06_stabilized_{args.base_year} \\\n"
            f"           --out out/viewer/viewer_{args.base_year}.html\n\n"
            f"  Or pass --allow-partial to build anyway (diagnosis only).")

    raw = json.dumps(payload, separators=(",", ":")).encode()
    # mtime=0 is load-bearing for reproducibility. gzip stamps the CURRENT TIME
    # into bytes 4-7 of its header by default, so without this the viewer HTML
    # differed on every run for no reason but the clock -- two consecutive builds
    # produced different files and no checksum of this artefact could ever hold.
    # Level 9 because this ships as a single self-contained HTML file.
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
