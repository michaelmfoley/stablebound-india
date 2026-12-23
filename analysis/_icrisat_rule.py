"""ICRISAT's district-apportioning rule, applied to StableBound-India's districts.

WHY THIS IS A MODULE
--------------------
`analysis/icrisat_comparison.py` (the paper's comparison with ICRISAT, Sect. 4.4) applies it. The
code was moved here unchanged on 2026-11-22 from sections 1, 2 and 3b of
`analysis/extension_apportioning.py`, the research notebook on the ICRISAT extension, so that both
used one copy; that notebook was archived on 2026-12-16 (`archive/analysis/`). Only the wrapping
changed: the cells' globals became attributes of `IcrisatRule`, and the series helpers take their
inputs as arguments.

THE RULE (ICRISAT DLD documentation, Appendix 1 and 3; PDF beside ICRISAT's shapefile)
---------------------------------------------------------------------------------
ICRISAT keeps a 1966 district's own data with it, whatever territory it has lost, and sends each
district formed later back to its parents by the percentages in Appendix 3. Our districts follow
the same procedure, in this order:
1. A district whose name (any name or alias it had) is a 1966 district's name goes to that
   district whole.
2. Otherwise, a district whose name is in Appendix 3 goes back by ICRISAT's percentages.
3. Otherwise, a district lying at least `NEST_SHARE` inside one 1966 district goes to it whole
   (ICRISAT's single-parent case, placed by geometry).
4. Otherwise the district is left out (route "outside"). ICRISAT's documentation has no step
   for it. Until 2026-12-15 such a district was apportioned by our own weighting (land share,
   slivers under `SLIVER_SHARE` dropped, the rest renormalized); that is now opt-in
   (`own_weighting=True`, used only by the archived extension_apportioning.py). In the 1998-2017 comparison
   window it reached only Puducherry and Daman, which ICRISAT's 20 states do not include, so
   it added their crops to ICRISAT's South Arcot / Cuddalore and Valsad. The other eight
   districts it reached were formed in 2020-22 and have no data before 2022.
A name counts only when the ICRISAT district it names overlaps the district's polygon, which
settles names used in two states (Bilaspur, Hamirpur). A district with less than
`COVERAGE_SHARE` of its polygon in ICRISAT's districts is outside ICRISAT's 20 states.

`IcrisatRule.weights` is the rule as ICRISAT applies it (with the fitted Gujarat rows,
`AS_APPLIED`); `IcrisatRule.published_weights` is the rule as ICRISAT publishes it (the printed
rows only), which is what a validation may use.

Import this after `_paths.ensure_proj()`: it loads geopandas.
"""

from __future__ import annotations

import re

import fitz                      # PyMuPDF, reads ICRISAT's documentation
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

# --- Parameters of the rule (moved from extension_apportioning.py's Parameters cell) ---------
NEST_SHARE = 0.9                   # a district lying this much inside one 1966 district goes to it whole (ICRISAT's single-parent case)   # EDIT
COVERAGE_SHARE = 0.5               # a district or group is inside ICRISAT's coverage when this share of it lies in ICRISAT's districts
SLIVER_SHARE = 0.02                # land shares below this are digitizing slivers, dropped before renormalizing   # EDIT
GUR_FACTOR = 10                    # ICRISAT reports sugarcane production as gur, about a tenth of cane
EQUAL_AREA_CRS = "ESRI:102028"     # India Lambert azimuthal equal-area, as in fig06
SEASON_SHIFT = {"Rabi": -1, "Summer": -1}   # harvest year to ICRISAT's agricultural year, by season
# ...and -1 for a Whole Year row stage 02 dated at its second year (dated_as_rabi below; 2026-12-23).
WHOLE_YEAR_DATED_AS_RABI_SHIFT = -1

VARIABLES = ["area", "production"]
VARIABLE_SUFFIX = {"area": "_area_ha", "production": "_production_mt"}
ICRISAT_SUFFIX = {"area": " AREA (1000 ha)", "production": " PRODUCTION (1000 tons)"}

# ICRISAT column prefix -> our crop slug: the 19 crops both records carry, as fig06's
# CROP_MAPPING (archive/figures/fig06_icrisat_comparison.py). Jowar is ICRISAT's SORGHUM total; its
# KHARIF and RABI SORGHUM parts are not used, so jowar is counted once. ICRISAT publishes no
# production for potato and onion. The shipped crop key (data/icrisat/harveststat_to_icrisat_cropkey.csv)
# leaves safflower and linseed blank, so it is not used here.
PREFIX_TO_CROP = {
    "RICE": "rice", "WHEAT": "wheat", "SORGHUM": "jowar", "PEARL MILLET": "bajra", "MAIZE": "maize",
    "FINGER MILLET": "ragi", "BARLEY": "barley", "PIGEONPEA": "arhartur", "GROUNDNUT": "groundnut",
    "SESAMUM": "sesamum", "RAPESEED AND MUSTARD": "rapeseed_mustard", "SAFFLOWER": "safflower",
    "CASTOR": "castor_seed", "LINSEED": "linseed", "SOYABEAN": "soyabean", "SUGARCANE": "sugarcane",
    "COTTON": "cottonlint", "POTATOES": "potato", "ONION": "onion"}
SHARED_CROPS = sorted(set(PREFIX_TO_CROP.values()))

# --- Appendix 3 as read from the PDF -----------------------------------------------------------
APPENDIX_HEADERS = {"Contd...", "District formed after 1966", "Parent district (1966 base)", "State", "Name", "Code",
                    "Year of", "Formation", "Percentage",
                    "Appendix 3. Districts formed after 1966 and their parent district."}
STATE_ALIASES = {"Odisha": "Orissa"}               # the appendix says Odisha, the statistics Orissa

# Spellings that differ between our names and ICRISAT's (Appendix 3 and its statistics), found by
# listing the districts left to our own weighting and the Appendix 3 districts with several parents
# that no district of ours reached by name. Our key -> ICRISAT's key.
NAME_ALIASES = {"rangareddi": "rangareddy", "barpeta": "barapet", "jyotibaphulenagar": "jbphulenagar",
                "sahibzadaajitsinghnagar": "sasnagar",
                "wayanad": "waynad", "firozabad": "ferozabad", "nawanshahr": "nawanshehar",
                "tiruvarur": "thiruvarur", "tiruppur": "thiruppur", "pudukkottai": "pudukottai",
                "erode": "periyar"}            # Erode after Tiruppur left it (2009) carries only its new name
# Appendix 3 rows applied as printed even though the parents they name do not touch the district.
# ICRISAT's table gives Periyar (Erode, 507) the parents of Pudukkottai (Trichy 68%, Tanjavur 32%)
# and Pudukkottai (508) Periyar's (Coimbatore 100%). ICRISAT's statistics follow the table as
# printed: applied literally (with the alias erode -> periyar), Coimbatore, Trichy and Thanjavur match
# ICRISAT within 1% in about 60% of crop-years 1998-2017, like the rest of Tamil Nadu, against at most 1% with
# the parents swapped back (scratch checks, 2026-11-21).
AS_PRINTED = {507, 508}
# Three of Gujarat's 2013 districts that ICRISAT's statistics split by another district's Appendix 3
# row: Botad by Morbi's (2056), Morbi by Gir Somnath's (2054), Gir Somnath by Botad's (2051). Found
# by a non-negative least-squares fit of ICRISAT's 2014-2017 values in the seven Saurashtra parents
# on our districts' values: the fitted weights are exactly these rows, and parent-crop-years within
# 1% of ICRISAT rise from 45% (rows as printed) to 86% (scratch check, 2026-11-21). Our key -> code.
# A validation holds these out (`published_weights`): fitting to the record being scored is circular.
AS_APPLIED = {"botad": 2056, "morbi": 2054, "girsomnath": 2051}


def name_keys(name):
    """Comparison keys for a district name: each part of a name listing several ('A / B', 'A (B)'),
    lowercased, without the word 'district', letters only."""
    parts = re.split(r"[/|,()]", str(name))
    return {re.sub(r"[^a-z]", "", p.lower().replace("district", "")) for p in parts} - {""}


def within(df, first, last):
    """Rows of a long table whose year lies in [first, last]."""
    return df[df["year"].between(first, last)]


def read_parent_table(pdf_path, icrisat_states):
    """Appendix 3 as a table: state, name, code, year formed, parent, parent_code, pct.

    PyMuPDF returns one cell per line; a row is recognised by its shape (district code, year of
    formation, parent name, parent code, percentage), the state is carried down from the row that
    names it, and a name broken over two lines is joined.
    """
    pages = [page.get_text() for page in fitz.open(pdf_path)]
    start = max(i for i, text in enumerate(pages) if "Appendix 3. Districts formed after 1966" in text)
    tokens = []
    for text in pages[start:]:
        for line in text.split("\n"):
            line = line.strip()
            if not line or line in APPENDIX_HEADERS:
                continue
            merged = re.fullmatch(r"(.*\D)\s+(\d+)", line)      # "Ramnathpuram 91": a name and a code on one line
            tokens += [merged.group(1).strip(), merged.group(2)] if merged else [line]
    is_int = lambda s: re.fullmatch(r"\d+", s) is not None
    is_number = lambda s: re.fullmatch(r"\d+(\.\d+)?", s) is not None
    is_year = lambda s: re.fullmatch(r"(19|20)\d\d(-\d{2,4})?", s) is not None
    rows, state, previous_end, i = [], None, 0, 1
    while i < len(tokens) - 3:
        # A row: ... name, code, year, parent name (one or more lines), parent code, percentage.
        if is_year(tokens[i]) and is_int(tokens[i - 1]):
            j, parent = i + 1, []
            while j < len(tokens) and not is_int(tokens[j]):
                parent.append(tokens[j])
                j += 1
            if j + 1 < len(tokens) and parent and is_number(tokens[j + 1]) and float(tokens[j + 1]) <= 100:
                name = [t for t in tokens[previous_end:i - 1] if not is_number(t)]   # page numbers dropped
                for width in (2, 1):                                  # a state name may be split over two lines
                    if len(name) > width and " ".join(name[:width]).replace("Telanga na", "Telangana") in icrisat_states:
                        state, name = " ".join(name[:width]), name[width:]
                        break
                rows.append({"state": STATE_ALIASES.get(state, state),
                             "name": " ".join(name).replace("- ", "-"), "code": int(tokens[i - 1]),
                             "year": tokens[i], "parent": " ".join(parent), "parent_code": int(tokens[j]),
                             "pct": float(tokens[j + 1])})
                previous_end = i = j + 2
                continue
        i += 1
    return pd.DataFrame(rows)


def land_weights(shares):
    """Land shares without slivers, renormalized to 1."""
    shares = shares[shares >= SLIVER_SHARE]
    return (shares / shares.sum()).to_dict()


class IcrisatRule:
    """ICRISAT's parent table and our districts routed by it.

    Attributes (the former notebook globals): `parent_table`, `base_codes`, `multi_parent`,
    `table_summary`; `units_geo`, `icrisat_eq`, `unit_land_share`; `unit_names`, `base_by_name`,
    `new_by_name`; `route`, `weights` (as applied), `own_weighted`; `published_weights`, `held_out`.

    `own_weighting` (default False): apportion a district that no step of ICRISAT's procedure
    places by its land shares (step 4 of the module docstring) instead of leaving it out.
    """

    def __init__(self, icrisat_wide, icrisat_attributes, doc_path, icrisat_geo, modern_geo, lineage,
                 snapshots, unit_ids, own_weighting=False):
        # --- 1. ICRISAT's parent table ---------------------------------------------------------
        # Checks: every district's percentages add up to 100, every parent code is a 1966 district
        # or a district in the table, and two rows read as printed (Prakasam 46/38/16, Baksa
        # 33/33/34). The documentation's text gives two counts of new districts (277 and 258), so
        # the count is reported, not asserted.
        self.parent_table = read_parent_table(doc_path, set(icrisat_wide["State Name"]) | {"Odisha"})
        self.base_codes = set(icrisat_wide["Dist Code"].astype(int))
        pt = self.parent_table
        sums = pt.groupby("code")["pct"].sum()
        assert (sums.sub(100).abs() < 0.05).all(), f"percentages not adding to 100: {sums[sums.sub(100).abs() >= 0.05].to_dict()}"
        assert set(pt["parent_code"]) <= self.base_codes | set(pt["code"]), "a parent code is unknown"
        assert pt.loc[pt["code"] == 504, "pct"].tolist() == [46, 38, 16], "Prakasam misread"
        assert pt.loc[pt["code"] == 2018, "pct"].tolist() == [33, 33, 34], "Baksa misread"
        self.multi_parent = {code for code, n in pt.groupby("code").size().items() if n >= 2}
        self.table_summary = {"n_rows": len(pt), "n_new_districts": int(pt["code"].nunique()),
                              "n_split_rows": int((pt["pct"] < 100).sum()),
                              "n_multi_parent_districts": len(self.multi_parent),
                              "checks": "sums 100; parents known; Prakasam; Baksa"}

        # --- 2. Our districts' polygons: modern, or the union of their modern descendants ------
        children_of = lineage.groupby("parent_id")["child_id"].apply(list).to_dict()
        modern_by_id = modern_geo.set_index("unit_id")["geometry"]

        def descendants(unit, seen=()):
            """The modern districts a district split into, following the lineage."""
            if unit in modern_by_id.index:
                return {unit}
            out = set()
            for child in children_of.get(unit, []):
                if child not in seen:
                    out |= descendants(child, seen + (unit,))
            return out

        unit_ids = sorted(unit_ids)
        unit_geometry = {u: shapely.union_all(modern_by_id.loc[sorted(d)].values) for u in unit_ids if (d := descendants(u))}
        self.units_geo = gpd.GeoDataFrame({"unit_id": list(unit_geometry)}, geometry=list(unit_geometry.values()),
                                          crs=modern_geo.crs)
        self.n_units, self.n_modern = len(unit_ids), sum(u in modern_by_id.index for u in unit_geometry)

        # Each district's land share in each 1966 district.
        self.icrisat_eq = icrisat_geo.to_crs(EQUAL_AREA_CRS)
        units_eq = self.units_geo.to_crs(EQUAL_AREA_CRS)
        units_eq["unit_area"] = units_eq.area
        unit_pieces = gpd.overlay(units_eq, self.icrisat_eq, how="intersection", keep_geom_type=False)
        unit_pieces["share"] = unit_pieces.area / unit_pieces["unit_area"]
        self.unit_land_share = unit_pieces.groupby(["unit_id", "code"])["share"].sum()

        # Names. Each of our districts carries every name and alias it had in any year. ICRISAT's
        # 1966 districts carry the statistics' name and the shapefile's name columns and
        # alternates; the districts formed after 1966 carry their Appendix 3 names.
        names = snapshots.melt(id_vars=["YEAR", "ADM1_NAME", "ADM2_ID"], value_vars=["ADM2_NAME", "Alias"]).dropna(subset=["value"])
        unit_names = names.groupby("ADM2_ID")["value"].apply(lambda s: set().union(*(name_keys(v) for v in s))).to_dict()
        self.unit_names = {u: keys | {NAME_ALIASES[k] for k in keys if k in NAME_ALIASES} for u, keys in unit_names.items()}
        self.base_by_name, self.new_by_name = {}, {}
        for code, name in icrisat_wide[["Dist Code", "Dist Name"]].drop_duplicates("Dist Code").itertuples(index=False):
            for key in name_keys(name):
                self.base_by_name.setdefault(key, set()).add(int(code))
        for row in icrisat_attributes.itertuples(index=False):
            for column in ("NAME_2", "Dist_Name", "JNAME_2", "Name_12", "VARNAME_2"):
                for key in name_keys(getattr(row, column)) if isinstance(getattr(row, column), str) else ():
                    self.base_by_name.setdefault(key, set()).add(int(row.Code))
        for code, name in pt[["code", "name"]].drop_duplicates("code").itertuples(index=False):
            for key in name_keys(name):
                self.new_by_name.setdefault(key, set()).add(int(code))

        # ICRISAT's procedure, in order. A name counts only when the ICRISAT district it names
        # overlaps the district's polygon (at least SLIVER_SHARE of it).
        self.route, self.weights, self.own_weighted = {}, {}, set()
        for unit, shares in self.unit_land_share.groupby(level="unit_id"):
            shares = shares.droplevel("unit_id")
            if shares.sum() < COVERAGE_SHARE:                     # outside ICRISAT's 20 states
                self.route[unit] = "outside"
                continue
            touched = set(shares[shares >= SLIVER_SHARE].index.astype(int))
            keys = self.unit_names.get(unit, set())
            base_hits = {c for k in keys for c in self.base_by_name.get(k, ())} & touched
            new_hits = ({AS_APPLIED[k] for k in keys if k in AS_APPLIED}
                        or {c for k in keys for c in self.new_by_name.get(k, ()) if c in AS_PRINTED or set(self.to_base(c)) & touched})
            if len(base_hits) == 1:                               # a 1966 district keeps its own data, truncated or not
                self.weights[unit], self.route[unit] = {base_hits.pop(): 1.0}, "icrisat_1966_name"
            elif not base_hits and len(new_hits) == 1:            # a later district goes back by ICRISAT's percentages
                self.weights[unit], self.route[unit] = self.to_base(new_hits.pop()), "icrisat_table"
            elif shares.max() >= NEST_SHARE:                      # no name: placed whole by geometry (single parent)
                self.weights[unit], self.route[unit] = {int(shares.idxmax()): 1.0}, "geometry_whole"
            elif own_weighting:                                   # no name and no clear parent: our own weighting (opt-in)
                self.weights[unit], self.route[unit] = land_weights(shares), "own_weighting"
                self.own_weighted.add(unit)
            else:                                                 # no name and no clear parent: no ICRISAT step applies
                self.route[unit] = "outside"

        # --- 3b. The rule as published: the printed rows only ----------------------------------
        # Check: with AS_APPLIED, every district routed by the table reaches exactly one row, and
        # that row gives the routing's weights.
        self.table_units = [u for u, r in self.route.items() if r == "icrisat_table"]
        assert all(len(h := self.table_hits(u, True)) == 1 and self.to_base(next(iter(h))) == self.weights[u]
                   for u in self.table_units), "table_hits does not reproduce the routing"
        # The published weights: the routing's weights, except the districts that took an
        # AS_APPLIED row, which are routed again with the printed rows only (falling through the
        # routing's later steps if no single printed row is reached).
        self.published_weights, self.held_out = dict(self.weights), {}
        for unit in self.table_units:
            if not self.unit_names.get(unit, set()) & AS_APPLIED.keys():
                continue
            hits, shares = self.table_hits(unit, False), self.unit_land_share.loc[unit]
            if len(hits) == 1:
                self.published_weights[unit] = self.to_base(next(iter(hits)))
            elif shares.max() >= NEST_SHARE:
                self.published_weights[unit] = {int(shares.idxmax()): 1.0}
            elif own_weighting:
                self.published_weights[unit] = land_weights(shares)
            else:                                                 # no ICRISAT step applies: left out
                self.published_weights.pop(unit, None)
            self.held_out[unit] = {"as_applied": self.weights[unit], "as_published": self.published_weights[unit]}
        assert self.held_out, "no district reached an AS_APPLIED row"

    def to_base(self, code, seen=()):
        """{1966 code: share} for an ICRISAT district code, following parents formed after 1966.
        A parent may itself be formed after 1966 (Baksa's parents include Barapet, formed 1981
        from Kamrup), so each district's percentages are followed down to 1966 districts."""
        if code in self.base_codes:
            return {code: 1.0}
        assert code not in seen, f"a cycle in the parent table at {code}"
        out = {}
        pt = self.parent_table
        for parent, pct in pt.loc[pt["code"] == code, ["parent_code", "pct"]].itertuples(index=False):
            for base, share in self.to_base(int(parent), seen + (code,)).items():
                out[base] = out.get(base, 0) + share * pct / 100
        return out

    def table_hits(self, unit, applied):
        """The Appendix 3 rows a district's names reach, as in the routing.
        applied=False leaves out AS_APPLIED, so only the printed rows are used."""
        shares = self.unit_land_share.loc[unit]
        touched = set(shares[shares >= SLIVER_SHARE].index.astype(int))
        keys = self.unit_names.get(unit, set())
        hits = {AS_APPLIED[k] for k in keys if k in AS_APPLIED} if applied else set()
        return hits or {c for k in keys for c in self.new_by_name.get(k, ()) if c in AS_PRINTED or set(self.to_base(c)) & touched}


# --- Series ------------------------------------------------------------------------------------
def icrisat_series(icrisat_wide, variable, prefix_to_crop=PREFIX_TO_CROP):
    """ICRISAT's published values for the shared crops: unit (1966 code), crop, year, value.
    Positive values only, which drops its 0 (a crop a district does not grow, or does not report)."""
    columns = {f"{p}{ICRISAT_SUFFIX[variable]}": c for p, c in prefix_to_crop.items()
               if f"{p}{ICRISAT_SUFFIX[variable]}" in icrisat_wide.columns}
    long = icrisat_wide.melt(id_vars=["Dist Code", "Year"], value_vars=list(columns), value_name="value")
    long = long.assign(crop=long["variable"].map(columns)).rename(columns={"Dist Code": "unit", "Year": "year"})
    return long.loc[long["value"] > 0, ["unit", "crop", "year", "value"]].astype({"unit": int})


def dated_as_rabi(df):
    """1 for a Whole Year row stage 02 dated at the second year of its agricultural year, else 0
    (pipeline/_whole_year_rule.py, 2026-12-23). Read from stage 05's list of those rows, keyed on
    unit_id, year, season, variable, in harvest years: crop_stats_long.csv itself cannot tell a
    moved Whole Year row from an unmoved one."""
    from pathlib import Path
    from _whole_year_rule import read_moved_rows
    moved = read_moved_rows(Path(__file__).resolve().parents[1] / "out")
    key = ["unit_id", "year", "season", "variable"]
    hit = df[key].merge(moved.assign(_m=1), on=key, how="left")["_m"].fillna(0).astype(int)
    return pd.Series(hit.to_numpy(), index=df.index)


def unit_series(unit_stats, variable, crops=SHARED_CROPS):
    """StableBound-India by district (unit_id), crop and agricultural year, in 1000 units.
    `unit_stats` is out/05_model_inputs/crop_stats_long.csv (harvest year, by season); Rabi, Summer
    and the Whole Year rows dated at their second year go back a year to their agricultural year."""
    df = unit_stats[unit_stats["variable"].str.endswith(VARIABLE_SUFFIX[variable])].copy()
    df["year"] = (df["year"] + df["season"].map(SEASON_SHIFT).fillna(0).astype(int)
                  + WHOLE_YEAR_DATED_AS_RABI_SHIFT * dated_as_rabi(df))
    df["crop"] = df["variable"].str.removesuffix(VARIABLE_SUFFIX[variable])
    df = df[df["crop"].isin(crops)]
    annual = df.groupby(["unit_id", "crop", "year"], as_index=False)["value"].sum(min_count=1)
    annual["value"] /= 1000
    return annual.dropna(subset=["value"])


def finish(df, variable, first, last, crops=SHARED_CROPS):
    """Shared crops, positive values, years first-last, sugarcane production in gur, integer codes."""
    df = df[df["crop"].isin(crops) & (df["value"] > 0)].astype({"unit": int})
    if variable == "production":
        df.loc[df["crop"] == "sugarcane", "value"] /= GUR_FACTOR
    return within(df, first, last)[["unit", "crop", "year", "value"]]


def apply_weights(series, id_col, weights):
    """Spread a series over ICRISAT districts. weights: rows of (id_col, unit, crop or None, weight)."""
    crop_specific = weights["crop"].notna().any()
    keys = [id_col, "crop"] if crop_specific else [id_col]
    merged = series.merge(weights.drop(columns=[] if crop_specific else ["crop"]), on=keys)
    merged["value"] = merged["value"] * merged["weight"]
    return merged.groupby(["unit", "crop", "year"], as_index=False)["value"].sum()


def weights_frame(weights):
    """{unit_id: {1966 code: share}} as rows of (unit_id, unit, crop=None, weight)."""
    return pd.DataFrame([(u, code, None, s) for u, ws in weights.items() for code, s in ws.items()],
                        columns=["unit_id", "unit", "crop", "weight"])


def rule_frame(unit_stats, weights, variable, first, last, crops=SHARED_CROPS):
    """StableBound-India on ICRISAT's 1966 districts with a given set of district weights."""
    return finish(apply_weights(unit_series(unit_stats, variable, crops), "unit_id", weights_frame(weights)),
                  variable, first, last, crops)


def paired(frame, icrisat_long, years):
    """A frame joined to ICRISAT on (1966 code, crop, year), with the absolute log gap."""
    both = within(frame, *years).merge(icrisat_long, on=["unit", "crop", "year"], suffixes=("", "_icrisat"))
    return both.assign(gap=np.abs(np.log(both["value"] / both["value_icrisat"])))
