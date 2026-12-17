# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: stablebound-india
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Our district series against the Ministry's own state estimates, by state, crop and year
#
# Diagnostic notebook, 2026-11-23. **Nothing here feeds the pipeline, the release or the paper.**
#
# **Why.** National totals of our rice and wheat run 10-20% above FAOSTAT in recent years. On
# 2026-11-23 the cause for Madhya Pradesh was traced (ASSESSMENTS.md):
# - The Ministry of Agriculture (MoA&FW) publishes two series that disagree.
#   - Its **district series** (DES district-wise APY; our source and UPAG's) carries the states'
#     own figures: land-record area and state-reported production.
#   - Its **state estimates** (final estimates, printed in *Agricultural Statistics at a Glance*,
#     ASG) are what the national total and FAOSTAT are built from.
# - For a few states the two differ by up to a factor of two.
#
# This notebook runs the same check for every crop that has ASG state tables. A third column, the
# state governments' own figures, is added later from `out/state_sources/state_gov/` (gathered by an
# overnight agent run, then verified in Python).
#
# **Sources**
# - **Ours:** `out/04_crop_stats_with_ids.csv`, summed to state x crop x agricultural year.
#   - The agricultural year comes from `Source Year` (as in `analysis/upag_portal_comparison.py`),
#     so no season remapping.
# - **Ministry:** the ASG "(b)" tables, "<Crop>: Area, Production and Yield during Y1 and Y2 in
#   major Producing States".
#   - Editions 2014-2024, in `data/ministry_state_estimates/raw/`.
#   - Each edition gives two agricultural years for the top ~10 states, plus "Others" and All India.
#   - For each year the latest edition's value is used (the most revised vintage); the vintage is
#     kept in the long table.
#   - The 2013 edition is a poor scan and is not used, so the comparison starts at 2012-13.
# - **Ministry yields, every state:** the ASG 2023/2024 "State-wise Yield" tables, which cover
#   states below the top-10 cut.
#
# **Outputs:** `out/state_sources/`
# - `ministry_state_long.csv`
# - `ours_state_long.csv`
# - `gaps.csv`
# - `national_split.csv`
# - `flags.json`
# - `three_way_tables.md`
# - `report.md`

# %%
import json
import re
import sys
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np
import pandas as pd

try:
    _START = Path(__file__).resolve().parent
except NameError:                                  # notebook: no __file__
    _START = Path.cwd().resolve()
REPO = next(p for p in (_START, *_START.parents) if (p / "pipeline" / "_paths.py").exists())

RAW = REPO / "data" / "ministry_state_estimates" / "raw"
OURS_CSV = REPO / "out" / "04_crop_stats_with_ids.csv"
OUT = REPO / "out" / "state_sources"
OUT.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## Parameters

# %%
EDITIONS = list(range(2014, 2025))     # ASG editions with machine-readable "(b)" tables
AY_RANGE = (2012, 2023)                # agricultural start years compared: 2012-13 .. 2023-24

# Flag rule: a (state, crop) is flagged when |ours - Ministry| exceeds BOTH thresholds,
# for production OR area, in at least FLAG_MIN_YEARS agricultural years.      # EDIT
FLAG_REL = 0.05
FLAG_ABS_AREA_HA = 50_000
FLAG_ABS_PROD_T = 100_000
FLAG_MIN_YEARS = 2

# ASG table name -> (our DES source crop(s), unit of area, unit of production).
# Units are fixed per crop rather than read from the header: ASG 2018 labels cotton and jute
# production "Million Tonnes" although the values are million bales (34.89 for cotton, 10.14 for jute).
# Each is checked below: the reported yield must equal production / area.
MHA, KHA = 1e6, 1e3
CROPS = {
    "Rice":               (["Rice"],               MHA, 1e6),
    "Wheat":              (["Wheat"],              MHA, 1e6),
    "Jowar":              (["Jowar"],              MHA, 1e6),
    "Bajra":              (["Bajra"],              MHA, 1e6),
    "Maize":              (["Maize"],              MHA, 1e6),
    "Gram":               (["Gram"],               MHA, 1e6),
    "Tur":                (["Arhar/Tur"],          MHA, 1e6),
    "Lentil":             (["Masoor"],             MHA, 1e6),
    "Groundnut":          (["Groundnut"],          MHA, 1e6),
    "Rapeseed & Mustard": (["Rapeseed &Mustard"],  MHA, 1e6),
    "Soybean":            (["Soyabean"],           MHA, 1e6),
    "Cotton":             (["Cotton(lint)"],       MHA, 1e6 * 170 / 1000),   # million bales of 170 kg lint
    "Jute & Mesta":       (["Jute", "Mesta"],      MHA, 1e6 * 180 / 1000),   # million bales of 180 kg
    "Sugarcane":          (["Sugarcane"],          MHA, 1e6),
    "Tobacco":            (["Tobacco"],            KHA, 1e3),
    "Potato":             (["Potato"],             KHA, 1e3),
    "Onion":              (["Onion"],              KHA, 1e3),
}
# Title patterns that name each crop in the ASG tables, across editions' spellings.
TITLE = {
    "Rice": r"Rice", "Wheat": r"Wheat", "Jowar": r"Jowar", "Bajra": r"Bajra", "Maize": r"Maize",
    "Gram": r"Gram", "Tur": r"Tur", "Lentil": r"L[ie]nt[ie]l|Masur", "Groundnut": r"Groundnut",
    "Rapeseed & Mustard": r"Rapeseed", "Soybean": r"Soya?bean", "Cotton": r"Cotton",
    "Jute & Mesta": r"Jute", "Sugarcane": r"Sugarcane", "Tobacco": r"Tobacco",
    "Potato": r"Potato", "Onion": r"Onion",
}

# %% [markdown]
# ## State names
#
# Both sides go to one key. Telangana is folded into Andhra Pradesh before 2014-15, where ASG still
# reports the undivided state. Ladakh is folded into Jammu and Kashmir throughout.

# %%
STATE_ALIASES = {
    "chattisgarh": "chhattisgarh", "telengana": "telangana", "tamilnadu": "tamil nadu",
    "orissa": "odisha", "jammu & kashmir": "jammu and kashmir", "j&k": "jammu and kashmir",
    "uttaranchal": "uttarakhand", "pondicherry": "puducherry", "ladakh": "jammu and kashmir",
    "himachal": "himachal pradesh", "all-india": "all india",
}


def norm_state(s: object) -> str:
    s = re.sub(r"\s+", " ", str(s).strip().lower().replace("&", " & "))
    s = re.sub(r"\s+", " ", s).replace(" & ", " & ")
    s = s.replace("jammu and kashmir", "jammu and kashmir")
    s = STATE_ALIASES.get(s, s)
    return s.replace("jammu & kashmir", "jammu and kashmir")


def fold(state: str, ay: int) -> str:
    if state == "telangana" and ay < 2014:
        return "andhra pradesh"
    return state


# %% [markdown]
# ## Ours: district series summed to state

# %%
ours_raw = pd.read_csv(OURS_CSV, low_memory=False,
                       usecols=["Admin 1", "Source Year", "Season", "Source crop",
                                "Area Planted: ha", "Quantity Produced: MT"])
assert not ours_raw["Season"].isin(["Total"]).any(), "a 'Total' season row would double count"
ours_raw["ay"] = pd.to_numeric(ours_raw["Source Year"].astype(str).str[:4], errors="coerce")
crop_of = {src: asg for asg, (srcs, _, _) in CROPS.items() for src in srcs}
ours_raw = ours_raw[ours_raw["Source crop"].isin(crop_of) & ours_raw["ay"].between(*AY_RANGE)].copy()
ours_raw["crop"] = ours_raw["Source crop"].map(crop_of)
ours_raw["state"] = [fold(norm_state(s), a) for s, a in zip(ours_raw["Admin 1"], ours_raw["ay"])]
ours = (ours_raw.groupby(["crop", "state", "ay"])
        .agg(area_ha=("Area Planted: ha", "sum"), prod_t=("Quantity Produced: MT", "sum"),
             seasons=("Season", lambda s: ",".join(sorted(s.unique()))))
        .reset_index())
ours.to_csv(OUT / "ours_state_long.csv", index=False)
print(len(ours), "state x crop x year rows of ours")

# %% [markdown]
# ## Ministry: parse the ASG "(b)" tables
#
# A row is a state name followed by ten values: area, % of India, production, % of India, yield,
# for each of the two years. "Others" has "@" in place of yield.
#
# **Block years.** The two years' order differs by edition: 2014-2022 print the later year first
# (marked "#", the 4th advance estimate), 2023-2024 the earlier first. The rule is read from the
# order of the first two bare year labels on the page; irrigation-year labels end in "*" and are
# skipped. Every assignment is checked afterwards against the adjacent edition (the same year
# appears in two editions).

# %%
VAL = re.compile(r"^(-?\d+(\.\d+)?|-|NA|@|\*)$")
YEAR = re.compile(r"^(20\d\d)-\d\d\s*(#|\(\s*\d\w*\s*(Adv|A\.?E)[^)]*\)?|\(\s*\d\w*\s*AE\)?)?\s*$", re.I)


def to_num(x: str) -> float:
    try:
        return float(x)
    except ValueError:
        return np.nan


def find_tables(doc: fitz.Document) -> dict[str, list[int]]:
    """crop -> page indices of its '(b) ... major Producing States' table (title on that page)."""
    pages = {}
    for i, page in enumerate(doc):
        flat = re.sub(r"\s+", " ", page.get_text())
        if not re.search(r"(?i)major\s+producing\s+states", flat):
            continue
        for crop, pat in TITLE.items():
            # the "(b)" table whose title names this crop, either "X (b): Crop: Area, ..." or
            # "X(b) Area, Production and Yield of Crop during ..."
            if re.search(rf"\(b\)\s*:?\s*({pat})[^:]{{0,20}}:?\s*Area,", flat) or \
               re.search(rf"\(b\)\s*Area, Production and Yield of ({pat})", flat):
                if crop == "Rice" and re.search(r"\(b\)\s*:?\s*(Rice|Area, Production and Yield of Rice)", flat) is None:
                    continue
                pages.setdefault(crop, []).append(i)
    return pages


def block_years(lines: list[str]) -> list[int]:
    seen = []
    for line in lines:
        m = YEAR.match(line)
        if m and not line.endswith("*"):
            y = int(m.group(1))
            if y not in seen:
                seen.append(y)
        if len(seen) == 2:
            break
    return seen


def parse_rows(lines: list[str]) -> list[tuple[str, list[float], int]]:
    """(state, ten values, line index) for every state-like row on the page."""
    rows, i = [], 0
    while i < len(lines):
        name, j = [], i
        while j < len(lines) and re.match(r"^[A-Z][A-Za-z.&/ -]*$", lines[j]) and len(name) < 3:
            name.append(lines[j]); j += 1
        if name and j + 10 <= len(lines) and all(VAL.match(x) for x in lines[j:j + 10]):
            rows.append((" ".join(name), [to_num(x) for x in lines[j:j + 10]], i))
            i = j + 10
        else:
            i += 1
    return rows


KNOWN = set(ours["state"]) | {"others", "all india"}
records, page_log = [], []
for ed in EDITIONS:
    doc = fitz.open(RAW / f"asg{ed}.pdf")
    for crop, pidx in find_tables(doc).items():
        # Several pages can match (the contents page, a page that continues the table); the
        # table is the page with the most state rows.
        best = None
        for p in pidx:
            lines = [l.strip() for l in doc[p].get_text().split("\n") if l.strip()]
            rows = [(norm_state(n), v) for n, v, _ in parse_rows(lines)]
            rows = [(n, v) for n, v in rows if n in KNOWN]
            seen, uniq = set(), []
            for n, v in rows:                                  # a state once per page (first = this table)
                if n not in seen:
                    seen.add(n); uniq.append((n, v))
            if best is None or len(uniq) > len(best[2]):
                best = (p, lines, uniq)
        if best:
            p, lines, rows = best
            yrs = block_years(lines)
            # --- EDIT 2026-11-24: the 2020 edition's potato and onion pages print no year header, so
            # the two years read from the page text come out in the wrong order. Its second block is
            # 2018-19: UP potato 15,323.55 kt and All India 50,190 kt equal the 2019 edition's 2018-19
            # and NHB's 2018-19 final; All India onion 22,819 kt is the 2018-19 final, 26,148 kt 2019-20.
            if (ed, crop) in {(2020, "Potato"), (2020, "Onion")} and len(yrs) == 2:
                yrs = sorted(yrs, reverse=True)
            # --- end EDIT
            page_log.append(dict(edition=ed, crop=crop, page=p + 1, years=yrs, n_rows=len(rows)))
            if len(yrs) != 2 or not rows:
                continue
            for n, v in rows:
                for b, y in enumerate(yrs):
                    a, pr, yl = v[5 * b], v[5 * b + 2], v[5 * b + 4]
                    records.append(dict(edition=ed, page=p + 1, crop=crop, state=n, ay=y,
                                        area_raw=a, prod_raw=pr, yield_kg_ha=yl, block=b))
asg = pd.DataFrame(records)
pages = pd.DataFrame(page_log)
print(pages.pivot_table(index="crop", columns="edition", values="n_rows", aggfunc="first").fillna(0).astype(int).to_string())
missing = pages[pages.years.map(len) != 2]
print("pages without two block years:\n", missing.to_string())

# %% [markdown]
# ### Checks on the parse
# 1. **Units:** reported yield = production / area for state rows (catches a wrong unit or a
#    shifted column).
# 2. **Block years:** a year printed in two editions must give near-equal All-India values
#    (4th advance vs final estimate, usually within a few %). A swapped order would show as a
#    one-year shift.
# 3. **Sums:** listed states + Others = All India.

# %%
asg["area_ha"] = asg.apply(lambda r: r.area_raw * CROPS[r.crop][1], axis=1)
asg["prod_t"] = asg.apply(lambda r: r.prod_raw * CROPS[r.crop][2], axis=1)
calc = asg.prod_t / asg.area_ha * 1000                       # kg/ha
asg["yield_check"] = calc / asg.yield_kg_ha
bad_units = asg[(asg.state != "others") & asg.yield_kg_ha.gt(0) & ~asg.yield_check.between(0.9, 1.1)]
print("rows where printed yield != production/area (+-10%):", len(bad_units), "of", len(asg))
print(bad_units.groupby(["crop", "edition"]).size().to_string())

ai = asg[asg.state == "all india"].pivot_table(index=["crop", "ay"], columns="edition", values="prod_t")
drift = []
for (crop, ay), row in ai.iterrows():
    v = row.dropna()
    if len(v) == 2:
        drift.append(dict(crop=crop, ay=ay, e1=v.index[0], e2=v.index[1], ratio=v.iloc[1] / v.iloc[0]))
drift = pd.DataFrame(drift)
print("All-India production, same year in two editions: ratio quantiles",
      drift.ratio.quantile([0, .05, .5, .95, 1]).round(3).to_dict())
print(drift[~drift.ratio.between(0.85, 1.15)].to_string())

sums = asg[asg.state != "all india"].groupby(["edition", "crop", "ay"])[["area_ha", "prod_t"]].sum()
tot = asg[asg.state == "all india"].set_index(["edition", "crop", "ay"])[["area_ha", "prod_t"]]
chk = (sums / tot).dropna()
print("states+Others / All India, area and production: quantiles",
      chk.area_ha.quantile([0, .5, 1]).round(3).to_dict(), chk.prod_t.quantile([0, .5, 1]).round(3).to_dict())

# %%
# A row whose printed yield is far from production / area is a parse or print error (4 rows of
# any size: Haryana bajra in the 2022 edition, a line shift; potato All India 2016-17 in 2018;
# West Bengal maize 2018-19 in 2020; AP tur 2018-19). Small-area rows fail on rounding alone.
# Failing rows are kept in the long table but not used; an earlier edition's value is used instead.
asg["ok"] = (asg.yield_check.between(0.75, 1.33) | asg.yield_kg_ha.isna() | (asg.yield_kg_ha == 0)
             | (asg.area_ha < 1e5) | (asg.state == "others"))
print("rows set aside:", (~asg.ok).sum())
# Latest vintage per (crop, state, year); keep the edition so the reader can find the page.
asg = asg.sort_values("edition")
ministry = asg[asg.ok].groupby(["crop", "state", "ay"]).tail(1).copy()
ministry["vintage"] = np.where(ministry.edition > ministry.ay + 2, "final", "latest available")
asg.to_csv(OUT / "ministry_state_long.csv", index=False)
ministry = ministry[ministry.ay.between(*AY_RANGE)]

# %% [markdown]
# ## Gaps: ours minus Ministry, by state, crop and year
#
# The national gap is split into the listed states plus "Rest". "Rest" is Ministry All India minus
# the listed states, against our total minus the same states.

# %%
m = ministry[~ministry.state.isin(["others", "all india"])][["crop", "state", "ay", "area_ha", "prod_t", "yield_kg_ha", "edition", "page", "vintage"]]
g = m.merge(ours[["crop", "state", "ay", "area_ha", "prod_t", "seasons"]], on=["crop", "state", "ay"],
            how="left", suffixes=("_min", "_ours"))
g[["area_ha_ours", "prod_t_ours"]] = g[["area_ha_ours", "prod_t_ours"]].fillna(0)
g["d_area"] = g.area_ha_ours - g.area_ha_min
g["d_prod"] = g.prod_t_ours - g.prod_t_min
g["r_area"] = g.area_ha_ours / g.area_ha_min
g["r_prod"] = g.prod_t_ours / g.prod_t_min
g["yield_ours"] = g.prod_t_ours / g.area_ha_ours
g["yield_min"] = g.yield_kg_ha / 1000
# A crop-year with no rows in our record at all is not in the release, so it is not a gap. The
# 2021-24 workbook carries only food grains for 2023-24, so cotton, sugarcane, soybean and the
# rest have no 2023-24 rows.
in_release = ours.groupby(["crop", "ay"]).prod_t.sum().gt(0)
g = g[[in_release.get((c, a), False) for c, a in zip(g.crop, g.ay)]].copy()
g.to_csv(OUT / "gaps.csv", index=False)

nat = []
allind = ministry[ministry.state == "all india"].set_index(["crop", "ay"])
our_tot = ours.groupby(["crop", "ay"])[["area_ha", "prod_t"]].sum()
for (crop, ay), sub in g.groupby(["crop", "ay"]):
    if (crop, ay) not in allind.index or (crop, ay) not in our_tot.index:
        continue
    A = allind.loc[(crop, ay)]
    O = our_tot.loc[(crop, ay)]
    rest_p = (O.prod_t - sub.prod_t_ours.sum()) - (A.prod_t - sub.prod_t_min.sum())
    rest_a = (O.area_ha - sub.area_ha_ours.sum()) - (A.area_ha - sub.area_ha_min.sum())
    row = dict(crop=crop, ay=ay, ministry_prod=A.prod_t, ours_prod=O.prod_t, gap_prod=O.prod_t - A.prod_t,
               ministry_area=A.area_ha, ours_area=O.area_ha, gap_area=O.area_ha - A.area_ha,
               rest_gap_prod=rest_p, rest_gap_area=rest_a)
    top = sub.reindex(sub.d_prod.abs().sort_values(ascending=False).index).head(3)
    row["top_states_prod"] = "; ".join(f"{s} {d / 1e6 if CROPS[crop][2] >= 1e5 else d / 1e3:+.2f}"
                                       for s, d in zip(top.state, top.d_prod))
    nat.append(row)
nat = pd.DataFrame(nat)
nat["gap_prod_pct"] = 100 * nat.gap_prod / nat.ministry_prod
nat["gap_area_pct"] = 100 * nat.gap_area / nat.ministry_area
nat.to_csv(OUT / "national_split.csv", index=False)
print(nat.pivot(index="crop", columns="ay", values="gap_prod_pct").round(1).to_string())

# %% [markdown]
# ## Checks against the 2026-11-23 numbers
# - MP wheat 2020-21: ours 35.67 Mt, Ministry 18.18 Mt.
# - Telangana rice 2020-21: ours 14.57 Mt, Ministry 10.22 Mt.
# - Punjab wheat from 2018-19: identical.
# - Wheat national gap 2019-20: 24.6 Mt.

# %%
def val(crop, state, ay, col):
    r = g[(g.crop == crop) & (g.state == state) & (g.ay == ay)]
    return float(r[col].iloc[0]) if len(r) else np.nan


checks = {
    "MP wheat 2020-21 ours (Mt)": (val("Wheat", "madhya pradesh", 2020, "prod_t_ours") / 1e6, 35.67),
    "MP wheat 2020-21 Ministry (Mt)": (val("Wheat", "madhya pradesh", 2020, "prod_t_min") / 1e6, 18.18),
    "Telangana rice 2020-21 ours (Mt)": (val("Rice", "telangana", 2020, "prod_t_ours") / 1e6, 14.57),
    "Telangana rice 2020-21 Ministry (Mt)": (val("Rice", "telangana", 2020, "prod_t_min") / 1e6, 10.22),
    "Punjab wheat 2019-20 gap (Mt)": (val("Wheat", "punjab", 2019, "d_prod") / 1e6, 0.0),
    "Wheat national gap 2019-20 (Mt)": (float(nat[(nat.crop == "Wheat") & (nat.ay == 2019)].gap_prod.iloc[0]) / 1e6, 24.56),
}
for k, (got, want) in checks.items():
    print(f"{k:40s} got {got:8.2f}  expected {want:8.2f}  {'OK' if abs(got - want) < 0.06 else 'DIFFERS'}")

# %% [markdown]
# ## Flags
#
# A (state, crop) is flagged when ours departs from the Ministry by more than `FLAG_REL` **and**
# by more than the absolute floor, in area or production, in at least `FLAG_MIN_YEARS` years.

# %%
big_p = (g.d_prod.abs() > FLAG_REL * g.prod_t_min) & (g.d_prod.abs() > FLAG_ABS_PROD_T)
big_a = (g.d_area.abs() > FLAG_REL * g.area_ha_min) & (g.d_area.abs() > FLAG_ABS_AREA_HA)
# Tobacco, potato and onion are reported in thousands: same floors in ha and t apply.
g["flag_year"] = big_p | big_a
fl = (g[g.flag_year].groupby(["state", "crop"])
      .agg(years=("ay", lambda s: sorted(int(x) for x in s)), n=("ay", "size"),
           max_abs_gap_prod_t=("d_prod", lambda s: float(s.abs().max())),
           sum_gap_prod_t=("d_prod", "sum"), sum_gap_area_ha=("d_area", "sum"))
      .reset_index())
fl = fl[fl.n >= FLAG_MIN_YEARS].sort_values("max_abs_gap_prod_t", ascending=False)
print(len(fl), "flagged (state, crop) pairs;", fl.state.nunique(), "states")
print(fl.groupby("state").size().sort_values(ascending=False).to_string())
flags = fl.to_dict(orient="records")
(OUT / "flags.json").write_text(json.dumps(flags, indent=1, default=float))

# %% [markdown]
# ## Kinds of departure
#
# Each (state, crop) with at least 3 compared years is put in one of four classes:
# - **missing in ours:** in at least half the years, the district series has under 10% of the
#   Ministry's production. A coverage gap in the district tables.
# - **persistent excess / persistent shortfall:** at least 4 years more than 5% above (below), and
#   the median ratio beyond +-5%. The MP-wheat kind.
# - **episodic:** neither of the above, but some single years depart. Often one district-year
#   error in the district tables (e.g. MP cotton 2021-22, about 3x).
#
# Severity is the largest yearly gap as a share of the national (Ministry) total for that crop-year.

# %%
gn = g.merge(nat[["crop", "ay", "ministry_prod", "ministry_area"]], on=["crop", "ay"], how="left")  # g carries flag_year
cls_rows = []
for (s, c), x in gn.groupby(["state", "crop"]):
    x = x[x.prod_t_min > 0]
    if len(x) < 3:
        continue
    both = x[x.prod_t_ours > 0.1 * x.prod_t_min]
    hi, lo = int((both.r_prod > 1.05).sum()), int((both.r_prod < 0.95).sum())
    med = float(both.r_prod.median()) if len(both) else np.nan
    if len(x) - len(both) >= len(x) / 2:
        kind = "missing in ours"
    elif hi >= 4 and med > 1.05:
        kind = "persistent excess"
    elif lo >= 4 and med < 0.95:
        kind = "persistent shortfall"
    elif x.flag_year.any():                         # a year past both flag thresholds
        kind = "episodic"
    else:
        kind = "agrees"
    worst = x.loc[(x.d_prod.abs() / x.ministry_prod).idxmax()]
    cls_rows.append(dict(state=s, crop=c, kind=kind, years=len(x), years_hi=hi, years_lo=lo,
                         median_ratio_prod=med, median_ratio_area=float(both.r_area.median()) if len(both) else np.nan,
                         median_ratio_yield=float((both.yield_ours / both.yield_min).median()) if len(both) else np.nan,
                         worst_ay=int(worst.ay), worst_share_of_national_pct=float(100 * abs(worst.d_prod) / worst.ministry_prod),
                         worst_ratio=float(worst.r_prod)))
kinds = pd.DataFrame(cls_rows).sort_values("worst_share_of_national_pct", ascending=False)
kinds.to_csv(OUT / "kinds.csv", index=False)
print(kinds.kind.value_counts().to_string())

# %% [markdown]
# ## Held yields in the Ministry series
#
# A state yield printed identically (to the kg/ha) in 3 or more consecutive years, in a table where
# it is not a tiny state. MP wheat at 2,993 kg/ha is the example. Read from the latest-vintage
# values, so the run is in the series the national total uses.

# %%
held = []
for (s, c), x in ministry[~ministry.state.isin(["others", "all india"])].groupby(["state", "crop"]):
    x = x.sort_values("ay")
    yv, ay = x.yield_kg_ha.values, x.ay.values
    run = 1
    for i in range(1, len(yv) + 1):
        if i < len(yv) and yv[i] == yv[i - 1] and ay[i] == ay[i - 1] + 1 and yv[i] > 0:
            run += 1
            continue
        if run >= 3:
            held.append(dict(state=s, crop=c, yield_kg_ha=float(yv[i - 1]), first_ay=int(ay[i - run]), last_ay=int(ay[i - 1]), years=run))
        run = 1
held = pd.DataFrame(held)
held.to_csv(OUT / "held_yields.csv", index=False)
print(held.to_string() if len(held) else "no held yields")

# %% [markdown]
# ## State-government figures (third column)
#
# Read from `out/state_sources/state_gov/results.json`: the overnight agents' structured returns,
# copied from the workflow journal. Every number is checked here against the saved PDF.
# - **confirmed:** the number appears in the cited page's text (also the pages either side, since
#   printed and PDF page numbers differ), in any of its usual spellings (37198, 37,198, 371.98).
# - **chart / news / snippet:** cannot be checked from text. Kept, but marked as such.
# - **unconfirmed:** a text read that is not found on the page. Not used.
#
# Units go to ha and t. Paddy goes to milled rice at 2/3: Telangana's directorate uses that ratio,
# and it reproduces MP's 2015-16 Ministry rice exactly.

# %%
SG_JSON = OUT / "state_gov" / "results.json"
def multiplier(unit: str) -> float:
    """The number word in a printed unit: lakh, thousand ('000), million, crore."""
    u = unit.lower()
    for pat, f in [(r"crore", 1e7), (r"million", 1e6), (r"lakh", 1e5), (r"thousand|'?\s*000\b|000'", 1e3)]:
        if re.search(pat, u):
            return f
    return 1.0


def factor_area(unit: str) -> float:
    u = unit.lower()
    return multiplier(u) * (0.404686 if "acre" in u else 1.0)


def factor_prod(unit: str, crop: str) -> float:
    """To tonnes. Bales are lint (cotton, 170 kg) or fibre (jute, 180 kg). A bare 'lakh' is
    lakh tonnes (MP's SLBC table header 'Production (lakh)'; checked against the district series)."""
    u = unit.lower()
    if "bale" in u:
        return multiplier(u) * (0.180 if crop == "Jute & Mesta" else 0.170)
    return multiplier(u) * (0.1 if "quintal" in u else 1.0)


def spellings(v: float) -> set[str]:
    out = set()
    for d in (0, 1, 2, 3):
        s = f"{v:.{d}f}"
        out |= {s, f"{v:,.{d}f}"}
        # Indian grouping, e.g. 1,23,456
        ip, _, dp = s.partition(".")
        if len(ip) > 3:
            head, tail = ip[:-3], ip[-3:]
            head = ",".join(re.findall(r"\d{1,2}(?=(?:\d{2})*$)", head))
            out.add(f"{head},{tail}" + (f".{dp}" if dp else ""))
    return {x for x in out if len(x.replace(",", "").replace(".", "").lstrip("0")) >= 2}


def check_number(n: dict) -> str:
    if n.get("read_method") in ("chart", "news", "snippet"):
        return n["read_method"]
    f = n.get("local_file") or ""
    if not f or not Path(f).exists():
        return "unconfirmed (no saved file)"
    if f.lower().endswith((".html", ".htm")):                # a saved web page: search its visible text
        raw = re.sub(r"<[^>]+>", " ", Path(f).read_text(errors="ignore"))
        text = re.sub(r"\s+", " ", raw)
        found = any(re.search(rf"(?<![\d.]){re.escape(s)}(?![\d])", text) for s in spellings(float(n["value"])))
        return "confirmed" if found else "unconfirmed"
    if not f.lower().endswith(".pdf"):
        return "unconfirmed (not a PDF or HTML file)"
    try:
        doc = fitz.open(f)
        p = int(re.findall(r"\d+", str(n.get("page", "0")))[0])
    except Exception:
        return "unconfirmed (page unreadable)"
    text = " ".join(doc[i].get_text() for i in range(max(0, p - 2), min(doc.page_count, p + 1)))
    text = re.sub(r"\s+", " ", text)
    return "confirmed" if any(re.search(rf"(?<![\d.]){re.escape(s)}(?![\d])", text) for s in spellings(float(n["value"]))) else "unconfirmed"


sg = pd.DataFrame()
# --- EDIT 2026-11-24: also read the second pass (results_pass2.json, flagged pairs not searched in
# pass 1). Group keys differ between passes, so the rows stay distinguishable by `group`.
SG_JSONS = sorted((OUT / "state_gov").glob("results*.json"))
if SG_JSONS:
    groups = [gr for f in SG_JSONS for gr in json.loads(f.read_text())]
# --- end EDIT
    rows = [dict(group=gr["key"], **n) for gr in groups for n in gr.get("numbers", [])]
    sg = pd.DataFrame(rows)
    sg["check"] = [check_number(r) for r in sg.to_dict("records")]
    sg["state_n"] = sg.state.map(norm_state)
    crop_n = {k.lower(): k for k in CROPS}
    crop_n.update({"paddy": "Rice", "soyabean": "Soybean", "arhar": "Tur", "tur (arhar)": "Tur", "arhar/tur": "Tur",
                   "rapeseed and mustard": "Rapeseed & Mustard", "mustard": "Rapeseed & Mustard",
                   "sorghum": "Jowar", "pearl millet": "Bajra", "cotton (lint)": "Cotton", "sugar cane": "Sugarcane"})
    # --- EDIT 2026-11-24: spellings expected in pass 2 (lentil, jute, pigeon pea)
    crop_n.update({"masoor": "Lentil", "masur": "Lentil", "jute": "Jute & Mesta", "mesta": "Jute & Mesta",
                   "pigeon pea": "Tur", "redgram": "Tur", "red gram": "Tur"})
    # --- end EDIT
    sg["crop_n"] = sg.crop.str.strip().str.lower().map(lambda c: crop_n.get(c, next((v for k, v in crop_n.items() if k in c), None)))
    sg["ay_n"] = pd.to_numeric(sg.ay.astype(str).str.extract(r"(20\d\d)")[0], errors="coerce")
    # Paddy only where the source labels the row as paddy (the agents also wrote "rice, as printed;
    # not stated whether paddy", which must not count).
    basis = sg.basis.fillna("")
    is_paddy = basis.str.contains(r"(?i)^\s*paddy|labelled 'paddy'") | sg.crop.str.contains("(?i)paddy")
    f_a = sg.unit.map(factor_area)
    f_p = [factor_prod(u, c) for u, c in zip(sg.unit, sg.crop_n)]
    sg["value_si"] = np.where(sg.measure == "area", sg.value * f_a,
                     np.where(sg.measure == "production", sg.value * np.array(f_p) * np.where(is_paddy, 2 / 3, 1.0), np.nan))
    # Seasonal rows (Maharashtra prints kharif and rabi jowar separately) are summed when the same
    # document gives both seasons for the year; a lone season is dropped as partial.
    seas = sg.crop.str.extract(r"(?i)\((kharif|rabi|summer)\)")[0].str.lower()
    # --- EDIT 2026-11-24: pass 2 marks a season in the unit instead ("'000 hect (Rabi only)", Odisha)
    seas = seas.fillna(sg.unit.str.extract(r"(?i)\b(kharif|rabi|summer)\s+only")[0].str.lower())
    # --- end EDIT
    sg["season_part"] = seas
    part = sg[seas.notna()]
    if len(part):
        keys = ["group", "state", "state_n", "crop_n", "ay_n", "ay", "measure", "doc_url", "check", "read_method"]
        summed = (part.groupby(keys, dropna=False)
                  .agg(value_si=("value_si", "sum"), n_seasons=("season_part", "nunique"), unit=("unit", "first"),
                       page=("page", "first"), quote=("quote", lambda q: " + ".join(q)), local_file=("local_file", "first"))
                  .reset_index())
        summed = summed[summed.n_seasons >= 2].assign(crop=lambda d: d.crop_n, value=np.nan, basis="seasons summed")
        sg = pd.concat([sg[seas.isna()], summed.drop(columns="n_seasons")], ignore_index=True)
    sg.to_csv(OUT / "state_gov_numbers.csv", index=False)
    print(sg.groupby(["group", "check"]).size().unstack(fill_value=0).to_string())
else:
    print("no state-government results yet:", SG_JSON)

# %% [markdown]
# ## Three-way tables
#
# For every state x crop that is not "agrees", one table: area (kha), production (kt) and yield
# (t/ha) for ours, the state government, and the Ministry. State-government values are checked
# numbers only; chart reads are marked "c", news "n". Where a state source gives several values for
# one year (an advance and a final estimate), the latest-stage text value is shown.

# %%
def sg_value(state, crop, ay, measure):
    if sg.empty:
        return None, ""
    x = sg[(sg.state_n == state) & (sg.crop_n == crop) & (sg.ay_n == ay) & (sg.measure == measure) & sg.value_si.notna()
           & sg.check.isin(["confirmed", "chart", "news", "snippet"])]
    if x.empty:
        return None, ""
    order = {"confirmed": 0, "chart": 1, "news": 2, "snippet": 3}
    x = x.assign(o=x.check.map(order)).sort_values("o")
    mark = {"confirmed": "", "chart": "c", "news": "n", "snippet": "s"}[x.check.iloc[0]]
    return float(x.value_si.iloc[0]), mark


def cell(a, p):
    if a is None and p is None:
        return "—"
    fa = "—" if a is None or not np.isfinite(a) else f"{a / 1e3:,.0f}"
    fp = "—" if p is None or not np.isfinite(p) else f"{p / 1e3:,.0f}"
    fy = f"{p / a:.2f}" if a and p and np.isfinite(a) and np.isfinite(p) and a > 0 else "—"
    return f"{fa} / {fp} / {fy}"


md = ["# Three-way tables: ours (district series) vs state government vs Ministry state estimate",
      "",
      "Each cell is **area (kha) / production (kt) / yield (t/ha)**. Rice is milled rice (the state's paddy × 2/3); cotton is lint",
      "(bales × 170 kg); jute & mesta bales × 180 kg. State-government values: plain = number found in the cited PDF page text;",
      "c = read from a chart; n = news report; s = search snippet. Ministry = latest ASG edition. Generated by",
      "`analysis/state_source_comparison.py`; sources for every state-government number are in `state_gov_numbers.csv`.", ""]
# Episodic cases are many (one bad year each); only those whose worst year is at least
# EPISODIC_SHOW_PCT of the national total get a table. The rest are listed in kinds.csv.
EPISODIC_SHOW_PCT = 2.0                                                                 # EDIT
kinds_show = kinds[(kinds.kind != "agrees") & ((kinds.kind != "episodic") | (kinds.worst_share_of_national_pct >= EPISODIC_SHOW_PCT))]
for kind in ["persistent excess", "persistent shortfall", "missing in ours", "episodic"]:
    sub = kinds_show[kinds_show.kind == kind]
    if sub.empty:
        continue
    md.append(f"## {kind.capitalize()} ({len(sub)})\n")
    for _, k in sub.iterrows():
        x = g[(g.state == k.state) & (g.crop == k.crop)].sort_values("ay")
        md.append(f"### {k.state.title()} — {k.crop}")
        md.append(f"Median ratio ours/Ministry: production {k.median_ratio_prod:.2f}, area {k.median_ratio_area:.2f}, "
                  f"yield {k.median_ratio_yield:.2f}. Worst year {k.worst_ay}-{str(k.worst_ay + 1)[2:]}: "
                  f"{k.worst_share_of_national_pct:.1f}% of the national total.\n")
        md.append("| Year | Ours | State government | Ministry | Ours ÷ Ministry (prod.) |")
        md.append("|---|---|---|---|---|")
        for _, r in x.iterrows():
            sa, ma = sg_value(k.state, k.crop, int(r.ay), "area")
            sp, mp_ = sg_value(k.state, k.crop, int(r.ay), "production")
            s_cell = cell(sa, sp) + (f" {ma or mp_}" if (ma or mp_) else "")
            md.append(f"| {int(r.ay)}-{str(int(r.ay) + 1)[2:]} | {cell(r.area_ha_ours, r.prod_t_ours)} | {s_cell} | "
                      f"{cell(r.area_ha_min, r.prod_t_min)} | {r.r_prod:.2f} |")
        md.append("")
(OUT / "three_way_tables.md").write_text("\n".join(md))
print("wrote", OUT / "three_way_tables.md", len(md), "lines")

# %% [markdown]
# ## Report
#
# `report.md`: the national gap by crop and year; the biggest departures in each class; held
# yields; what the state governments' own publications show. Interpretation is kept short and is
# written into `NOTES` by hand (one line per case, with its evidence tag). Everything else is
# generated.

# %%
# (state, crop) -> one-line note, written 2026-11-24 after reading the three-way tables.   # EDIT
# Tags: [verified: source] / [inferred] as in ASSESSMENTS.md. "State" = state-government publication.
NOTES = {
    ("madhya pradesh", "Wheat"): "Ours = state's land-record area and state production (MP Economic Survey, assembly reply, LUS) [verified]; Ministry 1.5–2× lower 2018-19–2022-23, yield held at 2,993 kg/ha; equal in 2023-24 [verified]",
    ("madhya pradesh", "Rice"): "Area 1.2–1.8× Ministry from 2018-19 (= land records) [verified]; 2022-23 ours equals the state's paddy figure entered as rice (yield 3.41 t/ha): candidate defect [inferred]",
    ("madhya pradesh", "Maize"): "Yield-driven, area equal; state 2018-19 = ours [verified: SLBC copy of MP Economic Survey 2020-21]",
    ("madhya pradesh", "Cotton"): "Ours ≈0.5× Ministry at equal area most years; 2021-22 ×3.3 with district lint yields 1.2–2.2 t/ha (bales not converted?): candidate defect [inferred]; state 2018-19 = ours [verified]",
    ("madhya pradesh", "Soybean"): "State figures 2019-20–2022-23 = ours, not Ministry [news: assembly reply]",
    ("maharashtra", "Jowar"): "State Economic Survey 2021-22, 2022-23 (kharif + rabi) = ours within 1–5% [verified]; Ministry 15–30% lower",
    ("maharashtra", "Sugarcane"): "Ours 1.1–1.2× Ministry 2021-22–2022-23; state 2022-23 is higher still (144.5 Mt) [verified]",
    ("uttar pradesh", "Sugarcane"): "Ours = Ministry to 2019-20; area 2.74 vs 2.18 Mha in 2020-21–2021-22; state 2022-23 area = ours [news]",
    ("uttar pradesh", "Wheat"): "Yield-driven (area equal), 3–17% above; state sources unreachable",
    ("bihar", "Maize"): "Bihar Economic Survey 2016-17 Table 3.4 = ours exactly 2012-13–2015-16 [verified]; Ministry yield up to 43% lower",
    ("bihar", "Rice"): "Bihar Economic Survey 2016-17 Table 3.4 = ours exactly 2012-13–2015-16 [verified]",
    ("rajasthan", "Wheat"): "State DES Agricultural Statistics of Rajasthan = ours 2012-13–2022-23 [verified]; 2023-24 ours = Ministry 9.70 Mt while the state prints 12.02 Mt [verified]",
    ("rajasthan", "Bajra"): "State DES = ours 2012-13–2022-23 [verified]",
    ("rajasthan", "Rapeseed & Mustard"): "State DES = ours 2012-13–2022-23 [verified]",
    ("telangana", "Rice"): "State Socio Economic Outlook = ours (2020-21 exact) [verified, 2026-11-23]",
    # --- EDIT 2026-11-24: second pass (Odisha, Karnataka, Haryana, Punjab, Tamil Nadu, Gujarat, potato)
    ("odisha", "Rice"): "Odisha Agriculture Statistics 2023-24 (p. 96) = ours 2013-14–2022-23 in area and milled rice [verified]; Ministry 10–30% lower. 2012-13 state area 4.02 Mha confirms the flagged defect odisha_2013_summer_rice_area (ours 12.4). 2023-24 state 11.54 Mt, above both ours 7.28 and Ministry 8.47 [verified]",
    ("haryana", "Cotton"): "Statistical Abstract of Haryana Table 14.7 = ours 2012-13–2014-15, 2021-22 [verified]; 2020-21 ours 310 t vs state 308 kt (thousand tonnes filed as tonnes in every district): candidate defect [verified values; cause inferred]",
    ("punjab", "Cotton"): "Punjab Economic Survey 2021-22 Table 13: 2019-20 area 248 kha and 1,207 = ours, not Ministry (390 kha) [verified]; header says '000 MT, value read as '000 bales [inferred]",
    ("karnataka", "Maize"): "Karnataka Economic Survey (DES final estimates): 2019-20, 2021-22 area and 2022-23 production = ours within 2%, Ministry 5–10% lower [verified]",
    ("karnataka", "Tur"): "Karnataka Economic Survey: 2019-20 area 16.26 lakh ha = ours, not Ministry 15.5 [verified]",
    ("karnataka", "Tobacco"): "Karnataka Economic Survey: 2019-20 area 0.95 lakh ha = ours, not Ministry 0.90 [verified]",
    ("tamil nadu", "Maize"): "2020-21: TN Statistical Hand Book 2.56 Mt = ours; the Ministry's 2022 edition prints 0.56 Mt at 1,411 kg/ha (its 2021 edition: 2.72): a Ministry misprint [verified]",
    ("tamil nadu", "Jowar"): "2012-13 absent from the district tables (state prints 211 kha) [verified]; other years all three agree",
    ("bihar", "Potato"): "Ours 0.1–0.4× Ministry: most Bihar potato districts absent from the district tables [inferred: district counts not checked]; NHB (central, from the State Directorate of Horticulture) = Ministry [verified]",
    ("uttar pradesh", "Potato"): "NHB 2018-19 final = Ministry [verified]; not a state publication",
    # --- end EDIT
    ("chhattisgarh", "Rice"): "Area 5–16% above, yield too; state sources unreachable",
    ("jharkhand", "Rice"): "All 24 districts report, yet 0.3–0.8× Ministry 2012-13–2016-17 [verified: district counts]; cause not checked",
    ("jharkhand", "Maize"): "As Jharkhand rice",
    ("gujarat", "Cotton"): "2021-22 production 12.6 kt on 2.25 Mha, ~1/100 of other years; the state government's statement gives 73.88 lakh bales = 1,256 kt (Ministry 1,277): candidate defect in ours [news; cause inferred]",
    ("gujarat", "Wheat"): "Ours 1.2–1.4× Ministry 2019-20–2022-23; no state publication obtained (state sites behind a Cloudflare check)",
    ("maharashtra", "Onion"): "Absent from the district tables except 2002-03 [verified]: coverage gap",
    ("punjab", "Potato"): "Absent from the district tables [verified]: coverage gap",
    ("west bengal", "Onion"): "Absent from the district tables [verified]: coverage gap",
    ("odisha", "Tur"): "Odisha Rabi absent from the district tables (Sect. 4.4) [verified]",
    ("odisha", "Lentil"): "Odisha Rabi absent from the district tables (Sect. 4.4) [verified]",
}


SUMMARY = [                                                                                        # EDIT
    "1. **Where the national gap comes from.** For 17 crops, 2012-13 to 2023-24, ours minus the Ministry's national total is",
    "   largest for wheat (+12 to +23% from 2016-17), rice (+9 to +17% from 2019-20), sugarcane (+12 to +17% in 2020-22),",
    "   jowar, maize, bajra and rapeseed-mustard (2021-23). Cotton runs below (-5 to -27%). Onion and potato are far below,",
    "   which is a coverage gap. The gap is about zero for every crop in 2023-24. [verified: Section 1]",
    # --- EDIT 2026-11-24: counts after the second pass
    "2. **The state governments' own figures match ours, not the Ministry's.** Two passes found state publications for",
    "   Rajasthan, Odisha, Maharashtra, Karnataka, Haryana, Bihar (2012-16), Madhya Pradesh (partial), Punjab (2 years) and",
    "   Tamil Nadu (plus Telangana, 2026-11-23). In the years where ours and the Ministry differ by more than 5%, 80 of 93",
    "   values are within 2% of ours (70 confirmed in document text). Of the 6 within 2% of the Ministry, 3 are NHB",
    "   potato figures (a central compilation, not a state publication) and 3 are years where ours carries a source",
    "   error (Odisha rice area 2012-13, already flagged; Haryana cotton 2020-21; Gujarat cotton 2021-22). No state",
    "   publication matched the Ministry where the district series was sound. So the district series carries the states'",
    "   own estimates; the Ministry's state estimates are lower, and the national total and FAOSTAT follow them.",
    "   [verified: Section 4] Not obtained from any state publication: UP, Gujarat, West Bengal, Andhra Pradesh,",
    "   Chhattisgarh, Jharkhand (sites refused connections or sat behind a bot check; news only for UP and Gujarat).",
    # --- end EDIT
    "3. **2023-24 is reconciled the other way.** The district series equals the Ministry in 2023-24 while the states keep",
    "   their own figures: Rajasthan wheat 12.02 Mt in the state's book against 9.70 Mt in both Ministry series; MP wheat",
    "   32.9 against 22.6 (assembly reply). [verified for Rajasthan; news for MP] Anyone appending the UPAG years to our",
    "   release gets a step down in these states at 2023-24 that is not real.",
    "4. **Candidate source defects in the release, not in pipeline/suspected_defects.csv:**",
    "   - Gujarat cotton 2021-22, about 1/100 of the neighbouring years;",
    "   - MP cotton 2021-22, x3.3 with district lint yields of 1.2-2.2 t/ha;",
    "   - MP rice 2022-23, where the state's paddy figure was entered as rice;",
    "   - Haryana cotton 2020-21, filed in thousand tonnes as tonnes (310 t against the state's 308 kt). [added 2026-11-24]",
    "   Gujarat cotton and Haryana cotton are now confirmed against the state's own figure. Jharkhand 2012-13 to 2016-17",
    "   runs at 0.3-0.8x the Ministry with every district reporting. [inferred; see notes]",
    "   The Ministry series has its own misprint: Tamil Nadu maize 2020-21, 0.56 Mt in the 2022 edition. [verified]",
    "5. **Not resolved.** Why the Ministry's state estimates are lower: no published method note was found. MoSPI's ICS",
    "   review puts MP wheat area between the two series. State sources for UP, MP, Bihar (after 2016), Chhattisgarh,",
    "   Gujarat, West Bengal and Andhra Pradesh were not obtained.",
]


def to_md(df: pd.DataFrame, index: bool = True) -> str:
    """A markdown table without the optional `tabulate` dependency."""
    d = df.reset_index() if index else df
    head = "| " + " | ".join(str(c) for c in d.columns) + " |"
    rule = "|" + "---|" * len(d.columns)
    body = ["| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in row) + " |"
            for row in d.itertuples(index=False)]
    return "\n".join([head, rule] + body)


def fmt_ay(a):
    return f"{int(a)}-{str(int(a) + 1)[2:]}"


rep = ["# Our district series against the Ministry's state estimates: report", "",
       "Generated by `analysis/state_source_comparison.py`. Diagnostic only: nothing here changes the release.", "",
       "**Series compared.** *Ours* is the Ministry's district-wise series (DES district APY, our source) summed to state.",
       "*Ministry* is the Ministry's state estimate (final, or latest available) from *Agricultural Statistics at a Glance*",
       "Tables x(b), editions 2014–2024. The national total and FAOSTAT are built from these. *State government* is the state's",
       "own publication, where found (see `three_way_tables.md`).", "",
       "## Summary (written 2026-11-24 from the sections below)", ""] + SUMMARY + ["",
       "## 1. National gap, ours minus Ministry, % of the Ministry's national production", ""]
piv = nat.pivot(index="crop", columns="ay", values="gap_prod_pct").round(1)
piv.columns = [fmt_ay(c) for c in piv.columns]
rep.append(to_md(piv))
rep += ["", "Onion and potato: the district tables cover horticulture only in part (several large states absent), so",
        "their gaps measure coverage, not a disagreement over the same fields. Horticulture tables in the 2021–2024 ASG",
        "editions use a different layout and are not parsed (onion and potato stop at 2019-20).", ""]
rep += ["## 2. Largest departures by class", "",
        "Severity = the worst year's gap as a share of the national (Ministry) total for that crop-year.", ""]
for kind in ["persistent excess", "persistent shortfall", "missing in ours", "episodic"]:
    sub = kinds[kinds.kind == kind].head(15)
    if sub.empty:
        continue
    rep.append(f"### {kind.capitalize()} (top {len(sub)} of {int((kinds.kind == kind).sum())})\n")
    rep.append("| State | Crop | Years >5% high / low | Median ratio prod. (area, yield) | Worst year | Share of national | Note |")
    rep.append("|---|---|---|---|---|---|---|")
    for _, k in sub.iterrows():
        note = NOTES.get((k.state, k.crop), "")
        rep.append(f"| {k.state.title()} | {k.crop} | {k.years_hi} / {k.years_lo} of {k.years} | "
                   f"{k.median_ratio_prod:.2f} ({k.median_ratio_area:.2f}, {k.median_ratio_yield:.2f}) | "
                   f"{fmt_ay(k.worst_ay)} (×{k.worst_ratio:.2f}) | {k.worst_share_of_national_pct:.1f}% | {note} |")
    rep.append("")
rep += ["## 3. Held yields in the Ministry series", "",
        "A state yield printed identically in 3+ consecutive years (latest vintage).", ""]
rep.append(to_md(held, index=False) if len(held) else "None.")
rep.append("")
if not sg.empty:
    # Which series does the state's own figure match, in the years where ours and the Ministry
    # disagree by more than 5%? "Matches" = within 2%.
    mm = sg[sg.measure != "yield"].merge(g[["state", "crop", "ay", "area_ha_ours", "prod_t_ours", "area_ha_min", "prod_t_min"]],
                                         left_on=["state_n", "crop_n", "ay_n"], right_on=["state", "crop", "ay"], how="inner")
    mm["o"] = np.where(mm.measure == "area", mm.area_ha_ours, mm.prod_t_ours)
    mm["m"] = np.where(mm.measure == "area", mm.area_ha_min, mm.prod_t_min)
    mm = mm[(mm.o > 0) & ((mm.o / mm.m - 1).abs() > 0.05)].copy()
    mm["matches"] = np.select([(mm.value_si / mm.o - 1).abs() < 0.02, (mm.value_si / mm.m - 1).abs() < 0.02],
                              ["ours (district series)", "Ministry state estimate"], "neither")
    tab = mm.groupby(["check", "matches"]).size().unstack(fill_value=0)
    rep += ["## 4. Which series do the state governments' own figures match?", "",
            f"State-government numbers in years where ours and the Ministry differ by more than 5%: {len(mm)}.",
            "Match = within 2%. 'confirmed' = found in the text of the saved document at the cited page.", ""]
    rep.append(to_md(tab))
    rep += ["", "Numbers found, by state group and check:", ""]
    cnt = sg.groupby(["group", "check"]).size().unstack(fill_value=0)
    rep.append(to_md(cnt))
    rep.append("")
(OUT / "report.md").write_text("\n".join(rep))
print("wrote", OUT / "report.md")
