# Getting started with the data: a worked introduction

This is the companion to [`RUNNING.md`](RUNNING.md). That document explains what the
dataset is and how to build it. This one assumes the data already exists on your disk and
shows, with code you can run, how to load it, plot it, and build the series people most
often ask for: one crop in one year, a national series by season, a state series by
season, one district's history, and yield.

Every code block below is a cell. They run in order and each one builds on the ones
before it, so read from the top the first time. The whole file is also a notebook: see the
last section for how to open it in Jupyter or execute it headless.

The code uses only `pandas`, `matplotlib` and, for the two maps, `geopandas`. All three
are in the `stablebound-india` environment.

---

## 1. Before you start

You need the finished statistics on disk. There are two ways to have them:

- You cloned this repository and ran `make all` (see `RUNNING.md`, section 3). The files
  are then under `out/`.
- You downloaded the Zenodo deposit and did not run anything. The files are then under
  `products/` and `intermediates/` in the deposit.

The first cell handles both. If you are in the repository, it finds the root by walking
up from the current directory. If not, edit the `DEPOSIT` line.

```python
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

REPO = next((p for p in (Path.cwd(), *Path.cwd().parents)
             if (p / "pipeline" / "_paths.py").exists()), None)

if REPO is not None:                       # a clone, after `make all`
    PRODUCTS = REPO / "out" / "06_stabilized"
    BOUNDARIES = PRODUCTS                  # stable_<year>.geojson
    SNAPSHOTS = REPO / "out" / "03_admin_snapshots.csv"
    DISTRICT_STATS = REPO / "out" / "04_crop_stats_with_ids.csv"
else:                                      # the deposit alone
    DEPOSIT = Path("/path/to/deposit")     # <- edit this
    PRODUCTS = DEPOSIT / "products"
    BOUNDARIES = PRODUCTS / "stable_boundaries"
    SNAPSHOTS = DEPOSIT / "intermediates" / "03_admin_snapshots.csv"
    DISTRICT_STATS = DEPOSIT / "intermediates" / "04_crop_stats_with_ids.csv"

FIG_DIR = (REPO or Path.cwd()) / "out" / "figures" / "getting_started"
FIG_DIR.mkdir(parents=True, exist_ok=True)

print("reading from", PRODUCTS)
```

---

## 2. Load the data

The one file to know is `crop_stats_stabilized.csv`. It is tidy: one row is one
measurement, identified by where (`stable_id`), when (`year`, `season`), what (`crop`) and
which quantity (`indicator`). Think of it as a ledger rather than a spreadsheet. Every
question you ask is a filter on the ledger followed by a sum.

```python
stats = pd.read_csv(PRODUCTS / "crop_stats_stabilized.csv", low_memory=False)
print(f"{len(stats):,} rows as published")
stats["complete"] = stats["complete"].astype(bool)
```

```python
print("harvest years :", stats["year"].min(), "to", stats["year"].max())
print("stable groups :", stats["stable_id"].nunique())
print("crops         :", stats["crop"].nunique())
print("seasons       :", sorted(stats["season"].unique()))
print("indicators    :", list(stats["indicator"].unique()))
stats.head()
```

---

## 3. What a row means

`RUNNING.md` section 5 has the full column table. Three things matter for everything
below.

**`stable_id` is a stable group, not a district.** Districts split, merge and get renamed
over the record. A stable group is the union of every district that interacts through
such a change, so its outline is the same in every year. Picture a mosaic in a fixed
frame: the tiles get re-cut over time, but the frame does not move. The statistics are
summed onto the frame. A group is usually one district; the largest contain a dozen. Many
groups keep the id of one of their member districts, which is why a `stable_id` looks
like a district id.

**`year` is the harvest year.** India's agricultural year runs July to June and is written
"2012-13". Kharif, Autumn and Winter crops are harvested in the first calendar year of
that pair, Rabi and Summer crops in the second. So agricultural year 2012-13 contributes
Kharif rice to `year == 2012` and Rabi wheat to `year == 2013`. `Whole Year` rows sit at
the first year, except where a state files the crop by season almost only as Rabi or
Summer: those sit at the second, like Rabi, and carry `whole_year_dated_as_rabi` in
`notes`. If you compare against a source that keys on the agricultural year, shift by
season and that code, not by a constant.

**`complete` tells you whether the sum is whole.** A group with six districts, of
which four reported, lists the four in `constituent_ids`, the two silent ones in
`missing_unit_ids`, and has `complete == False`. Its `value` is a sum over four districts
and will look like a decline. Section 7 shows how much this matters in practice. The
`notes` column is empty on almost every row; README "Data notes" lists its codes.

---

## 4. One crop, one year

The most common first question: how much rice was produced in 2015, and where?

```python
CROP, YEAR = "Rice", 2015

sel = stats[(stats["crop"] == CROP) & (stats["year"] == YEAR)
            & (stats["indicator"] == "production")]

# Sum over seasons to get the annual figure for each stable group.
by_group = sel.groupby("stable_id")["value"].sum().sort_values(ascending=False)

print(f"{CROP}, harvest year {YEAR}: {by_group.sum() / 1e6:.1f} million tonnes "
      f"across {len(by_group)} stable groups")
by_group.head(10)
```

The ids are not readable. To label a group, look up the names of the districts inside it.
Two files give you that: the boundary file lists each group's member districts
(`source_ids`), and the administrative snapshots list every district's name and state in
every year.

```python
import json

snap = pd.read_csv(SNAPSHOTS)                       # one row per district per year
latest = (snap.sort_values("YEAR")                  # each district's most recent name and state
              .drop_duplicates("ADM2_ID", keep="last")
              .set_index("ADM2_ID"))

with open(BOUNDARIES / "stable_1998.geojson") as fh:
    groups = pd.DataFrame([f["properties"] for f in json.load(fh)["features"]])
groups = groups[groups["stable_id"].str.startswith("IN.")]   # drop the one unmatched polygon
members = groups.set_index("stable_id")["source_ids"].str.split(",")


def label(stable_id, n=2):
    """'Amritsar, Tarn Taran' for a two-district group; '+k' when there are more."""
    names = [latest["ADM2_NAME"].get(u, u) for u in members[stable_id]]
    extra = f" +{len(names) - n}" if len(names) > n else ""
    return ", ".join(names[:n]) + extra


top = by_group.head(15)
top.index = [label(i) for i in top.index]
top / 1e6
```

```python
fig, ax = plt.subplots(figsize=(7, 5))
ax.barh(top.index[::-1], top.values[::-1] / 1e6, color="#0072B2")
ax.set_xlabel("production (million t)")
ax.set_title(f"{CROP} production, harvest year {YEAR}: fifteen largest stable groups")
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.savefig(FIG_DIR / "04_top_groups.png", dpi=150, bbox_inches="tight")
```

The same numbers as a map. `stable_1998.geojson` is the boundary that matches the
statistics file, one polygon per stable group. Merge the values onto it and plot.

The first three lines are a workaround for a PROJ configuration problem on some conda
installs, described in `RUNNING.md` section 9. They have to run before `geopandas` is
imported. If you are working from the deposit alone, delete them.

```python
import sys
sys.path.insert(0, str(REPO / "pipeline"))
from _paths import ensure_proj; ensure_proj()

import geopandas as gpd

gdf = gpd.read_file(BOUNDARIES / "stable_1998.geojson")
gdf = gdf.merge(by_group.rename("production_mt"), left_on="stable_id",
                right_index=True, how="left")

fig, ax = plt.subplots(figsize=(7, 7))
gdf.plot(column="production_mt", cmap="Blues", ax=ax, legend=True,
         legend_kwds={"label": "production (t)", "shrink": 0.5},
         missing_kwds={"color": "#e6e6e6", "label": "no rice reported"},
         edgecolor="white", linewidth=0.2)
ax.set_axis_off()
ax.set_title(f"{CROP} production, harvest year {YEAR}")
fig.savefig(FIG_DIR / "04_map.png", dpi=150, bbox_inches="tight")
```

Grey polygons are groups with no rice row that year. That is usually a real absence of the
crop, but it can also be a reporting gap. `RUNNING.md` section 6 lists the known gaps.

---

## 5. A national series, by season

Sum every group and you have the national figure. Keep `season` in the grouping and you
see how the annual total is made up.

```python
SEASONS = ["Kharif", "Winter", "Autumn", "Rabi", "Summer", "Whole Year"]
SEASON_COLOR = {"Kharif": "#D55E00", "Winter": "#56B4E9", "Autumn": "#B07C2A",
                "Rabi": "#009E73", "Summer": "#E69F00", "Whole Year": "#7570B3"}

area = stats[(stats["crop"] == CROP) & (stats["indicator"] == "area")]
national = (area.groupby(["year", "season"])["value"].sum()
                .unstack("season").reindex(columns=SEASONS).fillna(0) / 1e6)
national.round(2).head(8)
```

Two things are worth knowing before any plot. The table starts at 1998: the source's 1997
has no Rabi or Summer rows (those harvests belong to agricultural year 1996-97, which the
source does not cover), so 1997 is not in the release; the constants live in
`pipeline/_window.py` (`RELEASE_START`, `BASE_YEAR`). And `Whole Year` is not a season. It is what a
district files when it reports an annual total with no seasonal split, and which districts
do that varies from year to year. Summing all six columns gives a consistent annual
total. Reading any single column as a series is only safe for a crop and region where
nobody reports annually.

```python
fig, ax = plt.subplots(figsize=(8, 4))
ax.stackplot(national.index, [national[s] for s in SEASONS], labels=SEASONS,
             colors=[SEASON_COLOR[s] for s in SEASONS], edgecolor="white", linewidth=0.5)
ax.set_xlim(national.index.min(), national.index.max())
ax.set_ylim(0, None)
ax.set_ylabel("area (million ha)")
ax.set_title(f"{CROP} area, all India, by season")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.savefig(FIG_DIR / "05_national_by_season.png", dpi=150, bbox_inches="tight")
```

---

## 6. A state series, by season

The statistics file has no state column, and adding one takes a decision, so this section
is longer than the others.

A stable group is built from districts, and a district's state can change: Bihar's
southern districts became Jharkhand in 2000, and Andhra Pradesh's northern districts
became Telangana in 2014. Two rules are possible. Assign each group to the state its
districts are in **today**, which gives every state a series with a fixed outline, at the
cost of a "Telangana" series that runs back to 1998. Or assign each group to its state
**in each year**, which follows the political map, at the cost of a step in Bihar's series
in 2000 that has nothing to do with farming. The first rule is in the spirit of this
dataset, and it is the one used here. The second is a one-line change, shown afterwards.

The first rule is only well defined if no stable group straddles two present-day states.
The cell checks that rather than assuming it.

```python
member_state = (groups.assign(unit_id=members.values)
                      .explode("unit_id")
                      .assign(state=lambda d: d["unit_id"].map(latest["ADM1_NAME"])))

per_group = member_state.groupby("stable_id")["state"].nunique()
assert (per_group <= 1).all(), "a stable group spans two present-day states"

state_of = (member_state.dropna(subset=["state"])
                        .drop_duplicates("stable_id")
                        .set_index("stable_id")["state"])
stats["state"] = stats["stable_id"].map(state_of)

print(stats["state"].isna().sum(), "rows could not be assigned a state")
print(stats["state"].nunique(), "states and union territories")
```

Now see exactly which groups the rule reassigns, and for which years. The cell looks up
each group's member districts in the snapshot for that year and compares the state
there with the present-day state. Some renames appear too, because the snapshot uses the
name of the day.

```python
cells = stats.drop_duplicates(["stable_id", "year"])[["stable_id", "year", "constituent_ids"]]
cells = cells.assign(unit_id=cells["constituent_ids"].str.split(",")).explode("unit_id")

year_state = (cells.merge(snap[["YEAR", "ADM2_ID", "ADM1_NAME"]],
                          left_on=["year", "unit_id"], right_on=["YEAR", "ADM2_ID"])
                   .rename(columns={"ADM1_NAME": "state_that_year"}))
assert (year_state.groupby(["stable_id", "year"])["state_that_year"].nunique() <= 1).all()

year_state = year_state.drop_duplicates(["stable_id", "year"])
year_state["state_today"] = year_state["stable_id"].map(state_of)

changed = year_state[year_state["state_that_year"] != year_state["state_today"]]
(changed.groupby(["state_today", "state_that_year"])["year"]
        .agg(first="min", last="max", group_years="count"))
```

If you would rather follow the political map, replace `state_of` with a lookup on
`(stable_id, year)` built from `year_state`, and merge on both columns.

With a state on every row, a state series is the national series with one more filter.

```python
def state_by_season(state, crop, indicator="area"):
    """Year x season table for one state and crop, in the file's units."""
    sel = stats[(stats["state"] == state) & (stats["crop"] == crop)
                & (stats["indicator"] == indicator)]
    return (sel.groupby(["year", "season"])["value"].sum()
               .unstack("season").reindex(columns=SEASONS))


wb = state_by_season("West Bengal", "Rice") / 1e6
wb.round(2).tail(5)
```

West Bengal is a good first example because its rice is not a Kharif crop in the
Ministry's classification: it is reported as Autumn, Winter and Summer, the local aus,
aman and boro seasons. A "Kharif rice" series for this state would be empty.

```python
fig, ax = plt.subplots(figsize=(8, 4))
for s in SEASONS:
    if wb[s].notna().any():
        ax.plot(wb.index, wb[s], color=SEASON_COLOR[s], lw=2, label=s)
        ax.annotate(s, (wb.index[-1], wb[s].iloc[-1]), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=9)
ax.set_ylim(0, None)
ax.set_ylabel("area (million ha)")
ax.set_title("Rice area, West Bengal, by season")
ax.legend(frameon=False)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.savefig(FIG_DIR / "06_west_bengal_rice.png", dpi=150, bbox_inches="tight")
```

---

## 7. Completeness, and when it matters

A state total is only as whole as its groups. This cell computes the same series twice,
once from every row and once from rows where every member district reported, and plots
both. Gujarat rice is chosen because its groups are often incomplete; try your own state
and crop.

```python
def state_series(state, crop, indicator="area", complete_only=False):
    sel = stats[(stats["state"] == state) & (stats["crop"] == crop)
                & (stats["indicator"] == indicator)]
    if complete_only:
        sel = sel[sel["complete"]]
    return sel.groupby("year")["value"].sum()


STATE = "Gujarat"
all_rows = state_series(STATE, "Rice") / 1e6
complete_rows = state_series(STATE, "Rice", complete_only=True) / 1e6

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(all_rows.index, all_rows, color="black", lw=2, label="all rows")
ax.plot(complete_rows.index, complete_rows, color="#0072B2", lw=2, label="complete rows only")
ax.set_ylim(0, None)
ax.set_ylabel("area (million ha)")
ax.set_title(f"Rice area, {STATE}: the cost of requiring completeness")
ax.legend(frameon=False)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.savefig(FIG_DIR / "07_completeness.png", dpi=150, bbox_inches="tight")

share = (stats[(stats["state"] == STATE) & (stats["crop"] == "Rice")]
             .groupby("year")["complete"].mean())
print("share of Gujarat rice rows that are complete, by year:")
print(share.round(2).to_string())
```

The gap between the lines is area that sits in groups with at least one silent district.
Neither line is "right": the black one includes partial sums, the blue one throws away
whole groups for one missing member. What you should do depends on the question. A
middle path is to flag by how many districts are missing (count the ids in
`missing_unit_ids`) rather than filter on `complete`.
Whatever you choose, say so when you report the result.

---

## 8. One district's history

To find the stable group that holds a district, search the district names and follow
the remap from district id to group id.

```python
with open(PRODUCTS / "remap.json") as fh:
    group_of_unit = json.load(fh)               # district id -> stable group id


def find(name):
    hits = latest[latest["ADM2_NAME"].str.contains(name, case=False)]
    return (hits[["ADM2_NAME", "ADM1_NAME"]]
                .assign(stable_id=hits.index.map(group_of_unit))
                .assign(group=lambda d: d["stable_id"].map(label)))


find("Amritsar")
```

Amritsar lost Tarn Taran in a 2006 split, so its stable group holds both. Plot the
group's wheat area, and mark any year where the sum is incomplete. For this group there
are none, which the printed table confirms, so the plot shows a plain line. The dip in
1999 is in the Ministry's table for Amritsar, in both area and production, at a time when
the group had one member and nothing changed on the map. Section 11 is about points like
that.

```python
GROUP = find("Amritsar")["stable_id"].iloc[0]

g = stats[(stats["stable_id"] == GROUP) & (stats["crop"] == "Wheat")
          & (stats["indicator"] == "area")]
n_ids = lambda s: s.fillna("").str.split(",").map(lambda ids: len([i for i in ids if i])).max()
g = g.groupby("year").agg(value=("value", "sum"), complete=("complete", "all"),
                          n_reporting=("constituent_ids", n_ids),
                          n_missing=("missing_unit_ids", n_ids))

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(g.index, g["value"] / 1e3, color="black", lw=2)
bad = g[~g["complete"]]
ax.scatter(bad.index, bad["value"] / 1e3, color="#D55E00", zorder=3, label="incomplete")
ax.set_ylim(0, None)
ax.set_ylabel("area (thousand ha)")
ax.set_title(f"Wheat area, stable group {label(GROUP)}")
if len(bad):
    ax.legend(frameon=False)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.savefig(FIG_DIR / "08_one_group.png", dpi=150, bbox_inches="tight")

g.tail(6)
```

---

## 9. What stabilizing actually does

This is the picture that justifies the dataset. `04_crop_stats_with_ids.csv` holds the
statistics as the Ministry reports them, one row per district, before any aggregation.
Plot the district called Amritsar from that file against the stable group from section 8.

Two joins are needed, and both differ from what you might guess. The district file's
`Crop` column holds the CPCv2 code, not the name; the name is in `Source crop`. And the
districts that reported into a group over the years are the union of its
`constituent_ids`, not the present-day members from the boundary file, because a district
that no longer exists (pre-split Amritsar) has its own id in the district file.

```python
district = pd.read_csv(DISTRICT_STATS, low_memory=False,
                       usecols=["Admin 2", "ADM2_ID", "Year", "Season", "Crop",
                                "Area Planted: ha", "Quantity Produced: MT"])

code = stats.loc[stats["crop"] == "Wheat", "crop_code"].iloc[0]
ever_reported = {u for ids in stats.loc[stats["stable_id"] == GROUP, "constituent_ids"]
                 for u in ids.split(",")}

raw = district[district["ADM2_ID"].isin(ever_reported) & (district["Crop"] == code)
               & district["Year"].between(stats["year"].min(), stats["year"].max())]
raw = raw.groupby(["Year", "Admin 2"])["Area Planted: ha"].sum().unstack() / 1e3
print(raw.loc[2004:2009].round(0).to_string())

fig, ax = plt.subplots(figsize=(8, 4))
for i, col in enumerate(raw.columns):
    ax.plot(raw.index, raw[col], lw=1.5, color=["#D55E00", "#0072B2", "#009E73"][i % 3],
            label=f"{col} (as reported)")
ax.plot(g.index, g["value"] / 1e3, color="black", lw=2.5, label="stable group")
ax.set_ylim(0, None)
ax.set_ylabel("area (thousand ha)")
ax.set_title("Wheat area: reported districts versus the stable group")
ax.legend(frameon=False)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.savefig(FIG_DIR / "09_naive_vs_stable.png", dpi=150, bbox_inches="tight")
```

The reported Amritsar series halves when Tarn Taran begins reporting separately. The
stable group's series does not, because it is summing the same land before and after. A
regression on the reported series would find a break at the split that no farmer
experienced.

---

## 10. Yield is its own measurement

It is tempting to compute yield as production divided by area. In this file that is
only correct when every district in the group reported both. The published yield row is
computed from the districts that reported both, so it can rest on less land than the area
row. The wide file makes the comparison easy.

```python
wide = pd.read_csv(PRODUCTS / "crop_stats_stabilized_wide.csv", low_memory=False)

wide["ratio"] = wide["production_mt"] / wide["area_ha"]
rel = ((wide["yield_mt_ha"] - wide["ratio"]).abs() / wide["yield_mt_ha"])

print(f"rows with a yield: {wide['yield_mt_ha'].notna().sum():,}")
print(f"of which ratio and published yield differ by more than 1%: "
      f"{(rel > 0.01).sum():,}")
print(f"among rows flagged complete_all, differing by more than 1%: "
      f"{((rel > 0.01) & wide['complete_all'].astype(bool)).sum():,}")
```

The handful of `complete_all` rows where the two still differ have something in common:
their area row's `constituent_ids` include a newly created district that filed its first
return a year before the lineage counts it as a member. The area sum includes it, the
completeness check does not know about it, and the yield is computed from the districts
that reported both.

Use `yield_mt_ha` as published. If you need a yield for a larger region, compute it
from the region's own production and area sums, restricted to rows where both exist,
and say that you did.

The wide file is also the quicker route to a table with the three quantities side by
side. The national rice series from section 5, for example:

```python
(wide[wide["crop"] == "Rice"]
     .groupby("year")[["area_ha", "production_mt"]].sum()
     .assign(yield_mt_ha=lambda d: d["production_mt"] / d["area_ha"])
     .round(2).tail(5))
```

---

## 11. Look at a series before you trust it

Two cells in the source are known to be wrong and are published unchanged, because the
project reproduces the Ministry's tables rather than correcting them (`RUNNING.md`,
section 6). Both are easy to see once plotted, and plotting every series you use before
analysing it is the habit this section is meant to leave you with.

```python
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

od = state_by_season("Odisha", "Rice") / 1e6
for s in SEASONS:
    if od[s].notna().any():
        axes[0].plot(od.index, od[s], color=SEASON_COLOR[s], lw=2, label=s)
axes[0].set_title("Rice area, Odisha: one Summer value is wrong")
axes[0].legend(frameon=False)

mp = (stats[(stats["state"] == "Madhya Pradesh") & (stats["indicator"] == "area")]
          .groupby(["year", "season"])["value"].sum().unstack("season")
          .reindex(columns=SEASONS) / 1e6)
axes[1].stackplot(mp.index, [mp[s].fillna(0) for s in SEASONS], labels=SEASONS,
                  colors=[SEASON_COLOR[s] for s in SEASONS], edgecolor="white", linewidth=0.5)
axes[1].set_title("All crops, Madhya Pradesh: one year filed as Whole Year")
axes[1].legend(frameon=False, fontsize=8)

for ax in axes:
    ax.set_ylim(0, None)
    ax.set_ylabel("area (million ha)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
fig.savefig(FIG_DIR / "11_known_defects.png", dpi=150, bbox_inches="tight")
```

Odisha's Summer rice area spikes for one harvest year. In Madhya Pradesh every crop of
agricultural year 2009-10 moves into `Whole Year`, so a Kharif-only or Rabi-only series
for that state has a hole there. The total runs on: the crops the state otherwise files
only as Rabi, wheat among them, are dated at their harvest year, 2010, and the rest at
2009. Both defects are flagged in `notes` (`suspected_defect:odisha_2013_summer_rice_area`
and `suspected_defect:mp_2009_whole_year_filing`).

The Odisha panel shows a third thing that is easy to miss. For three harvest years all of
the state's rice is filed as `Kharif`, and the Autumn, Winter and Summer series stop. The
all-season total runs through those years without a step. A Winter rice series for Odisha
therefore has a three-year hole that is a change of label, not of planting, and a
Kharif rice series has a three-year block that is not Kharif in the sense used elsewhere.
This is the same kind of defect as the Madhya Pradesh year, and the same lesson: sum the
seasons for a total, and look at every single-season series before you use it.

---

## 12. Things that go wrong

Each of these has caught someone. Details and numbers are in `RUNNING.md` section 6.

- **Filtering on one season and calling it the crop.** Districts that report annually
  land in `Whole Year`. Sum all seasons for a total; use one season only where you have
  checked that nobody reports annually for that crop and region.
- **Treating `year` as the agricultural year.** It is the harvest year. Rabi and Summer,
  and `Whole Year` rows marked `whole_year_dated_as_rabi`, sit one year later than the
  agricultural year they belong to.
- **Pooling the partial years with the release.** The deposit's
  `supplementary/crop_stats_partial_years.csv` holds 1997, 2023 and 2024 as reported, by
  district id and not stabilized, and each of those years lacks whole seasons (its `notes`
  says which). Do not append it to the stabilized files.
- **Ignoring `complete`.** A dip can be a silent district. Section 7.
- **Dividing production by area and calling it yield.** Section 10.
- **Comparing rice production with FAOSTAT.** This file is milled rice; FAOSTAT reports
  paddy. Area agrees, production sits about a third lower.
- **Looking for chickpea (Gram).** It is not in the release: the historical source does not
  carry it, and the two workbook years were left out (`REFERENCE.md`, "Changes to the data").
- **Reading a grey polygon as zero.** Missing is not zero. Delhi, Jharkhand and Jammu
  and Kashmir all have multi-year gaps.
- **Running `jupytext --sync`.** It can overwrite a source file with a stale notebook.
  Use `jupytext --to ipynb`, as below.

---

## 13. Running this file as a notebook

The Python blocks above are notebook cells. To open them in Jupyter:

```text
conda activate stablebound-india
jupytext --to ipynb docs/GETTING_STARTED.md        # writes docs/GETTING_STARTED.ipynb
jupyter lab docs/GETTING_STARTED.ipynb
```

To execute everything headless and keep the figures inline:

```text
MPLBACKEND=Agg jupyter nbconvert --to notebook --execute \
    docs/GETTING_STARTED.ipynb --output-dir out/executed
```

The `.ipynb` is gitignored. This Markdown file is the source; edit it, not the notebook.
The PNG figures are written to `out/figures/getting_started/` either way.
