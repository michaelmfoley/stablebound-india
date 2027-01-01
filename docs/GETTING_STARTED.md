# Getting started with the data: a worked introduction

This is the companion to [`RUNNING_PIPELINE.md`](https://github.com/michaelmfoley/stablebound-india/blob/main/docs/RUNNING_PIPELINE.md), in the code repository. That document explains what the dataset is and how to build it. This one assumes the data already exists on your disk and shows how to load the data, run it, plot it, and build the statistical time series.

Every code block below is a cell in a notebook. They run in order and each one builds on the ones before it, so read from the top the first time. The whole file is also a notebook. See the last section for how to open it in Jupyter or execute it right away.

The code uses only `pandas`, `matplotlib` and, for the two maps, `geopandas`. All three are in the `stablebound-india` environment.

---

## 1. Before you start

You need the finished statistics on disk. There are two ways to have them:

- You cloned this repository and ran `make all` (see `RUNNING_PIPELINE.md`, section 3). The files are then under `out/`.
- You downloaded the Zenodo deposit and did not run anything. The files are then under `products/` and `intermediates/` in the deposit.

Some files, such as GAUL, GADM, and ICRISAT, are not redistributed with the Zenodo deposit. This walkthrough doesn't need any of them, but users should look in REFERENCE.md for details these files and their respective repositories.

If you are currently in the data repository, the first cell finds the root by walking up from the current directory. If not, edit the `DEPOSIT` line.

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

The one file to know is `crop_stats_stabilized.csv`. One row is one measurement, identified by where (`stable_id`), when (`year`, `season`), what (`crop`) and which quantity (`indicator`). Think of it as a ledger rather than a spreadsheet. Every question you ask is filtered on the ledger followed by a sum over crops, seasons, years, etc.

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

`REFERENCE.md` section 2 has the full column table. Three things matter for everything below.

**`stable_id` is a stable group, not a district.** Districts split, merge and get renamed over the record. A stable group is the union of every district that interacts through such a change, so its outline is the same in every year. A stable group is usually one district, but the largest stable groups may contain a dozen. Many groups keep the id of one of their member districts, which is why a `stable_id` looks like a district id.

**`year` is the harvest year.** India's agricultural year runs July to June and is written "2012-13". Kharif, Autumn and Winter crops are harvested in the first calendar year of that pair, Rabi and Summer crops in the second. So agricultural year 2012-13 contributes
Kharif rice to `year == 2012` and Rabi wheat to `year == 2013`. `Whole Year` rows sit at the first year, except where a state files the crop by season almost only as Rabi or Summer. Those state-crop combinations sit at the second year, like Rabi, and carry `whole_year_dated_as_rabi` in `notes`. If you compare against a source that keys on the agricultural year, shift by season and that code, not by a constant.

**`complete` tells you whether the sum for a stable group is whole.** Imagine a stable group with six districts, but only four of them reported statistics in a given year. The IDs of the four that reported are given in `constituent_ids`, the two silent ones in `missing_unit_ids`, and `complete == False` for that year. Computing the sum over the four districts will look like a decline compared to other years where all districts reported. Section 7 shows how much this matters in practice. The `notes` column is empty on almost every row, but codes that are reported in that column can be found in the README "Data notes" section.

---

## 4. One crop in one year

Let's say the first question you wish to ask is "Where was rice produced in 2015, and how much was produced there?" The following code selects that data from the statistics ledger and sums across seasons to obtain that value.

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

The IDs are simply numbers, so labeling a group requires looking up the names of the districts inside it. Two files give you that: the boundary file lists each group's member districts (`source_ids`), and the administrative snapshots list every district's name and state in every year.

```python
import json

snap = pd.read_csv(SNAPSHOTS)                       # one row per district per year
latest = (snap.sort_values("YEAR")                  # each district's most recent name and state
              .drop_duplicates("ADM2_ID", keep="last")
              .set_index("ADM2_ID"))

#Grab the members for each stable group using the 1998 base year 
with open(BOUNDARIES / "stable_1998.geojson") as fh:
    groups = pd.DataFrame([f["properties"] for f in json.load(fh)["features"]])
groups = groups[groups["stable_id"].str.startswith("IN.")]   # drop the one unmatched polygon
members = groups.set_index("stable_id")["source_ids"].str.split(",")

#Produce the labels for each of the stable groups
def label(stable_id, n=2):
    """'Amritsar, Tarn Taran' for a two-district group; '+k' when there are more."""
    names = [latest["ADM2_NAME"].get(u, u) for u in members[stable_id]]
    extra = f" +{len(names) - n}" if len(names) > n else ""
    return ", ".join(names[:n]) + extra

#This gives the districts in the stable groups you examined for rice production
top = by_group.head(15)
top.index = [label(i) for i in top.index]
top / 1e6
```

```python
#Make a bar chart of rice production from the 15 largest stable groups in the year 2015
fig, ax = plt.subplots(figsize=(7, 5))
ax.barh(top.index[::-1], top.values[::-1] / 1e6, color="#0072B2")
ax.set_xlabel("production (million t)")
ax.set_title(f"{CROP} production, harvest year {YEAR}: fifteen largest stable groups")
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.savefig(FIG_DIR / "04_top_groups.png", dpi=150, bbox_inches="tight")
```

Now we can put the same numbers onto a map. `stable_1998.geojson` is the boundary that matches the statistics file shipped with the deposit, with one polygon per stable group. Merge the values onto it and plot.

The first three lines are a workaround for a PROJ configuration problem on some conda installs, described in `RUNNING_PIPELINE.md` section 9. They have to run before `geopandas` is imported. If you are working from the deposit alone, delete them.

```python
#################################################
#Delete these if just working from the deposit alone
import sys
sys.path.insert(0, str(REPO / "pipeline"))
from _paths import ensure_proj; ensure_proj()
#################################################

import geopandas as gpd

#Read in the boundary file and the 2015 rice production statistics computed above
gdf = gpd.read_file(BOUNDARIES / "stable_1998.geojson")
gdf = gdf.merge(by_group.rename("production_mt"), left_on="stable_id",
                right_index=True, how="left")

#Make a map with rice production labeled blue
fig, ax = plt.subplots(figsize=(7, 7))
gdf.plot(column="production_mt", cmap="Blues", ax=ax, legend=True,
         legend_kwds={"label": "production (t)", "shrink": 0.5},
         missing_kwds={"color": "#e6e6e6", "label": "no rice reported"},
         edgecolor="white", linewidth=0.2)
ax.set_axis_off()
ax.set_title(f"{CROP} production, harvest year {YEAR}")

#Save the map
fig.savefig(FIG_DIR / "04_map.png", dpi=150, bbox_inches="tight")
```

Gray polygons are groups with no rice row that year, which could reflect either missing data or no production. `REFERENCE.md` section 4 lists the known gaps.

---

## 5. A national series by season

Now we will sum every group across a whole season or year to produce the national figure. Keep `season` in the grouping to see the seasonal sums and how the annual total is made up.

```python
SEASONS = ["Kharif", "Winter", "Autumn", "Rabi", "Summer", "Whole Year"]
SEASON_COLOR = {"Kharif": "#D55E00", "Winter": "#56B4E9", "Autumn": "#B07C2A",
                "Rabi": "#009E73", "Summer": "#E69F00", "Whole Year": "#7570B3"}

area = stats[(stats["crop"] == CROP) & (stats["indicator"] == "area")]
national = (area.groupby(["year", "season"])["value"].sum()
                .unstack("season").reindex(columns=SEASONS).fillna(0) / 1e6)
national.round(2).head(8)
```

Three things are worth knowing before any plot.

1. The table starts at 1998: the source's 1997 has no Rabi or Summer rows (those harvests belong to agricultural year 1996-97, which the source does not cover), so 1997 is not in the release.
2. The constants live in `pipeline/_window.py` (`RELEASE_START`, `BASE_YEAR`).
3. `Whole Year` is not a season. It is what a district files when it reports an annual total with no seasonal split. The districts
   that do this vary from year to year.

Summing all six seasonal columns across a single harvest year gives a consistent annual total, but a single season sum is only comparable to other years if there is limited `Whole Year` reporting for that crop and stable group.

```python
#Make a plot of the seasonal sums for rice in India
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

## 6. A state series by season

A stable group is built from districts, and a district's state can change. For example, Bihar's southern districts became Jharkhand in 2000, and Andhra Pradesh's northern districts became Telangana in 2014. The statistics file does not come with a state column natively because adding one requires a decision about districts that have changed states. Two possibilities exist for handling this challenge.

1. We can assign each stable group to the state its districts are in **today**, which gives every state a series with a fixed outline. However, there is then a "Telangana" series that runs back to 1998 despite Telangana being created in 2014.
2. We can assign each stable group to its state **in each year**, which follows the political map. However, there is then a step in Bihar's series in 2000 that has nothing to do with farming.

The first rule is in the spirit of this dataset and is the one used here. The second is a one-line change, though, and we show how to implement it afterwards.

The first rule is only well defined if no stable group straddles two present-day states. The cell checks that rather than assuming it.

```python
#Check the states for each unit
member_state = (groups.assign(unit_id=members.values)
                      .explode("unit_id")
                      .assign(state=lambda d: d["unit_id"].map(latest["ADM1_NAME"])))

per_group = member_state.groupby("stable_id")["state"].nunique()

#Check if any stable group is present in more than one state
assert (per_group <= 1).all(), "a stable group spans two present-day states"

state_of = (member_state.dropna(subset=["state"])
                        .drop_duplicates("stable_id")
                        .set_index("stable_id")["state"])
stats["state"] = stats["stable_id"].map(state_of)

print(stats["state"].isna().sum(), "rows could not be assigned a state")
print(stats["state"].nunique(), "states and union territories")
```

Now see exactly which groups the rule reassigns, and for which years. The cell looks up each group's constituent districts in the snapshot for that year and compares the state there with the present-day state. Some renames appear too, because the snapshot uses the name of the day.

```python
#Drop any duplicate assignments and grab the constituent districts
cells = stats.drop_duplicates(["stable_id", "year"])[["stable_id", "year", "constituent_ids"]]
cells = cells.assign(unit_id=cells["constituent_ids"].str.split(",")).explode("unit_id")

year_state = (cells.merge(snap[["YEAR", "ADM2_ID", "ADM1_NAME"]],
                          left_on=["year", "unit_id"], right_on=["YEAR", "ADM2_ID"])
                   .rename(columns={"ADM1_NAME": "state_that_year"}))
assert (year_state.groupby(["stable_id", "year"])["state_that_year"].nunique() <= 1).all()

year_state = year_state.drop_duplicates(["stable_id", "year"])
year_state["state_today"] = year_state["stable_id"].map(state_of)

#Find any constituent districts that have changed state
changed = year_state[year_state["state_that_year"] != year_state["state_today"]]
(changed.groupby(["state_today", "state_that_year"])["year"]
        .agg(first="min", last="max", group_years="count"))
```

If you would rather follow the political map in each year (option 2), replace `state_of` with a lookup on `(stable_id, year)` built from `year_state`, and merge on both columns.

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

West Bengal is a good first example because its rice is not a Kharif crop in the Ministry's classification: it is reported as Autumn, Winter and Summer, the local aus, aman and boro seasons. A "Kharif rice" series for this state would be empty.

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

A state total is only as whole as its groups. This cell computes the same series twice, once from every row and once from rows where every member district reported. It then plots both to visualize the difference. Gujarat rice is chosen because its groups are often incomplete. Switch out Gujarat and rice for any crop you wish to test.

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

The gap between the lines is area that sits in groups with at least one silent district. Neither line is "right": the black one includes partial sums, the blue one throws away whole groups for one missing member. What you should do depends on the question. A middle path is to flag by how many districts are missing (count the ids in `missing_unit_ids`) rather than filter on `complete`.

---

## 8. One district's history

To find the stable group that holds a district, search the district names and follow the remap from district id to group id.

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

Amritsar lost Tarn Taran in a 2006 split, so its stable group holds both Amritsar and Tarn Taran. You can plot the stable group's wheat area and mark any year where the sum is incomplete. For this stable group there are no incomplete years, which the printed table confirms, so the plot shows a plain line. The dip in 1999 is in the Ministry's table for Amritsar, in both area and production.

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

This is the picture that justifies the dataset. `04_crop_stats_with_ids.csv` holds the statistics as the Ministry reports them, one row per district, before any aggregation. Plot the district called Amritsar from that file against the stable group from section 8.

The district file's `Crop` column holds the CPCv2 code, so you can filter on the `crop_code`. The districts that reported into a stable group over the years are the union of its `constituent_ids`, not just the present-day members from the boundary file, as the old districts (pre-split Amritsar) no longer exist.

```python
#Select the columns we care about reading
district = pd.read_csv(DISTRICT_STATS, low_memory=False,
                       usecols=["Admin 2", "ADM2_ID", "Year", "Season", "Crop",
                                "Area Planted: ha", "Quantity Produced: MT"])

code = stats.loc[stats["crop"] == "Wheat", "crop_code"].iloc[0]

#Get the IDs for any unit that ever reported in this stable group
ever_reported = {u for ids in stats.loc[stats["stable_id"] == GROUP, "constituent_ids"]
                 for u in ids.split(",")}

raw = district[district["ADM2_ID"].isin(ever_reported) & (district["Crop"] == code)
               & district["Year"].between(stats["year"].min(), stats["year"].max())]
raw = raw.groupby(["Year", "Admin 2"])["Area Planted: ha"].sum().unstack() / 1e3
print(raw.loc[2004:2009].round(0).to_string())

#Plot out the time series for the stable group statistics versus a "name-matched" series that just plots out Amritsar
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

The reported Amritsar series halves when Tarn Taran begins reporting separately. The stable group's series does not, because it is summing the same land before and after. Figure 1 in the paper shows the same effect for Amritsar's Kharif rice.

---

## 10. Yield as its own measurement

It is tempting to compute yield as production divided by area. When working with stable groups, that is only correct when every district in the group reported both area and production. The published yield row is computed from the districts that reported both area and production, so it might potentially rest on less land than the aggregated area row alone. The wide file version makes this comparison easier.

```python
wide = pd.read_csv(PRODUCTS / "crop_stats_stabilized_wide.csv", low_memory=False)

wide["ratio"] = wide["production_mt"] / wide["area_ha"]
rel = ((wide["yield_mt_ha"] - wide["ratio"]).abs() / wide["yield_mt_ha"])


#Find the rows where the published and computed yields differ, and how many rows are computed from complete data
print(f"rows with a yield: {wide['yield_mt_ha'].notna().sum():,}")
print(f"of which ratio and published yield differ by more than 1%: "
      f"{(rel > 0.01).sum():,}")
print(f"among rows flagged complete_all, differing by more than 1%: "
      f"{((rel > 0.01) & wide['complete_all'].astype(bool)).sum():,}")
```

The handful of `complete_all` rows where the two still differ have something in common: their area row's `constituent_ids` include a newly created district that filed its first set of statistics a year before our lineage officially counts it as a member. The area sum therefore includes the area statistics, but the completeness check does not know about the new districts yet. The yield is therefore computed only from the districts that reported both, but it differs from production/area even though the row is marked complete.

Use `yield_mt_ha` as published. If you need a yield for a larger region, compute it from the region's own production and area sums, restricted to rows where both exist.

The wide file is also the quicker route to a table with the three quantities side by side. The national rice series from section 5, for example:

```python
(wide[wide["crop"] == "Rice"]
     .groupby("year")[["area_ha", "production_mt"]].sum()
     .assign(yield_mt_ha=lambda d: d["production_mt"] / d["area_ha"])
     .round(2).tail(5))
```

---

## 11. Series validation

The source carries eight values or tables that we mark as suspected defects. We flag them but published them unchanged, because this work aims to reproduce the Ministry's tables rather than correct them (`REFERENCE.md`, section 4). Here we plot two of them. Both suspected defects are easy to see once plotted, and we recommend plotting each time series to check for other suspicious values.

```python
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

#Check rice in Odisha to reveal the suspected defect
od = state_by_season("Odisha", "Rice") / 1e6
for s in SEASONS:
    if od[s].notna().any():
        axes[0].plot(od.index, od[s], color=SEASON_COLOR[s], lw=2, label=s)
axes[0].set_title("Rice area, Odisha: one Summer value is wrong")
axes[0].legend(frameon=False)

#Check Madhya Pradesh for the suspected defect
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

Odisha's Summer rice area spikes for one harvest year. In Madhya Pradesh almost all crops of agricultural year 2009-10 moves into `Whole Year`, so a Kharif-only or Rabi-only series for that state has a hole there. The total runs on: the crops the state otherwise files only as Rabi, wheat among them, are dated at their harvest year, 2010, and the rest at 2009. Both defects are flagged in `notes` (`suspected_defect:odisha_2013_summer_rice_area` and `suspected_defect:mp_2009_whole_year_filing`).

The Odisha panel shows a third thing that is easy to miss: Odisha rarely uses the Kharif label. It files its rice as Autumn, Winter and Summer, and from 2005 on it files almost none of its monsoon crops as Kharif either, apart from 0.5 million ha in 2019 of mostly cotton and piegon pea. The other exception is harvest years 2001–2003, when all of the state's Autumn and Winter rice is filed as Kharif. The Autumn and Winter series stop for those three years, and a Kharif series appears for those three years only. The all-season total runs through without a step. So a Winter rice series for Odisha has a three-year hole, and a Kharif rice series is empty in every other year. Anyone who compares Kharif figures with another source will find Odisha missing in most years. This is the same kind of defect as the Madhya Pradesh year. We recommend looking at any single-season series before you use it.

---

## 12. Recommendations

Each of these is a potential pitfall when using the data. Details and numbers are in `REFERENCE.md` section 4.

- **Checking the other seasons when filtering on only one.** Districts that report annually land in `Whole Year`. Sum all seasons for a total, and check the data for the region to ensure missing data is not hiding in `Whole Year` before considering the seasonal data to be complete.
- **Remember `year` is not the agricultural year.** It is the harvest year. Rabi and Summer, and `Whole Year` rows marked `whole_year_dated_as_rabi`, sit one year later than the agricultural year they belong to.
- **Leave out the partial harvest years of 1997, 2023, and 2024 in the deposit unless needed.** The deposit's `supplementary/crop_stats_partial_years.csv` holds 1997, 2023 and 2024 as reported, by district id and not stabilized, and each of those years lacks whole seasons (its `notes` says which). We recommend not appending them to the stabilized files, but they are provided for record keeping purposes.
- **Always check `complete`.** A dip can be a silent district. Section 7.
- **When working with yield, use `yield_mt_ha` as published or compute it only from rows that have both production and area.** Section 10.
- **Check unit conversions when comparing with FAOSTAT or other data products.** Our file presents milled rice, while FAOSTAT reports paddy. Area agrees (up until AY 2019-2020) while production sits about a third lower because of this.
- **Reading a gray polygon as missing, not zero.** Several states and districts have multi-year gaps (such as Delhi, Jharkhand and Jammu and Kashmir)
- **Use `jupytext --to ipynb` instead of `jupytext --sync`.** The latter can overwrite a source file with a stale notebook.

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

The `.ipynb` is gitignored. This Markdown file is the source; edit it, not the notebook. The PNG figures are written to `out/figures/getting_started/` either way.
