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
# # Case audit — the hand-picked suspicious cases, investigated one by one
#
# The cases were picked by hand from the interactive viewer: the (crop, state, year)
# combinations that looked wrong. This notebook investigates each of them the same
# way and ends with one verdict per case. It changes nothing: no product value is
# edited, no pipeline stage is touched. It is the evidence behind whatever flags are
# later attached to the released record.
#
# **How to read it.** Section 2 is the list of cases with the verdicts written in.
# Section 5 runs the same six steps for every case and shows the evidence: the raw
# series first, then where the anomaly sits, then a set of named checks, then the
# source table, and finally the stored verdict beside the fresh numbers. Section 6
# is the summary table.
#
# **How to add a case.** Add one entry to `CASES` in section 2 and re-run. Leave
# `verdict` empty until the evidence has been looked at.
#
# **How to run it.** `make notebooks` executes it headless like every other notebook
# and writes `out/executed/case_audit.ipynb`; the self-contained report is then
#
#     python -m nbconvert --to html --embed-images out/executed/case_audit.ipynb \
#         --output-dir out/case_audit --output report.html
#
# Raw Ministry HTML tables are read only when `STABLEBOUND_AUDIT_RAW=1` is set,
# because each family file is 16-42 MB; without it the source check stops at the
# stage-01 parse, which is the same numbers after one deterministic step.

# %% [markdown]
# ## 1. Setup

# %%
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, Markdown, display

try:
    _START = Path(__file__).resolve().parent
except NameError:                                  # notebook: no __file__
    _START = Path.cwd().resolve()
REPO = next(p for p in (_START, *_START.parents)
            if (p / "pipeline" / "_paths.py").exists())
sys.path.insert(0, str(REPO / "pipeline"))
sys.path.insert(0, str(REPO / "analysis"))

from _paths import resolve_root, require  # noqa: E402
import national_cross_validation as X  # noqa: E402

OUT = REPO / "out" / "case_audit"
FIG_DIR = OUT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
READ_RAW = os.environ.get("STABLEBOUND_AUDIT_RAW") == "1"

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)
pd.set_option("display.float_format", lambda v: f"{v:,.3f}" if abs(v) < 10 else f"{v:,.1f}")
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 130, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})

#: Harvest-year offset of each season from the agricultural start year.
OFFSET = {"Kharif": 0, "Autumn": 0, "Winter": 0, "Whole Year": 0, "Rabi": 1, "Summer": 1}
#: The case's `quantity` -> the column of the state-series table.
QCOL = {"area": "area", "production": "prod", "yield": "yield"}
SEASONS = ["Kharif", "Winter", "Autumn", "Rabi", "Summer", "Whole Year"]
SEASON_COLOR = {"Kharif": "#D55E00", "Winter": "#56B4E9", "Autumn": "#B07C2A",
                "Rabi": "#009E73", "Summer": "#E69F00", "Whole Year": "#7570B3"}
print("repo:", REPO)
print("raw HTML reads:", "ON" if READ_RAW else "off (set STABLEBOUND_AUDIT_RAW=1)")

# %% [markdown]
# ## 2. The cases
#
# One entry per observation. `kind` says what was seen and therefore which test
# reproduces it: `value` (a level looks wrong), `coverage` (rows are missing),
# `uniform` (yields identical across districts), `seasons` (everything filed under
# one season), `highs` (isolated districts with extreme yields), `bystate` (levels
# differ by state). `quantity` is what the viewer was showing. `district` narrows a
# case to one reporting unit. `years` are harvest years as on the viewer's slider;
# an empty list means "scan all years".
#
# `verdict`, `confidence` and `note` are written by hand after the evidence below
# has been read. They are shown again beside the evidence on every re-run.

# %%
CASES = [
    dict(id="C01", crop="Rice", state="Madhya Pradesh", years=[2014], kind="seasons",
         quantity="area", season="Whole Year",
         observation="rice grouped entirely in Whole Year in 2014",
         cls='not reproduced',
         verdict='In the product MP rice is 100% Kharif in every year 2011-17. The only rice state-years filed entirely as Whole Year are Gujarat, Tamil Nadu and Mizoram 1997, MP 2009 and Mizoram 2005. Nothing to flag.',
         confidence=90, note='Please re-find in the viewer; was the slider on 2009?'),
    dict(id="C02", crop="Banana", state="Andhra Pradesh", years=[], kind="seasons",
         quantity="area", season="Whole Year",
         observation="mostly Whole Year, small; likely little effort in collection",
         cls='fine / source value error',
         verdict='Two separate things. (1) Filing: AP banana is Whole Year in every year, the normal convention for a perennial; fine. (2) Level: harvest 2017 production is x2.6 its neighbours, with district yields of 77-166 t/ha (YSR Kadapa 1.57 M t on 9,479 ha); detector A already flags banana 2017 nationally. A source value error in one year.',
         confidence=80, note='Identical at stage 01.'),
    dict(id="C03", crop="Black pepper", state="Karnataka", years=[2009, 2012, 2013],
         kind="value", quantity="yield",
         observation="yields in 2012, 2013 (and 2009); the whole state looks like it",
         cls='source value error, contrived',
         verdict="Karnataka black pepper in 2008-09 and 2012-13 sits at 2.5-5 t/ha across districts with near-identical values (2009: CV 0.04 over 13 districts, all about 3.7) against 0.3-0.6 in every other year; production x1.8-3.3. Pepper does not yield 4 t/ha. The Ministry's table carries these numbers; no external reference exists for pepper.",
         confidence=85, note='Identical at stage 01.'),
    dict(id="C04a", crop="Cashewnut", state="Karnataka", years=[2022], kind="value",
         quantity="yield", observation="cashewnut yield in 2022",
         cls='source value error',
         verdict='Karnataka cashew ag 2022-23 (workbook) production is x3.9 its neighbours: Uttara Kannada 8.6 t/ha, Kodagu 9.2, Belagavi 8.0 against 1.3-1.4 in 2020-21 and a crop-wide median near 1. No external reference.',
         confidence=85, note='Identical in the workbook transform.'),
    dict(id="C04b", crop="Cashewnut", state="Andhra Pradesh", years=[2019], kind="uniform",
         quantity="yield", observation="they made it exactly 1 MT/ha",
         cls='contrived',
         verdict="All 10 AP cashew districts report production == area, yield exactly 1.00, in ag 2019-20 (CV 0). A state-assigned yield in the Ministry's table.",
         confidence=97, note='Identical at stage 01.'),
    dict(id="C05", crop="Castor seed", state=None, years=[], kind="highs",
         quantity="yield", observation="isolated high-yield districts",
         cls='source value error, small numbers',
         verdict='Two things. Haryana castor ag 2020-21: four groups at 6.8-8.0 t/ha (crop median 0.5) on about 1,500 ha in total, a state-assigned yield x14 on a small area. Nagaland 1999 and Tamil Nadu 2011 are 3-20 ha cells, small numbers. Neither moves a total.',
         confidence=80, note=''),
    dict(id="C06", crop="Coconut", state="Tamil Nadu", years=[2010, 2012], kind="coverage",
         quantity="area", observation="coconut in Tamil Nadu in 2010 and 2012",
         cls='missing at source',
         verdict="Tamil Nadu coconut has no rows for harvest 2010 and 2012 at any stage back to the parsed family table (ag 2010-11: 0 rows; ag 2009-10: 31). Not in dropped_whole_year, not unmatched, not a rename. A gap in the Ministry's table; UPAG does not carry coconut.",
         confidence=90, note='Raw HTML not read.'),
    dict(id="C07", crop="Coriander", state="Madhya Pradesh", years=[2014, 2020],
         kind="coverage", quantity="area", observation="coriander in MP in 2020 and 2014",
         cls='missing at source',
         verdict="MP coriander is absent at every stage for ag 2014-15 and from ag 2020-21 onward (48-50 rows in the adjacent years). Same pattern as MP garlic and onion (C09, C17b): the state's horticulture block stops at ag 2019-20 in the DES family tables, and the 2021-24 workbook carries no horticulture.",
         confidence=90, note='Raw HTML not read.'),
    dict(id="C08a", crop="Cotton(lint)", state="Gujarat", years=[2021], kind="value",
         quantity="production", observation="cotton lint in Gujarat 2021",
         cls='source value error, production /100',
         verdict="Gujarat cotton ag 2021-22 (workbook): every district reports yield 0.01 and 300-2,000 t on 50,000-335,000 ha; state 12,560 t against 1.2-1.7 M t either side. UPAG carries the same defect (73,881 against 7.2 M the year before; our figure is UPAG's times the 0.17 bale factor in both years). Not our unit conversion: ag 2022-23 is right.",
         confidence=92, note='Identical in the workbook transform.'),
    dict(id="C08b", crop="Cotton(lint)", state="Maharashtra", years=[1997], kind="value",
         quantity="yield", observation="cotton yield in Maharashtra 1997",
         cls='source value error, area /100; 1997 filing',
         verdict="Maharashtra cotton ag 1997-98: area 31,292 ha against 3.1-3.3 M ha every other year and ICRISAT's 3.10 M; production 298 k t matches ICRISAT (288 k). The area column is in hundreds of hectares. The whole state is filed as Whole Year that year, as are GJ, TN and Mizoram rice: the first DES year has its own conventions.",
         confidence=95, note='Identical at stage 01.'),
    dict(id="C09", crop="Garlic", state="Madhya Pradesh", years=[2014, 2020, 2021, 2022],
         kind="coverage", quantity="area", observation="garlic in MP in 2014, 2020+",
         cls='missing at source',
         verdict='MP garlic absent at every stage for ag 2014-15 and from ag 2020-21 onward. See C07.',
         confidence=90, note=''),
    dict(id="C10", crop="Ginger", state=None, years=[], kind="bystate", quantity="yield",
         observation="ginger yields throughout: you can almost pick out the states",
         cls='definition differs by state',
         verdict="State median ginger yields run from 1.2 (Chhattisgarh) and 1.3 (MP) to 13 (Karnataka) and 19 t/ha (Tamil Nadu); FAOSTAT's national figure is 2.9. The spread fits some states reporting fresh rhizome and others dry ginger (dry is about a fifth of fresh), but no Ministry note confirming that was found. Hypothesis. Ginger yields are not comparable across states either way.",
         confidence=70, note=''),
    dict(id="C11", crop="Gram", state=None, years=[], kind="coverage", quantity="area",
         observation="Gram: does it exist in the new portal?",
         cls='answered',
         verdict='Gram has no historical DES family, so the product carries it for 2021-22 only (from the workbook). UPAG carries Gram at district level with yield from ag 2013-14 to 2024-25 (980-1,129 rows per file, 23 states); ICRISAT has CHICKPEA to 2017 but the crosswalk has no Gram row. Extending Gram back to 2013 is a source choice (the unwired UPAG stage), not a gap in the source.',
         confidence=95, note=''),
    dict(id="C12", crop="Groundnut", state=None, years=[], kind="highs", quantity="yield",
         observation="was there a crazy high yield for groundnut somewhere?",
         cls='placeholder; cannot tell; known',
         verdict='Three separate things. (1) Thrissur (Kerala) ag 2022-23: 0.01 ha and 5.99 t, a placeholder yielding 599 t/ha; workbook, source-side (95%). (2) The Cuddalore group (TN) Rabi groundnut at 6.8-8.5 t/ha every year 2016-22: persistent, not a spike; ICRISAT and UPAG agree only because they are the same DES table. Implausibly high, but from internal evidence I cannot tell (55%). (3) NOTES already records AP ag2007 production x5.6, probably the case remembered.',
         confidence=55, note=''),
    dict(id="C13", crop="Horse-gram", state="Bihar", years=[2009, 2010, 2011, 2012, 2013, 2014],
         kind="uniform", quantity="yield",
         observation="very consistent yields in Bihar for a period of time",
         cls='contrived',
         verdict='Bihar horse-gram 2009-14: 18-23 districts report yields of 0.94-1.00 with 2-5 distinct values (CV 0.01-0.02); the small districts report area == production exactly. A state-assigned yield. Total area under 11,000 ha.',
         confidence=95, note='Identical at stage 01.'),
    dict(id="C14", crop="Jowar", state="Maharashtra", district="Kolhapur", years=[1997],
         kind="value", quantity="yield", observation="Kolhapur jowar in 1997",
         cls='source value error, one district',
         verdict="Kolhapur jowar Kharif ag 1997-98: 16,000 ha and 233,100 t (14.6 t/ha) against 2.1 t/ha the next year; production is about x10 too large. The state total's 1997 drop is the partial first year (no Rabi jowar), not this.",
         confidence=80, note='Identical at stage 01.'),
    dict(id="C15a", crop="Masoor", state="Madhya Pradesh", years=[2010], kind="value",
         quantity="area", observation="MP masoor in 2010",
         cls='known (FINDING 1)',
         verdict='MP has no masoor at harvest 2010 because Rabi 2009-10 was filed as Whole Year at harvest 2009; ICRISAT ag 2009 equals ours. Detector B flags it.',
         confidence=97, note=''),
    dict(id="C15b", crop="Masoor", state="Uttar Pradesh", years=[2005, 2006], kind="coverage",
         quantity="area", observation="UP masoor in 2005 and 2006",
         cls='missing at source',
         verdict='UP masoor has no rows for harvest 2005 and 2006 (ag 2004-05 and 2005-06) at any stage; 70 rows at ag 2006-07.',
         confidence=90, note='Raw HTML not read.'),
    dict(id="C16", crop="Moong(Green Gram)", state="Madhya Pradesh", district="Hoshangabad",
         years=[2022], kind="value", quantity="area", observation="Hoshangabad moong 2022",
         cls='missing at source',
         verdict="MP Summer moong for ag 2021-22 (harvest 2022) is absent: state moong falls from 0.9 M ha to 88,116 ha, and UPAG carries exactly that figure for the year with a recovery to 1.25 M ha in ag 2022-23. Hoshangabad's own Summer row is gone. The stage-02 de-duplication removed nothing. A gap in the Ministry's 2021-22 tables.",
         confidence=90, note=''),
    dict(id="C17a", crop="Onion", state="Gujarat", years=[2011], kind="coverage",
         quantity="area", observation="onion in Gujarat in 2011",
         cls='missing at source',
         verdict='Gujarat onion ag 2010-11 (harvest 2011) absent at every stage (20 rows the year before, 29 after).',
         confidence=90, note='Raw HTML not read.'),
    dict(id="C17b", crop="Onion", state="Madhya Pradesh", years=[2014, 2020, 2021, 2022],
         kind="coverage", quantity="area", observation="MP onion in 2014, 2020+",
         cls='missing at source',
         verdict='MP onion absent at every stage for ag 2014-15 and from ag 2020-21 onward. See C07.',
         confidence=90, note=''),
    dict(id="C18", crop="Ragi", state="Tamil Nadu", years=[], kind="value", quantity="yield",
         observation="ragi in Tamil Nadu (no year given)",
         cls='not reproduced',
         verdict="TN ragi yields are 1.5-3.3 t/ha with no state-wide anomaly in any year; the three most deviant years are within x0.67-1.22 of their neighbours. Nothing to flag; probably the viewer's fixed colour ramp.",
         confidence=85, note='Please re-find if it was a specific year.'),
    dict(id="C19", crop="Rapeseed &Mustard", state="Madhya Pradesh", years=[2010],
         kind="value", quantity="area", observation="rapeseed mustard in MP in 2010",
         cls='known (FINDING 1)',
         verdict='Same as C15a: MP mustard has no harvest-2010 rows because Rabi 2009-10 sits at harvest 2009 as Whole Year.',
         confidence=97, note=''),
    dict(id="C20", crop="Rice", state="Maharashtra", district="Kolhapur", years=[1997],
         kind="value", quantity="yield", observation="Kolhapur rice yield in 1997",
         cls='source value error, one district',
         verdict='Kolhapur rice Kharif ag 1997-98: 1,100 ha against 106,000 the next year while production (246,100 t) is normal; the area is in hundreds of hectares, giving 224 t/ha.',
         confidence=95, note='Identical at stage 01.'),
    dict(id="C21", crop="Small millets", state="Maharashtra", years=[2011], kind="value",
         quantity="area", observation="small millets Maharashtra 2011",
         cls='known (NOTES, spike_scan)',
         verdict="MH small millets harvest 2011 is 4.53 M ha against 59 k, all of it Rabi rows in the Rabi-jowar districts (Solapur 765 k ha, Ahmednagar 687 k). Tested whether the block is another crop's rows copied under the wrong name, as MP turmeric 2002 turns out to be: no MH crop-season-year matches it (areas are 1.2-6.8x Rabi jowar). Mechanism still unknown; source-side.",
         confidence=90, note='Identical at stage 01.'),
    dict(id="C22a", crop="Sugarcane", state="Karnataka", years=[2004], kind="coverage",
         quantity="area", observation="sugarcane in Karnataka in 2004",
         cls='missing at source',
         verdict='Karnataka sugarcane ag 2003-04 absent at every stage (25 rows before, 30 after).',
         confidence=90, note='Raw HTML not read.'),
    dict(id="C22b", crop="Sugarcane", state="Tamil Nadu", years=[1997], kind="value",
         quantity="yield", observation="sugarcane yields in Tamil Nadu 1997",
         cls='source value error, production x100',
         verdict="TN sugarcane ag 1997-98: 307 M t against ICRISAT's 3.07 M t for the same state-year, exactly x100, across 27 districts (yields 800-2,250 t/ha). Identical at stage 01, so the factor is in the Ministry's table, not our parse. This one cell sets the viewer's fixed colour maximum for sugarcane in every year.",
         confidence=97, note=''),
    dict(id="C23", crop="Sweet potato", state="Odisha", years=[2005, 2010, 2015],
         kind="coverage", quantity="area", observation="sweet potato Odisha 2005+",
         cls='missing at source',
         verdict='Odisha sweet potato absent for harvest 2005-2018 at every stage (30 rows at ag 2004-05, none at 2005-06). Detector D lists it.',
         confidence=90, note=''),
    dict(id="C24a", crop="Tapioca", state="Tamil Nadu", years=[2010, 2012], kind="coverage",
         quantity="area", observation="tapioca Tamil Nadu 2010, 2012",
         cls='missing at source',
         verdict='TN tapioca absent for harvest 2001, 2010 and 2012 at every stage.',
         confidence=90, note='Raw HTML not read.'),
    dict(id="C24b", crop="Tapioca", state="Karnataka", years=[2019, 2020, 2021],
         kind="uniform", quantity="yield", observation="Karnataka consistent yields 2019+",
         cls='contrived, small numbers',
         verdict='Karnataka tapioca 2019-21: 15-18 districts at 12.7-13.8 t/ha (CV 0.01-0.03), many with 1-4 ha and production exactly 13x area; state total 500-1,400 ha. A state-assigned yield; immaterial to any total.',
         confidence=92, note='Identical at stage 01.'),
    dict(id="C25a", crop="Turmeric", state="Madhya Pradesh", years=[2002], kind="value",
         quantity="area", observation="turmeric Madhya Pradesh 2002",
         cls='known, mechanism found: cotton rows copied',
         verdict="MP turmeric ag 2002-03 is 552 k ha against 382 ha the year before. 19 of its 20 district rows carry exactly the district's cotton area, and their production equals the cotton production before the bale conversion (cotton/turmeric = 0.17 in every matched district). The block is the cotton table copied under the turmeric label, with production still in bales. Source-side.",
         confidence=95, note='Identical at stage 01.'),
    dict(id="C25b", crop="Turmeric", state="Andhra Pradesh", years=[2019], kind="uniform",
         quantity="yield", observation="turmeric Andhra Pradesh 2019 (part of '2020+')",
         cls='contrived',
         verdict='All 11 AP turmeric districts report exactly 12.00 t/ha in ag 2019-20 (CV 0).',
         confidence=97, note='Identical at stage 01.'),
    dict(id="C25c", crop="Turmeric", state="Andhra Pradesh", years=[2020, 2021, 2022],
         kind="coverage", quantity="area", observation="turmeric Andhra Pradesh 2020+",
         cls='missing at source',
         verdict='AP turmeric absent from ag 2020-21 onward at every stage (11 rows at ag 2019-20).',
         confidence=90, note=''),
    dict(id="C26", crop="Wheat", state="Madhya Pradesh", years=[2009, 2010], kind="value",
         quantity="area", observation="wheat Madhya Pradesh 2009/2010",
         cls='known (FINDING 1 + addendum)',
         verdict='Harvest 2009 carries both Rabi 2008-09 and the Whole-Year-filed 2009-10 (Hoshangabad 219 k + 232 k ha); harvest 2010 has nothing. ICRISAT agrees with our ag-year totals exactly. Detector B flags it.',
         confidence=97, note=''),
    dict(id="F01", crop="Cashewnut", state="Tamil Nadu", district="Perambalur", years=[2008],
         kind="highs", quantity="yield",
         observation="found while writing GETTING_STARTED: product yield 9,801 t/ha",
         cls='source value error, split-related',
         verdict="Perambalur ag 2008-09 cashew: 1 ha and 9,801 t; its twin Ariyalur (split 2007) 31,113 ha and no production. The values are crossed between the two new districts. Visible only in the product's yield_mt_ha (9,801, the matched-constituent rule); the viewer's group ratio is 0.32 and looks normal.",
         confidence=90, note='Identical at stage 01.'),
    dict(id="F02", crop="Rice", state="Odisha", years=[2001, 2002, 2003], kind="seasons",
         quantity="area", season="Kharif",
         observation="found while writing GETTING_STARTED: all rice filed as Kharif",
         cls='season label',
         verdict='Odisha rice ag 2001-02 to 2003-04 is filed entirely as Kharif; Autumn, Winter and Summer vanish and the total is preserved (x1.05, 0.94, 1.03). ICRISAT agrees with the totals, but it is DES-derived so that is not independent.',
         confidence=92, note='Identical at stage 01.'),
]
for c in CASES:
    c.setdefault("district", None)
    c.setdefault("season", None)
    c.setdefault("cls", "")
print(len(CASES), "cases")

# %% [markdown]
# ## 3. Data
#
# Everything is read once. The product is joined to a state through the boundary
# file's member districts and the administrative snapshots, the same rule as
# `docs/GETTING_STARTED.md` section 6; the notebook asserts that no stable group
# spans two present-day states rather than assuming it.

# %%
ROOT, LAYOUT = resolve_root()
P06 = REPO / "out" / "06_stabilized"

wide = pd.read_csv(P06 / "crop_stats_stabilized_wide.csv", low_memory=False)
wide = wide[~wide["late_reporting"]].copy()
tidy = pd.read_csv(P06 / "crop_stats_stabilized.csv", low_memory=False,
                   usecols=["stable_id", "year", "season", "crop", "indicator", "value",
                            "n_constituents", "n_in_group", "completeness", "complete",
                            "constituent_ids", "late_reporting"])
tidy = tidy[~tidy["late_reporting"]].copy()

snap = pd.read_csv(REPO / "out" / "03_admin_snapshots.csv")
latest = (snap.sort_values("YEAR").drop_duplicates("ADM2_ID", keep="last")
              .set_index("ADM2_ID"))
with open(P06 / "stable_1997.geojson") as fh:
    groups = pd.DataFrame([f["properties"] for f in json.load(fh)["features"]])
groups = groups[groups["stable_id"].str.startswith("IN.")]
members = groups.set_index("stable_id")["source_ids"].str.split(",")
member_state = (groups.assign(unit_id=members.values).explode("unit_id")
                      .assign(state=lambda d: d["unit_id"].map(latest["ADM1_NAME"])))
assert (member_state.groupby("stable_id")["state"].nunique() <= 1).all(), \
    "a stable group spans two present-day states"
state_of = (member_state.dropna(subset=["state"]).drop_duplicates("stable_id")
                        .set_index("stable_id")["state"])
wide["state"] = wide["stable_id"].map(state_of)
wide["ag"] = wide["year"] - wide["season"].map(OFFSET)
wide["ratio"] = wide["production_mt"] / wide["area_ha"].where(wide["area_ha"] > 0)
tidy["state"] = tidy["stable_id"].map(state_of)


def label(stable_id, n=2):
    names = [latest["ADM2_NAME"].get(u, u) for u in members.get(stable_id, [stable_id])]
    extra = f" +{len(names) - n}" if len(names) > n else ""
    return ", ".join(names[:n]) + extra


# The district-level file: the statistics as reported, one row per district, with
# the source's own yield column beside the recomputed one.
D_COLS = ["Admin 1", "Admin 2", "ADM2_ID", "Year", "Source Year", "Season", "Source crop",
          "Crop", "Area Planted: ha", "Quantity Produced: MT",
          "Yield: MT/ha (Reported)", "Yield: MT/ha (Calculated)"]
dist = pd.read_csv(REPO / "out" / "04_crop_stats_with_ids.csv", low_memory=False,
                   usecols=D_COLS)
dist = dist.rename(columns={"Admin 1": "state", "Admin 2": "district", "Year": "year",
                            "Season": "season", "Source crop": "crop", "Crop": "code",
                            "Area Planted: ha": "area", "Quantity Produced: MT": "prod",
                            "Yield: MT/ha (Reported)": "y_rep",
                            "Yield: MT/ha (Calculated)": "y_calc"})
dist["ag"] = pd.to_numeric(dist["Source Year"].astype(str).str[:4], errors="coerce")
dist["state_l"] = dist["state"].str.lower()

# Earlier stages, for the "where does it last appear" chain on a missing cell.
parsed = pd.read_csv(REPO / "out" / "01_crop_stats_parsed.csv", low_memory=False,
                     usecols=["Admin 1", "Admin 2", "Year", "Source Year", "Season",
                              "Source crop", "Area Planted: ha", "Quantity Produced: MT",
                              "Yield: MT/ha (Reported)"])
parsed = parsed.rename(columns={"Admin 1": "state", "Admin 2": "district", "Year": "year",
                                "Season": "season", "Source crop": "crop",
                                "Area Planted: ha": "area", "Quantity Produced: MT": "prod",
                                "Yield: MT/ha (Reported)": "y_rep"})
parsed["state_l"] = parsed["state"].str.lower()
merged = pd.read_csv(REPO / "out" / "02_crop_stats_merged.csv", low_memory=False,
                     usecols=["Admin 1", "Admin 2", "Year", "Season", "Source crop",
                              "Area Planted: ha"])
merged = merged.rename(columns={"Admin 1": "state", "Admin 2": "district", "Year": "year",
                                "Season": "season", "Source crop": "crop",
                                "Area Planted: ha": "area"})
merged["state_l"] = merged["state"].str.lower()

DIAG = {p.stem: pd.read_csv(p, low_memory=False)
        for p in sorted((REPO / "out" / "02_diagnostics").glob("issues_*.csv"))}
dropped_wy = pd.read_csv(REPO / "out" / "05_model_inputs" / "dropped_whole_year.csv")
unmatched = pd.read_csv(REPO / "out" / "04_matching" / "unmatched.csv")
match_log = pd.read_csv(REPO / "out" / "04_matching" / "match_log.csv", low_memory=False)
crop_lookup = pd.read_csv(REPO / "out" / "05_model_inputs" / "crop_lookup.csv")
flagged = pd.read_csv(REPO / "out" / "cross_validation" / "flagged_cells.csv", low_memory=False)
offsets = pd.read_csv(REPO / "out" / "cross_validation" / "crop_offsets.csv")

#: The state spelling in each earlier file, where it differs from the product's.
STATE_ALIASES = {"Odisha": ["Odisha", "Orissa"], "NCT Of Delhi": ["Delhi", "NCT Of Delhi"],
                 "Puducherry": ["Puducherry", "Pondicherry U.T."],
                 "Uttarakhand": ["Uttarakhand", "Uttaranchal"]}


def state_names(state):
    return [s.lower() for s in STATE_ALIASES.get(state, [state])]


print(f"product {len(wide):,} cells | district rows {len(dist):,} | parsed {len(parsed):,} "
      f"| merged {len(merged):,} | flagged cells {len(flagged)}")

# %% [markdown]
# ### External references
#
# ICRISAT (district level, 1966-2017, no horticulture), UPAG (district level, 2013-14
# onward, foodgrains, oilseeds and fibres only) and FAOSTAT (national). Each is
# summed to the state (or nation) for the crop in question; a crop the reference
# does not carry simply reports "no reference".

# %%
ICR = pd.read_csv(require("icrisat_stats", ROOT, LAYOUT), low_memory=False)
ICR.columns = [c.strip().strip('"') for c in ICR.columns]
ICR = ICR.replace(-1.0, np.nan)
_, ICR_MAP = X.load_icrisat(require("icrisat_stats", ROOT, LAYOUT),
                            require("icrisat_cropkey", ROOT, LAYOUT))
ICR_STATE = {"Odisha": "Orissa"}


def icrisat_state(state, crop):
    """(ag year) -> area, prod for one state and crop, or None."""
    stem = ICR_MAP.get(crop)
    if not stem or f"{stem} AREA (1000 ha)" not in ICR.columns:
        return None
    sub = ICR if state is None else ICR[ICR["State Name"] == ICR_STATE.get(state, state)]
    if sub.empty:
        return None
    cols = {"area": f"{stem} AREA (1000 ha)", "prod": f"{stem} PRODUCTION (1000 tons)"}
    cols = {k: v for k, v in cols.items() if v in sub.columns}
    out = sub.groupby("Year")[list(cols.values())].sum(min_count=1) * 1e3
    out.columns = list(cols.keys())
    return out


FAO = X.load_faostat(require("faostat_qcl", ROOT, LAYOUT))

#: UPAG spellings -> the product's crop names (from pipeline/02c_merge_upag.py).
UPAG_ALIASES = {"castorseed": "Castor seed", "guarseed": "Guar seed", "nigerseed": "Niger seed",
                "sannhemp": "Sannhamp", "soybean": "Soyabean", "cotton": "Cotton(lint)",
                "rapeseed & mustard": "Rapeseed &Mustard", "small millets": "Small millets",
                "tur": "Arhar/Tur", "moong": "Moong(Green Gram)", "lentil": "Masoor"}


def load_upag(folder):
    frames = []
    for f in sorted(Path(folder).glob("DES-District-Data-For-*.csv")):
        d = pd.read_csv(f, low_memory=False)
        d.columns = [c.strip().lstrip("﻿").strip('"') for c in d.columns]
        for meas, pat in (("area", r"^Area-(\d{4})-\d{2}$"), ("prod", r"^Production-(\d{4})-\d{2}$")):
            cols = [c for c in d.columns if re.match(pat, c)]
            m = d.melt(id_vars=["State", "District", "Crop", "Season"], value_vars=cols,
                       var_name="col", value_name="value")
            m["ag"] = m["col"].str.extract(pat)[0].astype(int)
            m["measure"] = meas
            frames.append(m.drop(columns="col"))
    u = pd.concat(frames, ignore_index=True)
    u["value"] = pd.to_numeric(u["value"], errors="coerce")
    u = u[u["value"].notna() & (u["Season"] != "Total")]
    u["crop"] = u["Crop"].str.strip().str.lower().map(
        lambda s: UPAG_ALIASES.get(s, s.title()))
    u["state_l"] = u["State"].str.lower()
    return u


UPAG = load_upag(REPO / "upag_stats") if (REPO / "upag_stats").is_dir() else None


def upag_state(state, crop):
    if UPAG is None:
        return None
    sub = UPAG[UPAG["crop"] == crop]
    if state is not None:
        sub = sub[sub["state_l"].isin(state_names(state))]
    if sub.empty:
        return None
    return sub.pivot_table(index="ag", columns="measure", values="value", aggfunc="sum")


# The 2021-24 workbook and the raw HTML family files, read lazily.
_WB = {}


def workbook():
    if "df" not in _WB:
        from _des_workbook import transform_des_to_agstats
        with contextlib.redirect_stdout(io.StringIO()):
            _WB["df"] = transform_des_to_agstats(require("des_workbook", ROOT, LAYOUT))
    return _WB["df"]


FAMILY = {}
for _f in Path(require("stats_raw_dir", ROOT, LAYOUT)).glob("*.xls"):
    for _tok in _f.stem.split("_"):
        FAMILY[_tok] = _f
CROP_TOKEN = {"Black pepper": "blackpepper", "Dry chillies": "drychillies",
              "Castor seed": "castorseed", "Peas & beans (Pulses)": "peasbeans",
              "Sweet potato": "sweetpotato", "Turmeric": "tumeric", "Guar seed": "guarseed",
              "Other Cereals": "othercereals", "Arhar/Tur": "arhar",
              "Moong(Green Gram)": "moong", "Small millets": "smallmillets",
              "Rapeseed &Mustard": "rapeseed", "Niger seed": "nigerseed",
              "Cotton(lint)": "cotton", "Horse-gram": "horsegram", "Cowpea(Lobia)": "cowpea"}
_RAW = {}


def raw_family(crop):
    """The restacked raw table for the family file that carries `crop`, cached."""
    tok = CROP_TOKEN.get(crop, crop.lower().replace(" ", ""))
    path = FAMILY.get(tok)
    if path is None:
        return None
    if path not in _RAW:
        from _standardize import read_file, restack
        with contextlib.redirect_stdout(io.StringIO()):
            _RAW[path] = restack(read_file(path))
    return _RAW[path]


print("ICRISAT crops mapped:", len(ICR_MAP), "| FAOSTAT crops:", FAO["crop"].nunique(),
      "| UPAG rows:", 0 if UPAG is None else f"{len(UPAG):,}",
      "| raw family files:", len(set(FAMILY.values())))

# %% [markdown]
# ## 4. The procedure
#
# Six functions, run in the same order for every case.
#
# 1. `reproduce` — rebuild what the viewer showed: drop `late_reporting`, sum every
#    season including `Whole Year`, yield = Σproduction / Σarea; then test the case
#    year against its neighbours in the way the observation implies.
# 2. `plot_case` — the raw series, drawn before any check runs.
# 3. `localise` — which groups and districts carry it, and which measure.
# 4. `checks` — named tests, each on its own line: scale, relabel, real event,
#    small numbers, uniformity, placeholders, the chain for a missing cell, and
#    whether the existing detectors already flag it.
# 5. `source_check` — the same cell at stage 01 (and the workbook or raw HTML where
#    that is what the case needs).
# 6. `run_case` — the heading, the five steps, and the stored verdict.


# %%
def _crop_rows(df, crop):
    return df[df["crop"] == crop]


def state_series(state, crop):
    """Harvest-year table for one state (or the nation) and crop, the viewer's way."""
    w = _crop_rows(wide, crop)
    if state is not None:
        w = w[w["state"] == state]
    if w.empty:
        return pd.DataFrame(columns=["area", "prod", "yield", "n_groups"]), pd.DataFrame()
    t = w.groupby("year").agg(area=("area_ha", "sum"), prod=("production_mt", "sum"),
                              n_groups=("stable_id", "nunique"))
    t["yield"] = t["prod"] / t["area"].where(t["area"] > 0)
    by_season = (w.groupby(["year", "season"])["area_ha"].sum().unstack("season")
                  .reindex(columns=SEASONS))
    return t, by_season


def neighbour_ratio(series, y, k=3):
    """value at y over the median of up to k years either side (y excluded)."""
    if y not in series.index or not np.isfinite(series.get(y, np.nan)):
        return np.nan
    nb = series[(series.index != y) & (series.index >= y - k) & (series.index <= y + k)].dropna()
    if nb.empty or nb.median() == 0:
        return np.nan
    return float(series[y] / nb.median())


def group_yields(state, crop, y):
    w = _crop_rows(wide, crop)
    w = w[w["year"] == y] if state is None else w[(w["state"] == state) & (w["year"] == y)]
    g = w.groupby("stable_id").agg(area=("area_ha", "sum"), prod=("production_mt", "sum"))
    g["yield"] = g["prod"] / g["area"].where(g["area"] > 0)
    g["name"] = [label(i) for i in g.index]
    g["state"] = g.index.map(state_of)
    return g.dropna(subset=["yield"])


def reproduce(case):
    """What the viewer showed, and whether the observation survives being recomputed."""
    st, crop, kind, q = case["state"], case["crop"], case["kind"], case["quantity"]
    t, by_season = state_series(st, crop)
    out = {"reproduced": False, "detail": ""}
    years = list(case["years"])
    lines = []
    if kind == "coverage":
        present = sorted(t.index)
        missing = [y for y in years if y not in present] if years else \
            [y for y in range(min(present), max(present) + 1) if y not in present] if present else []
        out["reproduced"] = bool(missing) if years else bool(missing)
        lines.append(f"years present: {present[0] if present else '-'}..{present[-1] if present else '-'} "
                     f"({len(present)} of {len(t) if present else 0}); missing inside the span: "
                     f"{[y for y in range(min(present), max(present)+1) if y not in present] if present else 'n/a'}")
        lines.append(f"case years absent: {missing}")
    elif kind == "value":
        qc = QCOL[q]
        if not years:
            r = pd.Series({y: neighbour_ratio(t[qc], y) for y in t.index}).dropna()
            top = r.reindex(r.map(np.log).abs().sort_values(ascending=False).index).head(3)
            years = list(top.index)
            lines.append(f"no year given; the three most deviant years for {q} are "
                         + ", ".join(f"{y}: x{v:.2f}" for y, v in top.items()))
        hits = []
        for y in years:
            r = neighbour_ratio(t[qc], y)
            if y not in t.index:
                lines.append(f"{y}: no rows at all for this state and crop (a gap is a reproduced observation)")
                hits.append(y)
                continue
            lines.append(f"{y}: state {q} = {t[qc].get(y, np.nan):,.3g} "
                         f"= x{r:.2f} of its neighbours' median" if np.isfinite(r)
                         else f"{y}: state {q} present but no neighbours to compare with")
            if np.isfinite(r) and (r >= 1.5 or r <= 1 / 1.5):
                hits.append(y)
            if q == "yield" and y in t.index:
                g = group_yields(st, crop, y)
                if len(g) >= 2:
                    top_ratio = g["yield"].max() / g["yield"].median()
                    lines.append(f"      top group {g['yield'].idxmax()} ({g.loc[g['yield'].idxmax(), 'name']}) "
                                 f"= {g['yield'].max():.2f} t/ha, x{top_ratio:.1f} of the state's median group")
                    if top_ratio >= 3:
                        hits.append(y)
        out["reproduced"] = bool(hits)
        # also fires in
        others = [y for y in t.index if y not in years and
                  (lambda r: np.isfinite(r) and (r >= 1.5 or r <= 1 / 1.5))(neighbour_ratio(t[qc], y))]
        if others:
            lines.append(f"the same test also fires in: {others}")
    elif kind == "uniform":
        hits = []
        for y in years:
            g = group_yields(st, crop, y)
            if len(g) >= 3:
                cv = g["yield"].std() / g["yield"].mean()
                lines.append(f"{y}: {len(g)} groups, yield median {g['yield'].median():.2f}, "
                             f"CV across groups {cv:.3f}, distinct values {g['yield'].round(2).nunique()}")
                if cv < 0.05:
                    hits.append(y)
            else:
                lines.append(f"{y}: only {len(g)} groups")
        out["reproduced"] = bool(hits)
    elif kind == "seasons":
        season = case["season"]
        if not years:
            years = list(by_season.index)
        hits = []
        for y in years:
            if y in by_season.index:
                row = by_season.loc[y].fillna(0)
                share = row.get(season, 0) / row.sum() if row.sum() else np.nan
                if not case["years"]:
                    hits.append((y, share))
                    continue
                lines.append(f"{y}: share of {season} = {share:.2f}; seasons present "
                             f"{[s for s in SEASONS if row.get(s, 0) > 0]}")
                if share >= 0.5:
                    hits.append(y)
            else:
                lines.append(f"{y}: no rows")
        if not case["years"]:
            shares = pd.Series(dict(hits))
            lines.append(f"share of {season} by year: min {shares.min():.2f}, median "
                         f"{shares.median():.2f}, max {shares.max():.2f}; years with share >= 0.5: "
                         f"{list(shares[shares >= 0.5].index)}")
            hits = list(shares[shares >= 0.5].index)
        out["reproduced"] = bool(hits)
    elif kind == "highs":
        w = _crop_rows(wide, crop)
        if st is not None:
            w = w[w["state"] == st]
        if case["district"]:
            ids = [g for g in w["stable_id"].unique() if case["district"].lower() in label(g, 9).lower()]
            w = w[w["stable_id"].isin(ids)]
        if years:
            w = w[w["year"].isin(years)]
        w = w.dropna(subset=["ratio"]).sort_values("ratio", ascending=False)
        med = _crop_rows(wide, crop)["ratio"].median()
        top = w.head(6)
        lines.append(f"crop-wide median group yield {med:.2f} t/ha; the highest cells by the viewer's "
                     f"Σprod/Σarea:")
        for _, r in top.iterrows():
            lines.append(f"      {r['stable_id']} {label(r['stable_id'])} ({r['state']}) {r['year']} "
                         f"{r['season']}: {r['area_ha']:,.0f} ha, {r['production_mt']:,.0f} t, "
                         f"{r['ratio']:.2f} t/ha (x{r['ratio']/med:.0f})")
        # The product's own yield column uses only the districts that reported both
        # measures, so it can be extreme where the viewer's ratio is not.
        wy = w.dropna(subset=["yield_mt_ha"]).sort_values("yield_mt_ha", ascending=False).head(3)
        for _, r in wy.iterrows():
            if r["yield_mt_ha"] >= 3 * med:
                lines.append(f"      product yield_mt_ha: {r['stable_id']} {label(r['stable_id'])} {r['year']} "
                             f"{r['season']} = {r['yield_mt_ha']:,.2f} t/ha (matched constituents "
                             f"{r['yield_constituent_ids']})")
        out["reproduced"] = bool(len(top)) and (top["ratio"].iloc[0] >= 3 * med
                                                or (len(wy) and wy["yield_mt_ha"].iloc[0] >= 3 * med))
    elif kind == "bystate":
        w = _crop_rows(wide, crop).dropna(subset=["ratio"])
        s = w.groupby("state").agg(n=("ratio", "size"), median=("ratio", "median"),
                                   cv=("ratio", lambda x: x.std() / x.mean()))
        s = s[s["n"] >= 30].sort_values("median", ascending=False)
        out["table"] = s
        spread = s["median"].max() / s["median"].min()
        lines.append(f"{len(s)} states with >= 30 cells; median yield spans "
                     f"{s['median'].min():.2f} to {s['median'].max():.2f} t/ha (x{spread:.1f})")
        out["reproduced"] = spread >= 3
    out["detail"] = "\n".join(lines)
    out["table_years"] = t
    out["by_season"] = by_season
    return out


def plot_case(case, rep):
    st, crop, years = case["state"], case["crop"], case["years"]
    t, by_season = rep["table_years"], rep["by_season"]
    where = st or "all India"
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.2))
    fig.suptitle(f"{case['id']}  {crop}, {where}: {case['observation']}", x=0.01, ha="left",
                 fontsize=10)
    shade_years = years if years else []
    if t.empty:
        for ax in axes.flat:
            ax.set_axis_off()
        axes[0, 0].text(0, 0.5, "no rows in the product for this state and crop")
        return fig
    for ax, (col, lab, sc) in zip(axes[0], [("area", "area (ha)", 1), ("prod", "production (t)", 1),
                                            ("yield", "yield (t/ha), Σprod/Σarea", 1)]):
        ax.plot(t.index, t[col] / sc, color="black", lw=1.8, marker="o", ms=3)
        for y in shade_years:
            ax.axvspan(y - 0.5, y + 0.5, color="#D55E00", alpha=0.18, lw=0)
        ax.set_ylim(0, None)
        ax.set_title(f"{lab}, {where}", loc="left", fontsize=9)
    ax = axes[1, 0]
    bs = by_season.fillna(0)
    ax.stackplot(bs.index, [bs[s] for s in SEASONS], labels=SEASONS,
                 colors=[SEASON_COLOR[s] for s in SEASONS], edgecolor="white", lw=0.4)
    for y in shade_years:
        ax.axvspan(y - 0.5, y + 0.5, color="black", alpha=0.10, lw=0)
    ax.set_ylim(0, None)
    ax.set_title("area by season (harvest year)", loc="left", fontsize=9)
    ax.legend(fontsize=7, frameon=False, ncol=2)
    ax = axes[1, 1]
    y0 = shade_years[0] if shade_years else int(t["yield"].idxmax())
    g = group_yields(st, crop, y0).sort_values("yield")
    if len(g):
        ax.scatter(range(len(g)), g["yield"], s=14, color="#0072B2")
        ax.axhline(g["yield"].median(), color="0.5", lw=0.8)
        for i, (idx, r) in enumerate(g.tail(3).iterrows()):
            ax.annotate(r["name"], (len(g) - 3 + i, r["yield"]), fontsize=7, xytext=(-4, 4),
                        textcoords="offset points", ha="right")
        ax.set_ylim(0, None)
    ax.set_title(f"yield per group in {y0} (sorted; line = median)", loc="left", fontsize=9)
    ax = axes[1, 2]
    if case["district"]:
        d = dist[(dist["state_l"].isin(state_names(st))) & (dist["crop"] == crop)
                 & dist["district"].str.lower().str.contains(case["district"].lower(), na=False)]
        dd = d.groupby("year")[["area", "prod"]].sum()
        ax.plot(dd.index, dd["area"], color="#0072B2", lw=1.6, marker="o", ms=3, label="area (ha)")
        ax.plot(dd.index, dd["prod"], color="#D55E00", lw=1.6, marker="o", ms=3, label="production (t)")
        for y in shade_years:
            ax.axvspan(y - 0.5, y + 0.5, color="black", alpha=0.10, lw=0)
        ax.set_yscale("log")
        ax.legend(fontsize=7, frameon=False)
        ax.set_title(f"{case['district']} as reported (log scale)", loc="left", fontsize=9)
    else:
        ax.bar(t.index, t["n_groups"], color="0.6")
        for y in shade_years:
            ax.axvspan(y - 0.5, y + 0.5, color="#D55E00", alpha=0.18, lw=0)
        ax.set_title("stable groups reporting", loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{case['id']}.png", bbox_inches="tight")
    return fig


def localise(case, rep):
    """Where the anomaly sits: groups, then the district rows as reported."""
    st, crop, years, q = case["state"], case["crop"], case["years"], case["quantity"]
    t = rep["table_years"]
    if not years:
        years = [int(t["yield"].idxmax())] if len(t) and case["kind"] != "coverage" else []
    if case["kind"] == "coverage":
        return  # the chain check in `checks` does this job for a missing cell
    col = {"area": "area_ha", "production": "production_mt", "yield": "ratio"}[q]
    for y in years:
        w = _crop_rows(wide, crop)
        w = w[w["year"] == y] if st is None else w[(w["state"] == st) & (w["year"] == y)]
        if case["district"]:
            ids = [g for g in w["stable_id"].unique() if case["district"].lower() in label(g, 9).lower()]
            w = w[w["stable_id"].isin(ids)]
        if w.empty:
            print(f"  {y}: no product rows")
            continue
        g = w.groupby(["stable_id", "season"]).agg(area=("area_ha", "sum"),
                                                    prod=("production_mt", "sum")).reset_index()
        g["yield"] = g["prod"] / g["area"].where(g["area"] > 0)
        g["group"] = g["stable_id"].map(label)
        key = {"area": "area", "production": "prod", "yield": "yield"}[q]
        g = g.sort_values(key, ascending=False)
        print(f"  {y}: {g['stable_id'].nunique()} groups; largest by {q}:")
        print(g.head(6)[["stable_id", "group", "season", "area", "prod", "yield"]].to_string(index=False))
        # completeness of those cells
        tt = tidy[(tidy["crop"] == crop) & (tidy["year"] == y) & (tidy["indicator"] == "area")
                  & tidy["stable_id"].isin(g["stable_id"].head(6))]
        if len(tt):
            inc = tt[tt["completeness"] < 1]
            print(f"      completeness: {len(inc)} of {len(tt)} area cells incomplete"
                  + (f" ({', '.join(inc['stable_id'])})" if len(inc) else ""))
        # district rows
        d = dist[(dist["crop"] == crop) & (dist["year"] == y)]
        d = d if st is None else d[d["state_l"].isin(state_names(st))]
        if case["district"]:
            d = d[d["district"].str.lower().str.contains(case["district"].lower(), na=False)]
        else:
            top_ids = set(sum([members.get(s, [s]) for s in g["stable_id"].head(4)], []))
            d = d[d["ADM2_ID"].isin(top_ids)]
        if len(d):
            d = d.assign(**{"y_calc": d["prod"] / d["area"].where(d["area"] > 0)})
            print(f"      district rows as reported ({len(d)}):")
            print(d.sort_values(key if key != "yield" else "y_calc", ascending=False).head(10)
                   [["district", "season", "Source Year", "area", "prod", "y_rep", "y_calc"]]
                   .to_string(index=False))


def _log10_ratio(series, y):
    r = neighbour_ratio(series, y)
    return np.log10(r) if np.isfinite(r) and r > 0 else np.nan


def checks(case, rep):
    """Named tests. Each prints one line; nothing here is a verdict."""
    st, crop, years, kind = case["state"], case["crop"], case["years"], case["kind"]
    t, by_season = rep["table_years"], rep["by_season"]
    if not years and len(t) and kind not in ("coverage", "bystate"):
        years = [int(t["yield"].idxmax())]
    lines = []
    if kind == "coverage":
        present = sorted(t.index)
        missing = years if years else ([y for y in range(min(present), max(present) + 1)
                                        if y not in present] if present else [])
        for y in missing:
            steps = []
            d = dist[(dist["crop"] == crop) & (dist["year"] == y)]
            d = d if st is None else d[d["state_l"].isin(state_names(st))]
            steps.append(f"04 any season: {len(d)} rows")
            codes = crop_lookup.loc[crop_lookup["crop"] == crop, "crop_code"].unique().tolist()
            slugs = crop_lookup.loc[crop_lookup["crop"] == crop, "slug"].unique().tolist()
            same = dist[(dist["year"] == y) & dist["code"].isin(codes) & (dist["crop"] != crop)]
            same = same if st is None else same[same["state_l"].isin(state_names(st))]
            steps.append(f"04 other names with the same code: {len(same)} rows"
                         + (f" ({', '.join(same['crop'].unique())})" if len(same) else ""))
            slug_hits = dropped_wy[dropped_wy["ag_year"].astype(str).str[:4].isin([str(y - 1), str(y)])
                                   & dropped_wy["variable"].str.startswith(tuple(f"{s}_" for s in slugs) or ("\0",))]
            if st is not None:
                units = set(member_state[member_state["state"] == st]["unit_id"])
                slug_hits = slug_hits[slug_hits["unit_id"].isin(units)]
            steps.append(f"dropped Whole Year rows ag {y-1}/{y}: {len(slug_hits)}")
            diag_hits = {}
            for name, df in DIAG.items():
                cols = {c.lower(): c for c in df.columns}
                sub = df
                if "year" in cols:
                    sub = sub[sub[cols["year"]] == y]
                if "source crop" in cols:
                    sub = sub[sub[cols["source crop"]] == crop]
                elif "old crop" in cols:
                    sub = sub[(sub[cols["old crop"]] == crop) | (sub[cols["new crop"]] == crop)]
                if st is not None and "admin 1" in cols:
                    sub = sub[sub[cols["admin 1"]].str.lower().isin(state_names(st))]
                if len(sub) and ("source crop" in cols or "old crop" in cols):
                    diag_hits[name.replace("issues_", "")] = len(sub)
            steps.append(f"stage-02 diagnostics: {diag_hits if diag_hits else 'none'}")
            um = unmatched[unmatched["Year"] == y]
            um = um if st is None else um[um["Admin 1"].str.lower().isin(state_names(st))]
            steps.append(f"unmatched districts that year: {len(um)}")
            m2 = merged[(merged["crop"] == crop) & (merged["year"] == y)]
            m2 = m2 if st is None else m2[m2["state_l"].isin(state_names(st))]
            steps.append(f"02 merged: {len(m2)} rows")
            p1 = parsed[(parsed["crop"] == crop) & (parsed["year"] == y)]
            p1 = p1 if st is None else p1[p1["state_l"].isin(state_names(st))]
            steps.append(f"01 parsed: {len(p1)} rows")
            for ag in (y - 1, y):
                p1a = parsed[(parsed["crop"] == crop) & (parsed["Source Year"].astype(str).str[:4] == str(ag))]
                p1a = p1a if st is None else p1a[p1a["state_l"].isin(state_names(st))]
                steps.append(f"01 parsed at ag {ag}-{str(ag+1)[2:]} (any season): {len(p1a)} rows")
            lines.append(f"chain for {y}: " + " | ".join(steps))
        u = upag_state(st, crop)
        if u is not None and len(u):
            yrs = [y for y in missing if (y in u.index or y - 1 in u.index)]
            lines.append("UPAG has this state-crop in ag years: "
                         + ", ".join(f"{a}: {u.loc[a, 'area']:,.0f} ha" for a in u.index if a in set(missing) | {m - 1 for m in missing}))
        else:
            lines.append("UPAG: crop or state not carried")
        return lines
    if kind == "bystate":
        s = rep["table"]
        lines.append("state medians (t/ha), n cells, CV:")
        for stn, r in s.iterrows():
            lines.append(f"      {stn:<28} {r['median']:6.2f}  n={int(r['n']):4d}  cv={r['cv']:.2f}")
        f = FAO[FAO["crop"] == crop]
        if len(f):
            fy = (f["prod"] / f["area"]).median()
            lines.append(f"FAOSTAT national yield median for the crop: {fy:.2f} t/ha")
        return lines
    for y in years:
        # scale: is the move a power of ten, with the other measure flat?
        for meas, other in (("area", "prod"), ("prod", "area")):
            r = _log10_ratio(t[meas], y)
            ro = _log10_ratio(t[other], y)
            if np.isfinite(r) and abs(r - round(r)) <= 0.15 and round(r) != 0:
                lines.append(f"scale {y}: state {meas} is x10^{int(round(r))} of its neighbours "
                             f"while {other} is x{10**ro:.2f} -> decimal-shift signature")
            elif np.isfinite(r) and abs(r) >= np.log10(1.5):
                lines.append(f"scale {y}: state {meas} x{10**r:.2f} of neighbours ({other} x{10**ro:.2f}); "
                             f"not a clean power of ten")
        # relabel: does the season mix change while the total holds?
        if y in by_season.index:
            row = by_season.loc[y].fillna(0)
            nb = by_season[(by_season.index != y) & (by_season.index >= y - 2)
                           & (by_season.index <= y + 2)].fillna(0)
            if len(nb) and nb.sum(axis=1).median() > 0:
                kept = row.sum() / nb.sum(axis=1).median()
                sh = row / row.sum() if row.sum() else row
                nsh = nb.div(nb.sum(axis=1), axis=0).median()
                moved = (sh - nsh)
                if moved.abs().max() >= 0.3:
                    lines.append(f"relabel {y}: total kept x{kept:.2f}; season share moved from "
                                 f"{moved.idxmin()} ({nsh[moved.idxmin()]:.2f} -> {sh[moved.idxmin()]:.2f}) "
                                 f"to {moved.idxmax()} ({nsh[moved.idxmax()]:.2f} -> {sh[moved.idxmax()]:.2f})")
                else:
                    lines.append(f"relabel {y}: total kept x{kept:.2f}; season shares stable")
        # real event: do the references move the same way?
        ours_ag = dist[(dist["crop"] == crop)]
        ours_ag = ours_ag if st is None else ours_ag[ours_ag["state_l"].isin(state_names(st))]
        ours_ag = ours_ag.groupby("ag")[["area", "prod"]].sum()
        for name, ref in (("ICRISAT", icrisat_state(st, crop)), ("UPAG", upag_state(st, crop))):
            if ref is None or ref.empty:
                lines.append(f"{name}: no reference for this crop/state")
                continue
            for ag in (y - 1, y):
                if ag in ref.index and ag in ours_ag.index:
                    for meas in ("area", "prod"):
                        if meas in ref.columns and np.isfinite(ref.loc[ag, meas]) and ref.loc[ag, meas] > 0:
                            rr = neighbour_ratio(ref[meas], ag)
                            lines.append(f"{name} ag {ag} {meas}: reference {ref.loc[ag, meas]:,.0f} "
                                         f"(x{rr:.2f} of its own neighbours); ours {ours_ag.loc[ag, meas]:,.0f} "
                                         f"= x{ours_ag.loc[ag, meas]/ref.loc[ag, meas]:.2f} of reference")
        f = FAO[FAO["crop"] == crop].set_index("ag")
        if len(f) and st is not None:
            nat = _crop_rows(wide, crop).groupby("year")[["area_ha", "production_mt"]].sum()
            for meas, col in (("area", "area_ha"), ("prod", "production_mt")):
                if y in nat.index and y in f.index and np.isfinite(f.loc[y, meas]) and f.loc[y, meas] > 0:
                    base = offsets[(offsets["crop"] == crop) & (offsets["source"] == "FAOSTAT")
                                   & (offsets["measure"] == meas)]
                    b = f" (crop's usual offset {base['median_offset_pct'].iloc[0]:+.0f}%)" if len(base) else ""
                    lines.append(f"FAOSTAT {y} {meas}: national ours/FAO = "
                                 f"{nat.loc[y, col]/f.loc[y, meas]:.2f}{b}; FAO x{neighbour_ratio(f[meas], y):.2f} of its neighbours")
        # small numbers
        if y in t.index:
            lines.append(f"size {y}: state area {t.loc[y, 'area']:,.0f} ha over {int(t.loc[y, 'n_groups'])} groups"
                         + ("  -> small numbers" if (t.loc[y, "area"] < 1000 or t.loc[y, "n_groups"] < 3) else ""))
        # uniformity and placeholders at district level
        d = dist[(dist["crop"] == crop) & (dist["year"] == y)]
        d = d if st is None else d[d["state_l"].isin(state_names(st))]
        d = d[d["area"] > 0]
        if len(d) >= 3:
            yr = d["y_rep"].dropna()
            yr = yr[yr > 0]
            cv = yr.std() / yr.mean() if len(yr) > 1 and yr.mean() else np.nan
            lines.append(f"districts {y}: {len(d)} rows; reported-yield CV {cv:.3f}, distinct "
                         f"{yr.round(2).nunique()}, exact integers {((yr.round(2) == yr.round(0)).mean()):.0%}, "
                         f"production == area in {int((d['prod'] == d['area']).sum())} rows")
        ph = d[(d["area"] <= 2) & (d["prod"] > 100 * d["area"])]
        if len(ph):
            lines.append(f"placeholders {y}: {len(ph)} district rows with area <= 2 ha and production > 100x area: "
                         + ", ".join(f"{r['district']} {r['area']:g} ha / {r['prod']:,.0f} t" for _, r in ph.head(4).iterrows()))
        ag_hits = flagged[(flagged["crop"] == crop) & (flagged["ag"].isin([y - 1, y]))]
        if st is not None:
            ag_hits = ag_hits[ag_hits["admin1"].fillna("").str.lower().isin(state_names(st))
                              | (ag_hits["detector"] == "A_national_total")]
        if len(ag_hits):
            lines.append(f"existing detectors (ag {y-1}/{y}): "
                         + "; ".join(f"{r['detector']} {'' if pd.isna(r['admin1']) else r['admin1']} ag{int(r['ag'])} {r['season'] if isinstance(r['season'], str) else ''}".strip()
                                     for _, r in ag_hits.iterrows()))
        else:
            lines.append(f"existing detectors (ag {y-1}/{y}): none")
    return lines


def source_check(case, rep):
    """The same cell at stage 01, and in the workbook or the raw HTML where that matters."""
    st, crop, years, q = case["state"], case["crop"], case["years"], case["quantity"]
    t = rep["table_years"]
    if case["kind"] in ("coverage", "bystate"):
        return
    if not years and len(t):
        years = [int(t["yield"].idxmax())]
    for y in years:
        d = dist[(dist["crop"] == crop) & (dist["year"] == y)]
        d = d if st is None else d[d["state_l"].isin(state_names(st))]
        if case["district"]:
            d = d[d["district"].str.lower().str.contains(case["district"].lower(), na=False)]
        else:
            key = {"area": "area", "production": "prod", "yield": "y_calc"}[q]
            d = d.sort_values(key, ascending=False).head(4)
        if d.empty:
            print(f"  {y}: nothing to check")
            continue
        for _, r in d.iterrows():
            p = parsed[(parsed["district"] == r["district"]) & (parsed["year"] == y)
                       & (parsed["season"] == r["season"]) & (parsed["crop"] == crop)]
            ag = int(r["ag"]) if np.isfinite(r["ag"]) else None
            src = "workbook" if (ag is not None and ag >= 2021) else "DES family"
            if len(p):
                pr = p.iloc[0]
                same = np.isclose(pr["area"], r["area"], equal_nan=True) and np.isclose(pr["prod"], r["prod"], equal_nan=True)
                print(f"  {y} {r['district']} {r['season']} [{src}]: stage 01 area {pr['area']:,.0f}, prod "
                      f"{pr['prod']:,.0f}, reported yield {pr['y_rep']} -> "
                      f"{'identical to the district file' if same else 'DIFFERS from the district file'}")
            elif src == "workbook":
                wb = workbook()
                wr = wb[(wb["Admin 2"] == r["district"]) & (wb["Year"] == ag)
                        & (wb["Season"] == r["season"]) & (wb["Source crop"].isin([crop, "Cotton", "Moong", "Tur", "Lentil"]))]
                if len(wr):
                    w0 = wr.iloc[0]
                    print(f"  {y} {r['district']} {r['season']} [workbook ag {ag}]: area {w0['Area Planted: ha']:,.0f}, "
                          f"prod {w0['Quantity Produced: MT']:,.0f}, reported yield {w0['Yield: MT/ha (Reported)']}")
                else:
                    print(f"  {y} {r['district']} {r['season']} [workbook ag {ag}]: no matching row")
            else:
                print(f"  {y} {r['district']} {r['season']}: no stage-01 row found")
            if crop.lower().split("(")[0] in ("coconut", "cotton", "jute", "mesta"):
                print("      note: this crop passes through convert_units (nuts or bales -> t)")
            if READ_RAW and src == "DES family":
                raw = raw_family(crop)
                if raw is None:
                    print("      raw: no family file for this crop")
                    continue
                dn = re.sub(r"\s*\([A-Z]{2}\)\s*$", "", r["district"]).lower()
                rr = raw[(raw["District"].astype(str).str.lower().str.strip() == dn)
                         & (raw["Year"].astype(str).str.startswith(str(ag)))
                         & (raw["Crop"].astype(str).str.lower().str.startswith(crop.lower()[:5]))]
                if len(rr):
                    print("      raw HTML rows:")
                    print("      " + rr.to_string(index=False).replace("\n", "\n      "))
                else:
                    print(f"      raw HTML: no row for {dn} {ag}")


def run_case(case):
    st = case["state"] or "all India"
    yrs = ", ".join(map(str, case["years"])) if case["years"] else "any year"
    display(Markdown(f"### {case['id']} — {case['crop']}, {st}"
                     f"{' (' + case['district'] + ')' if case['district'] else ''}, {yrs}\n\n"
                     f"*Observation:* {case['observation']}  \n*Kind:* {case['kind']}, "
                     f"showing {case['quantity']}"))
    rep = reproduce(case)
    print("STEP 1  reproduce in the viewer's terms ->", "REPRODUCED" if rep["reproduced"] else "NOT REPRODUCED")
    print("  " + rep["detail"].replace("\n", "\n  "))
    print("STEP 2  raw series")
    fig = plot_case(case, rep)
    plt.close(fig)
    # Shown from the saved PNG so the executed notebook carries the image under any
    # matplotlib backend (make notebooks runs with MPLBACKEND=Agg).
    display(Image(filename=str(FIG_DIR / f"{case['id']}.png"), width=1100))
    print("STEP 3  localise")
    localise(case, rep)
    print("STEP 4  checks")
    for ln in checks(case, rep):
        print("  " + ln)
    print("STEP 5  source")
    source_check(case, rep)
    print("STEP 6  verdict")
    if case["verdict"]:
        display(Markdown(f"**Verdict — {case['cls']} ({case['confidence']}%):** {case['verdict']}"
                         + (f"  \n*Note:* {case['note']}" if case["note"] else "")))
    else:
        print("  (no verdict written yet)")
    case["_reproduced"] = rep["reproduced"]
    return rep


# %% [markdown]
# ## 5. Every case

# %%
RESULTS = {}
for case in CASES:
    RESULTS[case["id"]] = run_case(case)

# %% [markdown]
# ## 6. Summary
#
# One row per case: whether the observation survived recomputation, and the stored
# verdict. This table is also written to `out/case_audit/verdicts.csv`.

# %%
summary = pd.DataFrame([{
    "id": c["id"], "crop": c["crop"], "state": c["state"] or "all India",
    "district": c["district"] or "", "years": " ".join(map(str, c["years"])) or "any",
    "kind": c["kind"], "reproduced": c.get("_reproduced"), "class": c["cls"],
    "verdict": c["verdict"], "confidence": c["confidence"], "note": c["note"],
} for c in CASES])
summary.to_csv(OUT / "verdicts.csv", index=False)
pd.set_option("display.max_colwidth", 120)
display(summary[["id", "crop", "state", "years", "kind", "reproduced", "class", "confidence"]])
print("unreproduced:", summary.loc[~summary["reproduced"].astype(bool), "id"].tolist())
print("without a verdict:", summary.loc[summary["verdict"] == "", "id"].tolist())
print("written:", OUT / "verdicts.csv")
