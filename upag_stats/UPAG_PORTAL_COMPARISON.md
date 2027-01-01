# The UPAG portal and the DES district tables

The Ministry of Agriculture has moved publication of district crop statistics to the
Unified Portal for Agricultural Statistics (UPAG, <https://www.upag.gov.in/>). This
release is built from the older DES district tables. Both portals carry the same
underlying DES statistics, so where they overlap they should agree; this note reports how
well they do over agricultural years 2013-14 to 2022-23, because UPAG is where a version
2.0 of this dataset would have to come from.

Nothing here is applied to the released product. Reproduce with

```sh
python analysis/upag_portal_comparison.py
```

which writes `out/analysis/upag_portal_comparison/`, including `summary.json`; the UPAG downloads it reads
are in `upag_stats/`.

## Where they overlap, they agree

Matched on (state, district, crop, season, agricultural year), comparing planted area:

```
96,513  area cells matched
 99.29% agree within 0.5%
   688  differ
+0.32%  difference in total matched planted area
```

The comparison is keyed on the agricultural year (`Source Year` in the intermediates),
because the released `Year` is the harvest year and puts Rabi and Summer one year later
than UPAG's labels. Comparing on `Year` by mistake drops the agreement to about 60%, all of
it Rabi and Summer.

## What UPAG does not publish

**Crops.** UPAG carries 30 real crops (plus seven aggregate rows — `Cereals`, `Total Food
Grains`, `Total Pulses`, `Nutri/Coarse Cereals`, `Shree Anna /Nutri Cereals`, `Total Oil
Seeds`, `Jute & Mesta` — that must be excluded or they double-count) against this record's
50. Twenty-one crops here are absent from UPAG entirely, essentially all horticulture and
spices: arecanut, banana, black pepper, cardamom, cashewnut, coconut, coriander,
cowpea (lobia), dry chillies, garlic, ginger, horse-gram, khesari, moth, onion, other
cereals, peas & beans (pulses), potato, sweet potato, tapioca, turmeric. Sunflower is the
one crop UPAG has that this record does not. About 48,600 cells here are on crops UPAG
does not publish.

**Seasons.** UPAG publishes Kharif, Rabi and Summer (plus a Total). This record carries
Autumn, Winter and Whole Year as well; about 33,800 cells sit in those seasons. Autumn and
Winter matter for eastern rice, and Whole Year carries the perennials. UPAG folds Autumn
into Kharif and Winter into Rabi for agricultural years up to 2022-23 — verified exactly,
in 100% of 84,376 comparable cells — and from 2023-24 the DES tables themselves drop
Autumn and Winter. For rice, eight of the ten states that used them now file them as Kharif,
but Tamil Nadu and Kerala file their Winter rice as Rabi. That taxonomy change is why this release stops at harvest
year 2022 (see `docs/RUNNING_PIPELINE.md` §6).

**Years.** UPAG runs to agricultural year 2024-25; the DES district tables stop earlier,
and the 2021-22 to 2024-25 rows in this record come from a DES workbook downloaded through
UPAG. More recent years are the argument for migrating.

**Naming.** UPAG districts carry no state suffix (`Amritsar` rather than `Amritsar (PB)`),
several crops are spelt differently (`Castorseed`/`Castor seed`, `Soybean`/`Soyabean`,
`Cotton`/`Cotton(lint)`), and UPAG uses the newer DES crop vocabulary throughout (`Tur`,
`Moong`, `Lentil` where the older tables say `Arhar/Tur`, `Moong(Green Gram)`, `Masoor`).
Those are the same crops and share a CPCv2 code; stage 02b merges them.

## The 688 disagreements

Two clusters, and neither is rounding.

**Rice in Meghalaya, Mizoram and Tripura** (204 cells, UPAG larger in all of them, median
ratio 3.5) is season aggregation, not a difference in the crop: these are states where
Autumn and Winter rice dominate, so this record's Kharif against UPAG's Kharif-plus-Autumn
is not like for like. Compared as `UPAG Kharif == Kharif + Autumn` and `UPAG Rabi == Rabi
+ Winter`, the two sources agree.

**Moong (green gram) in the northwest** (440 cells: 432 across Gujarat, Haryana,
Himachal Pradesh, Jammu & Kashmir, Punjab, Rajasthan and Uttarakhand, plus four each in
Telangana and West Bengal; UPAG larger in 82%, median ratio 1.13) is a genuine, decade-long
divergence, not a 2021-22 revision. Whatever DES changed about moong accounting applies to
the whole overlap. It is the one substantive disagreement that survives like-for-like
comparison.

The remaining 44 differing cells are scattered across wheat, bajra, arhar/tur, maize, rapeseed
& mustard, gram, sesamum and sugarcane; 89 of the 688 differ by 5% or less and are
consistent with ordinary revision.

## What a version 2.0 would need to decide

Migrating to UPAG buys more recent years and an actively maintained source. It costs 21
crops and three seasons, and means re-expressing one side of the 2023 taxonomy change in
the other's terms. A hybrid — UPAG for the crops and seasons it publishes, the DES tables
for the rest — keeps coverage but puts two vintages in one product, with the moong
disagreement on the seam. `archive/pipeline/02c_merge_upag.py` is where
that work would start.
