"""Canonical crop names and ordering for every figure and table.

WHY THIS EXISTS
---------------
The pipeline keys crops by a slug derived from the Ministry's name
(``Moong(Green Gram)`` -> ``moonggreen_gram``, ``Peas & beans (Pulses)`` ->
``peas__beans_pulses``). Those slugs leaked into printed figures as axis labels
and panel titles, and each figure ordered crops its own way (alphabetical slug in
the ICRISAT grids, Kharif share in the FAOSTAT grid), so the same crop sat in a
different place in every figure. This module is the one place that says what a
crop is called on a page and where it sits in a grid.

Data only -- no matplotlib here. Style lives in ``_plot_config.py``.

WHAT A USER MIGHT EDIT
----------------------
- ``CROP_DISPLAY``  the printed name of a crop. Change it here and every figure
                    and the generated tables follow.
- ``CROP_GROUPS``   the order of groups and of crops within them. This is the
                    order used by every multi-crop figure (``CROP_ORDER``).
- ``ICRISAT_CROPS`` which crops ICRISAT carries. Drives ``comparison_grid_order``
                    so the ICRISAT and FAOSTAT grids put shared crops in the
                    same panels and append FAOSTAT-only crops afterwards.

``SOURCE_TO_SLUG`` mirrors ``out/05_model_inputs/crop_lookup.csv`` and is checked
against it by ``tests/test_crops.py``; do not edit it by hand.
"""

from __future__ import annotations

# --- Printed names -------------------------------------------------------------
# slug -> name as it should appear on a figure or in a table. Sentence case, the
# Indian name first where an English reader may not know it.
CROP_DISPLAY = {
    # cereals
    "rice": "Rice",
    "wheat": "Wheat",
    "maize": "Maize",
    "jowar": "Sorghum (jowar)",
    "bajra": "Pearl millet (bajra)",
    "ragi": "Finger millet (ragi)",
    "barley": "Barley",
    "small_millets": "Small millets",
    "other_cereals": "Other cereals",
    # pulses
    "gram": "Chickpea (gram)",
    "arhartur": "Pigeon pea (arhar)",
    "moonggreen_gram": "Mung bean (moong)",
    "urad": "Black gram (urad)",
    "masoor": "Lentil (masoor)",
    "peas__beans_pulses": "Peas and beans",
    "cowpealobia": "Cowpea (lobia)",
    "horsegram": "Horse gram",
    "khesari": "Grass pea (khesari)",
    "moth": "Moth bean",
    "guar_seed": "Guar",
    "other_pulses": "Other pulses",
    # oilseeds
    "groundnut": "Groundnut",
    "rapeseed_mustard": "Rapeseed & mustard",
    "soyabean": "Soybean",
    "sesamum": "Sesame (sesamum)",
    "castor_seed": "Castor",
    "linseed": "Linseed",
    "safflower": "Safflower",
    "niger_seed": "Niger seed",
    # fibres, sugar, stimulants
    "cottonlint": "Cotton (lint)",
    "jute": "Jute",
    "mesta": "Mesta",
    "sannhamp": "Sunn hemp",
    "sugarcane": "Sugarcane",
    "tobacco": "Tobacco",
    # roots, tubers, fruit, plantation
    "potato": "Potato",
    "sweet_potato": "Sweet potato",
    "tapioca": "Cassava (tapioca)",
    "onion": "Onion",
    "banana": "Banana",
    "coconut": "Coconut",
    "arecanut": "Arecanut",
    "cashewnut": "Cashew",
    # spices
    "dry_chillies": "Dry chillies",
    "garlic": "Garlic",
    "ginger": "Ginger",
    "turmeric": "Turmeric",
    "coriander": "Coriander",
    "black_pepper": "Black pepper",
    "cardamom": "Cardamom",
}

# --- Grouping and order --------------------------------------------------------
# Group order, then crop order within each group. This is THE order for any
# figure that shows several crops. Major crops first within each group.
CROP_GROUPS = {
    "Cereals": ["rice", "wheat", "maize", "jowar", "bajra", "ragi", "barley",
                "small_millets", "other_cereals"],
    "Pulses": ["gram", "arhartur", "moonggreen_gram", "urad", "masoor",
               "peas__beans_pulses", "cowpealobia", "horsegram", "khesari", "moth",
               "guar_seed", "other_pulses"],
    "Oilseeds": ["groundnut", "rapeseed_mustard", "soyabean", "sesamum",
                 "castor_seed", "linseed", "safflower", "niger_seed"],
    "Fibres, sugar, tobacco": ["cottonlint", "jute", "mesta", "sannhamp",
                               "sugarcane", "tobacco"],
    "Roots, fruit, plantation": ["potato", "sweet_potato", "tapioca", "onion",
                                 "banana", "coconut", "arecanut", "cashewnut"],
    "Spices": ["dry_chillies", "garlic", "ginger", "turmeric", "coriander",
               "black_pepper", "cardamom"],
}

#: Every slug, in figure order.
CROP_ORDER: list[str] = [slug for group in CROP_GROUPS.values() for slug in group]

#: slug -> group name.
CROP_GROUP_OF = {slug: group for group, slugs in CROP_GROUPS.items() for slug in slugs}

# --- The Ministry's names ------------------------------------------------------
# DES "Source crop" -> slug. Mirrors out/05_model_inputs/crop_lookup.csv (stage
# 05 derives the slug; this is a copy so figures that read source-named files,
# such as the FAOSTAT notebook, can join the same grid). Checked by a test.
SOURCE_TO_SLUG = {
    "Arecanut": "arecanut",
    "Arhar/Tur": "arhartur",
    "Bajra": "bajra",
    "Banana": "banana",
    "Barley": "barley",
    "Black pepper": "black_pepper",
    "Cardamom": "cardamom",
    "Cashewnut": "cashewnut",
    "Castor seed": "castor_seed",
    "Coconut": "coconut",
    "Coriander": "coriander",
    "Cotton(lint)": "cottonlint",
    "Cowpea(Lobia)": "cowpealobia",
    "Dry chillies": "dry_chillies",
    "Garlic": "garlic",
    "Ginger": "ginger",
    "Gram": "gram",
    "Groundnut": "groundnut",
    "Guar seed": "guar_seed",
    "Horse-gram": "horsegram",
    "Jowar": "jowar",
    "Jute": "jute",
    "Khesari": "khesari",
    "Linseed": "linseed",
    "Maize": "maize",
    "Masoor": "masoor",
    "Mesta": "mesta",
    "Moong(Green Gram)": "moonggreen_gram",
    "Moth": "moth",
    "Niger seed": "niger_seed",
    "Onion": "onion",
    "Other Cereals": "other_cereals",
    "Other Pulses": "other_pulses",
    "Peas & beans (Pulses)": "peas__beans_pulses",
    "Potato": "potato",
    "Ragi": "ragi",
    "Rapeseed &Mustard": "rapeseed_mustard",
    "Rice": "rice",
    "Safflower": "safflower",
    "Sannhamp": "sannhamp",
    "Sesamum": "sesamum",
    "Small millets": "small_millets",
    "Soyabean": "soyabean",
    "Sugarcane": "sugarcane",
    "Sweet potato": "sweet_potato",
    "Tapioca": "tapioca",
    "Tobacco": "tobacco",
    "Turmeric": "turmeric",
    "Urad": "urad",
    "Wheat": "wheat",
}
SLUG_TO_SOURCE = {slug: name for name, slug in SOURCE_TO_SLUG.items()}

# --- Reference datasets --------------------------------------------------------
#: Crops the ICRISAT apportioned database carries (the keys of fig06's
#: CROP_MAPPING). Shared crops take the first panels of every comparison grid.
ICRISAT_CROPS = [
    "rice", "wheat", "jowar", "bajra", "maize", "ragi", "barley",
    "arhartur", "groundnut", "sesamum", "rapeseed_mustard", "safflower",
    "castor_seed", "linseed", "soyabean", "sugarcane", "cottonlint",
    "potato", "onion",
]


def display(slug: str) -> str:
    """Printed name for a slug; the slug itself if unknown, so nothing crashes."""
    return CROP_DISPLAY.get(slug, slug)


def ordered(slugs) -> list[str]:
    """The given slugs in canonical figure order (unknown slugs last, alphabetical)."""
    rank = {s: i for i, s in enumerate(CROP_ORDER)}
    return sorted(set(slugs), key=lambda s: (rank.get(s, len(rank)), s))


def comparison_grid_order(slugs) -> list[str]:
    """Panel order for the ICRISAT and FAOSTAT comparison grids.

    Crops ICRISAT carries come first, in canonical order, so a crop occupies the
    same panel in the ICRISAT figures and in the FAOSTAT figure; crops only one
    source has follow, in canonical order. Pass the crops the figure actually has.
    """
    present = set(slugs)
    shared = [s for s in ordered(ICRISAT_CROPS) if s in present]
    rest = [s for s in ordered(present) if s not in ICRISAT_CROPS]
    return shared + rest
