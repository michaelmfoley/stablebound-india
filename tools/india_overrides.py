"""India-specific name-matching overrides.

This is the country-specific knowledge that has to come from the researcher.
The package itself stays out of the matching business; this file encodes
India's accumulated experience with district name variants -- spellings the
statistics use that the lineage does not ("Kutch"/"Kachchh"), and renames the
lineage records under the older name ("Mysuru"/"Mysore").

Homonyms -- one name, two states -- have no dict here: the shapefile carries a
`state` column and the matcher resolves them from it. See the note at the foot
of this file.
"""

from __future__ import annotations

# Shapefile name (normalized) → snapshot name.
# Common India spelling variants and renames.
MANUAL_OVERRIDES = {
    "beed": "Bid",
    "bengaluru urban": "Bangalore",
    "cooch behar": "Koch Bihar",
    "dahod": "Dohad",
    "dang": "The Dangs",
    "dindigul": "Dindigul Anna",
    "dr b r ambedkar konaseema": "Konaseema",
    "b r ambedkar konaseema": "Konaseema",
    "east champaran": "Purba Champaran",
    "east delhi": "East",
    "east singhbhum": "Purbi Singhbhum",
    "hooghly": "Hugli",
    "howrah": "Haora",
    "kutch": "Kachchh",
    "lakhimpur kheri": "Kheri",
    "medchalmalkajgiri": "Medchal-Malkajgiri",
    "mumbai city": "Mumbai",
    "mysuru": "Mysore",
    "ntr": "NT Rama Rao",
    "north 24 parganas": "North Twenty Four Parganas",
    "north delhi": "North",
    "north east delhi": "North East",
    "north west delhi": "North West",
    "poonch": "Punch",
    "puducherry": "Pondicherry U.T.",
    "south 24 parganas": "South Twenty Four Parganas",
    "south delhi": "South",
    "south east delhi": "South East",
    "south west delhi": "South West",
    "uttar bastar kanker": "Kanker",
    "west champaran": "Pashchim Champaran",
    "west delhi": "West",
    "west singhbhum": "Pashchimi Singhbhum",
    "raigad": "Raigarh",
    "central delhi": "Central",         # sibling of "east delhi": "East" etc.
    "chhatrapati sambhajinagar": "Aurangabad",
}


# Homonyms -- districts whose name is shared across states (two Hamirpurs, two
# Pratapgarhs, two Balrampurs, two Raigarhs, two Aurangabads, Delhi's North and
# South) -- have no override here. The published shapefile carries a `state`
# column (built by prepare_geolocet.py from the official 2021 state boundaries),
# and `propose_shapefile_mapping(coarse_column="state")` resolves each by exact
# name+state match.
#
# Overrides keyed on feature index are not used: any edit that reorders or
# filters the shapefile would silently repoint one at a different district --
# wrong id, no error, no warning. If a shapefile arrives without a usable state
# column, add the column; do not add index-keyed overrides.
