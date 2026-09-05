"""Read the DES 2021-24 workbook into this dataset's schema.

WHAT THIS IS
------------
The historical crop tables that stage 01 parses stop partway through. The recent
years arrive separately, as one Excel workbook covering agricultural years
2021-22 to 2023-24, in a different shape and a different vocabulary. This module
turns that workbook into rows that look like stage 01's.

THE SHAPE OF THE WORKBOOK
-------------------------
Six header rows to skip, then State / District / Crop / Season followed by three
years x three metrics as columns:

    State  District  Crop  Season  Area_2021-22 .. Yield_2023-24

State, District and Crop are written once per block and blank on continuation
rows, so they need forward-filling before anything else.

WHAT THE TRANSFORM DOES, IN ORDER
---------------------------------
    read_des_data            skip the headers, name the 13 columns
    forward_fill_hierarchy   fill the blank State/District/Crop cells downward
    filter_data              drop 'Total' seasons and 5 aggregate crop categories
    reshape_to_long          wide -> long, one row per year
    apply_transformations    units, names, abbreviations, metadata
    format_output            select and order the 24 output columns

YEAR CONVENTION — IMPORTANT
---------------------------
This module leaves ``Year`` as the agricultural START year, which is what the
workbook itself reports. It is NOT the harvest year this dataset publishes.

The de-duplication in ``_combine.py`` compares seasons that have different harvest offsets — new
``Rabi`` against old ``Winter``, offsets 1 and 0 — so the two sides only line up
in agricultural-year space. Converting to harvest years before that comparison
would silently stop it recognising duplicates. Stage 02 converts once, at the
end, via ``_standardize.get_period_dates``.

For the same reason the ``Start Period`` / ``End Period`` this module computes are
provisional: stage 02 recomputes them from the harvest-year rule and overwrites
every row. They are produced here only so the column set matches.
"""

from __future__ import annotations

import pandas as pd

# ---------------------------------------------------------------------------
# Lookup tables, copied verbatim from transform_des_data.py. See the note above.
# ---------------------------------------------------------------------------

ABBR_MAP = {
    'Andhra Pradesh': '(AP)',
    'Arunachal Pradesh': '(AR)',
    'Assam': '(AS)',
    'Bihar': '(BR)',
    'Chhattisgarh': '(CG)',
    'Goa': '(GA)',
    'Gujarat': '(GJ)',
    'Haryana': '(HR)',
    'Himachal Pradesh': '(HP)',
    'Jharkhand': '(JH)',
    'Jammu and Kashmir': '(JK)',
    'Karnataka': '(KA)',
    'Kerala': '(KL)',
    'Madhya Pradesh': '(MP)',
    'Maharashtra': '(MH)',
    'Manipur': '(MN)',
    'Meghalaya': '(ML)',
    'Mizoram': '(MZ)',
    'Nagaland': '(NL)',
    'Odisha': '(OD)',
    'Punjab': '(PB)',
    'Rajasthan': '(RJ)',
    'Sikkim': '(SK)',
    'Tamil Nadu': '(TN)',
    'Telangana': '(TG)',
    'Tripura': '(TR)',
    'Uttar Pradesh': '(UP)',
    'Uttarakhand': '(UK)',
    'West Bengal': '(WB)',
    'Andaman and Nicobar Islands': '(AN)',
    'Andaman And Nicobar Islands': '(AN)',
    'Chandigarh': '(CH)',
    'The Dadra & Nagar Haveli and Daman and Diu': '(DD)',
    'The Dadra and Nagar Haveli and Daman and Diu': '(DD)',
    'Dadra and Nagar Haveli and Daman and Diu': '(DD)',
    'Dadra and Nagar Haveli': '(DN)',
    'Daman and Diu': '(DA)',
    'Delhi': '(DL)',
    'Ladakh': '(LA)',
    'Lakshadweep': '(LD)',
    'Puducherry': '(PY)'
}

DISTRICT_MAPPING = {
    '24 Paraganas North (WB)': 'North Twenty-Four Paraganas (WB)',
    '24 Paraganas South (WB)': 'South Twenty-Four Paraganas (WB)',
    '24 paraganas north (WB)': 'North Twenty-Four Paraganas (WB)',
    '24 paraganas south (WB)': 'South Twenty-Four Paraganas (WB)',
    'Ahmadabad (GJ)': 'Ahmedabad (GJ)',
    'Allahabad (UP)': 'Prayagraj (UP)',
    'Anugul (OD)': 'Angul (OD)',
    'Baghpat (UP)': 'Bagpat (UP)',
    'Bellary (KA)': 'Ballari (KA)',
    'Badgam (JK)': 'Budgam (JK)',
    'Baleshwar (OD)': 'Balasore (OD)',
    'Balrampur (CG)': 'Balrampur-Ramanujganj (CG)',
    'Bandipora (JK)': 'Bandipore (JK)',
    'Banas Kantha (GJ)': 'Banaskantha (GJ)',
    'Banas kantha (GJ)': 'Banaskantha (GJ)',
    'Bangalore Rural (KA)': 'Bengaluru Rural (KA)',
    'Barabanki (UP)': 'Bara Banki (UP)',
    'Baramulla (JK)': 'Baramula (JK)',
    'Belgaum (KA)': 'Belagavi (KA)',
    'Bhadradri (TG)': 'Bhadradri Kothagudem (TG)',
    'Charki Dadri (HR)': 'Charkhi Dadri (HR)',
    'Chhotaudepur (GJ)': 'Chhota Udaipur (GJ)',
    'Coochbehar (WB)': 'Koch Bihar (WB)',
    'Dakshin Kannad (KA)': 'Dakshina Kannada (KA)',
    'Dang (GJ)': 'Dangs (GJ)',
    'Davangere (KA)': 'Davanagere (KA)',
    'Deogarh (OD)': 'Debagarh (OD)',
    'Devbhumi dwarka (GJ)': 'Devbhumi Dwarka (GJ)',
    'Dinajpur Dakshin (WB)': 'Dakshin Dinajpur (WB)',
    'Dinajpur Uttar (WB)': 'Uttar Dinajpur (WB)',
    'Dohad (GJ)': 'Dahod (GJ)',
    'East Singhbum (JH)': 'Purba Singhbhum (JH)',
    'Faizabad (UP)': 'Ayodhya (UP)',
    'Firozepur (PB)': 'Firozpur (PB)',
    'Ganganagar (RJ)': 'Sri Ganganagar (RJ)',
    'Gariyaband (CG)': 'Gariaband (CG)',
    'Geyzing (SK)': 'Gyalshing (SK)',
    'Gondia (MH)': 'Gondiya (MH)',
    'Gulbarga (KA)': 'Kalaburagi (KA)',
    'Jagatsinghapur (OD)': 'Jagatsinghpur (OD)',
    'Jagitial (TG)': 'Jagtial (TG)',
    'Jajapur (OD)': 'Jajpur (OD)',
    'Jangoan (TG)': 'Jangaon (TG)',
    'Jayashankar (TG)': 'Jayashankar Bhupalpally (TG)',
    'Jogulamba (TG)': 'Jogulamba Gadwal (TG)',
    'Kadapa (AP)': 'YSR Kadapa (AP)',
    'Kaimur (Bhabua) (BR)': 'Kaimur (BR)',
    'Kamrup Rural (AS)': 'Kamrup (AS)',
    'Kamrup Metro (AS)': 'Kamrup Metropolitan (AS)',
    'Kanniyakumari (TN)': 'Kanyakumari (TN)',
    'Kanpur nagar (UP)': 'Kanpur Nagar (UP)',
    'Kasaragod (KL)': 'Kasargod (KL)',
    'Khairgarh Chhuikhadan Gandai (CG)': 'Khairagarh (CG)',
    'Kheri (UP)': 'Lakhimpur Kheri (UP)',
    'Komaram Bheem Asifabad (TG)': 'Kumuram Bheem Asifabad (TG)',
    'Korea (CG)': 'Koriya (CG)',
    'Kushi Nagar (UP)': 'Kushinagar (UP)',
    'Lahul And Spiti (HP)': 'Lahaul and Spiti (HP)',
    'Lahul and spiti (HP)': 'Lahaul and Spiti (HP)',
    'Leh Ladakh (LA)': 'Leh (LA)',
    'Leh Ladakh (JK)': 'Leh (LA)',
    'Leparada (AR)': 'Lepa Rada (AR)',
    'Maldah (WB)': 'Malda (WB)',
    'Manendragarh Chirimiri Bharatpur (CG)': 'Manendragarh (CG)',
    'Medchal (TG)': 'Medchal-Malkajgiri (TG)',
    'Medinipur East (WB)': 'Purba Medinipur (WB)',
    'Medinipur West (WB)': 'Paschim Medinipur (WB)',
    'Mewat (HR)': 'Nuh (HR)',
    # Retarget 2026-09-03, matching _standardize.district_fix: the old target
    # 'Mohla-Manpur (CG)' matched no lineage unit, leaving the district
    # unmatched for every year it reports.
    'Mohla Manpur Ambagarh Chouki (CG)': 'Mohla-Manpur-Ambagarh (CG)',
    'Mohla-Manpur (CG)': 'Mohla-Manpur-Ambagarh (CG)',
    'Muktsar (PB)': 'Sri Muktsar Sahib (PB)',
    'Mumbai (MH)': 'Mumbai City (MH)',
    'Mumbai suburban (MH)': 'Mumbai Suburban (MH)',
    'Muzaffarpur (BR)': 'Muzzafarpur (BR)',
    'Narayanapet (TG)': 'Narayanpet (TG)',
    'Nawanshahr (PB)': 'Shahid Bhagat Singh Nagar (PB)',
    'North And Middle Andaman (AN)': 'North and Middle Andaman (AN)',
    'North Twenty-four Paraganas (WB)': 'North Twenty-Four Parganas (WB)',
    'Ntr (AP)': 'NT Rama Rao (AP)',
    'Nuiland (NL)': 'Niuland (NL)',
    'Pakke Kessang (AR)': 'Pakke Kesang (AR)',
    'Panch Mahals (GJ)': 'Panchmahal (GJ)',
    'Pashchim Champaran (BR)': 'Paschim Champaran (BR)',
    'Pondicherry (PY)': 'Puducherry (PY)',
    'Purbi Champaran (BR)': 'Purba Champaran (BR)',
    'Rae Bareli (UP)': 'Raebareli (UP)',
    'Rajanna (TG)': 'Rajanna Sircilla (TG)',
    'Rajauri (JK)': 'Rajouri (JK)',
    'Rangareddi (TG)': 'Ranga Reddy (TG)',
    'Ri Bhoi (ML)': 'Ri-Bhoi (ML)',
    'S.A.S Nagar (PB)': 'Sahibzada Ajit Singh Nagar (PB)',
    'Sabar Kantha (GJ)': 'Sabarkantha (GJ)',
    'Sahebganj (JH)': 'Sahibganj (JH)',
    'Siaha (MZ)': 'Saiha (MZ)',
    'Sakti (CG)': 'Shakti (CG)',
    'Sant Kabeer Nagar (UP)': 'Sant Kabir Nagar (UP)',
    'Sant Ravidas Nagar (UP)': 'Bhadohi (UP)',
    'Saraikela Kharsawan (JH)': 'Seraikela Kharsawan (JH)',
    'Sarangarh Bilaigarh (CG)': 'Sarangarh-Bilaigarh (CG)',
    'Sepahijala (TR)': 'Sipahijala (TR)',
    'Shimoga (KA)': 'Shivamogga (KA)',
    'Siddharth nagar (UP)': 'Siddharth Nagar (UP)',
    'Sonepur (OD)': 'Subarnapur (OD)',
    'South Salmara Mancachar (AS)': 'South Salmara-Mankachar (AS)',
    'South Twenty-four Paraganas (WB)': 'South Twenty-Four Parganas (WB)',
    # Retarget 2026-09-03: 'Nellore' is the PRE-2008 name and resolves to
    # IN.ADM2.00017, which the 2022 split retired; 2024 then dropped as
    # "no_ancestor". See _standardize.district_fix for the full note.
    'Spsr Nellore (AP)': 'Sri Potti Sriramulu Nellore (AP)',
    'The Nilgiris (TN)': 'Nilgiris (TN)',
    'Thenkasi (TN)': 'Tenkasi (TN)',
    'Thiruvallur (TN)': 'Tiruvallur (TN)',
    'Tirupathur (TN)': 'Tirupattur (TN)',
    'Udam Singh Nagar (UK)': 'Udham Singh Nagar (UK)',
    'Uttar Kashi (UK)': 'Uttarkashi (UK)',
    'Vijayanagar (KA)': 'Vijayanagara (KA)',
    'Visakhapatanam (AP)': 'Visakhapatnam (AP)',
    'West Singhbhum (JH)': 'Paschim Singhbhum (JH)',
    'West karbi anglong (AS)': 'West Karbi Anglong (AS)',
    'Yadadri (TG)': 'Yadadri Bhuvanagiri (TG)',
    'Yadgir (KA)': 'Yadagiri (KA)',
    'Yamunanagar (HR)': 'Yamuna Nagar (HR)',
    'nan': 'NA'
}

SEASON_DATES = {
    'Summer': {'start_month': 3, 'start_day': 15, 'end_month': 5, 'end_day': 31},
    'Winter': {'start_month': 12, 'start_day': 15, 'end_month': 3, 'end_day': 15},
    'Rabi': {'start_month': 10, 'start_day': 1, 'end_month': 1, 'end_day': 31},
    'Kharif': {'start_month': 6, 'start_day': 1, 'end_month': 9, 'end_day': 30},
    'Autumn': {'start_month': 9, 'start_day': 1, 'end_month': 10, 'end_day': 31},
    'Whole Year': {'start_month': 1, 'start_day': 1, 'end_month': 12, 'end_day': 31}
}

EXCLUDE_CROPS = [
    'Cereals', 'Total Food Grains', 'Total Pulses', 
    'Nutri/Coarse Cereals', 'Shree Anna /Nutri Cereals'
]

CROP_NAME_MAPPING = {
    'Small Millets': 'Small millets',  # Match existing capitalization
}

#: The three agricultural years the workbook covers, and the column suffixes used
#: for each. Hardcoded because the workbook's header layout is hardcoded too —
#: a fourth year would need read_des_data's column list extended to match.
WORKBOOK_YEARS = ['2021-22', '2022-23', '2023-24']

#: The 24 output columns, in order. Must match stage 01's schema exactly, or the
#: concat in _combine.py produces a ragged frame.
#: NOTE 'Source Year' is deliberately ABSENT — the legacy transform did not emit
#: it, and stage 02 reconstructs it from Year afterwards. Adding it here would
#: change the combined file's column set.
OUTPUT_COLUMNS = [
    'Data Source Organization', 'Data Source Document', 'Publication Name',
    'Survey Type', 'Country', 'Zone', 'FNID', 'Admin 1', 'Admin 2',
    'Admin 3', 'Admin 4', 'Year', 'Start Period', 'Season', 'End Period',
    'Crop', 'Dominant Production System', 'Area Planted: ha',
    'Area Harvested: ha', 'Yield: MT/ha (Reported)', 'Yield: MT/ha (Calculated)',
    'Quantity Produced: MT', 'Contributions by', 'Source crop',
]

#: Provenance stamped onto every workbook row, so a user can tell where a value
#: came from without consulting the paper.
ROW_PROVENANCE = {
    'Data Source Organization': 'MoA & FW, India',
    'Data Source Document': 'Official agricultural statistics, India, crop',
    'Publication Name': ('https://www.upag.gov.in/dash-reports/'
                         'desdistrictwisecompletedatasetreport, '
                         'accessed February 2026, India'),
    'Survey Type': 'crop_final',
    'Country': 'IN',
    'Dominant Production System': 'All (PS)',
    'Contributions by': 'Harvard',
}

#: Columns the workbook has no value for, but which the schema requires.
EMPTY_COLUMNS = ['Zone', 'FNID', 'Admin 3', 'Admin 4', 'Crop', 'Area Harvested: ha']


def get_period_dates(row):
    """Provisional season window for one workbook row.

    PROVISIONAL: stage 02 overwrites both columns from the harvest-year rule in
    ``_standardize.get_period_dates``. Kept so the column set is complete before
    the combine, and so a row with an unrecognised season still carries something.

    An unrecognised season yields empty strings rather than raising — the workbook
    is a source file and a new season label there is data, not a bug.
    """
    year = int(row['Year'])
    season = row['Season'].strip().title()

    if season not in SEASON_DATES:
        return pd.Series({'Start Period': '', 'End Period': ''})

    season_info = SEASON_DATES[season]
    start_date = pd.Timestamp(year=year, month=season_info['start_month'],
                              day=season_info['start_day']).strftime('%-m/%-d/%Y')

    # Winter and Rabi run past 31 December, so their end date falls in the next
    # calendar year. Detected by the end month being EARLIER than the start month.
    crosses_new_year = (season in ('Winter', 'Rabi')
                        and season_info['end_month'] < season_info['start_month'])
    end_year = year + 1 if crosses_new_year else year
    end_date = pd.Timestamp(year=end_year, month=season_info['end_month'],
                            day=season_info['end_day']).strftime('%-m/%-d/%Y')

    return pd.Series({'Start Period': start_date, 'End Period': end_date})


def read_des_data(filepath):
    """Read the workbook, skipping its six header rows and naming the columns.

    The names are assigned positionally rather than read from the sheet: the
    header is a merged multi-row block that pandas cannot parse into single
    labels, so the column ORDER is the contract with the file.
    """
    workbook = pd.read_excel(filepath, skiprows=6)
    workbook.columns = [
        'State', 'District', 'Crop', 'Season',
        'Area_2021-22', 'Area_2022-23', 'Area_2023-24',
        'Production_2021-22', 'Production_2022-23', 'Production_2023-24',
        'Yield_2021-22', 'Yield_2022-23', 'Yield_2023-24',
    ]
    return workbook


def forward_fill_hierarchy(df):
    """Fill the blank State/District/Crop cells downward.

    The workbook writes each label once at the top of its block and leaves the
    continuation rows blank, the way a person formats a table to be read. Without
    this every row but the first in each block loses its identity.
    """
    df = df.copy()
    df['State'] = df['State'].ffill()
    df['District'] = df['District'].ffill()
    df['Crop'] = df['Crop'].ffill()
    return df


def filter_data(df):
    """Drop the rows that are sums of other rows.

    Two kinds, and keeping either would double-count:
      * ``Season == 'Total'``  — the annual rollup of the seasons beside it
      * five aggregate crop categories (Cereals, Total Pulses, ...) listed in
        EXCLUDE_CROPS, each the sum of individual crops also present
    """
    df = df.copy()
    df = df[df['Season'] != 'Total']
    df = df[~df['Crop'].isin(EXCLUDE_CROPS)]
    return df


def reshape_to_long(df):
    """Wide to long: three year-columns per metric become three rows.

    Emits ``Source Year`` as the "2021-22" label. That label is what stage 02
    later uses to derive the harvest year, so it must survive this step even
    though format_output drops it from the final column list.
    """
    per_year = []
    for year in WORKBOOK_YEARS:
        year_rows = df[['State', 'District', 'Crop', 'Season']].copy()
        year_rows['Source Year'] = year
        year_rows['Area (Hectare)'] = df[f'Area_{year}']
        year_rows['Production (Tonnes)'] = df[f'Production_{year}']
        year_rows['Yield (kg/ha)'] = df[f'Yield_{year}']
        per_year.append(year_rows)

    long_form = pd.concat(per_year, ignore_index=True)
    # A crop absent in one of the three years leaves all three metrics null for
    # that year. Dropping only the all-null rows keeps a genuine zero.
    long_form = long_form.dropna(
        subset=['Area (Hectare)', 'Production (Tonnes)', 'Yield (kg/ha)'], how='all')
    return long_form


def apply_transformations(df):
    """Convert units, normalise names, and stamp the metadata columns."""
    df = df.copy()

    # The workbook reports yield in kg/ha; this dataset uses tonnes (MT)/ha.
    df['Yield: MT/ha (Reported)'] = (df['Yield (kg/ha)'] / 1000).round(2)
    df['Area Planted: ha'] = pd.to_numeric(df['Area (Hectare)'], errors='coerce').round(2)
    df['Quantity Produced: MT'] = pd.to_numeric(df['Production (Tonnes)'],
                                                errors='coerce').round(2)
    # Recomputed rather than trusted: a reported yield that disagrees with
    # production/area is one of the signals the cross-validation looks for.
    df['Yield: MT/ha (Calculated)'] = (df['Quantity Produced: MT']
                                       / df['Area Planted: ha']).round(2)

    # Agricultural START year, not the harvest year — see the module docstring.
    df['Year'] = df['Source Year'].str.split('-').str[0].astype(int)
    df['Source Year'] = df['Source Year'].apply(lambda label: label[:4] + '-' + label[-2:])

    df['State'] = df['State'].str.title()
    df['District'] = df['District'].str.title()

    # Districts are identified as "Name (XX)" throughout this dataset, because
    # district names are not unique across states. The workbook gives the state
    # separately, so the suffix is appended here.
    df['Admin 2'] = df.apply(
        lambda row: f"{row['District']} {ABBR_MAP.get(row['State'], '')}".strip(), axis=1)
    # Then reconcile spelling against the historical tables' vocabulary.
    df['Admin 2'] = df['Admin 2'].replace(DISTRICT_MAPPING)

    df['Season'] = df['Season'].str.strip().str.title()
    df[['Start Period', 'End Period']] = df.apply(get_period_dates, axis=1)

    df['Admin 1'] = df['State']
    df['Source crop'] = df['Crop'].replace(CROP_NAME_MAPPING)

    for column, value in ROW_PROVENANCE.items():
        df[column] = value
    for column in EMPTY_COLUMNS:
        df[column] = ''
    return df


def format_output(df):
    """Select the 24 schema columns and sort into a deterministic order.

    The sort is what makes this reproducible: without it the row order depends on
    the workbook's internal ordering, and the combined file's bytes would change
    between runs even with identical inputs.
    """
    df = df[OUTPUT_COLUMNS].copy()
    df = df.sort_values(['Admin 1', 'Admin 2', 'Year', 'Source crop', 'Season'])
    return df.reset_index(drop=True)


def transform_des_to_agstats(input_filepath):
    """Read the workbook and return it in this dataset's schema.

    Year is the agricultural START year on the way out — see the module docstring.
    """
    workbook = read_des_data(input_filepath)
    workbook = forward_fill_hierarchy(workbook)
    workbook = filter_data(workbook)
    workbook = reshape_to_long(workbook)
    workbook = apply_transformations(workbook)
    return format_output(workbook)
