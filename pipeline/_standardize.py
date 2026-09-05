"""Transformation functions for the raw DESAGRI crop tables.

THE PIPELINE, IN ORDER
----------------------
Stage 01 applies these to each of the twelve raw crop-family files:

    read_file      parse the HTML table into a DataFrame
      restack      wide -> long: one row per district-year-crop-season
        renaming   source column names -> this dataset's schema
                   (calls clean_df, add_state_abbr, add_season, district_fix)
      convert_units  reconcile mixed units (quintals/tonnes, '000 ha/ha)
    merge_tables   fold each family into the accumulating result

The ``.xls`` inputs are not Excel. They are HTML tables with an ``.xls``
extension, which is why ``read_file`` goes through BeautifulSoup.
"""

from __future__ import annotations

# numpy is unused here, but the import is part of the verbatim extraction and
# is kept rather than deleted -- see the contract in the module docstring.
import numpy as np  # noqa: F401
import pandas as pd
from bs4 import BeautifulSoup

#############################################################
# Read in the raw files and convert it to a pandas DataFrame
#############################################################
def read_file(filename):
    # Read the file as text
    with open(filename, 'r', encoding='utf-8') as file:
        content = file.read()

    # Parse the HTML
    soup = BeautifulSoup(content, 'html.parser')
    table = soup.find('table')

    # Convert to pandas DataFrame
    df = pd.read_html(str(table))[0]

    # Clean up any potential messy data
    df = df.replace({r'\s+$': ''}, regex=True)  # Remove trailing whitespace
    df = df.replace({r'^\s+': ''}, regex=True)  # Remove leading whitespace

    return df

#############################################################
# Clean the DataFrame by removing rows with all NaN values and resetting the index
#############################################################
def restack(df):
    # Keep the first three columns as they are
    id_cols = df.iloc[:, :3].copy()  # State, District, Year
    id_cols.columns = ['State', 'District', 'Year']  # Flatten these column names

    # Get the measurement columns (everything except first three)
    measure_cols = df.iloc[:, 3:]

    # Stack only crop and season levels, keeping indicators as columns
    stacked = (measure_cols
        .stack(level=0, dropna=False)  # Stack first level (Crop)
        .stack(level=0, dropna=False)  # Stack second level (Season)
    )

    # Convert to DataFrame and reset index
    stacked_df = stacked.reset_index()

    # Rename the columns appropriately
    # stacked_df = stacked_df.rename(columns={
    #     'level_1': 'Crop',
    #     'level_2': 'Season',
    #     0: 'Area (Hectare)',
    #     1: 'Production (Tonnes)',
    #     2: 'Yield (Tonne/Hectare)'
    # })

    stacked_df = stacked_df.rename(columns={
        'level_1': 'Crop',
        'level_2': 'Season',
    })

    print(stacked_df[stacked_df['Crop'] == 'Sugarcane'].head(20))
    # Create final dataframe
    final_df = pd.concat([
        id_cols.loc[stacked_df['level_0']].reset_index(drop=True),
        stacked_df.drop('level_0', axis=1)
    ], axis=1)

    #Remove rows with all NaN values
    final_df = clean_df(final_df)

    # Sort the data
    final_df = final_df.sort_values(['State', 'District', 'Year', 'Crop', 'Season'])

    #print(final_df[final_df['Crop'].str.lower().str.startswith('cotton')].head(20))
    # Reset the index for clean output
    final_df = final_df.reset_index(drop=True)

    return final_df

#############################################################
# Clean the DataFrame by removing rows with all NaN values
# and keeping only rows where at least one of Area, Production, or Yield is not NaN
#############################################################
def clean_df(df):
    # Remove rows where all values are missing
    # Keep only rows where at least one of Area, Production, or Yield is not NaN
    df = df.dropna(
        subset=['Area (Hectare)', 'Production (Tonnes)', 'Yield (Tonne/Hectare)'],
        how='all'
    )

    return df

#############################################################
# Add state abbreviations to the District column
#############################################################
def add_state_abbr(final_df):
    #Add state abbreviations
    abbr_map = {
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

    final_df['District'] = final_df['District'] + ' ' + final_df['State'].map(abbr_map)

    return final_df

#############################################################
# Add in the dates for each season 
#############################################################
def get_period_dates(row):
    """Season window and harvest year for one row.

    ``row['Year']`` is the FIRST year of the agricultural pair at this point --
    ``renaming`` splits "2015 - 2016" to "2015" before ``add_season`` is called.

    **Seasons are named for their harvesting window, not their sowing window.**
    Nationally there are three seasons (Kharif, Rabi, Zaid/Summer); Autumn and
    Winter are rice-only sub-seasons used in the eastern and southern states.
    Zaid is the last season of the cycle Kharif -> Rabi -> Zaid, so it falls in
    the SECOND calendar year of the pair.

    ``Year`` was previously the first year of the pair for every season, which
    made it the sowing year for Rabi and Zaid rather than the harvest year the
    manuscript describes. That is corrected here: Rabi and Summer are Y+1.

    **Winter stays at Y.** Winter is "late kharif": sown Jun-Sep and harvested
    Nov-Jan, so its harvest falls in Y. Rice is 97.5% of Winter area. Moving it
    to Y+1 to match UPAG's Rabi bucket was tried and reverted -- it double-counts
    at the seam. From agricultural 2023-24 no source reports Winter separately
    and DES's Kharif absorbs it; that Kharif is already at Y, so a Winter at Y+1
    lands winter rice on the same year twice. Measured: national rice at harvest
    year 2023 became 61.17 M ha against India's actual ~44-48. At Y it is 48.06.

    Keeping Winter at Y also makes the winter-rice series CONTINUOUS across the
    2023 taxonomy change, since the Kharif that absorbs it is at Y.

    For reference, the reporting conventions this data crosses:

        source   ag years      seasons reported
        DES      1997-2022     Kharif Autumn Winter Rabi Summer WholeYear
        DES      2023-         Kharif Rabi Summer          (UPAG's taxonomy)
        UPAG     2013-2022     Kharif(=K+Autumn) Rabi(=R+Winter) Summer
        UPAG     2023-         Kharif(=K+Autumn+Winter) Rabi(=R) Summer

    The agricultural year is recoverable from any row as ``Year - offset(Season)``
    using ``harvest_offset`` below, which is what a fold to either UPAG taxonomy
    needs; ``Source Year`` also carries it explicitly through stage 02.

    Offsets are relative to the agricultural start year Y.
    """
    #: (start_month, start_day, start_offset, end_month, end_day, end_offset)
    season_dates = {
        # sown Jun-Jul, harvested Sep-Oct
        'Kharif':     (6, 1, 0, 10, 31, 0),
        # rice only; sown May-Jul, harvested Sep-Nov
        'Autumn':     (5, 1, 0, 11, 15, 0),
        # rice only, "late kharif"; sown Jun-Sep, harvested Nov-Jan
        'Winter':     (6, 1, 0,  1, 15, 1),
        # sown Oct-Nov, harvested Mar-Apr of the following year
        'Rabi':      (10, 1, 0,  4, 30, 1),
        # Zaid: the last season of the cycle, entirely in the second year
        'Summer':     (3, 1, 1,  6, 30, 1),
        'Whole Year': (1, 1, 0, 12, 31, 0),
    }
    #: Calendar year the harvest falls in, as an offset from Y. Winter is Y:
    #: it harvests Nov-Jan, and Y+1 double-counts at the 2023 seam (see above).
    harvest_offset = {'Rabi': 1, 'Summer': 1,
                      'Kharif': 0, 'Autumn': 0, 'Winter': 0, 'Whole Year': 0}

    year = int(row['Year'])
    season = row['Season'].strip().title()
    # Unpacked with names rather than as sm/sd/so/em/ed/eo: the two year OFFSETS
    # are what make this function subtle, and they are easy to misread as part of
    # the date when they are two letters long.
    (start_month, start_day, start_year_offset,
     end_month, end_day, end_year_offset) = season_dates[season]

    start_date = pd.Timestamp(year=year + start_year_offset,
                              month=start_month, day=start_day).strftime('%-m/%-d/%Y')
    end_date = pd.Timestamp(year=year + end_year_offset,
                            month=end_month, day=end_day).strftime('%-m/%-d/%Y')

    return pd.Series({'Start Period': start_date, 'End Period': end_date,
                      'Harvest Year': year + harvest_offset[season]})


def add_season(final_df):
    # Convert Year to integer, handling any potential issues
    final_df['Year'] = pd.to_numeric(final_df['Year'], errors='coerce')

    # Clean up Season column - strip whitespace and convert to lowercase
    final_df['Season'] = final_df['Season'].str.strip().str.title()

    final_df[['Start Period', 'End Period', 'Harvest Year']] = final_df.apply(
        get_period_dates, axis=1)

    # `Year` becomes the HARVEST year, which is what the manuscript says it is.
    # Until now it was the first year of the agricultural pair for every season,
    # so Rabi and Zaid/Summer carried the sowing year -- 129,387 rows, 34% of the
    # record. `Source Year` keeps the original "2015-2016" label so the mapping
    # stays inspectable rather than having to be inferred.
    final_df['Year'] = pd.to_numeric(final_df['Harvest Year'], errors='coerce').astype('Int64')
    final_df = final_df.drop(columns='Harvest Year')

    return final_df

#########################################################################################
# Fix district names by changing ag stats names to match the names in the stable boundary
#########################################################################################
def district_fix(final_df):
    district_mapping = {
    # Format: 'Old name': 'New name'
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
    # Retarget 2026-09-03: was 'Mohla-Manpur (CG)', which matched nothing. The
    # source carries the full official name and this mapping was shortening it
    # away from the lineage's 'Mohla-Manpur-Ambagarh' (IN.ADM2.01055), leaving
    # the district unmatched for every year it reports (2022-2024).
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
    'Siaha (MZ)': 'Saiha (MZ)',
    'Siddharth nagar (UP)': 'Siddharth Nagar (UP)',
    'Sonepur (OD)': 'Subarnapur (OD)',
    'South Salmara Mancachar (AS)': 'South Salmara-Mankachar (AS)',
    'South Twenty-four Paraganas (WB)': 'South Twenty-Four Parganas (WB)',
    # Retarget 2026-09-03: was 'Nellore (AP)'. 'Nellore' is the district's
    # PRE-2008 name, so it resolves through the name-change log to IN.ADM2.00017
    # -- which the 2022 split retired in favour of IN.ADM2.01029 (same name) and
    # IN.ADM2.01024 (Tirupati). The year-validation walk searches ANCESTORS, for
    # a unit reported before it existed, and cannot help a unit reported after it
    # ceased, so 2024 dropped as "no_ancestor". Mapping to the official name lets
    # the year-aware matcher pick 00017 or 01029 by year, as it should.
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
    
    final_df['District'] = final_df['District'].replace(district_mapping)

    name_mapping = pd.DataFrame(list(district_mapping.items()), columns=['Original Name', 'Mapped Name'])
    name_mapping.to_csv('name_mapping.csv', index=False)

    return final_df

#############################################################
# Convert non-standard units to MT and MT/ha
# Coconut: production reported in nuts -> divide by 5000 to get MT
# Cotton: production reported in bales -> multiply by 0.17 to get MT
# Jute: production reported in bales -> multiply by 0.18 to get MT
# Mesta: production reported in bales -> multiply by 0.18 to get MT
# For yield, same conversion factors apply (nuts/ha -> MT/ha, bales/ha -> MT/ha)
#############################################################
def convert_units(df):
    # Define conversion factors for production and yield
    conversion_map = {
        'coconut': {'factor': 1/5000, 'unit': 'Nuts'},
        'cotton': {'factor': 0.17, 'unit': 'Bales'},
        'jute': {'factor': 0.18, 'unit': 'Bales'},
        'mesta': {'factor': 0.18, 'unit': 'Bales'},
    }

    # Standardize crop names for matching
    df['crop_lower'] = df['Crop'].str.strip().str.lower()
    print(df['crop_lower'].value_counts())

    for crop, info in conversion_map.items():
        mask = df['crop_lower'].str.startswith(crop)
        n_rows = mask.sum()
        print(f'Processing crop: {crop}, matched rows: {n_rows}')
        if n_rows > 0:
            #print(df[df['crop_lower'].str.startswith(crop)]['Production (%s)' % info['unit']].head(20))
            factor = info['factor']
            unit = info['unit']
            matched_names = df.loc[mask, 'Crop'].unique()
            print(f'  Converting {matched_names}: {n_rows} rows, factor={factor} (from {unit} to MT)')
            df.loc[mask, 'Production (Tonnes)'] = pd.to_numeric(
                df.loc[mask, 'Production (%s)' % unit], errors='coerce'
            ) * factor
            df.loc[mask, 'Yield (Tonne/Hectare)'] = pd.to_numeric(
                df.loc[mask, 'Yield (%s/Hectare)' % unit], errors='coerce'
            ) * factor

            #print(df[df['crop_lower'].str.startswith(crop)]['Production (Tonnes)'].head(20))
    
    # Clean up temporary column
    df.drop(columns=['crop_lower'], inplace=True)

    return df

#############################################################
# Rename the Area, Yield, and Production columns
# Fix numbers in state and district columns
# Add state abbreviations
# Change district names to common spellings from original file
# Add in FEWS metadata
# Establish source year column
# Rename state and district columns
# Add in season information
# Convert types in main dataframe
#############################################################

def renaming(final_df):
    #First we rename the Area, Yield, and Production columns
    final_df.rename(columns={'Area (Hectare)': 'Area Planted: ha', 'Production (Tonnes)': 'Quantity Produced: MT', 'Yield (Tonne/Hectare)': 'Yield: MT/ha'}, inplace=True)

    #Fix numbers in state and district columns
    final_df['State'] = final_df['State'].str.split('.', n=1).str[1].str.strip()
    final_df['District'] = final_df['District'].str.split('.', n=1).str[1].str.strip()
    final_df['District'] = final_df['District'].str.title()

    #Add state abbreviations
    final_df = add_state_abbr(final_df)

    #Change district names to common spellings from Gary's file
    final_df = district_fix(final_df)

    #print(np.sort(final_df['District'].unique().astype(str)))

    #Establish source year column
    final_df['Source Year'] = final_df['Year'].str.replace(' ','')
    final_df['Source Year'] = final_df['Source Year'].apply(lambda s: s[:4] + '-' + s[-2:])
    final_df['Year'] = final_df['Year'].str.split('-', n=1).str[0].str.strip()

    #Rename state and district columns
    final_df.rename(columns={'State': 'Admin 1', 'District': 'Admin 2'}, inplace=True)

    #Add in FEWS metadata
    final_df['Admin 3'] = ''
    final_df['Admin 4'] = ''
    final_df['Country'] = 'IN'
    final_df['Survey Type'] ='crop_final'
    final_df['Data Source Organization'] = 'MoA & FW, India'
    final_df['Alternate Data Source Organization'] = ''
    final_df['Data Source Document'] = 'Official agricultural statistics, India, crop'
    final_df['Publication Name'] = 'https://data.desagri.gov.in/website/crops-apy-report-web, extracted Feburary 2025, India'
    final_df['FNID'] = ''
    final_df['Dominant Production System'] = 'All (PS)'
    final_df['Area Harvested: ha'] = 'NA'
    final_df['Contributions by'] = 'Harvard'
    final_df['Zone'] = ''

    #Rename crop columns
    final_df.rename(columns={'Crop': 'Source crop'}, inplace=True)
    final_df['Crop'] = ''

    # Convert types in main dataframe
    final_df['Area Planted: ha'] = pd.to_numeric(final_df['Area Planted: ha'], errors='coerce').round(2)
    final_df['Yield: MT/ha'] = pd.to_numeric(final_df['Yield: MT/ha'], errors='coerce').round(2)
    final_df.rename(columns={'Yield: MT/ha': 'Yield: MT/ha (Reported)'}, inplace=True)
    final_df['Quantity Produced: MT'] = pd.to_numeric(final_df['Quantity Produced: MT'], errors='coerce').round(2)
    final_df['Yield: MT/ha (Calculated)'] = (final_df['Quantity Produced: MT'] / final_df['Area Planted: ha']).round(2)

    #Add in season information
    final_df = add_season(final_df)
    
    #Reorder columns
    final_df = final_df.loc[:, ['Data Source Organization', 'Data Source Document', 'Publication Name',
    'Survey Type', 'Country', 'Zone', 'FNID', 'Admin 1', 'Admin 2', 'Admin 3', 'Admin 4', 'Year', 'Source Year', 'Start Period', 'Season', 'End Period',
    'Crop', 'Dominant Production System', 'Area Planted: ha', 'Area Harvested: ha', 'Yield: MT/ha (Reported)', 'Yield: MT/ha (Calculated)', 'Quantity Produced: MT', 
    'Contributions by', 'Source crop']]


    return final_df

#############################################################
# Merge two DataFrames, keeping the last occurrence of duplicates based on specific columns
#############################################################
def merge_tables(old_df, final_df):
    # First, let's create a list of columns to check for duplicates
    check_columns = ['Admin 1', 'Admin 2', 'Year', 'Source crop', 'Season']
                    # 'Area Planted: ha', 'Yield: MT/ha', 'Quantity Produced: MT']
                    #Decided not to check on data because I noticed some discrepancies. My numbers seem more accurate, so we will only take mine.
    
    #Combine and drop duplicates that match in that subset
    combined_df = pd.concat([old_df, final_df], ignore_index=True)

    #Keep the last occurrence of duplicates based on the check_columns
    #This will keep the most recent data for each district, crop, and season combination
    combined_df = combined_df.drop_duplicates(subset=check_columns, keep='last')

    # Check for rows where all values are zero
    cols = ['Area Planted: ha', 'Yield: MT/ha (Reported)', 'Quantity Produced: MT']
    good_rows = combined_df[cols].ne(0).any(axis=1)

    #Filter rows
    combined_df = combined_df[good_rows]

    return combined_df
