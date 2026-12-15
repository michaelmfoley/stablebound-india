"""Join the DES 2021-24 workbook onto the historical record, without double-counting.

WHY THIS IS HARD
----------------
The workbook and the historical tables describe overlapping years in different
vocabularies. The same observation can appear on both sides under a different
season name, a different crop name, or a different district spelling. Naively
concatenating them double-counts; naively de-duplicating on names alone misses
most of it.

Five kinds of collision, each needing its own test:

  SEASON      the workbook collapses seasons the historical tables separate.
              Old "Autumn" reappears as new "Kharif"; old "Winter" as new "Rabi".
              But in some states (Mizoram, Bihar) Autumn AND Kharif genuinely
              coexist with different values, so the season name alone cannot
              decide it — the test is whether the AREAS match.

  CROP RENAME the workbook renames three crops outright:
                  new Tur    = old Arhar/Tur          (pigeon pea)
                  new Moong  = old Moong(Green Gram)  (mung bean)
                  new Lentil = old Masoor             (Hindi for lentil)

  CROP AGGREGATE  new "Other Pulses" is the SUM of five old crops (Horse-gram,
              Cowpea, Peas & beans, Khesari, Moth). Detected by checking the new
              area against the sum of the old ones, within 1%.

  RENAME + SEASON (added 2026-12-15) a renamed crop under a folded season at once:
              old "Moong(Green Gram)" Autumn reappears as new "Moong" Kharif
              (Odisha 2021-22). Area AND production must both agree.

  DISTRICT NAME   a district the historical tables already carry under another
              name (DISTRICT_SPELLING_FIXES, applied before every test). Since
              2026-12-15 this includes Konaseema and Manendragarh, which were
              double-counted in 2022 until then.

In every case the historical row wins and the workbook row is dropped, because
the historical vocabulary is more specific. Every drop is written to a CSV.

YEAR CONVENTION
-------------------------------------------------------
All matching here happens with ``Year`` as the agricultural START year, which is
what both sides natively report.

The season pairs being compared have different harvest offsets — new ``Rabi`` (harvested in Y+1) against old
``Winter`` (harvested in Y). In harvest-year space those two never share a
``Year`` and the de-duplication would silently match nothing. Converting to the
published harvest year happens once, in stage 02, after this module is done.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: The columns that identify one observation. Used for the final de-duplication
#: and for deciding which workbook rows are genuinely new.
OBSERVATION_KEY = ['Admin 1', 'Admin 2', 'Year', 'Source crop', 'Season']

#: Columns that must not be all-zero. A row of zeros across all three is an
#: empty cell the source filled in rather than left blank, not a real observation.
VALUE_COLUMNS = ['Area Planted: ha', 'Yield: MT/ha (Reported)', 'Quantity Produced: MT']

# ---------------------------------------------------------------------------
# Lookup tables, copied verbatim from combine_des_data.py. See the note above.
# ---------------------------------------------------------------------------

COMMON_CROPS = {
    'Bajra', 'Barley', 'Jowar', 'Maize', 'Ragi', 'Rice', 
    'Small millets', 'Urad', 'Wheat'
}

DISTRICT_SPELLING_FIXES = {
    # Karnataka
    'Bagalkote (KA)': 'Bagalkot (KA)',
    'Chamarajanagara (KA)': 'Chamarajanagar (KA)',
    'Chikkaballapura (KA)': 'Chikballapur (KA)',
    'Chikkamagaluru (KA)': 'Chikmagalur (KA)',
    'Mysuru (KA)': 'Mysore (KA)',
    'Tumakuru (KA)': 'Tumkur (KA)',
    'Uttara Kannada (KA)': 'Uttar Kannad (KA)',
    'Vijayapura (KA)': 'Bijapur (KA)',
    # Telangana
    'Medchal Malkajgiri (TG)': 'Medchal-Malkajgiri (TG)',
    'Mahabubnagar (TG)': 'Mahbubnagar (TG)',
    'Jayashankar Bhupalapally (TG)': 'Jayashankar Bhupalpally (TG)',
    # Note: Hanumakonda (TG) is NOT mapped - it's an official name change from Warangal Urban
    # Haryana
    'Gurugram (HR)': 'Gurgaon (HR)',
    # Gujarat
    'Arvalli (GJ)': 'Aravalli (GJ)',
    # Punjab
    'Ferozepur (PB)': 'Firozpur (PB)',
    # Tamil Nadu
    'Tuticorin (TN)': 'Thoothukudi (TN)',
    # Chhattisgarh
    'Gaurella Pendra Marwahi (CG)': 'Gaurella-Pendra-Marwahi (CG)',
    'Khairagarh Chhuikhadan Gandai (CG)': 'Khairagarh (CG)',  # District reorganization
    # Jammu and Kashmir
    'Bandipora (JK)': 'Bandipore (JK)',
    'Baramulla (JK)': 'Baramula (JK)',
    # Andhra Pradesh
    'Y.S.R. (AP)': 'YSR Kadapa (AP)',  # YSR Kadapa district
    # Madhya Pradesh
    'East Nimar (MP)': 'Khandwa (MP)',  # East Nimar is old name for Khandwa
    # --- districts both sources report for 2022-23 under different names (2026-12-15) ---
    # The historical DES tables (extracted February 2025) already carry these two new
    # districts for agricultural year 2022-23 under their short names; the workbook carries
    # the same figures under the long official names. Without these two entries the exact-key
    # de-duplication below compares names, sees two districts, and keeps both copies; stage 04
    # then gives both copies the same unit id and stage 05 sums them. That double count was in
    # the released 2022 data up to 2026-12-15 (19 cells, 12 of them in harvest year 2022:
    # +99,210 ha, national Kharif rice 2022 read 28.65 Mha instead of 28.56).
    'Dr. B.R. Ambedkar Konaseema (AP)': 'Konaseema (AP)',
    'Manendragarh Chirmiri Bharatpur Mcb (CG)': 'Manendragarh (CG)',
}

SIKKIM_DISTRICT_MAPPING = {
    'East District (SK)': 'Gangtok (SK)',
    'West District (SK)': 'Gyalshing (SK)', 
    'North District (SK)': 'Mangan (SK)',
    'South District (SK)': 'Namchi (SK)',
}

SEASON_COLLAPSE_PAIRS = [
    ('Kharif', 'Autumn'),  # New Kharif may contain old Autumn data
    ('Rabi', 'Winter'),    # New Rabi may contain old Winter data
]

CROP_EXACT_RENAMES = {
    'Tur': 'Arhar/Tur',           # Tur/Arhar is pigeon pea
    'Moong': 'Moong(Green Gram)',  # Moong is green gram/mung bean
    'Lentil': 'Masoor',            # Masoor is the Hindi name for lentil
}

CROP_AGGREGATES = {
    'Other Pulses': ['Horse-gram', 'Cowpea(Lobia)', 'Peas & beans (Pulses)', 'Khesari', 'Moth'],
}

GENUINELY_NEW_CROPS = ['Gram']  # Gram is Chickpea/Chana - not in old dataset

GENUINELY_NEW_DISTRICTS = [
    # Manendragarh (from Koriya) and Konaseema (from East Godavari) were listed here until
    # 2026-12-15. They are new districts, but the historical tables already carry them under
    # short names, so the workbook's long names are now mapped in DISTRICT_SPELLING_FIXES.
    'Kupwara (JK)',                             # Not in old data
    'Hanumakonda (TG)',                           # Official rename from Warangal Urban (2021)
]

STATE_NAME_FIXES = {
    'Andaman and Nicobar Islands': 'Andaman And Nicobar Islands',
    'Jammu and Kashmir': 'Jammu And Kashmir',
    'The Dadra & Nagar Haveli and Daman and Diu': 'The Dadra And Nagar Haveli And Daman And Diu',
}

class DiagnosticTracker:
    """Collect what the combine changed or discarded, for the report files.

    Every mapping applied and every row dropped is recorded here rather than
    printed, so the result is auditable after the fact instead of scrolling past
    in a terminal. Nine categories, one CSV each.
    """

    CATEGORIES = ('spelling_variations_fixed', 'sikkim_districts_mapped',
                  'missing_state_abbreviations', 'new_districts',
                  'season_duplicates_removed', 'crop_rename_duplicates_removed',
                  'rename_and_season_duplicates_removed',
                  'crop_aggregate_duplicates_removed', 'genuinely_new_records')

    def __init__(self):
        self.issues = {category: [] for category in self.CATEGORIES}
        self.summary = {}

    def add_issue(self, category, record):
        self.issues[category].append(record)

    def generate_report(self):
        """Render the human-readable summary.

        Deliberately carries NO timestamp. The legacy version stamped
        datetime.now(), which made every run produce a different file and put a
        reproducibility report permanently out of reach of a checksum.
        """
        report = ["=" * 70, "DATA COMBINATION DIAGNOSTIC REPORT", "=" * 70]
        for category, records in self.issues.items():
            report.append(f"\n### {category.upper().replace('_', ' ')} ###")
            report.append(f"Count: {len(records)}")
            # Short lists print in full; long ones are truncated, because the CSV
            # beside this file has all of them anyway.
            if records and len(records) <= 20:
                report += [f"  - {record}" for record in records[:20]]
            elif records:
                report += [f"  - {record}" for record in records[:10]]
                report.append(f"  ... and {len(records) - 10} more")
        report += ["\n" + "=" * 70, "SUMMARY", "=" * 70]
        report += [f"{key}: {value}" for key, value in self.summary.items()]
        return "\n".join(report)

    def to_dataframes(self):
        """One DataFrame per non-empty category, for CSV export."""
        frames = {}
        for category, records in self.issues.items():
            if not records:
                continue
            # Records are dicts where the detail matters and plain strings where
            # a one-line note is enough; both need to reach a CSV.
            frames[category] = (pd.DataFrame(records) if isinstance(records[0], dict)
                                else pd.DataFrame({'record': records}))
        return frames


def apply_additional_mappings(df, tracker):
    """Reconcile the workbook's state and district names with the historical ones.

    ORDER MATTERS. State abbreviations are appended BEFORE the spelling fixes,
    because the spelling table is keyed on the suffixed form ("Bandipora (JK)").
    Doing it the other way round silently matches nothing.
    """
    df = df.copy()

    # 1. Standardise state names on the capital-"And" spelling the lineage uses.
    for old_name, new_name in STATE_NAME_FIXES.items():
        mask = df['Admin 1'] == old_name
        if mask.any():
            tracker.add_issue('spelling_variations_fixed',
                              f"State: {old_name} -> {new_name} ({mask.sum()} rows)")
            df.loc[mask, 'Admin 1'] = new_name

    # 2. Two states arrive without the "(XX)" suffix every other district carries.
    #    The `~contains('(')` guard makes this idempotent — a row that already has
    #    a suffix is left alone rather than gaining a second one.
    jk_mask = ((df['Admin 1'] == 'Jammu And Kashmir')
               & (~df['Admin 2'].str.contains(r'\(', na=False)))
    if jk_mask.any():
        df.loc[jk_mask, 'Admin 2'] = df.loc[jk_mask, 'Admin 2'] + ' (JK)'
        tracker.add_issue('missing_state_abbreviations',
                          f"Jammu And Kashmir districts: {jk_mask.sum()} rows fixed")

    dd_mask = (df['Admin 1'].str.contains('Dadra', na=False)
               & (~df['Admin 2'].str.contains(r'\(', na=False)))
    if dd_mask.any():
        df.loc[dd_mask, 'Admin 2'] = df.loc[dd_mask, 'Admin 2'] + ' (DD)'
        tracker.add_issue('missing_state_abbreviations',
                          f"Dadra/Daman/Diu districts: {dd_mask.sum()} rows fixed")

    # 3. Spelling reconciliation, now that every name carries its suffix.
    for new_name, old_name in DISTRICT_SPELLING_FIXES.items():
        mask = df['Admin 2'] == new_name
        if mask.any():
            tracker.add_issue('spelling_variations_fixed',
                              f"{new_name} -> {old_name} ({mask.sum()} rows)")
            df.loc[mask, 'Admin 2'] = old_name

    # 4. Sikkim separately: the workbook uses compass names (East District) where
    #    the historical tables use town names (Gangtok). Not a spelling variant.
    for new_name, old_name in SIKKIM_DISTRICT_MAPPING.items():
        mask = df['Admin 2'] == new_name
        if mask.any():
            tracker.add_issue('sikkim_districts_mapped',
                              f"{new_name} -> {old_name} ({mask.sum()} rows)")
            df.loc[mask, 'Admin 2'] = old_name

    return df


def _prepare_for_matching(new_df, old_df):
    """Round both sides' area to 0.1 ha and tag the new rows with their position.

    Rounding matters: the two sources round differently, and an exact float
    comparison would find almost no duplicates. `_original_idx` is what lets a
    matched row be traced back and dropped from the caller's frame.
    """
    new_df = new_df.copy().reset_index(drop=True)
    old_df = old_df.copy()
    new_df['Area Planted: ha'] = pd.to_numeric(new_df['Area Planted: ha'],
                                               errors='coerce').round(1)
    old_df['Area Planted: ha'] = pd.to_numeric(old_df['Area Planted: ha'],
                                               errors='coerce').round(1)
    new_df['_original_idx'] = new_df.index
    return new_df, old_df


def find_season_duplicates(new_df, old_df, tracker):
    """Workbook rows that repeat a historical row under a collapsed season name.

    The workbook folds old Autumn into Kharif and old Winter into Rabi. But some
    states report Autumn and Kharif as genuinely different things, so the season
    name cannot decide it. THE AREA DECIDES IT: if the new Kharif area for a
    district-year-crop equals the old Autumn area exactly, it is the same
    observation wearing a different label.
    """
    duplicates_to_remove = set()
    new_df, old_df = _prepare_for_matching(new_df, old_df)
    match_cols = ['Admin 1', 'Admin 2', 'Year', 'Source crop', 'Area Planted: ha']

    for new_season, old_season in SEASON_COLLAPSE_PAIRS:
        # Restricted to COMMON_CROPS: the collapse is only known to happen for
        # crops both sources report, and widening it invites false matches on
        # coincidentally equal areas.
        new_season_data = new_df[(new_df['Season'] == new_season)
                                 & (new_df['Source crop'].isin(COMMON_CROPS))].copy()
        old_season_data = old_df[(old_df['Season'] == old_season)
                                 & (old_df['Source crop'].isin(COMMON_CROPS))].copy()
        if len(new_season_data) == 0 or len(old_season_data) == 0:
            continue

        merged = new_season_data.merge(old_season_data[match_cols],
                                       on=match_cols, how='inner')
        for _, row in merged.iterrows():
            duplicates_to_remove.add(row['_original_idx'])
            tracker.add_issue('season_duplicates_removed', {
                'Admin 1': row['Admin 1'], 'Admin 2': row['Admin 2'],
                'Year': row['Year'], 'Source crop': row['Source crop'],
                'New Season': new_season, 'Old Season': old_season,
                'Area': row['Area Planted: ha'],
            })
    return duplicates_to_remove


def find_crop_rename_duplicates(new_df, old_df, tracker):
    """Workbook rows that repeat a historical row under a renamed crop.

    Three renames (Tur, Moong, Lentil). Same area-equality test as the season
    case, and for the same reason: a rename is only a rename if the numbers agree.
    Note the key here has no 'Admin 1' — district plus season is already unique.
    """
    duplicates_to_remove = set()
    new_df, old_df = _prepare_for_matching(new_df, old_df)
    match_cols = ['Admin 2', 'Year', 'Season', 'Area Planted: ha']

    for new_crop, old_crop in CROP_EXACT_RENAMES.items():
        new_crop_data = new_df[new_df['Source crop'] == new_crop].copy()
        old_crop_data = old_df[old_df['Source crop'] == old_crop].copy()
        if len(new_crop_data) == 0 or len(old_crop_data) == 0:
            continue

        merged = new_crop_data.merge(old_crop_data[match_cols],
                                     on=match_cols, how='inner')
        for _, row in merged.iterrows():
            duplicates_to_remove.add(row['_original_idx'])
            tracker.add_issue('crop_rename_duplicates_removed', {
                'Admin 2': row['Admin 2'], 'Year': row['Year'],
                'Season': row['Season'], 'New Crop': new_crop,
                'Old Crop': old_crop, 'Area': row['Area Planted: ha'],
            })
    return duplicates_to_remove


def find_rename_and_season_duplicates(new_df, old_df, tracker):
    """Workbook rows that repeat a historical row under a renamed crop AND a folded season.

    Added 2026-12-15. The two tests above each allow one difference: the season test
    (COMMON_CROPS only) a different season, the rename test a different crop name in the
    SAME season. A row that differs in both slipped past both: Odisha 2021-22 moong is
    `Moong(Green Gram)` Autumn / Winter in the historical tables and `Moong` Kharif / Rabi
    in the workbook, with the same figures (Angul: Autumn 1,067 ha = Kharif 1,067 ha;
    Winter 854 = Rabi 854). Both copies were kept and summed into Odisha's moong totals
    until 2026-12-15 (72 cells, 218.7 kha; the Rabi copy even landed on harvest year 2022
    while its Winter original sits on 2021).

    Stricter than the other tests, because it relaxes two labels at once: area AND
    production must both agree (to 0.1, after the same rounding), so a coincidentally
    equal area alone cannot remove a row.
    """
    duplicates_to_remove = set()
    new_df, old_df = _prepare_for_matching(new_df, old_df)
    for frame in (new_df, old_df):
        frame['_production'] = pd.to_numeric(frame['Quantity Produced: MT'],
                                             errors='coerce').round(1).fillna(-1.0)
    match_cols = ['Admin 1', 'Admin 2', 'Year', 'Area Planted: ha', '_production']

    for new_crop, old_crop in CROP_EXACT_RENAMES.items():
        for new_season, old_season in SEASON_COLLAPSE_PAIRS:
            new_data = new_df[(new_df['Source crop'] == new_crop)
                              & (new_df['Season'] == new_season)]
            old_data = old_df[(old_df['Source crop'] == old_crop)
                              & (old_df['Season'] == old_season)]
            if len(new_data) == 0 or len(old_data) == 0:
                continue
            merged = new_data.merge(old_data[match_cols], on=match_cols, how='inner')
            for _, row in merged.iterrows():
                duplicates_to_remove.add(row['_original_idx'])
                tracker.add_issue('rename_and_season_duplicates_removed', {
                    'Admin 1': row['Admin 1'], 'Admin 2': row['Admin 2'],
                    'Year': row['Year'], 'New Crop': new_crop, 'Old Crop': old_crop,
                    'New Season': new_season, 'Old Season': old_season,
                    'Area': row['Area Planted: ha'],
                    'Production': row['Quantity Produced: MT'],
                })
    return duplicates_to_remove


def find_crop_aggregate_duplicates(new_df, old_df, tracker):
    """Workbook rows that are the SUM of several historical rows.

    "Other Pulses" in the workbook is Horse-gram + Cowpea + Peas & beans +
    Khesari + Moth in the historical tables. So the test is not equality against
    one row but against a sum, within 1% — the components were each rounded
    before being added, so an exact match would be luck.
    """
    duplicates_to_remove = set()
    new_df, old_df = _prepare_for_matching(new_df, old_df)

    for new_crop, old_crops in CROP_AGGREGATES.items():
        new_crop_data = new_df[new_df['Source crop'] == new_crop].copy()
        if len(new_crop_data) == 0:
            continue

        # Row-at-a-time because the comparison is against a GROUPED sum of the
        # other frame; there is no single merge key that expresses it.
        for _, row in new_crop_data.iterrows():
            district, year = row['Admin 2'], row['Year']
            season, new_area = row['Season'], row['Area Planted: ha']
            old_sum = old_df[(old_df['Admin 2'] == district)
                             & (old_df['Year'] == year)
                             & (old_df['Season'] == season)
                             & (old_df['Source crop'].isin(old_crops))
                             ]['Area Planted: ha'].sum()

            if pd.notna(new_area) and pd.notna(old_sum) and np.isclose(new_area, old_sum,
                                                                       rtol=0.01):
                duplicates_to_remove.add(row['_original_idx'])
                tracker.add_issue('crop_aggregate_duplicates_removed', {
                    'Admin 2': district, 'Year': year, 'Season': season,
                    'New Crop': new_crop, 'Old Crops': ', '.join(old_crops),
                    'Area': new_area,
                })
    return duplicates_to_remove


def identify_new_districts(new_df, old_df, tracker):
    """Districts the workbook has and the historical record does not.

    Reported, not removed. Some are genuine administrative reorganisations
    (GENUINELY_NEW_DISTRICTS lists the known ones); an unexpected entry here
    usually means a spelling variant that DISTRICT_SPELLING_FIXES has not caught,
    which is why the list is worth reading after every run.
    """
    truly_new = set(new_df['Admin 2'].unique()) - set(old_df['Admin 2'].unique())
    # Sorted so the diagnostics are the same file on every run: a set's order changes
    # between runs, and the report prints only the first 20, so the order also decided
    # WHICH districts appeared there. key=str in case a name is missing (NaN).
    for district in sorted(truly_new, key=str):
        rows_for_district = new_df[new_df['Admin 2'] == district]
        tracker.add_issue('new_districts', {
            'Admin 1': rows_for_district['Admin 1'].iloc[0],
            'Admin 2': district,
            'Row Count': len(rows_for_district),
        })
    return truly_new


def identify_genuinely_new_records(new_df, old_df, duplicates_removed, tracker):
    """Workbook rows with no counterpart at all, summarised per year.

    Diagnostic only — the return value is not used to filter anything. It answers
    "what did this workbook actually add", which is the question asked of any
    dataset extension.
    """
    remaining = new_df.drop(index=duplicates_removed, errors='ignore')
    merged = remaining.merge(old_df[OBSERVATION_KEY], on=OBSERVATION_KEY,
                             how='left', indicator=True)
    genuinely_new = merged[merged['_merge'] == 'left_only']

    for year in sorted(genuinely_new['Year'].unique()):
        year_rows = genuinely_new[genuinely_new['Year'] == year]
        tracker.add_issue('genuinely_new_records', {
            'Year': year, 'Count': len(year_rows),
            'States': year_rows['Admin 1'].nunique(),
            'Districts': year_rows['Admin 2'].nunique(),
        })
    return genuinely_new.index


def combine_datasets(historical, workbook):
    """Join the workbook onto the historical record. Returns (combined, tracker).

    Both frames must use the agricultural START year — see the module docstring.

    Unlike the legacy version this takes and returns DataFrames rather than file
    paths, and writes nothing. The caller decides where output goes, which is what
    lets stage 02 name its own files instead of renaming someone else's.

    The sequence is order-dependent throughout; the comments say why at each step.
    """
    tracker = DiagnosticTracker()
    historical = historical.copy()
    tracker.summary['old_data_rows'] = len(historical)

    # Standardise state names on BOTH sides before anything is compared. The
    # historical side is fixed here; the workbook side inside
    # apply_additional_mappings. Skipping either makes every later match on
    # 'Admin 1' fail for the three affected states.
    for old_name, new_name in STATE_NAME_FIXES.items():
        mask = historical['Admin 1'] == old_name
        if mask.any():
            tracker.add_issue('spelling_variations_fixed',
                              f"State (old data): {old_name} -> {new_name} "
                              f"({mask.sum()} rows)")
            historical.loc[mask, 'Admin 1'] = new_name

    tracker.summary['new_data_rows_initial'] = len(workbook)
    workbook = apply_additional_mappings(workbook, tracker)

    new_districts = identify_new_districts(workbook, historical, tracker)
    tracker.summary['new_districts_count'] = len(new_districts)

    # The four duplicate tests are independent and each returns positional
    # indices into `workbook`. Union, then drop once — a row can be caught by
    # more than one test.
    season_duplicates = find_season_duplicates(workbook, historical, tracker)
    tracker.summary['season_duplicates_removed'] = len(season_duplicates)
    crop_rename_duplicates = find_crop_rename_duplicates(workbook, historical, tracker)
    tracker.summary['crop_rename_duplicates_removed'] = len(crop_rename_duplicates)
    crop_aggregate_duplicates = find_crop_aggregate_duplicates(workbook, historical, tracker)
    tracker.summary['crop_aggregate_duplicates_removed'] = len(crop_aggregate_duplicates)
    rename_and_season_duplicates = find_rename_and_season_duplicates(workbook, historical, tracker)
    tracker.summary['rename_and_season_duplicates_removed'] = len(rename_and_season_duplicates)

    all_duplicates = (season_duplicates | crop_rename_duplicates
                      | crop_aggregate_duplicates | rename_and_season_duplicates)
    tracker.summary['total_duplicates_removed'] = len(all_duplicates)

    # Diagnostic only, and computed BEFORE the drop so it describes what the
    # workbook contributes rather than what survived.
    identify_genuinely_new_records(workbook, historical, all_duplicates, tracker)

    workbook_deduplicated = workbook.drop(index=all_duplicates, errors='ignore')
    tracker.summary['new_data_rows_after_dedup'] = len(workbook_deduplicated)

    combined = pd.concat([historical, workbook_deduplicated], ignore_index=True)
    # keep='first' means the HISTORICAL row survives any remaining exact-key
    # collision, consistent with the tests above. Counted since 2026-12-15, because
    # this is where the Konaseema / Manendragarh workbook copies are now removed.
    rows_before = len(combined)
    combined = combined.drop_duplicates(subset=OBSERVATION_KEY, keep='first')
    tracker.summary['exact_key_duplicates_removed'] = rows_before - len(combined)

    # Drop rows that are zero across every measure. A row of zeros is an empty
    # cell the source filled in rather than left blank. Rows that are all-NULL are
    # KEPT — absent is not the same claim as zero.
    for column in VALUE_COLUMNS:
        combined[column] = pd.to_numeric(combined[column], errors='coerce')
    has_a_value = (combined[VALUE_COLUMNS].ne(0).any(axis=1)
                   | combined[VALUE_COLUMNS].isna().all(axis=1))
    combined = combined[has_a_value]

    combined = combined.sort_values(OBSERVATION_KEY).reset_index(drop=True)

    # Warangal Urban was officially renamed Hanumakonda in 2021. Applied to ALL
    # years, not just post-2021, so the district has one continuous series rather
    # than two half-series that no name-match will ever join.
    warangal_mask = combined['Admin 2'] == 'Warangal Urban (TG)'
    if warangal_mask.any():
        tracker.add_issue('spelling_variations_fixed',
                          f"Renamed Warangal Urban (TG) -> Hanumakonda (TG): "
                          f"{warangal_mask.sum()} rows")
        combined.loc[warangal_mask, 'Admin 2'] = 'Hanumakonda (TG)'

        # The rename can collide with rows already filed under Hanumakonda, so
        # re-sort and de-duplicate again. This is why the rename happens after
        # the first dedup and not before it.
        combined = combined.sort_values(OBSERVATION_KEY)
        rows_before = len(combined)
        combined = combined.drop_duplicates(subset=OBSERVATION_KEY, keep='first')
        if rows_before > len(combined):
            tracker.add_issue('spelling_variations_fixed',
                              f"Removed duplicates after Warangal Urban rename: "
                              f"{rows_before - len(combined)} rows")
        combined = combined.reset_index(drop=True)

    tracker.summary['combined_data_rows'] = len(combined)
    tracker.summary['rows_added'] = len(combined) - len(historical)
    return combined, tracker


def write_diagnostics(tracker, out_dir):
    """Write the diagnostic report and one CSV per issue category.

    Returns the number of files written.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'combination_diagnostic_report.txt').write_text(tracker.generate_report())
    n_written = 1
    for category, frame in tracker.to_dataframes().items():
        frame.to_csv(out_dir / f'issues_{category}.csv', index=False)
        n_written += 1
    return n_written
