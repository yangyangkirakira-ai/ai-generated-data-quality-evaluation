"""
Layer 2: SEP-1 Bundle-Derived Clinical Indicator Coverage
============================================================
Computes patient-level presence of five sepsis bundle elements
(lactate, blood culture, antibiotics, fluid, vasopressor) in the
raw MIMIC-III sepsis cohort, identified via the Angus criteria.

Paths are NOT hardcoded. Set the following environment variables
before running (or edit the defaults below), pointing at your own
local MIMIC-III installation:

    export MIMIC_DIR=/path/to/your/mimic3_csv
    export SEPSIS_IDS=/path/to/your/sepsis_subject_ids.txt
    export LAYER2_OUT=/path/to/your/output_dir

MIMIC-III access requires PhysioNet credentialing and a signed Data
Use Agreement. This script does not include, generate, or redistribute
any MIMIC-III data. See: https://physionet.org/content/mimiciii/
"""

import os
import pandas as pd
import re
from pathlib import Path

# ============================================================
# Paths (configurable via environment variables)
# ============================================================
MIMIC_DIR = Path(os.environ.get('MIMIC_DIR', './data/mimic3_csv'))
SEPSIS_IDS = Path(os.environ.get('SEPSIS_IDS', './data/sepsis_subject_ids.txt'))
OUT = Path(os.environ.get(
    'LAYER2_OUT',
    './output/mimic3_raw_bundle_coverage_strict_v3_bolus_results.csv'
))
OUT.parent.mkdir(parents=True, exist_ok=True)

# ============================================================
# Load sepsis cohort
# ============================================================
with open(SEPSIS_IDS) as f:
    sepsis_ids = set(int(line.strip()) for line in f if line.strip())

total = len(sepsis_ids)
print(f'Angus sepsis patients: {total}')

def pct(n, d):
    return n / d * 100 if d else 0

def read_csv_existing_cols(path, desired_cols):
    header = pd.read_csv(path, nrows=0)
    existing = [c for c in desired_cols if c in header.columns]
    return pd.read_csv(path, usecols=existing, low_memory=False)

# ============================================================
# 1. Antibiotics and vasopressors from PRESCRIPTIONS
# ============================================================
print('\nReading PRESCRIPTIONS.csv ...')

presc = read_csv_existing_cols(
    MIMIC_DIR / 'PRESCRIPTIONS.csv',
    ['SUBJECT_ID', 'DRUG', 'DRUG_NAME_GENERIC', 'PROD_STRENGTH', 'FORM_UNIT_DISP', 'ROUTE']
)

presc = presc[presc['SUBJECT_ID'].isin(sepsis_ids)].copy()

text_cols = [c for c in ['DRUG', 'DRUG_NAME_GENERIC', 'PROD_STRENGTH', 'FORM_UNIT_DISP', 'ROUTE'] if c in presc.columns]
presc['TEXT'] = presc[text_cols].fillna('').astype(str).agg(' '.join, axis=1).str.lower()

# Strict systemic antibiotics
abx_include = re.compile(
    r'vancomycin|piperacillin|tazobactam|meropenem|cefepime|'
    r'levofloxacin|ciprofloxacin|metronidazole|ampicillin|'
    r'ceftriaxone|azithromycin|linezolid',
    re.I
)

abx_exclude = re.compile(
    r'ophth|ophthalmic|topical|vaginal|gel|cream|ointment|'
    r'enema|oral liquid|desensitization',
    re.I
)

abx_mask = (
    presc['TEXT'].str.contains(abx_include, na=False)
    & ~presc['TEXT'].str.contains(abx_exclude, na=False)
)
abx_patients = set(presc.loc[abx_mask, 'SUBJECT_ID'])

# Strict vasopressors
vaso_include = re.compile(
    r'norepinephrine|epinephrine|dopamine|phenylephrine|vasopressin',
    re.I
)

vaso_exclude = re.compile(
    r'dobutamine|milrinone|ophth|ophthalmic|nasal|inhal|local|lidocaine|cream|ointment',
    re.I
)

vaso_mask = (
    presc['TEXT'].str.contains(vaso_include, na=False)
    & ~presc['TEXT'].str.contains(vaso_exclude, na=False)
)
vaso_patients = set(presc.loc[vaso_mask, 'SUBJECT_ID'])

print(f'Antibiotics: {len(abx_patients)}/{total} = {pct(len(abx_patients), total):.1f}%')
print(f'Vasopressor: {len(vaso_patients)}/{total} = {pct(len(vaso_patients), total):.1f}%')

# ============================================================
# 2. Fluid from INPUTEVENTS_MV / INPUTEVENTS_CV
# ============================================================
# v3 bolus-oriented definition:
# Keep only clear resuscitation-related / bolus-like fluid items:
# - NS bolus / fluid bolus / IV bolus / ED or ER NS bolus
# - Albumin 5%
#
# Exclude general maintenance/carrier fluids:
# - plain NaCl 0.9%
# - plain LR / Ringers / Lactated Ringers
# - NS with KCL / phosphate / bicarbonate / calcium / heparin
# - irrigation / bladder / GU / Foley / eye drops / flush
# - repletion / replacement / tube/drain/catheter use
# ============================================================

print('\nReading D_ITEMS.csv for v3 bolus-oriented fluid ITEMIDs ...')

d_items = pd.read_csv(MIMIC_DIR / 'D_ITEMS.csv', usecols=['ITEMID', 'LABEL'], low_memory=False)
d_items['ITEMID'] = d_items['ITEMID'].astype(int)

# Conservative manually reviewed whitelist from your D_ITEMS output.
fluid_itemids = {
    # Albumin 5%
    30008,   # Albumin 5%
    30181,   # Serum Albumin 5%
    220864,  # Albumin 5%

    # Clear NS / fluid bolus items
    4647,    # normal saline bolus
    4970,    # NS bolus
    5199,    # NS Bolus
    5321,    # ns bolus
    40850,   # ns bolus
    40865,   # NS BOLUS
    41237,   # ns fluid boluses
    41371,   # ns fluid bolus
    41428,   # ns .9% bolus
    41467,   # NS IV bolus
    41490,   # NS bolus
    41695,   # NS fluid boluses
    42548,   # NS Bolus
    42749,   # fluid bolus NS
    42844,   # NS fluid bolus
    43014,   # ER NS BOLUSES
    44053,   # normal saline bolus
    44263,   # fluid bolus ns
    44426,   # bolus ns
    44440,   # Normal Saline Bolus
    44633,   # ns boluses
    44741,   # NS FLUID BOLUS
    44983,   # Bolus NS
    45079,   # 500 cc ns bolus
    45298,   # ED NS
    45480,   # 500cc ns bolus
    45989,   # NS Fluid Bolus
    46688,   # Floor NS Bolus
    46736,   # ER intake NS
}

available_fluid_items = d_items[d_items['ITEMID'].isin(fluid_itemids)].copy()

print('\nSelected v3 bolus-oriented fluid ITEMIDs found in D_ITEMS:')
for _, row in available_fluid_items.sort_values('ITEMID').iterrows():
    print(f"  {int(row['ITEMID'])}: {row['LABEL']}")

missing_fluid_items = sorted(fluid_itemids - set(available_fluid_items['ITEMID']))
if missing_fluid_items:
    print('\nFluid ITEMIDs not found in local D_ITEMS, ignored:')
    print(missing_fluid_items)

fluid_patients = set()

print('\nReading INPUTEVENTS_MV.csv ...')
try:
    mv = pd.read_csv(MIMIC_DIR / 'INPUTEVENTS_MV.csv', usecols=['SUBJECT_ID', 'ITEMID'], low_memory=False)
    mv = mv[mv['SUBJECT_ID'].isin(sepsis_ids)].copy()
    mv['ITEMID'] = mv['ITEMID'].astype(int)
    fluid_patients.update(mv.loc[mv['ITEMID'].isin(fluid_itemids), 'SUBJECT_ID'])
    print('  MV done')
except Exception as e:
    print(f'  MV failed: {e}')

print('Reading INPUTEVENTS_CV.csv ...')
try:
    cv = pd.read_csv(MIMIC_DIR / 'INPUTEVENTS_CV.csv', usecols=['SUBJECT_ID', 'ITEMID'], low_memory=False)
    cv = cv[cv['SUBJECT_ID'].isin(sepsis_ids)].copy()
    cv['ITEMID'] = cv['ITEMID'].astype(int)
    fluid_patients.update(cv.loc[cv['ITEMID'].isin(fluid_itemids), 'SUBJECT_ID'])
    print('  CV done')
except Exception as e:
    print(f'  CV failed: {e}')

print(f'Fluid bolus-oriented: {len(fluid_patients)}/{total} = {pct(len(fluid_patients), total):.1f}%')

# ============================================================
# 3. Lactate from LABEVENTS
# ============================================================
# Strict lactate definition:
# Only ITEMID 50813 = Lactate.
# Exclude Lactate Dehydrogenase / LDH.
# ============================================================

print('\nReading LABEVENTS.csv for lactate ...')

lactate_itemids = {50813}

try:
    d_lab = pd.read_csv(MIMIC_DIR / 'D_LABITEMS.csv', usecols=['ITEMID', 'LABEL'], low_memory=False)
    print('\nSelected lactate ITEMIDs:')
    print(d_lab[d_lab['ITEMID'].isin(lactate_itemids)].to_string(index=False))
except Exception as e:
    print(f'  Could not read D_LABITEMS for label check: {e}')

lab = pd.read_csv(MIMIC_DIR / 'LABEVENTS.csv', usecols=['SUBJECT_ID', 'ITEMID'], low_memory=False)
lab = lab[lab['SUBJECT_ID'].isin(sepsis_ids)].copy()
lab['ITEMID'] = lab['ITEMID'].astype(int)

lactate_patients = set(lab.loc[lab['ITEMID'].isin(lactate_itemids), 'SUBJECT_ID'])

print(f'Lactate: {len(lactate_patients)}/{total} = {pct(len(lactate_patients), total):.1f}%')

# ============================================================
# 4. Blood culture from MICROBIOLOGYEVENTS
# ============================================================

print('\nReading MICROBIOLOGYEVENTS.csv ...')

micro = pd.read_csv(MIMIC_DIR / 'MICROBIOLOGYEVENTS.csv', usecols=['SUBJECT_ID', 'SPEC_TYPE_DESC'], low_memory=False)
micro = micro[micro['SUBJECT_ID'].isin(sepsis_ids)].copy()
micro['SPEC_TEXT'] = micro['SPEC_TYPE_DESC'].fillna('').astype(str).str.lower()

blood_culture_patients = set(
    micro.loc[micro['SPEC_TEXT'].str.contains('blood', na=False), 'SUBJECT_ID']
)

print(f'Blood Culture: {len(blood_culture_patients)}/{total} = {pct(len(blood_culture_patients), total):.1f}%')

# ============================================================
# Final results
# ============================================================

results = [
    ('Lactate', len(lactate_patients), total, pct(len(lactate_patients), total)),
    ('Blood Culture', len(blood_culture_patients), total, pct(len(blood_culture_patients), total)),
    ('Antibiotics', len(abx_patients), total, pct(len(abx_patients), total)),
    ('Fluid_bolus_oriented', len(fluid_patients), total, pct(len(fluid_patients), total)),
    ('Vasopressor', len(vaso_patients), total, pct(len(vaso_patients), total)),
]

print('\n' + '=' * 80)
print('MIMIC3 Raw Sepsis Bundle Coverage - Strict Clinical Definition v3')
print('Fluid definition: bolus-oriented / resuscitation-related')
print('=' * 80)

for name, found, denom, percentage in results:
    print(f'{name:<24} {found:>5}/{denom:<5} = {percentage:>5.1f}%')

df = pd.DataFrame(
    results,
    columns=['indicator', 'patients_with_indicator', 'total_patients', 'coverage_percent']
)
df.to_csv(OUT, index=False)

print(f'\nResults saved to: {OUT}')
