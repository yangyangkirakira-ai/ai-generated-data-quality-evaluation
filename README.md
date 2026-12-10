# Synthetic EHR Clinical Validation Scripts

Implementation of Layer 2 (SEP-1 bundle coverage) and Layer 3 (temporal
co-occurrence analysis) from the three-layer clinical validity framework
applied to HALO-generated synthetic sepsis EHR data (MSc dissertation,
UCD Healthcare Informatics).

## Scripts

- `layer2_bundle_coverage.py` — Computes patient-level presence of five
  SEP-1 bundle elements (lactate, blood culture, antibiotics, fluid,
  vasopressor) in the raw MIMIC-III sepsis cohort.
- `layer3_temporal_cooccurrence.py` — Analyses whether sepsis and acute
  organ failure ICD codes appear in a temporally interpretable order
  within HALO training vs. synthetic visit sequences.

## Data access

This repository contains no MIMIC-III data, derived datasets, or patient
identifiers. MIMIC-III requires PhysioNet credentialing and a signed Data
Use Agreement: https://physionet.org/content/mimiciii/

## Run

Set the relevant environment variables to point at your own local data
(see docstring at the top of each script), then:

```bash
pip install -r requirements.txt
python layer2_bundle_coverage.py
python layer3_temporal_cooccurrence.py
```
