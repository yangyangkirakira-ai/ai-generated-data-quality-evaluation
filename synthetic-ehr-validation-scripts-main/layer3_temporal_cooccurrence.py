"""
Layer 3: Temporal Granularity Check and Co-occurrence Structure Analysis
============================================================
Assesses whether sepsis and acute organ failure ICD codes appear in a
temporally interpretable order within HALO-generated visit sequences,
comparing the training (real) and synthetic datasets.

Paths are NOT hardcoded. Set the following environment variables
before running (or edit the defaults below):

    export LAYER3_TRAIN=/path/to/your/trainData.pkl
    export LAYER3_SYNTHETIC=/path/to/your/haloDataset_converted.pkl
    export LAYER3_OUT=/path/to/your/output_dir

These .pkl files are generated locally by training HALO-Inpatient
(https://github.com/btheodorou99/HALO_Inpatient) on MIMIC-III derived
data. MIMIC-III access requires PhysioNet credentialing; this script
does not include, generate, or redistribute any MIMIC-III data or
derived patient-level datasets.
"""

import os
import pickle
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

TRAIN = os.environ.get('LAYER3_TRAIN', './data/trainData.pkl')
SYNTHETIC = os.environ.get('LAYER3_SYNTHETIC', './data/haloDataset_converted.pkl')
OUT_DIR = Path(os.environ.get('LAYER3_OUT', './output/layer3'))
OUT_DIR.mkdir(parents=True, exist_ok=True)

sepsis_codes = {
    716, 749, 2640, 2865, 3066, 4279, 4299, 4666,
    5371, 5552, 5670, 5948, 6111, 6127, 6152, 6463
}

organ_codes = {
    540, 570, 3865, 605, 5969, 6955, 7201
}

def compute_funnel(data, label):
    total = len(data)
    both = 0
    same = 0
    cross = 0

    for p in data:
        visits = p['visits']
        has_s = any(set(int(c) for c in v[0]) & sepsis_codes for v in visits)
        has_o = any(set(int(c) for c in v[0]) & organ_codes for v in visits)
        if not (has_s and has_o):
            continue
        both += 1
        first_s = next(i for i, v in enumerate(visits) if set(int(c) for c in v[0]) & sepsis_codes)
        first_o = next(i for i, v in enumerate(visits) if set(int(c) for c in v[0]) & organ_codes)
        if first_s == first_o:
            same += 1
        else:
            cross += 1

    both_pct_total = both / total * 100 if total > 0 else 0
    same_pct_both = same / both * 100 if both > 0 else 0
    cross_pct_both = cross / both * 100 if both > 0 else 0

    print(f'\n{label}:')
    print(f'  Total patients: {total}')
    print(f'  Both code groups present: {both} ({both_pct_total:.1f}%)')
    print(f'  Same admission co-occurrence: {same} ({same_pct_both:.1f}%)')
    print(f'  Different admissions: {cross} ({cross_pct_both:.1f}%)')

    return {
        'label': label,
        'total': total,
        'both': both,
        'same': same,
        'cross': cross,
        'both_pct_total': both_pct_total,
        'same_pct_both': same_pct_both,
        'cross_pct_both': cross_pct_both,
    }

print('Loading training data...')
with open(TRAIN, 'rb') as f:
    train_data = pickle.load(f)
train_r = compute_funnel(train_data, 'Training Data (Real)')

print('Loading synthetic data...')
with open(SYNTHETIC, 'rb') as f:
    synth_data = pickle.load(f)
synth_r = compute_funnel(synth_data, 'Synthetic Data (HALO)')

table_rows = [
    ['Total patients',
     f"{train_r['total']}",
     f"{synth_r['total']}"],
    ['Both sepsis & acute organ failure codes present',
     f"{train_r['both']} ({train_r['both_pct_total']:.1f}%)",
     f"{synth_r['both']} ({synth_r['both_pct_total']:.1f}%)"],
    ['Same admission co-occurrence (both codes in visit 0, unordered)',
     f"{train_r['same']} ({train_r['same_pct_both']:.1f}%)",
     f"{synth_r['same']} ({synth_r['same_pct_both']:.1f}%)"],
    ['Different admissions (codes span across multiple episode visit 0s)',
     f"{train_r['cross']} ({train_r['cross_pct_both']:.1f}%)",
     f"{synth_r['cross']} ({synth_r['cross_pct_both']:.1f}%)"],
]

df = pd.DataFrame(table_rows, columns=['Stage', 'Training Data (Real)', 'Synthetic Data (HALO)'])
csv_path = OUT_DIR / 'layer3_funnel_table.csv'
df.to_csv(csv_path, index=False)
print(f'\nCSV saved: {csv_path}')

fig, ax = plt.subplots(figsize=(12, 4))
ax.axis('off')
table = ax.table(
    cellText=table_rows,
    colLabels=['Stage', 'Training Data (Real)', 'Synthetic Data (HALO)'],
    cellLoc='center', loc='center', colWidths=[0.52, 0.24, 0.24])
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1.2, 2.4)
for (row, col), cell in table.get_celld().items():
    if row == 0:
        cell.set_facecolor('#1565C0')
        cell.set_text_props(color='white', fontweight='bold')
    elif row == 1:
        cell.set_facecolor('#E3F2FD')
    elif row == 3:
        cell.set_facecolor('#FFF9C4')
    elif row == 4:
        cell.set_facecolor('#FFEBEE')
    elif row % 2 == 0:
        cell.set_facecolor('#F5F5F5')
    cell.set_edgecolor('#BDBDBD')
plt.title(
    'Layer 3 Temporal Validation: ICD Code Co-occurrence Analysis\n'
    'Conclusion: ICD codes aggregated in visit 0 as unordered set, temporal ordering structurally infeasible',
    fontsize=12, fontweight='bold', pad=20)
funnel_png = OUT_DIR / 'layer3_funnel_table.png'
plt.savefig(funnel_png, dpi=300, bbox_inches='tight')
plt.close()
print(f'Funnel table image saved: {funnel_png}')

fig, ax = plt.subplots(figsize=(8, 6))
datasets = ['Training Data (Real)', 'Synthetic Data (HALO)']
same_vals = [train_r['same_pct_both'], synth_r['same_pct_both']]
cross_vals = [train_r['cross_pct_both'], synth_r['cross_pct_both']]
x = list(range(len(datasets)))
bar_width = 0.35
bars1 = ax.bar([i - bar_width / 2 for i in x], same_vals, width=bar_width,
    label='Same HALO visit')
bars2 = ax.bar([i + bar_width / 2 for i in x], cross_vals, width=bar_width,
    label='Different HALO visits')
for bars in [bars1, bars2]:
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1, f'{h:.1f}%',
            ha='center', va='bottom', fontsize=10)
ax.set_ylabel('Percentage among patients with both code groups (%)')
ax.set_xticks(x)
ax.set_xticklabels(datasets)
ax.set_ylim(0, 100)
ax.legend(frameon=False)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
fig2_png = OUT_DIR / 'layer3_same_vs_cross_visit.png'
fig2_pdf = OUT_DIR / 'layer3_same_vs_cross_visit.pdf'
plt.savefig(fig2_png, dpi=300, bbox_inches='tight')
plt.savefig(fig2_pdf, bbox_inches='tight')
plt.close()
print(f'Figure 2 PNG saved: {fig2_png}')
print(f'Figure 2 PDF saved: {fig2_pdf}')
