"""
make_figure1_metrics.py - Figure 1 of the manuscript (BAS with controls, FID proxy), built from result files.

Reads from --results_dir: results.json (MSE-only), results_v2.json (Eq. 2, rank 8, 10,000 steps),
results_v2_r4.json, results_v2_r8s.json (rank 8, 3,000 steps), results_v2_r16.json.
Usage:  python make_figure1_metrics.py --results_dir /path/to/results --out fig1_metrics.png
"""
import argparse, json, os
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument('--results_dir', default='.')
ap.add_argument('--out', default='fig1_metrics.png')
a = ap.parse_args()
J = lambda f: json.load(open(os.path.join(a.results_dir, f)))
v1, v2, r4, r8s, r16 = J('results.json'), J('results_v2.json'), J('results_v2_r4.json'), J('results_v2_r8s.json'), J('results_v2_r16.json')

plt.rcParams.update({'font.family': ['Liberation Sans', 'DejaVu Sans'], 'font.size': 9})
fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))

# (a) BAS with controls
names = ['Ground\ntruth', 'White\nnoise', 'Pre-trained\nMSE-only', 'LoRA r=8\nMSE-only', 'Pre-trained\nEq. (2)', 'LoRA r=8\nEq. (2)']
bas = [v1['ground_truth']['BAS_std'], v1['white_noise']['BAS_std'], v1['zeroshot']['BAS_std'], v1['lora']['BAS_std'],
       v2['zeroshot']['BAS_std'], v2['lora']['BAS_std']]
wrong = [v1['gt_vs_wrong_audio']['BAS_std'], None, v1['zeroshot']['BAS_std_wrong_audio_control'],
         v1['lora']['BAS_std_wrong_audio_control'], v2['zeroshot']['BAS_std_wrong_audio_control'],
         v2['lora']['BAS_std_wrong_audio_control']]
x = np.arange(len(names)); w = 0.38; A = ax[0]
A.bar(x - w / 2, bas, w, color='#3b6ea5', label='BAS (matched audio)')
xs = [i for i, v in enumerate(wrong) if v is not None]
A.bar([i + w / 2 for i in xs], [wrong[i] for i in xs], w, color='#c9c9c9', edgecolor='#555', label='BAS (mismatched audio)')
for i, v in enumerate(bas): A.text(i - w / 2, v + 0.006, f'{v:.3f}', ha='center', fontsize=7)
A.set_xticks(x); A.set_xticklabels(names, fontsize=7.5); A.set_ylabel('BAS (higher = better)')
A.set_title('(a) Beat alignment with controls', fontsize=9.5); A.legend(fontsize=7.5, frameon=False, loc='upper right'); A.set_ylim(0, 0.34)

# (b) FID proxy
n2 = ['GT split\nfloor', 'Pre-trained\nMSE-only', 'LoRA r=8\nMSE-only', 'Pre-trained\nEq. (2)', 'LoRA r=4', 'LoRA r=8', 'LoRA r=16', 'White\nnoise']
fid = [v1['FID_proxy_gt_split_floor'], v1['zeroshot']['FID_proxy'], v1['lora']['FID_proxy'], v2['zeroshot']['FID_proxy'],
       r4['lora']['FID_proxy'], r8s['lora']['FID_proxy'], r16['lora']['FID_proxy'], v1['FID_proxy_noise']]
cols = ['#8a8a8a', '#9bb7d4', '#9bb7d4', '#3b6ea5', '#3b6ea5', '#3b6ea5', '#3b6ea5', '#8a8a8a']
B = ax[1]; B.bar(range(len(fid)), fid, color=cols)
for i, v in enumerate(fid): B.text(i, v + 0.02, f'{v:.3f}', ha='center', fontsize=7)
B.set_xticks(range(len(fid))); B.set_xticklabels(n2, fontsize=7); B.set_ylabel('FID proxy (lower = better)')
B.set_title('(b) FID proxy (LoRA ranks: 3,000 steps)', fontsize=9.5); B.set_ylim(0, 1.35)
for s in ('top', 'right'):
    A.spines[s].set_visible(False); B.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig(a.out, dpi=250); print('saved', a.out)
