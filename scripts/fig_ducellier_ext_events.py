#!/usr/bin/env python
"""Plot extension-scan detections above a strength cut from the saved 20-Hz windows (win_<day>.npz, winidx_<day>.csv),
with the published template overlaid at the detection time. One page per detection -> PDF.
Usage: python -I scripts/fig_ducellier_ext_events.py <min_strength> [tag]"""
import sys, glob
sys.path.insert(0, '/home/seismic/LFE/scripts')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import sci_ducellier_mf as MF
mins = float(sys.argv[1]); tag = sys.argv[2] if len(sys.argv) > 2 else 'ext2026'
D = f'/data/wsd02/maleen_data/ducellier/mf/{tag}'
fs = pd.read_csv('data/sci/ducellier/families_summary.csv', dtype={'template': str, 'fam': str}).set_index('template')
rows = []
for f in sorted(glob.glob(f'{D}/winidx_*.csv')):
    w = pd.read_csv(f, dtype={'template': str}); w['day'] = f[-14:-4]; rows.append(w)
W = pd.concat(rows); W['s'] = W.cc * W.nchannel; W = W[W.s >= mins].sort_values('s', ascending=False)
print(len(W), 'detections with strength >=', mins); print(W[['template', 'time', 'cc', 'nchannel', 's']].round(3).to_string(index=False))
out = f'figures/ducellier_ext_events_min{mins:g}.pdf'
with PdfPages(out) as pdf:
    for r in W.itertuples():
        arr = np.load(f'{D}/win_{r.day}.npz')[r.wid]; keys = r.chans.split(',')
        fam = MF.families(); row = fam[fam.template == r.template].iloc[0]
        T = MF.load_templates(r.template, row.stations.split(','))
        ks = [k for k in sorted(T, key=lambda k: (k.split('_')[0], k.split('_')[1][-1])) if k in keys]
        fig, ax = plt.subplots(figsize=(12, 0.34 * len(ks) + 1.6))
        t = np.arange(arr.shape[1]) * 0.05 - 10
        for i, k in enumerate(ks):
            x = arr[keys.index(k)].astype(float)
            if np.any(x): ax.plot(t, -i + 0.42 * x / (np.abs(x).max() + 1e-20), 'k-', lw=0.6)
            y = T[k][0].data.astype(float); ty = np.arange(len(y)) * 0.05
            ax.plot(ty, -i + 0.42 * y / (np.abs(y).max() + 1e-20), 'r-', lw=0.6, alpha=0.6)
            ax.text(-10.5, -i, k.replace('_', ' '), ha='right', va='center', fontsize=7, family='monospace')
        ax.axvspan(0, row.duration, color='0.92', zorder=0); ax.set_yticks([]); ax.set_xlim(-16, 70)
        ax.set_xlabel('time after detection (s)')
        ax.set_title(f'Family {fs.loc[r.template, "fam"]} template {r.template}: detection {r.time}  strength {r.s:.2f} '
                     f'(cc {r.cc:.3f} x {r.nchannel} ch)   black = data 1.5–9 Hz, red = template', fontsize=8.5)
        fig.tight_layout(); pdf.savefig(fig, dpi=110); plt.close(fig)
print(out)
