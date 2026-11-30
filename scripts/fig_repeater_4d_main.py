#!/usr/bin/env python3
"""Main-run block time series (repeater 4-D, epochs between big quakes): est +/- 2 sd, P and S, per block.
Input data/sci/repeater_4d/estimates_main.parquet -> figures/repeater_4d_main_blocks.png"""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/home/seismic/LFE'
t = pd.read_parquet(f'{R}/data/sci/repeater_4d/estimates_main.parquet'); t = t[t.kind == 'block']
edges = np.array([2008.0, 2010.03, 2014.19, 2019.43, 2021.97, 2022.97, 2024.93, 2026.9])
mid = 0.5 * (edges[1:] + edges[:-1])
names = ['West_5-15', 'Cape_5-15', 'EastN_5-15', 'EastS_5-15', 'West_15-45', 'Cape_15-45', 'EastN_15-45', 'EastS_15-45']
fig, ax = plt.subplots(2, 4, figsize=(15, 6.5), sharex=True, sharey=True)
for a, n in zip(ax.ravel(), names):
    for ph, c, o in (('P', '#1f6fb4', -0.15), ('S', '#d1495b', 0.15)):
        q = t[(t.name == n) & (t.phase == ph)].sort_values('epoch')
        a.errorbar(mid + o, q.est, 2 * q.sd, fmt='o', color=c, ms=4, capsize=2, label=ph)
    for e in edges[1:-1]: a.axvline(e, color='0.7', lw=0.8, ls=':')
    a.axhline(0, color='k', lw=0.6)
    r = t[t.name == n].R_diag.median()
    a.set_title(f'{n} km   (median R {r:.2f})', fontsize=10, color='k' if r > 0.6 else '0.5')
a = ax[0, 0]; a.set_ylim(-0.25, 0.25); a.legend(fontsize=8, loc='lower left')
for a in ax[:, 0]: a.set_ylabel('slowness change (%)\n+ = slower')
fig.suptitle('Repeater 4-D, main run: block slowness per epoch (time mean removed), error bars = 2 formal sd; '
             'dotted = 2010, 2014, 2019, 2021, 2022, 2024 quakes', fontsize=10)
fig.tight_layout(); fig.savefig(f'{R}/figures/repeater_4d_main_blocks.png', dpi=130)
