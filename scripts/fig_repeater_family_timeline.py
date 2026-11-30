#!/usr/bin/env python3
"""Repeater family timeline: one row per family (fixed_95 by default), a dot at each repeat's date (size ~ magnitude),
rows grouped by region (offshore W of 124.6 W, Cape 124.6-124.2 W, onshore E) and sorted by longitude within each group;
right panel = number of events per family. Red dashed = 2010 M6.5, 2014 M6.8, 2019 M5.6, 2021 M6.2, 2022 M6.4,
2024 M7.0. Usage: python -I scripts/fig_repeater_family_timeline.py [fixed_95|fixed_90]
-> figures/repeater_family_timeline_<cat>.png"""
import sys
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.ticker
R = '/home/seismic/LFE'
cat = sys.argv[1] if len(sys.argv) > 1 else 'fixed_95'
C = pd.read_csv(f'{R}/data/sci/repeaters_2008_2026/clusters.csv'); C['t'] = pd.to_datetime(C.Time)
C = C[C[cat] >= 0]
f = C.groupby(cat).agg(lon=('Longitude', 'median'), lat=('Latitude', 'median'), z=('depth', 'median'), n=('t', 'size'))
f['reg'] = np.where(f.lon < -124.6, 0, np.where(f.lon < -124.2, 1, 2))
f = f.sort_values(['reg', 'lon'])
f['row'] = np.arange(len(f))
cols = ['#1f6fb4', '#d1495b', '#3a9e4f']
names = ['offshore (W of 124.6°W)', 'Cape (124.6–124.2°W)', 'onshore E (E of 124.2°W)']
C = C.join(f[['row', 'reg']], on=cat)
Q = {'2010 M6.5': '2010-01-10', '2014 M6.8': '2014-03-10', '2019 M5.6': '2019-06-23', '2021 M6.2': '2021-12-20',
     '2022 M6.4': '2022-12-20', '2024 M7.0': '2024-12-05'}
fig, (a, b) = plt.subplots(1, 2, figsize=(13, 16), sharey=True, gridspec_kw=dict(width_ratios=[5, 1]))
for k in range(3):
    g = C[C.reg == k]
    for fam, h in g.groupby(cat):
        a.plot(h.t, h.row, '-', color=cols[k], lw=0.4, alpha=0.5)
    a.scatter(g.t, g.row, s=2 + 3 * (g.Magnitude - 1.4) ** 2, color=cols[k], edgecolor='none')
    fk = f[f.reg == k]
    b.barh(fk.row, fk.n, height=1.0, color=cols[k])
    ym = fk.row.mean()
    a.annotate(f'{names[k]}\n{len(fk)} families, {fk.n.sum()} events', (pd.Timestamp('2007-03-01'), ym),
               fontsize=9, color=cols[k], ha='right', va='center', rotation=90, annotation_clip=False)
    if k < 2:
        a.axhline(fk.row.max() + 0.5, color='k', lw=0.6); b.axhline(fk.row.max() + 0.5, color='k', lw=0.6)
for lab, d in Q.items():
    a.axvline(pd.Timestamp(d), color='r', ls='--', lw=0.8)
    a.annotate(lab, (pd.Timestamp(d), -3), rotation=90, fontsize=7, color='r', ha='right', va='bottom', annotation_clip=False)
a.set_ylim(len(f), -1); a.set_xlim(pd.Timestamp('2007-10-01'), pd.Timestamp('2026-12-31'))
a.set_ylabel('family (grouped by region; west to east within each group)'); a.set_yticks([])
a.set_xlabel('date of repeat'); a.grid(axis='x', color='0.9')
a.set_title(f'Repeater families ({cat}): each dot = one repeat (size ~ magnitude), line joins a family', fontsize=10)
b.set_xscale('log'); b.set_xlabel('events in family'); b.xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); b.set_xticks([2, 5, 10, 20]); b.set_xticklabels(['2', '5', '10', '20'])
n = f.n
b.set_title(f'2 ev: {(n == 2).sum()}\n3-4: {((n >= 3) & (n <= 4)).sum()}  5-9: {((n >= 5) & (n <= 9)).sum()}  ≥10: {(n >= 10).sum()}', fontsize=8)
fig.tight_layout(); fig.savefig(f'{R}/figures/repeater_family_timeline_{cat}.png', dpi=110)
print('ok', len(f))
