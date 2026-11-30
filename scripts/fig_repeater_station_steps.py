#!/usr/bin/env python3
"""Candidate shallow/station changes from repeater pairs: source-corrected pair residual r (ms; per-pair 4-parameter source
fit over all stations, scratchpad srcres.parquet) vs date of the later event, for pairs whose earlier event is before
REF (so the later date crossing a quake shows a step). Running median (blue). Quake dates dotted.
-> figures/repeater_station_steps.png"""
import sys
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/home/seismic/LFE'
SR = sys.argv[1]
C = pd.read_csv(f'{R}/data/sci/repeaters_2008_2026/clusters.csv'); C['t'] = pd.to_datetime(C.Time)
r = pd.read_parquet(SR)
r['ti'] = C.t.values[r.i]; r['tj'] = C.t.values[r.j]
Q = pd.to_datetime(['2010-01-10', '2014-03-10', '2019-06-23', '2021-12-20', '2022-12-20', '2024-12-05'])
cand = [('BK.PETL', 'S', '2021-12-01'), ('BK.PETL', 'P', '2021-12-01'), ('NC.KCT', 'S', '2024-01-01'), ('NC.KCT', 'P', '2024-01-01'),
        ('BK.SPRL', 'S', '2024-01-01'), ('PB.B933', 'P', '2021-06-01'), ('PB.B046', 'S', '2024-01-01'), ('NC.KPR', 'S', '2021-06-01')]
fig, ax = plt.subplots(4, 2, figsize=(13, 11), sharex=True)
for a, (s, ph, ref) in zip(ax.ravel(), cand):
    g = r[(r.sta == s) & (r.phase == ph) & (r.ti < pd.Timestamp(ref)) & (r.ti > pd.Timestamp(ref) - pd.Timedelta(days=3 * 365))]
    g = g.sort_values('tj')
    a.plot(g.tj, g.r, '.', color='0.5', ms=3)
    if len(g) > 10:
        rm = g.set_index('tj').r.rolling('120D', min_periods=5).median()
        a.plot(rm.index, rm.values, color='#1f6fb4', lw=1.8)
    for q in Q: a.axvline(q, color='#d1495b', ls=':', lw=1)
    a.axvline(pd.Timestamp(ref), color='k', lw=0.6)
    a.axhline(0, color='k', lw=0.5); a.set_ylim(-15, 25)
    a.set_title(f'{s} {ph}: earlier event in 3 yr before {ref} (black line); n={len(g)}', fontsize=9)
    a.set_ylabel('residual (ms), + = later/slower')
fig.suptitle('Source-corrected pair delay residuals vs date of later event; red dotted = 2010, 2014, 2019, 2021, 2022, 2024 quakes', fontsize=10)
fig.tight_layout(); fig.savefig(f'{R}/figures/repeater_station_steps.png', dpi=120)
