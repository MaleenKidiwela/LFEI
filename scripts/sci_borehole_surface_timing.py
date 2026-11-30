#!/usr/bin/env python
"""Direct check (user, 2026-11-27): borehole-minus-surface S timing for the Shelly families, 60-day bins, 2008-2026.
Per channel S lag of each 60-day stack vs the all-time stack (aligned run, *_Sshift_ms; +ve = later) minus that channel's median;
per family and bin: median over PB borehole channels minus median over surface channels (BK + NC) -> the catalogue (origin) time cancels.
Two surface sets: all surface stations, and a FIXED set of long-running NC surface stations (KMR, KMPB) to avoid station-set changes.
Compared with the coda common dv/v (aligned S+3-7 s inversion) and rainfall / deep soil moisture at KMR.
Usage: python -I scripts/sci_borehole_surface_timing.py"""
import glob, re
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
FAMS = [6, 7, 8, 12, 13, 17, 18, 19, 21, 22, 23, 25, 27]
Q = [pd.Timestamp(q) for q in ('2021-12-20T20:10', '2022-12-20T10:34', '2024-12-05T18:44')]; EP = [pd.Timestamp('2015-10-27'), pd.Timestamp('2016-04-28')]
rows = []
for F in FAMS:
    for f in glob.glob(f'data/sci/ducellier/timelapse/swave_dvv_shelly{F:02d}_min0_G10_bins60_ALL_tau3-7_[A-Z0-9]*.csv'):
        s = re.search(r'tau3-7_([A-Z0-9]+)\.csv$', f).group(1); D = pd.read_csv(f, parse_dates=['date']).set_index('date')
        for c in [x for x in D.columns if x.endswith('_Sshift_ms')]:
            x = D[c].dropna(); x = x - x.median()
            for d, v in x.items(): rows.append((F, s, c, d.normalize(), v))
A = pd.DataFrame(rows, columns=['fam', 'sta', 'chan', 'date', 'lag'])
A['kind'] = np.where(A.sta.str.match(r'^B\d{3}$'), 'bore', 'surf')
A['fixed'] = A.sta.isin(['KMR', 'KMPB'])
def diff(surfmask):
    b = A[A.kind == 'bore'].groupby(['fam', 'date']).lag.median(); s = A[surfmask].groupby(['fam', 'date']).lag.median()
    j = pd.concat([b.rename('b'), s.rename('s')], axis=1).dropna(); j['d'] = j.b - j.s
    g = j.groupby('date').d.agg(['mean', 'std', 'size']); g['se'] = g['std'] / np.sqrt(g['size']); return g[g['size'] >= 4]
G_all = diff(A.kind == 'surf'); G_fix = diff(A.fixed)
C = pd.read_csv('data/sci/ducellier/srcrcv_shelly_G10_bins60_tau3-7_align_nobreaks/common.csv', parse_dates=['date']).set_index('date').C
C.index = C.index.normalize()
cl = pd.read_parquet('/data/wsd02/maleen_data/dvv_attr/drivers/climate_NC.KMR.parquet')
P = cl['ghcn_prcp'].resample('MS').sum(); SM = cl['el_soil_moisture_100_to_255cm_mean'].resample('MS').mean()
def step(g, q):
    pre = g[(g.index < q) & (g.index > q - pd.Timedelta(days=365))]['mean']; post = g[(g.index >= q) & (g.index < q + pd.Timedelta(days=240))]['mean']
    return post.mean() - pre.mean(), np.sqrt(pre.var() / len(pre) + post.var() / len(post))
for lab, g in [('all surface', G_all), ('fixed KMR+KMPB', G_fix)]:
    print(lab, ' | '.join(f'{n}: {step(g, q)[0]:+.2f} ± {step(g, q)[1]:.2f} ms' for n, q in zip(['Petrolia', 'Ferndale', 'M7'], Q)))
    j = pd.concat([g['mean'].rename('d'), C.rename('C')], axis=1).dropna(); print('   corr with common coda dv/v: r = %.2f (n=%d)' % (j.corr().iloc[0, 1], len(j)))
    sm = SM.reindex(g.index, method='nearest'); jj = pd.concat([g['mean'], sm], axis=1).dropna(); print('   corr with deep soil moisture (KMR): r = %.2f' % jj.corr().iloc[0, 1])
G_all.to_csv('data/sci/ducellier/timelapse/borehole_minus_surface_all.csv'); G_fix.to_csv('data/sci/ducellier/timelapse/borehole_minus_surface_KMR_KMPB.csv')
fig, ax = plt.subplots(4, 1, figsize=(13, 12), sharex=True, gridspec_kw=dict(height_ratios=[1.3, 1.3, 1, 0.8]))
for a, g, lab in [(ax[0], G_all, 'boreholes (PB) minus ALL surface stations'), (ax[1], G_fix, 'boreholes (PB) minus fixed surface set (KMR, KMPB)')]:
    a.fill_between(g.index, g['mean'] - 2 * g.se, g['mean'] + 2 * g.se, color='0.85'); a.plot(g.index, g['mean'], 'k.-', ms=3)
    a.axhline(0, color='0.5', lw=0.5); a.set_ylim(-8, 8); a.set_ylabel('S timing (ms)\n-ve = boreholes earlier'); a.set_title(lab + ' (catalogue time cancels); mean over families ±2 SE', fontsize=10)
ax[2].plot(C.index, C, color='tab:blue'); ax[2].set_ylabel('common coda dv/v (%)'); ax[2].set_title('common coda dv/v (S+3-7 s, aligned on S)', fontsize=10)
ax[3].bar(P.index, P, width=25, color='tab:cyan'); ax[3].set_ylabel('rain (mm/month)'); a3 = ax[3].twinx(); a3.plot(SM.index, SM, color='tab:brown'); a3.set_ylabel('soil moisture 1-2.5 m', color='tab:brown')
ax[3].set_title('rain (GHCN) and ERA5-Land deep soil moisture at KMR', fontsize=10)
for a in ax:
    for q in Q: a.axvline(q, color='tab:red', ls='--', lw=0.9)
    for e in EP: a.axvline(e, color='tab:purple', ls=':', lw=0.9)
    a.grid(alpha=0.3)
fig.suptitle('Direct check: borehole vs surface S timing (red = 2021, 2022, M7 2024 quakes; purple = NC datalogger/metadata changes 2015-10-27, 2016-04-28)', fontsize=10)
fig.tight_layout(); fig.savefig('figures/borehole_minus_surface_S_timing.png', dpi=110); print('figures/borehole_minus_surface_S_timing.png')
