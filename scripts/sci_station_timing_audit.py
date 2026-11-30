#!/usr/bin/env python
"""Station timing audit (2008-2026): per Shelly family and 60-day bin, each station's S shift (aligned run, channel mean, demeaned)
minus the median of the OTHER stations of that family-bin (cancels catalogue timing and anything common), then mean over families in
6-month windows. A clock/instrument timing problem shows as a station-specific step or drift. P residual likewise where good P exists.
Usage: python -I scripts/sci_station_timing_audit.py"""
import glob, re
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
rows = []
for F in range(1, 28):
    st = {}
    for f in glob.glob(f'data/sci/ducellier/timelapse/swave_dvv_shelly{F:02d}_min0_G10_bins60_ALL_tau3-7_[A-Z0-9]*.csv'):
        s = re.search(r'tau3-7_([A-Z0-9]+)\.csv$', f).group(1); D = pd.read_csv(f, parse_dates=['date']); D['date'] = D.date.dt.normalize(); D = D.set_index('date')
        c = [x for x in D.columns if x.endswith('_Sshift_ms')]
        if c: x = D[c].mean(axis=1); st[s] = x - x.median()
    if len(st) < 3: continue
    T = pd.DataFrame(st)
    for s in T.columns:
        others = T.drop(columns=s).median(axis=1); r = (T[s] - others).dropna()
        for d, v in r.items(): rows.append((F, s, d, v))
A = pd.DataFrame(rows, columns=['fam', 'sta', 'date', 'res'])
A['h'] = pd.to_datetime(A.date.dt.year.astype(str) + np.where(A.date.dt.month <= 6, '-04-01', '-10-01'))
G = A.groupby(['sta', 'fam', 'h']).res.median().reset_index().groupby(['sta', 'h']).res.agg(['mean', 'sem', 'size']).reset_index()
G = G[G['size'] >= 3]; G.to_csv('data/sci/ducellier/timelapse/station_timing_audit_S.csv', index=False)
Pp = pd.read_csv('data/sci/ducellier/timelapse/SmP_timing_bins60.csv', parse_dates=['date'])
# P residual vs other stations' S median is not available for all; show P shift minus own S shift (S-P change) per station
Pp['h'] = pd.to_datetime(Pp.date.dt.year.astype(str) + np.where(Pp.date.dt.month <= 6, '-04-01', '-10-01'))
GP = Pp.groupby(['sta', 'fam', 'h']).dSmP.median().reset_index().groupby(['sta', 'h']).dSmP.agg(['mean', 'sem', 'size']).reset_index(); GP = GP[GP['size'] >= 2]
stas = sorted(G.sta.unique()); flags = []
nc = 6; nr = int(np.ceil(len(stas) / nc)); fig, axs = plt.subplots(nr, nc, figsize=(20, 2.4 * nr), sharex=True, sharey=True); axs = axs.ravel()
for a, s in zip(axs, stas):
    g = G[G.sta == s]; a.errorbar(g.h, g['mean'], 2 * g['sem'], fmt='k.-', ms=3, lw=0.8, capsize=1, label='S residual vs other stations')
    gp = GP[GP.sta == s]
    if len(gp): a.errorbar(gp.h, gp['mean'], 2 * gp['sem'], fmt='.-', color='tab:green', ms=3, lw=0.8, capsize=1, label='S-P change')
    a.axhline(0, color='0.5', lw=0.5); a.set_ylim(-8, 8); a.grid(alpha=0.3)
    for q in ('2021-12-20', '2022-12-20', '2024-12-05'): a.axvline(pd.Timestamp(q), color='tab:red', ls='--', lw=0.6)
    for e in ('2015-10-27', '2016-04-28'): a.axvline(pd.Timestamp(e), color='tab:purple', ls=':', lw=0.6)
    # flag: any 6-month value beyond 3 ms with |z|>3, or a >2.5 ms change between first and last third of the record
    z = g['mean'] / g['sem'].clip(lower=0.3); big = g[(g['mean'].abs() > 3) & (z.abs() > 3)]
    n3 = max(len(g) // 3, 1); drift = g['mean'].iloc[-n3:].mean() - g['mean'].iloc[:n3].mean()
    flags.append(dict(sta=s, n6mo=len(g), start=g.h.min().date(), n_big=len(big), big_dates=';'.join(str(d.date())[:7] for d in big.h), drift_ms=drift, rms=g['mean'].std()))
    a.set_title(f'{s}: rms {g["mean"].std():.1f} ms, drift {drift:+.1f}', fontsize=8, color='tab:red' if (len(big) >= 2 or abs(drift) > 2.5) else 'k')
for a in axs[len(stas):]: a.axis('off')
axs[0].legend(fontsize=6)
fig.suptitle('Station timing audit: S timing of each station relative to the other stations of the same family (6-month means ±2 SE; catalogue time cancels); '
             'green = S-P change where good P; red title = flagged', fontsize=10)
fig.tight_layout(); fig.savefig('figures/station_timing_audit.png', dpi=95); print('figures/station_timing_audit.png')
Fl = pd.DataFrame(flags).sort_values('rms', ascending=False); Fl.to_csv('data/sci/ducellier/timelapse/station_timing_audit_flags.csv', index=False)
print(Fl.round(2).to_string(index=False))
