#!/usr/bin/env python
"""Separate a timing offset (same at every station) from a path-averaged velocity change (delay proportional to S travel time) in the
S shifts of each 60-day stack. Per family and bin: shift_k = a + b * S_k over stations k (S_k = S pick time after the catalogue time;
the unknown constant origin offset only changes a). b (ms per s) = -dv/v x 1000 -> path-averaged dv/v = -b/10 %; a = timing.
Stations demeaned over time first. Averages over 13 well-sampled families (inverse-variance). Usage: python -I scripts/sci_S_timing_slope.py"""
import glob, re
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import os
EXCL = set(os.environ.get('EXCL', '').split(',')) - {''}   # stations to leave out (timing audit)
TAG = ('_excl' if EXCL else '')
FAMS = [6, 7, 8, 12, 13, 17, 18, 19, 21, 22, 23, 25, 27]; Q = [pd.Timestamp(q) for q in ('2021-12-20T20:10', '2022-12-20T10:34', '2024-12-05T18:44')]
out = []
for F in FAMS:
    pk = pd.read_csv(f'data/locations/fam{F}_3d_picks.csv'); pk['s2'] = pk.sta.str.split('.').str[1]; pk = pk.set_index('s2')
    st = {}
    for f in glob.glob(f'data/sci/ducellier/timelapse/swave_dvv_shelly{F:02d}_min0_G10_bins60_ALL_tau3-7_[A-Z0-9]*.csv'):
        s = re.search(r'tau3-7_([A-Z0-9]+)\.csv$', f).group(1); D = pd.read_csv(f, parse_dates=['date']).set_index('date')
        c = [x for x in D.columns if x.endswith('_Sshift_ms')]
        if s in EXCL: continue
        if c and s in pk.index and np.isfinite(pk.loc[s, 'S_final']): x = D[c].mean(axis=1); st[s] = x - x.median()
    T = pd.DataFrame(st); T.index = T.index.normalize(); Sk = pk.loc[T.columns, 'S_final'].values
    for d, row in T.iterrows():
        ok = row.notna().values
        if ok.sum() < 5 or np.ptp(Sk[ok]) < 3: continue
        y = row.values[ok]; X = np.c_[np.ones(ok.sum()), Sk[ok] - Sk[ok].mean()]
        r_ = np.median(np.abs(y - np.median(y))) * 1.4826 * 3; keep = np.abs(y - np.median(y)) <= max(r_, 1e-6)   # drop gross outliers
        if keep.sum() < 5: continue
        p, res, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None); rr = y[keep] - X[keep] @ p; s2 = rr @ rr / max(keep.sum() - 2, 1)
        cov = np.linalg.inv(X[keep].T @ X[keep]) * s2
        out.append(dict(fam=F, date=d, a=p[0], a_err=np.sqrt(cov[0, 0]), b=p[1], b_err=np.sqrt(cov[1, 1]), n=int(keep.sum()), spanS=np.ptp(Sk[ok])))
R = pd.DataFrame(out); R.to_csv(f'data/sci/ducellier/timelapse/S_timing_slope_per_family_bin{TAG}.csv', index=False)
def wmean(g, v, e):
    w = 1 / np.maximum(g[e], 0.05) ** 2; m = (w * g[v]).sum() / w.sum(); return pd.Series({v: m, v + '_se': np.sqrt(1 / w.sum()) * max(1, np.sqrt(((w * (g[v] - m) ** 2).sum() / w.sum()) * w.sum() / len(g) / max(len(g) - 1, 1) * len(g))), 'nf': len(g)})
A = R.groupby('date').apply(lambda g: wmean(g, 'a', 'a_err')); B = R.groupby('date').apply(lambda g: wmean(g, 'b', 'b_err'))
M = pd.concat([A, B.drop(columns='nf')], axis=1); M = M[(M.nf >= 4) & (M.index >= '2009-01-01')]
M['dvv'] = -M.b / 10; M['dvv_se'] = M.b_se / 10
M.to_csv(f'data/sci/ducellier/timelapse/S_timing_slope_network{TAG}.csv')
w = lambda s, a, b: s[(s.index >= a) & (s.index < b)].mean()
for lab, col in [('timing a (ms)', 'a'), ('path-avg dv/v from S (%)', 'dvv')]:
    print(f'{lab:26s} 2010-15 {w(M[col],"2010","2015-10"):+.3f} | Jan-Jun16 {w(M[col],"2016-01","2016-07"):+.3f} | 2017-21 {w(M[col],"2017","2021-12"):+.3f} | 2023-24 {w(M[col],"2023-03","2024-11"):+.3f} | 2025 {w(M[col],"2025-01","2025-07"):+.3f}')
print('median per-bin SE: a %.2f ms, dv/v %.3f %%' % (M.a_se.median(), M.dvv_se.median()))
fig, ax = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
ax[0].fill_between(M.index, M.a - 2 * M.a_se, M.a + 2 * M.a_se, color='0.85'); ax[0].plot(M.index, M.a, 'k.-', ms=3)
ax[0].set_ylabel('timing offset a (ms)'); ax[0].set_title('part of the S shift that is the SAME at every station (timing, or a change right at the source)', fontsize=10); ax[0].set_ylim(-8, 8)
ax[1].fill_between(M.index, M.dvv - 2 * M.dvv_se, M.dvv + 2 * M.dvv_se, color='0.85'); ax[1].plot(M.index, M.dvv, 'tab:blue', marker='.', ms=3)
ax[1].set_ylabel('path-averaged dv/v (%)'); ax[1].set_title('part that GROWS with S travel time = path-averaged velocity change (from the slope)', fontsize=10)
for a in ax:
    a.axhline(0, color='0.5', lw=0.5); a.grid(alpha=0.3)
    for q in Q: a.axvline(q, color='tab:red', ls='--', lw=0.8)
    for e in (pd.Timestamp('2015-10-27'), pd.Timestamp('2016-04-28')): a.axvline(e, color='tab:purple', ls=':', lw=0.8)
fig.suptitle('S shifts split into timing (intercept) and path-averaged velocity (slope vs S travel time); 13 families, 60-day bins, ±2 SE' + (f'; excluded: {sorted(EXCL)}' if EXCL else ''), fontsize=10)
fig.tight_layout(); fig.savefig(f'figures/S_timing_slope_split{TAG}.png', dpi=110); print(f'figures/S_timing_slope_split{TAG}.png')
