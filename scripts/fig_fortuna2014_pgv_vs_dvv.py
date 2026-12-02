#!/usr/bin/env python
"""(2026-12-01, user: effect of the 2014 offshore M6.8 on the land stations near Fortuna)
(a) single-station dv/v (SC 1-3 Hz, 30-day backward stacks, dvv_cache) of the 14 panel-(j) stations, Sep 2013-Mar 2015,
    coloured by the M6.8 ShakeMap PGV at the station (data/sci/quake_steps/pgv_at_stations.csv); each curve minus its Sep 2013-Feb 2014 mean.
(b) dv/v change vs PGV: mean 30-75 days after minus mean of the 2 months before, for the 2014-03-10 M6.8 and the 2015-01-28 M5.7
    (similar shaking). Single windows, no random-date null test yet.
Output figures/fortuna2014_pgv_vs_dvv.png"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

R0 = '/home/seismic/LFE'
sys.path.insert(0, f'{R0}/scripts')
import dvv_cache as DC  # noqa: E402

T1, T2 = pd.Timestamp('2013-09-01'), pd.Timestamp('2015-03-01')
REF = (pd.Timestamp('2013-09-01'), pd.Timestamp('2014-02-27'))
FOR = (40.586, -124.086); kx = 111.195 * np.cos(np.radians(40.5))
X, meta = DC.pairs(DC.load(30, 'SC'), '1-3Hz', ccmin=None)
idx = pd.DatetimeIndex(DC.idx)
w = (idx >= T1) & (idx <= T2); r = (idx >= REF[0]) & (idx <= REF[1])
ok = (np.isfinite(X[:, w]).mean(1) >= 0.7) & (np.isfinite(X[:, r]).mean(1) >= 0.5)     # same station set as panel (j)
X, meta = X[ok], meta[ok].reset_index(drop=True)
meta['d'] = np.hypot((meta.lon - FOR[1]) * kx, (meta.lat - FOR[0]) * 111.195)
SM = pd.read_csv(f'{R0}/data/sci/quake_steps/pgv_at_stations.csv')
cols = {c.split('.')[1]: c for c in SM.columns if '.' in c}
Q = {'M6.8': ('2014-03-10T05:18', pd.Timestamp('2014-03-10'), ('2014-01-01', '2014-03-01'), ('2014-04-10', '2014-05-31')),
     'M5.7': ('2015-01-28T21:08', pd.Timestamp('2015-01-28'), ('2014-11-25', '2015-01-27'), ('2015-02-28', '2015-04-15'))}
rows = []
for i, s in enumerate(meta.sta if 'sta' in meta else meta.pair):
    x = pd.Series(X[i], index=idx)
    for k, (qt, _, pre, post) in Q.items():
        a, b = x[pre[0]:pre[1]], x[post[0]:post[1]]
        pg = SM.loc[SM.time.str.startswith(qt), cols[s]].values[0] if s in cols else np.nan
        rows.append(dict(sta=s, q=k, pgv=pg, step=b.mean() - a.mean() if a.count() >= 20 and b.count() >= 20 else np.nan,
                         near=meta.d[i] <= 30))
D = pd.DataFrame(rows).dropna()

fig = plt.figure(figsize=(14, 5.6))
gs = fig.add_gridspec(1, 2, width_ratios=[1.9, 1.0], wspace=0.2, left=0.06, right=0.98, top=0.86, bottom=0.12)
a1, a2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
cmap = plt.get_cmap('viridis_r'); norm = matplotlib.colors.LogNorm(0.5, 3.5)
t = idx[w]
pg68 = D[D.q == 'M6.8'].set_index('sta').pgv
for i, s in enumerate(meta.pair):
    y = X[i, w] - np.nanmean(X[i, r])
    near = meta.d[i] <= 30
    c = cmap(norm(pg68.get(s, np.nan))) if s in pg68 else '0.7'
    a1.plot(t, y, '-', color=c, lw=2.2 if near else 1.0, alpha=0.95 if near else 0.75, zorder=3 if near else 2)
    if near:
        a1.text(t[-1] + pd.Timedelta(days=4), y[np.isfinite(y)][-1], s, fontsize=8, va='center', color=c, fontweight='bold')
for k, (_, tq, _, _) in Q.items():
    a1.axvline(tq, color='#c0392b', ls='--', lw=1.2)
    a1.text(tq, 0.97, f' {k}', transform=a1.get_xaxis_transform(), color='#c0392b', fontsize=10)
a1.axvline(pd.Timestamp('2014-03-02'), color='#5e3c99', ls=':', lw=1.2)
a1.text(pd.Timestamp('2014-03-02'), 0.97, 'swarm ', transform=a1.get_xaxis_transform(), color='#5e3c99', fontsize=10, ha='right')
a1.axhline(0, color='k', lw=0.7)
a1.set_xlim(T1, T2 + pd.Timedelta(days=25)); a1.set_ylim(-0.25, 0.14); a1.set_ylabel('dv/v (%), single station 1-3 Hz, 30-day')
a1.set_title('(a) Each station, coloured by how hard the M6.8 shook it (thick = ≤ 30 km from Fortuna)', loc='left', fontsize=11)
cax = a1.inset_axes([0.03, 0.05, 0.28, 0.03])
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation='horizontal', ticks=[0.5, 1, 2, 3])
cb.ax.minorticks_off(); cb.ax.set_xticklabels(['0.5', '1', '2', '3']); cb.ax.tick_params(labelsize=8)
cb.ax.xaxis.set_label_position('top')
cb.set_label('M6.8 PGV at the station (cm/s, ShakeMap)', fontsize=8.5)
for k, (mk, fc) in (('M6.8', ('o', 'k')), ('M5.7', ('s', 'none'))):
    d = D[D.q == k]
    rho, p = spearmanr(d.pgv, d.step)
    a2.scatter(d.pgv, d.step, marker=mk, s=55, facecolor=[('#d95f02' if n else '0.35') if fc == 'k' else 'none' for n in d.near],
               edgecolor=['#d95f02' if n else '0.35' for n in d.near], lw=1.3, label=f'{k}: rank corr {rho:+.2f} (p = {p:.2f})')
    for _, e in d[d.near].iterrows():
        a2.annotate(e.sta, (e.pgv, e.step), xytext=(5, -3), textcoords='offset points', fontsize=8, color='#d95f02')
a2.axhline(0, color='k', lw=0.7)
a2.set_xscale('log'); a2.set_xticks([0.3, 0.5, 1, 2, 3]); a2.set_xticklabels(['0.3', '0.5', '1', '2', '3']); a2.minorticks_off(); a2.set_xlabel('PGV at the station (cm/s, ShakeMap)'); a2.set_ylabel('dv/v change after the quake (%)')
a2.set_title('(b) Drop vs shaking (orange = near Fortuna)', loc='left', fontsize=11)
a2.legend(loc='lower left', fontsize=8.5)
fig.suptitle('Did the 2014 offshore M6.8 shaking slow the stations near Fortuna?', fontsize=14, fontweight='bold')
fig.savefig(f'{R0}/figures/fortuna2014_pgv_vs_dvv.png', dpi=200)
print(D.round(4).to_string(index=False))
