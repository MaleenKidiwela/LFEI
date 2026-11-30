#!/usr/bin/env python3
"""Changes along each path: map of source->station paths (straight lines in map view, family median epicentre to
station) coloured by the travel-time change across a date, dt/T in % (+ = slower), from source-corrected pair residuals
(scratchpad srcres.parquet: per-pair origin time + 3-D shift fitted over all stations).
Per path (family x station x phase): median residual over pairs with earlier event in [date-W, date) and later event in
(date, date+W]; T = 3-D travel time (tt3d.npz). Paths with >= 1 pair; thicker = more pairs.
Columns: dates (quakes and a quiet control date); rows: P, S.
Usage: python -I scripts/fig_path_changes.py <srcres.parquet> -> figures/repeater_path_changes.png"""
import sys
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
R = '/home/seismic/LFE'
C = pd.read_csv(f'{R}/data/sci/repeaters_2008_2026/clusters.csv'); C['t'] = pd.to_datetime(C.Time)
T = np.load(f'{R}/data/sci/repeaters_2008_2026/tt3d.npz', allow_pickle=True); stas = list(T['sta'])
r = pd.read_parquet(sys.argv[1])
r['ti'] = C.t.values[r.i]; r['tj'] = C.t.values[r.j]; r['fam'] = C.fixed_90.values[r.i]
col = np.array([stas.index(s) for s in r.sta])
r['tt'] = np.where(r.phase == 'P', T['tp'][r.i.values, col], T['ts'][r.i.values, col])
inv = []
for fn in ('cha_ncedc.txt', 'cha_iris.txt'):
    x = pd.read_csv(f'{R}/data/sci/repeater_stations/{fn}', sep='|', dtype=str); x.columns = [k.strip().lstrip('#').strip() for k in x.columns]; inv.append(x)
inv = pd.concat(inv); inv['sta'] = inv.Network.str.strip() + '.' + inv.Station.str.strip()
st = inv.groupby('sta').agg(lat=('Latitude', lambda v: v.astype(float).median()), lon=('Longitude', lambda v: v.astype(float).median()))
fl = C[C.fixed_90 >= 0].groupby('fixed_90')[['Latitude', 'Longitude']].median()
coast = pd.read_csv(f'{R}/data/maps/coast_ne10m_mtj.csv')
W = pd.Timedelta(days=3 * 365)
D = [('2014 M6.8', '2014-03-10'), ('quiet control 2017-06-01', '2017-06-01'), ('2021 M6.2', '2021-12-20'), ('2024 M7.0', '2024-12-05')]
fig, ax = plt.subplots(2, len(D), figsize=(5.2 * len(D), 10))
cmap = plt.get_cmap('RdBu_r'); vmax = 0.1
for k, (lab, d) in enumerate(D):
    q = pd.Timestamp(d)
    g = r[(r.ti < q) & (r.ti >= q - W) & (r.tj > q) & (r.tj <= q + W)]
    p = g.groupby(['fam', 'sta', 'phase']).agg(res=('r', 'median'), tt=('tt', 'median'), n=('r', 'size')).reset_index()
    p['dvt'] = 100 * p.res / 1000 / p.tt
    for m, ph in enumerate('PS'):
        a = ax[m, k]
        for _, cg in coast.groupby('seg'): a.plot(cg.lon, cg.lat, color='0.5', lw=0.7)
        h = p[p.phase == ph].sort_values('dvt', key=abs)
        segs = [[(fl.Longitude[f], fl.Latitude[f]), (st.lon[s], st.lat[s])] for f, s in zip(h.fam, h.sta)]
        lc = LineCollection(segs, colors=cmap(0.5 + np.clip(h.dvt, -vmax, vmax) / (2 * vmax)),
                            linewidths=0.4 + 0.5 * np.log2(h.n.clip(1, 16)), alpha=0.8)
        a.add_collection(lc)
        a.plot(fl.loc[h.fam.unique()].Longitude, fl.loc[h.fam.unique()].Latitude, 'k.', ms=3)
        ss = st.loc[h.sta.unique()]; a.plot(ss.lon, ss.lat, 'k^', ms=5, mfc='w')
        ms = C[(C.t >= q) & (C.t < q + pd.Timedelta(days=1))]
        if len(ms) and ms.Magnitude.max() >= 5: e = ms.loc[ms.Magnitude.idxmax()]; a.plot(e.Longitude, e.Latitude, 'r*', ms=16, mec='k')
        a.set_xlim(-125.3, -122.9); a.set_ylim(39.5, 41.3); a.set_aspect(1 / np.cos(np.radians(40.3)))
        a.set_title(f'{lab} {ph}: {len(h)} paths, median |dt/T| {h.dvt.abs().median():.3f} %', fontsize=9)
sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(-vmax, vmax))
fig.colorbar(sm, ax=ax, shrink=0.5, label='travel-time change dt/T (%), + = slower (= -dv/v)')
fig.suptitle('Travel-time change along each source-station path across a date (pairs: earlier event within 3 yr before, '
             'later within 3 yr after; source-corrected). Red star = mainshock.', fontsize=10)
fig.savefig(f'{R}/figures/repeater_path_changes.png', dpi=105)
print('ok')
