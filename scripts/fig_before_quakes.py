#!/usr/bin/env python3
"""Do repeater delays change before the big quakes?  For each mainshock, pairs whose earlier event is 1-6 yr before
the quake (reference) and whose later event falls in the 3 yr before to 0.5 yr after; source-corrected residuals
(per-pair origin time + 3-D shift fitted over all stations; scratchpad srcres.parquet / srcfit.csv).
Row 1: misfit (rms over stations of the residual, P and S) per pair vs date of later event -> a velocity change in
       part of the region raises it.  Row 2: residuals at the 4 recording stations nearest the epicentre (S).
Filled = pairs with source separation < 100 m, open = larger. Lines = 90-day running medians (filled pairs).
Usage: python -I scripts/fig_before_quakes.py <srcres.parquet> <srcfit.csv> -> figures/repeater_before_quakes.png"""
import sys
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/home/seismic/LFE'
C = pd.read_csv(f'{R}/data/sci/repeaters_2008_2026/clusters.csv'); C['t'] = pd.to_datetime(C.Time)
r = pd.read_parquet(sys.argv[1]); f = pd.read_csv(sys.argv[2]); f['dxy'] = np.hypot(f.dx_m, f.dy_m)
r = r.merge(f[['i', 'j', 'dxy']], on=['i', 'j'])
r['ti'] = C.t.values[r.i]; r['tj'] = C.t.values[r.j]
inv = []
for fn in ('cha_ncedc.txt', 'cha_iris.txt'):
    x = pd.read_csv(f'{R}/data/sci/repeater_stations/{fn}', sep='|', dtype=str); x.columns = [k.strip().lstrip('#').strip() for k in x.columns]; inv.append(x)
inv = pd.concat(inv); inv['sta'] = inv.Network.str.strip() + '.' + inv.Station.str.strip()
st = inv.groupby('sta').agg(lat=('Latitude', lambda v: v.astype(float).median()), lon=('Longitude', lambda v: v.astype(float).median()))
Q = {'2010 M6.5': '2010-01-10', '2014 M6.8': '2014-03-10', '2019 M5.6': '2019-06-23', '2021 M6.2': '2021-12-20',
     '2022 M6.4': '2022-12-20', '2024 M7.0': '2024-12-05'}
fig, ax = plt.subplots(2, 6, figsize=(22, 8), sharex=True)
for k, (lab, qd) in enumerate(Q.items()):
    q = pd.Timestamp(qd)
    ms = C[(C.t >= q) & (C.t < q + pd.Timedelta(days=1))].sort_values('Magnitude').iloc[-1]
    g = r[(r.ti < q - pd.Timedelta(days=365)) & (r.ti > q - pd.Timedelta(days=6 * 365)) &
          (r.tj > q - pd.Timedelta(days=3 * 365)) & (r.tj < q + pd.Timedelta(days=182))].copy()
    g['d'] = (g.tj - q).dt.total_seconds() / 86400
    m = g.groupby(['i', 'j']).agg(d=('d', 'first'), rms=('r', lambda v: np.sqrt(np.mean(v ** 2))), dxy=('dxy', 'first'),
                                  n=('r', 'size')).reset_index()
    m = m[m.n >= 6].sort_values('d')
    a = ax[0, k]
    for close, mk in ((True, 'o'), (False, 'o')):
        h = m[(m.dxy < 100) == close]
        a.plot(h.d, h.rms, mk, ms=3, color='#1f6fb4', mfc='#1f6fb4' if close else 'none', alpha=0.6)
    h = m[m.dxy < 100]
    if len(h) > 5:
        rm = h.set_index(pd.to_timedelta(h.d, 'D')).rms.rolling('90D', min_periods=4).median()
        a.plot(rm.index.days, rm.values, color='k', lw=1.5)
    a.axvline(0, color='r', lw=1.2); a.set_ylim(0, 12); a.set_title(f'{lab}  ({len(m)} pairs)', fontsize=10)
    # nearest recording stations
    sts = g.sta.unique()
    dist = np.hypot((st.loc[sts].lat - ms.Latitude) * 111.2, (st.loc[sts].lon - ms.Longitude) * 111.2 * np.cos(np.radians(40.3)))
    near = dist.sort_values().index[:4]
    b = ax[1, k]
    for c_, s in enumerate(near):
        h = g[(g.sta == s) & (g.phase == 'S')].sort_values('d')
        col = plt.get_cmap('tab10')(c_)
        b.plot(h.d, h.r, '.', ms=3, color=col, alpha=0.5)
        hh = h[h.dxy < 100]
        if len(hh) > 5:
            rm = hh.set_index(pd.to_timedelta(hh.d, 'D')).r.rolling('90D', min_periods=4).median()
            b.plot(rm.index.days, rm.values, color=col, lw=1.5, label=f'{s.split(".")[1]} {dist[s]:.0f} km')
        else:
            b.plot([], [], color=col, label=f'{s.split(".")[1]} {dist[s]:.0f} km')
    b.axvline(0, color='r', lw=1.2); b.axhline(0, color='k', lw=0.5); b.set_ylim(-15, 15); b.legend(fontsize=7, loc='lower left')
    b.set_xlabel('days relative to mainshock')
    a.annotate(f'epicentre {ms.Latitude:.2f}N {ms.Longitude:.2f}W', (0.02, 0.92), xycoords='axes fraction', fontsize=7)
ax[0, 0].set_ylabel('misfit: rms over stations (ms)\nfilled = separation < 100 m')
ax[1, 0].set_ylabel('S residual at 4 nearest stations (ms)')
fig.suptitle('Repeater delays before and after each mainshock (source-corrected; reference event 1-6 yr before the quake); '
             'a precursory change would show as rising misfit or a drift at nearby stations before day 0', fontsize=10)
fig.tight_layout(); fig.savefig(f'{R}/figures/repeater_before_quakes.png', dpi=105)
print('ok')
