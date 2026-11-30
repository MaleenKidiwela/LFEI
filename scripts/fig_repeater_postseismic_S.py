#!/usr/bin/env python3
"""Post-quake S/P delay jumps at all stations from repeater pairs (source-corrected residuals, scratchpad srcres.parquet):
jump = median over families of residual for later event 0-30 d after the quake minus 0-2 yr before (earlier event in the
2 yr before the quake). Maps for the 2021 M6.2 and 2024 M7.0; time series of the Cape cluster (KCT, PETL, WLKR, KSM, KPR,
RBOW) vs other stations around the 2024 M7.0. -> figures/repeater_postseismic_S.png
Usage: python -I scripts/fig_repeater_postseismic_S.py <srcres.parquet> <srcfit.csv>"""
import sys
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/home/seismic/LFE'
C = pd.read_csv(f'{R}/data/sci/repeaters_2008_2026/clusters.csv'); C['t'] = pd.to_datetime(C.Time)
r = pd.read_parquet(sys.argv[1])
r['ti'] = C.t.values[r.i]; r['tj'] = C.t.values[r.j]; r['fam'] = C.fixed_90.values[r.i]
inv = []
for fn in ('cha_ncedc.txt', 'cha_iris.txt'):
    x = pd.read_csv(f'{R}/data/sci/repeater_stations/{fn}', sep='|', dtype=str); x.columns = [k.strip().lstrip('#').strip() for k in x.columns]; inv.append(x)
inv = pd.concat(inv); inv['sta'] = inv.Network.str.strip() + '.' + inv.Station.str.strip()
st = inv.groupby('sta').agg(lat=('Latitude', lambda v: v.astype(float).median()), lon=('Longitude', lambda v: v.astype(float).median()))
CAPE = ['NC.KCT', 'BK.PETL', 'BK.WLKR', 'NC.KSM', 'NC.KPR', 'BK.RBOW']


def jump(q):
    g = r[(r.ti < q) & (r.ti > q - pd.Timedelta(days=730))]
    dt = (g.tj - q).dt.total_seconds() / 86400
    a = g[(dt > -730) & (dt < 0)].groupby(['sta', 'phase', 'fam']).r.median().groupby(['sta', 'phase']).median()
    b = g[(dt > 0) & (dt < 30)].groupby(['sta', 'phase', 'fam']).r.median().groupby(['sta', 'phase']).agg(['median', 'count'])
    b = b[b['count'] >= 3]
    return (b['median'] - a.reindex(b.index)).dropna().rename('jump').reset_index().join(st, on='sta')


fig = plt.figure(figsize=(14, 9))
for k, (lab, q) in enumerate((('2021-12-20 M6.2', '2021-12-20 20:10'), ('2024-12-05 M7.0', '2024-12-05 18:44'))):
    J = jump(pd.Timestamp(q))
    for m, ph in enumerate('SP'):
        a = fig.add_subplot(2, 4, 1 + 2 * k + m)
        g = J[J.phase == ph]
        sc = a.scatter(g.lon, g.lat, c=g.jump, cmap='RdBu_r', vmin=-10, vmax=10, s=70, edgecolor='k', lw=0.4)
        for s in g.itertuples():
            if abs(s.jump) > 3: a.annotate(s.sta.split('.')[1], (s.lon, s.lat), fontsize=7, xytext=(3, 3), textcoords='offset points')
        a.plot(-124.41, 40.44, 'k*', ms=9)
        a.set_xlim(-124.9, -123.0); a.set_ylim(39.5, 41.3); a.set_title(f'{lab}: {ph} jump (0-30 d)', fontsize=9)
        a.set_aspect(1 / np.cos(np.radians(40.3)))
plt.colorbar(sc, ax=fig.axes, shrink=0.45, location='right', label='ms, + = slower (relative)')
a = fig.add_axes([0.07, 0.07, 0.8, 0.36])
q = pd.Timestamp('2024-12-05 18:44')
g = r[(r.ti < q) & (r.ti > q - pd.Timedelta(days=730))].copy()
g['d'] = (g.tj - q).dt.total_seconds() / 86400
g = g[(g.d > -400) & (g.d < 600)]
for grp, sel, c in (('Cape cluster S', g.sta.isin(CAPE) & (g.phase == 'S'), '#d1495b'),
                    ('Cape cluster P', g.sta.isin(CAPE) & (g.phase == 'P'), '#f0a35e'),
                    ('other stations S', ~g.sta.isin(CAPE) & (g.phase == 'S'), '#1f6fb4')):
    h = g[sel].groupby(['j', 'fam']).agg(d=('d', 'first'), r=('r', 'median')).sort_values('d')
    a.plot(h.d, h.r, '.', color=c, ms=3, alpha=0.4)
    rm = h.set_index(pd.to_timedelta(h.d, 'D')).r.rolling('30D', min_periods=4).median()
    a.plot(rm.index.days, rm.values, color=c, lw=2, label=f'{grp} (30-d running median)')
a.axvline(0, color='k', lw=1); a.axhline(0, color='k', lw=0.5); a.set_ylim(-10, 20)
a.set_xlabel('days after 2024-12-05 M7.0 (later event of pair; earlier event within 2 yr before)')
a.set_ylabel('residual (ms)'); a.legend(fontsize=8, loc='upper right')
a.set_title('Per later event: median residual over the station group (Cape cluster: KCT, PETL, WLKR, KSM, KPR, RBOW)', fontsize=9)
fig.savefig(f'{R}/figures/repeater_postseismic_S.png', dpi=120)
