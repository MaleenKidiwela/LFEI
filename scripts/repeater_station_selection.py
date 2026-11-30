#!/usr/bin/env python3
"""Station choice for time-lapse tomography with the repeaters (quick design study, straight rays).
Temporal: fraction of 2008-01-01..2026-11-27 covered by the station's velocity-channel epochs (inventory only; real
data gaps not checked). Spatial: straight rays cluster-median hypocentre -> station sampled every 0.5 km, binned on a
5 km x 5 km x 5 km grid (0-40 km depth); per cell count rays and the azimuth spread (ray back-azimuths in 30-deg bins).
Greedy forward selection over long-running stations (time fraction >= 0.8): each step adds the station that most
increases the number of cells sampled by rays from >= 2 distinct 30-deg azimuth bins (crossing rays).
Output data/sci/repeater_stations/selection.csv"""
import numpy as np, pandas as pd
R = '/home/seismic/LFE'; O = f'{R}/data/sci/repeater_stations'
S = pd.read_csv(f'{O}/stations.csv')
d = []
for f in ('cha_ncedc.txt', 'cha_iris.txt'):
    x = pd.read_csv(f'{O}/{f}', sep='|', dtype=str); x.columns = [c.strip().lstrip('#').strip() for c in x.columns]; d.append(x)
d = pd.concat(d); d = d[d.Channel.str[:2].isin(['HH', 'BH', 'EH', 'SH', 'DP'])]
T0, T1 = pd.Timestamp('2008-01-01'), pd.Timestamp('2026-11-27')
d['t0'] = pd.to_datetime(d.StartTime.str[:19], format='ISO8601').clip(T0, T1)
e = d.EndTime.fillna('').str.strip().str[:10]
d['t1'] = pd.to_datetime(e.where((e != '') & ~e.str.startswith(('2599', '3000')), '2026-11-27')).clip(T0, T1)
days = pd.date_range(T0, T1, freq='D').values
tf = {}
for (n, s), g in d.groupby(['Network', 'Station']):
    on = np.zeros(len(days), bool)
    for a, b in zip(g.t0.values, g.t1.values):
        on |= (days >= a) & (days <= b)
    tf[f'{n}.{s}'] = on.mean()
S['name'] = S.net + '.' + S.sta; S['time_frac'] = S.name.map(tf)
c = pd.read_csv(f'{R}/data/sci/dvv_deep_shallow/rep/clusters.csv'); c = c[c.cl95 >= 0]
cl = c.groupby('cl95').agg(lat=('Latitude', 'median'), lon=('Longitude', 'median'), dep=('depth', 'median')).reset_index()
k = np.cos(np.radians(40.3))
cx, cy = (cl.lon.values + 124) * 111.195 * k, (cl.lat.values - 40.3) * 111.195
cand = S[(S.sensor == 'velocity') & (S.n_ev_100km >= 50) & ~S.net.isin(['7D', 'Z5', '5E', 'GM', 'TA'])].copy()
cells = {}
for r in cand.itertuples():
    sx, sy = (r.lon + 124) * 111.195 * k, (r.lat - 40.3) * 111.195
    L = np.hypot(np.hypot(cx - sx, cy - sy), cl.dep.values)
    baz = (np.degrees(np.arctan2(cx - sx, cy - sy)) % 360 // 30).astype(int)    # direction cluster seen from station
    keys = set()
    for i in range(len(cl)):
        if np.hypot(cx[i] - sx, cy[i] - sy) > 100:
            continue
        t = np.linspace(0, 1, int(L[i] / 0.5) + 2)
        X, Y, Z = sx + t * (cx[i] - sx), sy + t * (cy[i] - sy), t * cl.dep.values[i]
        for q in set(zip((X // 5).astype(int), (Y // 5).astype(int), np.clip(Z // 5, 0, 7).astype(int))):
            keys.add(q + (baz[i],))
    cells[r.name] = keys
cand['n_cells'] = cand.name.map(lambda s: len({q[:3] for q in cells[s]}))

def score(sel):
    az = {}
    for s in sel:
        for q in cells[s]:
            az.setdefault(q[:3], set()).add(q[3])
    return sum(len(v) >= 2 for v in az.values()), len(az)

rows = []
for label, pool in (('long-running (>=80% of 2008-2026)', cand[cand.time_frac >= 0.8]), ('all permanent', cand)):
    sel, prev = [], 0
    for step in range(15):
        best = max((s for s in pool.name if s not in sel), key=lambda s: score(sel + [s])[0])
        sc, nc = score(sel + [best]); sel.append(best)
        rows.append(dict(pool=label, step=step + 1, station=best, cross_cells=sc, gain=sc - prev, any_cells=nc,
                         time_frac=float(pool.set_index('name').time_frac[best]),
                         n_ev_50km=int(pool.set_index('name').n_ev_50km[best])))
        prev = sc
G = pd.DataFrame(rows); G.to_csv(f'{O}/selection.csv', index=False)
pd.set_option('display.width', 200)
print(cand.sort_values('time_frac', ascending=False)[['name', 'start', 'end', 'time_frac', 'min_dist_km', 'n_ev_50km', 'n_ev_100km', 'n_cells']].head(40).to_string(index=False, float_format='%.2f'))
print(G.to_string(index=False, float_format='%.2f'))
