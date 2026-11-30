#!/usr/bin/env python3
"""Station ranking for time-lapse tomography of the WHOLE repeater region, 2008-now (design study, straight rays).
Target volume: 5x5x5 km cells in the catalog box 39.8-40.8 N, 125.2-123.2 W, depth 0-35 km.
Forced stations (user): PB.B046, B047, B932, B045, NC.KCT, BK.JCC, NC.KHMB in the base set; BK.JEWT in the additions.
Sources: (a) repeater clusters (data/sci/dvv_deep_shallow/rep/clusters.csv, cl95>=0) whose repeats span >= 180 days
(bursts of a few days carry no time-lapse information), counted to stations <= 80 km epicentral;
(b) Shelly LFE families (stacks exist 2008-now) to stations <= 65 km.
A cell is 'resolved' when crossed by rays with >= 2 distinct directions (ray azimuth mod 180 in 30-deg bins).
Greedy selection: (1) base set from stations open >= 65% of 2008-01..2026-11 (velocity epochs from FDSN inventory),
(2) then additions from all permanent stations, scored with time fractions over 2019-06..now (densified era). Score = resolved target cells weighted by the station's time fraction
(a cell's weight is the max time fraction of its crossing station pairs is approximated by summing per-direction
coverage time: cell counts if >= 2 directions each with accumulated station-time >= 0.5).
Output data/sci/repeater_stations/selection_region.csv"""
import numpy as np, pandas as pd
R = '/home/seismic/LFE'; O = f'{R}/data/sci/repeater_stations'
S = pd.read_csv(f'{O}/stations.csv'); S['name'] = S.net + '.' + S.sta
d = []
for f in ('cha_ncedc.txt', 'cha_iris.txt'):
    x = pd.read_csv(f'{O}/{f}', sep='|', dtype=str); x.columns = [c.strip().lstrip('#').strip() for c in x.columns]; d.append(x)
d = pd.concat(d); d = d[d.Channel.str[:2].isin(['HH', 'BH', 'EH', 'SH', 'DP'])]
T0, T1 = pd.Timestamp('2008-01-01'), pd.Timestamp('2026-11-27')
d['t0'] = pd.to_datetime(d.StartTime.str[:19], format='ISO8601').clip(T0, T1)
e = d.EndTime.fillna('').str.strip().str[:10]
d['t1'] = pd.to_datetime(e.where((e != '') & ~e.str.startswith(('2599', '3000')), '2026-11-27')).clip(T0, T1)
days = pd.date_range(T0, T1, freq='D').values
tf, tf2 = {}, {}
for (n, s), g in d.groupby(['Network', 'Station']):
    on = np.zeros(len(days), bool)
    for a, b in zip(g.t0.values, g.t1.values):
        on |= (days >= a) & (days <= b)
    tf[f'{n}.{s}'] = on.mean()
    tf2[f'{n}.{s}'] = on[days >= np.datetime64('2019-06-01')].mean()
S['time_frac'] = S.name.map(tf)
cand = S[(S.sensor == 'velocity') & ~S.net.isin(['7D', 'Z5', '5E', 'GM', 'TA'])].copy()

k = np.cos(np.radians(40.3)); X = lambda lo: (lo + 124) * 111.195 * k; Y = lambda la: (la - 40.3) * 111.195
fam = pd.read_csv(f'{R}/data/families/shelly_family_locations.csv')
c = pd.read_csv(f'{R}/data/sci/dvv_deep_shallow/rep/clusters.csv'); c = c[c.cl95 >= 0]; c['t'] = pd.to_datetime(c.Time)
cl = c.groupby('cl95').agg(lat=('Latitude', 'median'), lon=('Longitude', 'median'), dep=('depth', 'median'),
                           span=('t', lambda t: (t.max() - t.min()).days)).reset_index()
cl = cl[cl.span >= 180]
src = pd.concat([pd.DataFrame(dict(x=X(cl.lon), y=Y(cl.lat), z=cl.dep, kind='rep', rmax=80.0)),
                 pd.DataFrame(dict(x=X(fam.lon), y=Y(fam.lat), z=fam.depth_km, kind='lfe', rmax=65.0))], ignore_index=True)
fx, fy = X(fam.lon.values), Y(fam.lat.values)
gx = np.arange(np.floor((fx.min() - 25) / 5), np.ceil((fx.max() + 25) / 5)); gy = np.arange(np.floor((fy.min() - 25) / 5), np.ceil((fy.max() + 25) / 5))
gx = np.arange(np.floor(X(-125.2) / 5), np.ceil(X(-123.2) / 5)); gy = np.arange(np.floor(Y(39.8) / 5), np.ceil(Y(40.8) / 5))
TGT = {(i, j, kz) for i in gx.astype(int) for j in gy.astype(int) for kz in range(7)}
print(f'target cells {len(TGT)}; sources: {(src.kind == "rep").sum()} repeater clusters spanning >=180 d '
      f'(of {c.cl95.nunique()}), {(src.kind == "lfe").sum()} LFE families', flush=True)

hits = {}
for r in cand.itertuples():
    sx, sy = X(r.lon), Y(r.lat); H = {}
    for q in src.itertuples():
        h = np.hypot(q.x - sx, q.y - sy)
        if h > q.rmax:
            continue
        L = np.hypot(h, q.z); t = np.linspace(0, 1, int(L / 0.5) + 2)
        az = int((np.degrees(np.arctan2(q.x - sx, q.y - sy)) % 180) // 30)
        for cell in set(zip(((sx + t * (q.x - sx)) // 5).astype(int), ((sy + t * (q.y - sy)) // 5).astype(int),
                            np.clip(t * q.z // 5, 0, 6).astype(int))):
            if cell in TGT:
                H.setdefault(cell, set()).add((az, q.kind))
    hits[r.name] = H
cand['tgt_cells'] = cand.name.map(lambda s: len(hits[s]))
cand['tgt_cells_rep'] = cand.name.map(lambda s: sum(any(k_ == 'rep' for _, k_ in v) for v in hits[s].values()))

def score(sel, W=None):
    W = W or tf
    acc = {}
    for s in sel:
        w = W[s]
        for cell, v in hits[s].items():
            for az in {a for a, _ in v}:
                acc.setdefault(cell, {}); acc[cell][az] = acc[cell].get(az, 0) + w
    return sum(sum(t >= 0.5 for t in v.values()) >= 2 for v in acc.values())

rows, sel = [], []
FORCE = {'base 2008-now': ['PB.B046', 'PB.B047', 'PB.B932', 'PB.B045', 'NC.KCT', 'BK.JCC', 'NC.KHMB'],
         'additions 2019-now': ['BK.JEWT']}
for stage, pool, nmax, W in (('base 2008-now', cand[cand.time_frac >= 0.65], 30, tf), ('additions 2019-now', cand, 30, tf2)):
    prev = score(sel, W)
    for best in FORCE[stage]:
        sel.append(best); sc = score(sel, W); q = cand.set_index('name').loc[best]
        rows.append(dict(stage=stage, station=best, resolved_cells=sc, gain=sc - prev, time_frac=round(q.time_frac, 2),
                         start=q.start, end=q.end, tgt_cells=q.tgt_cells, tgt_cells_rep=q.tgt_cells_rep, n_ev_50km=q.n_ev_50km,
                         forced=True))
        prev = sc
    for _ in range(nmax):
        opts = [s for s in pool.name if s not in sel]
        best = max(opts, key=lambda s: score(sel + [s], W)); sc = score(sel + [best], W)
        if sc - prev < 3:
            break
        sel.append(best); q = cand.set_index('name').loc[best]
        rows.append(dict(stage=stage, station=best, resolved_cells=sc, gain=sc - prev, time_frac=round(q.time_frac, 2),
                         start=q.start, end=q.end, tgt_cells=q.tgt_cells, tgt_cells_rep=q.tgt_cells_rep, n_ev_50km=q.n_ev_50km, forced=False))
        prev = sc
G = pd.DataFrame(rows); G.to_csv(f'{O}/selection_region.csv', index=False)
pd.set_option('display.width', 200); print(G.to_string(index=False))
print('resolved cells, all candidates: 2008-now weights', score(list(cand.name)), '; 2019-now weights', score(list(cand.name), tf2))
