#!/usr/bin/env python3
"""Which stations record a repeater family, and the P/S moveout.
Left: record section of the family's best-recorded event (Z, 2-8 Hz, normalised, origin time = 0) at every station with
data, sorted by hypocentral distance; 3-D predicted P (blue) and S (red) times (tt3d.npz).
Right: map of stations; colour = number of family events with a good P measurement (CC >= 0.9 vs any family event).
Usage: python -I scripts/fig_family_moveout.py <fam_col> <family> -> figures/family_<fam_col>_<family>_moveout.png"""
import sys
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt
R = '/home/seismic/LFE'; A = f'{R}/data/sci/repeaters_2008_2026'
col, fam = sys.argv[1], int(sys.argv[2])
SR, PRE = 100.0, 10.0
C = pd.read_csv(f'{A}/clusters.csv'); C['idx'] = np.arange(len(C))
ev = C[C[col] == fam]; ids = [int(x) for x in ev.idx]
M = np.load(f'{A}/arrays/meta.npz'); stas = list(M['sta'])
T = np.load(f'{A}/tt3d.npz', allow_pickle=True)
inv = []
for fn in ('cha_ncedc.txt', 'cha_iris.txt'):
    x = pd.read_csv(f'{R}/data/sci/repeater_stations/{fn}', sep='|', dtype=str); x.columns = [k.strip().lstrip('#').strip() for k in x.columns]; inv.append(x)
inv = pd.concat(inv); inv['sta'] = inv.Network.str.strip() + '.' + inv.Station.str.strip()
st = inv.groupby('sta').agg(lat=('Latitude', lambda v: v.astype(float).median()), lon=('Longitude', lambda v: v.astype(float).median()))
D = pd.read_parquet(f'{R}/data/sci/repeater_delays/direct.parquet', filters=[('i', 'in', ids), ('band', '==', '2-8')])
D = D[D.j.isin(ids) & (D.cc >= 0.9) & ~D.edge & (D.phase == 'P') & (D.comp == 0)]
nev = pd.concat([D[['i', 'sta']].rename(columns={'i': 'e'}), D[['j', 'sta']].rename(columns={'j': 'e'})]).drop_duplicates().groupby('sta').size()
ref = int(pd.concat([D.i, D.j]).value_counts().idxmax())
lat0, lon0, z0 = ev.Latitude.median(), ev.Longitude.median(), ev.depth.median()
st['epi'] = np.hypot((st.lat - lat0) * 111.2, (st.lon - lon0) * 111.2 * np.cos(np.radians(lat0)))
st['hypo'] = np.hypot(st.epi, z0)
st['az'] = np.degrees(np.arctan2((st.lon - lon0) * np.cos(np.radians(lat0)), st.lat - lat0)) % 360
sos = butter(4, (2, 8), btype='band', fs=SR, output='sos')
fig = plt.figure(figsize=(16, 10))
a = fig.add_axes([0.10, 0.07, 0.46, 0.86])
rows = []
for s in stas:
    X = np.load(f'{A}/arrays/{s}.npy', mmap_mode='r')[ref, 0].astype(np.float32)
    if not np.isfinite(X).mean() > 0.98 or np.nanmax(np.abs(X)) == 0: continue
    y = sosfiltfilt(sos, np.nan_to_num(X)); rows.append((s, y))
rows.sort(key=lambda r: st.hypo[r[0]])
t = np.arange(len(rows[0][1])) / SR - PRE
k_s = stas.index
for k, (s, y) in enumerate(rows):
    w = (t > 0) & (t < 40)
    a.plot(t[w], k + 0.45 * y[w] / np.abs(y[w]).max(), color='k', lw=0.4)
    tp, ts = T['tp'][ref, stas.index(s)], T['ts'][ref, stas.index(s)]
    a.plot([tp, tp], [k - 0.45, k + 0.45], color='#1f6fb4', lw=1.5); a.plot([ts, ts], [k - 0.45, k + 0.45], color='#d1495b', lw=1.5)
a.set_yticks(range(len(rows)))
a.set_yticklabels([f'{s.split(".")[1]}  {st.hypo[s]:.0f} km  az {st.az[s]:.0f}  n={int(nev.get(s, 0))}' for s, _ in rows], fontsize=7)
a.set_ylim(len(rows) - 0.4, -0.6); a.set_xlim(0, 40); a.set_xlabel('s after catalog origin time')
r = C.loc[ref]
a.set_title(f'{r.Time[:10]} M{r.Magnitude} (family {fam}, depth {z0:.1f} km): Z 2-8 Hz; blue/red = 3-D predicted P/S; '
            f'label = hypocentral distance, n = family events measured', fontsize=9)
b = fig.add_axes([0.6, 0.3, 0.38, 0.6])
coast = pd.read_csv(f'{R}/data/maps/coast_ne10m_mtj.csv')
for _, g in coast.groupby('seg'): b.plot(g.lon, g.lat, color='0.5', lw=0.7)
s_all = st.loc[[s for s in stas if s in st.index]]
nn = nev.reindex(s_all.index).fillna(0)
sc = b.scatter(s_all.lon, s_all.lat, c=nn, cmap='viridis', vmin=0, vmax=len(ev), s=60, marker='^', edgecolor='k', lw=0.4)
for s in s_all.index: b.annotate(s.split('.')[1], (s_all.lon[s], s_all.lat[s]), fontsize=6, xytext=(3, 2), textcoords='offset points')
b.plot(lon0, lat0, 'r*', ms=14)
b.set_aspect(1 / np.cos(np.radians(40.3))); b.set_xlim(-125.0, -122.0); b.set_ylim(39.3, 41.4)
plt.colorbar(sc, ax=b, shrink=0.7, label=f'family events with good P (of {len(ev)})')
b.set_title('stations; red star = family', fontsize=9)
c = fig.add_axes([0.62, 0.07, 0.34, 0.17], projection='polar')
c.set_theta_zero_location('N'); c.set_theta_direction(-1)
g = s_all[nn > 0]
c.scatter(np.radians(g.az), g.epi, c=nn[nn > 0], cmap='viridis', vmin=0, vmax=len(ev), s=25, marker='^')
c.set_title('azimuth / epicentral distance (km) of recording stations', fontsize=8)
fig.savefig(f'{R}/figures/family_{col}_{fam}_moveout.png', dpi=110)
out = s_all.assign(n_events=nn.astype(int))[['epi', 'hypo', 'az', 'n_events']].round(0).sort_values('hypo')
print(out[out.n_events > 0].to_string()); print('stations with data but no good P:', list(out[out.n_events == 0].index))
