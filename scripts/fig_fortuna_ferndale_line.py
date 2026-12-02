"""(2026-11-30, user: the offshore linear feature connects to the Fortuna cluster) Map + E-W depth section along ~40.55 N:
all ComCat M>=1.5 2008-2026 (grey), 2014 Fortuna swarm (<=5 km of 40.586N 124.086W, 12-26 km, 2014), 2015-12..2016-03 swarm near the
M6.4 hypocentre (<=3 km of 40.50N 124.30W, 12-26 km), 2022 Ferndale M6.4 +60 d aftershocks, USGS FFM subfaults with slip >= 25 % of max
(data/faults/ffm/nc73821036_FFM.geojson), slab2 top (data/slab/cas_slab2_dep_02.24.18.xyz) along 40.55 N. -> figures/fortuna_ferndale_line.png"""
import glob, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/home/seismic/LFE'; kx = 111.19 * np.cos(np.radians(40.6))
C = pd.concat([pd.read_csv(f, usecols=['time', 'latitude', 'longitude', 'depth', 'mag', 'id', 'type']) for f in glob.glob(f'{R}/data/faults/cat_ext/comcat_*.csv')]).drop_duplicates('id')
C['t'] = pd.to_datetime(C.time.str[:19]); C = C[(C.type == 'earthquake') & (C.t >= '2008-01-01') & (C.mag >= 1.5)]
near = lambda q, la, lo, r: np.hypot((q.longitude - lo) * kx, (q.latitude - la) * 111.19) <= r
F14 = C[near(C, 40.586, -124.086, 5) & C.depth.between(12, 26) & (C.t.dt.year == 2014)]
S16 = C[near(C, 40.50, -124.30, 3) & C.depth.between(12, 26) & C.t.between('2015-12-01', '2016-04-01')]
A22 = C[C.t.between('2022-12-20', '2023-02-18') & C.latitude.between(40.3, 40.8) & C.longitude.between(-125.0, -123.7)]
G = json.load(open(f'{R}/data/faults/ffm/nc73821036_FFM.geojson'))['features']
sl = np.array([x['properties']['slip'] for x in G]); XY = np.array([np.mean(np.array(x['geometry']['coordinates'][0]), axis=0) for x in G])
big = sl >= 0.25 * sl.max()
S = pd.read_csv(f'{R}/data/slab/cas_slab2_dep_02.24.18.xyz', header=None, names=['lon', 'lat', 'dep']).dropna()
S['lon'] = np.where(S.lon > 180, S.lon - 360, S.lon); s = S[S.lat.between(40.53, 40.57)].groupby((S.lon / 0.02).round() * 0.02).dep.mean()
co = pd.read_csv(f'{R}/data/maps/coast_ne10m_mtj.csv')
fig = plt.figure(figsize=(14, 10)); a = fig.add_axes([0.06, 0.40, 0.88, 0.56]); b = fig.add_axes([0.06, 0.06, 0.88, 0.28])
ext = (-125.0, -123.7, 40.25, 40.85)
a.plot(co.lon, co.lat, 'k-', lw=0.8); a.set_xlim(ext[:2]); a.set_ylim(ext[2:]); a.set_aspect(1 / np.cos(np.radians(40.55)))
bg = C[C.longitude.between(*ext[:2]) & C.latitude.between(*ext[2:])]
a.scatter(bg.longitude, bg.latitude, s=2, c='#bbb', lw=0, label=f'all M>=1.5 2008-2026')
a.scatter(XY[big, 0], XY[big, 1], s=60, marker='s', c='#fdd49e', lw=0, label='M6.4 slip >= 25 % of max (USGS)')
a.scatter(A22.longitude, A22.latitude, s=8, c='#e66101', lw=0, label=f'2022 M6.4 aftershocks, 60 d ({len(A22)})')
a.scatter(S16.longitude, S16.latitude, s=25, c='#1a9850', edgecolor='k', lw=0.3, label=f'2015-16 swarm ({len(S16)})')
a.scatter(F14.longitude, F14.latitude, s=25, c='#6a3d9a', edgecolor='k', lw=0.3, label=f'2014 Fortuna swarm ({len(F14)})')
a.plot(-124.423, 40.525, '*', ms=18, c='r', mec='k', label='2022 M6.4 epicentre'); a.legend(fontsize=8, loc='upper left'); a.grid(alpha=.3)
a.set_title('Fortuna 2014 swarm, 2015-16 swarm and the 2022 Ferndale M6.4 (Gorda slab, 15-25 km)', loc='left')
for q, c_, z in [(bg[bg.latitude.between(40.45, 40.65)], '#bbb', 1), (A22[A22.latitude.between(40.45, 40.65)], '#e66101', 2), (S16, '#1a9850', 3), (F14, '#6a3d9a', 4)]:
    b.scatter(q.longitude, q.depth, s=6 if z < 3 else 20, c=c_, lw=0, zorder=z)
b.plot(s.index, -s.values if s.mean() < 0 else s.values, 'k--', lw=1, label='slab2 top along 40.55 N'); b.invert_yaxis(); b.set_ylim(40, 0)
b.set_xlim(ext[:2]); b.set_ylabel('depth (km)'); b.set_xlabel('longitude (events 40.45-40.65 N)'); b.grid(alpha=.3); b.legend(fontsize=8, loc='lower left')
fig.savefig(f'{R}/figures/fortuna_ferndale_line.png', dpi=130); print(len(F14), len(S16), len(A22))
