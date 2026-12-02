"""(2026-11-30, user: 'a linear feature offshore if you plot all the earthquakes together') Maps of ComCat seismicity 2008-2026
(left: all, colour = depth) and 2014-03-01..2014-09-01 (right: colour = time), with the 2014 M6.8 and the Fortuna swarm.
-> figures/fortuna2014_map.png"""
import glob, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/home/seismic/LFE'
C = pd.concat([pd.read_csv(f, usecols=['time', 'latitude', 'longitude', 'depth', 'mag', 'id', 'type']) for f in glob.glob(f'{R}/data/faults/cat_ext/comcat_*.csv')]).drop_duplicates('id')
C['time'] = pd.to_datetime(C.time.str[:19]); C = C[(C.type == 'earthquake') & (C.time >= '2008-01-01') & (C.mag >= 1.5)]
co = pd.read_csv(f'{R}/data/maps/coast_ne10m_mtj.csv')
ext = (-126.6, -123.3, 39.8, 41.6)
fig, ax = plt.subplots(1, 2, figsize=(16, 8.5))
for a in ax:
    a.plot(co.lon, co.lat, '-', color='k', lw=0.7); a.set_xlim(ext[:2]); a.set_ylim(ext[2:]); a.set_aspect(1 / np.cos(np.radians(40.6)))
    a.plot(-125.134, 40.829, '*', ms=20, mfc='none', mec='r', mew=1.5); a.text(-125.12, 40.87, '2014 M6.8', color='r', fontsize=9)
    a.plot(-124.086, 40.586, 's', ms=14, mfc='none', mec='#6a3d9a', mew=1.5); a.text(-124.06, 40.62, 'Fortuna swarm', color='#6a3d9a', fontsize=9)
    a.grid(alpha=.3)
c = C.sort_values('depth', ascending=False)
s = ax[0].scatter(c.longitude, c.latitude, s=2 + 2 * (c.mag - 1.5) ** 2, c=c.depth.clip(0, 35), cmap='viridis_r', lw=0, alpha=0.6)
plt.colorbar(s, ax=ax[0], shrink=0.7, label='depth (km)'); ax[0].set_title(f'All earthquakes M>=1.5, 2008-2026 ({len(C):,})', loc='left')
w = C[C.time.between('2014-03-01', '2014-09-01')].sort_values('time')
d = (w.time - pd.Timestamp('2014-03-01')).dt.days
s = ax[1].scatter(w.longitude, w.latitude, s=6 + 6 * (w.mag - 1.5) ** 2, c=d, cmap='plasma', lw=0.2, edgecolor='k')
plt.colorbar(s, ax=ax[1], shrink=0.7, label='days after 2014-03-01'); ax[1].set_title(f'2014-03-01 to 2014-09-01 ({len(w)})', loc='left')
fig.tight_layout(); fig.savefig(f'{R}/figures/fortuna2014_map.png', dpi=120); print('ok')
