#!/usr/bin/env python3
"""Map of the stations that could record the repeating earthquakes (data/sci/repeater_stations/stations.csv from
scripts/repeater_station_list.py): velocity sensors coloured by how many repeater events (2015-2026) occurred within
50 km while the station was open; temporary deployments (OBS 7D/Z5, onshore 5E/GM) as squares; accelerometer-only
stations as small grey dots. Output figures/repeater_stations_map.png"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/home/seismic/LFE'
S = pd.read_csv(f'{R}/data/sci/repeater_stations/stations.csv')
c = pd.read_csv(f'{R}/data/sci/dvv_deep_shallow/rep/clusters.csv'); c = c[c.cl95 >= 0]
g = c.groupby('cl95').agg(n=('EventID', 'size'), lat=('Latitude', 'median'), lon=('Longitude', 'median'), dep=('depth', 'median'))
coast = pd.read_csv(f'{R}/data/maps/coast_ne10m_mtj.csv'); fam = pd.read_csv(f'{R}/data/families/shelly_family_locations.csv')
temp = S.net.isin(['7D', 'Z5', '5E', 'GM', 'XQ', 'XS', '3H', 'RE', 'TA'])
v = S[S.sensor == 'velocity']; a = S[S.sensor != 'velocity']
fig, ax = plt.subplots(figsize=(13, 10))
ax.plot(coast.lon, coast.lat, 'k-', lw=0.8)
ax.scatter(g.lon, g.lat, s=6 + 4 * g.n, c=np.minimum(g.dep, 35), cmap='viridis_r', vmin=0, vmax=35, alpha=0.6,
           edgecolors='none', zorder=2, label=f'{len(g)} repeater clusters (colour = depth)')
ax.scatter(fam.lon, fam.lat, marker='*', s=40, c='darkorange', edgecolors='k', linewidths=0.3, zorder=3, label='LFE families')
ax.scatter(a.lon, a.lat, s=8, c='0.6', zorder=3, label=f'{len(a)} accelerometer-only')
norm = plt.Normalize(0, 900)
for m, sel, lab in (('^', ~temp[v.index], 'permanent'), ('s', temp[v.index], 'temporary (OBS 7D/Z5, 5E, GM AF, TA)')):
    q = v[sel.values]
    sc = ax.scatter(q.lon, q.lat, marker=m, s=30 + 0.12 * q.n_ev_100km, c=q.n_ev_50km, cmap='inferno_r', norm=norm,
                    edgecolors='k', linewidths=0.5, zorder=5, label=f'{len(q)} velocity, {lab}')
for r in v[v.n_ev_50km >= 50].itertuples():
    ax.text(r.lon + 0.02, r.lat + 0.015, r.sta, fontsize=6.5, zorder=6)
cb = fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.01); cb.set_label('repeater events within 50 km while station open (of 1002)')
ax.set_xlim(-126.4, -122.0); ax.set_ylim(38.9, 41.7); ax.set_aspect(1 / np.cos(np.radians(40.3)))
ax.set_xlabel('longitude'); ax.set_ylabel('latitude'); ax.grid(alpha=.3); ax.legend(fontsize=8, loc='lower left')
ax.set_title(f'Stations within 100 km of the repeating earthquakes (NCEDC + EarthScope FDSN inventories, open 2008–2026)\n'
             f'{len(v)} velocity-sensor stations ({(v.n_ev_50km >= 100).sum()} with ≥100 repeater events within 50 km); '
             f'symbol size ∝ events within 100 km; names shown for ≥50 events within 50 km', fontsize=10)
fig.savefig(f'{R}/figures/repeater_stations_map.png', dpi=140, bbox_inches='tight'); print('ok')
