#!/usr/bin/env python
"""(2026-12-01, user: 'plot these stations') Map of the study stations <= 30 km from the 2014 Fortuna swarm centre
(40.586 N, 124.086 W; as fig_paper_fortuna2014.py). Filled = the 4 used in panel (j) (SC 1-3 Hz, coverage 2013-15).
Stations from data/sci/repeater_stations/final_stations.csv. Output figures/fortuna2014_near_stations.png"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/home/seismic/LFE'
st = pd.read_csv(f'{R}/data/sci/repeater_stations/final_stations.csv')
coast = pd.read_csv(f'{R}/data/maps/coast_ne10m_mtj.csv')
sw = pd.read_csv(f'{R}/data/sci/quake_steps/pgv_at_stations.csv', nrows=0)
FOR = (40.586, -124.086); kx = 111.195 * np.cos(np.radians(40.5))
st['d'] = np.hypot((st.lon - FOR[1]) * kx, (st.lat - FOR[0]) * 111.195)
st = st[st.station.isin(sw.columns)]
near = st[st.d <= 30]; far = st[st.d > 30]
OFF = {'B045': (8, 6), 'KMPB': (-14, -20), 'KCR': (8, -14), 'BJES': (8, 4)}
USED = ['PB.B045', 'NC.KMPB', 'NC.KCT', 'BK.JCC']
fig, ax = plt.subplots(figsize=(8.5, 5.6))
for _, g in coast.groupby('seg'):
    ax.plot(g.lon, g.lat, '-', color='0.4', lw=0.8)
th = np.linspace(0, 2 * np.pi, 200)
ax.plot(FOR[1] + 30 * np.cos(th) / kx, FOR[0] + 30 * np.sin(th) / 111.195, '--', color='#5e3c99', lw=1.2)
ax.scatter(far.lon, far.lat, marker='^', s=40, fc='none', ec='0.6', lw=0.8, label='other study stations')
for _, r in near.iterrows():
    u = r.station in USED
    ax.scatter(r.lon, r.lat, marker='^', s=120, fc='#d95f02' if u else 'white', ec='k', lw=1.0, zorder=4)
    ax.annotate(f"{r.station.split('.')[1]} ({r.d:.0f} km)", (r.lon, r.lat), xytext=OFF.get(r.station.split('.')[1], (6, 5)), textcoords='offset points',
                fontsize=10, fontweight='bold' if u else 'normal', zorder=5)
ax.plot(FOR[1], FOR[0], '*', ms=18, color='#5e3c99', mec='k', zorder=5)
ax.text(FOR[1] - 0.02, FOR[0] + 0.03, '2014 Fortuna swarm', color='#5e3c99', fontsize=10, ha='right')
ax.scatter([], [], marker='^', s=120, fc='#d95f02', ec='k', label='used in panel (j) (1-3 Hz dv/v, 2013-15)')
ax.scatter([], [], marker='^', s=120, fc='white', ec='k', label='within 30 km, not in panel (j)')
ax.plot([], [], '--', color='#5e3c99', label='30 km from swarm')
ax.set_xlim(-124.75, -123.4); ax.set_ylim(40.2, 40.95); ax.set_aspect(1 / np.cos(np.radians(40.58)))
ax.set_xlabel('Longitude (°)'); ax.set_ylabel('Latitude (°)')
ax.legend(loc='lower right', fontsize=9, framealpha=0.95)
ax.set_title('Study stations within 30 km of the 2014 Fortuna swarm', fontsize=12)
fig.tight_layout(); fig.savefig(f'{R}/figures/fortuna2014_near_stations.png', dpi=200)
print(near[['station', 'd', 'start', 'end']].sort_values('d').to_string(index=False))
