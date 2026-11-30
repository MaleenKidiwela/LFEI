#!/usr/bin/env python
"""Map + depth section of the repeating-earthquake clusters used for repeater coda dv/v
(data/sci/dvv_deep_shallow/rep/clusters.csv, cl95 >= 0), the 9 stations used, and the LFE families."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
c = pd.read_csv('data/sci/dvv_deep_shallow/rep/clusters.csv'); cl = c[c.cl95 >= 0]
g = cl.groupby('cl95').agg(n=('EventID', 'size'), lat=('Latitude', 'median'), lon=('Longitude', 'median'), dep=('depth', 'median'))
g['cls'] = np.where(g.dep < 10, 'shallow (<10 km)', np.where(g.dep > 15, 'deep (>15 km)', 'mid 10–15 km (not used)'))
col = {'shallow (<10 km)': 'C0', 'deep (>15 km)': 'C3', 'mid 10–15 km (not used)': '0.6'}
st = pd.read_csv('data/stations/candidate_channels_65km_2008_2026.csv').groupby(['net', 'sta'])[['lat', 'lon']].first()
used = ['BK.BRIC', 'BK.HAYF', 'NC.KMPB', 'NC.KMR', 'PB.B045', 'PB.B046', 'PB.B047', 'PB.B049', 'PB.B932']
fam = pd.read_csv('data/families/shelly_family_locations.csv'); coast = pd.read_csv('data/maps/coast_ne10m_mtj.csv')
fig = plt.figure(figsize=(14, 8)); ax = fig.add_axes([0.05, 0.08, 0.55, 0.85]); ax2 = fig.add_axes([0.66, 0.08, 0.32, 0.85])
ax.plot(coast.lon, coast.lat, 'k-', lw=1)
for k, h in g.groupby('cls'):
    ax.scatter(h.lon, h.lat, s=12 + 10 * h.n, c=col[k], alpha=0.7, edgecolors='k', linewidths=0.3, label=f'{k}: {len(h)} clusters, {int(h.n.sum())} events')
    ax2.scatter(h.lon, h.dep, s=12 + 10 * h.n, c=col[k], alpha=0.7, edgecolors='k', linewidths=0.3)
ax.scatter(fam.lon, fam.lat, marker='*', s=60, c='darkorange', edgecolors='k', linewidths=0.3, label='LFE families', zorder=4)
ax2.scatter(fam.lon, fam.depth_km, marker='*', s=60, c='darkorange', edgecolors='k', linewidths=0.3, zorder=4)
for s in used:
    n, k = s.split('.'); la, lo = st.loc[(n, k)]
    ax.plot(lo, la, 'k^', ms=9, zorder=5); ax.text(lo + 0.02, la + 0.02, k, fontsize=8, zorder=5)
ax.plot([], [], 'k^', label='9 stations used'); ax.legend(fontsize=8, loc='lower left')
ax.set_xlim(-125.3, -123.1); ax.set_ylim(39.75, 40.85); ax.set_aspect(1 / np.cos(np.radians(40.3)))
ax.set_xlabel('longitude'); ax.set_ylabel('latitude'); ax.grid(alpha=.3)
ax.set_title('Repeating-earthquake clusters used for repeater coda dv/v (NCSN M≥1.5, 2015–2026, CC ≥ 0.95)\nsymbol size ∝ events per cluster (median 2)', fontsize=10)
ax2.invert_yaxis(); ax2.axhspan(10, 15, color='0.9', zorder=0); ax2.set_xlabel('longitude'); ax2.set_ylabel('depth (km)'); ax2.grid(alpha=.3)
ax2.set_title('Depth section (grey band = excluded 10–15 km)', fontsize=10); ax2.set_xlim(-125.3, -123.1)
fig.savefig('figures/repeater_clusters_map.png', dpi=130)
print(g.cls.value_counts().to_string())
