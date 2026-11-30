#!/usr/bin/env python
"""Map + depth section of the Ducellier & Creager (2022) subduction LFE families used in our scan (32 families,
59 templates; locations from data/sci/ducellier/families_summary.csv) with the MTJ (Shelly) families for reference."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
REPO = '/data/wsd02/maleen_data/ducellier/gh_catalog/catalog-master'
f = pd.read_csv(f"{REPO}/data/Ducellier/families_permanent.txt", sep=r"\s+", header=None, names=["template", "stations", "duration"], dtype={"template": str})
th = pd.read_csv(f"{REPO}/data/Ducellier/threshold_cc.txt", sep=r"\s+", header=None, names=["template", "thr_fame", "thr_perm"], dtype={"template": str})
F = f.merge(th, on='template'); used = F[(F.thr_perm > 0) & ~F.template.str.startswith(("080326", "080328"))]
fs = pd.read_csv('data/sci/ducellier/families_summary.csv', dtype={'template': str, 'fam': str})
D = used.merge(fs[['template', 'fam', 'lat', 'lon', 'depth', 'n']], on='template')
G = D.groupby('fam').agg(lat=('lat', 'median'), lon=('lon', 'median'), depth=('depth', 'median'), ntempl=('template', 'size'), n=('n', 'sum')).reset_index()
sh = pd.read_csv('data/families/shelly_family_locations.csv'); coast = pd.read_csv('data/maps/coast_ne10m_mtj.csv')
fig = plt.figure(figsize=(15, 9)); ax = fig.add_axes([0.06, 0.16, 0.50, 0.76]); ax2 = fig.add_axes([0.66, 0.16, 0.31, 0.76])
tr = pd.read_csv('data/sci/ducellier/pnsn_tremor_south.csv')
hb = ax.hexbin(tr.lon, tr.lat, gridsize=70, extent=(-124.6, -122.2, 39.8, 41.9), bins='log', mincnt=1, cmap='Greys', alpha=0.75, zorder=1)
plt.colorbar(hb, cax=fig.add_axes([0.08, 0.06, 0.22, 0.02]), orientation='horizontal', label=f'PNSN tremor windows 2009–2026 (log count, n={len(tr):,})')
ax.plot(coast.lon, coast.lat, 'k-', lw=1)
sc = ax.scatter(G.lon, G.lat, c=G.depth, cmap='viridis_r', s=40 + 4 * np.sqrt(G.n), edgecolors='k', zorder=3, label='Ducellier families (32)')
for r in G.itertuples(): ax.text(r.lon + 0.02, r.lat + 0.02, r.fam, fontsize=7)
ax.scatter(sh.lon, sh.lat, marker='*', s=70, c='orangered', edgecolors='k', linewidths=0.3, label='MTJ (Shelly) families (27)', zorder=4)
ax.legend(loc='lower left', fontsize=8); plt.colorbar(sc, cax=fig.add_axes([0.34, 0.06, 0.22, 0.02]), orientation='horizontal', label='LFE family depth (km)')
ax.set_xlim(-124.6, -122.2); ax.set_ylim(39.8, 41.9); ax.set_aspect(1 / np.cos(np.radians(40.8))); ax.grid(alpha=.3)
ax.set_xlabel('longitude'); ax.set_ylabel('latitude')
ax.set_title('Ducellier & Creager (2022) families in our scan (32) and the PNSN tremor band\nsize ∝ catalogue detections 2004–2011; grey = tremor density', fontsize=10)
ax2.scatter(G.lon, G.depth, c=G.depth, cmap='viridis_r', s=40 + 4 * np.sqrt(G.n), edgecolors='k', zorder=3)
ax2.scatter(sh.lon, sh.depth_km, marker='*', s=70, c='orangered', edgecolors='k', linewidths=0.3, zorder=4)
ax2.invert_yaxis(); ax2.set_xlabel('longitude'); ax2.set_ylabel('depth (km)'); ax2.grid(alpha=.3); ax2.set_title('Depth vs longitude', fontsize=10)
fig.savefig('figures/ducellier_families_map.png', dpi=130)
print(G.sort_values('lat').round(3).to_string(index=False))
