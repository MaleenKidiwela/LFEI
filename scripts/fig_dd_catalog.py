#!/usr/bin/env python3
"""NCEDC double-difference catalog (catalog=DD, Waldhauser NCSN DD) in the study box 2008-2026
(data/catalogs/ncedc_DD_studybox_2008_2026.txt) vs the routine NCSS catalog (M>=1.5, data/sci/repeaters_2008_2026/ncedc_events.txt):
maps, E-W depth sections, per-year counts, and location shifts for events in both (matched by EventID).
Output figures/dd_catalog_studybox.png"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/home/seismic/LFE'
def rd(f):
    d = pd.read_csv(f, sep='|'); d.columns = [x.strip().lstrip('#') for x in d.columns]
    d['t'] = pd.to_datetime(d.Time); d['z'] = d['Depth/km']; return d
dd = rd(f'{R}/data/catalogs/ncedc_DD_studybox_2008_2026.txt'); ns = rd(f'{R}/data/sci/repeaters_2008_2026/ncedc_events.txt')
fam = pd.read_csv(f'{R}/data/families/shelly_family_locations.csv'); coast = pd.read_csv(f'{R}/data/maps/coast_ne10m_mtj.csv')
m = ns.merge(dd[['EventID', 'Latitude', 'Longitude', 'z']], on='EventID', suffixes=('', '_dd'))
k = np.cos(np.radians(40.3))
m['dh'] = 111.195 * np.hypot(m.Latitude_dd - m.Latitude, (m.Longitude_dd - m.Longitude) * k); m['dz'] = m.z_dd - m.z
dd15 = dd[dd.Magnitude >= 1.5]
fig = plt.figure(figsize=(17, 12))
A = [fig.add_axes([0.04, 0.47, 0.44, 0.48]), fig.add_axes([0.52, 0.47, 0.44, 0.48])]
Z = [fig.add_axes([0.04, 0.27, 0.44, 0.15]), fig.add_axes([0.52, 0.27, 0.44, 0.15])]
H = [fig.add_axes([0.04, 0.05, 0.28, 0.15]), fig.add_axes([0.37, 0.05, 0.27, 0.15]), fig.add_axes([0.69, 0.05, 0.27, 0.15])]
sz = lambda mg: 1 + 3 * np.clip(mg - 1.0, 0, None) ** 2
for a, za, d, ttl in ((A[0], Z[0], ns.sort_values('z', ascending=False), f'routine NCSS, M≥1.5: {len(ns)} events'),
                      (A[1], Z[1], dd.sort_values('z', ascending=False), f'double-difference (DD), all M: {len(dd)} events ({len(dd15)} M≥1.5)')):
    a.plot(coast.lon, coast.lat, 'k-', lw=0.8)
    a.scatter(d.Longitude, d.Latitude, s=sz(d.Magnitude), c=np.minimum(d.z, 35), cmap='viridis_r', vmin=0, vmax=35, alpha=0.6, lw=0)
    a.scatter(fam.lon, fam.lat, marker='*', s=40, c='darkorange', edgecolors='k', linewidths=0.4, zorder=5)
    a.set_xlim(-125.25, -123.15); a.set_ylim(39.78, 40.82); a.set_aspect(1 / np.cos(np.radians(40.3))); a.grid(alpha=.3)
    a.set_title(ttl, fontsize=11)
    za.scatter(d.Longitude, d.z, s=sz(d.Magnitude), c=np.minimum(d.z, 35), cmap='viridis_r', vmin=0, vmax=35, alpha=0.5, lw=0)
    za.scatter(fam.lon, fam.depth_km, marker='*', s=30, c='darkorange', edgecolors='k', linewidths=0.4)
    za.set_xlim(-125.25, -123.15); za.set_ylim(42, 0); za.set_ylabel('depth (km)'); za.grid(alpha=.3)
yrs = range(2008, 2027)
H[0].bar(np.array(yrs) - 0.2, [int((ns.t.dt.year == y).sum()) for y in yrs], 0.4, color='0.5', label='NCSS M≥1.5')
H[0].bar(np.array(yrs) + 0.2, [int((dd15.t.dt.year == y).sum()) for y in yrs], 0.4, color='C0', label='DD M≥1.5')
H[0].legend(fontsize=8); H[0].set_title('events per year', fontsize=10); H[0].grid(alpha=.3)
H[1].hist(m.dh, bins=np.arange(0, 10.1, 0.25), color='C0'); H[1].set_xlabel('horizontal shift NCSS→DD (km)')
H[1].set_title(f'{len(m)} events in both: median shift {m.dh.median():.1f} km', fontsize=10); H[1].grid(alpha=.3)
H[2].hist(m.dz, bins=np.arange(-10, 10.1, 0.5), color='C0'); H[2].set_xlabel('depth change DD − NCSS (km)')
H[2].set_title(f'median depth change {m.dz.median():+.1f} km (IQR {m.dz.quantile(.25):+.1f} … {m.dz.quantile(.75):+.1f})', fontsize=10); H[2].grid(alpha=.3)
fig.savefig(f'{R}/figures/dd_catalog_studybox.png', dpi=125)
print('DD mag range', dd.Magnitude.min(), dd.Magnitude.max(), '; DD M>=1.5 per year', dd15.t.dt.year.value_counts().sort_index().to_dict())
print('NCSS M>=1.5 events also in DD:', len(m), 'of', len(ns), '; by year frac:', (m.t.dt.year.value_counts() / ns.t.dt.year.value_counts()).round(2).sort_index().to_dict())
off = m.Longitude < -124.35
print(f'shift offshore median {m.dh[off].median():.1f} km, onshore {m.dh[~off].median():.1f} km')
