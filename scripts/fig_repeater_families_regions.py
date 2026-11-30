#!/usr/bin/env python3
"""Where the repeater families are (fixed_95): map + E-W depth section, coloured by the 4-D inversion regions
(West/offshore < -124.6, Cape -124.6..-124.2, East > -124.2), sized by number of events; stations used in the 4-D run.
-> figures/repeater_families_regions.png"""
import json
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/home/seismic/LFE'
C = pd.read_csv(f'{R}/data/sci/repeaters_2008_2026/clusters.csv')
f = C[C.fixed_95 >= 0].groupby('fixed_95').agg(lon=('Longitude', 'median'), lat=('Latitude', 'median'),
                                               z=('depth', 'median'), n=('Time', 'size'))
reg = np.where(f.lon < -124.6, 0, np.where(f.lon < -124.2, 1, 2))
cols = ['#1f6fb4', '#d1495b', '#3a9e4f']; labs = ['offshore (W of 124.6°W)', 'Cape (124.6–124.2°W)', 'onshore E (E of 124.2°W)']
coast = pd.read_csv(f'{R}/data/maps/coast_ne10m_mtj.csv')
keys = {k[0] for k in json.load(open(f'{R}/data/sci/repeater_4d/main_meta.json'))['keys']}
inv = []
for fn in ('cha_ncedc.txt', 'cha_iris.txt'):
    x = pd.read_csv(f'{R}/data/sci/repeater_stations/{fn}', sep='|', dtype=str); x.columns = [k.strip().lstrip('#').strip() for k in x.columns]; inv.append(x)
inv = pd.concat(inv); inv['sta'] = inv.Network.str.strip() + '.' + inv.Station.str.strip()
st = inv.groupby('sta').agg(lat=('Latitude', lambda v: v.astype(float).median()), lon=('Longitude', lambda v: v.astype(float).median()))
st = st.loc[sorted(keys)]
fig, (a, b) = plt.subplots(2, 1, figsize=(10, 11), gridspec_kw=dict(height_ratios=[2.2, 1]))
for s, g in coast.groupby('seg'): a.plot(g.lon, g.lat, color='0.4', lw=0.8)
for k in range(3):
    m = reg == k
    a.scatter(f.lon[m], f.lat[m], s=6 + 4 * f.n[m], color=cols[k], alpha=0.6, edgecolor='k', lw=0.3,
              label=f'{labs[k]}: {m.sum()} families, {f.n[m].sum()} events')
    b.scatter(f.lon[m], f.z[m], s=6 + 4 * f.n[m], color=cols[k], alpha=0.6, edgecolor='k', lw=0.3)
a.plot(st.lon, st.lat, 'k^', ms=7, mfc='w', label=f'stations in 4-D run ({len(st)})')
for s in st.itertuples(): a.annotate(s.Index.split('.')[1], (s.lon, s.lat), fontsize=6, xytext=(3, 2), textcoords='offset points')
for x in (-124.6, -124.2):
    a.axvline(x, color='k', ls='--', lw=0.7); b.axvline(x, color='k', ls='--', lw=0.7)
a.axhline(40.35, xmin=0, xmax=1, color='k', ls=':', lw=0.5)
a.plot(-124.41, 40.44, 'k*', ms=10); a.annotate('Cape Mendocino', (-124.41, 40.44), fontsize=8, xytext=(-80, 8), textcoords='offset points')
a.set_xlim(-125.6, -123.0); a.set_ylim(39.6, 41.0); a.set_aspect(1 / np.cos(np.radians(40.3)))
a.legend(fontsize=8, loc='lower left'); a.set_title('Repeater families (median location; size = events) and stations', fontsize=10)
b.invert_yaxis(); b.set_xlim(-125.6, -123.0); b.set_ylim(35, 0); b.set_xlabel('longitude'); b.set_ylabel('depth (km)')
b.axhline(5, color='k', lw=0.5, ls=':'); b.axhline(15, color='k', lw=0.5, ls=':')
b.set_title('E-W section (all latitudes); dotted = block layers 5 / 15 km', fontsize=9)
fig.tight_layout(); fig.savefig(f'{R}/figures/repeater_families_regions.png', dpi=120)
print(f.groupby(reg).agg(n=('n', 'size'), lon_min=('lon', 'min'), lat_min=('lat', 'min'), lat_max=('lat', 'max'),
                         z10=('z', lambda v: v.quantile(.1)), z90=('z', lambda v: v.quantile(.9))).round(2))
