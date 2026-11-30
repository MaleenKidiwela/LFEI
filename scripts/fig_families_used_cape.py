"""Map + E-W depth section of the repeat families used in the step / recovery analyses (Cape box, pairs < 100 m, c8),
sized by number of station-pair measurements, coloured by depth; grey = all other families; triangles = the 35 stations.
Usage: python -I scripts/fig_families_used_cape.py -> figures/families_used_cape.png"""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/home/seismic/LFE'
C = pd.read_csv(f'{R}/data/sci/repeaters_2008_2026/clusters.csv')
fl = C[C.fixed_90 >= 0].groupby('fixed_90').agg(n=('EventID', 'size'), lat=('Latitude', 'median'), lon=('Longitude', 'median'), z=('depth', 'median'))
u = pd.read_csv(f'{R}/data/sci/repeater_coda_all/families_used_cape.csv', index_col=0)
S = pd.read_parquet(f'{R}/data/sci/repeater_coda_all/station_fit.parquet'); S = S[(S.band == '2-4') & (S['var'] == 'c8') & (S.sep < 100) & np.isfinite(S.dvv)]
S = S[C.fixed_90.values[S.i] >= 0]; S = S[np.isin(C.fixed_90.values[S.i], u.index)]
cnt = S.groupby('sta').size(); sts = cnt[cnt >= 80].index
inv = []
for fn in ('cha_ncedc.txt', 'cha_iris.txt'):
    x = pd.read_csv(f'{R}/data/sci/repeater_stations/{fn}', sep='|', dtype=str); x.columns = [k.strip().lstrip('#').strip() for k in x.columns]; inv.append(x)
inv = pd.concat(inv); inv['sta'] = inv.Network.str.strip() + '.' + inv.Station.str.strip()
st = inv.groupby('sta').agg(lat=('Latitude', lambda v: v.astype(float).median()), lon=('Longitude', lambda v: v.astype(float).median()))
coast = pd.read_csv(f'{R}/data/maps/coast_ne10m_mtj.csv')
EPI = {'2010 M6.5': (40.65, -124.69), '2014 M6.8': (40.83, -125.13), '2019 M5.6': (40.27, -124.30), '2021 M6.2': (40.39, -124.30),
       '2022 M6.4': (40.53, -124.42), '2024 M7.0': (40.37, -125.02)}
other = fl.drop(u.index)
sz = lambda n: 8 + 120 * np.sqrt(n / u.pairs_used.max())
fig = plt.figure(figsize=(16, 11))
a = fig.add_axes([0.05, 0.35, 0.62, 0.6])
for _, cg in coast.groupby('seg'): a.plot(cg.lon, cg.lat, color='0.4', lw=0.8)
a.scatter(other.lon, other.lat, s=6, color='0.75', label=f'other families ({len(other)})')
sc = a.scatter(u.lon, u.lat, s=sz(u.pairs_used), c=u.z, cmap='viridis_r', vmin=5, vmax=25, edgecolor='k', lw=0.4, label=f'families used ({len(u)}), size = measurements')
a.plot([-124.75, -124.05, -124.05, -124.75, -124.75], [40.15, 40.15, 40.45, 40.45, 40.15], 'r--', lw=1, label='Cape box')
a.scatter(st.lon[sts], st.lat[sts], marker='^', s=70, color='w', edgecolor='k', zorder=5, label=f'stations used ({len(sts)})')
for s in sts: a.annotate(s.split('.')[1], (st.lon[s], st.lat[s]), fontsize=6, xytext=(3, 3), textcoords='offset points')
for k, (la, lo) in EPI.items():
    a.plot(lo, la, '*', color='orange', ms=15, mec='k', zorder=6); a.annotate(k, (lo, la), fontsize=7, xytext=(5, -9), textcoords='offset points')
for f in u.sort_values('pairs_used', ascending=False).head(6).index:
    a.annotate(str(f), (u.lon[f], u.lat[f]), fontsize=7, xytext=(-6, 8), textcoords='offset points', color='darkred')
a.set_xlim(-125.4, -123.2); a.set_ylim(39.55, 41.25); a.set_aspect(1 / np.cos(np.radians(40.3))); a.legend(fontsize=7, loc='lower left')
a.set_title('Repeat families used for the step / recovery results (Cape box, pairs < 100 m); quake epicentres approximate', fontsize=10)
plt.colorbar(sc, ax=a, shrink=0.6, label='family depth (km)')
b = fig.add_axes([0.72, 0.55, 0.26, 0.38])
b.hist(u.n, bins=np.arange(1.5, 40, 1), color='#3b7dd8'); b.set_xlabel('events per family'); b.set_ylabel('families'); b.set_title('family size (used)', fontsize=9)
c = fig.add_axes([0.05, 0.06, 0.62, 0.22])
c.scatter(other.lon, other.z, s=5, color='0.75'); c.scatter(u.lon, u.z, s=sz(u.pairs_used), c=u.z, cmap='viridis_r', vmin=5, vmax=25, edgecolor='k', lw=0.4)
c.set_xlim(-125.4, -123.2); c.set_ylim(35, 0); c.set_xlabel('longitude'); c.set_ylabel('depth (km)'); c.set_title('E-W depth section (all latitudes)', fontsize=9)
fig.savefig(f'{R}/figures/families_used_cape.png', dpi=100)
