"""Map: where are the repeat families (fixed_90), and how far west did we search?
Families coloured by activity before vs after the 2024 M7.0; dashed box = catalog request (39.8-40.8N, 125.2-123.2W, M>=1.5);
grey = all catalog events; stars = big quakes; triangles = stations. Output figures/repeater_families_west.png"""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/home/seismic/LFE'
C = pd.read_csv(f'{R}/data/sci/repeaters_2008_2026/clusters.csv'); C['t'] = pd.to_datetime(C.Time)
q24 = pd.Timestamp('2024-12-05 18:44')
F = C[C.fixed_90 >= 0].groupby('fixed_90').agg(lat=('Latitude', 'median'), lon=('Longitude', 'median'), dep=('depth', 'median'),
                                               pre=('t', lambda v: (v < q24).sum()), post=('t', lambda v: (v >= q24).sum()))
inv = []
for fn in ('cha_ncedc.txt', 'cha_iris.txt'):
    x = pd.read_csv(f'{R}/data/sci/repeater_stations/{fn}', sep='|', dtype=str); x.columns = [k.strip().lstrip('#').strip() for k in x.columns]; inv.append(x)
inv = pd.concat(inv); inv['sta'] = inv.Network.str.strip() + '.' + inv.Station.str.strip()
st = inv.groupby('sta').agg(lat=('Latitude', lambda v: v.astype(float).median()), lon=('Longitude', lambda v: v.astype(float).median()))
used = pd.read_parquet(f'{R}/data/sci/repeater_coda_all/station_fit.parquet', columns=['sta']).sta.unique()
st = st[st.index.isin(used)]
coast = pd.read_csv(f'{R}/data/maps/coast_ne10m_mtj.csv')
EQ = {'2010 M6.5': (40.652, -124.693), '2014 M6.8': (40.83, -125.13), '2015 M5.7': (40.318, -124.607), '2019 M5.6': (40.274, -124.300),
      '2020 M5.7': (40.392, -125.094), '2021 M6.2': (40.390, -124.298), '2022 M6.4': (40.525, -124.423), '2024 M7.0': (40.374, -125.022)}

groups = [(F[(F.pre >= 2)], '#2166ac', 'repeating before the M7.0 (>= 2 events before)'),
          (F[(F.pre < 2) & (F.post >= 1) & (F.pre + F.post >= 2) & (F.pre == 0)], '#d6604d', 'after the M7.0 only (aftershock families)'),
          (F[(F.pre == 1)], '#999999', '1 event before, rest after')]
fig, ax = plt.subplots(1, 2, figsize=(17, 8), gridspec_kw=dict(width_ratios=[1.35, 1]))
for k, a in enumerate(ax):
    a.scatter(C.Longitude, C.Latitude, s=1, color='0.85', zorder=0, label='all catalog events M>=1.5 (2008-2026)')
    for _, cg in coast.groupby('seg'): a.plot(cg.lon, cg.lat, color='0.3', lw=0.8)
    a.plot([-125.2, -123.2, -123.2, -125.2, -125.2], [39.8, 39.8, 40.8, 40.8, 39.8], 'k--', lw=1.2, label='catalog request box (searched region)')
    a.plot([-124.75, -124.05, -124.05, -124.75, -124.75], [40.15, 40.15, 40.45, 40.45, 40.15], color='g', lw=1.5, label='Cape box (steps / recovery)')
    for g, c, lab in groups:
        a.scatter(g.lon, g.lat, s=6 + 3 * np.sqrt(g.pre + g.post), color=c, alpha=0.75, edgecolor='k', lw=0.2, label=f'{lab}: {len(g)}')
    a.scatter(st.lon, st.lat, marker='^', s=45, color='y', edgecolor='k', lw=0.6, label='stations used in coda work', zorder=5)
    for n, (la, lo) in EQ.items():
        a.plot(lo, la, '*', ms=17 if n == '2024 M7.0' else 12, color='r' if n == '2024 M7.0' else 'orange', mec='k', zorder=6)
        a.annotate(n, (lo, la), xytext=(4, 4), textcoords='offset points', fontsize=7 if k == 0 else 8, zorder=7)
    a.set_aspect(1 / np.cos(np.radians(40.3)))
ax[0].set_xlim(-126.8, -123.0); ax[0].set_ylim(39.6, 41.2)
ax[0].annotate('Mendocino fault continues west\n(NOT searched)', (-126.0, 40.42), ha='center', fontsize=10, color='r')
ax[0].annotate('', (-126.6, 40.36), (-125.3, 40.36), arrowprops=dict(arrowstyle='->', color='r', lw=1.5))
ax[0].set_title('(a) repeat families (fixed_90, median location; size ~ number of events)', fontsize=10)
ax[0].legend(fontsize=7, loc='lower left')
ax[1].set_xlim(-125.3, -124.4); ax[1].set_ylim(40.1, 40.75)
for _, r in F[(F.lon < -124.75)].iterrows():
    if r.pre >= 2: ax[1].annotate(f'{int(r.pre)}/{int(r.post)}', (r.lon, r.lat), xytext=(3, -8), textcoords='offset points', fontsize=6, color='#2166ac')
ax[1].set_title('(b) zoom west of the Cape box; blue labels = events before / after the M7.0', fontsize=10)
w = F[F.lon < -124.75]
fig.suptitle(f'Repeat families vs search region. West of 124.75W: {len(w)} families, only {(w.pre >= 2).sum()} repeating before the M7.0; '
             f'catalog stops at 125.2W', fontsize=11)
fig.tight_layout(); fig.savefig(f'{R}/figures/repeater_families_west.png', dpi=100)
