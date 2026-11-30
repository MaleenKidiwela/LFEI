#!/usr/bin/env python3
"""Summary figures for the 2008-now repeater catalog (data/sci/repeaters_2008_2026/clusters.csv, cluster_variants.csv,
pairs_cc.parquet): (1) repeater events per year for each variant (legacy / fixed / all56, CC 0.95) vs the old 2015-26 catalog;
(2) map + depth section of fixed_95 clusters coloured by time span; (3) histogram near the LFE families (<=30 km) by distance
and burst vs multi-year; (4) data-count table: number of repeat pairs (fixed_95, eligible station with CC>=0.9) whose two
events fall in years (a, b), per region (offshore W of 124.35 W / coast-onshore within 30 km of LFEs / other onshore), as
a first look at time resolution.
Outputs figures/repeaters_2008_2026_{years,map,near_lfe}.png, data/sci/repeaters_2008_2026/pairs_by_year_region.csv"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/home/seismic/LFE'; O = f'{R}/data/sci/repeaters_2008_2026'
C = pd.read_csv(f'{O}/clusters.csv'); C['t'] = pd.to_datetime(C.Time)
V = pd.read_csv(f'{O}/cluster_variants.csv')
old = pd.read_csv(f'{R}/data/sci/dvv_deep_shallow/rep/clusters.csv'); old = old[old.cl95 >= 0]; old['t'] = pd.to_datetime(old.Time)
fam = pd.read_csv(f'{R}/data/families/shelly_family_locations.csv'); coast = pd.read_csv(f'{R}/data/maps/coast_ne10m_mtj.csv')
k = np.cos(np.radians(40.0))
C['d_lfe'] = np.min(111.2 * np.hypot(C.Latitude.values[:, None] - fam.lat.values[None],
                                     (C.Longitude.values[:, None] - fam.lon.values[None]) * k), axis=1)
yrs = np.arange(2008, 2027)
print(V[['variant', 'repeater_pairs', 'clusters', 'events']].to_string(index=False))

# (1) per year
fig, ax = plt.subplots(figsize=(12, 4.5))
for j, (col, lab) in enumerate((('legacy_95', 'legacy rule, 9 stations'), ('fixed_95', 'fixed long-running set (main)'),
                                ('all56_95', 'all 56 stations'))):
    n = [int(((C[col] >= 0) & (C.t.dt.year == y)).sum()) for y in yrs]
    ax.bar(yrs + (j - 1.5) * 0.2, n, 0.2, label=f'{lab}: {int((C[col] >= 0).sum())} events, {C.loc[C[col] >= 0, col].nunique()} clusters')
ax.bar(yrs + 1.5 * 0.2, [int((old.t.dt.year == y).sum()) for y in yrs], 0.2, color='0.5',
       label=f'old 2015–26 catalog (9 stations): {len(old)} events')
ax.set_xticks(yrs); ax.set_ylabel('repeater events per year'); ax.legend(fontsize=8); ax.grid(alpha=.3)
ax.set_title('Repeating earthquakes (CC ≥ 0.95) per year, study box, NCSN M≥1.5', fontsize=10)
fig.tight_layout(); fig.savefig(f'{R}/figures/repeaters_2008_2026_years.png', dpi=130)

# (2) map of fixed_95 clusters
F = C[C.fixed_95 >= 0]
g = F.groupby('fixed_95').agg(n=('EventID', 'size'), lat=('Latitude', 'median'), lon=('Longitude', 'median'),
                              dep=('depth', 'median'), t0=('t', 'min'), t1=('t', 'max'))
g['span'] = (g.t1 - g.t0).dt.days / 365.25
g = g.sort_values('span')
fig = plt.figure(figsize=(14, 10)); a = fig.add_axes([0.06, 0.32, 0.8, 0.62]); z = fig.add_axes([0.06, 0.07, 0.8, 0.2])
cax = fig.add_axes([0.89, 0.32, 0.015, 0.62])
a.plot(coast.lon, coast.lat, 'k-', lw=0.8)
sc = a.scatter(g.lon, g.lat, s=8 + 6 * g.n, c=g.span, cmap='plasma', vmin=0, vmax=18, edgecolors='k', linewidths=0.2)
a.scatter(fam.lon, fam.lat, marker='*', s=50, c='lime', edgecolors='k', linewidths=0.4, label='LFE families')
a.set_xlim(-125.25, -123.15); a.set_ylim(39.78, 40.82); a.set_aspect(1 / np.cos(np.radians(40.3))); a.grid(alpha=.3); a.legend(fontsize=8)
a.set_title(f'Repeater clusters 2008–now (fixed station set, CC≥0.95): {len(g)} clusters, {int(g.n.sum())} events; '
            f'colour = time span (yr), size = events', fontsize=10)
z.scatter(g.lon, g.dep, s=8 + 6 * g.n, c=g.span, cmap='plasma', vmin=0, vmax=18, edgecolors='k', linewidths=0.2)
z.scatter(fam.lon, fam.depth_km, marker='*', s=40, c='lime', edgecolors='k', linewidths=0.4)
z.set_xlim(-125.25, -123.15); z.set_ylim(40, 0); z.set_ylabel('depth (km)'); z.grid(alpha=.3)
fig.colorbar(sc, cax=cax, label='cluster time span (years)')
fig.savefig(f'{R}/figures/repeaters_2008_2026_map.png', dpi=130)
print('clusters spanning >=1 yr:', int((g.span >= 1).sum()), '; >=5 yr:', int((g.span >= 5).sum()), '; >=10 yr:', int((g.span >= 10).sum()))

# (3) near LFE
bins = pd.date_range('2008-01-01', '2027-01-01', freq='6MS')
nl = F[F.d_lfe <= 30].copy(); sp = nl.groupby('fixed_95').t.agg(lambda t: (t.max() - t.min()).days); nl['multi'] = nl.fixed_95.map(sp) >= 180
onl = old.copy(); onl['d'] = np.min(111.2 * np.hypot(onl.Latitude.values[:, None] - fam.lat.values[None],
                                                     (onl.Longitude.values[:, None] - fam.lon.values[None]) * k), axis=1)
onl = onl[onl.d <= 30]
fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
x = [nl[nl.d_lfe <= 10].t, nl[(nl.d_lfe > 10) & (nl.d_lfe <= 20)].t, nl[nl.d_lfe > 20].t]
ax[0].hist(x, bins=bins, stacked=True, color=['C3', 'C1', 'C0'], label=[f'≤10 km ({len(x[0])})', f'10–20 km ({len(x[1])})', f'20–30 km ({len(x[2])})'])
ax[0].step(bins[:-1], np.histogram(onl.t, bins=bins)[0], where='post', color='k', lw=1, label=f'old catalog ({len(onl)})')
ax[0].legend(fontsize=8, title='new catalog, distance to nearest LFE family', title_fontsize=8); ax[0].set_ylabel('events / 6 months')
y = [nl[nl.multi].t, nl[~nl.multi].t]
ax[1].hist(y, bins=bins, stacked=True, color=['C2', '0.7'],
           label=[f'cluster spans ≥180 d ({len(y[0])} ev, {nl[nl.multi].fixed_95.nunique()} cl)', f'burst ({len(y[1])} ev, {nl[~nl.multi].fixed_95.nunique()} cl)'])
ax[1].legend(fontsize=8); ax[1].set_ylabel('events / 6 months')
for a_ in ax: a_.grid(alpha=.3)
ax[0].set_title('Repeaters within 30 km of the LFE families: new 2008–now catalog (fixed station set) vs old 2015–26', fontsize=10)
fig.tight_layout(); fig.savefig(f'{R}/figures/repeaters_2008_2026_near_lfe.png', dpi=130)

# (4) pairs by year x region
D = pd.read_parquet(f'{O}/pairs_cc.parquet', columns=['i', 'j', 'sta', 'cc', 'snr_i', 'snr_j', 'band_i', 'band_j'])
lab = C.fixed_95.values
D = D[(lab[D.i.values] >= 0) & (lab[D.i.values] == lab[D.j.values]) & (D.cc >= 0.9) & (D.snr_i >= 5) & (D.snr_j >= 5)
      & (D.band_i == D.band_j)]
P = D.groupby(['i', 'j']).size().rename('n_sta').reset_index()
P['ya'], P['yb'] = C.t.dt.year.values[P.i], C.t.dt.year.values[P.j]
lon, dl = C.Longitude.values[P.i], C.d_lfe.values[P.i]
P['region'] = np.where(lon < -124.35, 'offshore', np.where(dl <= 30, 'near_LFE', 'onshore_other'))
T = P.groupby(['region', 'ya', 'yb']).agg(n_pairs=('n_sta', 'size'), n_station_measurements=('n_sta', 'sum')).reset_index()
T.to_csv(f'{O}/pairs_by_year_region.csv', index=False)
for r in ('offshore', 'onshore_other', 'near_LFE'):
    q = P[P.region == r]
    span = q.yb - q.ya
    print(f'{r}: {len(q)} repeat pairs ({int(q.n_sta.sum())} station measurements); pairs spanning >=1 yr {int((span >= 1).sum())}, '
          f'>=5 yr {int((span >= 5).sum())}; pairs touching each year: ' +
          ' '.join(f'{y % 100:02d}:{int(((q.ya == y) | (q.yb == y)).sum())}' for y in yrs))
