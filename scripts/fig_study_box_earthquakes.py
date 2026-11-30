#!/usr/bin/env python3
"""All NCSN earthquakes (M>=1.5, 2008-2026) in the repeater study box 39.8-40.8 N, 125.2-123.2 W
(data/sci/repeaters_2008_2026/ncedc_events.txt): map coloured by depth, E-W and N-S depth sections, magnitude vs time,
with the 56 study stations and the LFE families. Output figures/study_box_earthquakes.png"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/home/seismic/LFE'
c = pd.read_csv(f'{R}/data/sci/repeaters_2008_2026/ncedc_events.txt', sep='|'); c.columns = [x.strip().lstrip('#') for x in c.columns]
c['t'] = pd.to_datetime(c.Time); c['z'] = c['Depth/km']; c = c.sort_values('z', ascending=False)
st = pd.read_csv(f'{R}/data/sci/repeater_stations/final_stations.csv')
fam = pd.read_csv(f'{R}/data/families/shelly_family_locations.csv'); coast = pd.read_csv(f'{R}/data/maps/coast_ne10m_mtj.csv')
big = pd.read_csv(f'{R}/data/catalogs/comcat_M5.5_200km_2008_2026.csv')
big = big[(big.latitude.between(39.8, 40.8)) & (big.longitude.between(-125.2, -123.2))]
sz = lambda m: 2 + 4 * (m - 1.4) ** 2.2
cm, vmax = 'viridis_r', 35
fig = plt.figure(figsize=(16, 12))
ax = fig.add_axes([0.05, 0.40, 0.62, 0.55]); axz = fig.add_axes([0.05, 0.22, 0.62, 0.14]); axn = fig.add_axes([0.70, 0.40, 0.14, 0.55])
axt = fig.add_axes([0.05, 0.05, 0.79, 0.12]); cax = fig.add_axes([0.87, 0.40, 0.012, 0.55])
ax.plot(coast.lon, coast.lat, 'k-', lw=0.8)
ax.scatter(c.Longitude, c.Latitude, s=sz(c.Magnitude), c=np.minimum(c.z, vmax), cmap=cm, vmin=0, vmax=vmax, alpha=0.6, lw=0)
ax.scatter(fam.lon, fam.lat, marker='*', s=50, c='darkorange', edgecolors='k', linewidths=0.4, zorder=5, label='LFE families')
b = st.stage.str.startswith('base')
ax.plot(st[b].lon, st[b].lat, '^', color='crimson', mec='k', mew=0.4, ms=7, ls='', zorder=6, label='stations 2008–now (28)')
ax.plot(st[~b].lon, st[~b].lat, 's', color='royalblue', mec='k', mew=0.4, ms=5, ls='', zorder=6, label='stations 2019–now (28)')
ax.scatter(big.longitude, big.latitude, marker='*', s=260, facecolors='none', edgecolors='r', linewidths=1.2, zorder=7, label='M≥5.5 (ComCat)')
for r in big.itertuples():
    ax.text(r.longitude + 0.02, r.latitude + 0.025, f'M{r.mag:.1f} {r.time[:4]}', fontsize=7, color='r', zorder=8)
ax.plot([-125.2, -123.2, -123.2, -125.2, -125.2], [39.8, 39.8, 40.8, 40.8, 39.8], 'k--', lw=0.8)
ax.set_xlim(-125.3, -123.0); ax.set_ylim(39.7, 41.0); ax.set_aspect(1 / np.cos(np.radians(40.3))); ax.grid(alpha=.3)
ax.set_ylabel('latitude'); ax.legend(fontsize=8, loc='lower left')
ax.set_title(f'NCSN earthquakes M≥1.5, 2008-01 – 2026-11, study box: {len(c)} events (colour = depth, size = magnitude)', fontsize=11)
axz.scatter(c.Longitude, c.z, s=sz(c.Magnitude), c=np.minimum(c.z, vmax), cmap=cm, vmin=0, vmax=vmax, alpha=0.5, lw=0)
axz.scatter(fam.lon, fam.depth_km, marker='*', s=40, c='darkorange', edgecolors='k', linewidths=0.4)
axz.set_xlim(-125.3, -123.0); axz.set_ylim(45, 0); axz.set_ylabel('depth (km)'); axz.grid(alpha=.3); axz.set_xlabel('longitude')
axn.scatter(c.z, c.Latitude, s=sz(c.Magnitude), c=np.minimum(c.z, vmax), cmap=cm, vmin=0, vmax=vmax, alpha=0.5, lw=0)
axn.scatter(fam.depth_km, fam.lat, marker='*', s=40, c='darkorange', edgecolors='k', linewidths=0.4)
axn.set_ylim(39.7, 41.0); axn.set_xlim(0, 45); axn.set_xlabel('depth (km)'); axn.grid(alpha=.3); axn.tick_params(labelleft=False)
fig.colorbar(plt.cm.ScalarMappable(cmap=cm, norm=plt.Normalize(0, vmax)), cax=cax, label='depth (km)')
cs = c.sort_values('t')
axt.scatter(cs.t, cs.Magnitude, s=3, c=np.minimum(cs.z, vmax), cmap=cm, vmin=0, vmax=vmax, lw=0)
ax2 = axt.twinx(); ax2.plot(cs.t, np.arange(1, len(cs) + 1), 'k-', lw=1); ax2.set_ylabel('cumulative', fontsize=8)
for r in big.itertuples():
    axt.axvline(pd.Timestamp(r.time[:10]), color='r', lw=0.6, alpha=0.6)
axt.set_ylabel('magnitude'); axt.grid(alpha=.3); axt.set_xlim(pd.Timestamp('2008-01-01'), pd.Timestamp('2027-01-01'))
fig.savefig(f'{R}/figures/study_box_earthquakes.png', dpi=130)
print(len(c), 'events; depth quantiles', c.z.quantile([.1, .5, .9]).round(1).to_dict(), '; M', c.Magnitude.describe()[['min', '50%', 'max']].to_dict())
print('per year:', c.t.dt.year.value_counts().sort_index().to_dict())
