#!/usr/bin/env python
"""Map of the stations/channels in one Ducellier template, coloured by how well that station's stacks match the all-event stack
(median cc of stack vs reference, from the CWIRE run on stacks of G events), with the family location.
Usage: python -I scripts/fig_ducellier_family_stations_map.py <template> [G=25]"""
import sys
sys.path.insert(0, '/home/seismic/LFE/scripts')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import sci_ducellier_mf as MF
tpl = sys.argv[1]; G = sys.argv[2] if len(sys.argv) > 2 else '25'
REPO = '/data/wsd02/maleen_data/ducellier/gh_catalog/catalog-master'
ST = pd.read_csv(f"{REPO}/data/Ducellier/stations_permanent.txt", sep=r"\s+", header=None,
                 names=["station", "network", "channels", "location", "server", "lat", "lon", "on", "off", "dt"]).drop_duplicates("station").set_index("station")
fs = pd.read_csv('data/sci/ducellier/families_summary.csv', dtype={'template': str, 'fam': str}).set_index('template'); r0 = fs.loc[tpl]
fam = MF.families(); stas = fam[fam.template == tpl].iloc[0].stations.split(',')
M = pd.read_csv(f'data/sci/ducellier/timelapse/cwire_family{r0.fam}_{tpl}_min2_G{G}_ALL_tau15_channels.csv')
M['sta'] = M.chan.str.split('_').str[0]
S = M.groupby('sta').agg(cc=('median_cc_ref', 'max'), chans=('chan', lambda x: ','.join(c.split('_')[1] for c in x))).reindex(stas)
S = S.join(ST[['network', 'lat', 'lon', 'on', 'off']])
coast = pd.read_csv('data/maps/coast_ne10m_mtj.csv'); tr = pd.read_csv('data/sci/ducellier/pnsn_tremor_south.csv')
fig, ax = plt.subplots(figsize=(10, 9))
ax.hexbin(tr.lon, tr.lat, gridsize=70, extent=(-124.7, -122.0, 39.7, 42.0), bins='log', mincnt=1, cmap='Greys', alpha=0.35, zorder=1)
ax.plot(coast.lon, coast.lat, 'k-', lw=1)
for r in S.itertuples(): ax.plot([r0.lon, r.lon], [r0.lat, r.lat], '-', color='0.6', lw=0.5, zorder=2)
sc = ax.scatter(S.lon, S.lat, c=S.cc, cmap='viridis', vmin=0.3, vmax=0.8, s=140, marker='^', edgecolors='k', zorder=4)
OFF = {'LPG': (-0.03, 0.03, 'right'), 'KCS': (0.03, 0.03, 'left'), 'B935': (-0.03, -0.06, 'right'), 'LSF': (0.03, 0.03, 'left'),
       'WDC': (0.03, -0.07, 'left'), 'LRB': (0.03, 0.0, 'left')}
for r in S.itertuples():
    dx, dy, ha = OFF.get(r.Index, (0.025, 0.02, 'left'))
    ax.text(r.lon + dx, r.lat + dy, ha=ha, s= f'{r.Index} ({r.network})\n{r.chans}  cc {r.cc:.2f}', fontsize=7, zorder=5)
ax.scatter(r0.lon, r0.lat, marker='*', s=400, c='red', edgecolors='k', zorder=6, label=f'family {r0.fam} ({tpl}), {r0.depth:.0f} km depth')
plt.colorbar(sc, ax=ax, shrink=0.6, label=f'median cc, stack of {G} vs all-event stack (coda S+3..S+15 s)')
pad = 0.25; ax.set_xlim(S.lon.min() - pad, S.lon.max() + pad + 0.3); ax.set_ylim(S.lat.min() - pad, S.lat.max() + pad)
ax.set_aspect(1 / np.cos(np.radians(r0.lat))); ax.grid(alpha=0.3); ax.legend(loc='lower left', fontsize=8)
ax.set_xlabel('longitude'); ax.set_ylabel('latitude')
ax.set_title(f'Stations in the Ducellier template for family {r0.fam} ({len(S)} stations, {len(M)} channels); grey = PNSN tremor', fontsize=10)
fig.tight_layout(); out = f'figures/ducellier_family{r0.fam}_{tpl}_stations_map.png'; fig.savefig(out, dpi=130); print(out)
print(S[['network', 'chans', 'cc', 'lat', 'lon']].round(3).sort_values('cc', ascending=False).to_string())
