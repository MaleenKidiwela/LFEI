#!/usr/bin/env python3
"""Map + operating timeline of the stations selected for time-lapse tomography of the LFE region 2008-now
(scripts/repeater_station_selection_lfe.py -> selection_lfe.csv). Grey = not selected (Cape Mendocino group, and stations
near the LFEs whose rays duplicate selected ones).
Core: long-running (2008-now) stations close to the repeaters (+ KCO from 2012). Tier 2: 2019+ densification.
Ended: NC stations closed 2020-22 (with their replacement sites). Epochs from FDSN inventories
(data/sci/repeater_stations/cha_*.txt), velocity channels only; real data gaps not checked.
Output figures/repeater_lfe_stations.png"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/home/seismic/LFE'; O = f'{R}/data/sci/repeater_stations'
SEL = pd.read_csv('/home/seismic/LFE/data/sci/repeater_stations/selection_lfe.csv')
CORE = list(SEL[SEL.stage.str.startswith('base')].station) + ['NC.KCO']
TIER2 = [x for x in SEL[SEL.stage.str.startswith('additions')].station if x not in CORE]
ENDED = ['PB.B046', 'PB.B047', 'PB.B932', 'PB.B045', 'NC.KCT', 'BK.JCC', 'NC.KHMB', 'BK.JEWT', 'BK.SPRL', 'BK.USAL', 'NC.KBU', 'NC.KZE']
d = []
for f in ('cha_ncedc.txt', 'cha_iris.txt'):
    x = pd.read_csv(f'{O}/{f}', sep='|', dtype=str); x.columns = [c.strip().lstrip('#').strip() for c in x.columns]; d.append(x)
d = pd.concat(d).drop_duplicates(['Network', 'Station', 'Location', 'Channel', 'StartTime'])
d = d[d.Channel.str[:2].isin(['HH', 'BH', 'EH', 'SH', 'DP'])]
d['name'] = d.Network + '.' + d.Station; d['band'] = d.Channel.str[:2]
d['lat'] = d.Latitude.astype(float); d['lon'] = d.Longitude.astype(float)
T0, T1 = pd.Timestamp('2008-01-01'), pd.Timestamp('2026-11-27')
d['t0'] = pd.to_datetime(d.StartTime.str[:19], format='ISO8601').clip(T0, T1)
e = d.EndTime.fillna('').str.strip().str[:10]
d['t1'] = pd.to_datetime(e.where((e != '') & ~e.str.startswith(('2599', '3000')), '2026-11-27')).clip(T0, T1)
S = pd.read_csv(f'{O}/stations.csv'); S['name'] = S.net + '.' + S.sta; S = S.set_index('name')
c = pd.read_csv(f'{R}/data/sci/dvv_deep_shallow/rep/clusters.csv'); c = c[c.cl95 >= 0]
g = c.groupby('cl95').agg(n=('EventID', 'size'), lat=('Latitude', 'median'), lon=('Longitude', 'median'), dep=('depth', 'median'))
coast = pd.read_csv(f'{R}/data/maps/coast_ne10m_mtj.csv'); fam = pd.read_csv(f'{R}/data/families/shelly_family_locations.csv')
sty = {'core': ('^', 'crimson', 11), 'tier2': ('s', 'royalblue', 8), 'ended': ('v', '0.45', 8)}
fig = plt.figure(figsize=(17, 9.5))
ax = fig.add_axes([0.04, 0.07, 0.47, 0.86]); at = fig.add_axes([0.58, 0.07, 0.40, 0.86])
ax.plot(coast.lon, coast.lat, 'k-', lw=0.8)
ax.scatter(g.lon, g.lat, s=5 + 3 * g.n, c=np.minimum(g.dep, 35), cmap='viridis_r', vmin=0, vmax=35, alpha=0.5, edgecolors='none',
           label='repeater clusters 2015–2026 (colour = depth)')
LO, LA = np.meshgrid(np.linspace(-124.6, -122.75, 300), np.linspace(39.35, 40.95, 300))
DD = np.min([111.195 * np.hypot(LA - a, (LO - b) * np.cos(np.radians(40.3))) for a, b in zip(fam.lat, fam.lon)], axis=0)
ax.contour(LO, LA, DD, [25], colors='darkorange', linestyles='--', linewidths=1)
ax.plot([], [], '--', color='darkorange', label='target: ≤25 km from LFE families')
ax.scatter(fam.lon, fam.lat, marker='*', s=40, c='darkorange', edgecolors='k', linewidths=0.3, label='LFE families')
for grp, L in (('ended', ENDED), ('tier2', TIER2), ('core', CORE)):
    m, col, ms = sty[grp]
    lab = {'core': f'base set, 2008–now ({len(CORE)})', 'tier2': f'additions, 2019–now ({len(TIER2)})',
           'ended': 'not selected'}[grp]
    for i, s in enumerate(L):
        q = d[d.name == s]
        la, lo = q.lat.median(), q.lon.median()
        ax.plot(lo, la, m, color=col, ms=ms, mec='k', mew=0.6, zorder=5, label=lab if i == 0 else None)
        ax.text(lo + 0.02, la + (0.02 if grp != 'ended' else -0.045), s.split('.')[1], fontsize=7.5,
                color=col if grp != 'core' else 'k', fontweight='bold' if grp == 'core' else 'normal', zorder=6)
ax.set_xlim(-124.6, -122.75); ax.set_ylim(39.35, 40.95); ax.set_aspect(1 / np.cos(np.radians(40.3)))
ax.grid(alpha=.3); ax.legend(fontsize=8, loc='lower left'); ax.set_xlabel('longitude'); ax.set_ylabel('latitude')
ax.set_title('Stations for time-lapse tomography of the LFE region, 2008–now\n(ranked by crossing-ray coverage of the volume ≤25 km from LFE families, 0–35 km)', fontsize=11)
bcol = {'HH': 'C0', 'BH': 'C2', 'EH': 'C3', 'SH': 'C1', 'DP': 'C4'}
rows = [('core', s) for s in CORE] + [('tier2', s) for s in TIER2] + [('ended', s) for s in ENDED]
for y, (grp, s) in enumerate(rows):
    q = d[d.name == s]
    bands = sorted(q.band.unique(), key=lambda b: ['HH', 'BH', 'EH', 'SH', 'DP'].index(b))
    for k, b in enumerate(bands):
        for a, z in zip(q[q.band == b].t0, q[q.band == b].t1):
            if z > a:
                at.barh(y + (k - (len(bands) - 1) / 2) * 0.25, (z - a).days, left=a, height=0.22, color=bcol[b])
    n50 = int(S.n_ev_50km.get(s, 0))
    at.text(T1 + pd.Timedelta(days=60), y, f'{n50}', va='center', fontsize=7)
at.set_yticks(range(len(rows))); at.set_yticklabels([s for _, s in rows], fontsize=8)
for t, lab in ((sty['core'][1], range(len(CORE))), (sty['tier2'][1], range(len(CORE), len(CORE) + len(TIER2))),
               (sty['ended'][1], range(len(CORE) + len(TIER2), len(rows)))):
    for i in lab:
        at.get_yticklabels()[i].set_color(t)
at.axhline(len(CORE) - 0.5, color='k', lw=0.6); at.axhline(len(CORE) + len(TIER2) - 0.5, color='k', lw=0.6)
at.invert_yaxis(); at.set_xlim(T0, T1 + pd.Timedelta(days=500)); at.grid(axis='x', alpha=.3)
at.axvline(pd.Timestamp('2015-01-01'), color='0.5', ls=':', lw=1)
at.text(pd.Timestamp('2015-02-01'), -0.9, 'repeater catalog starts (until extended)', fontsize=7, color='0.4')
for b, col in bcol.items():
    at.barh(-10, 1, color=col, label=b)
at.legend(title='channel band', fontsize=7, title_fontsize=7, loc='lower left', ncol=5)
at.set_ylim(len(rows) - 0.5, -1.5)
at.set_title('Operating epochs (FDSN inventory, velocity channels); number = repeater events ≤50 km, 2015–26', fontsize=9)
fig.savefig(f'{R}/figures/repeater_lfe_stations.png', dpi=130); print('ok')
