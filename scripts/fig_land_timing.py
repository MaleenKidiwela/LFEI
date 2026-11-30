"""Descriptive look: timing of land repeater families (E of 124.35W) and USGS Quaternary faults (2020 database).
-> figures/land_repeater_timing.png. Input: scratchpad land_fams.csv (from land_timing.py), data/faults/qf_*_mtj.csv."""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/home/seismic/LFE'; L = pd.read_csv(sys.argv[1], parse_dates=['t0', 't1'])
C = pd.read_csv(f'{R}/data/sci/repeaters_2008_2026/clusters.csv'); C['t'] = pd.to_datetime(C.Time)
X = C[C.fixed_90 >= 0]; FA = X.groupby('fixed_90').agg(lon=('Longitude', 'median'), lat=('Latitude', 'median'), dep=('depth', 'median'), t0=('t', 'min'), t1=('t', 'max'), n=('t', 'size'))
FA['span'] = (FA.t1 - FA.t0).dt.total_seconds() / 86400
V = pd.read_csv(f'{R}/data/faults/qf_Qfaults_US_Database_mtj.csv', low_memory=False); O = pd.read_csv(f'{R}/data/faults/qf_ca_offshore_mtj.csv', low_memory=False)
coast = pd.read_csv(f'{R}/data/maps/coast_ne10m_mtj.csv')
fig = plt.figure(figsize=(17, 13))
a = fig.add_axes([0.04, 0.42, 0.44, 0.54])
for _, g in coast.groupby('seg'): a.plot(g.lon, g.lat, color='0.5', lw=0.6)
for (f, p), g in V.groupby(['fid', 'part']):
    th = str(g.slip_sense.iloc[0]); a.plot(g.lon, g.lat, color='#b8432f' if th == 'Thrust' else '#2a5d9a' if 'lateral' in th else '0.3', lw=0.8)
for (f, p), g in O.groupby(['fid', 'part']): a.plot(g.lon, g.lat, color='0.3', lw=0.8, ls='--')
cl = [(FA.span < 1, '#e6550d', '< 1 day'), ((FA.span >= 1) & (FA.span < 30), '#fdae6b', '1-30 days'), ((FA.span >= 30) & (FA.span < 365), '#9e9ac8', '30 d - 1 yr'), (FA.span >= 365, '#2f7a4b', '> 1 yr')]
for m, c, lab in cl: a.scatter(FA[m].lon, FA[m].lat, s=6 + 3 * FA[m].n, color=c, edgecolor='k', lw=0.3, label=f'{lab} ({m.sum()})', zorder=5)
for nm, (lo, la) in {'Little Salmon': (-124.1, 40.72), 'Russ': (-124.25, 40.48), 'Bartlett Springs': (-123.35, 40.0), 'Garberville-Briceland': (-123.8, 40.05),
                     'Maacama': (-123.45, 39.75), 'Mad River': (-123.9, 40.85), 'King Range': (-124.15, 40.15), 'Honeydew': (-124.15, 40.3)}.items():
    a.annotate(nm, (lo, la), fontsize=7, color='0.15')
a.axvline(-124.35, color='0.6', ls=':', lw=0.8); a.set_xlim(-125.3, -123.2); a.set_ylim(39.7, 40.95); a.set_aspect(1 / np.cos(np.radians(40.3)))
a.legend(fontsize=8, loc='lower left', title='family lasts (first to last repeat)', title_fontsize=8)
a.set_title('(a) all 652 repeater families by how long they last; USGS Quaternary faults: red = thrust, blue = strike-slip, black = other, dashed = offshore', fontsize=9)
b = fig.add_axes([0.55, 0.42, 0.42, 0.54])
for m, c, lab in cl:
    g = FA[m]; b.scatter(g.t0, g.lon, s=6 + 3 * g.n, color=c, edgecolor='k', lw=0.3, zorder=5)
    for _, r in g[g.span >= 30].iterrows(): b.plot([r.t0, r.t1], [r.lon, r.lon], color=c, lw=0.6, alpha=0.6)
for d, nm in [('2010-01-10', 'M6.5'), ('2014-03-10', 'M6.8'), ('2015-01-28', 'M5.7'), ('2016-12-08', 'M6.6'), ('2019-06-23', 'M5.6'), ('2020-03-09', 'M5.8'), ('2021-12-20', 'M6.2'), ('2022-12-20', 'M6.4'), ('2024-12-05', 'M7.0')]:
    b.axvline(pd.Timestamp(d), color='#b8432f', ls=':', lw=0.8); b.text(pd.Timestamp(d), -123.25, nm, fontsize=7, rotation=90, va='top')
b.axhline(-124.35, color='0.6', ls=':', lw=0.8); b.text(pd.Timestamp('2008-03-01'), -124.32, 'land (east) / offshore (west)', fontsize=7)
b.set_ylim(-125.3, -123.2); b.set_ylabel('longitude'); b.set_title('(b) first repeat of each family (dot) and its lifetime (line, if > 30 d)', fontsize=9)
c = fig.add_axes([0.04, 0.05, 0.44, 0.3]); Lw = FA[FA.lon > -124.35]
c.hist(np.log10(Lw.span.clip(1e-3)), bins=30, color='#2f7a4b', alpha=0.7, label=f'land ({len(Lw)})'); Ow = FA[FA.lon <= -124.35]
c.hist(np.log10(Ow.span.clip(1e-3)), bins=30, histtype='step', color='#2a5d9a', lw=1.5, label=f'offshore ({len(Ow)})')
c.set_xticks([-3, -2, -1, 0, 1, 2, 3, 3.56]); c.set_xticklabels(['1.4 min', '15 min', '2.4 h', '1 d', '10 d', '100 d', '2.7 yr', '10 yr'])
c.set_xlabel('time from first to last repeat'); c.set_ylabel('families'); c.legend(); c.set_title('(c) lifetime of families', fontsize=9)
d = fig.add_axes([0.55, 0.05, 0.42, 0.3])
for m, c_, lab in cl: g = FA[m]; d.scatter(g.lon, g.dep, s=6 + 3 * g.n, color=c_, edgecolor='k', lw=0.3)
d.invert_yaxis(); d.set_xlabel('longitude'); d.set_ylabel('depth (km)'); d.set_xlim(-125.3, -123.2); d.axvline(-124.35, color='0.6', ls=':', lw=0.8)
d.set_title('(d) depth section (all latitudes), same colours', fontsize=9)
fig.savefig(f'{R}/figures/land_repeater_timing.png', dpi=85)
