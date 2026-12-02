"""(2026-11-30) One timeline figure for the 2014 Fortuna swarm: swarm events, Eureka rain, long-period 0.1-0.2 Hz pair dv/v (midpoint
<= 30 km from the swarm vs the rest; pairs with a finite 2014 W30 step), single-station 1-3 Hz dv/v (<= 30 km vs > 30 km, median of
stations, each demeaned 2013-09-01..2014-02-28), GNSS P160 (5.6 km from the swarm) east/up residuals (data/sci/gnss/near_resid.csv.gz).
-> figures/fortuna2014_timeline.png"""
import glob, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, '/home/seismic/LFE/scripts')
import sci_noise_lp_net as L
ROOT = '/home/seismic/LFE'; FOR = (40.586, -124.086)
T1, T2 = pd.Timestamp('2013-09-01'), pd.Timestamp('2015-03-01'); REF = (pd.Timestamp('2013-09-01'), pd.Timestamp('2014-02-28'))
km = lambda la, lo: 111.19 * np.hypot(la - FOR[0], (lo - FOR[1]) * np.cos(np.radians(40.6)))
# swarm
C = pd.concat([pd.read_csv(f, usecols=['time', 'latitude', 'longitude', 'depth', 'mag', 'id']) for f in glob.glob(f'{ROOT}/data/faults/cat_ext/comcat_*.csv')]).drop_duplicates('id')
C['time'] = pd.to_datetime(C.time.str[:19]); C = C[(km(C.latitude, C.longitude) <= 5) & C.depth.between(12, 26) & C.time.between(T1, T2)]
# rain
g = pd.read_csv(f'{ROOT}/data/sci/decline/raw/ghcn_USW00024213.csv', parse_dates=['DATE']); g['P'] = pd.to_numeric(g.PRCP, errors='coerce') / 10
g = g[g.DATE.between(T1, T2)]
# LP pairs
E, data = L.load(); sel = L.select(E, '0.1-0.2', 'all', L.COMPS); jj = len(L.GRID) + list(L.EVD).index('M6.8_2014')
nb = len(next(iter(data.values()))['bin10_full_both_dvv']); bt = L.DAY0 + pd.to_timedelta(np.arange(nb) * 10 + 5, 'D')
ref = (bt >= REF[0]) & (bt <= REF[1]); rows = {}
for e in sel.itertuples():
    d = data[(e.pair, e.comp, '0.1-0.2')]
    if not np.isfinite(d['step30_both'][jj]): continue
    v = d['bin10_full_both_dvv'].astype(float)
    if np.isfinite(v[ref]).sum() >= 5: rows.setdefault(e.pair, []).append(v - np.nanmean(v[ref]))
CL = pd.read_csv(f'{ROOT}/data/sci/noise_lp/sites.csv').set_index('site')
P = list(rows); S = np.array([np.nanmean(rows[p], axis=0) for p in P])
a = [p.split('_')[0] for p in P]; b = [p.split('_')[1] for p in P]
r = km((CL.lat[a].values + CL.lat[b].values) / 2, (CL.lon[a].values + CL.lon[b].values) / 2); nr = r <= 30
# SC 1-3 Hz
D = pd.read_csv(f'{ROOT}/data/sci/noise_dvv_sc_full/sc_10day.csv', parse_dates=['t']); D = D[(D.combo == 'SC') & (D.band == '1-3Hz') & D.t.between(T1, T2)]
SI = pd.read_csv(f'{ROOT}/data/sci/noise_is/sites.csv').set_index('site')
sc = {}
for sta, h in D.groupby('sta'):
    c = sta.split('.')[1]
    s = h.set_index('t').dvv_pct; m = s[REF[0]:REF[1]]
    if m.count() < 5 or c not in SI.index: continue
    sc[c] = (km(SI.lat[c], SI.lon[c]), s - m.mean())
scn = pd.concat([v[1] for v in sc.values() if v[0] <= 30], axis=1).median(axis=1); scf = pd.concat([v[1] for v in sc.values() if v[0] > 30], axis=1).median(axis=1)
nn, nf = sum(v[0] <= 30 for v in sc.values()), sum(v[0] > 30 for v in sc.values())
# GNSS
G = pd.read_csv(f'{ROOT}/data/sci/gnss/near_resid.csv.gz'); G = G[G.sta == 'P160']; G['t'] = pd.Timestamp('1858-11-17') + pd.to_timedelta(G.mjd, 'D')
G = G[G.t.between(T1, T2)].set_index('t')[['e', 'u']].resample('10D').median()
fig, ax = plt.subplots(5, 1, figsize=(11, 11), sharex=True, gridspec_kw=dict(height_ratios=[1, 0.8, 1.3, 1.3, 1.1]))
ax[0].vlines(C.time, 1, C.mag, color='#6a3d9a', lw=1); ax[0].plot(C.time, C.mag, 'o', color='#6a3d9a', ms=3)
ax[0].set_ylabel('Fortuna swarm\nmagnitude'); ax[0].set_ylim(1, 3.5)
ax[0].set_title(f'2014 Fortuna swarm (40.59 N 124.09 W, 17-20 km; {len(C)} events) vs velocity, rain and GPS', loc='left', fontsize=10)
ax[1].bar(g.DATE, g.P, width=1, color='#3a6ea5'); ax[1].set_ylabel('Eureka rain\n(mm/day)')
w = (bt >= T1) & (bt <= T2)
ax[2].plot(bt[w], 100 * np.nanmedian(S[nr], axis=0)[w], '-o', ms=3, color='#c0392b', label=f'pairs <= 30 km from swarm ({nr.sum()})')
ax[2].plot(bt[w], 100 * np.nanmedian(S[~nr], axis=0)[w], '-o', ms=3, color='#555', label=f'other pairs ({(~nr).sum()})')
ax[2].set_ylabel('dv/v (%)\nlong-period pairs\n0.1-0.2 Hz'); ax[2].legend(fontsize=8, loc='lower left')
ax[3].plot(scn.index, scn.values, '-o', ms=3, color='#c0392b', label=f'stations <= 30 km ({nn})')
ax[3].plot(scf.index, scf.values, '-o', ms=3, color='#555', label=f'stations > 30 km ({nf})')
ax[3].set_ylabel('dv/v (%)\nsingle stations\n1-3 Hz'); ax[3].legend(fontsize=8, loc='lower left')
ax[4].plot(G.index, G.e, '-o', ms=3, color='#1b7837', label='east'); ax[4].plot(G.index, G.u, '-o', ms=3, color='#999', label='up')
ax[4].set_ylabel('GPS P160 (5.6 km)\nresidual (mm)'); ax[4].legend(fontsize=8, loc='lower left')
for x in ax:
    x.axvline(pd.Timestamp('2014-03-02'), color='#6a3d9a', ls=':', lw=1.2); x.axvline(pd.Timestamp('2014-03-10'), color='#c00', ls='--', lw=1); x.grid(alpha=.3)
    if x is not ax[0] and x is not ax[1]: x.axhline(0, color='k', lw=.5)
ax[0].text(pd.Timestamp('2014-03-12'), 3.2, 'M6.8 (90 km W)', color='#c00', fontsize=8); ax[0].text(pd.Timestamp('2014-02-28'), 3.2, 'swarm starts', color='#6a3d9a', fontsize=8, ha='right')
fig.tight_layout(); fig.savefig(f'{ROOT}/figures/fortuna2014_timeline.png', dpi=130); print('ok', nr.sum(), nn, nf)
