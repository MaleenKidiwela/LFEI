#!/usr/bin/env python3
"""Results of the joint direct + coda fit for co-located repeat pairs (scripts/sci_repeater_coda_joint.py).
(a) dv/v per pair grouped by the quake it spans vs control pairs (no quake), with jackknife sd and group medians.
(b) each pair drawn as a bar from earlier to later event at height dv/v (red = spans a quake, grey = control).
(c) control pairs: dv/v vs time span (does 'no quake' drift with time?).
(d) map: median per-station dv/v for pairs spanning the 2024 M7.0 minus control median (path / station pattern).
Usage: python -I scripts/fig_repeater_coda_joint.py [band] [tau] -> figures/repeater_coda_joint.png"""
import sys
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/home/seismic/LFE'; O = f'{R}/data/sci/repeater_coda'
band = sys.argv[1] if len(sys.argv) > 1 else '2-4'; tau = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
F = pd.read_parquet(f'{O}/pairs_fit.parquet'); F = F[(F.band == band) & (F.tau == tau) & F.dvv_coda8_sd.notna()].rename(columns={'dvv_coda8': 'dvv', 'dvv_coda8_sd': 'dvv_sd'})
S = pd.read_parquet(f'{O}/station_fit.parquet'); S = S[S.band == band]
order = ['none', '2010 M6.5', '2014 M6.8', '2019 M5.6', '2021 M6.2', '2022 M6.4', '2024 M7.0']
fig = plt.figure(figsize=(17, 11))
a = fig.add_axes([0.05, 0.55, 0.42, 0.38])
for k, q in enumerate(order):
    g = F[F.quake == q]
    x = k + np.random.default_rng(k).uniform(-0.25, 0.25, len(g))
    a.errorbar(x, g.dvv, g.dvv_sd, fmt='o', ms=3, lw=0.5, alpha=0.5, color='0.5' if q == 'none' else '#d1495b')
    if len(g):
        md = g.dvv.median(); se = 1.2533 * 1.4826 * np.median(np.abs(g.dvv - md)) / np.sqrt(len(g))
        a.plot([k - 0.35, k + 0.35], [md, md], 'k-', lw=2.5)
        a.annotate(f'n={len(g)}\n{md:+.4f}\n±{se:.4f}', (k, 0.095), ha='center', fontsize=7, va='top')
a.axhline(0, color='k', lw=0.6); a.set_xticks(range(len(order))); a.set_xticklabels(['control\n(no quake)'] + order[1:], fontsize=8)
a.set_ylim(-0.1, 0.1); a.set_ylabel('dv/v (%)  + = faster'); a.set_title(f'(a) dv/v per co-located pair ({band} Hz): black = median (± its error)', fontsize=9)
b = fig.add_axes([0.53, 0.55, 0.44, 0.38])
for r in F.itertuples():
    b.plot([r.ti, r.tj], [r.dvv, r.dvv], '-', lw=0.8, alpha=0.5, color='0.6' if r.quake == 'none' else '#d1495b')
for q in order[1:]:
    b.axvline(pd.Timestamp(q[:4] + {'2010': '-01-10', '2014': '-03-10', '2019': '-06-23', '2021': '-12-20', '2022': '-12-20', '2024': '-12-05'}[q[:4]]), color='b', ls='--', lw=0.7)
b.axhline(0, color='k', lw=0.6); b.set_ylim(-0.1, 0.1); b.set_ylabel('dv/v (%)')
b.set_title('(b) each pair = bar from earlier to later event; red = spans one quake (blue dashed), grey = control', fontsize=9)
c = fig.add_axes([0.05, 0.07, 0.42, 0.38])
g = F[F.quake == 'none']
c.errorbar(g.dt_d / 365.25, g.dvv, g.dvv_sd, fmt='o', ms=3, lw=0.5, alpha=0.5, color='0.5')
c.set_xscale('symlog', linthresh=0.1); c.axhline(0, color='k', lw=0.6); c.set_ylim(-0.1, 0.1)
c.set_xlabel('time between the two events (yr)'); c.set_ylabel('dv/v (%)')
c.set_title('(c) control pairs: dv/v vs time span', fontsize=9)
d = fig.add_axes([0.55, 0.07, 0.4, 0.4])
inv = []
for fn in ('cha_ncedc.txt', 'cha_iris.txt'):
    x = pd.read_csv(f'{R}/data/sci/repeater_stations/{fn}', sep='|', dtype=str); x.columns = [k.strip().lstrip('#').strip() for k in x.columns]; inv.append(x)
inv = pd.concat(inv); inv['sta'] = inv.Network.str.strip() + '.' + inv.Station.str.strip()
st = inv.groupby('sta').agg(lat=('Latitude', lambda v: v.astype(float).median()), lon=('Longitude', lambda v: v.astype(float).median()))
coast = pd.read_csv(f'{R}/data/maps/coast_ne10m_mtj.csv')
for _, cg in coast.groupby('seg'): d.plot(cg.lon, cg.lat, color='0.5', lw=0.7)
ctrl = S[S.quake == 'none'].groupby('sta').dvv.median()
q24 = S[S.quake == '2024 M7.0'].groupby('sta').agg(dvv=('dvv', 'median'), n=('dvv', 'size'))
q24 = q24[q24.n >= 3]
diff = (q24.dvv - ctrl.reindex(q24.index)).dropna()
sc = d.scatter(st.lon[diff.index], st.lat[diff.index], c=diff, cmap='RdBu', vmin=-0.05, vmax=0.05, s=90, marker='^', edgecolor='k')
for s_ in diff.index: d.annotate(f'{s_.split(".")[1]} {diff[s_]:+.3f}', (st.lon[s_], st.lat[s_]), fontsize=6, xytext=(4, 2), textcoords='offset points')
fam = F[F.quake == '2024 M7.0']
d.plot(-125.02, 40.37, 'r*', ms=14, mec='k')
d.set_xlim(-125.3, -122.9); d.set_ylim(39.5, 41.3); d.set_aspect(1 / np.cos(np.radians(40.3)))
plt.colorbar(sc, ax=d, shrink=0.7, label='dv/v (%) across 2024 M7.0 minus control (red = slower)')
d.set_title('(d) per-station coda+direct dv/v across the 2024 M7.0 (median over pairs, >= 3 pairs) minus control', fontsize=9)
fig.suptitle(f'Coda-wave interferometry of co-located repeat pairs (< 50 m; source offset and origin time fitted with direct waves): coda slope >= 8 s after S, {band} Hz', fontsize=11)
fig.savefig(f'{R}/figures/repeater_coda_joint.png', dpi=105)
print(F.groupby('quake').dvv.describe().round(4).to_string())
