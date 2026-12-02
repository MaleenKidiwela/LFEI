#!/usr/bin/env python
"""(2026-12-01, user: 'there's a clear change at 2022') Quick look, not reviewed.
Velocity change of each GNSS station and areal-strain-rate change of each triangle, per period after the big quakes,
relative to the 2009-2021 baseline:
  P1 2021-12-20 M6.2 -> 2022-12-20 M6.4, P2 2022-12-20 -> 2024-12-05 M7.0, P3 2024-12-05 -> 2026-11 (first 30 days after each
  quake skipped, so coseismic steps and the earliest afterslip do not enter the rates).
Rates by least squares (offset + slope + annual/semiannual) per window on near_clean.csv.gz (CME removed; scripts/sci_gnss.py)
and on areal_strain_triangles.csv.gz (scripts/sci_gnss_areal_strain.py).
Noise: the same rate difference for random windows of the same length inside 2009-2021 (no quake within 30 d of a window start)
-> 1 sd per station/component and per triangle (random-date null test). Output figures/gnss_rate_change_2022.png and data/sci/gnss/rate_change_2022.csv (one row per station component e/n or triangle a,
per period: change vs the 2009-2021 baseline and the random-window 1-sd; mm/yr for e/n, nstrain/yr for areal)."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

R0 = '/home/seismic/LFE'
STA = ['P157', 'P158', 'P159', 'P160', 'P161', 'P162', 'P163', 'P166', 'P167', 'P168', 'P169', 'P165', 'P326']
S = pd.read_csv(f'{R0}/data/sci/gnss/stations.csv').drop_duplicates('sta').set_index('sta').loc[STA]
G = pd.read_csv(f'{R0}/data/sci/gnss/near_clean.csv.gz')
G = G[G.sta.isin(STA)]
G['t'] = pd.to_datetime(G.mjd, unit='D', origin=pd.Timestamp('1858-11-17'))
T = pd.read_csv(f'{R0}/data/sci/gnss/areal_strain_triangles.csv.gz', index_col=0, parse_dates=True) * 1e9
BASE = ('2009-01-01', '2021-11-30')
P = [('2022-01-19', '2022-12-19', 'Dec 2021 M6.2 → Dec 2022 M6.4'), ('2023-01-19', '2024-12-04', 'Dec 2022 M6.4 → Dec 2024 M7.0'),
     ('2025-01-04', '2026-11-07', 'after the Dec 2024 M7.0')]
QD = pd.to_datetime(['2010-01-10', '2014-03-10', '2016-12-08', '2019-06-23', '2020-03-09', '2021-12-20'])


def rate(s, a, b):
    x = s[a:b].dropna()
    if len(x) < 0.5 * (pd.Timestamp(b) - pd.Timestamp(a)).days or len(x) < 150:
        return np.nan
    tt = (x.index - x.index[0]).days.values / 365.25
    w = 2 * np.pi * tt
    A = np.c_[np.ones_like(tt), tt, np.cos(w), np.sin(w), np.cos(2 * w), np.sin(2 * w)]
    c, *_ = np.linalg.lstsq(A, x.values, rcond=None)
    return c[1]


ser = {(s, c): G[G.sta == s].set_index('t')[c].sort_index() for s in STA for c in 'en'}
ser.update({(k, 'a'): T[k] for k in T.columns})
rng = np.random.default_rng(3)
res, null = {}, {}
for key, s in ser.items():
    v0 = rate(s, *BASE)
    res[key] = [rate(s, a, b) - v0 for a, b, _ in P]
    nn = {}
    for a, b, _ in P:
        L = pd.Timestamp(b) - pd.Timestamp(a)
        d = []
        for t0 in pd.to_datetime(rng.uniform(pd.Timestamp('2009-06-01').value, (pd.Timestamp('2021-11-30') - L).value, 120)):
            if ((QD > t0 - pd.Timedelta(days=30)) & (QD < t0 + L)).any():
                continue
            d.append(rate(s, t0, t0 + L) - v0)
        nn[(a, b)] = np.nanstd(d)
    null[key] = [nn[(a, b)] for a, b, _ in P]

pd.DataFrame([dict(item=k[0], component={'e': 'east_mm_yr', 'n': 'north_mm_yr', 'a': 'areal_nstrain_yr'}[k[1]], period=P[i][2],
                   start=P[i][0], end=P[i][1], change=res[k][i], null_sd=null[k][i]) for k in res for i in range(len(P))]
             ).to_csv(f'{R0}/data/sci/gnss/rate_change_2022.csv', index=False)
kx = 111.195 * np.cos(np.radians(40.5))
xy = {s: (S.lon[s] * kx, S.lat[s] * 111.195) for s in STA}
fig, axs = plt.subplots(1, 3, figsize=(19, 7.6))
cmap = plt.get_cmap('RdBu_r'); vm = 300
print('per period: station dv (mm/yr, east/north, null sd) and triangle areal-rate change (nstrain/yr, z)')
for j, (ax, (a, b, lab)) in enumerate(zip(axs, P)):
    print('==', lab)
    for k in T.columns:
        v, sd = res[(k, 'a')][j], null[(k, 'a')][j]
        tri = k.split('-')
        P_ = np.array([xy[s] for s in tri])
        if np.isfinite(v):
            ax.fill(*P_.T, color=cmap(0.5 + 0.5 * np.clip(v / vm, -1, 1)), ec='0.4', lw=0.5, alpha=0.9)
            ax.text(*P_.mean(0), f'{v:+.0f}\n(z {v / sd:+.1f})', ha='center', va='center', fontsize=6.8)
        else:
            ax.fill(*P_.T, facecolor='white', hatch='///', ec='0.6', lw=0.5)
        print(f'   {k:16s} {v:+7.0f}  sd {sd:4.0f}  z {v / sd:+.1f}')
    for s in STA:
        de, dn = res[(s, 'e')][j], res[(s, 'n')][j]
        se, sn = null[(s, 'e')][j], null[(s, 'n')][j]
        x0, y0 = xy[s]
        ax.plot(x0, y0, '^k', ms=6)
        ax.text(x0 + 1.2, y0 + 1.2, s, fontsize=7.5)
        if np.isfinite(de) and np.isfinite(dn):
            sig = np.hypot(de / se, dn / sn) > 2.5
            ax.annotate('', (x0 + 4 * de, y0 + 4 * dn), (x0, y0),
                        arrowprops=dict(arrowstyle='-|>', color='k' if sig else '0.55', lw=1.6 if sig else 1.0))
            print(f'   {s}: dE {de:+.1f} (sd {se:.1f})  dN {dn:+.1f} (sd {sn:.1f})')
    fx, fy = -124.086 * kx, 40.586 * 111.195
    mx, my = -124.423 * kx, 40.525 * 111.195
    ax.plot(fx, fy, '*', color='#5e3c99', ms=13, mec='k'); ax.plot(mx, my, '*', color='#d95f02', ms=15, mec='k')  # noqa: E702
    x0_, y0_ = min(v[0] for v in xy.values()), min(v[1] for v in xy.values())
    ax.annotate('', (x0_ + 4 * 2, y0_ - 4), (x0_, y0_ - 4), arrowprops=dict(arrowstyle='-|>', color='k', lw=1.6))
    ax.text(x0_, y0_ - 2.5, '2 mm/yr', fontsize=8)
    ax.set_xlim(x0_ - 12, max(v[0] for v in xy.values()) + 22); ax.set_ylim(y0_ - 7, max(v[1] for v in xy.values()) + 22)  # noqa: E702
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])   # noqa: E702
    ax.set_title(f'{lab}\nchange vs 2009-21 (arrows: velocity, black = > 2.5 sd)', fontsize=10)
sm = plt.cm.ScalarMappable(norm=matplotlib.colors.Normalize(-vm, vm), cmap=cmap)
cb = fig.colorbar(sm, ax=axs, orientation='horizontal', fraction=0.04, pad=0.03, shrink=0.5)
cb.set_label('change of areal strain rate (nanostrain/yr; red = more expansion, blue = more contraction); z vs random 2009-21 windows')
fig.suptitle('GNSS: change in station velocity and areal strain rate after the 2021, 2022 and 2024 quakes (first look)',
             fontsize=13, fontweight='bold')
fig.savefig(f'{R0}/figures/gnss_rate_change_2022.png', dpi=160, bbox_inches='tight')
