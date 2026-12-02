#!/usr/bin/env python
"""(2026-12-01, user: 'can u calculate areal strain in this region') FIRST LOOK, not reviewed.
Areal strain (exx + eyy; + = expansion, - = contraction) from daily GNSS east/north positions
(data/sci/gnss/near_clean.csv.gz, mm, common-mode removed by scripts/sci_gnss.py) on a Delaunay triangulation of the
stations around Ferndale/Fortuna. Each triangle: exact uniform displacement gradient from its 3 stations, per day.
Thin triangles (smallest angle < 20 deg) dropped. Outputs data/sci/gnss/areal_strain_triangles.csv.gz,
figures/gnss_areal_strain.png:
 (a) map of the 2-month postseismic areal strain after the 2022 M6.4 (mean 21-23 Dec 2022 -> mean 26-28 Feb 2023,
     the Shelly et al. 2024 window), (b) time series 2008-2026 (30-day median, long-term linear trend removed)."""
import numpy as np
import pandas as pd
from scipy.spatial import Delaunay
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

R0 = '/home/seismic/LFE'
STA = ['P157', 'P158', 'P159', 'P160', 'P161', 'P162', 'P163', 'P166', 'P167', 'P168', 'P169', 'P165', 'P326']
S = pd.read_csv(f'{R0}/data/sci/gnss/stations.csv').drop_duplicates('sta').set_index('sta').loc[STA]
G = pd.read_csv(f'{R0}/data/sci/gnss/near_clean.csv.gz')
G = G[G.sta.isin(STA)]
kx = 111.195 * np.cos(np.radians(40.5))
xy = np.c_[S.lon * kx, S.lat * 111.195]                       # km
E = G.pivot(index='mjd', columns='sta', values='e').reindex(columns=STA)
N = G.pivot(index='mjd', columns='sta', values='n').reindex(columns=STA)
t = pd.to_datetime(E.index.values, unit='D', origin=pd.Timestamp('1858-11-17'))
tri = Delaunay(xy).simplices


def min_angle(p):
    a = [np.linalg.norm(p[(i + 1) % 3] - p[i]) for i in range(3)]
    return min(np.degrees(np.arccos(np.clip((a[(i + 1) % 3] ** 2 + a[(i + 2) % 3] ** 2 - a[i] ** 2) /
                                            (2 * a[(i + 1) % 3] * a[(i + 2) % 3]), -1, 1))) for i in range(3))


rows, keep = {}, []
for tr in tri:
    p = xy[tr]
    if min_angle(p) < 20:
        continue
    A = np.c_[np.ones(3), p - p.mean(0)] * 1e3                  # m
    Ai = np.linalg.inv(A)
    e = E[[STA[i] for i in tr]].values / 1e3; n = N[[STA[i] for i in tr]].values / 1e3   # noqa: E702  m
    ge = e @ Ai.T; gn = n @ Ai.T                                  # noqa: E702  [u0, du/dx, du/dy]
    name = '-'.join(STA[i] for i in tr)
    rows[name] = ge[:, 1] + gn[:, 2]                              # areal strain
    keep.append((name, tr, p.mean(0)))
D = pd.DataFrame(rows, index=t)
D.to_csv(f'{R0}/data/sci/gnss/areal_strain_triangles.csv.gz')

FOR = np.array([-124.086 * kx, 40.586 * 111.195]); M64 = np.array([-124.423 * kx, 40.525 * 111.195])  # noqa: E702


def window(a, b):
    return D[a:b].mean()


post = window('2023-02-26', '2023-02-28') - window('2022-12-21', '2022-12-23')
# noise of a 3-day mean difference 2 months apart, from 200 random dates (no big quake within 60 d)
rng = np.random.default_rng(0)
big = pd.to_datetime(['2010-01-10', '2014-03-10', '2016-12-08', '2019-06-23', '2020-03-09', '2021-12-20', '2022-12-20', '2024-12-05'])
nul = []
for d0 in pd.to_datetime(rng.uniform(pd.Timestamp('2009-01-01').value, pd.Timestamp('2026-06-01').value, 600)):
    if (abs(big - d0) < pd.Timedelta(days=90)).any():
        continue
    a = D[d0:d0 + pd.Timedelta(days=2)].mean(); b = D[d0 + pd.Timedelta(days=67):d0 + pd.Timedelta(days=69)].mean()  # noqa: E702
    nul.append(b - a)
    if len(nul) == 200:
        break
nul = pd.DataFrame(nul)
sig = nul.std()
# same season (21-23 Dec -> 26-28 Feb) in the other winters, no M>=6 quake in the window
ssn = []
for y in range(2008, 2026):
    if y in (2009, 2013, 2021, 2022, 2024):          # winters with a big quake in or just before the window
        continue
    ssn.append(D[f'{y + 1}-02-26':f'{y + 1}-02-28'].mean() - D[f'{y}-12-21':f'{y}-12-23'].mean())
ssn = pd.DataFrame(ssn); ssn_m = ssn.mean()
print('2-month postseismic areal strain (nanostrain) vs random-date null 1-sigma:')
for k in post.index:
    print(f'  {k:16s} {post[k] * 1e9:+7.1f}   null sd {sig[k] * 1e9:5.1f}   z {post[k] / sig[k]:+.1f}   other winters mean {ssn_m[k] * 1e9:+6.1f} sd {ssn.std()[k] * 1e9:5.1f} (n {ssn[k].count()})')

fig = plt.figure(figsize=(15, 7.5))
gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.9], wspace=0.15, left=0.05, right=0.98, top=0.88, bottom=0.08)
a1, a2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
cmap = plt.get_cmap('RdBu_r'); vm = 150
for name, tr, c in keep:
    v = post[name] * 1e9
    if not np.isfinite(v):
        a1.fill(*xy[tr].T, facecolor='white', hatch='///', ec='0.6', lw=0.6)
        a1.text(*c, 'no data', ha='center', va='center', fontsize=7.5, color='0.4')
        continue
    a1.fill(*xy[tr].T, color=cmap(0.5 + 0.5 * np.clip(v / vm, -1, 1)), ec='0.3', lw=0.6, alpha=0.9)
    a1.text(*c, f'{v:+.0f}\n±{sig[name] * 1e9:.0f}\n(winters {ssn_m[name] * 1e9:+.0f})', ha='center', va='center', fontsize=7)
a1.plot(*xy.T, '^k', ms=6)
for s_, (x_, y_) in zip(STA, xy):
    a1.text(x_ + 1, y_ + 1, s_, fontsize=8)
a1.plot(*FOR, '*', color='#5e3c99', ms=14, mec='k'); a1.plot(*M64, '*', color='#d95f02', ms=16, mec='k')  # noqa: E702
a1.text(FOR[0] + 1.5, FOR[1] - 3, 'Fortuna', color='#5e3c99', fontsize=9, fontweight='bold')
a1.text(M64[0] - 1.5, M64[1] + 2, 'M6.4', color='#d95f02', fontsize=9, fontweight='bold', ha='right')
a1.set_aspect('equal'); a1.set_xticks([]); a1.set_yticks([])  # noqa: E702
a1.set_title('(a) 2 months after the 2022 M6.4 (21 Dec – 28 Feb)\nnanostrain, red = expansion, blue = contraction;\n± = 1 sd on random dates;\n(winters) = same window, mean of other years',
             loc='left', fontsize=10)
sm = plt.cm.ScalarMappable(norm=matplotlib.colors.Normalize(-vm, vm), cmap=cmap)
cb = fig.colorbar(sm, ax=a1, orientation='horizontal', fraction=0.04, pad=0.03); cb.set_label('areal strain (nanostrain)')  # noqa: E702

# (b) time series of the triangles around Fortuna and the M6.4
inside = lambda tr, p: Delaunay(xy[tr]).find_simplex(p) >= 0   # noqa: E731
sel = [n for n, tr, c in keep if inside(tr, FOR) or inside(tr, M64)]
sel += [n for n, tr, c in keep if n not in sel and min(np.linalg.norm(c - FOR), np.linalg.norm(c - M64)) < 20][:2]
cols = ['#5e3c99', '#d95f02', '#1b9e77', '#e7298a']
for k, n in enumerate(sel):
    y = D[n].dropna()
    tt = (y.index - y.index[0]).days.values / 365.25
    fit = np.polyfit(tt, y.values, 1)
    r = (y - np.polyval(fit, tt)).rolling('30D', min_periods=15).median() * 1e9
    lab = n + (' (contains Fortuna)' if inside(next(tr for m, tr, _ in keep if m == n), FOR) else
               ' (contains M6.4)' if inside(next(tr for m, tr, _ in keep if m == n), M64) else '')
    a2.plot(r.index, r.values - 300 * k, color=cols[k % 4], lw=1.1, label=f'{lab}; trend {fit[0] * 1e9:+.0f} nstrain/yr removed')
for d_, l_ in [('2010-01-10', 'M6.5'), ('2014-03-10', 'M6.8'), ('2016-12-08', 'M6.6'), ('2021-12-20', 'M6.2'), ('2022-12-20', 'M6.4'), ('2024-12-05', 'M7.0')]:
    a2.axvline(pd.Timestamp(d_), color='#c0392b', ls='--', lw=0.8)
    a2.text(pd.Timestamp(d_), 0.985, l_, va='top', transform=a2.get_xaxis_transform(), color='#c0392b', fontsize=9, ha='center')
a2.axvline(pd.Timestamp('2014-03-02'), color='#5e3c99', ls=':', lw=1)
a2.set_ylabel('areal strain (nanostrain, 30-day median, offset 300 per triangle)')
a2.legend(loc='lower left', fontsize=8)
a2.set_title('(b) Areal strain over time, triangles around Fortuna and the M6.4', loc='left', fontsize=10)
a2.set_xlim(pd.Timestamp('2008-01-01'), pd.Timestamp('2026-11-15'))
fig.suptitle('GNSS areal strain around Ferndale / Fortuna (first look, not reviewed)', fontsize=13, fontweight='bold')
fig.savefig(f'{R0}/figures/gnss_areal_strain.png', dpi=180)
