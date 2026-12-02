#!/usr/bin/env python
"""(2026-12-01, user: add borehole strainmeter areal strain to the GNSS areal-strain look) FIRST LOOK, not reviewed.
Daily areal strain 2008-2026 at the PBO Gladwin strainmeters B045, B933, B934, B935 (cached 10-min gauges,
data/sci/strain/raw/, loaded with scripts/sci_strain_stack.py helpers; unit coupling, uncalibrated).
Per gauge: daily median (removes most tidal signal), gauge resets removed (anomalous daily jumps, except within
+-1 day of M>=6 quakes so coseismic steps stay), then areal = least-squares gauge->tensor (>= 3 gauges).
Per station: fit and remove  a + b t + c exp(-t/tau) (borehole relaxation, tau grid) + k * daily pressure;
seasonal and transient signals are kept. Compared with the GNSS triangle containing each strainmeter
(data/sci/gnss/areal_strain_triangles.csv.gz, scripts/sci_gnss_areal_strain.py).
Also prints which GNSS station drives the P159-P158-P160 contraction after the 2024 M7.0.
Outputs data/sci/strain/bsm_areal_daily.csv, figures/bsm_gnss_areal_strain.png."""
import sys
import numpy as np
import pandas as pd
from scipy.spatial import Delaunay
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

R0 = '/home/seismic/LFE'
sys.path.insert(0, f'{R0}/scripts')
import sci_strain_stack as SS  # noqa: E402

QK = [('2010-01-10', 'M6.5'), ('2014-03-10', 'M6.8'), ('2016-12-08', 'M6.6'), ('2019-06-23', 'M5.6'),
      ('2021-12-20', 'M6.2'), ('2022-12-20', 'M6.4'), ('2024-12-05', 'M7.0')]
qd = pd.to_datetime([q[0] for q in QK])
t10 = pd.to_datetime(SS.GRID0 + np.arange(SS.NGRID) * SS.DT, unit='s')
day = t10.floor('D')
rows = {}
for sta in SS.STATIONS:
    G = SS.load_station(sta)
    gd = pd.DataFrame({c: G[c] for c in ['RS1', 'RS2', 'RS3', 'RS4', 'RDO']}).groupby(day.values)
    med = gd.median(); cnt = gd.count()                                   # noqa: E702
    for c in ['RS1', 'RS2', 'RS3', 'RS4']:
        med.loc[cnt[c] < 72, c] = np.nan                                  # need half a day of 10-min samples
    idx = med.index
    core = np.zeros(len(idx), bool)
    for q in qd:
        core |= (idx >= q - pd.Timedelta(days=1)) & (idx <= q + pd.Timedelta(days=1))
    for c in ['RS1', 'RS2', 'RS3', 'RS4']:
        x = med[c].values.copy(); ok = np.isfinite(x)                     # noqa: E702
        if ok.sum() < 100:
            continue
        xf, nfix, _ = SS.destep(np.interp(np.arange(len(x)), np.flatnonzero(ok), x[ok]), core, thr_abs=5.0, k=10.0)
        xf[~ok] = np.nan
        med[c] = xf
        print(f'{sta} {c}: {nfix} daily jumps removed')
    A = np.vstack([med[c].values for c in ['RS1', 'RS2', 'RS3', 'RS4']])
    ar = np.array([SS.to_tensor(sta, A[:, i])[0] for i in range(A.shape[1])])
    s = pd.Series(ar, index=idx)
    p = med.RDO.reindex(idx)
    ok = s.notna() & p.notna()
    tt = (idx - idx[0]).days.values.astype(float)
    best = None
    for tau in [100, 200, 400, 800, 1600, 3200]:
        X = np.c_[np.ones(len(tt)), tt / 365.25, np.exp(-tt / tau), p.fillna(p.median()).values - 1013]
        b, *_ = np.linalg.lstsq(X[ok], s[ok].values, rcond=None)
        r = s[ok].values - X[ok] @ b
        if best is None or (r ** 2).sum() < best[0]:
            best = ((r ** 2).sum(), tau, b, X)
    _, tau, b, X = best
    rows[sta] = s - X @ b
    print(f'{sta}: {s.notna().sum()} days, tau {tau} d, trend {b[1]:+.0f} nstrain/yr, pressure {b[3]:+.2f} nstrain/hPa')
B = pd.DataFrame(rows)
B.to_csv(f'{R0}/data/sci/strain/bsm_areal_daily.csv')

# GNSS triangle containing each strainmeter
T = pd.read_csv(f'{R0}/data/sci/gnss/areal_strain_triangles.csv.gz', index_col=0, parse_dates=True)
S = pd.read_csv(f'{R0}/data/sci/gnss/stations.csv').drop_duplicates('sta').set_index('sta')
kx = 111.195 * np.cos(np.radians(40.5))
gtri = {}
for sta, (la, lo) in SS.STA_LL.items():
    for n in T.columns:
        v = n.split('-')
        P = np.c_[S.loc[v, 'lon'] * kx, S.loc[v, 'lat'] * 111.195]
        if Delaunay(P).find_simplex([lo * kx, la * 111.195]) >= 0:
            gtri[sta] = n
print('GNSS triangle containing each strainmeter:', gtri)

# which station drives the P159-P158-P160 contraction after the M7.0: position change 2024-11 -> 2026-06 vs pre-M7 trend
G = pd.read_csv(f'{R0}/data/sci/gnss/near_clean.csv.gz')
G['t'] = pd.to_datetime(G.mjd, unit='D', origin=pd.Timestamp('1858-11-17'))
print('station motion 2024-12-06..2026-06 minus 2020-2024 trend (mm):')
for s_ in ['P158', 'P159', 'P160', 'P157', 'P161', 'P163', 'P167']:
    g = G[G.sta == s_].set_index('t')
    pre = g['2020-01-01':'2024-11-30']; post = g['2024-12-07':'2026-06-30']  # noqa: E702
    if len(pre) < 300 or len(post) < 100:
        print(f'  {s_}: too little data'); continue                         # noqa: E702
    out = []
    for c in 'en':
        ty = (pre.index - pre.index[0]).days / 365.25
        f = np.polyfit(ty, pre[c], 1)
        tp = (post.index - pre.index[0]).days / 365.25
        r = post[c] - np.polyval(f, tp)
        out.append(r.iloc[-60:].median() - r.iloc[:10].median())
    print(f'  {s_}: dE {out[0]:+.1f}  dN {out[1]:+.1f}')

fig, axs = plt.subplots(len(SS.STATIONS), 1, figsize=(14, 2.6 * len(SS.STATIONS)), sharex=True, gridspec_kw=dict(hspace=0.1))
for ax, sta in zip(axs, SS.STATIONS):
    y = B[sta].dropna()
    ax.plot(y.index, y.rolling('10D', min_periods=5).median().values, color='k', lw=0.9,
            label=f'{sta} borehole strainmeter (10-day median, relaxation + trend + pressure removed)')
    if sta in gtri:
        g = T[gtri[sta]].dropna()
        tt = (g.index - g.index[0]).days.values / 365.25
        r = (g - np.polyval(np.polyfit(tt, g.values, 1), tt)) * 1e9
        r = r.rolling('30D', min_periods=15).median()
        ax.plot(r.index, r.values - np.nanmedian(r.values) + np.nanmedian(y.values), color='#1b9e77', lw=0.9, alpha=0.8,
                label=f'GNSS triangle {gtri[sta]} (30-day median, linear trend removed)')
    for q, (d_, l_) in zip(qd, QK):
        ax.axvline(q, color='#c0392b', ls='--', lw=0.8)
        if ax is axs[0]:
            ax.text(q, 1.02, l_, transform=ax.get_xaxis_transform(), color='#c0392b', fontsize=9, ha='center')
    ax.axvline(pd.Timestamp('2014-03-02'), color='#5e3c99', ls=':', lw=1)
    lo, hi = np.nanpercentile(y.values, [0.5, 99.5])
    ax.set_ylim(lo - 0.15 * (hi - lo), hi + 0.35 * (hi - lo))
    ax.legend(loc='upper left', fontsize=8, ncol=2, frameon=False)
    la, lo_ = SS.STA_LL[sta]
    ax.text(0.995, 0.04, f'{la:.2f}N {-lo_:.2f}W', transform=ax.transAxes, ha='right', fontsize=8, color='0.4')
axs[len(axs) // 2].set_ylabel('areal strain (nanostrain, + = expansion)')
axs[-1].set_xlim(pd.Timestamp('2008-01-01'), pd.Timestamp('2026-11-15'))
fig.suptitle('Areal strain: borehole strainmeters vs GNSS triangles (first look, uncalibrated, not reviewed)',
             fontsize=13, fontweight='bold', y=0.94)
fig.savefig(f'{R0}/figures/bsm_gnss_areal_strain.png', dpi=170, bbox_inches='tight')
