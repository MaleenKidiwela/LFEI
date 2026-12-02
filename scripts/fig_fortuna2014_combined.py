#!/usr/bin/env python
"""(2026-11-30, user: 'combine all these into one') = fig_fortuna2014_all.py + GPS with the regional common motion kept (blue) + GPS P160
+ the Ferndale-fault zoom map and depth section (from fig_fortuna_ferndale_line.py). The 2014 Fortuna episode on one time axis
(2013-09-01..2015-03-01) + maps.
Panels: Eureka rain; GPS east and up (network median of near_resid = CME removed, stations <= 45 km and > 45 km from the swarm,
15-d mean); PNSN tremor per day (< 41.5 N, east of 124 W); Shelly LFEs per day; Fortuna swarm (ComCat, <= 5 km, 12-26 km);
dv/v long-period 0.1-0.2 Hz pairs (midpoint <= 30 km of the swarm vs others, median of pair series, 10-d bins, each pair demeaned
over 2013-09-01..2014-02-27); dv/v single stations 1-3 Hz (<= 30 km vs > 30 km, median, demeaned the same way).
Map: GPS offset 2013-12-24..2014-01-20 vs 60 d before (CME removed) with the fit 'drought unloading + broad deep slow slip'
(load + slab2 interface 40-42 N 25-45 km; scripts/sci_fortuna2014_gps_superpos_broad.py), tremor in that window, the swarm, the
2022 Ferndale fault (extended), the 2014 M6.8, and the long-period pairs near the swarm.
-> figures/fortuna2014_combined.png"""
import glob
import json
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402

R = '/home/seismic/LFE'
sys.path.insert(0, f'{R}/scripts')
import sci_gnss as G  # noqa: E402
import sci_noise_lp_net as L  # noqa: E402
import sci_fortuna2014_gps as A  # noqa: E402

FOR = (40.586, -124.086); M68 = (40.829, -125.134); EPI64 = (40.525, -124.423)
T1, T2 = pd.Timestamp('2013-09-01'), pd.Timestamp('2015-03-01')
REF = (pd.Timestamp('2013-09-01'), pd.Timestamp('2014-02-27'))
SW0, Q68 = pd.Timestamp('2014-03-02'), pd.Timestamp('2014-03-10 05:18')
TREM = [(pd.Timestamp('2013-12-24'), pd.Timestamp('2014-01-20')), (pd.Timestamp('2014-02-25'), pd.Timestamp('2014-03-02'))]
kx = 111.195 * np.cos(np.radians(40.6))
km = lambda la, lo: np.hypot((np.asarray(lo) - FOR[1]) * kx, (np.asarray(la) - FOR[0]) * 111.195)
C_NEAR, C_FAR = '#c0392b', '#555555'


def main():
    # ---------------- data
    g = pd.read_csv(f'{R}/data/sci/decline/raw/ghcn_USW00024213.csv', parse_dates=['DATE'])
    g['P'] = pd.to_numeric(g.PRCP, errors='coerce') / 10
    g = g[g.DATE.between(T1, T2)]
    Mg = pd.read_csv(f'{G.OUT}/station_meta.csv'); Mg = Mg[Mg.set == 'near']
    Rz = pd.read_csv(f'{G.OUT}/near_resid.csv.gz')
    Rz['t'] = G.mjd2dt(Rz.mjd.values); Rz = Rz[Rz.t.between(T1 - pd.Timedelta(days=20), T2 + pd.Timedelta(days=20))]
    Rz['near'] = Rz.sta.map(dict(zip(Mg.sta, km(Mg.lat, Mg.lon) <= 45)))
    gps = {}
    for nm, sel in (('near', True), ('far', False)):
        q = Rz[Rz.near == sel].groupby('t')[['e', 'u']].median()
        q = q.reindex(pd.date_range(q.index.min(), q.index.max())).rolling(15, center=True, min_periods=8).mean()
        gps[nm] = (q, int(Mg[(km(Mg.lat, Mg.lon) <= 45) == sel].shape[0]))
    T, d = A.tremor_daily(); d = d[(d.index >= T1) & (d.index <= T2)]
    lfe = pd.read_csv(G.CAT, usecols=['%year', 'month', 'day']).rename(columns={'%year': 'year'})
    lfe = pd.to_datetime(lfe).value_counts().sort_index(); lfe = lfe[(lfe.index >= T1) & (lfe.index <= T2)]
    C = pd.concat([pd.read_csv(f, usecols=['time', 'latitude', 'longitude', 'depth', 'mag', 'id']) for f in glob.glob(f'{R}/data/faults/cat_ext/comcat_*.csv')]).drop_duplicates('id')
    C['t'] = pd.to_datetime(C.time.str[:19])
    SW = C[(km(C.latitude, C.longitude) <= 5) & C.depth.between(12, 26) & C.t.between(T1, T2)]
    # LP dv/v 0.1-0.2 Hz
    E, data = L.load(); sel = L.select(E, '0.1-0.2', 'all', L.COMPS)
    jj = len(L.GRID) + list(L.EVD).index('M6.8_2014')
    nb = len(next(iter(data.values()))['bin10_full_both_dvv']); bt = L.DAY0 + pd.to_timedelta(np.arange(nb) * 10 + 5, 'D')
    ref = (bt >= REF[0]) & (bt <= REF[1]); rows = {}
    for e in sel.itertuples():
        dd = data[(e.pair, e.comp, '0.1-0.2')]
        if not np.isfinite(dd['step30_both'][jj]):
            continue
        v = dd['bin10_full_both_dvv'].astype(float)
        if np.isfinite(v[ref]).sum() >= 5:
            rows.setdefault(e.pair, []).append(v - np.nanmean(v[ref]))
    CL = pd.read_csv(f'{R}/data/sci/noise_lp/sites.csv').set_index('site')
    P = list(rows); S = np.array([np.nanmean(rows[p], axis=0) for p in P]) * 100
    pa = [p.split('_')[0] for p in P]; pb = [p.split('_')[1] for p in P]
    nr = km((CL.lat[pa].values + CL.lat[pb].values) / 2, (CL.lon[pa].values + CL.lon[pb].values) / 2) <= 30
    # SC 1-3 Hz
    D = pd.read_csv(f'{R}/data/sci/noise_dvv_sc_full/sc_10day.csv', parse_dates=['t'])
    D = D[(D.combo == 'SC') & (D.band == '1-3Hz') & D.t.between(T1, T2)]
    SI = pd.read_csv(f'{R}/data/sci/noise_is/sites.csv').set_index('site')
    sc = {}
    for sta, h in D.groupby('sta'):
        c = sta.split('.')[1]
        s = h.set_index('t').dvv_pct; m = s[REF[0]:REF[1]]
        if m.count() >= 5 and c in SI.index:
            sc[c] = (float(km(SI.lat[c], SI.lon[c])), s - m.mean())
    scn = pd.concat([v[1] for v in sc.values() if v[0] <= 30], axis=1).median(axis=1)
    scf = pd.concat([v[1] for v in sc.values() if v[0] > 30], axis=1).median(axis=1)
    nn_sc, nf_sc = sum(v[0] <= 30 for v in sc.values()), sum(v[0] > 30 for v in sc.values())
    # GPS map: offsets + load + broad deep slip fit (CME removed)
    O = pd.read_csv(f'{R}/data/sci/fortuna2014/gps_offsets.csv'); O = O[O.variant == 'resid'].reset_index(drop=True)
    days, M, V = A.series()
    S2 = pd.read_csv(f'{R}/data/slab/cas_slab2_dep_02.24.18.xyz', header=None, names=['lon', 'lat', 'dep']).dropna()
    S2['lon'] = np.where(S2.lon > 180, S2.lon - 360, S2.lon); S2['z'] = -S2.dep
    s2 = S2[S2.lat.between(40.0, 42.0) & S2.z.between(25, 45)]
    e_, n_ = A.en(s2.lat.values, s2.lon.values)
    cc, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(e_)), e_, n_]), s2.z.values, rcond=None)
    dip = np.degrees(np.arctan(np.hypot(cc[1], cc[2]))); strike = (np.degrees(np.arctan2(cc[1], cc[2])) - 90) % 360
    la_, lo_ = s2.lat.mean(), s2.lon.mean(); zc = cc[0] + cc[1] * A.en(la_, lo_)[0] + cc[2] * A.en(la_, lo_)[1]
    Lb = 2.0 * 111.195 / max(abs(np.cos(np.radians(strike))), 0.5); Wb = 20.0 / np.sin(np.radians(dip))
    Bb = A.rect_green(M, la_, lo_, zc, strike, dip, Lb, Wb, [90.0, 0.0]); Bl = A.green_load(M)
    o = A.offsets(days, V['resid'], *A.W_DUR)
    NS = A.null_starts(A.W_DUR[1] - A.W_DUR[0])
    sd = np.nanstd(np.array([A.offsets(days, V['resid'], t, t + A.W_DUR[1] - A.W_DUR[0]) for t in NS]), axis=0)
    x, chi, n = A.wls(o.ravel(), sd.ravel(), [Bl.ravel(), Bb[0].ravel(), Bb[1].ravel()])
    pred = x[0] * Bl + x[1] * Bb[0] + x[2] * Bb[1]
    mw = A.mw_slip(float(np.hypot(x[1], x[2])), Lb, Wb)
    print(f'map fit load+broad: water {-x[0] * 1e3:.0f} mm, deep slip Mw {mw:.2f}, chi2 {chi:.1f} (n {n})')
    # GPS with the far-station common mode kept (blue), near/far medians, 15-d
    tt = G.mjd2dt(days); wd = (tt >= T1 - pd.Timedelta(days=20)) & (tt <= T2 + pd.Timedelta(days=20))
    dS = km(M.lat.values, M.lon.values)
    gpsK = {nm: pd.DataFrame({c: np.nanmedian(V['resid+cme'][wd][:, sel, k], axis=1) for k, c in enumerate('enu')}, index=tt[wd])
                 .rolling(15, center=True, min_periods=8).mean() for nm, sel in (('near', dS <= 45), ('far', dS > 45))}
    # P160 (5.6 km from the swarm), CME removed, 10-d medians
    p160 = Rz[Rz.sta == 'P160'].set_index('t')[['e', 'u']].resample('10D').median()
    # Ferndale fault panels
    Cf = C[C.mag >= 1.5].copy()
    F14 = Cf[(km(Cf.latitude, Cf.longitude) <= 5) & Cf.depth.between(12, 26) & (Cf.t.dt.year == 2014)]
    k16 = np.hypot((Cf.longitude + 124.30) * kx, (Cf.latitude - 40.50) * 111.195) <= 3
    S16 = Cf[k16 & Cf.depth.between(12, 26) & Cf.t.between('2015-12-01', '2016-04-01')]
    A22 = Cf[Cf.t.between('2022-12-20', '2023-02-18') & Cf.latitude.between(40.3, 40.8) & Cf.longitude.between(-125.0, -123.7)]
    BGf = Cf[(Cf.t >= '2008-01-01') & Cf.longitude.between(-125.0, -123.7) & Cf.latitude.between(40.25, 40.85)]
    FF = json.load(open(f'{R}/data/faults/ffm/nc73821036_FFM.geojson'))['features']
    fsl = np.array([q['properties']['slip'] for q in FF]); fxy = np.array([np.mean(np.array(q['geometry']['coordinates'][0]), axis=0) for q in FF])
    fbig = fsl >= 0.25 * fsl.max()
    sl2 = S2[S2.lat.between(40.53, 40.57)].groupby((S2.lon / 0.02).round() * 0.02).z.mean()

    # ---------------- figure
    fig = plt.figure(figsize=(22, 24))
    outer = GridSpec(1, 2, width_ratios=[0.9, 1.4], wspace=0.22, left=0.05, right=0.98, top=0.96, bottom=0.04)
    gl = outer[0].subgridspec(3, 1, height_ratios=[1.45, 0.9, 0.55], hspace=0.28)
    gr = outer[1].subgridspec(9, 1, height_ratios=[0.6, 1.2, 1.2, 0.8, 0.7, 0.5, 0.7, 1.7, 1.7], hspace=0.12)
    am = fig.add_subplot(gl[0]); az = fig.add_subplot(gl[1]); asec = fig.add_subplot(gl[2])
    ax = [fig.add_subplot(gr[i]) for i in range(9)]
    for a in ax[1:]:
        a.sharex(ax[0])
    # map
    co = pd.read_csv(f'{R}/data/maps/coast_ne10m_mtj.csv')
    am.plot(co.lon, co.lat, 'k-', lw=0.7)
    for i in np.where(nr)[0]:
        am.plot([CL.lon[pa[i]], CL.lon[pb[i]]], [CL.lat[pa[i]], CL.lat[pb[i]]], '-', color=C_NEAR, lw=0.5, alpha=0.35, zorder=1)
    tw = T[(T.t >= TREM[0][0]) & (T.t <= TREM[0][1] + pd.Timedelta(days=1))]
    am.scatter(tw.lon, tw.lat, s=2, c='#d95f02', alpha=0.25, lw=0, zorder=1, label=f'tremor 24 Dec-20 Jan ({len(tw)})')
    cl = np.cos(np.radians(O.lat.values)); sc_ = 6
    am.quiver(O.lon, O.lat, O.dE / cl, O.dN, angles='xy', scale_units='xy', scale=sc_, color='k', width=0.0035, zorder=4, label='GPS observed')
    am.quiver(O.lon, O.lat, pred[:, 0] / cl, pred[:, 1], angles='xy', scale_units='xy', scale=sc_, color='#1b9e77', width=0.0025, zorder=5,
              label=f'drought ({-x[0] * 1e3:.0f} mm water) + deep slow slip (Mw {mw:.1f})')
    am.scatter(O.lon, O.lat, s=28, c=O.dU, cmap='RdBu_r', vmin=-3, vmax=3, edgecolor='k', lw=0.3, zorder=6)
    a74 = np.radians(74); Lf = 44.0
    am.plot([EPI64[1], EPI64[1] + Lf * np.sin(a74) / (111.195 * np.cos(np.radians(EPI64[0])))], [EPI64[0], EPI64[0] + Lf * np.cos(a74) / 111.195],
            '-', color='#7570b3', lw=3, zorder=3, label='2022 Ferndale M6.4 fault (extended)')
    am.plot(SW.longitude, SW.latitude, 'o', color='#6a3d9a', ms=4, mec='k', mew=0.3, zorder=7, label=f'Fortuna swarm 2014 ({len(SW)})')
    am.plot(M68[1], M68[0], '*', ms=18, color='r', mec='k', zorder=7, label='2014 M6.8 (10 Mar)')
    am.quiver([-124.95], [39.25], [1 / np.cos(np.radians(39.25))], [0], angles='xy', scale_units='xy', scale=sc_, color='k', width=0.0035)
    am.text(-124.95, 39.31, '1 mm', fontsize=8)
    am.set_xlim(-125.3, -122.3); am.set_ylim(39.0, 41.5); am.set_aspect(1 / np.cos(np.radians(40.3))); am.grid(alpha=.3)
    am.legend(fontsize=8, loc='upper left', ncol=1, framealpha=0.95)
    am.set_title('(a) GPS motion 24 Dec 2013-20 Jan 2014 (dots: up, red + / blue -, mm); red lines = long-period pairs near the swarm',
                 fontsize=9.5, loc='left')
    # (b) Ferndale fault zoom
    az.plot(co.lon, co.lat, 'k-', lw=0.8)
    az.scatter(BGf.longitude, BGf.latitude, s=2, c='#bbb', lw=0, label='all M>=1.5, 2008-2026')
    az.scatter(fxy[fbig, 0], fxy[fbig, 1], s=60, marker='s', c='#fdd49e', lw=0, label='2022 M6.4 slip >= 25 % of max (USGS)')
    az.scatter(A22.longitude, A22.latitude, s=8, c='#e66101', lw=0, label=f'2022 M6.4 aftershocks, 60 d ({len(A22)})')
    az.scatter(S16.longitude, S16.latitude, s=25, c='#1a9850', edgecolor='k', lw=0.3, label=f'2015-16 swarm ({len(S16)})')
    az.scatter(F14.longitude, F14.latitude, s=25, c='#6a3d9a', edgecolor='k', lw=0.3, label=f'2014 Fortuna swarm ({len(F14)})')
    az.plot(EPI64[1], EPI64[0], '*', ms=16, c='r', mec='k', label='2022 M6.4 epicentre')
    az.set_xlim(-125.0, -123.7); az.set_ylim(40.25, 40.85); az.set_aspect(1 / np.cos(np.radians(40.55))); az.grid(alpha=.3)
    az.legend(fontsize=7.5, loc='upper left', framealpha=0.95)
    az.set_title('(b) The swarm lies on the fault that broke in the 2022 Ferndale M6.4 (Gorda slab)', fontsize=9.5, loc='left')
    # (c) depth section along ~40.55 N
    for q, c_, z, sz in [(BGf[BGf.latitude.between(40.45, 40.65)], '#bbb', 1, 5), (A22[A22.latitude.between(40.45, 40.65)], '#e66101', 2, 6),
                         (S16, '#1a9850', 3, 18), (F14, '#6a3d9a', 4, 18)]:
        asec.scatter(q.longitude, q.depth, s=sz, c=c_, lw=0, zorder=z)
    asec.plot(sl2.index, sl2.values, 'k--', lw=1, label='top of the Gorda slab (slab2), 40.55 N')
    asec.set_ylim(40, 0); asec.set_xlim(-125.0, -123.7); asec.set_ylabel('depth (km)'); asec.set_xlabel('longitude (events 40.45-40.65 N)')
    asec.grid(alpha=.3); asec.legend(fontsize=7.5, loc='lower left')
    asec.set_title('(c) Depth section', fontsize=9.5, loc='left')
    # time series
    ax[0].bar(g.DATE, g.P, width=1, color='#3a6ea5'); ax[0].set_ylabel('rain\nEureka\n(mm/d)')
    for k, (col, lab) in enumerate((('e', 'GPS east (mm)'), ('u', 'GPS up (mm)'))):
        a = ax[1 + k]
        for nm, c_, ls in (('near', C_NEAR, '-'), ('far', C_FAR, '-')):
            q, nst = gps[nm]
            a.plot(q.index, q[col], ls, color=c_, lw=1.4, label=f'{nst} stations {"<=" if nm == "near" else ">"} 45 km from swarm (regional motion removed)')
        for nm, ls in (('near', '-'), ('far', ':')):
            q = gpsK[nm]
            a.plot(q.index, q[col], ls, color='#1f78b4', lw=1.1, alpha=0.85, label=f'{"<=" if nm == "near" else ">"} 45 km, regional motion kept')
        vals = pd.concat([gps['near'][0][col][T1:T2], gps['far'][0][col][T1:T2], gpsK['near'][col][T1:T2], gpsK['far'][col][T1:T2]])
        lo_, hi_ = vals.min(), vals.max()
        a.set_ylim(lo_ - 0.30 * (hi_ - lo_), hi_ + 0.05 * (hi_ - lo_))          # room below the curves for the legend (no clipping)
        a.axhline(0, color='k', lw=0.4); a.set_ylabel(lab.replace(' (', '\n(')); a.legend(fontsize=6.5, loc='lower left', ncol=2, framealpha=0.9)
    p6 = p160[(p160.index >= T1) & (p160.index <= T2)]
    ax[3].plot(p6.index, p6.e, '-o', ms=3, color='#1b7837', label='east'); ax[3].plot(p6.index, p6.u, '-o', ms=3, color='#999', label='up')
    ax[3].axhline(0, color='k', lw=0.4); ax[3].set_ylabel('GPS P160\n5.6 km from\nswarm (mm)'); ax[3].legend(fontsize=7, loc='lower left', ncol=2)
    ax[4].bar(d.index, d.values, width=1, color='#d95f02'); ax[4].set_ylabel('deep tremor\n(per day)')
    ax[5].bar(lfe.index, lfe.values, width=1, color='#888'); ax[5].set_ylabel('LFEs\n(per day)')
    ax[6].vlines(SW.t, 1, SW.mag, color='#6a3d9a', lw=1.2); ax[6].set_ylim(1, 3.5); ax[6].set_ylabel('Fortuna\nswarm (M)')
    w = (bt >= T1) & (bt <= T2)
    ax[7].plot(bt[w], np.nanmedian(S[nr], axis=0)[w], '-o', ms=3, color=C_NEAR, label=f'{nr.sum()} pairs <= 30 km from swarm')
    ax[7].plot(bt[w], np.nanmedian(S[~nr], axis=0)[w], '-o', ms=3, color=C_FAR, label=f'{(~nr).sum()} other pairs')
    ax[7].set_ylabel('dv/v (%)\nstation pairs\n0.1-0.2 Hz'); ax[7].legend(fontsize=7, loc='lower left', ncol=2); ax[7].axhline(0, color='k', lw=0.4)
    ax[8].plot(scn.index, scn.values, '-o', ms=3, color=C_NEAR, label=f'{nn_sc} stations <= 30 km')
    ax[8].plot(scf.index, scf.values, '-o', ms=3, color=C_FAR, label=f'{nf_sc} stations > 30 km')
    ax[8].set_ylabel('dv/v (%)\nsingle stations\n1-3 Hz'); ax[8].legend(fontsize=7, loc='lower left', ncol=2); ax[8].axhline(0, color='k', lw=0.4)
    for a in ax:
        for t0, t1 in TREM:
            a.axvspan(t0, t1 + pd.Timedelta(days=1), color='#d95f02', alpha=0.10, lw=0)
        a.axvline(SW0, color='#6a3d9a', ls=':', lw=1.4); a.axvline(Q68, color='r', ls='--', lw=1.2)
        a.grid(alpha=0.25); a.set_xlim(T1, T2)
        if a is not ax[-1]:
            plt.setp(a.get_xticklabels(), visible=False)
    ax[0].text(SW0 - pd.Timedelta(days=3), ax[0].get_ylim()[1] * 0.85, 'swarm starts', color='#6a3d9a', fontsize=8, ha='right')
    ax[0].text(Q68 + pd.Timedelta(days=3), ax[0].get_ylim()[1] * 0.85, 'M6.8', color='r', fontsize=8)
    ax[0].set_title('(d) The 2014 Fortuna episode: shaded = tremor bursts; dotted = swarm start (2 Mar); dashed = M6.8 (10 Mar)', fontsize=10, loc='left')
    fig.savefig(f'{R}/figures/fortuna2014_combined.png', dpi=120, bbox_inches='tight', pad_inches=0.3)
    print('written figures/fortuna2014_combined.png')


if __name__ == '__main__':
    main()
