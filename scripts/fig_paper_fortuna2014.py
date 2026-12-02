#!/usr/bin/env python
"""Publication figure: the 2014 Fortuna episode (user 2026-11-30: 'make a high quality publication worthy figure').
Same data and selections as scripts/fig_fortuna2014_combined.py (load() is that script's data part); paperfig style (190 mm, 7 pt,
Okabe-Ito colours, vector PDF + 600 dpi PNG) -> figures/paper/fig_fortuna2014.{pdf,png}.
(a) GPS offset 24 Dec 2013-20 Jan 2014 vs the 60 d before (far-station common mode removed), model drought unloading + broad deep
    slow slip (slab2 interface 40-42 N, 25-45 km), tremor in the window, long-period pairs <= 30 km from the swarm, 2022 Ferndale
    fault (extended), 2014 M6.8.  (b) Ferndale fault zoom: 2014 swarm, 2015-16 swarm, 2022 M6.4 aftershocks (60 d) and USGS slip.
(c) True-scale depth section 40.45-40.65 N with the slab2 top.  (d-j) 2013-09..2015-03: Eureka rain; GPS east/up network medians
    (<= 45 km vs > 45 km from the swarm, common mode removed; thin blue = kept); PNSN tremor (< 41.5 N, E of 124 W); swarm; dv/v
    long-period pairs 0.1-0.2 Hz and single stations 1-3 Hz near vs far (10-d bins, demeaned 2013-09..2014-02).
Data cached in the scratchpad after the first run (--reload to rebuild).
--nomodel (user 2026-12-01): no GPS model arrows/legend in (a), and (i)/(j) from the 30-day backward stacks (1-day step; value at the
    stack's last day) of scripts/dvv_cache.py [pairs panel: short-period IS 0.3-0.6 Hz, 2026-12-01]; no blue 'regional common motion kept' GPS lines in (e)/(f) instead of the 10-day bins/blocks: LP pairs 0.1-0.2 Hz (production selection, stack cc >= 0.3,
    mean over components) and SC 1-3 Hz from the 30-DAY backward stack (near = <= 30 km from the swarm: B045, KMPB, KCT, JCC); fixed sets = entities with >= 70 % of days 2013-09..2015-03 and >= 50 % of the reference
    window; each referenced to its 2013-09-01..2014-02-27 mean; daily median, shown where >= 50 % of the set has a value.
    The map's near-swarm pairs are the same fixed near set. Rain (d) from the Scotia gauge (NOAA GHCN-D USC00048045; file
    data/sci/decline/raw/ghcn_USC00048045.csv, from NCEI by_station, QFLAG-flagged values dropped) instead of Eureka.  -> figures/paper/fig_fortuna2014_nomodel.{pdf,png}."""
import glob
import json
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

R = '/home/seismic/LFE'
sys.path.insert(0, f'{R}/scripts')
import sci_gnss as G  # noqa: E402
import sci_noise_lp_net as L  # noqa: E402
import sci_fortuna2014_gps as A  # noqa: E402
import paperfig as P  # noqa: E402

FOR = (40.586, -124.086); M68 = (40.829, -125.134); EPI64 = (40.525, -124.423)
T1, T2 = pd.Timestamp('2013-09-01'), pd.Timestamp('2015-03-01')
REF = (pd.Timestamp('2013-09-01'), pd.Timestamp('2014-02-27'))
SW0, Q68 = pd.Timestamp('2014-03-02'), pd.Timestamp('2014-03-10 05:18')
TREM = [(pd.Timestamp('2013-12-24'), pd.Timestamp('2014-01-20')), (pd.Timestamp('2014-02-25'), pd.Timestamp('2014-03-02'))]
# --ep 2016 (user 2026-12-01: 'the exact figure for the 2015-16 swarm, centred on 2016 Feb 20-25'): same panels and recipes.
EP = sys.argv[sys.argv.index('--ep') + 1] if '--ep' in sys.argv else '2014'
SWR = 5.0                                                     # swarm selection radius (km) around FOR
TXT = dict(sw0='swarm starts', q='M6.8', trem='tremor', maptitle='GPS motion, 24 Dec 2013-20 Jan 2014 (vs. 60 days before)',
           tremmap='deep tremor\n24 Dec-20 Jan', swname='Fortuna swarm', swxy=(-123.78, 40.90), out='fig_fortuna2014')
if EP == '2016':
    FOR = (40.50, -124.30); SWR = 3.0; M68 = None              # 2015-16 swarm (families F2702/F2716), as panel (b)'s 2015-16 selection
    T1, T2 = pd.Timestamp('2015-05-22'), pd.Timestamp('2016-11-22')           # +-9 months around the 2016-02-20..25 main burst
    REF = (pd.Timestamp('2015-05-22'), pd.Timestamp('2015-12-16'))           # before the first burst (2015-12-19)
    SW0, Q68 = pd.Timestamp('2015-12-19'), pd.Timestamp('2016-02-20')
    TREM = [(pd.Timestamp('2015-12-11'), pd.Timestamp('2015-12-28')), (pd.Timestamp('2016-02-09'), pd.Timestamp('2016-02-11'))]  # PNSN daily counts
    TXT = dict(sw0='swarm starts', q='main burst', trem='tremor', maptitle='GPS motion, 11-28 Dec 2015 (vs. 60 days before)',
               tremmap='deep tremor\n11-28 Dec 2015', swname='2015-16 swarm', swxy=(-123.78, 40.90), out='fig_swarm2016')
MAPWIN = TREM[0]                                              # GPS map window (2014, 2016: the tremor episode)
if EP == '2022':                                              # user 2026-12-01: 'do the reproduction for 2022 earthquake too'
    FOR = EPI64; M68 = EPI64; SWR = None                      # near = <= 30 km from the M6.4 epicentre; panel (h) = events <= 5 km off the fault
    T1, T2 = pd.Timestamp('2022-03-20'), pd.Timestamp('2023-09-20')           # +-9 months
    REF = (pd.Timestamp('2022-03-20'), pd.Timestamp('2022-12-15'))
    SW0, Q68 = pd.Timestamp('2022-12-20 10:34'), None
    TREM = [(pd.Timestamp('2022-05-06'), pd.Timestamp('2022-06-02')), (pd.Timestamp('2023-01-09'), pd.Timestamp('2023-02-05'))]  # A.tremor_episodes
    MAPWIN = (pd.Timestamp('2022-11-21'), pd.Timestamp('2022-12-19'))       # no tremor episode in the months before: the 4 weeks before the M6.4
    A.SPAN = (A.mj('2008-01-01'), A.mj('2024-06-30'))          # GPS series beyond the 2021-11-30 default
    TXT = dict(sw0='M6.4', q='', trem='tremor', maptitle='GPS motion, 21 Nov-19 Dec 2022 (vs. 60 days before)',
               tremmap='deep tremor\n21 Nov-19 Dec 2022', swname='2022 M6.4 epicentre', swxy=(-123.78, 40.90), out='fig_ferndale2022',
               qname='2022 M6.4', swpanel='Fault\nquakes (M)')
TXT.setdefault('qname', '2014 M6.8'); TXT.setdefault('swpanel', 'Swarm\n(M)'); TXT.setdefault('from', 'swarm')
if EP == '2022':
    TXT.update({'from': 'epicentre', 'swname': 'quakes on the fault'})
FORT14 = (40.586, -124.086)
kx = 111.195 * np.cos(np.radians(40.6))
km = lambda la, lo: np.hypot((np.asarray(lo) - FOR[1]) * kx, (np.asarray(la) - FOR[0]) * 111.195)
C_NEAR, C_FAR = '#c0392b', '#555555'


def load():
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
    if SWR is not None:
        SW = C[(km(C.latitude, C.longitude) <= SWR) & C.depth.between(12, 26) & C.t.between(T1, T2)]
    else:                                                      # 2022: within 5 km of the 32-km M6.4 fault segment (as near_ferndale, 5 km)
        SW = C[near_ferndale(C.latitude.values, C.longitude.values, 5.0) & C.depth.between(10, 30) & C.t.between(T1, T2)]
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
    if EP != '2014':                                              # same offset rule (A.offsets: window mean minus 60-d pre mean), new window
        o_ = A.offsets(days, V['resid'], A.mj(MAPWIN[0]), A.mj(MAPWIN[1]))
        O = pd.DataFrame(dict(sta=M.sta, lon=M.lon, lat=M.lat, dE=o_[:, 0], dN=o_[:, 1], dU=o_[:, 2])).dropna().reset_index(drop=True)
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
    F14 = Cf[(np.hypot((Cf.longitude - FORT14[1]) * kx, (Cf.latitude - FORT14[0]) * 111.195) <= 5) & Cf.depth.between(12, 26) & (Cf.t.dt.year == 2014)]
    k16 = np.hypot((Cf.longitude + 124.30) * kx, (Cf.latitude - 40.50) * 111.195) <= 3
    S16 = Cf[k16 & Cf.depth.between(12, 26) & Cf.t.between('2015-12-01', '2016-04-01')]
    A22 = Cf[Cf.t.between('2022-12-20', '2023-02-18') & Cf.latitude.between(40.3, 40.8) & Cf.longitude.between(-125.0, -123.7)]
    BGf = Cf[(Cf.t >= '2008-01-01') & Cf.longitude.between(-125.0, -123.7) & Cf.latitude.between(40.25, 40.85)]
    FF = json.load(open(f'{R}/data/faults/ffm/nc73821036_FFM.geojson'))['features']
    fsl = np.array([q['properties']['slip'] for q in FF]); fxy = np.array([np.mean(np.array(q['geometry']['coordinates'][0]), axis=0) for q in FF])
    fbig = fsl >= 0.25 * fsl.max()
    sl2 = S2[S2.lat.between(40.53, 40.57)].groupby((S2.lon / 0.02).round() * 0.02).z.mean()

    return dict(g=g, gps=gps, T=T, d=d, lfe=lfe, SW=SW, bt=bt, S=S, nr=nr, pa=pa, pb=pb, CL=CL, scn=scn, scf=scf, nn_sc=nn_sc, nf_sc=nf_sc,
                O=O, pred=pred, mw=mw, water=-x[0] * 1e3, gpsK=gpsK, F14=F14, S16=S16, A22=A22, BGf=BGf, fxy=fxy, fbig=fbig, sl2=sl2)


def near_ferndale(lat, lon, dmax=20.0):
    """within 20 km of the 2022 M6.4 fault segment (epicentre, azimuth 74 deg, 32 km); copy of sci_dvv_nearfar_v2.near_ferndale"""
    KX_, U = 111.195 * np.cos(np.radians(40.55)), np.array([np.sin(np.radians(74.0)), np.cos(np.radians(74.0))])
    e = (np.asarray(lon) - EPI64[1]) * KX_; n = (np.asarray(lat) - EPI64[0]) * 111.195
    x = e * U[0] + n * U[1]; y = -e * U[1] + n * U[0]
    return np.hypot(np.where(x < 0, -x, np.where(x > 32.0, x - 32.0, 0.0)), y) <= dmax


def back10():
    """10-day backward-stack near/far series (see --nomodel in the docstring)"""
    import dvv_cache as DC
    w = (DC.idx >= T1) & (DC.idx <= T2); r = (DC.idx >= REF[0]) & (DC.idx <= REF[1]); t = DC.idx[w]
    out = {}
    for meth, band, nst in (('IS', '0.3-0.6', 30), ('SC', '1-3Hz', 30)):   # pairs: short-period 0.3-0.6 Hz (user 2026-12-01; tried LP 0.1-0.2, IS 0.5-1)
          # both 30-day; SC 1-3 Hz, 4 stations <= 30 km (user 2026-12-01; SC 0.5-1 Hz and 10-day tried, dropped)
        X, meta = DC.pairs(DC.load(nst, meth), band, ccmin=0.3 if meth != 'SC' else None)
        ok = (np.isfinite(X[:, w]).mean(1) >= 0.7) & (np.isfinite(X[:, r]).mean(1) >= 0.5)
        X, meta = X[ok], meta[ok].reset_index(drop=True)
        with np.errstate(all='ignore'):
            X = X - np.nanmean(X[:, r], axis=1, keepdims=True)
        # pairs: midpoint <= 30 km from the swarm; SC: <= 20 km from the 2022 Ferndale fault (as sci_dvv_nearfar_v2.near_ferndale;
        # B045, KMPB, KCT; user 2026-12-01 'near (3 stations)')
        near = km(meta.lat.values, meta.lon.values) <= 30      # SC: back to <= 30 km from the swarm, 4 stations (user 2026-12-01)
        ser = {}
        for nm, m in (('near', near), ('far', ~near)):
            Y = X[m][:, w]
            with np.errstate(all='ignore'):
                med = np.nanmedian(Y, axis=0)
            med[np.isfinite(Y).mean(0) < 0.5] = np.nan
            ser[nm] = (pd.Series(med, index=t), int(m.sum()))
        out[meth] = (ser, meta, near, nst)
        print(meth, band, 'near:', list(meta.pair[near]))
    return out


CACHE = f'/tmp/claude-39217/-home-seismic-LFE/d78b0ece-5a22-4a69-a8eb-eb2c7e784844/scratchpad/fig_fortuna2014_cache{"" if EP == "2014" else "_" + EP}.pkl'
VER = '#D55E00'; GREY = '#6e6e6e'; SKY = '#56B4E9'; TREMC = '#009E73'; SWC = '#5e3c99'; RAINC = '#0072B2'; FAULTC = '#E69F00'; S16C = '#0072B2'


def tsfmt(a, label, last=False):
    a.set_ylabel(label, labelpad=2)
    a.set_xlim(T1, T2)
    a.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    a.xaxis.set_minor_locator(mdates.MonthLocator())
    a.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    a.yaxis.set_major_locator(MaxNLocator(3))
    if not last:
        plt.setp(a.get_xticklabels(), visible=False)
    for t0, t1 in ([] if '--nomodel' in sys.argv else TREM):     # no tremor shading in --nomodel (user 2026-12-01: tremor is far from the swarm)
        a.axvspan(t0, t1 + pd.Timedelta(days=1), color=TREMC, alpha=0.12, lw=0, zorder=0)
    a.axvline(SW0, color=SWC, ls=(0, (1.5, 1.2)), lw=0.9, zorder=1)
    if Q68 is not None:
        a.axvline(Q68, color=P.RED, ls=(0, (4, 2)), lw=0.8, zorder=1)


def main():
    import pickle, os
    if os.path.exists(CACHE) and '--reload' not in sys.argv:
        D = pickle.load(open(CACHE, 'rb'))
    else:
        D = load(); pickle.dump(D, open(CACHE, 'wb'))
    NOMODEL = '--nomodel' in sys.argv
    if NOMODEL:
        B10 = back10()
        ser, meta, near, _ = B10['IS']
        D['pa'], D['pb'], D['nr'] = list(meta.a), list(meta.b), near
        SI_ = pd.read_csv(f'{R}/data/sci/noise_is/sites.csv').set_index('site'); SI_.loc['KCPC'] = SI_.loc['KCPB']
        D['CL'] = SI_                                                     # coordinates for the short-period pairs on map (a)
    P.style()
    fig = plt.figure(figsize=(P.COL2, 228 * P.MM))
    top = GridSpec(2, 2, width_ratios=[1.0, 1.08], height_ratios=[1.0, 0.62], left=0.065, right=0.99, top=0.985, bottom=0.60, wspace=0.16, hspace=0.30)
    hr = [0.55, 1.35, 0.75, 0.6, 0.6, 1.2, 1.2] if NOMODEL else [0.55, 1.0, 1.0, 0.6, 0.6, 1.25, 1.25]   # --nomodel: GPS east emphasised
    bot = GridSpec(7, 1, height_ratios=hr, left=0.065, right=0.99, top=0.555, bottom=0.035, hspace=0.14)
    am = fig.add_subplot(top[:, 0]); az = fig.add_subplot(top[0, 1]); asec = fig.add_subplot(top[1, 1])
    ax = [fig.add_subplot(bot[i]) for i in range(7)]
    for a in ax[1:]:
        a.sharex(ax[0])
    co = pd.read_csv(f'{R}/data/maps/coast_ne10m_mtj.csv')
    # ---------------- (a) regional map
    am.plot(co.lon, co.lat, '-', color=P.INK, lw=0.5, zorder=2)
    CL, pa, pb, nr = D['CL'], D['pa'], D['pb'], D['nr']
    for i in np.where(nr)[0]:
        am.plot([CL.lon[pa[i]], CL.lon[pb[i]]], [CL.lat[pa[i]], CL.lat[pb[i]]], '-', color=VER, lw=0.25, alpha=0.30, zorder=1)
    T = D['T']; tw = T[(T.t >= MAPWIN[0]) & (T.t <= MAPWIN[1] + pd.Timedelta(days=1))]
    am.scatter(tw.lon, tw.lat, s=0.6, c=TREMC, alpha=0.35, lw=0, zorder=1, rasterized=True)
    O, pred = D['O'], D['pred']; cl = np.cos(np.radians(O.lat.values)); sc_ = 5.0
    if not NOMODEL:
        am.quiver(O.lon, O.lat, pred[:, 0] / cl, pred[:, 1], angles='xy', scale_units='xy', scale=sc_, color=SKY, width=0.0045, headwidth=3.5, zorder=4)
    am.quiver(O.lon, O.lat, O.dE / cl, O.dN, angles='xy', scale_units='xy', scale=sc_, color=P.INK, width=0.0030, headwidth=3.5, zorder=5)
    up = am.scatter(O.lon, O.lat, s=9, c=O.dU, cmap='RdBu_r', vmin=-3, vmax=3, edgecolor=P.INK, lw=0.25, zorder=6)
    a74 = np.radians(74); Lf = 44.0
    am.plot([EPI64[1], EPI64[1] + Lf * np.sin(a74) / (111.195 * np.cos(np.radians(EPI64[0])))], [EPI64[0], EPI64[0] + Lf * np.cos(a74) / 111.195],
            '-', color=FAULTC, lw=2.2, solid_capstyle='round', zorder=3)
    SW = D['SW']; am.scatter(SW.longitude, SW.latitude, s=7, c=SWC, edgecolor='white', lw=0.2, zorder=7)
    if M68 is not None:
        am.plot(M68[1], M68[0], '*', ms=9, color=P.RED, mec=P.INK, mew=0.4, zorder=7)
        am.text(M68[1], M68[0] - 0.09, TXT['qname'], ha='center', va='top', fontsize=6.5, color=P.RED)
    am.annotate(TXT['swname'], xy=(FOR[1], FOR[0]), xytext=TXT['swxy'], fontsize=6.5, color=SWC, ha='left',
                arrowprops=dict(arrowstyle='-', color=SWC, lw=0.5))
    am.text(-122.95, 41.28, TXT['tremmap'], color=TREMC, fontsize=6.5, ha='center')
    am.quiver([-125.25], [41.30], [1 / np.cos(np.radians(41.3))], [0], angles='xy', scale_units='xy', scale=sc_, color=P.INK, width=0.0030, headwidth=3.5)
    am.text(-125.25, 41.35, '1 mm', fontsize=6.5)
    am.set_xlim(-125.35, -122.35); am.set_ylim(39.05, 41.45); am.set_aspect(1 / np.cos(np.radians(40.25)))
    am.set_xlabel('Longitude (°)'); am.set_ylabel('Latitude (°)', labelpad=1)
    am.xaxis.set_major_locator(MaxNLocator(4)); am.yaxis.set_major_locator(MaxNLocator(5))
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    hl = [Line2D([], [], color=P.INK, lw=1, label='GPS, observed'),
          *([] if NOMODEL else [Line2D([], [], color=SKY, lw=1.6, label=f'model: drought ({D["water"]:.0f} mm water)\n+ deep slow slip (Mw {D["mw"]:.1f})')]),
          Line2D([], [], color=FAULTC, lw=2, label='2022 Ferndale M6.4 fault'),
          Line2D([], [], color=VER, lw=0.6, label='station pairs near the swarm')]
    am.legend(handles=hl, loc='lower left', bbox_to_anchor=(0.0, 0.0), fontsize=6, handlelength=1.4, borderpad=0.3)
    cax = am.inset_axes([0.73, 0.06, 0.22, 0.025])
    cb = fig.colorbar(up, cax=cax, orientation='horizontal', ticks=[-3, 0, 3]); cb.ax.tick_params(labelsize=5.5, length=1.5, pad=1)
    cb.set_label('GPS up (mm)', fontsize=6, labelpad=1); cb.outline.set_linewidth(0.4)
    am.set_title(TXT['maptitle'], loc='left', pad=3)
    P.letter(am, 'a', x=-0.01)
    # ---------------- (b) fault map
    X0, X1, Y0, Y1 = -124.62, -123.82, 40.40, 40.72
    BGf, A22, S16, F14, fxy, fbig = D['BGf'], D['A22'], D['S16'], D['F14'], D['fxy'], D['fbig']
    az.plot(co.lon, co.lat, '-', color=P.INK, lw=0.5, zorder=2)
    az.scatter(BGf.longitude, BGf.latitude, s=0.8, c=P.QUIET, lw=0, zorder=1, rasterized=True)
    az.scatter(fxy[fbig, 0], fxy[fbig, 1], s=22, marker='s', c='#fdd49e', lw=0, zorder=1)
    az.scatter(A22.longitude, A22.latitude, s=3, c=FAULTC, lw=0, zorder=3)
    az.scatter(S16.longitude, S16.latitude, s=9, c=S16C, edgecolor='white', lw=0.2, zorder=4)
    az.scatter(F14.longitude, F14.latitude, s=9, c=SWC, edgecolor='white', lw=0.2, zorder=5)
    az.plot(EPI64[1], EPI64[0], '*', ms=8, color=P.RED, mec=P.INK, mew=0.4, zorder=6)
    az.set_xlim(X0, X1); az.set_ylim(Y0, Y1); az.set_aspect(1 / np.cos(np.radians(40.56)))
    az.xaxis.set_major_locator(MaxNLocator(4)); az.yaxis.set_major_locator(MaxNLocator(3)); az.set_ylabel('Latitude (°)', labelpad=1)
    hb = [Line2D([], [], ls='', marker='o', ms=3, color=SWC, label=f'2014 Fortuna swarm ({len(F14)})'),
          Line2D([], [], ls='', marker='o', ms=3, color=S16C, label=f'2015-16 swarm ({len(S16)})'),
          Line2D([], [], ls='', marker='o', ms=2, color=FAULTC, label=f'2022 M6.4 aftershocks, 60 d ({len(A22)})'),
          Line2D([], [], ls='', marker='s', ms=4, color='#fdd49e', label='2022 M6.4 slip ≥ 25 % of peak'),
          Line2D([], [], ls='', marker='*', ms=6, color=P.RED, mec=P.INK, mew=0.4, label='2022 M6.4 epicentre')]
    az.legend(handles=hb, loc='upper left', fontsize=5.8, handlelength=1.0, borderpad=0.2, labelspacing=0.25)
    az.set_title('The swarm lies on the fault that broke in 2022', loc='left', pad=3)
    P.letter(az, 'b', x=-0.01)
    # ---------------- (c) depth section, true scale
    sl2 = D['sl2']
    for q, c_, z, sz in [(BGf[BGf.latitude.between(40.45, 40.65)], P.QUIET, 1, 0.8), (A22[A22.latitude.between(40.45, 40.65)], FAULTC, 2, 3),
                         (S16, S16C, 3, 9), (F14, SWC, 4, 9)]:
        asec.scatter(q.longitude, q.depth, s=sz, c=c_, lw=0, zorder=z, rasterized=(z == 1))
    asec.plot(sl2.index, sl2.values, '--', color=P.INK, lw=0.7, zorder=5)
    asec.text(-124.58, 9.0, 'top of the Gorda slab (slab2)', fontsize=6, color=P.INK, rotation=-6)
    asec.set_xlim(X0, X1); asec.set_ylim(32, 4)
    asec.set_aspect(1 / (111.195 * np.cos(np.radians(40.56))))         # true scale: 1 km depth = 1 km horizontal
    asec.set_xlabel('Longitude (°), events 40.45-40.65° N'); asec.set_ylabel('Depth (km)', labelpad=1)
    asec.xaxis.set_major_locator(MaxNLocator(4)); asec.yaxis.set_major_locator(MaxNLocator(3))
    P.letter(asec, 'c', x=-0.01)
    # ---------------- (d-j) time series
    g = D['g']; rlab = 'Rain\n(mm/day)'
    if NOMODEL:   # rain gauge Scotia (NOAA GHCN-D USC00048045, 40.48 N 124.10 W; 12-27 km from the events) instead of Eureka (user 2026-12-01)
        g = pd.read_csv(f'{R}/data/sci/decline/raw/ghcn_USC00048045.csv', parse_dates=['DATE'])
        g['P'] = pd.to_numeric(g.PRCP, errors='coerce') / 10; g = g[g.DATE.between(T1, T2)]
        rlab = 'Rain, Scotia\n(mm/day)'
    ax[0].bar(g.DATE, g.P, width=1.0, color=RAINC, lw=0); tsfmt(ax[0], rlab)
    if EP == '2016' and not NOMODEL:
        ax[0].text(TREM[0][1] + pd.Timedelta(days=3), ax[0].get_ylim()[1] * 0.95, TXT['sw0'], color=SWC, fontsize=6, ha='left', va='top')
    else:
        ax[0].text(SW0 - pd.Timedelta(days=4), ax[0].get_ylim()[1] * 0.95, TXT['sw0'], color=SWC, fontsize=6, ha='right', va='top')
    if Q68 is not None:
        ax[0].text(Q68 + pd.Timedelta(days=4), ax[0].get_ylim()[1] * 0.95, TXT['q'], color=P.RED, fontsize=6, ha='left', va='top')
    if NOMODEL:
        pass
    elif EP == '2016':      # tremor window contains the swarm start: tremor label before it
        ax[0].text(TREM[0][0] - pd.Timedelta(days=30), ax[0].get_ylim()[1] * 0.95, 'tremor', color=TREMC, fontsize=6, ha='right', va='top')
    else:
        ax[0].text(TREM[0][0] + pd.Timedelta(days=13), ax[0].get_ylim()[1] * 0.95, 'tremor', color=TREMC, fontsize=6, ha='center', va='top')
    gps, gpsK = D['gps'], D['gpsK']
    for k, (col, lab) in enumerate((('e', 'GPS east\n(mm)'), ('u', 'GPS up\n(mm)'))):
        a = ax[1 + k]
        if not NOMODEL:              # regional common motion kept (blue) removed in the --nomodel version (user 2026-12-01)
            a.plot(gpsK['near'].index, gpsK['near'][col], '-', color=SKY, lw=0.6, zorder=2)
            a.plot(gpsK['far'].index, gpsK['far'][col], ':', color=SKY, lw=0.7, zorder=2)
        lwk = 1.5 if (NOMODEL and col == 'e') else 1.0
        a.plot(gps['far'][0].index, gps['far'][0][col], '-', color=GREY, lw=lwk, zorder=3)
        a.plot(gps['near'][0].index, gps['near'][0][col], '-', color=VER, lw=lwk + 0.2, zorder=4)
        a.axhline(0, color=P.INK, lw=0.4, zorder=1); tsfmt(a, lab)
    hg = [Line2D([], [], color=VER, lw=1.1, label=f'{gps["near"][1]} stations ≤ 45 km from {TXT["from"]}'),
          Line2D([], [], color=GREY, lw=1.0, label=f'{gps["far"][1]} stations > 45 km'),
          *([] if NOMODEL else [Line2D([], [], color=SKY, lw=0.7, label='same, regional common motion kept (solid ≤ 45 km, dotted > 45 km)')])]
    ax[1].legend(handles=hg, loc='upper left', ncol=3, fontsize=6, bbox_to_anchor=(0.03, 1.04)); ax[1].set_ylim(*((-1.7, 1.7) if (NOMODEL and EP == '2014') else (-3.0, 3.6) if EP == '2014' else ax[1].get_ylim()))
    if NOMODEL:
        if EP == '2014':
            ax[2].set_ylim(-1.9, 3.0)
    d = D['d']; ax[3].bar(d.index, d.values, width=1.0, color=TREMC, lw=0); tsfmt(ax[3], 'Tremor\n(per day)')
    ax[4].vlines(SW.t, 1.2, SW.mag, color=SWC, lw=0.7); ax[4].plot(SW.t, SW.mag, 'o', ms=1.6, color=SWC); ax[4].set_ylim(1.2 if EP == '2014' else 1.0, 3.5 if EP != '2022' else 6.6)
    tsfmt(ax[4], TXT['swpanel'])
    if NOMODEL:                      # 10-day backward stacks, 1-day step
        for k, (meth, lab, unit) in enumerate((('IS', 'dv/v (%)\npairs, 0.3-0.6 Hz', 'pairs'), ('SC', 'dv/v (%)\nsingle station, 1-3 Hz', 'stations'))):
            ser = B10[meth][0]; a = ax[5 + k]
            a.plot(ser['far'][0].index, ser['far'][0].values, '-', lw=0.9, color=GREY, label=f'{ser["far"][1]} other {unit}')
            nl = f'{ser["near"][1]} {unit} ≤ 30 km from {TXT["from"]}'
            a.plot(ser['near'][0].index, ser['near'][0].values, '-', lw=1.1, color=VER, label=nl)
            a.axhline(0, color=P.INK, lw=0.4); tsfmt(a, lab, last=(k == 1))
            a.legend(loc='upper right', ncol=2, fontsize=6, title=f'{B10[meth][3]}-day backward stack, 1-day step', title_fontsize=6)
            if meth == 'IS' and EP == '2014':
                a.set_ylim(-0.04, 0.038)                                 # tight around the data, room for the legend
    else:
        bt, S = D['bt'], D['S']; w = (bt >= T1) & (bt <= T2)
        ax[5].plot(bt[w], np.nanmedian(S[~nr], axis=0)[w], '-o', ms=1.8, lw=0.9, color=GREY, label=f'{(~nr).sum()} other pairs')
        ax[5].plot(bt[w], np.nanmedian(S[nr], axis=0)[w], '-o', ms=2.0, lw=1.1, color=VER, label=f'{nr.sum()} pairs ≤ 30 km from swarm')
        ax[5].axhline(0, color=P.INK, lw=0.4); tsfmt(ax[5], 'dv/v (%)\npairs, 0.1-0.2 Hz')
        ax[5].legend(loc='upper right', ncol=2, fontsize=6)
        scn, scf = D['scn'], D['scf']
        ax[6].plot(scf.index, scf.values, '-o', ms=1.8, lw=0.9, color=GREY, label=f'{D["nf_sc"]} stations > 30 km')
        ax[6].plot(scn.index, scn.values, '-o', ms=2.0, lw=1.1, color=VER, label=f'{D["nn_sc"]} stations ≤ 30 km from swarm')
        ax[6].axhline(0, color=P.INK, lw=0.4); tsfmt(ax[6], 'dv/v (%)\nsingle station, 1-3 Hz', last=True)
        ax[6].legend(loc='upper right', ncol=2, fontsize=6)
    for a, l in zip(ax, 'defghij'):
        a.yaxis.set_label_coords(-0.045, 0.5)
        a.text(0.004, 0.97, f'({l})', transform=a.transAxes, fontsize=8, fontweight='bold', va='top', ha='left', color=P.INK,
               bbox=dict(fc='white', ec='none', pad=0.5, alpha=0.8), zorder=10)
    P.save(fig, TXT['out'] + ('_nomodel' if NOMODEL else ''))


if __name__ == '__main__':
    main()
