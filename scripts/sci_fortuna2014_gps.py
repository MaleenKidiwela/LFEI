#!/usr/bin/env python
"""(2026-11-30) Part A of plans/fortuna2014_episode_plan.md with the required changes of plans/fortuna2014_episode_review.md:
what moved the GPS network west and up in Dec 2013 - Jan 2014, before the 2014-03-02 Fortuna swarm?

Window (fixed before fitting, from the tremor catalogue, not from GPS): DURING 2013-12-24..2014-01-20 (PNSN tremor weekly peak),
PRE = the 60 days before (2013-10-25..2013-12-23). Offset = mean(DURING) - mean(PRE) per station/component (mm).
Series variants (all 56 'near' stations, data/sci/gnss):
  V1 resid       near_resid.csv.gz (full trajectory model incl. annual+semiannual terms, far-station common mode (CME) removed)
  V2 resid+cme   V1 + CME added back
  V3 cme         the CME alone (one vector, same at all stations)
  V4 noseas      raw NGL tenv3 minus CME, refit offset + velocity + NGL steps only (NO seasonal terms), 2008-01-01..2021-11-30
  V5 noseas+cme  as V4 without removing the CME
Random-window null (per variant): the same offset at every start date t (7-d step) 2009-01-01..2021-09-01 whose [t-66, t+32] does
not touch an M >= 6 regional quake (2010-01-10, 2014-03-10, 2016-12-08) nor the target window. Per-station/component sigma = sd
of the null offsets.
Models fitted to the offset field (weighted least squares; amplitudes free sign):
  T     uniform translation (E, N, U)
  load  surface load anomaly over land (Boussinesq point loads, 0.1 deg cells, 37-43.5 N, coast..119 W, mu 40 GPa, nu 0.25),
        amplitude = water-height change (mm; negative = unloading)
  fault slip on the future Ferndale M6.4 plane extended east past Fortuna (FFM strike 254, dip 84; 44 km from the M6.4
        epicentre along az 74, 15-25 km depth): left-lateral and reverse components
  deep  slip on the plate interface under the tremor (slab2 plane fitted in 40.2-41.2 N, 123.0-122.45 W, 30-45 km): thrust and
        strike-slip components
  each alone and with T. Significance from the null: delta-chi2 of (T + model) vs T on every null window -> p (correlated noise is
  in the null). Detection threshold for 'fault' and 'deep' by synthetic recovery (model added to null windows).
Template test: offsets for every other large tremor episode (28-d count south of 41.5 N >= 90th pct, peaks >= 90 d apart):
  does the Dec 2013 field look like them (pattern correlation vs the null windows' correlation)?
Outputs data/sci/fortuna2014/gps_*.csv, tremor_episodes.csv; figures/fortuna2014_gps_map.png, fortuna2014_gps_timeline.png."""
import glob
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

R = '/home/seismic/LFE'
sys.path.insert(0, f'{R}/scripts')
import sci_gnss as G  # noqa: E402
import sci_dose_response as DR  # noqa: E402

OUT = f'{R}/data/sci/fortuna2014'
os.makedirs(OUT, exist_ok=True)
mj = G.dt2mjd
W_DUR = (mj('2013-12-24'), mj('2014-01-20'))           # inclusive
NPRE = 60
QK = [mj(d) for d in ['2010-01-10', '2014-03-10', '2016-12-08']]
SPAN = (mj('2008-01-01'), mj('2021-11-30'))
FORT = (40.586, -124.086)
EPI64 = (40.525, -124.423)
MU_L, NU_L, RHO_G = 40e9, 0.25, 1000 * 9.81


# ----------------------------------------------------------------------------------------------- series
def series():
    M = pd.read_csv(f'{G.OUT}/station_meta.csv')
    M = M[M.set == 'near'].reset_index(drop=True)
    days = np.arange(SPAN[0], SPAN[1] + 1)
    C = pd.read_csv(f'{G.OUT}/cme.csv.gz').set_index('mjd').reindex(days)
    cme = C[['cme_e', 'cme_n', 'cme_u']].values                       # (nd, 3)
    Rz = pd.read_csv(f'{G.OUT}/near_resid.csv.gz')
    V = {k: np.full((len(days), len(M), 3), np.nan) for k in ['resid', 'resid+cme', 'noseas', 'noseas+cme']}
    for j, s in enumerate(M.sta):
        d = Rz[(Rz.sta == s) & (Rz.mjd >= SPAN[0]) & (Rz.mjd <= SPAN[1])]
        i = (d.mjd.values - SPAN[0]).astype(int)
        V['resid'][i, j] = d[['e', 'n', 'u']].values
        V['resid+cme'][i, j] = d[['e', 'n', 'u']].values + cme[i]
        if not os.path.exists(f'{G.TEN}/{s}.tenv3'):
            continue
        df = G.load_tenv3(s)
        df = df[(df.mjd >= SPAN[0]) & (df.mjd <= SPAN[1])]
        if len(df) < 500:
            continue
        sig = df[['se', 'sn', 'su']].values
        df = df[(sig < 4 * np.nanmedian(sig, axis=0)).all(axis=1)]
        mjd = df.mjd.values.astype(float)
        sm = G.usable_steps(mjd, G.steps_for(s).mjd.values.astype(float))
        Gm, _ = G.design(mjd, sm, seasonal=False)
        i = (df.mjd.values - SPAN[0]).astype(int)
        for k, c in enumerate('enu'):
            y = df[c].values * 1e3
            for name, yy in (('noseas+cme', y), ('noseas', y - cme[i, k])):
                ok = np.isfinite(yy)
                x, r, okf = G.robust_fit(Gm[ok], yy[ok])
                r[~okf] = np.nan
                V[name][i[ok], j, k] = r
    V['cme'] = np.repeat(cme[:, None, :], len(M), axis=1)
    return days, M, V


def offsets(days, Y, t0, t1, npre=NPRE, nmin_d=10, nmin_p=25):
    """mean(Y[t0..t1]) - mean(Y[t0-npre..t0-1]) per station/component; NaN if too few days."""
    a = (days >= t0 - npre) & (days < t0)
    b = (days >= t0) & (days <= t1)
    na, nb = np.isfinite(Y[a]).sum(0), np.isfinite(Y[b]).sum(0)
    with np.errstate(invalid='ignore'):
        o = np.nanmean(Y[b], 0) - np.nanmean(Y[a], 0)
    o[(na < nmin_p) | (nb < nmin_d)] = np.nan
    return o


def null_starts(L):
    T = []
    for t in range(mj('2009-01-01'), mj('2021-09-01'), 7):
        lo, hi = t - NPRE - 6, t + L + 5
        if any(lo <= q <= hi for q in QK) or (hi >= W_DUR[0] - NPRE and lo <= W_DUR[1]):
            continue
        T.append(t)
    return T


# ----------------------------------------------------------------------------------------------- Green's functions
def coast_lon(lat):
    co = pd.read_csv(f'{R}/data/maps/coast_ne10m_mtj.csv')
    b = np.arange(39.0, 41.2, 0.05)
    cl = [co[(co.lat >= x) & (co.lat < x + 0.05)].lon.min() for x in b]
    pts = [(37.0, -122.2), (37.5, -122.5), (38.0, -122.95), (38.5, -123.3)] + \
          [(x + 0.025, v) for x, v in zip(b, cl) if np.isfinite(v)] + [(41.5, -124.08), (42.0, -124.21), (42.5, -124.42), (43.5, -124.35)]
    pts = np.array(sorted(pts))
    return np.interp(lat, pts[:, 0], pts[:, 1])


def green_load(M):
    """(ns, 3) mm displacement for -1 m water (unloading) uniform over land."""
    la, lo = np.meshgrid(np.arange(37.05, 43.5, 0.1), np.arange(-124.95, -119.0, 0.1), indexing='ij')
    la, lo = la.ravel(), lo.ravel()
    land = lo > coast_lon(la)
    la, lo = la[land], lo[land]
    area = (0.1 * 111.195e3) ** 2 * np.cos(np.radians(la))
    F = -1.0 * RHO_G * area                                            # N (unloading 1 m water)
    out = np.zeros((len(M), 3))
    for j, (sla, slo) in enumerate(zip(M.lat.values, M.lon.values)):
        de = (lo - slo) * 111.195e3 * np.cos(np.radians(sla)); dn = (la - sla) * 111.195e3
        r = np.maximum(np.hypot(de, dn), 3e3)
        uz = -F * (1 - NU_L) / (2 * np.pi * MU_L * r)                  # + up for unloading (F < 0)
        ur = F * (1 - 2 * NU_L) / (4 * np.pi * MU_L * r)               # (de, dn) = station -> load: F > 0 pulls toward the load, unloading (F < 0) pushes away (review fix 1)
        out[j, 0] = np.sum(ur * de / r) * 1e3
        out[j, 1] = np.sum(ur * dn / r) * 1e3
        out[j, 2] = np.sum(uz) * 1e3
    return out


def en(lat, lon):
    return G.en_lfe(lat, lon)


def rect_green(M, lat, lon, dep, strike, dip, L, W, rakes):
    e0, n0 = en(lat, lon)
    e, n = en(M.lat.values, M.lon.values)
    P = np.column_stack([e, n, np.zeros(len(e))])
    return [DR.Rect(float(e0), float(n0), dep, strike, dip, rk, L, W, 1.0).disp(P) * 1e3 for rk in rakes]   # mm per 1 m slip


def fault_geom():
    az = 74.0
    L = 44.0
    c_along = L / 2
    la = EPI64[0] + c_along * np.cos(np.radians(az)) / 111.195
    lo = EPI64[1] + c_along * np.sin(np.radians(az)) / (111.195 * np.cos(np.radians(EPI64[0])))
    W = 10.0 / np.sin(np.radians(84))
    return dict(lat=la, lon=lo, dep=20.0, strike=254.0, dip=84.0, L=L, W=W)


def deep_geom(clat, clon, cdep=None):
    """Plate-interface plane from ALL slab2 nodes in the tremor box (review fix 2), patch centred on the tremor centroid (clat, clon);
    depth = slab2 plane depth there, or cdep (tremor depth) if given (plane shifted)."""
    S = pd.read_csv(f'{R}/data/slab/cas_slab2_dep_02.24.18.xyz', header=None, names=['lon', 'lat', 'dep']).dropna()
    S['lon'] = np.where(S.lon > 180, S.lon - 360, S.lon)
    S['z'] = -S.dep
    s = S[S.lat.between(40.2, 41.2) & S.lon.between(-123.0, -122.45)]
    e, n = en(s.lat.values, s.lon.values)
    A = np.column_stack([np.ones(len(e)), e, n])
    c, *_ = np.linalg.lstsq(A, s.z.values, rcond=None)
    gdir = np.degrees(np.arctan2(c[1], c[2]))                          # azimuth of steepest descent (dip direction)
    dip = np.degrees(np.arctan(np.hypot(c[1], c[2])))
    strike = (gdir - 90) % 360
    lat, lon = clat, clon
    z = c[0] + c[1] * en(lat, lon)[0] + c[2] * en(lat, lon)[1] if cdep is None else cdep
    W = 15.0 / np.sin(np.radians(dip))
    return dict(lat=lat, lon=lon, dep=float(z), strike=float(strike), dip=float(dip), L=111.0, W=float(W), n=len(s))


def mw_slip(slip_m, L, W):
    return (np.log10(abs(slip_m) * L * W * 1e6 * DR.MU) - 9.1) / 1.5 if slip_m != 0 else -np.inf


# ----------------------------------------------------------------------------------------------- fitting
def design_cols(ns, B):
    cols = {'T': [np.kron(np.ones(ns), np.eye(3)[k]) for k in range(3)]}   # order: sta-major, comp-minor
    for k, g in B.items():
        cols[k] = [gg.ravel() for gg in g]
    return cols


def wls(y, s, cols):
    ok = np.isfinite(y) & np.isfinite(s) & (s > 0)
    A = np.column_stack(cols)[ok] / s[ok, None]
    b = y[ok] / s[ok]
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    return x, float(np.sum((b - A @ x) ** 2)), int(ok.sum())


MODELS = {'T': ['T'], 'load': ['load'], 'fault': ['fault'], 'deep': ['deep'], 'deepT': ['deepT'],
          'T+load': ['T', 'load'], 'T+fault': ['T', 'fault'], 'T+deep': ['T', 'deep'], 'T+deepT': ['T', 'deepT']}


def fit_all(y, s, cols):
    out = {}
    chi0 = float(np.nansum((y / s) ** 2))
    for m, parts in MODELS.items():
        cc = sum((cols[p] for p in parts), [])
        x, chi, n = wls(y, s, cc)
        out[m] = (x, chi, n)
    out['none'] = (np.array([]), chi0, int(np.isfinite(y).sum()))
    return out


# ----------------------------------------------------------------------------------------------- tremor / LFE
def tremor_daily():
    fs = sorted(glob.glob(f'{OUT}/tremor/*.csv'))
    T = pd.concat([pd.read_csv(f, skipinitialspace=True) for f in fs], ignore_index=True)
    T.columns = [c.strip() for c in T.columns]
    T['t'] = pd.to_datetime(T.starttime.astype(str).str.strip())
    T = T[(T.lat < 41.5) & (T.lon > -124.0)]
    d = T.groupby(T.t.dt.floor('D')).size()
    d = d.reindex(pd.date_range(T.t.min().floor('D'), T.t.max().floor('D')), fill_value=0)
    return T, d


def tremor_episodes(d):
    r = d.rolling(28).sum()                                            # count in the 28 d ending that day
    thr = r.quantile(0.90)
    peaks = []
    for t, v in r.sort_values(ascending=False).items():
        if v < thr:
            break
        if all(abs((t - p).days) >= 90 for p, _ in peaks):
            peaks.append((t, v))
    E = pd.DataFrame(peaks, columns=['end', 'count28'])
    E['start'] = E.end - pd.Timedelta(days=27)
    return E.sort_values('end').reset_index(drop=True), float(thr)


def main():
    days, M, V = series()
    ns = len(M)
    T, d = tremor_daily()
    tw = T[(T.t >= '2013-12-24') & (T.t < '2014-01-21')]
    clat, clon, cdep = float(tw.lat.median()), float(tw.lon.median()), float(tw.depth.median())
    Fg = fault_geom(); Dg = deep_geom(clat, clon); DgT = deep_geom(clat, clon, cdep)
    GEO = {'fault': Fg, 'deep': Dg, 'deepT': DgT}
    B = {'load': [green_load(M)],
         'fault': rect_green(M, Fg['lat'], Fg['lon'], Fg['dep'], Fg['strike'], Fg['dip'], Fg['L'], Fg['W'], [0.0, 90.0]),
         'deep': rect_green(M, Dg['lat'], Dg['lon'], Dg['dep'], Dg['strike'], Dg['dip'], Dg['L'], Dg['W'], [90.0, 0.0]),
         'deepT': rect_green(M, DgT['lat'], DgT['lon'], DgT['dep'], DgT['strike'], DgT['dip'], DgT['L'], DgT['W'], [90.0, 0.0])}
    cols = design_cols(ns, B)
    L = W_DUR[1] - W_DUR[0]
    NSa = null_starts(L)
    NSs = [t for t in NSa if min(abs((t - W_DUR[0]) % 365.25), 365.25 - abs((t - W_DUR[0]) % 365.25)) <= 21]   # same season (review fix 3)
    print('stations', ns, '| null windows all-season', len(NSa), 'same-season', len(NSs), f'| tremor centroid {clat:.2f} N {clon:.2f} E {cdep:.0f} km ({len(tw)} events)')
    for nm, g in GEO.items():
        print('  ', nm, {k: round(v, 2) if isinstance(v, float) else v for k, v in g.items()})
    off_rows, fit_rows, det_rows = [], [], []
    rng = np.random.default_rng(0)
    for var, Y in V.items():
        o = offsets(days, Y, *W_DUR)
        NS = NSs if var.startswith('noseas') else NSa                    # noseas: the seasonal cycle must not enter sigma/null
        Nl = np.array([offsets(days, Y, t, t + L) for t in NS])          # (nnull, ns, 3)
        Nls = np.array([offsets(days, Y, t, t + L) for t in NSs])
        sd = np.nanstd(Nl, axis=0)
        for j, s in enumerate(M.sta):
            off_rows.append(dict(variant=var, sta=s, lat=M.lat[j], lon=M.lon[j],
                                 dist_fortuna=float(np.hypot(*(np.array(en(M.lat[j], M.lon[j])) - np.array(en(*FORT))))),
                                 dE=o[j, 0], dN=o[j, 1], dU=o[j, 2], sdE=sd[j, 0], sdN=sd[j, 1], sdU=sd[j, 2],
                                 pctE=100 * np.nanmean(Nl[:, j, 0] <= o[j, 0]), pctU=100 * np.nanmean(Nl[:, j, 2] >= o[j, 2])))
        if var == 'cme':
            print(f'{var}: offset E {o[0, 0]:+.2f} N {o[0, 1]:+.2f} U {o[0, 2]:+.2f} mm | null sd {sd[0].round(2)}')
            continue
        y, s = o.ravel(), sd.ravel()
        F = fit_all(y, s, cols)
        NF = [fit_all(n.ravel(), s, cols) for n in Nl]
        netE, netU = np.nanmedian(o[:, 0]), np.nanmedian(o[:, 2])
        nnE, nnU = np.nanmedian(Nl[:, :, 0], axis=1), np.nanmedian(Nl[:, :, 2], axis=1)
        ssE, ssU = np.nanmedian(Nls[:, :, 0], axis=1), np.nanmedian(Nls[:, :, 2], axis=1)
        print(f'== {var} (null: {"same-season" if NS is NSs else "all-season"}, {len(NS)} overlapping windows): network median '
              f'E {netE:+.2f} mm ({int(np.sum(nnE <= netE))} of {len(nnE)} null windows as westward; same-season {int(np.sum(ssE <= netE))} of {len(ssE)}), '
              f'U {netU:+.2f} mm ({int(np.sum(nnU >= netU))} of {len(nnU)} as high; same-season {int(np.sum(ssU >= netU))} of {len(ssU)}, '
              f'same-season median U {np.nanmedian(ssU):+.2f}); stations west {np.nansum(o[:, 0] < 0)}/{np.isfinite(o[:, 0]).sum()}, up {np.nansum(o[:, 2] > 0)}')
        for m in MODELS:
            x, chi, n = F[m]
            base = 'T' if m.startswith('T+') else 'none'
            dchi = F[base][1] - chi
            nd = np.array([nf[base][1] - nf[m][1] for nf in NF])
            row = dict(variant=var, null='same-season' if NS is NSs else 'all-season', model=m, chi2=chi, n=n, dchi2_vs=base, dchi2=dchi,
                       p_null=float(np.mean(nd >= dchi)),
                       dchi2_null_p95=float(np.percentile(nd, 95)), params=';'.join(f'{v:.4g}' for v in x))
            k = m.split('+')[-1]
            if k == 'fault':
                sl = float(np.hypot(*x[-2:])); row.update(slip_m=sl, Mw=mw_slip(sl, Fg['L'], Fg['W']), ll_mm=1e3 * x[-2], rev_mm=1e3 * x[-1])
            if k in ('deep', 'deepT'):
                sl = float(np.hypot(*x[-2:])); row.update(slip_m=sl, Mw=mw_slip(sl, GEO[k]['L'], GEO[k]['W']), thrust_mm=1e3 * x[-2], ss_mm=1e3 * x[-1])
            if k == 'load':
                row.update(water_mm=-x[-1] * 1e3)                       # basis = -1 m water -> water change = -x m; negative = unloading
            fit_rows.append(row)
            print(f'   {m:8s} chi2 {chi:8.1f} (n {n}) dchi2 vs {base} {dchi:7.1f}  p_null {row["p_null"]:.3f}  '
                  + ' '.join(f'{kk} {row[kk]:.3g}' for kk in ('Mw', 'water_mm', 'll_mm', 'rev_mm', 'thrust_mm', 'ss_mm') if kk in row))
        if var in ('resid', 'resid+cme'):                                # synthetic recovery thresholds
            for k, rk in (('fault', 0), ('deep', 0), ('deepT', 0)):
                geo = GEO[k]
                for base, m in (('T', 'T+' + k), ('none', k)):                 # with and without translation (review fix 5)
                    nd = np.array([nf[base][1] - nf[m][1] for nf in NF]); thr = np.percentile(nd, 95)
                    cb = cols['T'] if base == 'T' else []
                    for mw in np.arange(4.8, 6.81, 0.2):
                        slip_m = 10 ** (1.5 * mw + 9.1) / (DR.MU * geo['L'] * geo['W'] * 1e6)
                        hit = []
                        for n in Nl[rng.permutation(len(Nl))[:150]]:
                            yy = (n + slip_m * B[k][rk]).ravel()
                            f1 = wls(yy, s, cb)[1] if cb else float(np.nansum((yy / s) ** 2))
                            f2 = wls(yy, s, cb + cols[k])[1]
                            hit.append(f1 - f2 > thr)
                        det_rows.append(dict(variant=var, model=m, Mw=round(mw, 1), slip_mm=1e3 * slip_m, p_detect=float(np.mean(hit))))
                    dd_ = pd.DataFrame([r for r in det_rows if r['variant'] == var and r['model'] == m])
                    ok = dd_[dd_.p_detect >= 0.9]
                    print(f'   detection threshold {m} ({var}): Mw {ok.Mw.min() if len(ok) else "> 6.8"} (90 % detected at the null 95th pct; '
                          f'{dd_.set_index("Mw").p_detect.round(2).to_dict()})')
    pd.DataFrame(off_rows).to_csv(f'{OUT}/gps_offsets.csv', index=False)
    pd.DataFrame(fit_rows).to_csv(f'{OUT}/gps_model_fits.csv', index=False)
    pd.DataFrame(det_rows).to_csv(f'{OUT}/gps_detection.csv', index=False)

    # ---- tremor episodes as templates (V1 resid and V2 resid+cme)
    Ep, thr = tremor_episodes(d[(d.index >= '2009-09-01') & (d.index <= '2021-09-30')])
    Ep['target'] = (Ep.start <= pd.Timestamp('2014-01-20')) & (Ep.end >= pd.Timestamp('2013-12-24'))
    rows = []
    for var in ('resid', 'resid+cme', 'noseas'):
        Y = V[var]
        Ofs = []
        for e in Ep.itertuples():
            t0 = mj(e.start)
            o = offsets(days, Y, t0, t0 + 27) if not any(t0 - NPRE - 6 <= q <= t0 + 33 for q in QK) else np.full((ns, 3), np.nan)
            Ofs.append(o)
            rows.append(dict(variant=var, start=e.start.date(), end=e.end.date(), count28=e.count28, target=e.target,
                             netE=np.nanmedian(o[:, 0]), netN=np.nanmedian(o[:, 1]), netU=np.nanmedian(o[:, 2]),
                             n_west=int(np.nansum(o[:, 0] < 0)), n_up=int(np.nansum(o[:, 2] > 0)), n=int(np.isfinite(o[:, 0]).sum())))
        Ofs = np.array(Ofs)
        tg = np.where(Ep.target.values)[0]
        if len(tg):
            others = np.delete(np.arange(len(Ep)), tg)
            tmpl = np.nanmedian(Ofs[others], axis=0)
            def corr(a, b):                                           # pattern only: per-component network median removed (review fix 4)
                a = (a - np.nanmedian(a, axis=0))[:, :2].ravel(); b = (b - np.nanmedian(b, axis=0))[:, :2].ravel()
                f = np.isfinite(a) & np.isfinite(b)
                return np.corrcoef(a[f], b[f])[0, 1] if f.sum() > 10 else np.nan
            ct = corr(Ofs[tg[0]], tmpl)
            cn = np.array([corr(offsets(days, Y, t, t + 27), tmpl) for t in null_starts(27)])
            print(f'template ({var}): network-median vectors: target E {np.nanmedian(Ofs[tg[0]][:, 0]):+.2f} U {np.nanmedian(Ofs[tg[0]][:, 2]):+.2f}; '
                  f'other episodes (median of their medians) E {np.nanmedian(np.nanmedian(Ofs[others][:, :, 0], axis=1)):+.2f} '
                  f'U {np.nanmedian(np.nanmedian(Ofs[others][:, :, 2], axis=1)):+.2f} mm')
            print(f'template ({var}, horizontal pattern): corr(Dec 2013, median of {len(others)} other episodes) {ct:+.2f}; '
                  f'null windows: median {np.nanmedian(cn):+.2f}, {100 * np.nanmean(cn >= ct):.1f} % >= target')
            rows.append(dict(variant=var, start='TEMPLATE_TEST', corr_target=ct, corr_null_median=np.nanmedian(cn),
                             pct_null_ge=100 * np.nanmean(cn >= ct)))
    TE = pd.DataFrame(rows)
    TE.to_csv(f'{OUT}/gps_tremor_template.csv', index=False)
    Ep.to_csv(f'{OUT}/tremor_episodes.csv', index=False)
    print(f'tremor episodes (28-d count >= {thr:.0f}, south of 41.5 N, east of 124 W):')
    print(TE[(TE.start != 'TEMPLATE_TEST') & (TE.variant == 'resid')].round(2).to_string(index=False))
    figures(days, M, V, B, Fg, Dg, d, T)


def figures(days, M, V, B, Fg, Dg, d, T):
    O = pd.read_csv(f'{OUT}/gps_offsets.csv')
    Fi = pd.read_csv(f'{OUT}/gps_model_fits.csv')
    co = pd.read_csv(f'{R}/data/maps/coast_ne10m_mtj.csv')
    fig, axs = plt.subplots(1, 2, figsize=(15, 8.5))
    for ax, var in zip(axs, ('resid', 'resid+cme')):
        o = O[O.variant == var].reset_index(drop=True)
        ax.plot(co.lon, co.lat, 'k-', lw=0.7)
        cl = np.cos(np.radians(o.lat.values))                          # x axis in deg lon: east component / cos(lat) (review fix 6)
        ax.quiver(o.lon, o.lat, o.dE / cl, o.dN, angles='xy', scale_units='xy', scale=8, color='k', width=0.003, label='observed horizontal')
        up = o.dU.values
        ax.scatter(o.lon, o.lat, s=40, c=up, cmap='RdBu_r', vmin=-4, vmax=4, edgecolor='k', lw=0.3, zorder=3)
        for k, col in (('T+deep', '#d95f02'), ('T+load', '#1b9e77')):
            r = Fi[(Fi.variant == var) & (Fi.model == k)].iloc[0]
            x = np.array([float(v) for v in r.params.split(';')])
            pred = x[0] * np.array([1, 0, 0]) + x[1] * np.array([0, 1, 0]) + x[2] * np.array([0, 0, 1])
            part = sum(x[3 + i] * B[k[2:]][i] for i in range(len(B[k[2:]])))
            P = pred[None, :] + part
            ax.quiver(o.lon, o.lat, P[:, 0] / cl, P[:, 1], angles='xy', scale_units='xy', scale=8, color=col, width=0.002, alpha=0.8, label=f'model {k}')
        ax.add_patch(plt.Rectangle((-123.0, 40.2), 0.55, 1.0, fill=False, ec='#d95f02', ls='--'))
        ax.text(-122.98, 41.22, 'tremor (deep slip) patch', color='#d95f02', fontsize=8)
        a = np.radians(74); L = Fg['L']
        lo0, la0 = EPI64[1], EPI64[0]
        ax.plot([lo0, lo0 + L * np.sin(a) / (111.195 * np.cos(np.radians(la0)))], [la0, la0 + L * np.cos(a) / 111.195], '-', color='#7570b3', lw=3, label='Ferndale fault (extended)')
        ax.plot(FORT[1], FORT[0], 's', mfc='none', mec='#6a3d9a', ms=12, mew=1.5)
        ax.quiver([-124.3], [39.3], [1 / np.cos(np.radians(39.3))], [0], angles='xy', scale_units='xy', scale=8, color='k', width=0.003); ax.text(-124.3, 39.36, '1 mm', fontsize=8)
        ax.set_xlim(-124.7, -122.3); ax.set_ylim(39.0, 41.4); ax.set_aspect(1 / np.cos(np.radians(40.3))); ax.grid(alpha=.3)
        ax.set_title(f'GPS offset 24 Dec 2013-20 Jan 2014 vs 60 d before ({var}); colour = up (mm)', fontsize=9, loc='left')
        ax.legend(fontsize=7, loc='lower left')
    fig.tight_layout(); fig.savefig(f'{R}/figures/fortuna2014_gps_map.png', dpi=130)

    # timeline
    t1, t2 = mj('2013-07-01'), mj('2014-10-01')
    w = (days >= t1) & (days <= t2); tt = G.mjd2dt(days[w])
    dist = np.array([np.hypot(*(np.array(en(a, b)) - np.array(en(*FORT)))) for a, b in zip(M.lat, M.lon)])
    fig, ax = plt.subplots(5, 1, figsize=(11, 11), sharex=True, gridspec_kw=dict(height_ratios=[1.2, 1.2, 1, 1, 1]))
    for k, comp, lab in ((0, 0, 'east'), (1, 2, 'up')):
        for var, col in (('resid', 'k'), ('resid+cme', '#1f78b4')):
            Y = V[var][w][:, :, comp]
            for sel, ls, nm in ((dist <= 45, '-', '<= 45 km'), (dist > 45, ':', '> 45 km')):
                m = pd.Series(np.nanmedian(Y[:, sel], axis=1), index=tt).rolling(15, center=True, min_periods=8).mean()
                ax[k].plot(m.index, m.values, ls, color=col, lw=1.3 if ls == '-' else 1.0, label=f'{var}, stations {nm} from Fortuna')
        ax[k].set_ylabel(f'GPS {lab} (mm)\nnetwork median, 15-d'); ax[k].axhline(0, color='k', lw=.4); ax[k].legend(fontsize=7, ncol=2, loc='upper left')
    dd = d[(d.index >= tt[0]) & (d.index <= tt[-1])]
    ax[2].bar(dd.index, dd.values, width=1, color='#d95f02'); ax[2].set_ylabel('tremor per day\n(< 41.5 N, PNSN)')
    lfe = pd.read_csv(G.CAT, usecols=['%year', 'month', 'day'])
    lfe = pd.to_datetime(lfe.rename(columns={'%year': 'year'})).value_counts().sort_index()
    lfe = lfe[(lfe.index >= tt[0]) & (lfe.index <= tt[-1])]
    ax[3].bar(lfe.index, lfe.values, width=1, color='#666'); ax[3].set_ylabel('LFEs per day\n(Shelly, 40.06 N)')
    C = pd.concat([pd.read_csv(f, usecols=['time', 'latitude', 'longitude', 'depth', 'mag', 'id']) for f in glob.glob(f'{R}/data/faults/cat_ext/comcat_*.csv')]).drop_duplicates('id')
    C['t'] = pd.to_datetime(C.time.str[:19])
    kx = 111.195 * np.cos(np.radians(40.6))
    C = C[(np.hypot((C.longitude - FORT[1]) * kx, (C.latitude - FORT[0]) * 111.195) <= 5) & C.depth.between(12, 26) & (C.t >= tt[0]) & (C.t <= tt[-1])]
    ax[4].vlines(C.t, 1, C.mag, color='#6a3d9a'); ax[4].set_ylim(1, 3.5); ax[4].set_ylabel('Fortuna swarm\nmagnitude')
    for a in ax:
        a.axvspan(pd.Timestamp('2013-12-24'), pd.Timestamp('2014-01-20'), color='#d95f02', alpha=0.08)
        a.axvline(pd.Timestamp('2014-03-02'), color='#6a3d9a', ls=':'); a.axvline(pd.Timestamp('2014-03-10'), color='r', ls='--'); a.grid(alpha=.3)
    ax[0].set_title('Dec 2013-Jan 2014: GPS, tremor, LFEs and the Fortuna swarm (shaded = tremor window used for the GPS offsets; '
                    'dotted = swarm start; dashed = M6.8)', fontsize=9, loc='left')
    fig.tight_layout(); fig.savefig(f'{R}/figures/fortuna2014_gps_timeline.png', dpi=130)
    print('figures written')


if __name__ == '__main__':
    main()
