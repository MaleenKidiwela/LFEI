#!/usr/bin/env python3
"""Repeater search extended WEST along the Mendocino fault (to 127.3W) and NORTH (to 41.3N, 2014 M6.8).
Plan: scratchpad plan_west_extension.md + Fable plan review (2026-11-29, GO-with-changes).

Inputs : data/sci/repeaters_west/ncedc_events.txt (NCEDC, M>=1.5, 2008-01..2026-11-29; A = 39.9-41.3N x 127.3-124.9W,
         B = 40.8-41.3N x 124.9-123.2W; overlap with the old box 124.9-125.2W and 40.8N strip),
         data/sci/repeaters_west/wf/{evid}.mseed (origin -10 .. +150 s, 56 stations; scripts/sci_dvv_deep_shallow_repdl.py
         REP_POST=150), old catalog data/sci/repeaters_2008_2026/{clusters.csv, pairs_cc.parquet, ncedc_events.txt, tt3d.npz}.
Reuses scripts/sci_repeaters_2008_2026.py (loader, filters, CC) with REP2_OUT = data/sci/repeaters_west and NS = 16000.
Stages:
 load      as the 2008-2026 loader (100 Hz grid from origin - 10 s), 160 s long.
 tt        1-D layered model (Gil7: NCSN north coast) first-arrival P and S (direct and head waves incl. Pn) for every
           event x station -> tt1d.npz; check vs the Furlong 3-D times for the overlap events (both catalogs).
 snr       S-window S - max(1, 0.02 r) .. S + max(4, 0.04 r) RMS / median 1-s pre-P noise RMS (1-12 Hz).
 pairs     candidates: catalog horizontal <= 10 km (<= 15 km if either event is west of 126W); depth <= 5 km unless either
           event is west of 125.2W (depth ignored there); |dM| <= 0.5. Plus NULL pairs: 15-40 km apart, |dM| <= 0.5, both
           west of 124.9W (cannot be repeaters). Per station: long-window CC 1-12 Hz (as before) and 1-6 Hz, P-window
           (P - 0.5 .. P + 3) and S-window lags with parabolic sub-sample refinement -> dSP = lagS - lagP, S-window
           amplitude ratio (true units). -> pairs_cc.parquet
 cluster   eligible station: base station, same band, SNR >= 5 both; co-located sites once. Variants (thr 0.90 / 0.95):
             fixed_{90,95}: old rule (votes >= 2 and >= 50 % of eligible), 1-12 Hz;
             west_{90,95} : fixed rule AND, if either event is west of 125.2W: >= 4 eligible sites, >= 3 votes, sp_ok;
                            all pairs: median S amplitude ratio within x3.
             sp_ok: >= 2 voting stations with |dSP| <= 0.03 s and std(dSP) over voting stations <= 0.05 s.
             sim16_90 : passes only at 1-6 Hz (similar, NOT a repeater; reported, not clustered).
           connected components -> clusters.csv (index = catalog order).
 validate  (a) null pairs: per-station CC >= 0.90/0.95 rate by station distance (0-100/100-150/150-200/200-250/>250 km)
               and pair-level false-link rate per variant; same restricted to null pairs inside the first 60 d of the
               2014 M6.8, 2016 M6.6 and 2024 M7.0 sequences;
           (b) overlap events (in both catalogs, 124.9-125.2W): old fixed_90 links vs new west_90 links using only stations
               > 100 km from the event: recovery and new links;
           (c) fraction of west_90 links with the later event within 30 d after an M >= 5.5;
           (d) 3-D vs 1-D times on overlap events.  -> validate.json + printed tables
 merge     union of old fixed_90 families and new west_90 families through shared EventIDs only -> clusters_merged.csv
           (EventID, Time, Latitude, Longitude, depth, Magnitude, fam, source, west_link, sp_all, life_yr).
Usage: python -I scripts/sci_repeaters_west.py {load,tt,snr,pcheck,pairs,cluster,validate,merge,all} [--procs 8]
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

os.environ.setdefault('OMP_NUM_THREADS', '1')
ROOT = '/home/seismic/LFE'
W = f'{ROOT}/data/sci/repeaters_west'
OLD = f'{ROOT}/data/sci/repeaters_2008_2026'
os.environ['REP2_OUT'] = W
sys.path.insert(0, f'{ROOT}/scripts')
import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402
from scipy.spatial import cKDTree                                    # noqa: E402
import sci_repeaters_2008_2026 as R                                  # noqa: E402

R.NS = 16000
NS, SR, PRE = R.NS, R.SR, R.PRE
LON_W, LON_FAR = -125.2, -126.0
# Gil7 (NCSN north coast): layer tops (km), Vp, Vs
GIL7 = np.array([[0, 3.2, 1.5], [1, 4.5, 2.4], [3, 4.8, 2.78], [4, 5.51, 3.18], [5, 6.21, 3.40], [17, 6.89, 3.98],
                 [25, 7.83, 4.52]])
MAINS = {'2008 M5.9': '2008-11-28T13:42:18', '2010 M6.5': '2010-01-10T00:27:39', '2010 M5.9': '2010-02-04T20:20:21',
         '2014 M6.8': '2014-03-10T05:18:13', '2015 M5.7': '2015-01-28T21:08:53', '2016-09 M5.6': '2016-09-03T03:27:57',
         '2016-12 M6.6': '2016-12-08T14:49:45', '2017 M5.7': '2017-09-22T19:50:15', '2018 M5.8': '2018-01-25T16:39:43',
         '2019 M5.6': '2019-06-23T03:53:02', '2020 M5.8': '2020-03-09T02:59:08', '2021 M6.2': '2021-12-20T20:10:20',
         '2022 M6.4': '2022-12-20T10:34:24', '2023 M5.6': '2023-05-21T18:44:01', '2024 M7.0': '2024-12-05T18:44:21'}
BIG3 = ['2014 M6.8', '2016-12 M6.6', '2024 M7.0']
_G = {}


# ------------------------------------------------------------------------------------------------------ 1-D times
def layered_tt(model, zs, x):
    """first-arrival time (s) at surface distance x (km, array) for a source at depth zs in a flat layered model
    (rows: top, v). Direct wave by ray-parameter sweep, head waves along every interface below the source."""
    tops, v = model[:, 0], model[:, 1]
    bots = np.r_[tops[1:], 1e9]
    h = np.clip(np.minimum(bots, zs) - tops, 0, None)              # thickness of each layer above the source
    k = h > 0
    hh, vv = h[k], v[k]
    if zs <= 0 or not len(hh):
        hh, vv = np.array([1e-3]), v[:1]
    vmax = vv.max()
    th = np.linspace(0, np.pi / 2, 20001)[:-1]
    p = np.sin(th) / vmax
    q = np.sqrt(1 - (p[:, None] * vv[None]) ** 2)
    X = (hh[None] * p[:, None] * vv[None] / q).sum(1)
    T = (hh[None] / (vv[None] * q)).sum(1)
    t = np.interp(x, X, T, right=np.inf)
    beyond = x > X[-1]                                             # direct wave beyond the sweep: grazing ray
    t = np.where(beyond, T[-1] + (x - X[-1]) / vmax, t)
    for n in range(1, len(tops)):                                  # head wave along the top of layer n (below source)
        zn, vn = tops[n], v[n]
        if zn < zs or vn <= v[:n].max():
            continue
        up = np.clip(np.minimum(bots[:n], zn) - tops[:n], 0, None)                      # surface -> zn
        dn = np.clip(np.minimum(bots[:n], zn) - np.maximum(tops[:n], zs), 0, None)      # source -> zn
        eta = np.sqrt(1 / v[:n] ** 2 - 1 / vn ** 2)
        tan = v[:n] / vn / np.sqrt(1 - (v[:n] / vn) ** 2)
        xc = ((up + dn) * tan).sum()
        th_ = x / vn + ((up + dn) * eta).sum()
        t = np.where(x >= xc, np.minimum(t, th_), t)
    return t


def tt_table(col):
    xs, zs = np.arange(0, 450.5, 0.5), np.arange(0, 45.25, 0.25)
    T = np.array([layered_tt(GIL7[:, [0, col]], z, xs) for z in zs])
    return xs, zs, T


def stage_tt(a):
    from scipy.interpolate import RegularGridInterpolator
    c = R.catalog()
    F = R.stations()
    out = {}
    for ph, col in (('p', 1), ('s', 2)):
        xs, zs, T = tt_table(col)
        f = RegularGridInterpolator((zs, xs), T)
        M = np.full((len(c), len(F)), np.nan, np.float32)
        for k, r in enumerate(F.itertuples()):
            x = np.hypot((c.Latitude.values - r.lat) * 111.195, (c.Longitude.values - r.lon) * 111.195 * np.cos(np.radians(40.3)))
            M[:, k] = f(np.c_[np.clip(c.depth.values, 0, 45), np.clip(x, 0, 450)])
        out['t' + ph] = M
    np.savez(f'{W}/tt1d.npz', evid=c.EventID.values, sta=F.station.values, tp=out['tp'], ts=out['ts'], model=GIL7)
    # check vs the Furlong 3-D times for overlap events
    T3 = np.load(f'{OLD}/tt3d.npz', allow_pickle=True)          # our own file (object 'frame' field)
    pos = {e: k for k, e in enumerate(T3['evid'])}
    ii = [k for k, e in enumerate(c.EventID.values) if e in pos]
    jj = [pos[e] for e in c.EventID.values[ii]]
    s3 = list(T3['sta'])
    cols = [s3.index(s) for s in F.station]
    rows = []
    for ph in ('p', 's'):
        d = out['t' + ph][ii] - T3['t' + ph][jj][:, cols]
        dist = np.array([[np.hypot((c.Latitude.values[k] - r.lat) * 111.195, (c.Longitude.values[k] - r.lon) * 111.195 * 0.763)
                          for r in F.itertuples()] for k in ii])
        for lo, hi in ((0, 50), (50, 100), (100, 150), (150, 200), (200, 300)):
            m = (dist >= lo) & (dist < hi) & np.isfinite(d)
            if m.sum():
                rows.append(dict(phase=ph, dist=f'{lo}-{hi}', n=int(m.sum()), median=float(np.median(d[m])),
                                 p05=float(np.percentile(d[m], 5)), p95=float(np.percentile(d[m], 95))))
    Q = pd.DataFrame(rows)
    Q.to_csv(f'{W}/tt_1d_minus_3d.csv', index=False)
    print(f'{len(ii)} overlap events; 1-D minus 3-D (s):\n' + Q.round(2).to_string(index=False), flush=True)


def times(c, s):
    """(P, S) s after window start from the 1-D model, homogeneous legacy (unused here), hypocentral r."""
    r = R.hyp_dist(c, *R.sta_xy()[s])
    T = np.load(f'{W}/tt1d.npz', allow_pickle=True)
    assert np.array_equal(T['evid'], c.EventID.values), 'tt1d.npz event order differs from catalog'
    k = list(T['sta']).index(s)
    return PRE + T['tp'][:, k].astype(float), PRE + T['ts'][:, k].astype(float), PRE + r / R.VP, PRE + r / R.VS, r



# ----------------------------------------------------------------------------------------------------------- snr
def stage_snr(a):
    c = R.catalog()
    M = R.check_align(c)
    SNR = np.full((len(c), len(M['sta'])), np.nan, np.float32)
    for j, s in enumerate(M['sta']):
        Y = R.load_station(s)
        P, S, _, _, r = times(c, s)
        for k in np.where(M['band'][:, j] != '')[0]:
            if not (np.isfinite(P[k]) and np.isfinite(S[k])):
                continue
            s0, s1 = int((S[k] - max(1.0, 0.02 * r[k])) * SR), int((S[k] + max(6.0, 0.04 * r[k])) * SR)
            n0, n1 = int(0.5 * SR), int((P[k] - max(1.5, 0.03 * r[k])) * SR)
            if s1 > NS or n1 - n0 < 200:
                continue
            x = Y[k]
            okc = np.isfinite(x[:, s0:s1]).all(axis=1)
            if not okc.any():
                continue
            nz = x[okc, n0:n1]
            subs = [np.sqrt(np.nanmean(nz[:, m:m + 100] ** 2)) for m in range(0, nz.shape[1] - 99, 50)
                    if np.isfinite(nz[:, m:m + 100]).all()]
            if len(subs) < 3:
                continue
            SNR[k, j] = np.sqrt(np.mean(x[okc, s0:s1] ** 2)) / max(np.median(subs), 1e-20)
        print('snr', s, f'median {np.nanmedian(SNR[:, j]):.1f}', flush=True)
    np.savez(f'{W}/snr.npz', snr=SNR, sta=M['sta'])


# --------------------------------------------------------------------------------------------------------- pairs
def xy(c):
    return (c.Longitude.values + 124) * 111.195 * np.cos(np.radians(40.3)), (c.Latitude.values - 40.3) * 111.195


def candidate_pairs(c):
    x, y = xy(c)
    pr = cKDTree(np.c_[x, y]).query_pairs(15.0, output_type='ndarray')
    i, j = np.minimum(pr[:, 0], pr[:, 1]), np.maximum(pr[:, 0], pr[:, 1])
    lon, z, m = c.Longitude.values, c.depth.values, c.Magnitude.values
    d = np.hypot(x[i] - x[j], y[i] - y[j])
    far = (lon[i] < LON_FAR) | (lon[j] < LON_FAR)
    west = (lon[i] < LON_W) | (lon[j] < LON_W)
    ok = (d <= np.where(far, 15.0, 10.0)) & (west | (np.abs(z[i] - z[j]) <= 5)) & (np.abs(m[i] - m[j]) <= 0.5)
    return i[ok], j[ok]


def null_pairs(c, nmax=30000, seed=7):
    x, y = xy(c)
    lon, m = c.Longitude.values, c.Magnitude.values
    sel = np.where(lon < -124.9)[0]
    pr = cKDTree(np.c_[x[sel], y[sel]]).query_pairs(40.0, output_type='ndarray')
    i, j = sel[pr[:, 0]], sel[pr[:, 1]]
    i, j = np.minimum(i, j), np.maximum(i, j)
    d = np.hypot(x[i] - x[j], y[i] - y[j])
    ok = (d >= 15) & (np.abs(m[i] - m[j]) <= 0.5)
    i, j = i[ok], j[ok]
    if len(i) > nmax:
        k = np.random.default_rng(seed).choice(len(i), nmax, replace=False)
        i, j = i[k], j[k]
    return i, j


def seq_null_pairs(c):
    """all pairs 15-40 km apart, |dM| <= 0.5, both west of 124.9W and both within 60 d after the SAME mainshock
    (2014 M6.8, 2016 M6.6, 2024 M7.0): worst case for similar mechanisms."""
    x, y = xy(c)
    lon, m, tm = c.Longitude.values, c.Magnitude.values, c.t.values
    I, J = [], []
    for k in BIG3:
        t0 = np.datetime64(MAINS[k])
        sel = np.where((lon < -124.9) & (tm >= t0) & (tm < t0 + np.timedelta64(60, 'D')))[0]
        if len(sel) < 2:
            continue
        pr = cKDTree(np.c_[x[sel], y[sel]]).query_pairs(40.0, output_type='ndarray')
        i, j = sel[pr[:, 0]], sel[pr[:, 1]]
        i, j = np.minimum(i, j), np.maximum(i, j)
        d = np.hypot(x[i] - x[j], y[i] - y[j])
        ok = (d >= 15) & (np.abs(m[i] - m[j]) <= 0.5)
        I.append(i[ok])
        J.append(j[ok])
    return (np.concatenate(I), np.concatenate(J)) if I else (np.array([], int), np.array([], int))


def cc_sub(a, b, maxlag):
    """max normalised CC and sub-sample lag (samples, parabolic) of b relative to a."""
    n = len(a) - 2 * maxlag
    r = a[maxlag:maxlag + n]
    r = r - r.mean()
    rn = np.linalg.norm(r) + 1e-20
    num = R.fftconvolve(b, r[::-1], mode='valid')
    c1 = np.concatenate([[0.0], np.cumsum(b)])
    c2 = np.concatenate([[0.0], np.cumsum(b * b)])
    S1, S2 = c1[n:] - c1[:-n], c2[n:] - c2[:-n]
    v = num / (rn * np.sqrt(np.clip(S2 - S1 ** 2 / n, 1e-30, None)))
    k = int(np.argmax(v))
    dk = 0.0
    if 0 < k < len(v) - 1:
        den = v[k - 1] - 2 * v[k] + v[k + 1]
        if den < 0:
            dk = 0.5 * (v[k - 1] - v[k + 1]) / den
    return float(v[k]), k - maxlag + dk


def win_lag(Y, i, j, ci, w0, w1, L0, ml=20):
    """CC and lag (samples) of window [w0, w1) of event j vs i, searched within +-ml samples of the integer lag L0."""
    if w0 - ml < 0 or w1 + ml > NS or w0 + L0 - ml < 0 or w1 + L0 + ml > NS:
        return np.nan, np.nan
    a, b = Y[i, ci, w0 - ml:w1 + ml], Y[j, ci, w0 + L0 - ml:w1 + L0 + ml]
    if not (np.isfinite(a).all() and np.isfinite(b).all()) or not (a.any() and b.any()):
        return np.nan, np.nan
    v, dl = cc_sub(a.astype(np.float64), b.astype(np.float64), ml)
    return v, L0 + dl


def pair_job(idx):
    """per pair and station: long-window CC 1-12 Hz (cc, lag) and 1-6 Hz (cc6); P- and S-window CC and lags searched
    within +-0.2 s of the long-window lag (ccP, ccS, lagP, lagS; dsp = lagS - lagP only if median ccP and ccS >= 0.8);
    S-window log10 amplitude ratio i/j (true units). Max lag 1 s, 3 s if either event is west of 125.2W."""
    Y, Y6, P, S, Rr, I, J, sc, lon = _G['Y'], _G['Y6'], _G['P'], _G['S'], _G['R'], _G['I'], _G['J'], _G['sc'], _G['lon']
    out = []
    for q in idx:
        i, j = I[q], J[q]
        if not (np.isfinite(P[i]) and np.isfinite(S[i])):
            continue
        ml = int((3.0 if min(lon[i], lon[j]) < LON_W else 1.0) * SR)
        w0 = int((P[i] - max(1.0, 0.03 * Rr[i])) * SR)
        w1 = int((S[i] + max(5.0, 0.08 * Rr[i])) * SR)
        p0, p1 = int((P[i] - 0.5) * SR), int((P[i] + 3.0) * SR)
        s0, s1 = int((S[i] - max(1.0, 0.02 * Rr[i])) * SR), int((S[i] + max(6.0, 0.04 * Rr[i])) * SR)
        if w0 - ml < 0 or w1 + ml > NS:
            continue
        cc, cc6, lags, cp, cs, lp, ls, amp = [np.nan] * 3, [], [], [], [], [], [], []
        for ci in range(Y.shape[1]):
            a, b = Y[i, ci, w0 - ml:w1 + ml], Y[j, ci, w0 - ml:w1 + ml]
            if not (np.isfinite(a).all() and np.isfinite(b).all()) or not (a.any() and b.any()):
                continue
            v, L = cc_sub(a.astype(np.float64), b.astype(np.float64), ml)
            cc[ci] = v
            lags.append(L)
            a6, b6 = Y6[i, ci, w0 - ml:w1 + ml], Y6[j, ci, w0 - ml:w1 + ml]
            if np.isfinite(a6).all() and np.isfinite(b6).all():
                cc6.append(cc_sub(a6.astype(np.float64), b6.astype(np.float64), ml)[0])
            L0 = int(round(L))
            vp, lgp = win_lag(Y, i, j, ci, p0, p1, L0)
            vs, lgs = win_lag(Y, i, j, ci, s0, s1, L0)
            if np.isfinite(vp):
                cp.append(vp)
                lp.append(lgp)
            if np.isfinite(vs):
                cs.append(vs)
                ls.append(lgs)
            if s0 >= 0 and s1 <= NS and np.isfinite(Y[i, ci, s0:s1]).all() and np.isfinite(Y[j, ci, s0:s1]).all():
                ri = np.sqrt(np.mean(Y[i, ci, s0:s1].astype(np.float64) ** 2)) * sc[i]
                rj = np.sqrt(np.mean(Y[j, ci, s0:s1].astype(np.float64) ** 2)) * sc[j]
                if ri > 0 and rj > 0:
                    amp.append(np.log10(ri / rj))
        if np.isfinite(cc).any():
            ccP = float(np.median(cp)) if cp else np.nan
            ccS = float(np.median(cs)) if cs else np.nan
            lagP = float(np.median(lp)) / SR if lp else np.nan
            lagS = float(np.median(ls)) / SR if ls else np.nan
            dsp = lagS - lagP if (ccP >= 0.8 and ccS >= 0.8) else np.nan
            lag = float(np.median(lags))
            out.append((q, float(np.nanmean(cc)), float(np.mean(cc6)) if cc6 else np.nan, lag / SR, abs(lag) >= ml - 1,
                        ccP, ccS, lagP, lagS, dsp, float(np.median(amp)) if amp else np.nan, int(np.isfinite(cc).sum())))
    return out


def load_band(s, f2):
    A = np.load(f'{R.ARR}/{s}.npy', mmap_mode='r')
    X = np.asarray(A, dtype=np.float32)
    nan = ~np.isfinite(X)
    Y = R.filt(np.where(nan, 0.0, X), 1.0, f2).astype(np.float32)
    from scipy.ndimage import binary_dilation
    st = np.zeros((1, 1, 401), bool)
    st[0, 0, :] = True
    Y[binary_dilation(nan, structure=st)] = np.nan
    return Y


def stage_pairs(a):
    c = R.catalog()
    M = R.check_align(c)
    I1, J1 = candidate_pairs(c)
    I0, J0 = null_pairs(c)
    I2, J2 = seq_null_pairs(c)
    have = set(zip(I0, J0))
    k2 = np.array([(x, y) not in have for x, y in zip(I2, J2)], bool)
    I2, J2 = I2[k2], J2[k2]
    I, J = np.r_[I1, I0, I2], np.r_[J1, J0, J2]
    isnull = np.r_[np.zeros(len(I1), bool), np.ones(len(I0) + len(I2), bool)]
    isseq = np.r_[np.zeros(len(I1) + len(I0), bool), np.ones(len(I2), bool)]
    print(len(I1), 'candidate pairs,', len(I0), 'null pairs,', len(I2), 'extra same-sequence null pairs', flush=True)
    rows = []
    for jj, s in enumerate(M['sta']):
        has = M['band'][:, jj] != ''
        q = np.where(has[I] & has[J])[0]
        if not len(q):
            continue
        P, S, _, _, r = times(c, s)
        _G.update(Y=load_band(s, 12.0), Y6=load_band(s, 6.0), P=P, S=S, R=r, I=I, J=J, sc=M['scale'][:, jj],
                  lon=c.Longitude.values)
        with Pool(a.procs) as p:
            res = [x for ch in p.imap_unordered(pair_job, np.array_split(q, max(1, len(q) // 2000))) for x in ch]
        if res:
            D = pd.DataFrame(res, columns=['q', 'cc', 'cc6', 'lag', 'atlim', 'ccP', 'ccS', 'lagP', 'lagS', 'dsp', 'lamp', 'ncomp'])
            D['i'], D['j'], D['sta'], D['null'], D['seqnull'] = I[D.q], J[D.q], s, isnull[D.q], isseq[D.q]
            D['band_i'], D['band_j'] = M['band'][D.i, jj], M['band'][D.j, jj]
            rows.append(D.drop(columns='q'))
        print('pairs', s, len(q), 'with data;', len(res), 'measured', flush=True)
    D = pd.concat(rows, ignore_index=True)
    sn = np.load(f'{W}/snr.npz')
    col = {s: k for k, s in enumerate(sn['sta'])}
    jj = D.sta.map(col).values
    D['snr_i'], D['snr_j'] = sn['snr'][D.i.values, jj], sn['snr'][D.j.values, jj]
    D.to_parquet(f'{W}/pairs_cc.parquet', index=False)


# ------------------------------------------------------------------------------------------------------- cluster
def eligible(D, base, maxdist=None, c=None, col='cc'):
    E = D[D.sta.isin(base) & D[col].notna() & (D.band_i == D.band_j) & (D.snr_i >= 5) & (D.snr_j >= 5)].copy()
    if maxdist is not None:                                         # keep only stations farther than maxdist from event i
        xy_ = R.sta_xy()
        la = np.array([xy_[s][0] for s in E.sta])
        lo = np.array([xy_[s][1] for s in E.sta])
        d = np.hypot((c.Latitude.values[E.i] - la) * 111.195, (c.Longitude.values[E.i] - lo) * 111.195 * np.cos(np.radians(40.3)))
        E = E[d > maxdist]
    m = {b: a_ for a_, b in R.COLOC}
    E['site'] = E.sta.map(lambda s: m.get(s, s))
    return E.sort_values(col).drop_duplicates(['i', 'j', 'site'], keep='last')


def decide(E, thr, c, col='cc', force_west=False):
    """per pair: n_el, n_v, fixed rule, west rule (fixed + west extras + amplitude), sp_ok, n_dsp (voting stations with
    a valid dSP). force_west: apply the west extras to every pair (overlap test with far stations)."""
    E = E.assign(v=E[col] >= thr)
    V = E[E.v]
    g = E.groupby(['i', 'j']).agg(n_el=('v', 'size'), n_v=('v', 'sum'), lamp=('lamp', 'median'), null=('null', 'first'))
    sp = V.groupby(['i', 'j']).dsp.agg(n_sp=lambda x: int((np.abs(x) <= 0.03).sum()), n_dsp=lambda x: int(x.notna().sum()),
                                       sd_sp=lambda x: float(np.nanstd(x)) if x.notna().sum() >= 2 else np.inf)
    g = g.join(sp).fillna({'n_sp': 0, 'n_dsp': 0, 'sd_sp': np.inf})
    g['sp_ok'] = (g.n_sp >= 2) & (g.sd_sp <= 0.05)
    lon = c.Longitude.values
    ii, jj = g.index.get_level_values(0), g.index.get_level_values(1)
    g['west'] = ((lon[ii] < LON_W) | (lon[jj] < LON_W)) | force_west
    g['fixed'] = (g.n_v >= 2) & (g.n_v >= 0.5 * g.n_el)
    g['amp_ok'] = np.abs(g.lamp) <= np.log10(3)
    g['westrule'] = g.fixed & g.amp_ok & (~g.west | ((g.n_el >= 4) & (g.n_v >= 3) & g.sp_ok))
    return g


def stage_cluster(a):
    c = R.catalog()
    D = pd.read_parquet(f'{W}/pairs_cc.parquet')
    F = R.stations()
    base = list(F.station[F.stage.str.startswith('base')])
    E = eligible(D[~D.null], base)
    C = c[['EventID', 'Time', 'Latitude', 'Longitude', 'depth', 'Magnitude']].copy()
    rows = []
    for thr in (0.95, 0.90):
        g = decide(E, thr, c)
        for name, ok in (('fixed', g.fixed), ('west', g.westrule)):
            pr = list(g.index[ok.values])
            lab = R.components(len(c), pr) if pr else np.full(len(c), -1)
            C[f'{name}_{int(thr * 100)}'] = lab
            rows.append(dict(variant=f'{name}_{int(thr * 100)}', pairs=len(pr), clusters=len(set(lab[lab >= 0])),
                             events=int((lab >= 0).sum()), west_pairs=int((ok & g.west).sum())))
        g.to_parquet(f'{W}/pair_decisions_{int(thr * 100)}.parquet')
    g6 = decide(eligible(D[~D.null], base, col='cc6'), 0.90, c, 'cc6')
    g9 = decide(E, 0.90, c)
    sim = g6.fixed & ~g9.fixed.reindex(g6.index).fillna(False).astype(bool)
    g6[sim].reset_index().to_csv(f'{W}/sim16_90_pairs.csv', index=False)
    rows.append(dict(variant='sim16_90 (1-6 Hz only)', pairs=int(sim.sum())))
    C['M4_clip'] = C.Magnitude >= 4.0
    C.to_csv(f'{W}/clusters.csv', index=False)
    V = pd.DataFrame(rows)
    V.to_csv(f'{W}/cluster_variants.csv', index=False)
    print(V.to_string(index=False), flush=True)


# ------------------------------------------------------------------------------------------------------ validate
def stage_validate(a):
    c = R.catalog()
    D = pd.read_parquet(f'{W}/pairs_cc.parquet')
    F = R.stations()
    base = list(F.station[F.stage.str.startswith('base')])
    xy_ = R.sta_xy()
    res = {}
    tm = c.t.values
    seqid = np.full(len(c), -1)
    for k, nm in enumerate(BIG3):
        t0 = np.datetime64(MAINS[nm])
        seqid[(tm >= t0) & (tm < t0 + np.timedelta64(60, 'D'))] = k
    # (a) null pairs (15-40 km apart): per-station rates by station distance; pair-level false links split by west
    N = eligible(D[D.null], base)
    la = np.array([xy_[s][0] for s in N.sta])
    lo = np.array([xy_[s][1] for s in N.sta])
    N['dist'] = np.hypot((c.Latitude.values[N.i] - la) * 111.195, (c.Longitude.values[N.i] - lo) * 111.195 * np.cos(np.radians(40.3)))
    same = (seqid[N.i.values] >= 0) & (seqid[N.i.values] == seqid[N.j.values])
    for tag, X in (('general', N[~N.seqnull.values]), ('same_sequence', N[same])):
        X = X.assign(db=pd.cut(X.dist, [0, 100, 150, 200, 250, 1000]))
        t = X.groupby('db', observed=True).agg(n=('cc', 'size'), r90=('cc', lambda v: float((v >= 0.90).mean())),
                                              r95=('cc', lambda v: float((v >= 0.95).mean())), p99=('cc', lambda v: float(np.percentile(v, 99))))
        print(f'null per-station rates ({tag}):\n{t.round(4).to_string()}', flush=True)
        res[f'null_station_{tag}'] = t.reset_index().astype({'db': str}).to_dict('records')
        for thr in (0.90, 0.95):
            if not len(X):
                continue
            g = decide(X, thr, c)
            for wtag, gw in (('west', g[g.west]), ('east', g[~g.west])):
                res[f'null_pairs_{tag}_{wtag}_{int(thr * 100)}'] = dict(n=len(gw), fixed=int(gw.fixed.sum()), westrule=int(gw.westrule.sum()))
                print(f'null pairs {tag} {wtag} thr {thr}: {len(gw)} pairs, false fixed {int(gw.fixed.sum())}, '
                      f'false west-rule {int(gw.westrule.sum())}', flush=True)
    # (b) overlap 124.9-125.2W: old fixed_90 links vs new links using only stations > 100 km
    old = pd.read_csv(f'{OLD}/clusters.csv')
    # old clusters.csv rows are in old catalog order = the i/j indices of the old pairs_cc.parquet
    ov = c.EventID.isin(old.EventID).values & (c.Longitude.values >= -125.2) & (c.Longitude.values <= -124.9)
    eid = c.EventID.values
    Do = pd.read_parquet(f'{OLD}/pairs_cc.parquet', columns=['cc', 'i', 'j', 'sta', 'band_i', 'band_j', 'snr_i', 'snr_j'])
    oid = old.EventID.values
    keep = np.isin(oid, eid[ov])
    Do = Do[keep[Do.i.values] & keep[Do.j.values]]
    oldcand = {(min(oid[i], oid[j]), max(oid[i], oid[j])) for i, j in zip(Do.i.values, Do.j.values)}
    g_o, ok_o = R.votes(Do, 0.90, base, 5.0, 0.5, True, 'cc')
    oldlinks = {(min(oid[i], oid[j]), max(oid[i], oid[j])) for i, j in g_o.index[ok_o.values]}
    Dn = D[~D.null & ov[D.i.values] & ov[D.j.values]]
    out = dict(events=int(ov.sum()), old_links=len(oldlinks))
    for tag, E_, fw, rule in (('all_sta_fixed', eligible(Dn, base), False, 'fixed'),
                              ('far_fixed', eligible(Dn, base, maxdist=100.0, c=c), False, 'fixed'),
                              ('far_westrule', eligible(Dn, base, maxdist=100.0, c=c), True, 'westrule')):
        gn = decide(E_, 0.90, c, force_west=fw)
        lk = {(min(eid[i], eid[j]), max(eid[i], eid[j])) for i, j in gn.index[gn[rule].values]}
        out[tag] = dict(links=len(lk), recovered=len(oldlinks & lk), new_in_old_candidates=len((lk - oldlinks) & oldcand),
                        new_outside_old_candidates=len(lk - oldcand))
    res['overlap'] = out
    print('overlap:', json.dumps(out), flush=True)
    # (c) links soon after M >= 5.5
    g = pd.read_parquet(f'{W}/pair_decisions_90.parquet')
    L = g[g.westrule].reset_index()
    tl = np.maximum(tm[L.i], tm[L.j])
    soon = np.zeros(len(L), bool)
    for t0 in MAINS.values():
        t0 = np.datetime64(t0)
        soon |= (tl >= t0) & (tl < t0 + np.timedelta64(30, 'D'))
    res['links_within_30d_after_M55'] = dict(n=len(L), frac=float(soon.mean()) if len(L) else np.nan,
                                             west_n=int(L.west.sum()), west_frac=float(soon[L.west.values].mean()) if L.west.any() else np.nan)
    print('links within 30 d after M>=5.5:', res['links_within_30d_after_M55'], flush=True)
    # (d) diagnostics: lag at the limit, dSP availability
    Dc = D[~D.null]
    res['lag_at_limit_frac'] = float(Dc.atlim.mean())
    res['dsp_valid_frac'] = float(Dc.dsp.notna().mean())
    print('lag at limit', res['lag_at_limit_frac'], 'dSP valid', res['dsp_valid_frac'], flush=True)
    json.dump(res, open(f'{W}/validate.json', 'w'), indent=1, default=str)


# --------------------------------------------------------------------------------------------------------- merge
def stage_merge(a):
    c = R.catalog()
    new = pd.read_csv(f'{W}/clusters.csv')
    old = pd.read_csv(f'{OLD}/clusters.csv')
    g = pd.read_parquet(f'{W}/pair_decisions_90.parquet')
    ev = pd.concat([old[['EventID', 'Time', 'Latitude', 'Longitude', 'depth', 'Magnitude']],
                    new[['EventID', 'Time', 'Latitude', 'Longitude', 'depth', 'Magnitude']]]).drop_duplicates('EventID')
    ev = ev.reset_index(drop=True)
    pos = {e: k for k, e in enumerate(ev.EventID)}
    par = np.arange(len(ev))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for col, tab in (('fixed_90', old), ('west_90', new)):
        for _, gg in tab[tab[col] >= 0].groupby(col):
            ks = [pos[e] for e in gg.EventID]
            for k in ks[1:]:
                par[find(k)] = find(ks[0])
    root = np.array([find(k) for k in range(len(ev))])
    sz = np.bincount(root, minlength=len(ev))
    ev['fam'] = np.where(sz[root] >= 2, root, -1)
    ino = ev.EventID.isin(old.EventID[old.fixed_90 >= 0])
    inn = ev.EventID.isin(new.EventID[new.west_90 >= 0])
    ev['source'] = np.select([ino & inn, ino, inn], ['both', 'old', 'west'], '')
    eid = c.EventID.values
    W_ = g[g.westrule & g.west].reset_index()
    wl = set(eid[W_.i]) | set(eid[W_.j])
    ev['west_link'] = ev.EventID.isin(wl)
    bad = set(eid[g[g.westrule & g.west & ~g.sp_ok].reset_index().i]) | set(eid[g[g.westrule & g.west & ~g.sp_ok].reset_index().j])
    ev['sp_all'] = ~ev.EventID.isin(bad)          # always True by construction (west rule needs sp_ok); kept as a check
    ev['t'] = pd.to_datetime(ev.Time)
    life = ev[ev.fam >= 0].groupby('fam').t.agg(lambda x: (x.max() - x.min()).days / 365.25)
    ev['life_yr'] = ev.fam.map(life)
    ev.drop(columns='t').to_csv(f'{W}/clusters_merged.csv', index=False)
    f = ev[ev.fam >= 0]
    print(f'merged: {f.fam.nunique()} families, {len(f)} events; by source {f.source.value_counts().to_dict()}; '
          f'families with any event west of 125.2W: {f[f.Longitude < -125.2].fam.nunique()}', flush=True)


def stage_load(a):
    """refuse to load until every catalog event has a waveform file or a '.none' marker; then the shared loader."""
    c = R.catalog()
    miss = [e for e in c.EventID if not (os.path.exists(f'{W}/wf/{e}.mseed') or os.path.exists(f'{W}/wf/{e}.mseed.none'))]
    part = [f for f in os.listdir(f'{W}/wf') if f.endswith('.part')]
    assert not miss and not part, f'{len(miss)} events without waveform file, {len(part)} partial files: download not finished'
    print(sum(os.path.exists(f'{W}/wf/{e}.mseed') for e in c.EventID), 'of', len(c), 'events have waveforms', flush=True)
    R.stage_load(a)


def stage_pcheck(a):
    """first-onset check of the 1-D P times for ~20 events west of 126W (M >= 3): STA/LTA (0.2 s / 5 s, 1-12 Hz,
    vertical) first exceeding 4 within P_pred -8 .. +8 s at the 4 highest-SNR base stations; onset minus predicted P."""
    c = R.catalog()
    M = R.check_align(c)
    sn = np.load(f'{W}/snr.npz')['snr']
    ev = np.where((c.Longitude.values < LON_FAR) & (c.Magnitude.values >= 3.0))[0]
    ev = ev[np.linspace(0, len(ev) - 1, min(20, len(ev))).astype(int)]
    rows = []
    for k in ev:
        js = [j for j in np.argsort(-np.nan_to_num(sn[k], nan=-1))[:4] if np.isfinite(sn[k, j])]
        for j in js:
            s = M['sta'][j]
            P, _, _, _, r = times(c, s)
            x = np.asarray(np.load(f'{R.ARR}/{s}.npy', mmap_mode='r')[k, 0], dtype=np.float64)
            if not np.isfinite(x).all():
                continue
            y = R.filt(x[None])[0] ** 2
            cs = np.r_[0, np.cumsum(y)]
            ns, nl = 20, 500
            t = np.arange(nl, len(y) - ns)
            ratio = ((cs[t + ns] - cs[t]) / ns) / ((cs[t] - cs[t - nl]) / nl + 1e-30)
            w = (t >= (P[k] - 8) * SR) & (t <= (P[k] + 8) * SR)
            hit = t[w][ratio[w] > 4]
            rows.append(dict(evid=c.EventID[k], sta=s, r_km=float(r[k]), snr=float(sn[k, j]),
                             onset_minus_pred=float(hit[0] / SR - P[k]) if len(hit) else np.nan))
    Q = pd.DataFrame(rows)
    Q.to_csv(f'{W}/pcheck.csv', index=False)
    print(Q.describe().round(2).to_string(), '\nmedian onset - predicted P (s):', round(float(Q.onset_minus_pred.median()), 2),
          ' found', int(Q.onset_minus_pred.notna().sum()), 'of', len(Q), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['load', 'tt', 'snr', 'pcheck', 'pairs', 'cluster', 'validate', 'merge', 'all'])
    ap.add_argument('--procs', type=int, default=8)
    a = ap.parse_args()
    for s, f in [('load', stage_load), ('tt', stage_tt), ('snr', stage_snr), ('pcheck', stage_pcheck), ('pairs', stage_pairs),
                 ('cluster', stage_cluster), ('validate', stage_validate), ('merge', stage_merge)]:
        if a.stage in (s, 'all'):
            f(a)


if __name__ == '__main__':
    main()
