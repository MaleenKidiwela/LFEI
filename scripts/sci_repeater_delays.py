#!/usr/bin/env python3
"""Repeater delay measurements: P, S and coda, per within-cluster pair x station x component x band
(plan plans/repeater_delays_plan.md, revised after the Fable plan review of 2026-11-27).

Inputs (scripts/sci_repeaters_2008_2026.py): data/sci/repeaters_2008_2026/{clusters.csv, pairs_cc.parquet, snr.npz,
tt3d.npz, arrays/*.npy + meta.npz}; channel epochs data/sci/repeater_stations/cha_*.txt.
Pairs: all within-cluster event pairs of the fixed_95 and fixed_90 cluster sets (union).
Stages
 calib  per cluster: per-event origin offsets o_k (weighted LS of the per-pair median long-window lag over stations,
        pairs_cc 'lag'), then per cluster x station: stack of origin-aligned 2-8 Hz envelopes (Z for P; horizontals for S,
        Z if vertical-only) and an AIC onset pick within +-1.5 s (P) / +-2 s (S) of the 3-D predicted time
        -> calib.parquet (cluster, sta, P_pick, S_pick relative to the cluster's reference event window, flags)
 measure station-major: for each pair (i, j) with both events eligible at the station (data, SNR >= 5, same channel
        epoch = same instrument response era), pre-align j on the integer-sample pair lag L0 (median over stations),
        then per window a fine lag (search +-50 ms) from the FFT cross-correlation zero-padded x16 + 3-point parabola:
          P   : P_pick-0.5 .. +1.5 s, all components (Z primary)            bands 2-8, 4-12 Hz
          (picks: AIC on causally filtered stacks; gated stack SNR >= 3 and not at the search edge, else 3-D prediction;
           pre-alignment sh = round(o_j - o_i) from robust per-cluster LS of pair lags, outliers > 50 ms rejected;
           eligibility: same band + location code; response-epoch ids era_i/era_j stored as flags)
          S   : S_pick-0.5 .. +2.5 s, all components (horizontals primary) bands 1-4, 2-8, 4-12 Hz
          coda: 4 s windows, 2 s step, from S_pick+3 s while coda SNR >= 3 for both events, all components, 2-8 Hz;
                per pair x component: weighted LS delay = a + b * lapse  -> dvv = -b (source-shift/clock immune)
        sigma = max(0.2 ms, sqrt(1-cc^2) / (2 pi fc cc sqrt(T B)))  (relative weights; floor per review)
        -> direct.parquet, coda_windows.parquet, coda_fit.parquet
Delay sign: > 0 = event j arrives later than event i (relative to the pair's common origin alignment L0).
 refine  pass 1 of measure (P, Z, 2-8 Hz, +-0.3 s at all stations) -> per-pair station medians -> robust LS origin
        offsets per cluster -> updated pre-alignment sh_s in pairs.parquet (cuts +-50 ms edge hits of the main pass)
Usage: python -I scripts/sci_repeater_delays.py {calib,refine,measure,all} [--procs 16] [--stations NET.STA ...]
"""
import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, hilbert

ROOT = '/home/seismic/LFE'
sys.path.insert(0, f'{ROOT}/scripts')
import sci_repeaters_2008_2026 as R                                  # noqa: E402

IN = R.OUT
OUT = os.environ.get('RD_OUT', f'{ROOT}/data/sci/repeater_delays')
SR, NS, PRE = R.SR, R.NS, R.PRE
BANDS = {'1-4': (1.0, 4.0), '2-8': (2.0, 8.0), '4-12': (4.0, 12.0)}
WIN = {'P': (-0.5, 1.5, ['2-8', '4-12']), 'S': (-0.5, 2.5, ['1-4', '2-8', '4-12'])}
CODA = dict(start=3.0, length=4.0, step=2.0, band='2-8', snr_min=3.0)
MAXLAG = 0.05
UP = 16
_G = {}


# ------------------------------------------------------------------------------------------------------- helpers
def pairs_in_clusters(C):
    out = set()
    for col in ('fixed_95', 'fixed_90'):
        for cl, g in C[C[col] >= 0].groupby(col):
            ix = np.sort(g.index.values)
            out |= {(a, b) for n, a in enumerate(ix) for b in ix[n + 1:]}
    P = pd.DataFrame(sorted(out), columns=['i', 'j'])
    P['cl95'] = C.fixed_95.values[P.i]
    P['cl90'] = C.fixed_90.values[P.i]
    P['within95'] = (P.cl95 >= 0) & (P.cl95 == C.fixed_95.values[P.j])
    return P


def epochs_lookup():
    d = []
    for f in ('cha_ncedc.txt', 'cha_iris.txt'):
        x = pd.read_csv(f'{ROOT}/data/sci/repeater_stations/{f}', sep='|', dtype=str)
        x.columns = [c.strip().lstrip('#').strip() for c in x.columns]
        d.append(x)
    d = pd.concat(d)
    d['ns'] = d.Network + '.' + d.Station
    d['Location'] = d.Location.fillna('').str.strip()
    d['band'] = d.Channel.str[:2]
    d = d[d.Channel.str[-1] == 'Z'].drop_duplicates(['ns', 'Location', 'band', 'StartTime'])
    d['t0'] = pd.to_datetime(d.StartTime.str[:19], format='ISO8601')
    e = d.EndTime.fillna('').str.strip().str[:19]
    d['t1'] = pd.to_datetime(e.where((e != '') & ~e.str.startswith(('2599', '3000')), '2200-01-01T00:00:00'), format='ISO8601')
    return {k: g.sort_values('t0')[['t0', 't1']].values for k, g in d.groupby(['ns', 'Location', 'band'])}


def era_ids(c, M, ep):
    """per event x station: response era = number of channel-epoch start times (same station/loc/band, both inventories,
    union) <= event time; -1 if no epoch info. Used as a FLAG (pairs across eras are measured, era ids stored)."""
    E = np.full(M['band'].shape, -1, np.int32)
    t = c.t.values
    for j, s in enumerate(M['sta']):
        for k in np.where(M['band'][:, j] != '')[0]:
            key = (s, M['loc'][k, j], M['band'][k, j])
            if key in ep:
                st = np.unique(ep[key][:, 0])
                E[k, j] = int(np.searchsorted(st, t[k], side='right'))
    return E


def bandpass(X, band):
    sos = butter(4, BANDS[band], btype='band', fs=SR, output='sos')
    nan = ~np.isfinite(X)
    Y = sosfiltfilt(sos, np.where(nan, 0.0, X), axis=-1).astype(np.float32)
    from scipy.ndimage import binary_dilation
    st = np.zeros((1, 1, 401), bool); st[0, 0, :] = True              # +-2 s around gaps (filter transients)
    Y[binary_dilation(nan, structure=st)] = np.nan
    return Y


def bandpass_causal(X, band):
    """causal filter (onset picking: no acausal precursor); gaps zero-filled."""
    from scipy.signal import sosfilt
    sos = butter(4, BANDS[band], btype='band', fs=SR, output='sos')
    return sosfilt(sos, np.nan_to_num(X), axis=-1).astype(np.float32)


def aic_pick(x):
    """AIC onset index of a 1-D array (Maeda 1985)."""
    n = len(x)
    k = np.arange(1, n - 1)
    c1 = np.array([np.var(x[:m]) for m in k])
    c2 = np.array([np.var(x[m:]) for m in k])
    a = k * np.log(np.maximum(c1, 1e-30)) + (n - k - 1) * np.log(np.maximum(c2, 1e-30))
    return int(k[np.argmin(a)])


def fine_lag(a, b, maxlag=None):
    """lag (s) of b relative to a within +-MAXLAG, FFT CC zero-padded x UP + parabola; returns (lag, cc, edge)."""
    n = len(a)
    w = np.hanning(n) ** 0.5
    a = (a - a.mean()) * w
    b = (b - b.mean()) * w
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return np.nan, np.nan, True
    m = 1 << int(np.ceil(np.log2(2 * n)))
    F = np.fft.rfft(b, m) * np.conj(np.fft.rfft(a, m))
    cc = np.fft.irfft(F, m * UP) * UP / (na * nb)
    cc = np.roll(cc, m * UP // 2)
    lags = (np.arange(m * UP) - m * UP // 2) / (SR * UP)
    sel = np.abs(lags) <= (MAXLAG if maxlag is None else maxlag)
    v, L = cc[sel], lags[sel]
    k = int(np.argmax(v))
    edge = k == 0 or k == len(v) - 1
    if edge:
        return L[k], v[k], True
    y0, y1, y2 = v[k - 1:k + 2]
    den = y0 - 2 * y1 + y2
    f = 0.5 * (y0 - y2) / den if den != 0 else 0.0
    return L[k] + f * (L[1] - L[0]), y1 - 0.25 * (y0 - y2) * f, False


def sigma_t(cc, band, T):
    f1, f2 = BANDS[band]
    fc, B = 0.5 * (f1 + f2), f2 - f1
    cc = min(max(cc, 1e-3), 0.9999)
    return max(0.2e-3, np.sqrt(1 - cc ** 2) / (2 * np.pi * fc * cc * np.sqrt(T * B)))


# --------------------------------------------------------------------------------------------------------- calib
def stage_calib(a):
    c = R.catalog()
    M = dict(R.check_align(c))
    C = pd.read_csv(f'{IN}/clusters.csv')
    P = pairs_in_clusters(C)
    D = pd.read_parquet(f'{IN}/pairs_cc.parquet', columns=['i', 'j', 'sta', 'lag', 'cc'])
    G = D[D.cc >= 0.8].groupby(['i', 'j']).lag.agg(['median', 'size'])
    P['L0'] = [G['median'].get((i, j), np.nan) for i, j in zip(P.i, P.j)]
    P['L0_n'] = [G['size'].get((i, j), 0) for i, j in zip(P.i, P.j)]
    os.makedirs(OUT, exist_ok=True)
    # per-event origin offsets o_k per fixed_90 cluster (connected via pairs with L0)
    o = np.full(len(c), np.nan)
    nrej = 0
    for cl, g in P[P.L0.notna()].groupby('cl90'):
        ev = np.unique(np.r_[g.i, g.j])
        ix = {e: n for n, e in enumerate(ev)}
        A = np.zeros((len(g), len(ev)))
        A[np.arange(len(g)), [ix[x] for x in g.j]] = 1
        A[np.arange(len(g)), [ix[x] for x in g.i]] = -1
        w = np.sqrt(g.L0_n.values.astype(float))                     # weight: number of stations in the median
        keep = np.ones(len(g), bool)
        for _ in range(4):                                           # reject |residual| > 50 ms, re-solve
            Aw = np.r_[A[keep] * w[keep, None], np.ones((1, len(ev)))]
            x = np.linalg.lstsq(Aw, np.r_[g.L0.values[keep] * w[keep], 0.0], rcond=None)[0]
            res = g.L0.values - A @ x
            new = np.abs(res) <= 0.05
            # keep the graph connected: never drop below a spanning set (fall back to previous keep)
            if new.sum() < len(ev) - 1 or new.sum() == keep.sum():
                break
            keep = new
        nrej += int((~keep).sum())
        o[ev] = x
    P['o_i'], P['o_j'] = o[P.i], o[P.j]
    P['sh_s'] = np.round((P.o_j - P.o_i) * SR) / SR                 # applied pre-alignment (integer samples)
    print('origin offsets: pair L0 rejected as outliers (>50 ms from LS):', nrej, flush=True)
    P.to_parquet(f'{OUT}/pairs.parquet', index=False)
    print(len(P), 'within-cluster pairs;', int(P.L0.notna().sum()), 'with L0; |L0| median',
          f'{np.nanmedian(np.abs(P.L0)) * 1e3:.0f} ms, 95 % {np.nanpercentile(np.abs(P.L0), 95) * 1e3:.0f} ms;',
          int(P.sh_s.notna().sum()), 'pairs with an origin-offset pre-alignment', flush=True)
    # onset picks per cluster (cl90) x station on origin-aligned stacks
    T = np.load(f"{IN}/tt3d.npz", allow_pickle=True)   # our own file (object-dtype station names); trusted
    rows = []
    stas = a.stations or list(M['sta'])
    for s in stas:
        j = list(M['sta']).index(s)
        k3 = list(T['sta']).index(s)
        X = bandpass_causal(np.asarray(np.load(f'{R.ARR}/{s}.npy', mmap_mode='r'), np.float32), '2-8')
        for cl, g in C[C.fixed_90 >= 0].groupby('fixed_90'):
            ev = [k for k in g.index if M['band'][k, j] != '' and np.isfinite(o[k])]
            if len(ev) < 2:
                continue
            ref = ev[0]
            rec = dict(cluster90=cl, sta=s, n=len(ev), ref=ref)
            for ph, tt, comps, half in (('P', T['tp'][ref, k3], [0], 1.5),
                                        ('S', T['ts'][ref, k3], [1, 2] if X.shape[1] == 3 else [0], 2.0)):
                if not np.isfinite(tt):
                    continue
                t0 = PRE + tt
                w0, w1 = int((t0 - half - 2.0) * SR), int((t0 + half) * SR)
                if w0 < 0 or w1 >= NS:
                    continue
                stack = np.zeros(w1 - w0)
                nst = 0
                for k in ev:
                    sh = int(round((o[k] - o[ref]) * SR))
                    for ci in comps:
                        if ci >= X.shape[1]:
                            continue
                        seg = X[k, ci, w0 + sh:w1 + sh]
                        if len(seg) == w1 - w0 and np.isfinite(seg).all():
                            e = np.abs(hilbert(seg))
                            stack += e / (np.median(e[:int(1.5 * SR)]) + 1e-20)
                            nst += 1
                if nst == 0:
                    continue
                k0 = int(2.0 * SR)                      # stack index of (predicted - half); picks searched from there
                seg = stack[k0 - int(0.5 * SR):]
                pk = aic_pick(seg)
                snr_st = float(stack[k0:].max() / (np.median(stack[:k0]) + 1e-20))
                edge = pk < int(0.5 * SR) + 5 or pk > len(seg) - 6
                rec[f'{ph}_pred'] = t0
                rec[f'{ph}_aic'] = (w0 + k0 - int(0.5 * SR) + pk) / SR
                rec[f'{ph}_stack_snr'] = snr_st
                rec[f'{ph}_pick_ok'] = bool(snr_st >= 3 and not edge)
                rec[f'{ph}_pick'] = rec[f'{ph}_aic'] if rec[f'{ph}_pick_ok'] else t0   # fall back to 3-D prediction
            rows.append(rec)
        print('calib', s, flush=True)
    K = pd.DataFrame(rows)
    for ph in ('P', 'S'):
        if f'{ph}_pick' in K:
            ok = K[f'{ph}_pick_ok'].astype(bool)
            d = (K[f'{ph}_aic'] - K[f'{ph}_pred'])[ok]
            print(f'{ph}: {ok.sum()}/{len(K)} picks ok; pick - 3-D prediction median {d.median():+.2f} s, '
                  f'5-95 % {d.quantile(.05):+.2f} .. {d.quantile(.95):+.2f}')
    K.to_parquet(f'{OUT}/calib.parquet', index=False)


# ------------------------------------------------------------------------------------------------------- measure
def measure_job(idx):
    Xb, P, K, SNRn, s, ncomp = _G['Xb'], _G['P'], _G['K'], _G['SNRn'], _G['s'], _G['ncomp']
    refine = _G.get('refine', False)
    out_d, out_w, out_f = [], [], []
    for q in idx:
        r = P.iloc[q]
        i, j = int(r.i), int(r.j)
        kk = K.get(int(r.cl90))
        if kk is None or not np.isfinite(r.sh_s):
            continue
        sh = int(round(r.sh_s * SR))                     # j shifted onto i's time axis (robust origin offsets)
        sref = int(round((r.o_i - kk['o_ref']) * SR))     # cluster picks are on the reference event's axis
        for ph, (t0, t1, bands) in WIN.items():
            if refine and ph != 'P':
                continue
            pick = kk.get(f'{ph}_pick')
            if pick is None or not np.isfinite(pick):
                continue
            w0, w1 = int((pick + t0) * SR) + sref, int((pick + t1) * SR) + sref
            for b in (['2-8'] if refine else bands):
                X = Xb[b]
                for ci in ([0] if refine else range(ncomp)):
                    if w0 < 0 or w1 >= NS or w1 + sh >= NS or w0 + sh < 0:
                        continue
                    A, B = X[i, ci, w0:w1], X[j, ci, w0 + sh:w1 + sh]
                    if not (np.isfinite(A).all() and np.isfinite(B).all()):
                        continue
                    L, cc, edge = fine_lag(A.astype(float), B.astype(float), 0.3 if refine else None)
                    out_d.append((i, j, s, ci, ph, b, sh / SR * 1e3, L * 1e3, (sh / SR + L) * 1e3, cc,
                                  sigma_t(cc, b, t1 - t0) * 1e3, edge))
        if refine:
            continue
        # coda (2-8 Hz)
        Spk = kk.get('S_pick')
        if Spk is None or not np.isfinite(Spk):
            continue
        X = Xb[CODA['band']]
        n0i, n0j = SNRn[i], SNRn[j]
        for ci in range(ncomp):
            if not (np.isfinite(n0i[ci]) and np.isfinite(n0j[ci])):
                continue
            tl, lg, wt = [], [], []
            t = Spk + CODA['start']
            while True:
                w0, w1 = int(t * SR) + sref, int((t + CODA['length']) * SR) + sref
                if max(w1, w1 + sh) >= NS - int(0.5 * SR) or min(w0, w0 + sh) < 0:
                    break
                A, B = X[i, ci, w0:w1], X[j, ci, w0 + sh:w1 + sh]
                if not (np.isfinite(A).all() and np.isfinite(B).all()):
                    break
                snr = min(np.sqrt(np.mean(A ** 2)) / (n0i[ci] + 1e-20), np.sqrt(np.mean(B ** 2)) / (n0j[ci] + 1e-20))
                if snr < CODA['snr_min']:
                    break
                L, cc, edge = fine_lag(A.astype(float), B.astype(float))
                lapse = t + 0.5 * CODA['length'] - PRE          # s after origin (event i)
                out_w.append((i, j, s, ci, lapse, L * 1e3, cc, snr, edge))
                if not edge and cc >= 0.7:
                    tl.append(lapse); lg.append(L); wt.append(1.0 / sigma_t(cc, CODA['band'], CODA['length']) ** 2)
                t += CODA['step']
            if len(tl) >= 3:
                tl, lg, wt = np.array(tl), np.array(lg), np.array(wt)
                Am = np.c_[np.ones_like(tl), tl]
                W = np.sqrt(wt)
                coef, *_ = np.linalg.lstsq(Am * W[:, None], lg * W, rcond=None)
                res = lg - Am @ coef
                dof = max(1, len(tl) - 2)
                cov = np.linalg.inv((Am * wt[:, None]).T @ Am) * max(1.0, (res ** 2 * wt).sum() / dof)
                out_f.append((i, j, s, ci, len(tl), coef[0] * 1e3, -coef[1] * 100, np.sqrt(cov[1, 1]) * 100,
                              float(tl.min()), float(tl.max())))
    return out_d, out_w, out_f


def refine_offsets(P, DD):
    """pass 1: P (Z, 2-8 Hz, +-0.3 s) delays at all stations -> per pair median over stations (cc >= 0.9, not edge,
    >= 3 stations) -> robust per-cluster LS of origin offsets (as in calib) -> updated sh_s in pairs.parquet."""
    g = DD[(DD.cc >= 0.9) & (~DD.edge)].groupby(['i', 'j']).delay_ms.agg(['median', 'size'])
    g = g[g['size'] >= 3]
    P['L1'] = [g['median'].get((i, j), np.nan) / 1e3 for i, j in zip(P.i, P.j)]
    P['L1_n'] = [g['size'].get((i, j), 0) for i, j in zip(P.i, P.j)]
    o = np.full(int(max(P.i.max(), P.j.max())) + 1, np.nan)
    o[P.i.values], o[P.j.values] = P.o_i.values, P.o_j.values
    nrej = 0
    for cl, q in P[P.L1.notna()].groupby('cl90'):
        ev = np.unique(np.r_[q.i, q.j])
        ix = {e: n for n, e in enumerate(ev)}
        A = np.zeros((len(q), len(ev)))
        A[np.arange(len(q)), [ix[x] for x in q.j]] = 1
        A[np.arange(len(q)), [ix[x] for x in q.i]] = -1
        w = np.sqrt(q.L1_n.values.astype(float))
        keep = np.ones(len(q), bool)
        for _ in range(4):
            x = np.linalg.lstsq(np.r_[A[keep] * w[keep, None], np.ones((1, len(ev)))],
                                np.r_[q.L1.values[keep] * w[keep], 0.0], rcond=None)[0]
            new = np.abs(q.L1.values - A @ x) <= 0.02
            if new.sum() < len(ev) - 1 or new.sum() == keep.sum():
                break
            keep = new
        nrej += int((~keep).sum())
        # only update clusters whose pair graph is fully covered by refined pairs (else keep calib offsets)
        if len(ev) == len(np.unique(np.r_[P[P.cl90 == cl].i, P[P.cl90 == cl].j])):
            o[ev] = x - np.mean(x) + np.mean(o[ev])
    old = P.sh_s.values.copy()
    P['o_i'], P['o_j'] = o[P.i], o[P.j]
    P['sh_s'] = np.round((P.o_j - P.o_i) * SR) / SR
    d = (P.sh_s - old) * 1e3
    print(f'refine: {int(P.L1.notna().sum())} pairs with >=3-station P medians; {nrej} rejected; pre-alignment change '
          f'median |d| {np.nanmedian(np.abs(d)):.0f} ms, 95 % {np.nanpercentile(np.abs(d), 95):.0f} ms', flush=True)
    P.to_parquet(f'{OUT}/pairs.parquet', index=False)


def stage_measure(a):
    c = R.catalog()
    M = dict(R.check_align(c))
    P = pd.read_parquet(f'{OUT}/pairs.parquet')
    K = pd.read_parquet(f'{OUT}/calib.parquet')
    SN = np.load(f'{IN}/snr.npz')['snr']
    ep = epochs_lookup()
    E = era_ids(c, M, ep)
    o = np.full(len(c), np.nan)
    o[P.i.values], o[P.j.values] = P.o_i.values, P.o_j.values
    T = np.load(f"{IN}/tt3d.npz", allow_pickle=True)   # our own file (object-dtype station names); trusted
    stas = a.stations or list(M['sta'])
    D, Wn, Fn = [], [], []
    for s in stas:
        j = list(M['sta']).index(s)
        ok = (M['band'][:, j] != '') & (SN[:, j] >= 5)
        sel = ok[P.i.values] & ok[P.j.values] & (M['band'][P.i.values, j] == M['band'][P.j.values, j]) & \
              (M['loc'][P.i.values, j] == M['loc'][P.j.values, j])
        q = np.where(sel)[0]
        if not len(q):
            continue
        X0 = np.asarray(np.load(f'{R.ARR}/{s}.npy', mmap_mode='r'), np.float32)
        Xb = {b: bandpass(X0, b) for b in (['2-8'] if a.refine else BANDS)}
        del X0
        # pre-P noise RMS per event x component (2-8 Hz, 0.5 s .. P-1.5 s)
        tp = PRE + T['tp'][:, list(T['sta']).index(s)]
        X = Xb['2-8']
        SNRn = np.full((len(c), X.shape[1]), np.nan)
        for k in np.where(ok)[0]:
            n1 = int((tp[k] - 1.5) * SR)
            if n1 > 100:
                SNRn[k] = np.sqrt(np.nanmean(X[k, :, 50:n1] ** 2, axis=1))
        kk = {}
        for r in K[K.sta == s].itertuples():
            kk[int(r.cluster90)] = dict(P_pick=getattr(r, 'P_pick', np.nan), S_pick=getattr(r, 'S_pick', np.nan),
                                        o_ref=o[int(r.ref)])
        _G.update(Xb=Xb, P=P, K=kk, SNRn=SNRn, s=s, ncomp=X.shape[1], refine=a.refine)
        with Pool(a.procs) as p:
            for d_, w_, f_ in p.imap_unordered(measure_job, np.array_split(q, max(1, len(q) // 200))):
                D += d_; Wn += w_; Fn += f_
        print('measure', s, len(q), 'pairs', flush=True)
    cols_d = ['i', 'j', 'sta', 'comp', 'phase', 'band', 'L0_ms', 'fine_ms', 'delay_ms', 'cc', 'sigma_ms', 'edge']
    DD = pd.DataFrame(D, columns=cols_d)
    if a.refine:
        refine_offsets(P, DD)
        return
    col = {s_: k for k, s_ in enumerate(M['sta'])}
    jj = DD.sta.map(col).values
    DD['era_i'], DD['era_j'] = E[DD.i.values, jj], E[DD.j.values, jj]          # response-epoch flag for the inversion
    DD.to_parquet(f'{OUT}/direct.parquet', index=False)
    pd.DataFrame(Wn, columns=['i', 'j', 'sta', 'comp', 'lapse_s', 'fine_ms', 'cc', 'snr', 'edge']).to_parquet(
        f'{OUT}/coda_windows.parquet', index=False)
    pd.DataFrame(Fn, columns=['i', 'j', 'sta', 'comp', 'n_win', 'a_ms', 'dvv_pct', 'dvv_err_pct', 'lapse_min', 'lapse_max']
                 ).to_parquet(f'{OUT}/coda_fit.parquet', index=False)
    print(len(D), 'direct;', len(Wn), 'coda windows;', len(Fn), 'coda fits', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['calib', 'refine', 'measure', 'all'])
    ap.add_argument('--procs', type=int, default=16)
    ap.add_argument('--stations', nargs='*')
    a = ap.parse_args()
    if a.stage in ('calib', 'all'):
        stage_calib(a)
    if a.stage in ('refine', 'all'):
        a.refine = True
        stage_measure(a)
    if a.stage in ('measure', 'all'):
        a.refine = False
        stage_measure(a)


if __name__ == '__main__':
    main()
