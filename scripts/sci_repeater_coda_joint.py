#!/usr/bin/env python3
"""Joint direct-wave + coda-wave-interferometry fit for co-located repeat pairs (user request 2026-11-28).

Each pair of repeats illuminates the Earth twice: direct P/S (line along the ray) and coda (scattered waves, volume
growing with time). One fit per pair, all windows together:
    delay_w = c + f_w * (g_w . dx) + E * 10 * t_w                      [ms]
      c    origin-time difference (ms)                    dx   source offset E, N, down (m)
      g_w  3-D slowness gradient (tt3d.npz, s/km; s/km x m = ms): gp in P windows, gs in S and coda windows
      f_w  1 in P and S windows; exp(-(tS_lapse - 1.5)/TAU) in the coda (scattered waves forget the take-off direction)
      t_w  window-centre time after event i's catalog origin (s);  E = -dv/v in %  (delay = -dv/v * t)
Robust weighted LS (weights cc^2/(1-cc^2), Huber-type down-weighting); uncertainty of dv/v by station jackknife.
Per-station dv/v (c, dx fixed at the pair solution) for path maps.

Pairs: within-family pairs (fixed_95/fixed_90 union, as data/sci/repeater_delays/pairs.parquet) with source separation
< SEP_MAX m from the per-pair direct-wave source fit data/sci/repeater_coda/srcfit_pairs.csv (copied from the
2026-11-28 exploratory fit: per pair, P and S 2-8 Hz delays at all stations -> dt0_ms, dx_m, dy_m, dz_m).
Label: which big quake the pair spans (exactly one; 'none' = control; >1 = 'multi', skipped unless --keep-multi).
--sepmax / --keep-multi widen the pair set (2026-11-28, per-path run); coda starts 8/15/25 s and a per-station decaying
source-leak term (DTAUS) are reported; per-station fits carry a 'var' column (c8, c15, c25, c8d5, c8d10).

Stages
  measure  station-major; for each pair with data at the station: 2-4 Hz (3 s windows, 1.5 s step) and 1-2 Hz (4 s, 2 s)
           from P-1 s to the end of the record; event j pre-shifted by the pair's dt0 (srcfit), lag search +-MAXLAG,
           parabolic sub-sample; SNR = window rms / pre-P noise rms (min of both events)
           -> data/sci/repeater_coda/windows.parquet
  fit      -> pairs_fit.parquet (per pair, per band, per TAU), station_fit.parquet
Usage: python -I scripts/sci_repeater_coda_joint.py {measure,fit,all} [--procs 8] [--pairs i:j,i:j] [--out DIR]
"""
import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

ROOT = '/home/seismic/LFE'
IN = f'{ROOT}/data/sci/repeaters_2008_2026'
SR, PRE = 100.0, 10.0
SEP_MAX = 50.0
BANDS = {'2-4': (2.0, 4.0, 3.0), '1-2': (1.0, 2.0, 4.0)}      # f1, f2, window length (s); step = length / 2
MAXLAG = 0.10                                                   # s, after pre-shift by dt0
SNR_MIN, CC_MIN = 3.0, 0.6
TAUS = (5.0, 10.0, 20.0)
TLMINS = (8.0, 15.0, 25.0)                                     # coda-only slope from tl >= these (s after S)
DTAUS = (5.0, 10.0)                                            # decay times of the per-station source-leak term (coda >= 8 s)
QUAKES = {'2010 M6.5': '2010-01-10 00:27', '2014 M6.8': '2014-03-10 05:18', '2019 M5.6': '2019-06-23 03:53',
          '2021 M6.2': '2021-12-20 20:10', '2022 M6.4': '2022-12-20 10:34', '2024 M7.0': '2024-12-05 18:44'}
_G = {}


def pair_table(out, sep_max=SEP_MAX, keep_multi=False):
    C = pd.read_csv(f'{IN}/clusters.csv'); C['t'] = pd.to_datetime(C.Time)
    f = pd.read_csv(f'{ROOT}/data/sci/repeater_coda/srcfit_pairs.csv')
    f['sep'] = np.sqrt(f.dx_m ** 2 + f.dy_m ** 2 + f.dz_m ** 2)
    f = f[f.sep < sep_max].copy()
    f['ti'] = C.t.values[f.i]; f['tj'] = C.t.values[f.j]
    assert (f.ti < f.tj).all()
    q = pd.to_datetime(list(QUAKES.values())).values
    span = (q[None, :] > f.ti.values[:, None]) & (q[None, :] < f.tj.values[:, None])
    lab = np.array(list(QUAKES))
    f['quake'] = np.where(span.sum(1) == 0, 'none', np.where(span.sum(1) == 1, lab[span.argmax(1)], 'multi'))
    f['quakes'] = ['|'.join(lab[r]) for r in span]; f['nq'] = span.sum(1)
    f['dt_d'] = (f.tj - f.ti).dt.total_seconds() / 86400
    if not keep_multi:
        f = f[f.quake != 'multi']
    f = f.reset_index(drop=True)
    f.to_parquet(f'{out}/pairs_selected.parquet')
    return f


def lagcc(a, b, L):
    """b compared with a; returns (lag in s, positive = b later, cc at peak). a, b same length + 2L samples on b."""
    n = len(a)
    aa = a - a.mean()
    na = np.sqrt((aa * aa).sum())
    best, k = -2.0, 0
    cc = np.empty(2 * L + 1)
    for m in range(2 * L + 1):
        bb = b[m:m + n]; bb = bb - bb.mean()
        nb = np.sqrt((bb * bb).sum())
        cc[m] = (aa * bb).sum() / (na * nb + 1e-30)
    k = int(np.argmax(cc))
    if k == 0 or k == 2 * L:
        return np.nan, cc[k]
    y0, y1, y2 = cc[k - 1:k + 2]
    den = y0 - 2 * y1 + y2
    off = 0.5 * (y0 - y2) / den if den != 0 else 0.0
    return (k - L + off) / SR, y1


def measure_station(s):
    P = _G['pairs']; M = _G['meta']; T = _G['tt']
    k = M['sidx'][s]
    ev = np.unique(np.r_[P.i.values, P.j.values])
    A = np.load(f'{IN}/arrays/{s}.npy', mmap_mode='r')
    X = {}
    for e in ev:
        x = np.asarray(A[e], np.float32) * M['scale'][e, k]
        if np.isfinite(x).mean() < 0.98 or np.nanmax(np.abs(x)) == 0:
            continue
        x = np.nan_to_num(x)
        X[e] = {b: sosfiltfilt(butter(4, (f1, f2), 'bp', fs=SR, output='sos'), x, axis=-1).astype(np.float32)
                for b, (f1, f2, _) in BANDS.items()}
    L = int(round(MAXLAG * SR))
    rows = []
    for p in P.itertuples():
        if p.i not in X or p.j not in X:
            continue
        tp, ts = T['tp'][p.i, k], T['ts'][p.i, k]
        if not (np.isfinite(tp) and np.isfinite(ts)):
            continue
        sh = int(round(p.dt0_ms / 1000 * SR))                 # event j later by dt0 (relative to its origin)
        ip = int((tp + PRE) * SR)
        for b, (f1, f2, W) in BANDS.items():
            xa, xb = X[p.i][b], X[p.j][b]
            n = int(W * SR); step = n // 2
            for c in range(xa.shape[0]):
                na = xa[c, ip - 600:ip - 100].std(); nb = xb[c, ip - 600 + sh:ip - 100 + sh].std() if ip - 600 + sh >= 0 else np.nan
                for i0 in range(ip - 100, xa.shape[1] - n - L - max(sh, 0) - 1 - int(2 * SR), step):   # 2 s off the record end (filter edge)
                    j0 = i0 + sh - L
                    if j0 < 0:
                        continue
                    a = xa[c, i0:i0 + n]; bb = xb[c, j0:j0 + n + 2 * L]
                    if len(bb) < n + 2 * L:
                        continue
                    lag, cc = lagcc(a, bb, L)
                    snr = min(a.std() / (na + 1e-30), xb[c, i0 + sh:i0 + sh + n].std() / (nb + 1e-30))
                    tc = (i0 + n / 2) / SR - PRE
                    rows.append((p.i, p.j, s, c, b, tc, tc - ts, 1000.0 * sh / SR + 1000 * lag if np.isfinite(lag) else np.nan, cc, snr))
    return pd.DataFrame(rows, columns=['i', 'j', 'sta', 'comp', 'band', 't', 'tl', 'delay_ms', 'cc', 'snr'])


def design(w, ia, tau, T, sidx, half):
    """columns: c, dx, dy, dz, E (= -dv/v %), coda step (ms; free offset of coda windows vs direct windows)"""
    k = np.array([sidx[s] for s in w.sta])
    tl = w.tl.values
    isP = tl < -half                                     # window entirely before predicted S
    g = np.where(isP[:, None], T['gp'][ia, k], T['gs'][ia, k])
    f = np.where(tl < 3.0, 1.0, np.exp(-(tl - 3.0) / tau))
    return np.c_[np.ones(len(w)), g * f[:, None], 10.0 * w.t.values, (tl >= 3.0).astype(float)]


def jack_sd(v):
    v = np.asarray(v)
    return np.sqrt((len(v) - 1) / len(v) * np.sum((v - v.mean()) ** 2)) if len(v) >= 3 else np.nan


def coda_slope(q, d, w0, tlmin, dtau=None):
    """Primary dv/v: coda windows only (tl >= tlmin), one intercept per station, common slope. Station jackknife.
    dtau: if set, also one decaying term per station, exp(-(tl - tlmin)/dtau), which absorbs the source-offset delay
    that leaks into the early coda for separated pairs (sign and size differ by station)."""
    c = q.tl.values >= tlmin
    sv = q.sta.to_numpy(dtype=str)[c]
    st = np.unique(sv)
    if len(st) < 3 or c.sum() < 30:
        return np.nan, np.nan, int(c.sum()), len(st)
    I = (sv[:, None] == st[None, :]).astype(float)
    if dtau is None:
        D = np.c_[I, 10.0 * q.t.values[c]]
    else:
        e = np.exp(-(q.tl.values[c] - tlmin) / dtau)
        tt = q.t.values[c]                                # decay term only where a station has >= 4 windows over >= 10 s
        okd = np.array([(sv == x).sum() >= 4 and np.ptp(tt[sv == x]) >= 10 for x in st])
        E = I * e[:, None]; E[:, ~okd] = 0.0
        D = np.c_[I, E, 10.0 * tt]
    if dtau is not None:
        D = D[:, np.r_[np.ones(len(st), bool), okd, True]]     # remove all-zero decay columns
        dcol = np.full(len(st), -1); dcol[okd] = len(st) + np.arange(okd.sum())
    if np.linalg.matrix_rank(D) < D.shape[1]:
        return np.nan, np.nan, int(c.sum()), len(st)
    m, *_ = robust(D, d[c], w0[c])
    jk = []
    for k, s in enumerate(st):
        kk = sv != s
        if kk.sum() < 20:
            continue
        drop = [k] if (dtau is None or dcol[k] < 0) else [k, dcol[k]]
        mj, *_ = robust(np.delete(D[kk], drop, 1), d[c][kk], w0[c][kk], it=4)
        jk.append(-mj[-1])
    return -m[-1], jack_sd(jk), int(c.sum()), len(st)


def robust(G, d, w0, it=8):
    w = w0.copy()
    for _ in range(it):
        sw = np.sqrt(w)
        m, *_ = np.linalg.lstsq(G * sw[:, None], d * sw, rcond=None)
        r = d - G @ m
        s = 1.4826 * np.median(np.abs(r)) + 1e-6
        w = w0 * np.minimum(1.0, 1.5 * s / (np.abs(r) + 1e-9))
    return m, r, s, w


def fit_pair(args):
    (i, j), w = args
    T, sidx = _G['tt'], _G['sidx']
    out, st_out = [], []
    for b in BANDS:
        q = w[(w.band == b) & (w.snr > SNR_MIN) & (w.cc > CC_MIN) & np.isfinite(w.delay_ms)]
        stations = q.sta.unique()
        if len(stations) < 3 or len(q) < 20:
            continue
        d = q.delay_ms.values
        w0 = np.clip(q.cc.values ** 2 / (1 - q.cc.values ** 2 + 0.01), 0, 50)
        half = BANDS[b][2] / 2
        # primary: coda slope with per-station intercepts (origin time, clock, source terms cancel)
        coda = {}
        for tlmin in TLMINS:
            coda[tlmin] = coda_slope(q, d, w0, tlmin)
        for dt_ in DTAUS:
            coda[f'8d{int(dt_)}'] = coda_slope(q, d, w0, 8.0, dt_)
        # secondary: joint direct + coda fit with free coda step (model check), per coda fade time
        for tau in TAUS:
            G = design(q, i, tau, T, sidx, half)
            m, r, s, ww = robust(G, d, w0)
            jk = []
            for st in stations:
                kk = q.sta.values != st
                if kk.sum() < 15:
                    continue
                mj, *_ = robust(G[kk], d[kk], w0[kk], it=4)
                jk.append(-mj[4])
            rec = dict(i=i, j=j, band=b, tau=tau, n_win=len(q), n_sta=len(stations), c_ms=m[0], dx=m[1], dy=m[2], dz=m[3],
                       dvv_joint=-m[4], dvv_joint_sd=jack_sd(jk), step_ms=m[5], res_mad=s, tmax=q.t.max())
            for tlmin, (v, sd, nc, ns) in coda.items():
                nm = tlmin if isinstance(tlmin, str) else int(tlmin)
                rec.update({f'dvv_coda{nm}': v, f'dvv_coda{nm}_sd': sd, f'n_coda{nm}': nc, f'n_sta_coda{nm}': ns})
            out.append(rec)
        # per-station coda slope with its own intercept (t-span >= 15 s); variants: coda start 8/15/25 s after S,
        # and coda start 8 s with a decaying source-leak term (tau 5, 10 s). Weighted LS, se from weighted residuals.
        for st in stations:
            for var, tlmin, dt_ in [(f'c{int(t)}', t, None) for t in TLMINS] + [(f'c8d{int(x)}', 8.0, x) for x in DTAUS]:
                kk = (q.sta.values == st) & (q.tl.values >= tlmin)
                npar = 2 if dt_ is None else 3
                if kk.sum() < 3 * npar or np.ptp(q.t.values[kk]) < 15:
                    continue
                x = 10.0 * q.t.values[kk]; rr = d[kk]; wx = w0[kk]
                G = np.c_[np.ones(kk.sum()), x] if dt_ is None else np.c_[np.ones(kk.sum()), np.exp(-(q.tl.values[kk] - tlmin) / dt_), x]
                if np.linalg.matrix_rank(G) < npar:
                    continue
                m_, res, _, wr = robust(G, rr, wx)                       # Huber-type: cycle-skip windows down-weighted
                sw = np.sqrt(wr); Gw = G * sw[:, None]
                try:
                    cov = np.linalg.inv(Gw.T @ Gw)
                except np.linalg.LinAlgError:
                    continue
                s2 = np.sum(wr * res ** 2) / max(1, kk.sum() - npar)
                st_out.append(dict(i=i, j=j, band=b, sta=st, var=var, n_win=int(kk.sum()), dvv=-m_[-1],
                                   dvv_se=np.sqrt(s2 * cov[-1, -1]), tmax=q.t.values[kk].max()))
    return out, st_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage'); ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--pairs', default=None); ap.add_argument('--out', default=f'{ROOT}/data/sci/repeater_coda')
    ap.add_argument('--sepmax', type=float, default=SEP_MAX); ap.add_argument('--keep-multi', action='store_true')
    ap.add_argument('--swap', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    T = np.load(f'{IN}/tt3d.npz', allow_pickle=True)                     # our own file
    M = np.load(f'{IN}/arrays/meta.npz')
    sidx = {s: k for k, s in enumerate(M['sta'])}
    _G.update(tt={k: T[k] for k in ('tp', 'ts', 'gp', 'gs')}, sidx=sidx, meta=dict(scale=M['scale'], sidx=sidx))
    assert list(T['sta']) == list(M['sta'])
    P = pair_table(a.out, a.sepmax, a.keep_multi)
    if a.pairs:
        want = {tuple(int(v) for v in x.split(':')) for x in a.pairs.split(',')}
        P = P[[(x, y) in want for x, y in zip(P.i, P.j)]].reset_index(drop=True)
        if not len(P):                                                       # allow test pairs beyond SEP_MAX
            f = pd.read_csv(f'{ROOT}/data/sci/repeater_coda/srcfit_pairs.csv')
            P = f[[(x, y) in want for x, y in zip(f.i, f.j)]].reset_index(drop=True)
    if a.swap:                                                           # measurement-symmetry test: j becomes the reference
        P = P.rename(columns={'i': 'j', 'j': 'i', 'ti': 'tj', 'tj': 'ti'})
        for c in ('dt0_ms', 'dx_m', 'dy_m', 'dz_m'):
            P[c] = -P[c]
    print(f'pairs: {len(P)}', P.quake.value_counts().to_dict() if 'quake' in P else '', flush=True)
    _G['pairs'] = P
    if a.stage in ('measure', 'all'):
        with Pool(a.procs) as pool:
            W = pd.concat(pool.map(measure_station, list(M['sta'])), ignore_index=True)
        W.to_parquet(f'{a.out}/windows.parquet')
        print(f'windows: {len(W)}; usable (snr>{SNR_MIN}, cc>{CC_MIN}): {((W.snr > SNR_MIN) & (W.cc > CC_MIN)).sum()}', flush=True)
    if a.stage in ('fit', 'all'):
        W = pd.read_parquet(f'{a.out}/windows.parquet')
        groups = list(W.groupby(['i', 'j']))
        with Pool(a.procs) as pool:
            R = pool.map(fit_pair, groups)
        F = pd.DataFrame([x for o, _ in R for x in o]); S = pd.DataFrame([x for _, o in R for x in o])
        if 'quake' in P:
            F = F.merge(P[['i', 'j', 'quake', 'quakes', 'nq', 'sep', 'dt0_ms', 'ti', 'tj', 'dt_d']], on=['i', 'j'], how='left')
            S = S.merge(P[['i', 'j', 'quake', 'quakes', 'nq', 'sep', 'ti', 'tj']], on=['i', 'j'], how='left')
        F.to_parquet(f'{a.out}/pairs_fit.parquet'); S.to_parquet(f'{a.out}/station_fit.parquet')
        q = F[(F.band == '2-4') & (F.tau == 10.0)]
        print(f'fitted pairs (2-4 Hz): {len(q)}', flush=True)
        cols = ['dvv_coda8', 'dvv_coda8_sd', 'dvv_coda15', 'dvv_joint', 'step_ms', 'res_mad']
        if 'quake' in q:
            g = q.dropna(subset=['dvv_coda8']).groupby('quake')
            print(g.agg(n=('dvv_coda8', 'size'), coda8_median=('dvv_coda8', 'median'),
                        coda8_mad=('dvv_coda8', lambda v: 1.4826 * np.median(np.abs(v - v.median()))),
                        sd_median=('dvv_coda8_sd', 'median'), coda15_median=('dvv_coda15', 'median'),
                        joint_median=('dvv_joint', 'median')).round(4).to_string())
            tsp = F[F.band == '2-4'].groupby(['i', 'j']).dvv_joint.agg(np.ptp)
            print(f'joint dvv spread over tau (model error): median {tsp.median():.4f} %', flush=True)
        else:
            print(F[cols + ['band', 'tau']].round(4).to_string())


if __name__ == '__main__':
    main()
