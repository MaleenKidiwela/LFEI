#!/usr/bin/env python3
"""Repeating-earthquake catalog 2008-now at 56 stations (plan: plans/repeaters_2008_2026_plan.md, revised after review).

Inputs : data/sci/repeaters_2008_2026/ncedc_events.txt (NCSN M>=1.5, 8000 events), wf56/{evid}.mseed (origin -10..+60 s,
         from scripts/sci_dvv_deep_shallow_repdl.py with REP_ALL=1), data/sci/repeater_stations/final_stations.csv (56 sta).
Stages :
 load   one pass over events. Per station ONE band per event (HH > EH > SH; location with most components, ties lowest
        code). Each component: lowpass 40 Hz if sr > 100, Lanczos-interpolated onto a 100 Hz grid anchored exactly at
        origin - 10 s (no sub-sample offsets), gaps left NaN. Stored raw (demeaned) as float16 scaled by the trace peak
        (scale kept) -> arrays/{NET.STA}.npy (n_ev, ncomp, 7000), ncomp = 1 for vertical-only stations; meta band per
        event x station -> arrays/meta.npz.
 snr    per event x station, 1-12 Hz: S-window RMS (S-1 .. S+4 s) / median RMS of 1-s sub-windows of pre-P noise
        (0.5 s .. P-1.5 s). -> snr.npz
 pairs  catalog neighbours <= 5 km horiz, <= 5 km depth, |dM| <= 0.5 (legacy rule). Per station, 1-12 Hz, windows from
        Furlong 3-D model P/S times (tt3d.npz; event i's location, same window for both events), distance-scaled margins
        P - max(1, 0.03 r) .. S + max(5, 0.08 r); CC per component with lag +-1 s; also S-window CC (S-1 .. S+4).
        Both events must be gap-free in the window. Records band_i, band_j. -> pairs_cc.parquet
 cluster variants (connected components; a 'vote' = station with CC >= thr in the long window):
        legacy : the 9 legacy stations, CC >= thr at >= 2 stations, no SNR (reproduces the 2015-2026 catalog)
        fixed  : 'base 2008-now' stations only; eligible station = data in both, same band, SNR >= 5 both;
                 votes >= 2 AND votes >= 50 % of eligible; co-located sites count once (max CC)
        all56  : same as fixed with all 56 stations
        thr 0.95 (primary) and 0.90.  -> clusters.csv (one column per variant x thr)
 quality per cluster (fixed, 0.95) x station (all 56): events with data, eligible member pairs, pairs CC >= 0.9 and
        SNR >= 5, median CC, first/last usable event, bands -> cluster_station_quality.csv
 validate legacy-variant 2015-2026 vs data/sci/dvv_deep_shallow/rep/clusters.csv (pair recovery)
Usage: python -I scripts/sci_repeaters_2008_2026.py {load,snr,pairs,cluster,quality,validate,all} [--procs 12]
"""
import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, fftconvolve
from scipy.spatial import cKDTree

ROOT = '/home/seismic/LFE'
OUT = os.environ.get('REP2_OUT', f'{ROOT}/data/sci/repeaters_2008_2026')
ARR = f'{OUT}/arrays'
SR, NS, PRE = 100.0, 7000, 10.0
VP, VS = 6.0, 3.5
BANDS = ['HH', 'EH', 'SH']
LEGACY9 = ['BK.BRIC', 'BK.HAYF', 'NC.KMPB', 'NC.KMR', 'PB.B045', 'PB.B046', 'PB.B047', 'PB.B049', 'PB.B932']
COLOC = [('NC.KPP', 'NC.KPPB'), ('NC.KBS', 'NC.KBSB'), ('NC.KCPB', 'NC.KCPC'), ('PB.B933', 'NC.KTJ')]   # < 1 km apart
_G = {}


def stations():
    F = pd.read_csv(f'{ROOT}/data/sci/repeater_stations/final_stations.csv')
    return F


def catalog():
    d = pd.read_csv(f'{OUT}/ncedc_events.txt', sep='|')
    d.columns = [c.strip().lstrip('#') for c in d.columns]
    d['t'] = pd.to_datetime(d.Time)
    d['depth'] = d['Depth/km']
    return d.sort_values('t').reset_index(drop=True)


def check_align(c):
    M = np.load(f'{ARR}/meta.npz')
    assert np.array_equal(M['evid'], c.EventID.values), 'arrays/meta.npz events do not match the catalog order'
    return M


def ncomp_of(sta):
    """vertical-only NC short-period stations -> 1 component, else 3."""
    return 1 if sta in _G['zonly'] else 3


# ----------------------------------------------------------------------------------------------------------- load
def load_one(args):
    k, evid, t_origin = args
    from obspy import read, UTCDateTime
    f = f'{OUT}/wf56/{evid}.mseed'
    out = {}
    if not os.path.exists(f):
        return k, out
    try:
        st = read(f)
    except Exception:                                  # noqa: BLE001
        return k, out
    t0 = UTCDateTime(t_origin) - PRE
    by = {}
    for tr in st:
        ns = f'{tr.stats.network}.{tr.stats.station}'
        b = tr.stats.channel[:2]
        if ns not in _G['sta'] or b not in BANDS:
            continue
        by.setdefault((ns, b, tr.stats.location), []).append(tr)
    for ns in _G['sta']:
        cand = [(BANDS.index(b), -len({t.stats.channel[-1] for t in trs}), loc, b, trs)
                for (s, b, loc), trs in by.items() if s == ns]
        if not cand:
            continue
        _, _, loc, b, trs = sorted(cand, key=lambda x: (x[0], x[1], x[2]))[0]
        nc = ncomp_of(ns)
        A = np.full((nc, NS), np.nan, np.float32)
        for tr in trs:
            ci = {'Z': 0, 'N': 1, '1': 1, 'E': 2, '2': 2}.get(tr.stats.channel[-1])
            if ci is None or ci >= nc:
                continue
            tr = tr.copy()
            tr.data = tr.data.astype(np.float64)
            if tr.stats.npts < 10 or np.std(tr.data) == 0:
                continue
            if tr.stats.sampling_rate > SR:
                tr.filter('lowpass', freq=0.4 * SR, corners=6, zerophase=True)
            g0 = max(0, int(np.ceil((tr.stats.starttime - t0) * SR - 1e-6)))
            g1 = min(NS - 1, int(np.floor((tr.stats.endtime - t0) * SR + 1e-6)))
            if g1 - g0 < 50:
                continue
            tr.interpolate(SR, method='lanczos', a=20, starttime=t0 + g0 / SR, npts=g1 - g0 + 1)
            A[ci, g0:g0 + tr.stats.npts] = tr.data[:NS - g0]
        ok = np.isfinite(A).any(axis=1)
        if not ok.any():
            continue
        A[ok] -= np.nanmean(A[ok], axis=1, keepdims=True)
        out[ns] = (b, loc, A)
    return k, out


def stage_load(a):
    c = catalog()
    F = stations()
    os.makedirs(ARR, exist_ok=True)
    zonly = set(F.station[F.station.str.startswith('NC.') & ~F.station.isin(
        ['NC.KCT', 'NC.KHMB', 'NC.KMR', 'NC.KHBB', 'NC.KRP', 'NC.KCPB', 'NC.KMPB', 'NC.KCPC', 'NC.KTJ', 'NC.KZE'])])
    _G.update(sta=list(F.station), zonly=zonly)
    mm = {s: np.lib.format.open_memmap(f'{ARR}/{s}.npy', 'w+', np.float16, (len(c), ncomp_of(s), NS)) for s in F.station}
    for s in F.station:
        mm[s][:] = np.nan
    scale = np.full((len(c), len(F)), np.nan, np.float32)
    band = np.full((len(c), len(F)), '', 'U2')
    loc = np.full((len(c), len(F)), '', 'U2')
    jobs = list(zip(range(len(c)), c.EventID, c.Time))
    with Pool(a.procs) as p:
        for n, (k, out) in enumerate(p.imap_unordered(load_one, jobs, chunksize=8)):
            for s, (b, l, A) in out.items():
                j = _G['sta'].index(s)
                sc = np.nanmax(np.abs(A))
                if not np.isfinite(sc) or sc == 0:
                    continue
                mm[s][k] = (A / sc).astype(np.float16)
                scale[k, j], band[k, j], loc[k, j] = sc, b, l
            if n % 500 == 0:
                print(f'load {n}/{len(c)}', flush=True)
    for s in mm.values():
        s.flush()
    np.savez(f'{ARR}/meta.npz', sta=np.array(_G['sta']), zonly=np.array(sorted(zonly)), evid=c.EventID.values,
             scale=scale, band=band, loc=loc)
    have = (band != '')
    print(pd.Series(have.sum(0), index=_G['sta']).to_string(), flush=True)


# ------------------------------------------------------------------------------------------------------- helpers
def filt(X, f1=1.0, f2=12.0):
    sos = butter(4, [f1, f2], btype='band', fs=SR, output='sos')
    return sosfiltfilt(sos, X, axis=-1)


def sta_xy():
    F = stations()
    return dict(zip(F.station, zip(F.lat, F.lon)))


def hyp_dist(c, la, lo):
    h = np.hypot((c.Latitude.values - la) * 111.195, (c.Longitude.values - lo) * 111.195 * np.cos(np.radians(40.3)))
    return np.hypot(h, c.depth.values)


def times(c, s):
    """(P, S) seconds after window start for station s: Furlong 3-D model (tt3d.npz from scripts/sci_repeaters_tt3d.py),
    plus homogeneous 6.0/3.5 km/s (legacy windows) and hypocentral distance r."""
    r = hyp_dist(c, *sta_xy()[s])
    T = np.load(f'{OUT}/tt3d.npz', allow_pickle=True)
    assert np.array_equal(T['evid'], c.EventID.values), 'tt3d.npz event order differs from catalog'
    k = list(T['sta']).index(s)
    return PRE + T['tp'][:, k].astype(float), PRE + T['ts'][:, k].astype(float), PRE + r / VP, PRE + r / VS, r


def load_station(s):
    """1-12 Hz filtered float32 array (n_ev, ncomp, NS) for station s; NaN where missing (gaps kept NaN)."""
    A = np.load(f'{ARR}/{s}.npy', mmap_mode='r')
    X = np.asarray(A, dtype=np.float32)
    nan = ~np.isfinite(X)
    Y = filt(np.where(nan, 0.0, X)).astype(np.float32)
    from scipy.ndimage import binary_dilation
    st = np.zeros((1, 1, 401), bool); st[0, 0, :] = True             # +-2 s: filter leakage next to zero-filled gaps
    Y[binary_dilation(nan, structure=st)] = np.nan
    return Y


def cc_lag(a, b, maxlag):
    n = len(a) - 2 * maxlag
    r = a[maxlag:maxlag + n]
    r = r - r.mean()
    rn = np.linalg.norm(r) + 1e-20
    num = fftconvolve(b, r[::-1], mode='valid')
    c1 = np.concatenate([[0.0], np.cumsum(b)])
    c2 = np.concatenate([[0.0], np.cumsum(b * b)])
    S1 = c1[n:] - c1[:-n]
    S2 = c2[n:] - c2[:-n]
    var = np.clip(S2 - S1 ** 2 / n, 1e-30, None)
    v = num / (rn * np.sqrt(var))
    k = int(np.argmax(v))
    return float(v[k]), k - maxlag


# ----------------------------------------------------------------------------------------------------------- snr
def stage_snr(a):
    c = catalog()
    M = check_align(c)
    xy = sta_xy()
    SNR = np.full((len(c), len(M['sta'])), np.nan, np.float32)
    for j, s in enumerate(M['sta']):
        Y = load_station(s)
        P, S, _, _, r = times(c, s)
        for k in np.where(M['band'][:, j] != '')[0]:
            if not (np.isfinite(P[k]) and np.isfinite(S[k])):
                continue
            s0, s1 = int((S[k] - 1) * SR), int((S[k] + 4) * SR)
            n0, n1 = int(0.5 * SR), int((P[k] - 1.5) * SR)
            if s1 > NS or n1 - n0 < 200:
                continue
            x = Y[k]
            okc = np.isfinite(x[:, s0:s1]).all(axis=1)
            if not okc.any():
                continue
            sig = x[okc, s0:s1]
            nz = x[okc, n0:n1]
            subs = [np.sqrt(np.nanmean(nz[:, m:m + 100] ** 2)) for m in range(0, nz.shape[1] - 99, 50)
                    if np.isfinite(nz[:, m:m + 100]).all()]
            if len(subs) < 3:
                continue
            SNR[k, j] = np.sqrt(np.mean(sig ** 2)) / max(np.median(subs), 1e-20)
        print('snr', s, f'median {np.nanmedian(SNR[:, j]):.1f}', flush=True)
    np.savez(f'{OUT}/snr.npz', snr=SNR, sta=M['sta'])


# --------------------------------------------------------------------------------------------------------- pairs
def candidate_pairs(c):
    x = (c.Longitude.values + 124) * 111.195 * np.cos(np.radians(40.3))
    y = (c.Latitude.values - 40.3) * 111.195
    pr = cKDTree(np.c_[x, y]).query_pairs(5.0, output_type='ndarray')
    i, j = pr[:, 0], pr[:, 1]
    ok = (np.abs(c.depth.values[i] - c.depth.values[j]) <= 5) & (np.abs(c.Magnitude.values[i] - c.Magnitude.values[j]) <= 0.5)
    i, j = np.minimum(i[ok], j[ok]), np.maximum(i[ok], j[ok])
    return i, j


def pair_job(idx):
    Y, P, S, R, I, J = _G['Y'], _G['P'], _G['S'], _G['R'], _G['I'], _G['J']
    PL, SL = _G['PL'], _G['SL']
    ml = int(1.0 * SR)
    out = []
    for q in idx:
        i, j = I[q], J[q]
        w0 = int((P[i] - max(1.0, 0.03 * R[i])) * SR)
        w1 = int((S[i] + max(5.0, 0.08 * R[i])) * SR)
        s0, s1 = int((S[i] - 1.0) * SR), int((S[i] + 4.0) * SR)
        if not (np.isfinite(P[i]) and np.isfinite(S[i])) or w0 - ml < 0 or w1 + ml > NS:
            continue
        L0, L1 = int((PL[i] - 1.0) * SR), int((SL[i] + 5.0) * SR)   # legacy window P-1 .. S+5, homogeneous (validation)
        cc, lags, ccS, ccL = [np.nan] * 3, [], [], []
        for ci in range(Y.shape[1]):
            a, b = Y[i, ci, w0 - ml:w1 + ml], Y[j, ci, w0 - ml:w1 + ml]
            if not (np.isfinite(a).all() and np.isfinite(b).all()) or not (a.any() and b.any()):
                continue
            v, L = cc_lag(a.astype(np.float64), b.astype(np.float64), ml)
            cc[ci] = v
            lags.append(L)
            a2, b2 = Y[i, ci, s0 - ml:s1 + ml], Y[j, ci, s0 - ml:s1 + ml]
            ccS.append(cc_lag(a2.astype(np.float64), b2.astype(np.float64), ml)[0])
            if L0 - ml >= 0 and L1 + ml <= NS:
                a3, b3 = Y[i, ci, L0 - ml:L1 + ml], Y[j, ci, L0 - ml:L1 + ml]
                ccL.append(cc_lag(a3.astype(np.float64), b3.astype(np.float64), ml)[0])
        if lags:
            out.append((q, float(np.nanmean(cc)), cc[0], cc[1], cc[2], float(np.mean(ccS)),
                        float(np.mean(ccL)) if ccL else np.nan, float(np.median(lags)) / SR, len(lags)))
    return out


def stage_pairs(a):
    c = catalog()
    M = check_align(c)
    xy = sta_xy()
    I, J = candidate_pairs(c)
    print(len(I), 'candidate pairs', flush=True)
    rows = []
    for jj, s in enumerate(M['sta']):
        has = M['band'][:, jj] != ''
        q = np.where(has[I] & has[J])[0]
        if not len(q):
            continue
        P, S, PL, SL, r = times(c, s)
        _G.update(Y=load_station(s), P=P, S=S, PL=PL, SL=SL, R=r, I=I, J=J)
        with Pool(a.procs) as p:
            res = [x for chunk in p.imap_unordered(pair_job, np.array_split(q, max(1, len(q) // 2000)))
                   for x in chunk]
        if res:
            D = pd.DataFrame(res, columns=['q', 'cc', 'ccZ', 'cc1', 'cc2', 'ccS', 'ccL', 'lag', 'ncomp'])
            D['i'], D['j'], D['sta'] = I[D.q], J[D.q], s
            D['band_i'], D['band_j'] = M['band'][D.i, jj], M['band'][D.j, jj]
            D['loc_i'], D['loc_j'] = M['loc'][D.i, jj], M['loc'][D.j, jj]     # flag (e.g. BK.JCC '' -> '00' in 2010-08)
            rows.append(D.drop(columns='q'))
        print('pairs', s, len(q), 'with data;', len(res), 'measured; cc>=0.95:',
              int((rows[-1].cc >= 0.95).sum()) if res else 0, flush=True)
    D = pd.concat(rows, ignore_index=True)
    sn = np.load(f'{OUT}/snr.npz')
    col = {s: k for k, s in enumerate(sn['sta'])}
    jj = D.sta.map(col).values
    D['snr_i'], D['snr_j'] = sn['snr'][D.i.values, jj], sn['snr'][D.j.values, jj]
    D.to_parquet(f'{OUT}/pairs_cc.parquet', index=False)


# ------------------------------------------------------------------------------------------------------ clusters
def votes(D, thr, sta_set, snr_min, frac, coloc=True, col='cc'):
    """pair table -> boolean series per (i, j): repeater?  col: 'cc' (distance-scaled window) or 'ccL' (legacy)."""
    E = D[D.sta.isin(sta_set) & D[col].notna()].copy()
    E['cc'] = E[col]
    if snr_min is not None:
        E = E[(E.band_i == E.band_j) & (E.snr_i >= snr_min) & (E.snr_j >= snr_min)]
    if coloc:
        m = {b: a_ for a_, b in COLOC}
        E['site'] = E.sta.map(lambda s: m.get(s, s))
        E = E.sort_values('cc').drop_duplicates(['i', 'j', 'site'], keep='last')
    E['v'] = E.cc >= thr
    g = E.groupby(['i', 'j']).agg(n_el=('v', 'size'), n_v=('v', 'sum'))
    ok = g.n_v >= 2
    if frac:
        ok &= g.n_v >= frac * g.n_el
    return g, ok


def components(n, pairs):
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    i, j = np.array([p[0] for p in pairs], int), np.array([p[1] for p in pairs], int)
    M = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    _, lab = connected_components(M, directed=False)
    sizes = np.bincount(lab)
    return np.where(sizes[lab] >= 2, lab, -1)


def stage_cluster(a):
    c = catalog()
    D = pd.read_parquet(f'{OUT}/pairs_cc.parquet')
    F = stations()
    base = list(F.station[F.stage.str.startswith('base')])
    C = c[['EventID', 'Time', 'Latitude', 'Longitude', 'depth', 'Magnitude']].copy()
    V = {'legacy': (LEGACY9, None, 0, False, 'ccL'), 'fixed': (base, 5.0, 0.5, True, 'cc'),
         'all56': (list(F.station), 5.0, 0.5, True, 'cc')}
    rows = []
    for name, (ss, snr_min, frac, coloc, col_) in V.items():
        for thr in (0.95, 0.90):
            g, ok = votes(D, thr, ss, snr_min, frac, coloc, col_)
            pr = list(g.index[ok.values])
            lab = components(len(c), pr) if pr else np.full(len(c), -1)
            col = f'{name}_{int(thr * 100)}'
            C[col] = lab
            n_ev = int((lab >= 0).sum())
            yrs = pd.Series(c.t.dt.year[lab >= 0]).value_counts().sort_index()
            rows.append(dict(variant=col, repeater_pairs=len(pr), clusters=len(set(lab[lab >= 0])), events=n_ev,
                             **{f'ev_{y}': int(yrs.get(y, 0)) for y in range(2008, 2027)}))
            print(col, rows[-1]['repeater_pairs'], 'pairs', rows[-1]['clusters'], 'clusters', n_ev, 'events', flush=True)
    C.to_csv(f'{OUT}/clusters.csv', index=False)
    pd.DataFrame(rows).to_csv(f'{OUT}/cluster_variants.csv', index=False)


# ------------------------------------------------------------------------------------------------------- quality
def stage_quality(a):
    c = catalog()
    C = pd.read_csv(f'{OUT}/clusters.csv')
    D = pd.read_parquet(f'{OUT}/pairs_cc.parquet')
    M = check_align(c)
    lab = C['fixed_95'].values
    D = D[(lab[D.i] >= 0) & (lab[D.i] == lab[D.j])].copy()
    D['cl'] = lab[D.i]
    D['good'] = (D.cc >= 0.9) & (D.snr_i >= 5) & (D.snr_j >= 5) & (D.band_i == D.band_j)
    rows = []
    for (cl, s), g in D.groupby(['cl', 'sta']):
        gg = g[g.good]
        ev = np.unique(np.r_[gg.i, gg.j]) if len(gg) else np.array([], int)
        jj = list(M['sta']).index(s)
        mem = np.where(lab == cl)[0]
        rows.append(dict(cluster=cl, station=s, n_members=len(mem), n_with_data=int((M['band'][mem, jj] != '').sum()),
                         n_pairs=len(g), n_good_pairs=len(gg), median_cc=float(g.cc.median()),
                         first=str(c.t[ev].min())[:10] if len(ev) else '', last=str(c.t[ev].max())[:10] if len(ev) else '',
                         span_yr=float((c.t[ev].max() - c.t[ev].min()).days / 365.25) if len(ev) else 0.0,
                         bands='/'.join(sorted(set(M['band'][mem, jj]) - {''}))))
    Q = pd.DataFrame(rows)
    Q.to_csv(f'{OUT}/cluster_station_quality.csv', index=False)
    print(Q.groupby('station').agg(clusters_good=('n_good_pairs', lambda x: int((x > 0).sum())),
                                   median_span=('span_yr', 'median')).sort_values('clusters_good', ascending=False).to_string())


# ------------------------------------------------------------------------------------------------------ validate
def stage_validate(a):
    """legacy rule (9 stations, ccL >= 0.95 at >= 2, no SNR) on pairs whose BOTH events are in the old 2015-2026 candidate
    set, vs the old catalog. Differences left: loader (Lanczos grid, all sample rates, gaps) - not the rule or event set."""
    c = catalog()
    D = pd.read_parquet(f'{OUT}/pairs_cc.parquet')
    oldall = pd.read_csv(f'{ROOT}/data/sci/dvv_deep_shallow/rep/clusters.csv')
    old = oldall[oldall.cl95 >= 0]
    inold = c.EventID.isin(oldall.EventID).values
    E = D[inold[D.i.values] & inold[D.j.values]]
    g, ok = votes(E, 0.95, LEGACY9, None, 0, False, 'ccL')
    lab = components(len(c), list(g.index[ok.values]))
    eid = c.EventID.values
    newp = {(min(eid[i], eid[j]), max(eid[i], eid[j])) for cl in set(lab[lab >= 0])
            for i in np.where(lab == cl)[0] for j in np.where(lab == cl)[0] if i < j}
    op = {(min(x, y), max(x, y)) for _, gg in old.groupby('cl95') for x in gg.EventID for y in gg.EventID if x < y}
    ev_new = set(eid[lab >= 0])
    print(f'old: {old.cl95.nunique()} clusters, {len(old)} events, {len(op)} same-cluster pairs')
    print(f'new (legacy rule, same events): {len(set(lab[lab >= 0]))} clusters, {len(ev_new)} events, {len(newp)} pairs')
    print(f'old pairs recovered {len(op & newp)} ({100 * len(op & newp) / max(1, len(op)):.1f} %); new pairs not in old '
          f'{len(newp - op)}; old repeater events found {len(set(old.EventID) & ev_new)}/{len(old)}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['load', 'snr', 'pairs', 'cluster', 'quality', 'validate', 'all'])
    ap.add_argument('--procs', type=int, default=12)
    a = ap.parse_args()
    for s, f in [('load', stage_load), ('snr', stage_snr), ('pairs', stage_pairs), ('cluster', stage_cluster),
                 ('quality', stage_quality), ('validate', stage_validate)]:
        if a.stage in (s, 'all'):
            f(a)


if __name__ == '__main__':
    main()
