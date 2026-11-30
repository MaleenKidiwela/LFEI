#!/usr/bin/env python3
"""Repeater 4-D tomography, resolution-matched (plans/repeater_timelapse_inversion_plan_v2.md; Fable plan review and
code review 2026-11-28, all MUST items applied).

Data: within-family pair delays (direct.parquet, 2-8 Hz, CC >= 0.9, not edge; P = Z, S = median of horizontals;
vertical-only S dropped). Pair cleaning: per pair Huber fit d = dt0 + g.dx + s*T (P+S shared), datum dropped if
|r| > max(15 ms, 5 MAD) (cycle skips; needs >= 6 data, else kept).
Closure: per family x station x phase connected component: event delays tau = N+ A'W d (sum-zero), C = N+;
C_tot = C + sig_e^2 (I - 11'/n); whitened with the n-1 non-null eigenvectors (W 1 = 0: family offset drops out).
Joint system (P and S together), event k of family f at station s, phase ph:
  tau = dt0_k + g_ks^ph . dx_k + A_{s,ph}(e_k) + O_{s,ph}(era_ks) + sum_b 10*T_fsb^ph * m_{b,ph}(e_k)
  A ms (station x phase x epoch), O ms (response-era offset; first era of each station-phase = 0),
  m % slowness (block x phase x epoch; m > 0 = slower, dv/v = -m), T_fsb = 3-D ray time (s) in block b.
  Epochs: boundaries at the 6 big quakes. Blocks: West (lon < -124.6) / Cape (-124.6..-124.2) / EastN, EastS
  (lon >= -124.2, split 40.35 N) x layers 5-15, 15-45 km; 0-5 km left to the station terms.
Station-phase set: only (sta, ph) with >= NMIN events in every epoch and an epoch graph connected by same-era groups.
Gauges (constraint rows, weight WC): per family sum dt0 = 0, sum dx = 0; per station-phase and block-phase sum over
epochs = 0 (all values relative to the time mean; R_diag ceiling (nep-1)/nep); per epoch the 4 station x event modes
sum_{s,ph} A v = 0, v in {1, gx, gy, gz} (reference gradients). Priors: A, O sd PRIOR_A ms; m sd PRIOR_M %;
event terms weak. Dense Cholesky; formal covariance, resolution R = N^-1 G'G (chi scaled with dof = rows - tr R).
Tests: family Poisson bootstrap; placebo epoch boundaries; raw-level injections through cleaning + closure +
inversion with gauge-comparable truth and resolution-filtered truth; sensitivity runs.
Usage: python -I scripts/sci_repeater_4d.py [main|all] [procs]      env R4D_OUT (default data/sci/repeater_4d)
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')          # shared machine: one BLAS thread per worker
import json
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import scipy.linalg as sla
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

R = '/home/seismic/LFE'
DL = f'{R}/data/sci/repeater_delays'
OUT = os.environ.get('R4D_OUT', f'{R}/data/sci/repeater_4d')
STEPS = {'2010 M6.5': '2010-01-10 00:27', '2014 M6.8': '2014-03-10 05:18', '2019 M5.6': '2019-06-23 03:53',
         '2021 M6.2': '2021-12-20 20:10', '2022 M6.4': '2022-12-20 10:34', '2024 M7.0': '2024-12-05 18:44'}
T_START, T_END = '2008-01-01', '2026-11-28'
SIG_FLOOR = 1.0
SIG_E0 = 1.0
PRIOR_A = 20.0
PRIOR_M = 0.1
PRIOR_EV = (1e4, 300.0)   # dt0 ms (|dt0| up to ~900 ms), dx m (rms 25 m; >= 300 m keeps station/block shifts < 0.1 sd)
WC = 1e2
NMIN = 5
BLOCK_LAYERS = [(5, 15), (15, 45)]
REGIONS = ['West', 'Cape', 'EastN', 'EastS']
NB = len(REGIONS) * len(BLOCK_LAYERS)
BLOCKS = [f'{r}_{a}-{b}' for r in REGIONS for a, b in BLOCK_LAYERS]
_G = {}


# ----------------------------------------------------------------------------------------------- data
def catalog():
    C = pd.read_csv(f'{R}/data/sci/repeaters_2008_2026/clusters.csv')
    C['t'] = pd.to_datetime(C.Time)
    return C.sort_values('t').reset_index(drop=True)


def region_of(lon, lat):
    return np.where(lon < -124.6, 0, np.where(lon < -124.2, 1, np.where(lat >= 40.35, 2, 3)))


def block_times(fam_set):
    rc = pd.read_parquet(f'{OUT}/rays_cells.parquet')
    rc = rc[rc.fam_set == fam_set]
    reg = region_of(rc.lon.values, rc.lat.values)
    lay = np.full(len(rc), -1)
    for k, (a, b) in enumerate(BLOCK_LAYERS):
        lay[(rc.zc.values >= a) & (rc.zc.values < b)] = k
    rc = rc.assign(b=np.where(lay >= 0, reg * len(BLOCK_LAYERS) + lay, -1))
    W = rc[rc.b >= 0].pivot_table(index=['family', 'sta', 'phase'], columns='b', values='t_s', aggfunc='sum', fill_value=0)
    W = W.reindex(columns=range(NB), fill_value=0)
    # rays that never reach 5 km depth have no block time but still carry station-term information
    allk = rc.groupby(['family', 'sta', 'phase']).size().index
    W = W.reindex(allk, fill_value=0)
    return W, rc


def load_pairs(fam_set='fixed_95', band='2-8', same_era=False, tmin=None):
    d = pd.read_parquet(f'{DL}/direct.parquet', columns=['i', 'j', 'sta', 'comp', 'phase', 'band', 'delay_ms', 'cc',
                                                           'sigma_ms', 'edge', 'era_i', 'era_j'])
    d = d[(d.band == band) & (d.cc >= 0.9) & (~d.edge)]
    if same_era:
        d = d[d.era_i == d.era_j]
    P = d[(d.phase == 'P') & (d.comp == 0)][['i', 'j', 'sta', 'delay_ms', 'sigma_ms', 'era_i', 'era_j']].assign(phase='P')
    S = d[(d.phase == 'S') & (d.comp > 0)].groupby(['i', 'j', 'sta'], as_index=False).agg(
        delay_ms=('delay_ms', 'median'), sigma_ms=('sigma_ms', 'median'), era_i=('era_i', 'first'),
        era_j=('era_j', 'first')).assign(phase='S')
    D = pd.concat([P, S], ignore_index=True)
    pp = pd.read_parquet(f'{DL}/pairs.parquet')
    pp = pp[pp.within95].assign(family=lambda x: x.cl95) if fam_set == 'fixed_95' else pp[pp.cl90 >= 0].assign(family=lambda x: x.cl90)
    D = D.merge(pp[['i', 'j', 'family']], on=['i', 'j'])
    if tmin is not None:
        t = _G['t_ev']
        D = D[(t[D.i.values] >= np.datetime64(pd.Timestamp(tmin))) & (t[D.j.values] >= np.datetime64(pd.Timestamp(tmin)))]
    T = _G['T']
    col = _G['col']
    k = D.sta.map(col).values
    isP = (D.phase == 'P').values
    D['T_s'] = np.where(isP, T['tp'][D.i.values, k], T['ts'][D.i.values, k])
    G = np.where(isP[:, None], T['gp'][D.i.values, k], T['gs'][D.i.values, k])
    D['gx'], D['gy'], D['gz'] = G[:, 0], G[:, 1], G[:, 2]
    D = D[np.isfinite(D.T_s) & np.isfinite(G).all(1)].reset_index(drop=True)
    return D


def huber(A, y, w0, k=1.5):
    w = w0.copy()
    for _ in range(8):
        sw = np.sqrt(w)
        m = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)[0]
        r = y - A @ m
        s = 1.4826 * np.median(np.abs(r) * np.sqrt(w0)) + 1e-6
        w = w0 * np.minimum(1.0, k / np.maximum(np.abs(r) * np.sqrt(w0) / s, 1e-9))
    return r


def clean(D, delay):
    keep = np.ones(len(D), bool)
    for _, idx in D.groupby(['i', 'j']).indices.items():
        if len(idx) < 6:
            continue
        q = D.iloc[idx]
        A = np.c_[np.ones(len(q)), q.gx.values, q.gy.values, q.gz.values, q.T_s.values]
        r = huber(A, delay[idx], 1.0 / (q.sigma_ms.values ** 2 + SIG_FLOOR ** 2))
        mad = 1.4826 * np.median(np.abs(r))
        keep[idx[np.abs(r) > max(15.0, 5 * mad)]] = False
    return keep


def closure(D, delay, keep):
    out = []
    Dk = D[keep]
    dk = delay[keep]
    for (f, s, ph), idx in Dk.groupby(['family', 'sta', 'phase']).indices.items():
        q = Dk.iloc[idx]
        ev, inv = np.unique(np.r_[q.i.values, q.j.values], return_inverse=True)
        era = np.zeros(len(ev), int)
        era[inv] = np.r_[q.era_i.values, q.era_j.values]
        a, b = inv[:len(q)], inv[len(q):]
        n = len(ev)
        nc, lab = connected_components(sp.coo_matrix((np.ones(len(q)), (a, b)), shape=(n, n)), directed=False)
        w = 1.0 / (q.sigma_ms.values ** 2 + SIG_FLOOR ** 2)
        y = dk[idx]
        for c in range(nc):
            sel_e = np.flatnonzero(lab == c)
            if len(sel_e) < 2:
                continue
            loc = -np.ones(n, int); loc[sel_e] = np.arange(len(sel_e))
            spc = lab[a] == c
            A = np.zeros((spc.sum(), len(sel_e)))
            A[np.arange(spc.sum()), loc[b[spc]]] = 1
            A[np.arange(spc.sum()), loc[a[spc]]] = -1
            Ninv = np.linalg.pinv((A * w[spc, None]).T @ A, rcond=1e-10)
            tau = Ninv @ (A.T @ (w[spc] * y[spc]))
            out.append(dict(family=int(f), sta=s, phase=ph, ev=ev[sel_e], era=era[sel_e], tau=tau, C=Ninv))
    return out


# ----------------------------------------------------------------------------------------------- system
def epochs_of(t, bounds):
    return np.searchsorted(np.array([pd.Timestamp(b).value for b in bounds]), t.astype('datetime64[ns]').astype(np.int64),
                           side='right')


def station_set(groups, bounds, nmin=NMIN, ep_needed=None):
    """(sta, ph) keys with >= nmin events in every needed epoch and an epoch graph connected via same-era groups."""
    nep = len(bounds) + 1
    ep_needed = list(range(nep)) if ep_needed is None else ep_needed
    ep = epochs_of(_G['t_ev'], bounds)
    cnt, edges = {}, {}
    for g in groups:
        k = (g['sta'], g['phase'])
        e = ep[g['ev']]
        cnt.setdefault(k, np.zeros(nep, int))
        np.add.at(cnt[k], e, 1)
        for er in np.unique(g['era']):
            u = np.unique(e[g['era'] == er])
            for x in u[1:]:
                edges.setdefault(k, set()).add((u[0], x))
    keys = []
    for k, c in cnt.items():
        if not (c[ep_needed] >= nmin).all():
            continue
        E = edges.get(k, set())
        A = np.zeros((nep, nep))
        for a, b in E:
            A[a, b] = A[b, a] = 1
        sub = A[np.ix_(ep_needed, ep_needed)]
        if connected_components(sp.csr_matrix(sub), directed=False)[0] == 1:
            keys.append(k)
    return sorted(keys)


def layout(groups, keys, nep, with_blocks=True):
    ev = np.unique(np.concatenate([g['ev'] for g in groups]))
    L = dict(ev=ev, evcol={e: 4 * k for k, e in enumerate(ev)}, nep=nep, keys=list(keys))
    o = 4 * len(ev)
    L['stcol'] = {}
    for k in keys:
        L['stcol'][k] = o; o += nep
    eras = {}
    for g in groups:
        eras.setdefault((g['sta'], g['phase']), set()).update(g['era'].tolist())
    L['ecol'] = {}
    for k in keys:
        for er in sorted(eras.get(k, []))[1:]:          # first era of each station-phase = reference (0)
            L['ecol'][(k[0], k[1], er)] = o; o += 1
    L['bcol'] = {}
    if with_blocks:
        for b in range(NB):
            for ph in 'PS':
                L['bcol'][(b, ph)] = o; o += nep
    L['n'] = o
    return L


def unwhitened_rows(groups, L, ep_ev, Tb):
    rows, cols, vals, taus = [], [], [], []
    r0 = 0
    Gr = {'P': _G['T']['gp'], 'S': _G['T']['gs']}
    for g in groups:
        tb = Tb[(g['family'], g['sta'], g['phase'])]
        ks = (g['sta'], g['phase'])
        for k, e in enumerate(g['ev']):
            r = r0 + k
            c = L['evcol'][e]
            gg = Gr[g['phase']][e, _G['col'][g['sta']]]
            rows += [r] * 5; cols += [c, c + 1, c + 2, c + 3, L['stcol'][ks] + ep_ev[e]]
            vals += [1.0, gg[0], gg[1], gg[2], 1.0]
            ec = L['ecol'].get((g['sta'], g['phase'], g['era'][k]))
            if ec is not None:
                rows.append(r); cols.append(ec); vals.append(1.0)
            if L['bcol']:
                for b in np.flatnonzero(tb > 0):
                    rows.append(r); cols.append(L['bcol'][(b, g['phase'])] + ep_ev[e]); vals.append(10.0 * tb[b])
        taus.append(g['tau'])
        r0 += len(g['ev'])
    U = sp.csr_matrix((vals, (rows, cols)), shape=(r0, L['n']))
    assert np.isfinite(U.data).all()
    return U, np.concatenate(taus)


def whitening(groups, sig_e):
    rows, cols, vals, wgid = [], [], [], []
    r0 = c0 = 0
    for gi, g in enumerate(groups):
        n = len(g['ev'])
        Ct = g['C'] + sig_e[g['phase']] ** 2 * (np.eye(n) - 1.0 / n)
        lam, V = np.linalg.eigh(Ct)
        keep = (lam > 1e-9 * lam.max()) & (np.abs(V.sum(0)) / np.sqrt(n) < 0.99)
        Wg = (V[:, keep] / np.sqrt(lam[keep])).T
        rr, cc = np.nonzero(np.ones_like(Wg, bool))
        rows += list(r0 + rr); cols += list(c0 + cc); vals += list(Wg[rr, cc])
        wgid += [gi] * Wg.shape[0]
        r0 += Wg.shape[0]; c0 += n
    return sp.csr_matrix((vals, (rows, cols)), shape=(r0, c0)), np.array(wgid)


def constraints(L, fam_of_ev):
    rows = []
    nep = L['nep']
    fams = {}
    for e in L['ev']:
        fams.setdefault(fam_of_ev[e], []).append(L['evcol'][e])
    for cs in fams.values():
        for q in range(4):
            rows.append({c + q: 1.0 for c in cs})
    for c in list(L['stcol'].values()) + list(L['bcol'].values()):
        rows.append({c + e: 1.0 for e in range(nep)})
    ref = {'P': np.nanmedian(_G['T']['gp'], 0), 'S': np.nanmedian(_G['T']['gs'], 0)}
    for e in range(nep):
        for q in range(4):
            rows.append({c + e: (1.0 if q == 0 else ref[ph][_G['col'][s]][q - 1] / 0.2) for (s, ph), c in L['stcol'].items()})
    ri, ci, vi = [], [], []
    for k, r in enumerate(rows):
        for c, v in r.items():
            ri.append(k); ci.append(c); vi.append(v)
    return sp.csr_matrix((vi, (ri, ci)), shape=(len(rows), L['n']))


def prior_diag(L, prior_m=PRIOR_M):
    p = np.zeros(L['n'])
    for c in L['evcol'].values():
        p[c] = 1 / PRIOR_EV[0] ** 2; p[c + 1:c + 4] = 1 / PRIOR_EV[1] ** 2
    for c in L['stcol'].values():
        p[c:c + L['nep']] = 1 / PRIOR_A ** 2
    for c in L['ecol'].values():
        p[c] = 1 / PRIOR_A ** 2
    for c in L['bcol'].values():
        p[c:c + L['nep']] = 1 / prior_m ** 2
    return p


def solve(G, d, Cn, pd_, roww=None, want_cov=False):
    Gw = G if roww is None else sp.diags(np.sqrt(roww)) @ G
    dw = d if roww is None else np.sqrt(roww) * d
    GtG = (Gw.T @ Gw).toarray()
    N = GtG + WC ** 2 * (Cn.T @ Cn).toarray() + np.diag(pd_)
    cf = sla.cho_factor(N, lower=True, check_finite=False)
    m = sla.cho_solve(cf, Gw.T @ dw, check_finite=False)
    if not want_cov:
        return m, None, None
    Ninv = sla.cho_solve(cf, np.eye(N.shape[0]), check_finite=False)
    return m, Ninv, GtG


# ----------------------------------------------------------------------------------------------- one full inversion
def prepare(fam_set='fixed_95', band='2-8', delay_add=None, families=None, drop_sta=(), same_era=False, tmin=None):
    D = load_pairs(fam_set, band, same_era, tmin)
    if families is not None:
        D = D[D.family.isin(families)].reset_index(drop=True)
    if drop_sta:
        D = D[~D.sta.isin(drop_sta)].reset_index(drop=True)
    delay = D.delay_ms.values + (0 if delay_add is None else delay_add(D, _G['t_ev']))
    keep = clean(D, delay)
    return D, closure(D, delay, keep), keep


def invert(groups, keys, bounds, fam_of_ev, with_blocks=True, sig_e=None, iters=5, want_cov=True,
           fam_set='fixed_95', prior_m=PRIOR_M, verbose=False):
    ks = set(keys)
    Tb = _G['Tb'][fam_set]
    n0 = len(groups)
    groups = [g for g in groups if (g['sta'], g['phase']) in ks]
    n1 = len(groups)
    groups = [g for g in groups if (g['family'], g['sta'], g['phase']) in Tb]
    if verbose:
        print(f'  groups: {n0} -> {n1} in station-phase set -> {len(groups)} with rays', flush=True)
    nep = len(bounds) + 1
    ep_ev = epochs_of(_G['t_ev'], bounds)
    L = layout(groups, keys, nep, with_blocks)
    U, tau = unwhitened_rows(groups, L, ep_ev, Tb)
    Cn = constraints(L, fam_of_ev)
    pd_ = prior_diag(L, prior_m)
    sig_e = dict(sig_e or {'P': SIG_E0, 'S': SIG_E0})
    for it in range(iters):
        W, wgid = whitening(groups, sig_e)
        G, d = W @ U, W @ tau
        m, Ninv, GtG = solve(G, d, Cn, pd_, want_cov=want_cov or it < iters - 1)
        r = d - G @ m
        trR = float(np.einsum('ij,ji->', Ninv, GtG)) if Ninv is not None else 0.0
        ph_row = np.array([groups[k]['phase'] for k in wgid])
        f = (len(d) - trR) / len(d)
        chi = {ph: float(np.mean(r[ph_row == ph] ** 2) / f) for ph in 'PS'}
        if it < iters - 1:
            sig_e = {ph: float(np.clip(sig_e[ph] * np.sqrt(chi[ph]), 0.1, 20)) for ph in 'PS'}
    fam_row = np.array([groups[k]['family'] for k in wgid])
    return dict(m=m, Ninv=Ninv, GtG=GtG, L=L, chi=chi, sig_e=sig_e, G=G, d=d, Cn=Cn, pd=pd_, fam_row=fam_row,
                nrows=len(d), trR=trR, rss=float(np.sum(r ** 2)), ngroups=len(groups))


def col_index(L, kind, name, ph, e):
    if kind == 'station':
        return L['stcol'][(name, ph)] + e
    return L['bcol'][(BLOCKS.index(name), ph)] + e


def table(res, scale_cov=True):
    L, m = res['L'], res['m']
    chi = max(1.0, (res['chi']['P'] + res['chi']['S']) / 2) if scale_cov else 1.0
    have = res['Ninv'] is not None
    sd = np.sqrt(np.clip(np.diag(res['Ninv']), 0, None) * chi) if have else np.full(len(m), np.nan)
    Rd = np.einsum('ij,ji->i', res['Ninv'], res['GtG']) if have else np.full(len(m), np.nan)
    rows = []
    for (s, ph), c in L['stcol'].items():
        for e in range(L['nep']):
            rows.append(('station', s, ph, e, m[c + e], sd[c + e], Rd[c + e]))
    for (b, ph), c in L['bcol'].items():
        for e in range(L['nep']):
            rows.append(('block', BLOCKS[b], ph, e, m[c + e], sd[c + e], Rd[c + e]))
    return pd.DataFrame(rows, columns=['kind', 'name', 'phase', 'epoch', 'est', 'sd', 'R_diag'])


def steps_table(res, B=None):
    """Contrasts m(e+1) - m(e) with formal sd (full covariance) and bootstrap sd."""
    L, m, Ni = res['L'], res['m'], res['Ninv']
    chi = max(1.0, (res['chi']['P'] + res['chi']['S']) / 2)
    rows = []
    items = [('station', s, ph, c) for (s, ph), c in L['stcol'].items()] + \
            [('block', BLOCKS[b], ph, c) for (b, ph), c in L['bcol'].items()]
    for kind, name, ph, c in items:
        for e in range(L['nep'] - 1):
            a, b = c + e, c + e + 1
            v = Ni[a, a] + Ni[b, b] - 2 * Ni[a, b]
            sb = np.std(B[:, b] - B[:, a]) if B is not None else np.nan
            rows.append((kind, name, ph, e + 1, m[b] - m[a], np.sqrt(max(v, 0) * chi), sb))
    return pd.DataFrame(rows, columns=['kind', 'name', 'phase', 'boundary', 'step', 'sd', 'sd_boot'])


# ----------------------------------------------------------------------------------------------- workers
def _boot(seed):
    res = _G['res']
    rng = np.random.default_rng(seed)
    fams = np.unique(res['fam_row'])
    w = dict(zip(fams, rng.poisson(1.0, len(fams)).astype(float)))
    try:
        m, _, _ = solve(res['G'], res['d'], res['Cn'], res['pd'], roww=np.array([w[f] for f in res['fam_row']]))
    except np.linalg.LinAlgError:
        return np.full(len(res['m']), np.nan)
    return m


def _placebo(seed):
    rng = np.random.default_rng(10_000 + seed)
    lo, hi = pd.Timestamp('2008-07-01').value, pd.Timestamp('2026-06-01').value
    while True:
        b = np.sort(rng.uniform(lo, hi, len(STEPS)))
        if np.diff(b).min() > 0.5 * 365.25 * 86400e9:
            break
    bounds = [str(pd.Timestamp(int(x))) for x in b]
    res = invert(_G['groups'], _G['keys'], bounds, _G['fam_of_ev'], sig_e=_G['sig_e'], iters=1)
    tb = table(res)
    tb['t'] = tb.est / tb.sd
    return tb.assign(run=seed)


def _inject(spec):
    fn = pattern_fn(**{k: v for k, v in spec.items() if k != 'name'})
    D, groups, keep = prepare(delay_add=fn)
    res = invert(groups, _G['keys'], list(STEPS.values()), _G['fam_of_ev'], sig_e=_G['sig_e'], iters=1, want_cov=False)
    return spec['name'], table(res, scale_cov=False)


def _sens(spec):
    kw = spec.get('prep', {})
    fam_set = kw.get('fam_set', 'fixed_95')
    D, groups, keep = prepare(**kw)
    bounds = spec.get('bounds', list(STEPS.values()))
    if spec.get('keys') == 'recompute':
        keys = station_set(groups, bounds, ep_needed=spec.get('ep_needed'))
    else:
        keys = [k for k in _G['keys'] if k[0] not in kw.get('drop_sta', ())]
    fam_of_ev = _G['fam_of_ev'] if fam_set == 'fixed_95' else _G['fam_of_ev90']
    res = invert(groups, keys, bounds, fam_of_ev, sig_e=_G['sig_e'], iters=spec.get('iters', 1),
                 with_blocks=spec.get('with_blocks', True), fam_set=fam_set, prior_m=spec.get('prior_m', PRIOR_M))
    return spec['name'], table(res), dict(rss=res['rss'], nrows=res['nrows'], trR=res['trR'], n=res['L']['n'],
                                          chi=res['chi'], nkeys=len(keys))


# ----------------------------------------------------------------------------------------------- injections
def pattern_fn(kind, **p):
    rc = _G['rc95']

    def cell_time(D, sel):
        q = rc[sel].groupby(['family', 'sta', 'phase']).t_s.sum()
        return D.set_index(['family', 'sta', 'phase']).index.map(q).fillna(0).values

    def step(D, t_ev, date):
        h = lambda e: (t_ev[e] >= np.datetime64(pd.Timestamp(date))).astype(float)
        return h(D.j.values) - h(D.i.values)

    reg = region_of(rc.lon.values, rc.lat.values)
    if kind == 'block_step':
        a, b = p['layer']
        sel = (reg == p['region']) & (rc.zc.values >= a) & (rc.zc.values < b) & rc.phase.isin(p['phases']).values
        return lambda D, t_ev: 10.0 * p['amp'] * cell_time(D, sel) * step(D, t_ev, p['date'])
    if kind == 'shallow_coast':
        sel = (rc.zc.values < 5) & (rc.lon.values > p['lon0']) & (rc.lon.values < p['lon1'])
        return lambda D, t_ev: 10.0 * p['amp'] * cell_time(D, sel) * step(D, t_ev, p['date'])
    if kind == 'clock':
        return lambda D, t_ev: p['ms'] * (D.sta.values == p['sta']) * step(D, t_ev, p['date'])
    if kind == 'checker':
        par = np.where((reg + (rc.zc.values >= 15)) % 2 == 0, 1.0, -1.0) * ((rc.zc.values >= 5) & (rc.zc.values < 45))
        q = rc.assign(w=par * rc.t_s.values).groupby(['family', 'sta', 'phase']).w.sum()
        bnd = np.array([np.datetime64(pd.Timestamp(b)) for b in STEPS.values()])

        def fn(D, t_ev):
            wv = D.set_index(['family', 'sta', 'phase']).index.map(q).fillna(0).values
            s = lambda e: np.where(np.searchsorted(bnd, t_ev[e], side='right') % 2 == 0, 1.0, -1.0)
            return 10.0 * p['amp'] * wv * (s(D.j.values) - s(D.i.values))
        return fn
    if kind == 'decay':
        a, b = p['layer']
        sel = (reg == p['region']) & (rc.zc.values >= a) & (rc.zc.values < b)
        t0 = np.datetime64(pd.Timestamp(p['date']))

        def fn(D, t_ev):
            def f(e):
                dt = (t_ev[e] - t0) / np.timedelta64(1, 'D') / 365.25
                return np.where(dt >= 0, np.exp(-np.clip(dt, 0, None) / p['tau']), 0.0)
            return 10.0 * p['amp'] * cell_time(D, sel) * (f(D.j.values) - f(D.i.values))
        return fn
    raise ValueError(kind)


def truth_blocks(spec, nep):
    """Gauge-comparable block truth (time-mean removed) per (block, phase, epoch); zeros for leakage-only patterns."""
    bnd = [pd.Timestamp(b) for b in STEPS.values()]
    edges = [pd.Timestamp(T_START)] + bnd + [pd.Timestamp(T_END)]
    tr = {}
    kind = spec['kind']
    for b in range(NB):
        reg, lay = divmod(b, len(BLOCK_LAYERS))
        for ph in 'PS':
            v = np.zeros(nep)
            if kind == 'block_step' and reg == spec['region'] and BLOCK_LAYERS[lay] == tuple(spec['layer']) \
                    and ph in spec['phases']:
                k = int(np.searchsorted(bnd, pd.Timestamp(spec['date']), side='right'))
                v[k:] = spec['amp']
            elif kind == 'checker':
                par = 1.0 if (reg + lay) % 2 == 0 else -1.0
                v = spec['amp'] * par * np.where(np.arange(nep) % 2 == 0, 1.0, -1.0)
            elif kind == 'decay' and reg == spec['region'] and BLOCK_LAYERS[lay] == tuple(spec['layer']):
                t0 = pd.Timestamp(spec['date'])
                for e in range(nep):
                    tt = pd.date_range(edges[e], edges[e + 1], periods=200)
                    dt = (tt - t0).days.values / 365.25
                    v[e] = spec['amp'] * np.mean(np.where(dt >= 0, np.exp(-np.clip(dt, 0, None) / spec['tau']), 0))
            tr[(b, ph)] = v - v.mean()
    return tr


INJ = [
    dict(name='checker_0.05', kind='checker', amp=0.05),
    dict(name='Cape_15-45_2014_0.1', kind='block_step', region=1, layer=(15, 45), phases=['P', 'S'], amp=0.1, date=STEPS['2014 M6.8']),
    dict(name='Cape_5-15_2022_0.1', kind='block_step', region=1, layer=(5, 15), phases=['P', 'S'], amp=0.1, date=STEPS['2022 M6.4']),
    dict(name='EastS_15-45_2024_0.1', kind='block_step', region=3, layer=(15, 45), phases=['P', 'S'], amp=0.1, date=STEPS['2024 M7.0']),
    dict(name='EastN_5-15_2019_0.1', kind='block_step', region=2, layer=(5, 15), phases=['P', 'S'], amp=0.1, date=STEPS['2019 M5.6']),
    dict(name='Cape_5-15_Sonly_2019_0.1', kind='block_step', region=1, layer=(5, 15), phases=['S'], amp=0.1, date=STEPS['2019 M5.6']),
    dict(name='shallow_coast_2022_0.5', kind='shallow_coast', lon0=-124.45, lon1=-123.9, amp=0.5, date=STEPS['2022 M6.4']),
    dict(name='clock_KMR_5ms_2018', kind='clock', sta='NC.KMR', ms=5.0, date='2018-01-01'),   # mid KMR era 7 (2016-05..2025)
    dict(name='decay_Cape_5-15_2022_0.1_tau1', kind='decay', region=1, layer=(5, 15), amp=0.1, date=STEPS['2022 M6.4'], tau=1.0),
]


# ----------------------------------------------------------------------------------------------- main
def setup():
    C = catalog()
    _G['t_ev'] = C.t.values.astype('datetime64[ns]')
    _G['fam_of_ev'] = C.fixed_95.values
    _G['fam_of_ev90'] = C.fixed_90.values
    T = np.load(f'{R}/data/sci/repeaters_2008_2026/tt3d.npz', allow_pickle=True)   # our own file (object 'sta')
    _G['T'] = {k: T[k] for k in ('tp', 'ts', 'gp', 'gs', 'sta')}
    _G['col'] = {s: k for k, s in enumerate(T['sta'])}
    Tb = {}
    for fs in ('fixed_95', 'fixed_90'):
        W, r = block_times(fs)
        Tb[fs] = {k: v for k, v in zip(W.index, W.values)}
        if fs == 'fixed_95':
            _G['rc95'] = r[['family', 'sta', 'phase', 'lon', 'lat', 'zc', 't_s']].reset_index(drop=True)
    _G['Tb'] = Tb
    s = pd.read_parquet(f'{OUT}/rays_summary.parquet')
    rel = (s.T_ray_s / s.T_eik_s - 1).abs()
    print(f'rays: {len(s)}; |T_ray/T_eik - 1| > 1 %: {(rel > 0.01).sum()} (median {rel.median():.4f})', flush=True)


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else 'all'
    procs = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    setup()
    bounds = list(STEPS.values())
    nep = len(bounds) + 1
    D, groups, keep = prepare()
    _G['groups'] = groups
    print(f'{len(D)} pair data, {(~keep).sum()} cleaned out; {len(groups)} closure groups, '
          f'{sum(len(g["ev"]) for g in groups)} event-level data ({time.time() - t0:.0f} s)', flush=True)
    keys = station_set(groups, bounds)
    _G['keys'] = keys
    print(f'station-phase set ({len(keys)}):', ' '.join(f'{s}:{p}' for s, p in keys), flush=True)
    ep = epochs_of(_G['t_ev'], bounds)
    for k in range(1, nep):
        nf = len({g['family'] for g in groups if (g['sta'], g['phase']) in set(keys)
                  and (ep[g['ev']] < k).any() and (ep[g['ev']] >= k).any()})
        print(f'  families straddling boundary {k} ({list(STEPS)[k - 1]}): {nf}', flush=True)
    res = invert(groups, keys, bounds, _G['fam_of_ev'], verbose=True)
    _G['res'] = res
    _G['sig_e'] = res['sig_e']
    L = res['L']
    print(f"main: {res['nrows']} whitened rows, {L['n']} unknowns, tr R {res['trR']:.0f}, chi2/dof P {res['chi']['P']:.2f} "
          f"S {res['chi']['S']:.2f}, sig_e {res['sig_e']} ({time.time() - t0:.0f} s)", flush=True)
    # prior-scaled null check: eigenvalue < 1 = mode where data + gauge carry less information than the prior
    Sc = 1 / np.sqrt(res['pd'])
    N0 = res['GtG'] + WC ** 2 * (res['Cn'].T @ res['Cn']).toarray()
    lam, V = np.linalg.eigh(N0 * Sc[:, None] * Sc[None, :])
    cls = np.full(L['n'], 'ev', object)
    for c in L['stcol'].values(): cls[c:c + nep] = 'sta'
    for c in L['ecol'].values(): cls[c] = 'era'
    blab = {}
    for (b, ph), c in L['bcol'].items():
        for e in range(nep):
            cls[c + e] = 'blk'; blab[c + e] = f'{BLOCKS[b]}|{ph}|{e}'
    weak = np.flatnonzero(lam < 1)
    print(f'prior-scaled null check: {len(weak)} modes with data+gauge info < prior (min lam {lam.min():.2g})', flush=True)
    for j in weak:
        en = {c: round(float((V[cls == c, j] ** 2).sum()), 2) for c in ('ev', 'sta', 'era', 'blk')}
        top = ''
        if en['blk'] > 0.1:
            bi = [c for c in np.argsort(-V[:, j] ** 2)[:3] if cls[c] == 'blk']
            top = ' top: ' + ', '.join(blab[c] for c in bi)
        print(f'  lam {lam[j]:.3g} {en}{top}', flush=True)
    tb = table(res)
    tb.to_parquet(f'{OUT}/estimates_main.parquet')
    bc = np.array([L['bcol'][(b, ph)] + e for b in range(NB) for ph in 'PS' for e in range(nep)])
    Rfull = res['Ninv'] @ res['GtG']
    np.savez(f'{OUT}/resolution_blocks.npz', cols=bc, R_bb=Rfull[np.ix_(bc, bc)], R_b_all=Rfull[bc],
             labels=np.array([f'{BLOCKS[b]}|{ph}|{e}' for b in range(NB) for ph in 'PS' for e in range(nep)]))
    json.dump(dict(keys=[list(k) for k in keys], sig_e=res['sig_e'], chi=res['chi'], nrows=res['nrows'], n=L['n'],
                   trR=res['trR'], bounds=bounds, blocks=BLOCKS, R_diag_ceiling=(nep - 1) / nep),
              open(f'{OUT}/main_meta.json', 'w'), indent=1)
    pv = lambda v: tb[tb.kind == 'block'].pivot_table(index=['name', 'phase'], columns='epoch', values=v)
    print('block estimates (% slowness, + = slower):'); print(pv('est').round(4).to_string())
    print('block sd:'); print(pv('sd').round(4).to_string())
    print(f'block R_diag (ceiling {(nep - 1) / nep:.3f}):'); print(pv('R_diag').round(2).to_string(), flush=True)
    if stage == 'main':
        steps_table(res).to_parquet(f'{OUT}/steps_main.parquet')
        return
    with Pool(procs) as pool:
        B = np.array(pool.map(_boot, range(500)))
        ok = np.isfinite(B).all(1)
        B = B[ok]
        keepc = np.r_[[c + e for c in L['stcol'].values() for e in range(nep)], bc]
        np.savez(f'{OUT}/bootstrap.npz', cols=keepc, B=B[:, keepc])
        tb['sd_boot'] = [B[:, col_index(L, r.kind, r.name, r.phase, r.epoch)].std() for r in tb.itertuples()]
        st = steps_table(res, B)
        st.to_parquet(f'{OUT}/steps_main.parquet')
        print(f'bootstrap done ({ok.sum()}/500 ok, {time.time() - t0:.0f} s)', flush=True)
        Pl = pd.concat(pool.map(_placebo, range(200)), ignore_index=True)
        Pl.to_parquet(f'{OUT}/placebo.parquet')
        n95 = Pl.groupby(['kind', 'name', 'phase']).est.apply(lambda x: np.nanpercentile(np.abs(x), 95)).rename('null95')
        tb = tb.join(n95, on=['kind', 'name', 'phase'])
        maxt = Pl[Pl.kind == 'block'].groupby('run').t.apply(lambda x: np.nanmax(np.abs(x)))
        tb.to_parquet(f'{OUT}/estimates_main.parquet')
        print(f'placebo done ({time.time() - t0:.0f} s); block max|t| 95 % = {np.percentile(maxt, 95):.2f}', flush=True)
        inj = pool.map(_inject, INJ)
        base = tb.set_index(['kind', 'name', 'phase', 'epoch']).est
        Rbb = Rfull[np.ix_(bc, bc)]
        out = []
        for spec, (name, t2) in zip(INJ, inj):
            t2 = t2.set_index(['kind', 'name', 'phase', 'epoch'])
            o = pd.DataFrame(dict(recovered=t2.est - base.reindex(t2.index))).reset_index().assign(pattern=name)
            tr = truth_blocks(spec, nep)
            tv = np.concatenate([tr[(b, ph)] for b in range(NB) for ph in 'PS'])
            fv = Rbb @ tv
            lab = {(BLOCKS[b], ph, e): k for k, (b, ph, e) in
                   enumerate([(b, ph, e) for b in range(NB) for ph in 'PS' for e in range(nep)])}
            o['truth'] = [tv[lab[(r.name, r.phase, r.epoch)]] if r.kind == 'block' else np.nan for r in o.itertuples()]
            o['truth_filtered'] = [fv[lab[(r.name, r.phase, r.epoch)]] if r.kind == 'block' else np.nan for r in o.itertuples()]
            out.append(o)
        pd.concat(out).to_parquet(f'{OUT}/injections.parquet')
        print(f'injections done ({time.time() - t0:.0f} s)', flush=True)
        C = catalog()
        fams = np.unique(C.fixed_95[C.fixed_95 >= 0])
        sens = [dict(name='post2019_all_stations', prep=dict(tmin=STEPS['2019 M5.6']), bounds=bounds[3:],
                     keys='recompute', iters=5),
                dict(name='no_KMR', prep=dict(drop_sta=('NC.KMR',)), iters=5),
                dict(name='no_KMPB', prep=dict(drop_sta=('NC.KMPB',)), iters=5),
                dict(name='same_era_only', prep=dict(same_era=True), keys='recompute', iters=5),
                dict(name='fixed_90', prep=dict(fam_set='fixed_90'), keys='recompute', iters=5),
                dict(name='odd_families', prep=dict(families=fams[1::2]), keys='recompute', iters=5),
                dict(name='even_families', prep=dict(families=fams[0::2]), keys='recompute', iters=5),
                dict(name='band_1-4_Sonly', prep=dict(band='1-4'), keys='recompute', iters=5),   # no P keys pass: ignore P rows
                dict(name='band_4-12', prep=dict(band='4-12'), keys='recompute', iters=5),
                dict(name='prior_m_1pct', prior_m=1.0),
                dict(name='no_blocks', with_blocks=False),
                dict(name='with_blocks', with_blocks=True)]
        S = pool.map(_sens, sens)
        out, meta = [], {}
        for name, t2, mt in S:
            out.append(t2.assign(run=name)); meta[name] = mt
        pd.concat(out).to_parquet(f'{OUT}/sensitivity.parquet')
        json.dump(meta, open(f'{OUT}/sensitivity_meta.json', 'w'), indent=1)
        rb, r0 = meta['with_blocks'], meta['no_blocks']
        dof = rb['nrows'] - rb['trR']
        for lab_, k in (('nominal', 2 * NB * (nep - 1)), ('effective', rb['trR'] - r0['trR'])):
            F = ((r0['rss'] - rb['rss']) / k) / (rb['rss'] / dof)
            print(f'F-test blocks vs station-only ({lab_} k): F = {F:.2f} ({k:.1f}, {dof:.0f} dof)', flush=True)
        print(f'sensitivity done ({time.time() - t0:.0f} s)', flush=True)


if __name__ == '__main__':
    main()
