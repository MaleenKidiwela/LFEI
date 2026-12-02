#!/usr/bin/env python3
"""Healing against afterslip for the repeating families on the 2022 M6.4 fault (user-approved test, 2026-12-01).

Question: the repeater S-P common to the stations decreases with log time since the M6.4
(scripts/sci_fd_vpvs_rep.py, -1.47 ms per decade). Does the S-P excess follow the family's own afterslip history
(remaining afterslip / repeat rate) as well as, or better than, log time?

Afterslip per family (fixed_90 families of data/sci/repeaters_2008_2026/clusters.csv, all members of the family in that
catalogue, not only those with S-P rows): Nadeau-Johnson slip per repeat d = 10^-2.36 M0^0.17 cm (M0 in dyne cm from
the catalogue magnitude, M0 = 10^(1.5 M + 16.1)); the first post-M6.4 event of a family with no earlier member adds no
slip. S(t) = cumulative slip since the M6.4 (step function), deficit(t) = S(end of catalogue) - S(t) = afterslip still
to come (cm); rate(t) = slip of the next repeat / interval that contains t (cm per year).
(data/sci/slip_history/events.csv, version allM, gives the same per-repeat slip, but its families split the fixed_90
families: 51 of the 126 events.)

Models (fit of scripts/sci_fd_pair_timelapse.py; co-located reference, position prior 0.03 km, station x era terms; pair
differences, so a family term cancels):
  log   e = G . dx + a (log10 t_j - log10 t_i)          (ms per decade)
  def   e = G . dx + b (deficit_j - deficit_i)           (ms per cm of remaining afterslip)
  rate  e = G . dx + r (rate_j - rate_i)                 (ms per cm/yr)
  both  log and def together
  Comparison: weighted chi2 of the projected residuals (same rows, one parameter each); per family and pooled.
  Across families: per-family log slope a_f against the family's afterslip since the M6.4 (cm).
  Shuffled-family null (--nshuffle): the afterslip curves are permuted among the families (each family's events take
  another family's deficit evaluated at their own times), pooled def fit refitted: distribution of b and of
  chi2(def) - chi2(log).
Main product: data/sci/ferndale_ccdt_hn_v2_s07 sel_NE, all eras, era_major (as sci_fd_vpvs_rep.py).
Outputs data/sci/ferndale_vpvs_rep/afterslip_{fits,family,curves,shuffle}.csv, afterslip.json; figure figures/fd_vpvs_afterslip.png
Usage: OMP_NUM_THREADS=1 ~/anaconda3/envs/lfe/bin/python -I scripts/sci_fd_vpvs_afterslip.py --procs 14
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = '/home/seismic/LFE'
sys.path.insert(0, f'{ROOT}/scripts')
import sci_fd_pair_timelapse as TL                                   # noqa: E402
import sci_fd_vpvs_rep as REP                                        # noqa: E402
import sci_fd_insitu_cc as IS                                        # noqa: E402

TS = pd.Timestamp
T64, TCAT = TS('2022-12-20 10:34'), TS('2026-12-01')
OUT = f'{ROOT}/data/sci/ferndale_vpvs_rep'
_G = {}


def nj_slip(m):
    return 10 ** (-2.36) * (10 ** (1.5 * np.asarray(m, float) + 16.1)) ** 0.17


def curves(C):
    """per fixed_90 family: event times after the M6.4, cumulative slip, deficit and rate functions."""
    C = C[C.fixed_90 >= 0].copy()
    C['t'] = pd.to_datetime(C.Time)
    out = {}
    for f, g in C.groupby('fixed_90'):
        g = g.sort_values('t')
        post = g[g.t >= T64]
        if len(post) < 2:
            continue
        new = not (g.t < T64).any()
        d = nj_slip(post.Magnitude.values)
        if new:
            d[0] = 0.0
        tt = post.t.values.astype('datetime64[ns]')
        out[int(f)] = dict(t=tt, S=np.cumsum(d), total=float(d.sum()), new=new, n_post=len(post), x=None)
    return out


def eval_curve(cv, t):
    """deficit (cm) and rate (cm/yr) at times t (datetime64[ns])."""
    k = np.searchsorted(cv['t'], t, side='right') - 1
    S = np.where(k >= 0, cv['S'][np.clip(k, 0, None)], 0.0)
    deficit = cv['total'] - S
    tt = cv['t']
    yr = np.diff(tt).astype('timedelta64[s]').astype(float) / 3.15576e7
    seg_rate = np.diff(cv['S']) / np.maximum(yr, 1e-3)                 # rate in the interval between consecutive repeats
    kk = np.clip(k, 0, len(seg_rate) - 1)
    rate = np.where((k >= 0) & (k < len(seg_rate)), seg_rate[kk], np.where(k < 0, seg_rate[0], 0.0))
    return deficit, rate


def add_cols(D, cv, perm=None):
    dfi, dfj, rti, rtj = (np.full(len(D), np.nan) for _ in range(4))
    for f in np.unique(D.fam.values):
        src = perm.get(f, f) if perm else f
        if src not in cv:
            continue
        m = D.fam.values == f
        di, ri = eval_curve(cv[src], D.ti.values[m].astype('datetime64[ns]'))
        dj, rj = eval_curve(cv[src], D.tj.values[m].astype('datetime64[ns]'))
        dfi[m], dfj[m], rti[m], rtj[m] = di, dj, ri, rj
    return D.assign(DEF=dfj - dfi, RATE=rtj - rti)


def fit(D, cols, nboot=0, seed=1):
    a = _G['a']
    F = TL.fit(D, ['all'], np.array([REP.ns(TS('2000-01-01')), REP.ns(REP.TEND)]), ['all'], a, controls=(), split_static=False, min_sta=a.min_sta,
               dx_prior=a.prior, nboot=nboot, seed=seed, era_terms=True, extra=cols, keep=True)
    if F is None:
        return None
    res = F['et'] - F['At'] @ F['est']
    out = dict(n_pairs=F['n_pairs'], n_rows=F['n_rows'], chi2=float(res @ res), res_ms=F['res_ms'])
    for c in cols:
        i = F['names'].index('x:' + c)
        out[f'{c}_est'] = F['est'][i] * 1000
        if 'boot' in F:
            b = F['boot'][:, i] * 1000
            out[f'{c}_sd'] = max(TL.spread(b), float(np.nanstd(b)))
    return out


def job(t):
    kind, fam, cols, seed = t
    D = _G['D']
    if kind == 'shuffle':
        fams = sorted(_G['cv_used'])
        rng = np.random.default_rng(seed)
        perm = dict(zip(fams, rng.permutation(fams)))
        Dp = add_cols(D.drop(columns=['DEF', 'RATE']), _G['cv'], perm).dropna(subset=['DEF'])
        r1, r2 = fit(Dp, ['DEF']), fit(Dp, ['L'])
        return dict(kind=kind, seed=seed, DEF_est=r1['DEF_est'] if r1 else np.nan, dchi2=(r1['chi2'] - r2['chi2']) if r1 and r2 else np.nan)
    Dd = D if fam is None else D[D.fam == fam]
    r = fit(Dd, cols, nboot=_G['a'].nboot, seed=seed)
    return dict(kind=kind, fam=fam, model='+'.join(cols), **(r or {}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--procs', type=int, default=14)
    ap.add_argument('--nboot', type=int, default=300)
    ap.add_argument('--nshuffle', type=int, default=200)
    ap.add_argument('--prior', type=float, default=0.03)
    ap.add_argument('--min-sta', type=int, default=4)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    pd.set_option('display.width', 300, 'display.max_columns', 40, 'display.float_format', lambda v: f'{v:.3g}')
    xy = IS.fault_xy()
    R = pd.read_csv(f'{ROOT}/data/sci/ferndale_hypodd/run_main/reloc.csv').set_index('id')
    R['fx'], R['fy'] = xy(R.lat.values, R.lon.values)
    C = pd.read_csv(f'{ROOT}/data/sci/repeaters_2008_2026/clusters.csv').set_index('EventID')
    REP._G.update(a=a, R=R, fam={'fixed_90': C.fixed_90}, dist=pd.Series(dtype=float))
    TL.BLOCKS, TL.BNAME = {'XP': dict(REP.ONF)}, {'XP': 'region'}
    rays = TL.load_rays(f'{ROOT}/data/sci/ferndale_4d_all56')
    rx = TL.load_rays(f'{ROOT}/data/sci/ferndale_4d_hn')
    TL._G.update(a=a, rays=pd.concat([rays, rx[~rx.index.isin(rays.index)]]), rows={})
    Q = REP.load('hn_NE_major', 'fixed_90', a)
    D = REP.post_rows(Q)
    D = D.assign(e=D.e_col.values)
    cv = curves(C.reset_index())
    D = add_cols(D, cv).dropna(subset=['DEF'])
    n = D.groupby(['ki', 'kj']).sta.transform('size')
    D = D[n >= a.min_sta]
    fams = D.drop_duplicates(['ki', 'kj']).fam.value_counts()
    _G.update(a=a, D=D, cv=cv, cv_used=sorted(set(D.fam.unique()) & set(cv)))
    # curves table (for the figure)
    cr = []
    for f in _G['cv_used']:
        c = cv[f]
        for tt, s in zip(c['t'], c['S']):
            cr.append(dict(fam=f, t=str(tt)[:19], S_cm=s, total_cm=c['total'], new=c['new']))
    pd.DataFrame(cr).to_csv(f'{OUT}/afterslip_curves.csv', index=False)
    jobs = [('pooled', None, cols, 1) for cols in (['L'], ['DEF'], ['RATE'], ['L', 'DEF'])]
    for f in fams.index[fams >= 4]:
        jobs += [('family', int(f), cols, 2) for cols in (['L'], ['DEF'], ['L', 'DEF'])]
    jobs += [('shuffle', None, None, 100 + k) for k in range(a.nshuffle)]
    with Pool(a.procs) as p:
        res = list(p.imap(job, jobs, chunksize=4))
    A = pd.DataFrame(res)
    Pd = A[A.kind == 'pooled']
    Fm = A[A.kind == 'family']
    Sh = A[A.kind == 'shuffle']
    Pd.to_csv(f'{OUT}/afterslip_fits.csv', index=False)
    Sh.to_csv(f'{OUT}/afterslip_shuffle.csv', index=False)
    pr = D.drop_duplicates(['ki', 'kj'])
    print(f'pairs {len(pr)} (>= {a.min_sta} stations), families {pr.fam.nunique()}; afterslip curves from all members of the fixed_90 families '
          f'(Nadeau-Johnson slip per repeat; first event of a new family adds none)')
    print('\n== pooled fits (ms per decade for L, ms per cm of remaining afterslip for DEF, ms per cm/yr for RATE); chi2 = weighted projected residuals, same rows')
    print(Pd[[c for c in ['model', 'L_est', 'L_sd', 'DEF_est', 'DEF_sd', 'RATE_est', 'RATE_sd', 'chi2', 'n_pairs', 'n_rows', 'res_ms'] if c in Pd]].to_string(index=False))
    c_log = float(Pd[Pd.model == 'L'].chi2.iloc[0])
    c_def = float(Pd[Pd.model == 'DEF'].chi2.iloc[0])
    c_rate = float(Pd[Pd.model == 'RATE'].chi2.iloc[0])
    print(f'   chi2(deficit) - chi2(log) = {c_def - c_log:+.1f}; chi2(rate) - chi2(log) = {c_rate - c_log:+.1f} (negative = afterslip fits better; same number of '
          f'parameters)')
    dobs = c_def - c_log
    bobs = float(Pd[Pd.model == 'DEF'].DEF_est.iloc[0])
    print(f'   shuffled-family null ({len(Sh)} permutations of the afterslip curves among families): DEF coefficient median {Sh.DEF_est.median():+.3f}, '
          f'sd {Sh.DEF_est.std():.3f} (observed {bobs:+.3f}; |shuffled| >= |observed| in {int((Sh.DEF_est.abs() >= abs(bobs)).sum())}); '
          f'chi2(def) - chi2(log) median {Sh.dchi2.median():+.1f} (observed {dobs:+.1f}; shuffled <= observed in {int((Sh.dchi2 <= dobs).sum())})')
    # per family
    rows = []
    for f, g in Fm.groupby('fam'):
        L_ = g[g.model == 'L'].iloc[0]
        Df = g[g.model == 'DEF'].iloc[0]
        LD = g[g.model == 'L+DEF'].iloc[0]
        c = cv.get(int(f), {})
        dd = D[D.fam == f]
        rows.append(dict(fam=int(f), x_km=float(dd.fxm.mean()), n_pairs=int(L_.n_pairs), span_dec=float(dd.L.max()), afterslip_cm=c.get('total', np.nan),
                         n_post=c.get('n_post', np.nan), new=c.get('new', np.nan), L_est=L_.L_est, L_sd=L_.get('L_sd', np.nan), DEF_est=Df.DEF_est,
                         DEF_sd=Df.get('DEF_sd', np.nan), dchi2_def_log=Df.chi2 - L_.chi2, both_L=LD.L_est, both_DEF=LD.DEF_est))
    FT = pd.DataFrame(rows).sort_values('x_km')
    FT.to_csv(f'{OUT}/afterslip_family.csv', index=False)
    print('\n== per family (>= 4 pairs): log slope, deficit coefficient, chi2(def) - chi2(log), afterslip since the M6.4')
    print(FT.to_string(index=False))
    ok = FT.dropna(subset=['L_sd', 'afterslip_cm'])
    ok = ok[ok.L_sd < 20]
    if len(ok) >= 3:
        w = 1 / ok.L_sd ** 2
        cf, cvv = np.polyfit(ok.afterslip_cm, ok.L_est, 1, w=np.sqrt(w), cov='unscaled')
        print(f'   across families (L_sd < 20): log slope against afterslip since the M6.4: {cf[0]:+.3f} ± {np.sqrt(cvv[0, 0]):.3f} ms/decade per cm '
              f'({len(ok)} families; more afterslip -> larger S-P excess would be a negative coefficient)')
    json.dump(dict(params=vars(a), chi2=dict(log=c_log, deficit=c_def, rate=c_rate), shuffle=dict(n=len(Sh), dchi2_obs=dobs, def_obs=bobs)),
              open(f'{OUT}/afterslip.json', 'w'), indent=1)
    print(f'\nwritten {OUT}/afterslip_*.csv')


if __name__ == '__main__':
    main()
