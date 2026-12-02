#!/usr/bin/env python3
"""Time-split of the M6.4 before/after slip-patch contrast (user-approved test, 2026-12-01).

Question: does the after-minus-before Vp/Vs change along the rays through the 2022 slip patch depend on the time of
the later event, as the repeater healing curve predicts (scripts/sci_fd_vpvs_rep.py: S-P common to the stations
decreases by 1.47 ms per decade of time since the M6.4 over 1.35 s of S path, i.e. -0.109 % Vp/Vs per decade at fixed
Vp)? If it does, link pairs whose later event is early should show a larger increase than those whose later event is
late.

Method (fit of scripts/sci_fd_pair_timelapse.py, two bins, link pairs only, south control block as in the main fit)
  link pairs = earlier event before the M6.4, later event after it, >= 5 stations. They are split by the time of the
  later event: 0-30 d, 30-180 d, 180 d - M7.0, after the M7.0 (a bin with fewer than --min-links link pairs is merged
  with its neighbour, never across the M7.0 unless it has no partner). Per bin one fit with only that bin's link pairs
  (the pre-M6.4 pairs and the bin's own pairs stay in for the statics): estimate of the patch term post - pre in %,
  event bootstrap, station jackknife, noise = max.
  Continuous version: one fit with all link pairs and a second patch column X_j log10(days since the M6.4 of the
  later event): the change of the patch term per decade of later-event time (fraction per decade, printed in %).
  Prediction: c(t) = C - 0.109 % x log10(t / 1 d) with one free offset C fitted to the bin values (weighted); the test
  is the weighted log-time slope of the bin values against -0.109 % per decade, and the continuous coefficient.
Products: main = data/sci/ferndale_ccdt_hn_v2_s07 (sel_main, era_major, rays ferndale_4d_all56 + ferndale_4d_hn,
  run_main positions); 56 stations = data/sci/ferndale_ccdt_v2_s07 (sel_main, same era).
Outputs data/sci/ferndale_vpvs_rep/timesplit_{bins,cont}.csv, timesplit.json; figure figures/fd_vpvs_timesplit.png
Usage: OMP_NUM_THREADS=1 ~/anaconda3/envs/lfe/bin/python -I scripts/sci_fd_vpvs_timesplit.py --procs 14
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = '/home/seismic/LFE'
sys.path.insert(0, f'{ROOT}/scripts')
import sci_fd_pair_timelapse as TL                                   # noqa: E402

TS = pd.Timestamp
T64, T70, TEND = TS('2022-12-20 10:34'), TS('2024-12-05 18:44'), TS('2027-01-01')
OUT = f'{ROOT}/data/sci/ferndale_vpvs_rep'
PRED = -1.47 / 13.5                                                  # % per decade (repeater slope over 1.35 s of S path)
PROD = {'hn_cc07_major': ('ferndale_ccdt_hn_v2_s07', 'column'), 'sta56_cc07': ('ferndale_ccdt_v2_s07', '')}
BINS = [('0-30 d', T64, T64 + pd.Timedelta('30D')), ('30-180 d', T64 + pd.Timedelta('30D'), T64 + pd.Timedelta('180D')),
        ('180 d - M7.0', T64 + pd.Timedelta('180D'), T70), ('after the M7.0', T70, TEND)]
_G = {}


def ns(t):
    return np.datetime64(TS(t), 'ns')


def rows(prod):
    sp, era = PROD[prod]
    a = SimpleNamespace(sp=f'{ROOT}/data/sci/{sp}', sp_extra='', era_major=era, reloc='', err_floor=0.003, max_sep=1.5, max_sep_link=1.5,
                        min_sta=5, path_sta='BK.JCC')
    D = TL.load_rows(a, 'sel_main', True)[0]
    lt = np.log10(np.maximum((D.tj.values - ns(T64)) / np.timedelta64(1, 'D'), 0.01))
    D['XLj'] = np.where((D.ti.values < ns(T64)) & (D.tj.values >= ns(T64)), D.XP_j.values * lt, 0.0)
    D['ltj'] = lt
    return D, a


def fit_one(t):
    prod, name, lo, hi, nboot, drop, cont = t
    D, a = _G[prod]
    link = (D.ti.values < ns(T64)) & (D.tj.values >= ns(T64))
    keep = ~link | ((D.tj.values >= ns(lo)) & (D.tj.values < ns(hi)))
    Dk = D[keep]
    F = TL.fit(Dk, ['pre', 'post'], np.array([ns(TS('2000-01-01')), ns(T64), ns(TEND)]), ['pre'], a, split_static=True, nboot=nboot, seed=11,
               drop_sta=drop, keep=nboot > 0, extra=['XLj'] if cont else None)
    if F is None:
        return None
    out = dict(product=prod, bin=name, dropped=drop)
    if cont:
        i = F['names'].index('x:XLj')
        out['slope_pct'] = F['est'][i] * 100
        if 'boot' in F:
            b = F['boot'][:, i] * 100
            out['slope_sd'] = max(TL.spread(b), float(np.nanstd(b)))
    for r in TL.contrasts(F, [('post-pre', 'post', None)], support=nboot > 0):
        if r['block'] != 'patch':
            continue
        out.update(est_pct=r['est_pct'])
        if nboot:
            sub = Dk[(Dk.ti.values < ns(T64)) & (Dk.tj.values >= ns(T64))]
            out.update(sd_pct=r.get('sd_pct'), lo95=r.get('lo95_pct'), hi95=r.get('hi95_pct'), n_link_pairs=r['n_link_pairs'],
                       n_link_rows_X=r['n_link_rows_X'], link_sta_X=r['link_sta_X'], n_link_ev_late=r['n_link_ev_late'], top_station=r['top_station'],
                       top_share=r['top_share'], X_link_med_s=r.get('X_link_med_s'),
                       t_med_d=float(10 ** np.median(sub.drop_duplicates(['ki', 'kj']).ltj)) if len(sub) else np.nan)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--procs', type=int, default=14)
    ap.add_argument('--nboot', type=int, default=300)
    ap.add_argument('--min-links', type=int, default=5)
    a0 = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    pd.set_option('display.width', 300, 'display.max_columns', 40, 'display.max_colwidth', 70, 'display.float_format', lambda v: f'{v:.3g}')
    rays = TL.load_rays(f'{ROOT}/data/sci/ferndale_4d_all56')
    rx = TL.load_rays(f'{ROOT}/data/sci/ferndale_4d_hn')
    TL._G.update(rays=pd.concat([rays, rx[~rx.index.isin(rays.index)]]), rows={})
    bins = {}
    for prod in PROD:
        D, a = rows(prod)
        TL._G['a'] = a
        _G[prod] = (D, a)
        # merge bins with too few link pairs (>= 5 stations)
        n = D.groupby(['ki', 'kj']).sta.transform('size')
        L = D[(n >= 5) & (D.ti.values < ns(T64)) & (D.tj.values >= ns(T64))].drop_duplicates(['ki', 'kj'])
        bl = [list(b) for b in BINS]
        while True:
            cnt = [int(((L.tj.values >= ns(b[1])) & (L.tj.values < ns(b[2]))).sum()) for b in bl]
            k = int(np.argmin(cnt))
            if cnt[k] >= a0.min_links or len(bl) == 1:
                break
            m = k - 1 if k == len(bl) - 1 or (k > 0 and cnt[k - 1] < cnt[k + 1]) else k + 1
            lo_, hi_ = min(k, m), max(k, m)
            bl[lo_] = [f'{bl[lo_][0]} + {bl[hi_][0]}', bl[lo_][1], bl[hi_][2]]
            bl.pop(hi_)
        bins[prod] = bl
    jobs = []
    for prod, bl in bins.items():
        D, a = _G[prod]
        stas = sorted(D[(D.ti.values < ns(T64)) & (D.tj.values >= ns(T64))].sta.unique())
        for name, lo, hi in bl + [['all link pairs', T64, TEND]]:
            jobs.append((prod, name, lo, hi, a0.nboot, None, False))
            jobs += [(prod, name, lo, hi, 0, s, False) for s in stas]
        jobs.append((prod, 'continuous', T64, TEND, a0.nboot, None, True))
        jobs += [(prod, 'continuous', T64, TEND, 0, s, True) for s in stas]
    with Pool(a0.procs) as p:
        res = [r for r in p.imap(fit_one, jobs, chunksize=4) if r is not None]
    A = pd.DataFrame(res)
    M = A[A.dropped.isna()].copy()
    for (prod, b), g in A[A.dropped.notna()].groupby(['product', 'bin']):
        k = M.index[(M['product'] == prod) & (M.bin == b)]
        if not len(k):
            continue
        for col in ('est_pct', 'slope_pct'):
            if col in g and np.isfinite(M.loc[k[0]].get(col, np.nan)):
                d = g[col].values - M.loc[k[0], col]
                d = d[np.isfinite(d)]
                if len(d) > 2:
                    M.loc[k[0], col.replace('_pct', '') + '_jk'] = float(np.sqrt((len(d) - 1) / len(d) * ((d - d.mean()) ** 2).sum()))
                    M.loc[k[0], col.replace('_pct', '') + '_jk_sta'] = g.dropped.values[int(np.argmax(np.abs(g[col].values - M.loc[k[0], col])))]
    M['noise_pct'] = M[['sd_pct', 'est_jk']].max(axis=1)
    if 'slope_jk' in M:
        M['slope_noise'] = M[['slope_sd', 'slope_jk']].max(axis=1)
    Bn = M[M.bin != 'continuous']
    Bn.to_csv(f'{OUT}/timesplit_bins.csv', index=False)
    Cn = M[M.bin == 'continuous']
    Cn.to_csv(f'{OUT}/timesplit_cont.csv', index=False)
    print('== M6.4 before/after, slip patch, split by the time of the later event (links only; % Vp/Vs at fixed Vp along the crossing rays). '
          'noise = max(event bootstrap, station jackknife)')
    print(Bn[['product', 'bin', 'est_pct', 'sd_pct', 'est_jk', 'est_jk_sta', 'noise_pct', 'lo95', 'hi95', 'n_link_pairs', 'n_link_rows_X', 'n_link_ev_late',
              't_med_d', 'X_link_med_s', 'top_station', 'top_share', 'link_sta_X']].to_string(index=False))
    summ = {}
    for prod, g in Bn[Bn.bin != 'all link pairs'].groupby('product', sort=False):
        g = g.dropna(subset=['est_pct', 'noise_pct', 't_med_d'])
        if len(g) < 2:
            continue
        x, y, w = np.log10(g.t_med_d.values), g.est_pct.values, 1 / g.noise_pct.values ** 2
        C = float(((y - PRED * x) * w).sum() / w.sum())
        chi_pred = float((((y - C - PRED * x) ** 2) * w).sum())
        c0 = float((y * w).sum() / w.sum())
        chi_flat = float((((y - c0) ** 2) * w).sum())
        if len(g) >= 3:
            cf, cv = np.polyfit(x, y, 1, w=np.sqrt(w), cov='unscaled')
            sl, sle = float(cf[0]), float(np.sqrt(cv[0, 0]))
        else:
            sl = float((y[1] - y[0]) / (x[1] - x[0]))
            sle = float(np.hypot(*(1 / np.sqrt(w))) / abs(x[1] - x[0]))
        cn = Cn[Cn['product'] == prod]
        summ[prod] = dict(n_bins=len(g), slope_bins=sl, slope_bins_sd=sle, predicted=PRED, offset_C=C, chi2_prediction=chi_pred, chi2_flat=chi_flat,
                          slope_cont=float(cn.slope_pct.iloc[0]) if len(cn) else np.nan,
                          slope_cont_noise=float(cn.slope_noise.iloc[0]) if len(cn) and 'slope_noise' in cn else np.nan)
        s = summ[prod]
        print(f'\n{prod}: weighted log-time slope of the bin values {sl:+.3f} ± {sle:.3f} % per decade (prediction {PRED:+.3f}); '
              f'continuous fit {s["slope_cont"]:+.3f} ± {s["slope_cont_noise"]:.3f} % per decade; chi2 with the prediction (one free offset) '
              f'{chi_pred:.2f} vs flat {chi_flat:.2f} for {len(g)} bins')
    json.dump(dict(bins={k: [[b[0], str(b[1]), str(b[2])] for b in v] for k, v in bins.items()}, summary=summ, prediction_pct_per_decade=PRED),
              open(f'{OUT}/timesplit.json', 'w'), indent=1)
    print(f'\nwritten {OUT}/timesplit_*.csv')


if __name__ == '__main__':
    main()
