#!/usr/bin/env python3
"""Same-family repeater pairs that STRADDLE the 2022 M6.4 (user-approved task, 2026-12-01).

Families (fixed_90 of data/sci/repeaters_2008_2026/clusters.csv) with members before and after the M6.4, near the fault
(x -15..40, |y| <= 12 km, 10-30 km depth): 1829, 1919, 2301, 3183, 3913, 4012, 4194 (2-event families included); all lie
south of the fault trace (y -2 .. -10 km). fixed_95 / allM give subsets of these (3 families each).

Quantities (fit of scripts/sci_fd_pair_timelapse.py on all same-family pairs of these families: pre-pre, straddling and
post-post; co-located reference e' = e + G . catalogue offset and a Gaussian position prior of --prior (0.03) km, as in
scripts/sci_fd_vpvs_rep.py; station x era terms)
  (a) step   e' = G.dx + s (A_j - A_i)                 A = 1 after the M6.4: the S-P change common to the stations
             across the M6.4 for sources at these patches (ms; positive = S-P larger after).
  (b) cross  e' = G.dx + s (A_j - A_i) + c (X_j A_j - X_i A_i)
             X = S time of the ray inside the fault zone (|y| <= 3 km, x -10..35 km, 12-24 km). c = Vp/Vs change along
             the part of the path inside the fault zone (fraction, printed in %, fixed Vp), s = the part common to all
             stations (source side and shared shallow). c is "crossing rays minus the rest".
  (c) healing prediction: the repeater curve on the fault (-1.47 ms per decade of time since the M6.4 over 1.35 s of S
             path; +3.4 ms at 0-3 d against 90-365 d) gives, for each later event, the healing excess relative to
             90-365 d: -1.47 (log10 t_j - log10 190 d) ms for a 1.35 s path, i.e. -0.109 % x (log10 t_j - log10 190)
             for c. Printed per family beside the measured values.
  Per family and pooled (pooled = one s and one c for all families; family terms cancel in same-family pairs).
Tests: event bootstrap and station jackknife (noise = max); synthetic recovery (real pairs; per-event noise; 20 %
  gradient error on the catalogue offsets): no change, a +3 ms step, a +1 % change along X; no-quake check: the same
  families before the M6.4, a pseudo date between the two middle pre-M6.4 members of each family with >= 2 pre events.
Products: hn_NE_major (main: ferndale_ccdt_hn_v2_s07, sel_NE, all eras, era_major), hn_NE_strict, NE_noHN (strong motion
  left out), main_sameera_cc07 (56 stations, sel_main, same era).
Outputs data/sci/ferndale_vpvs_rep/straddle_{fits,support,pairs,synth}.csv, straddle.json; figure figures/fd_vpvs_straddle.png
Usage: OMP_NUM_THREADS=1 ~/anaconda3/envs/lfe/bin/python -I scripts/sci_fd_vpvs_straddle.py --procs 14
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
T64 = TS('2022-12-20 10:34')
OUT = f'{ROOT}/data/sci/ferndale_vpvs_rep'
ZONE = dict(x=(-10, 35), y=(-3, 3), z=(12, 24))
BOX = dict(x=(-15, 40), y=(-12, 12), z=(10, 30))
PRODS = ['hn_NE_major', 'hn_NE_strict', 'NE_noHN', 'main_sameera_cc07']
SLOPE, XREP = -1.47, 1.35                                            # repeater healing curve, ms per decade over 1.35 s of S path
_G = {}


def ns(t):
    return np.datetime64(TS(t), 'ns')


def rows(prod, famset):
    Q = REP.load(prod, famset, _G['a'])
    R = _G['R']
    inb = R.fx.between(*BOX['x']) & R.fy.between(*BOX['y']) & R.depth.between(*BOX['z'])
    fam = _G['fam'][famset]
    f = fam.reindex(R.index)
    ok = R[inb & f.notna() & (f >= 0)].assign(f=f)
    g = ok.groupby('f').t.agg(pre=lambda s: (s < T64).sum(), post=lambda s: (s >= T64).sum())
    sf = set(g.index[(g.pre > 0) & (g.post > 0)].astype(int))
    Q = Q[Q.fam.isin(sf)].copy()
    ai, aj = (Q.ti.values >= ns(T64)).astype(float), (Q.tj.values >= ns(T64)).astype(float)
    Q['A'] = aj - ai
    Q['XS'] = Q.XB_j.values * aj - Q.XB_i.values * ai
    Q['e'] = Q.e_col.values
    Q['H'] = 0.0
    dj = np.maximum((Q.tj.values - ns(T64)) / np.timedelta64(1, 'D'), 0.01)
    Q['ltj'] = np.where(aj > 0, np.log10(dj), np.nan)
    # pseudo date per family: between the two middle pre-M6.4 members
    pt = {}
    for fm, gg in R[R.t < T64].assign(f=f).groupby('f'):
        if int(fm) in sf and len(gg) >= 2:
            tt = np.sort(gg.t.values)
            k = len(tt) // 2
            pt[int(fm)] = tt[k - 1] + (tt[k] - tt[k - 1]) / 2
    pdt = np.array([pt.get(int(x), np.datetime64('NaT')) for x in Q.fam], dtype='datetime64[ns]')
    pre = (Q.tj.values < ns(T64))
    Q['P'] = np.where(pre & ~np.isnat(pdt), (Q.tj.values >= pdt).astype(float) - (Q.ti.values >= pdt).astype(float), 0.0)
    Q['pre_pair'] = pre
    Q['syn_step'] = 0.003 * Q.A
    Q['syn_x'] = 0.01 * Q.XS
    return Q


def fit(D, cols, nboot, seed, era, drop=None, synth=None):
    a = _G['a']
    F = TL.fit(D, ['all'], np.array([ns(TS('2000-01-01')), ns(TS('2027-01-01'))]), ['all'], a, controls=(), split_static=False, min_sta=a.min_sta,
               dx_prior=a.prior, nboot=nboot, seed=seed, drop_sta=drop, era_terms=era, extra=cols, keep=True, synth=synth)
    if F is None:
        return None
    out = dict(n_pairs=F['n_pairs'], n_rows=F['n_rows'], n_sta=F['n_sta'], res_ms=F['res_ms'])
    for c in cols:
        i = F['names'].index('x:' + c)
        sc = 100.0 if c == 'XS' else 1000.0
        out[f'{c}_est'] = F['est'][i] * sc
        if 'boot' in F:
            b = F['boot'][:, i] * sc
            out[f'{c}_sd'] = max(TL.spread(b), float(np.nanstd(b)))
        out[f'{c}_retained'] = float((F['At'][:, i] ** 2).sum() / max((F['Aw'][:, i] ** 2).sum(), 1e-300))
    if synth:
        S0, S1, _ = F['synth']
        for c in cols:
            i = F['names'].index('x:' + c)
            sc = 100.0 if c == 'XS' else 1000.0
            out[f'{c}_syn_scatter'] = S0[:, i].std(ddof=1) * sc
            out[f'{c}_syn_response'] = float((S1[:, i] - S0[:, i]).mean()) * sc
    return out


def job(t):
    kind, prod, famset, fam, model, seed, drop, extra = t
    Q = _G['Q'][(prod, famset)]
    era = bool(Q.era_terms.iloc[0])
    D = Q if fam is None else Q[Q.fam == fam]
    if model == 'noquake':
        D = D[D.pre_pair]
        cols = ['P']
    else:
        cols = ['A'] if model == 'step' else ['A', 'XS']
    syn = None
    if kind == 'synth':
        syn = dict(grad_err=0.2, n=_G['a'].nsyn, noise=0.7, seed=seed, bins=[], step=0.0, offset_cols=['ox', 'oy', 'oz'])
        if extra:
            syn['column'] = extra
    r = fit(D, cols, _G['a'].nboot if kind == 'fit' else 0, seed, era, drop=drop, synth=syn)
    return dict(kind=kind, product=prod, famset=famset, fam=fam, model=model, dropped=drop, signal=extra, **(r or {}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--procs', type=int, default=14)
    ap.add_argument('--prior', type=float, default=0.03)
    ap.add_argument('--min-sta', type=int, default=4)
    ap.add_argument('--nboot', type=int, default=300)
    ap.add_argument('--nsyn', type=int, default=30)
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    pd.set_option('display.width', 300, 'display.max_columns', 40, 'display.max_colwidth', 120, 'display.float_format', lambda v: f'{v:.3g}')
    xy = IS.fault_xy()
    R = pd.read_csv(f'{ROOT}/data/sci/ferndale_hypodd/run_main/reloc.csv').set_index('id')
    R['fx'], R['fy'] = xy(R.lat.values, R.lon.values)
    R['t'] = pd.to_datetime(R.time.str[:19])
    C = pd.read_csv(f'{ROOT}/data/sci/repeaters_2008_2026/clusters.csv').set_index('EventID')
    Ev = pd.read_csv(f'{ROOT}/data/sci/slip_history/events.csv')
    Ev = Ev[Ev.version == 'allM'].set_index('EventID')
    fam = {'fixed_90': C.fixed_90, 'fixed_95': C.fixed_95, 'allM': Ev.fam}
    _G.update(a=a, R=R, fam=fam)
    REP._G.update(a=a, R=R, fam=fam, dist=pd.Series(dtype=float))
    TL.BLOCKS, TL.BNAME = {'XP': dict(ZONE)}, {'XP': 'region'}        # X = S time in the fault zone
    rays = TL.load_rays(f'{ROOT}/data/sci/ferndale_4d_all56')
    rx = TL.load_rays(f'{ROOT}/data/sci/ferndale_4d_hn')
    TL._G.update(a=a, rays=pd.concat([rays, rx[~rx.index.isin(rays.index)]]), rows={})
    Qs = {}
    for prod in PRODS:
        Qs[(prod, 'fixed_90')] = rows(prod, 'fixed_90')
    for fs in ('fixed_95', 'allM'):
        Qs[('hn_NE_major', fs)] = rows('hn_NE_major', fs)
    _G['Q'] = Qs
    Q = Qs[('hn_NE_major', 'fixed_90')]
    n = Q.groupby(['ki', 'kj']).sta.transform('size')
    Q5 = Q[n >= a.min_sta]
    st = Q5[Q5.A != 0]
    # support per family
    sup = []
    for fm, g in st.groupby('fam'):
        ev = R.loc[list(set(g.evid_i) | set(g.evid_j))]
        cr = g[np.maximum(g.XB_i, g.XB_j) > 0.3].sta.value_counts()
        allrows = g.sta.value_counts()
        tj = np.sort(g.drop_duplicates(['ki', 'kj']).tj.values)
        lt = np.log10(np.maximum((g.drop_duplicates('evid_j').tj.values - ns(T64)) / np.timedelta64(1, 'D'), 0.01))
        sup.append(dict(fam=int(fm), x=float(ev.fx.mean()), y=float(ev.fy.mean()), z=float(ev.depth.mean()), n_pairs=int(g.groupby(['ki', 'kj']).ngroups),
                        n_rows=len(g), n_sta=int(g.sta.nunique()), n_early=int(g.evid_i.nunique()), n_late=int(g.evid_j.nunique()),
                        late_days=', '.join(f'{(t - ns(T64)) / np.timedelta64(1, "D"):.0f}' for t in np.unique(g.tj.values)),
                        n_cross_rows=int(cr.sum()), cross_sta=' '.join(f'{s.split(".")[1]}:{c}' for s, c in cr.items()),
                        top_station=allrows.index[0], top_share=float(allrows.iloc[0] / allrows.sum()), X_med_cross=float(np.median(np.maximum(g.XB_i, g.XB_j)[np.maximum(g.XB_i, g.XB_j) > 0.3])) if len(cr) else 0.0,
                        heal_pred_ms=float(np.mean(SLOPE * (lt - np.log10(190)))), heal_pred_pct=float(np.mean(SLOPE / (XREP * 10) * (lt - np.log10(190))))))
    SP = pd.DataFrame(sup)
    SP.to_csv(f'{OUT}/straddle{a.tag}_support.csv', index=False)
    Q5[Q5.A != 0].drop_duplicates(['ki', 'kj'])[['evid_i', 'evid_j', 'fam', 'ti', 'tj', 'sep_km']].to_csv(f'{OUT}/straddle{a.tag}_pairs.csv', index=False)
    print(f'families with members before and after the M6.4 (fixed_90, box x -15..40, |y| <= 12, 10-30 km): {sorted(Q.fam.unique())}; straddling pairs with '
          f'>= {a.min_sta} stations: {st.groupby(["ki", "kj"]).ngroups} ({len(st)} rows), all pairs of these families in the fit: {Q5.groupby(["ki", "kj"]).ngroups}')
    print('\n== support per family (straddling pairs, main product); cross = rows with > 0.3 s of S in the fault zone; heal_pred = repeater healing excess at '
          'the time of the later events relative to 90-365 d (ms over 1.35 s of path; % for the fault-zone term)')
    print(SP.to_string(index=False))
    jobs, sd = [], 0
    for prod in PRODS:
        for model in ('step', 'cross', 'noquake'):
            jobs.append(('fit', prod, 'fixed_90', None, model, sd := sd + 1, None, None))
            stas = sorted(Qs[(prod, 'fixed_90')].sta.unique())
            jobs += [('jack', prod, 'fixed_90', None, model, 0, s, None) for s in stas]
    for fs in ('fixed_95', 'allM'):
        for model in ('step', 'cross'):
            jobs.append(('fit', 'hn_NE_major', fs, None, model, sd := sd + 1, None, None))
    for fm in sorted(Q.fam.unique()):
        for model in ('step', 'cross'):
            jobs.append(('fit', 'hn_NE_major', 'fixed_90', int(fm), model, sd := sd + 1, None, None))
            stas = sorted(Q[Q.fam == fm].sta.unique())
            jobs += [('jack', 'hn_NE_major', 'fixed_90', int(fm), model, 0, s, None) for s in stas]
    for model, sig in (('cross', None), ('cross', 'syn_step'), ('cross', 'syn_x')):
        jobs.append(('synth', 'hn_NE_major', 'fixed_90', None, model, 77, None, sig))
    with Pool(a.procs) as p:
        res = list(p.imap(job, jobs, chunksize=4))
    A = pd.DataFrame(res)
    F = A[A.kind == 'fit'].copy()
    J = A[A.kind == 'jack']
    for (prod, fm, model), g in J.groupby(['product', J.fam.fillna(-1), 'model']):
        k = F.index[(F['product'] == prod) & (F.fam.fillna(-1) == fm) & (F.model == model) & (F.famset == 'fixed_90')]
        if not len(k):
            continue
        for c in ('A', 'XS', 'P'):
            if f'{c}_est' in g and np.isfinite(F.loc[k[0]].get(f'{c}_est', np.nan)):
                d = g[f'{c}_est'].values - F.loc[k[0], f'{c}_est']
                ok = np.isfinite(d)
                if ok.sum() > 2:
                    dd = d[ok]
                    F.loc[k[0], f'{c}_jk'] = float(np.sqrt((len(dd) - 1) / len(dd) * ((dd - dd.mean()) ** 2).sum()))
                    F.loc[k[0], f'{c}_jk_sta'] = g.dropped.values[ok][int(np.argmax(np.abs(dd)))]
    for c in ('A', 'XS', 'P'):
        if f'{c}_sd' in F:
            F[f'{c}_noise'] = F[[f'{c}_sd', f'{c}_jk']].max(axis=1) if f'{c}_jk' in F else F[f'{c}_sd']
    F.to_csv(f'{OUT}/straddle{a.tag}_fits.csv', index=False)
    Sy = A[A.kind == 'synth']
    Sy.to_csv(f'{OUT}/straddle{a.tag}_synth.csv', index=False)
    cols = [c for c in ['product', 'famset', 'fam', 'model', 'A_est', 'A_sd', 'A_jk', 'A_jk_sta', 'A_noise', 'A_retained', 'XS_est', 'XS_sd', 'XS_jk', 'XS_jk_sta',
                        'XS_noise', 'XS_retained', 'P_est', 'P_noise', 'n_pairs', 'n_rows', 'n_sta', 'res_ms'] if c in F]
    print('\n== pooled fits. A = S-P step common to the stations across the M6.4 (ms; positive = S-P larger after); XS = change along the S path in the fault zone '
          '(% Vp/Vs at fixed Vp, crossing rays minus the rest); P = no-quake pseudo step before the M6.4 (ms). noise = max(event bootstrap, station jackknife)')
    print(F[F.fam.isna()][cols].to_string(index=False))
    print('\n== per family (main product)')
    print(F[F.fam.notna()][cols].to_string(index=False))
    print('\n== synthetic recovery (cross model, real pairs; per-event noise; 20 % gradient error): syn_step = +3 ms common step; syn_x = +1 % along X')
    print(Sy[[c for c in Sy.columns if c.endswith(('syn_scatter', 'syn_response')) or c in ('signal',)]].to_string(index=False))
    m = F[(F.fam.isna()) & (F['product'] == 'hn_NE_major') & (F.famset == 'fixed_90')]
    ms, mc = m[m.model == 'step'].iloc[0], m[m.model == 'cross'].iloc[0]
    hp = float((SP.heal_pred_ms * SP.n_pairs).sum() / SP.n_pairs.sum())
    hpp = float((SP.heal_pred_pct * SP.n_pairs).sum() / SP.n_pairs.sum())
    print(f'\nHEALING COMPARISON: pair-weighted repeater-curve excess at the later events (relative to 90-365 d): {hp:+.2f} ms over 1.35 s of path; '
          f'{hpp:+.3f} % for the fault-zone term. Measured: common step {ms.A_est:+.2f} ± {ms.A_noise:.2f} ms; fault-zone term {mc.XS_est:+.2f} ± {mc.XS_noise:.2f} %. '
          '(The coseismic step itself is not in the curve: the curve gives only the healing part after the later events.)')
    json.dump(dict(params=vars(a), zone=ZONE, box=BOX, families=[int(x) for x in sorted(Q.fam.unique())], heal_pred_ms=hp, heal_pred_pct=hpp),
              open(f'{OUT}/straddle{a.tag}.json', 'w'), indent=1)
    print(f'\nwritten {OUT}/straddle_*.csv')


if __name__ == '__main__':
    main()
