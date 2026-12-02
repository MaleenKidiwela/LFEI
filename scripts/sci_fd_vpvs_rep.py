#!/usr/bin/env python3
"""Repeater-only S-P time-lapse on the Ferndale fault, 2022-26 (user-approved task 2026-12-01; revised after
plans/ferndale_vpvs_rep_code_review.md, fixes 1-7): a test of the region-1 candidate log-time slope
(scripts/sci_fd_vpvs_timeseries.py) without the aftershock-migration caveat.

Idea
  Only pairs whose two events belong to the same repeating family are used. Family members re-rupture nearly the same
  patch, so the relative-position term can be referenced to co-location and damped, and a station-common S-P change is
  not removed with it. Toy numbers: S-P gradient 0.12 s/km x 0.1 km = 12 ms of pattern over the stations; a candidate
  trend of 1-3 ms per decade that is the same at every station.

Sign (fix 1): pairs are ordered t_j > t_i and L = log10 t_j - log10 t_i > 0, so S-P(t) = const + s log10 t.
  s < 0 = S-P LARGER early, shrinking with time = a seismic-velocity reduction at the M6.4 that heals with log time.
  Readings over the S path inside the on-fault box (median 1.35 s; 1 % = 13.5 ms): Vs-only change (fixed Vp): Vp/Vs
  excess of |s| / 13.5 % per decade; equal Vp and Vs drop delta: S-P rises by 0.44 delta T_S, i.e. a velocity drop of
  |s| / (0.44 x 13.5) % per decade.

Data
  Families: data/sci/repeaters_2008_2026/clusters.csv (fixed_90 main; fixed_95 check) and
            data/sci/slip_history/events.csv version allM (check); same family = same label >= 0.
  S-P products (reviewed v2): main = data/sci/ferndale_ccdt_hn_v2_s07 sel_NE, all eras with station x era terms,
            era_major for the strong-motion stations (PROVISIONAL until the HN review passes);
            checks: ferndale_ccdt_v2_s07 sel_NE (no strong motion), ferndale_ccdt_v2_s07 sel_main same_era (cc0.7),
            ferndale_ccdt_v2 sel_main same_era (cc0.8), hn product with the strict era rule.
  Positions / rays: hypoDD run_main with data/sci/ferndale_4d_all56 + data/sci/ferndale_4d_hn.
  On-fault: both events |y| <= 3 km of the fitted trace, x -10..35 km, depth 12..28 km, after the M6.4.
  Magnitudes: reloc.csv mag.

Position term (fix 2)
  The catalogue offsets of family members are wrong by ~0.3 km (median catalogue separation 346 m); free per-pair
  corrections point back to co-location and the data place family members within ~0.1 km of each other.
  Main: co-located reference e' = e + G . (catalogue offset) (the catalogue offset is removed from the prediction) with
  a Gaussian prior of --prior (0.03) km per component. Variants: co-located with 0.01 / 0.1 km; catalogue reference with
  0.1 km (the first version's main); position free (>= 5 stations). retained = share of the L column left after the
  position term.

Model (fit of scripts/sci_fd_pair_timelapse.py, X = 1 at every station, result in ms)
  e'_k = G_k . dx + s (L_j - L_i) + d (H_j - H_i) [+ m (M_j - M_i)] + station x era terms
  L = log10(days since the M6.4, clipped at 0.01 d), H = 1 after the M7.0, M = magnitude. Pairs need >= --min-sta (4)
  stations (free position: 5). Noise = max(event bootstrap, station jackknife) for every variant (fix 5).
  Bins (links only, co-located reference): A 0-3 d (A1 0-0.3 d merged into it: it had one link pair), B 3-30 d,
  D 30-90 d, E 90-365 d (reference), F 1 yr - M7.0, H first year after the M7.0, I later; station jackknife (fix 3).

Tests and checks
  products, era rules, family sets, position treatments; magnitude-difference term; before the M7.0 only; east / west
  half (family centroid x < / >= 8 km); later event east / west of the earlier (catalogue); without the Fortuna-end
  families (x >= 25 km); leave one family out; pair subsets: earlier event in the first 3 d and later after 30 d, both
  in the first 3 d, both after 30 d (fix 4); station splits: near (<= 25 km from the rupture centre x 8 km on the trace)
  / far, strong-motion (NP, CE) / rest; per-station slopes (one slope column per station with >= 30 rows) against
  distance (fix 4); shuffled event times (--nshuffle); synthetic recovery (real pairs; noise per station as observed,
  half of it per event x station; 20 % gradient error): no change, 'heal' = a +1 % Vp/Vs excess at 1 d that decays to 0
  at 1000 d (S-P larger early: about -5 ms/decade), +10 ms step at the M7.0.
  No-quake tests with power (fix 7): (a) same-family pairs beside the fault (x -15..40, |y| <= 12, 12-28 km) between the
  2014 M6.8 (2014-03-10, offshore) and the Petrolia doublet, against log time since the 2014 M6.8; (b) random pseudo
  origins 2014-06 .. 2021-06 (--npseudo), pairs of those families after the origin and before the doublet, with the pairs
  resampled so that their span distribution (L) matches that of the post-M6.4 pairs. The spread of (b) is the no-quake
  floor of the slope.

Outputs data/sci/ferndale_vpvs_rep/: rep_results.csv (slope fits), rep_family.csv, rep_bins.csv, rep_station.csv,
  rep_reference.csv, rep_shuffle.csv, rep_synth.csv, rep_jackknife.csv, rep_pairs.csv, rep.json;
  draft figure figures/fd_vpvs_rep.png (scripts/fig_fd_vpvs_rep.py)
Usage: OMP_NUM_THREADS=1 ~/anaconda3/envs/lfe/bin/python -I scripts/sci_fd_vpvs_rep.py --procs 14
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
import sci_fd_insitu_cc as IS                                        # noqa: E402

TS = pd.Timestamp
T64, T70, TDB, TEND, T68 = TS('2022-12-20 10:34'), TS('2024-12-05 18:44'), TS('2021-12-20 20:10'), TS('2027-01-01'), TS('2014-03-10 05:18')
D_ = pd.Timedelta
OUT = f'{ROOT}/data/sci/ferndale_vpvs_rep'
ONF = dict(x=(-10, 35), y=(-3, 3), z=(12, 28))
NEAR = dict(x=(-15, 40), y=(-12, 12), z=(12, 28))
PROD = {'hn_NE_major': ('ferndale_ccdt_hn_v2_s07', 'sel_NE', False, 'column'), 'NE_noHN': ('ferndale_ccdt_v2_s07', 'sel_NE', False, ''),
        'main_sameera_cc07': ('ferndale_ccdt_v2_s07', 'sel_main', True, ''), 'main_sameera_cc08': ('ferndale_ccdt_v2', 'sel_main', True, ''),
        'hn_NE_strict': ('ferndale_ccdt_hn_v2_s07', 'sel_NE', False, '')}
BINS = [('A', T64), ('B', T64 + D_('3D')), ('D', T64 + D_('30D')), ('E', T64 + D_('90D')), ('F', T64 + D_('365D')), ('H', T70), ('I', T70 + D_('365D'))]
L3, L30 = np.log10(3.0), np.log10(30.0)
_G = {}


def ns(t):
    return np.datetime64(TS(t), 'ns')


def inbox(R, b):
    return R.fx.between(*b['x']) & R.fy.between(*b['y']) & R.depth.between(*b['z'])


def station_dist():
    xy = IS.fault_xy()
    sl = []
    for fn in ('sta_ncedc', 'sta_iris', 'sta_ncedc_wide', 'sta_iris_wide'):
        p = f'{ROOT}/data/stations/{fn}.txt'
        if os.path.exists(p):
            sl.append(pd.read_csv(p, sep='|', comment='#', header=None, usecols=[0, 1, 2, 3], names=['net', 'sta', 'lat', 'lon']))
    sl.append(pd.read_csv(f'{ROOT}/data/sci/ferndale_hn/cha_hn.txt', sep='|', comment='#', header=None, usecols=[0, 1, 4, 5], names=['net', 'sta', 'lat', 'lon']))
    s = pd.concat(sl)
    s['code'] = s.net.astype(str).str.strip() + '.' + s.sta.astype(str).str.strip()
    s = s.groupby('code')[['lat', 'lon']].median()
    s.loc['NP.15821'] = (40.69765, -124.19183)
    s.loc['NP.15820'] = (40.69901, -124.20100)
    fx, fy = xy(s.lat.values, s.lon.values)
    return pd.Series(np.hypot(fx - 8.0, fy), index=s.index)          # km from the rupture centre (x 8 km on the trace)


def load(prod, famset, a):
    sp, sel, same, era = PROD[prod]
    ns_ = SimpleNamespace(sp=f'{ROOT}/data/sci/{sp}', sp_extra='', era_major=era, reloc='', err_floor=0.003, max_sep=1.5, max_sep_link=1.5)
    Q = TL.load_rows(ns_, sel, same)[0]
    fam = _G['fam'][famset]
    fi, fj = fam.reindex(Q.evid_i).values, fam.reindex(Q.evid_j).values
    ok = np.isfinite(fi) & (fi == fj) & (fi >= 0)
    Q = Q[ok].copy()
    Q['fam'] = fi[ok].astype(int)
    R = _G['R']
    p = R[['fx', 'fy', 'depth']]
    pi, pj = p.reindex(Q.evid_i).values, p.reindex(Q.evid_j).values
    Q['fox'], Q['foy'], Q['foz'] = pj[:, 0] - pi[:, 0], pj[:, 1] - pi[:, 1], pj[:, 2] - pi[:, 2]
    Q['fxm'] = 0.5 * (pi[:, 0] + pj[:, 0])
    pt = R[['x', 'y', 'depth']]
    ti_, tj_ = pt.reindex(Q.evid_i).values, pt.reindex(Q.evid_j).values
    Q['ox'], Q['oy'], Q['oz'] = (tj_[:, 0] - ti_[:, 0]) / 1e3, (tj_[:, 1] - ti_[:, 1]) / 1e3, tj_[:, 2] - ti_[:, 2]
    Q['e_cat'] = Q.e.values
    Q['e_col'] = Q.e.values + Q.g0 * Q.ox + Q.g1 * Q.oy + Q.g2 * Q.oz    # co-located reference: catalogue offset taken out of the prediction
    mg = R['mag']
    Q['dM'] = np.nan_to_num(mg.reindex(Q.evid_j).values - mg.reindex(Q.evid_i).values)
    on, near = inbox(R, ONF), inbox(R, NEAR)
    Q['on'] = on.reindex(Q.evid_i).fillna(False).values & on.reindex(Q.evid_j).fillna(False).values
    Q['near'] = near.reindex(Q.evid_i).fillna(False).values & near.reindex(Q.evid_j).fillna(False).values
    Q['XB_i'], Q['XB_j'] = Q.XP_i.values, Q.XP_j.values                 # S time in the on-fault box
    Q['XP_i'], Q['XP_j'] = 1.0, 1.0                                      # station-common term (ms)
    Q['era_terms'] = not same
    return Q


def add_time(D, T0):
    li = np.log10(np.maximum((D.ti.values - ns(T0)) / np.timedelta64(1, 'D'), 0.01))
    lj = np.log10(np.maximum((D.tj.values - ns(T0)) / np.timedelta64(1, 'D'), 0.01))
    D = D.assign(li=li, lj=lj, L=lj - li, lin=(D.tj.values - D.ti.values) / np.timedelta64(1, 'D') / 365.25)
    return D


def post_rows(Q):
    D = add_time(Q[Q.on & (Q.ti.values >= ns(T64))].copy(), T64)
    D['H'] = (D.tj.values >= ns(T70)).astype(float) - (D.ti.values >= ns(T70)).astype(float)
    amp = lambda l_: 0.01 * np.clip(1 - l_ / 3.0, 0, None)             # noqa: E731  +1 % Vp/Vs at 1 d decaying to 0 at 1000 d (S-P larger early)
    D['syn_heal'] = D.XB_j * amp(D.lj.values) - D.XB_i * amp(D.li.values)
    D['syn_m70'] = 0.010 * D.H
    return D


def fit_slope(D, a, prior, min_sta, nboot, seed, era, drop=None, step=True, keep=False, synth=None, extra=()):
    cols = ['L'] + (['H'] if step and D.H.abs().sum() > 0 else []) + list(extra)
    F = TL.fit(D, ['all'], np.array([ns(TS('2000-01-01')), ns(TEND)]), ['all'], a, controls=(), split_static=False, min_sta=min_sta,
               dx_prior=prior, nboot=nboot, seed=seed, drop_sta=drop, era_terms=era, extra=cols, keep=keep, synth=synth)
    if F is None:
        return None
    out = dict(n_pairs=F['n_pairs'], n_rows=F['n_rows'], n_sta=F['n_sta'], n_events=F['n_events'], res_ms=F['res_ms'])
    for c in cols:
        i = F['names'].index('x:' + c)
        k = {'dM': 'M', 'lin': 'Y'}.get(c, c)
        out[f'{k}_est'] = F['est'][i] * 1000
        if 'boot' in F:
            b = F['boot'][:, i] * 1000
            out[f'{k}_sd'] = max(TL.spread(b), float(np.nanstd(b)))
            out[f'{k}_lo95'], out[f'{k}_hi95'] = float(np.nanquantile(b, 0.025)), float(np.nanquantile(b, 0.975))
        if 'At' in F:
            out[f'{k}_retained'] = float((F['At'][:, i] ** 2).sum() / max((F['Aw'][:, i] ** 2).sum(), 1e-300))
    if synth:
        S0, S1, res = F['synth']
        i = F['names'].index('x:L')
        out.update(syn_nochange_mean=S0[:, i].mean() * 1000, syn_scatter=S0[:, i].std(ddof=1) * 1000, syn_response=float((S1[:, i] - S0[:, i]).mean()) * 1000,
                   syn_res_ms=res)
        if 'x:H' in F['names']:
            j = F['names'].index('x:H')
            out.update(syn_step_scatter=S0[:, j].std(ddof=1) * 1000, syn_step_response=float((S1[:, j] - S0[:, j]).mean()) * 1000)
    return out


def subset(D, kw):
    sub = kw.get('sub')
    if sub == 'preM7':
        D = D[D.tj.values < ns(T70)]
    elif sub == 'east':
        D = D[D.fxm >= 8]
    elif sub == 'west':
        D = D[D.fxm < 8]
    elif sub == 'later_east':
        D = D[D.fox > 0]
    elif sub == 'later_west':
        D = D[D.fox < 0]
    elif sub == 'fam':
        D = D[D.fam == kw['fam']]
    elif sub == 'nofam':
        D = D[D.fam != kw['fam']]
    elif sub == 'nofortuna':
        D = D[D.fxm < 25]
    elif sub == 'early_late':
        D = D[(D.li < L3) & (D.lj > L30)]
    elif sub == 'both_early':
        D = D[D.lj < L3]
    elif sub == 'both_late':
        D = D[D.li > L30]
    sta = kw.get('sta')
    if sta is not None:
        D = D[D.sta.isin(sta)]
    return D


def prep(kw, prod, famset):
    Q = _G['Q'][(prod, famset)]
    D = post_rows(Q)
    D = D.assign(e=D.e_cat.values if kw.get('ref') == 'cat' else D.e_col.values)
    return subset(D, kw), bool(Q.era_terms.iloc[0]) if len(Q) else False


def job(t):
    kind, name, prod, famset, kw, seed = t
    a = _G['a']
    prior, min_sta = kw.get('prior', a.prior), kw.get('min_sta', a.min_sta)
    extra = (['dM'] if kw.get('mag') else []) + (['lin'] if kw.get('lin') else [])
    if kind in ('ref68', 'ref68lin', 'pseudo'):
        Q = _G['Q'][(prod, famset)]
        era = bool(Q.era_terms.iloc[0])
        T0 = TS(kw['origin']) if kind == 'pseudo' else T68
        D = Q[Q.near & (Q.ti.values >= ns(T0)) & (Q.tj.values < ns(TDB))].copy()
        D = add_time(D, T0).assign(H=0.0)
        D = D.assign(e=D.e_col.values)
        if kind == 'ref68lin':                                         # linear trend, ms per year (L column replaced by the time difference)
            D = D.assign(L=D.lin.values)
        if kind == 'pseudo' and len(D):                                # resample the pairs to the post-M6.4 span distribution
            pr = D.drop_duplicates(['ki', 'kj'])[['ki', 'kj', 'L']]
            tgt = _G['spans']
            edges = np.quantile(tgt, np.linspace(0, 1, 6))
            edges[0], edges[-1] = -1, 99
            tb = np.histogram(tgt, edges)[0] / len(tgt)
            rng = np.random.default_rng(seed)
            cb = np.digitize(pr.L.values, edges[1:-1])
            pick = []
            for k in range(len(tb)):
                idx = np.flatnonzero(cb == k)
                if len(idx):
                    pick += list(rng.choice(idx, max(1, int(round(tb[k] * len(pr)))), replace=True))
            keep = pr.iloc[np.unique(pick)]
            D = D.merge(keep[['ki', 'kj']], on=['ki', 'kj'])
        r = fit_slope(D, a, prior, min_sta, 0 if kind == 'pseudo' else a.nboot, seed, era, step=False)
        pr = D.drop_duplicates(['ki', 'kj'])
        return dict(kind=kind, name=name, product=prod, famset=famset, origin=str(T0)[:10], span_med=float(pr.L.median()) if len(pr) else np.nan,
                    span_max=float(pr.L.max()) if len(pr) else np.nan, n_early_late=int(((pr.li < L3) & (pr.lj > L30)).sum()) if len(pr) else 0, **(r or {}))
    D, era = prep(kw, prod, famset)
    if kind == 'shuffle':
        rng = np.random.default_rng(seed)
        ev = pd.concat([pd.Series(D.li.values, index=D.evid_i.values), pd.Series(D.lj.values, index=D.evid_j.values)])
        ev = ev[~ev.index.duplicated()]
        sh = pd.Series(rng.permutation(ev.values), index=ev.index)
        D = D.assign(L=sh.reindex(D.evid_j).values - sh.reindex(D.evid_i).values)
        r = fit_slope(D, a, prior, min_sta, 0, seed, era)
        return dict(kind=kind, name=name, product=prod, L_est=r['L_est'] if r else np.nan)
    if kind == 'jack':
        r = fit_slope(D, a, prior, min_sta, 0, seed, era, drop=kw['drop'], extra=extra)
        return dict(kind=kind, name=name, product=prod, famset=famset, dropped=kw['drop'], **(r or {}))
    if kind == 'synth':
        syn = dict(grad_err=0.2, n=a.nsyn, noise=0.7, seed=seed, bins=[], step=0.0, offset_cols=['ox', 'oy', 'oz'])
        if kw.get('column'):
            syn['column'] = kw['column']
        r = fit_slope(D, a, prior, min_sta, 0, seed, era, synth=syn)
        return dict(kind=kind, name=name, product=prod, signal=kw.get('column') or 'none', **(r or {}))
    if kind == 'persta':                                               # one slope column per station
        cnt = D.sta.value_counts()
        stas = sorted(cnt.index[cnt >= 30])
        D = D.assign(**{f'L_{s}': D.L.values * (D.sta.values == s) for s in stas})
        F = TL.fit(D, ['all'], np.array([ns(TS('2000-01-01')), ns(TEND)]), ['all'], a, controls=(), split_static=False, min_sta=min_sta,
                   dx_prior=prior, nboot=a.nboot, seed=seed, era_terms=era, extra=[f'L_{s}' for s in stas] + (['H'] if D.H.abs().sum() else []))
        rows = []
        for s in stas:
            i = F['names'].index(f'x:L_{s}')
            b = F['boot'][:, i] * 1000
            rows.append(dict(kind=kind, product=prod, sta=s, n_rows=int(cnt[s]), L_est=F['est'][i] * 1000, L_sd=max(TL.spread(b), float(np.nanstd(b))),
                             dist_km=float(_G['dist'].get(s, np.nan))))
        return rows
    if kind in ('bins', 'binsjack'):
        L = [b[0] for b in BINS]
        E = np.array([ns(b[1]) for b in BINS] + [ns(TEND)])
        F = TL.fit(D, L, E, ['E'], a, controls=(), split_static=True, min_sta=min_sta, dx_prior=prior, nboot=a.nboot if kind == 'bins' else 0,
                   seed=seed, era_terms=era, keep=kind == 'bins', drop_sta=kw.get('drop'))
        rows = []
        if F is None:
            return rows
        cons = [(f'{b} - E', b, None) for b in L if b != 'E'] + [('M7.0 step: H - F', 'H', 'F')]
        for c in TL.contrasts(F, cons, support=kind == 'bins'):
            r = dict(kind=kind, name=name, product=prod, famset=famset, contrast=c['contrast'], est_ms=c['est_pct'] * 10, dropped=kw.get('drop'))
            if kind == 'bins':
                r.update(sd_ms=c.get('sd_pct', np.nan) * 10, lo95_ms=c.get('lo95_pct', np.nan) * 10, hi95_ms=c.get('hi95_pct', np.nan) * 10,
                         n_link_pairs=c['n_link_pairs'], n_link_ev_late=c['n_link_ev_late'], top_station=c['top_station'], top_share=c['top_share'],
                         estimable=c.get('estimable', True))
            rows.append(r)
        return rows
    r = fit_slope(D, a, prior, min_sta, a.nboot, seed, era, keep=True, extra=extra)
    info = dict(fam=kw.get('fam'), fam_x=float(D.fxm.mean()) if len(D) else np.nan, fam_events=int(len(set(D.evid_i) | set(D.evid_j))),
                span_dec=float(D.L.max()) if len(D) else np.nan)
    return dict(kind=kind, name=name, product=prod, famset=famset, **info, **(r or {}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--procs', type=int, default=14)
    ap.add_argument('--prior', type=float, default=0.03)
    ap.add_argument('--min-sta', type=int, default=4)
    ap.add_argument('--nboot', type=int, default=300)
    ap.add_argument('--nshuffle', type=int, default=150)
    ap.add_argument('--nsyn', type=int, default=30)
    ap.add_argument('--npseudo', type=int, default=100)
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    if a.quick:
        a.nboot, a.nshuffle, a.nsyn, a.npseudo = 40, 20, 6, 12
    os.makedirs(OUT, exist_ok=True)
    pd.set_option('display.width', 300, 'display.max_rows', 500, 'display.max_columns', 60, 'display.float_format', lambda v: f'{v:.3g}')
    xy = IS.fault_xy()
    R = pd.read_csv(f'{ROOT}/data/sci/ferndale_hypodd/run_main/reloc.csv').set_index('id')
    R['fx'], R['fy'] = xy(R.lat.values, R.lon.values)
    C = pd.read_csv(f'{ROOT}/data/sci/repeaters_2008_2026/clusters.csv').set_index('EventID')
    Ev = pd.read_csv(f'{ROOT}/data/sci/slip_history/events.csv')
    Ev = Ev[Ev.version == 'allM'].set_index('EventID')
    dist = station_dist()
    _G.update(a=a, R=R, fam={'fixed_90': C.fixed_90, 'fixed_95': C.fixed_95, 'allM': Ev.fam}, dist=dist)
    TL.BLOCKS = {'XP': dict(ONF)}                                        # S time in the on-fault box (unit conversion and the synthetic)
    TL.BNAME = {'XP': 'region'}
    rays = TL.load_rays(f'{ROOT}/data/sci/ferndale_4d_all56')
    rx = TL.load_rays(f'{ROOT}/data/sci/ferndale_4d_hn')
    TL._G.update(a=a, rays=pd.concat([rays, rx[~rx.index.isin(rays.index)]]), rows={})
    Qs = {}
    for prod in PROD:
        for fs in (['fixed_90', 'fixed_95', 'allM'] if prod == 'hn_NE_major' else ['fixed_90']):
            Qs[(prod, fs)] = load(prod, fs, a)
    _G['Q'] = Qs
    main_ = ('hn_NE_major', 'fixed_90')
    Dm = post_rows(Qs[main_])
    Dm5 = Dm[Dm.groupby(['ki', 'kj']).sta.transform('size') >= a.min_sta]
    pr = Dm5.drop_duplicates(['ki', 'kj'])
    _G['spans'] = pr.L.values
    pr[['evid_i', 'evid_j', 'fam', 'ti', 'tj', 'li', 'lj', 'L', 'H', 'fox', 'foy', 'foz', 'fxm', 'sep_km', 'dM']].to_csv(f'{OUT}/rep_pairs.csv', index=False)
    xb = np.r_[Dm5.XB_i.values, Dm5.XB_j.values]
    msp = float(np.median(xb)) * 10
    stas_all = sorted(Dm5.sta.unique())
    near = [s for s in stas_all if dist.get(s, 99) <= 25]
    far = [s for s in stas_all if s not in near]
    hn = [s for s in stas_all if s.startswith(('NP.', 'CE.'))]
    rest = [s for s in stas_all if s not in hn]
    print(f'main: {main_}; on-fault post-M6.4 same-family pairs with >= {a.min_sta} stations: {len(pr)} pairs, {pr.fam.nunique()} families, '
          f'{len(set(pr.evid_i) | set(pr.evid_j))} events, {int((pr.H != 0).sum())} pairs across the M7.0; stations {Dm5.sta.nunique()} '
          f'(near <= 25 km: {len(near)}, strong motion: {len(hn)})')
    print(f'S time in the on-fault box: median {msp / 10:.2f} s -> 1 % Vp/Vs = {msp:.1f} ms. Catalogue separation of the pairs: median '
          f'{pr.sep_km.median() * 1000:.0f} m (catalogue error; the data place family members within ~0.1 km). Log-time span median {pr.L.median():.2f}, '
          f'max {pr.L.max():.2f} decades; pairs linking the first 3 d to > 30 d: {int(((pr.li < L3) & (pr.lj > L30)).sum())}')
    print('SIGN: pairs ordered t_j > t_i, L = log10 t_j - log10 t_i > 0, S-P(t) = const + s log10 t. s < 0 = S-P LARGER early, shrinking = a seismic-'
          'velocity reduction at the M6.4 that heals with log time.')
    V = [('main', main_[0], 'fixed_90', {})]
    V += [('main', p, 'fixed_90', {}) for p in PROD if p != 'hn_NE_major']
    V += [('main', 'hn_NE_major', fs, {}) for fs in ('fixed_95', 'allM')]
    V += [(n, 'hn_NE_major', 'fixed_90', kw) for n, kw in (
        ('co-located, prior 0.01 km', dict(prior=0.01)), ('co-located, prior 0.1 km', dict(prior=0.1)),
        ('catalogue reference, prior 0.1 km', dict(ref='cat', prior=0.1)), ('position free, >= 5 stations', dict(prior=0.0, min_sta=5)),
        ('magnitude-difference term', dict(mag=True)), ('log + linear time (log term; Y = ms per year)', dict(lin=True)),
        ('before the M7.0 only', dict(sub='preM7')),
        ('east (family x >= 8 km)', dict(sub='east')), ('west (family x < 8 km)', dict(sub='west')),
        ('later event east of the earlier', dict(sub='later_east')), ('later event west of the earlier', dict(sub='later_west')),
        ('without the Fortuna-end families (x >= 25 km)', dict(sub='nofortuna')),
        ('earlier event in the first 3 d, later after 30 d', dict(sub='early_late')), ('both events in the first 3 d', dict(sub='both_early')),
        ('both events after 30 d', dict(sub='both_late')),
        ('stations near (<= 25 km)', dict(sta=near)), ('stations far (> 25 km)', dict(sta=far)),
        ('strong-motion stations only', dict(sta=hn)), ('without the strong-motion stations', dict(sta=rest)))]
    V += [('position free, >= 5 stations', 'main_sameera_cc07', 'fixed_90', dict(prior=0.0, min_sta=5)),
          ('magnitude-difference term', 'main_sameera_cc07', 'fixed_90', dict(mag=True))]
    fams = pr.fam.value_counts()
    for f in fams.index[fams >= 4]:
        V.append((f'family {f}', 'hn_NE_major', 'fixed_90', dict(sub='fam', fam=int(f))))
        V.append((f'without family {f}', 'hn_NE_major', 'fixed_90', dict(sub='nofam', fam=int(f))))
    jobs, sd = [], 0
    for n, p, fs, kw in V:
        jobs.append(('slope', n, p, fs, kw, sd := sd + 1))
        if not n.startswith('family '):
            stas = sorted(subset(prep(kw, p, fs)[0], {}).sta.unique())
            jobs += [('jack', n, p, fs, dict(kw, drop=s), 0) for s in stas]
    for prod in ('hn_NE_major', 'main_sameera_cc07'):
        jobs.append(('bins', 'bins', prod, 'fixed_90', {}, sd := sd + 1))
        stas = sorted(post_rows(Qs[(prod, 'fixed_90')]).sta.unique())
        jobs += [('binsjack', 'bins', prod, 'fixed_90', dict(drop=s), 0) for s in stas]
        jobs.append(('persta', 'per station', prod, 'fixed_90', {}, sd := sd + 1))
        jobs.append(('ref68', 'since the 2014 M6.8', prod, 'fixed_90', {}, sd := sd + 1))
        jobs.append(('ref68lin', '2014-21 linear trend (ms per year)', prod, 'fixed_90', {}, sd := sd + 1))
        rng = np.random.default_rng(5)
        t0 = ns(TS('2014-06-01')).astype('int64')
        t1 = ns(TS('2021-06-01')).astype('int64')
        for k in range(a.npseudo):
            o = TS(int(rng.uniform(t0, t1)))
            jobs.append(('pseudo', 'pseudo origin', prod, 'fixed_90', dict(origin=str(o)), 7000 + k))
        jobs += [('shuffle', 'main', prod, 'fixed_90', {}, 9000 + k) for k in range(a.nshuffle)]
        for col in (None, 'syn_heal', 'syn_m70'):
            jobs.append(('synth', 'main', prod, 'fixed_90', dict(column=col), 77))
    with Pool(a.procs) as p:
        res = list(p.imap(job, jobs, chunksize=4))
    flat = []
    for r in res:
        flat += r if isinstance(r, list) else [r]
    A = pd.DataFrame(flat)
    S = A[A.kind == 'slope'].copy()
    J = A[A.kind == 'jack']
    for (n, p, fs), g in J.groupby(['name', 'product', 'famset']):    # station jackknife for every variant
        k = S.index[(S.name == n) & (S['product'] == p) & (S.famset == fs)]
        if not len(k):
            continue
        k = k[0]
        for c in ('L', 'H', 'M', 'Y'):
            if f'{c}_est' not in g or not np.isfinite(S.loc[k].get(f'{c}_est', np.nan)):
                continue
            d = g[f'{c}_est'].values - S.loc[k, f'{c}_est']
            ok = np.isfinite(d)
            if ok.sum() > 2:
                dd = d[ok]
                S.loc[k, f'{c}_jk'] = float(np.sqrt((len(dd) - 1) / len(dd) * ((dd - dd.mean()) ** 2).sum()))
                S.loc[k, f'{c}_jk_sta'] = g.dropped.values[ok][int(np.argmax(np.abs(dd)))]
    for c in ('L', 'H', 'M', 'Y'):
        if f'{c}_sd' in S:
            S[f'{c}_noise'] = S[[f'{c}_sd', f'{c}_jk']].max(axis=1) if f'{c}_jk' in S else S[f'{c}_sd']
    S.to_csv(f'{OUT}/rep_results.csv', index=False)
    J.to_csv(f'{OUT}/rep_jackknife.csv', index=False)
    Sh = A[A.kind == 'shuffle']
    Sh.to_csv(f'{OUT}/rep_shuffle.csv', index=False)
    Sy = A[A.kind == 'synth']
    Sy.to_csv(f'{OUT}/rep_synth.csv', index=False)
    B = A[A.kind == 'bins'].copy()
    BJ = A[A.kind == 'binsjack']
    for (p, c), g in BJ.groupby(['product', 'contrast']):
        k = B.index[(B['product'] == p) & (B.contrast == c)]
        if len(k):
            d = g.est_ms.values - B.loc[k[0], 'est_ms']
            d = d[np.isfinite(d)]
            if len(d) > 2:
                B.loc[k[0], 'jk_ms'] = float(np.sqrt((len(d) - 1) / len(d) * ((d - d.mean()) ** 2).sum()))
    B['noise_ms'] = B[['sd_ms', 'jk_ms']].max(axis=1) if 'jk_ms' in B else B.sd_ms
    B.to_csv(f'{OUT}/rep_bins.csv', index=False)
    St = A[A.kind == 'persta']
    St.to_csv(f'{OUT}/rep_station.csv', index=False)
    Rf = A[A.kind.isin(['ref68', 'ref68lin', 'pseudo'])]
    Rf.to_csv(f'{OUT}/rep_reference.csv', index=False)
    cols = ['name', 'product', 'famset', 'L_est', 'L_sd', 'L_jk', 'L_jk_sta', 'L_noise', 'L_lo95', 'L_hi95', 'L_retained', 'H_est', 'H_noise', 'M_est', 'M_noise',
            'Y_est', 'Y_noise',
            'n_pairs', 'n_rows', 'n_sta', 'n_events', 'res_ms']
    cols = [c for c in cols if c in S]
    m0 = S[(S.name == 'main') & (S['product'] == 'hn_NE_major') & (S.famset == 'fixed_90')].iloc[0]
    print(f'\n== slope s per decade of time since the M6.4 (L, ms per decade) and the M7.0 step (H, ms); same-family pairs on the fault, 2022-26. '
          f'noise = max(event bootstrap, station jackknife); retained = share of the L column left after the position term. 1 % Vp/Vs = {msp:.1f} ms.')
    print(S[~S.name.str.startswith(('family ', 'without family'))][cols].to_string(index=False))
    print(f'   physical reading of the main slope {m0.L_est:+.2f} ± {m0.L_noise:.2f} ms/decade: S-P larger early; Vs-only (fixed Vp) Vp/Vs excess '
          f'{-m0.L_est / msp:.2f} ± {m0.L_noise / msp:.2f} % per decade; equal Vp and Vs drop {-m0.L_est / (0.44 * msp):.2f} ± '
          f'{m0.L_noise / (0.44 * msp):.2f} % per decade (if the change lies along the {msp / 10:.2f} s of S path in the box)')
    wf = S[S.name.str.startswith('without family')]
    if len(wf):
        k = int(np.argmax(np.abs(wf.L_est.values - m0.L_est)))
        print(f'   leave one family out (families with >= 4 pairs): {wf.L_est.min():+.2f} .. {wf.L_est.max():+.2f} ms/decade; largest move: '
              f'{wf.name.values[k]} -> {wf.L_est.values[k]:+.2f} ± {wf.L_noise.values[k]:.2f}')
    Fm = S[S.name.str.startswith('family ')]
    Fm[['name', 'fam_x', 'fam_events', 'span_dec', 'n_pairs', 'n_sta', 'L_est', 'L_sd', 'L_retained', 'H_est', 'H_sd']].to_csv(f'{OUT}/rep_family.csv', index=False)
    print('\n== per family (>= 4 pairs; main product)')
    print(Fm[['name', 'fam_x', 'fam_events', 'span_dec', 'n_pairs', 'n_sta', 'L_est', 'L_sd', 'L_retained', 'H_est', 'H_sd']].to_string(index=False))
    if len(Fm) > 1:
        w = 1 / Fm.L_sd ** 2
        mm = float((Fm.L_est * w).sum() / w.sum())
        print(f'   weighted mean of the family slopes {mm:+.2f} ± {1 / np.sqrt(w.sum()):.2f} ms/decade; chi2 {float(((Fm.L_est - mm) ** 2 * w).sum()):.1f} '
              f'for {len(Fm) - 1} degrees of freedom')
    print('\n== per-station slopes (one slope column per station with >= 30 rows; common position and era terms), ms/decade, against distance from the '
          'rupture centre')
    for p, g in St.groupby('product'):
        g = g.dropna(subset=['dist_km'])
        w = 1 / g.L_sd ** 2
        cf = np.polyfit(g.dist_km, g.L_est, 1, w=np.sqrt(w), cov=True) if len(g) > 3 else None
        print(f'   {p}: {len(g)} stations; ' + ', '.join(f'{r.sta.split(".")[1]} {r.dist_km:.0f} km {r.L_est:+.1f}±{r.L_sd:.1f}' for r in g.sort_values('dist_km').itertuples()))
        if cf is not None:
            print(f'      slope against distance {cf[0][0] * 10:+.2f} ± {np.sqrt(cf[1][0, 0]) * 10:.2f} ms/decade per 10 km')
    print('\n== time bins relative to E (90-365 d), links only, co-located reference; A = 0-3 d (A1 merged: it had one link pair); noise = max(bootstrap, jackknife)')
    if len(B):
        print(B[['product', 'contrast', 'est_ms', 'sd_ms', 'jk_ms', 'noise_ms', 'lo95_ms', 'hi95_ms', 'n_link_pairs', 'n_link_ev_late', 'top_station', 'top_share']].to_string(index=False))
    print('\n== no-quake tests with power')
    r68 = Rf[Rf.kind == 'ref68']
    if len(r68):
        print('   (a) same-family pairs beside the fault, 2014 M6.8 .. doublet, against log time since the 2014 M6.8:')
        print(r68[['product', 'L_est', 'L_sd', 'L_lo95', 'L_hi95', 'n_pairs', 'n_events', 'span_med', 'span_max', 'n_early_late']].to_string(index=False))
        print('      (spans are short: 2014-21 is 2.5-3.4 decades after the M6.8, so this slope is mostly a linear trend: s / (t ln 10) per day; '
              'it has power for a trend common to the stations, not for an early-time signal)')
        rl = Rf[Rf.kind == 'ref68lin']
        print('      same pairs, linear trend in ms per year: ' + '; '.join(f'{r.product} {r.L_est:+.2f} ± {r.L_sd:.2f} ms/yr ({int(r.n_pairs)} pairs)' for r in rl.itertuples()))
    ps = Rf[Rf.kind == 'pseudo']
    for p, g in ps.groupby('product'):
        g = g.dropna(subset=['L_est'])
        if len(g):
            b = S[(S.name == 'main') & (S['product'] == p) & (S.famset == 'fixed_90')]
            o = float(b.L_est.iloc[0]) if len(b) else np.nan
            print(f'   (b) {p}: {len(g)} random pseudo origins 2014-06 .. 2021-06, pairs resampled to the post-M6.4 span distribution: slope median '
                  f'{g.L_est.median():+.2f}, sd {g.L_est.std():.2f}, robust sd {TL.rs(g.L_est):.2f}; |slope| >= |observed {o:+.2f}| in '
                  f'{int((g.L_est.abs() >= abs(o)).sum())} of {len(g)}; pairs per origin median {g.n_pairs.median():.0f}, span median {g.span_med.median():.2f}, '
                  f'span max median {g.span_max.median():.2f} (post-M6.4: {np.median(_G["spans"]):.2f} / {np.max(_G["spans"]):.2f}); pairs linking < 3 d to > 30 d '
                  f'after the origin: median {g.n_early_late.median():.0f}. Without an aftershock sequence few pairs start close to the origin, so this '
                  'test has little power at the observed span distribution.')
    for p, g in Sh.groupby('product'):
        b = S[(S.name == 'main') & (S['product'] == p) & (S.famset == 'fixed_90')]
        print(f'   shuffled event times, {p}: {len(g)} draws, sd {g.L_est.std():.2f}; {int((g.L_est.abs() >= abs(b.L_est.iloc[0])).sum())} beyond the observed '
              f'{b.L_est.iloc[0]:+.2f} (time order only)')
    print('\n== synthetic recovery (real pairs; 20 % gradient error on the catalogue offsets; per-event noise). syn_heal = +1 % Vp/Vs excess x S time in the '
          'box at 1 d decaying to 0 at 1000 d (S-P larger early: negative slope); syn_m70 = +10 ms after the M7.0')
    print(Sy[[c for c in ['product', 'signal', 'syn_nochange_mean', 'syn_scatter', 'syn_response', 'syn_step_scatter', 'syn_step_response', 'syn_res_ms', 'res_ms']
              if c in Sy]].to_string(index=False))
    el = S[S.name.str.startswith('earlier event in the first 3 d')]
    r68 = Rf[(Rf.kind == 'ref68') & (Rf['product'] == main_[0])]
    print(f'\nOBSERVATION: after the 2022 M6.4, repeating earthquakes on the fault show a decrease of the station-common S-P with log time, '
          f'{-m0.L_est:.1f} ± {m0.L_noise:.1f} ms per decade ({-m0.L_est / m0.L_noise:.1f} sigma, {int(m0.n_pairs)} pairs, {int(pr.fam.nunique())} families) - the sign '
          f'of a coseismic velocity reduction that heals (~{-m0.L_est * 3.2 / msp:.2f} % Vp/Vs or ~{-m0.L_est * 3.2 / (0.44 * msp):.1f} % equal Vp, Vs between day 1 and year 4).')
    print('UNRESOLVED ASPECTS:')
    print('  - location along the path: the fault zone around the sources or a shallow layer shared by the stations give the same signal;')
    print('  - Vp against Vs: only S-P is measured;')
    print('  - support: carried mainly by the pairs linking the first 3 days to later times'
          + (f' ({int(el.n_pairs.iloc[0])} pairs: {el.L_est.iloc[0]:+.2f} ± {el.L_noise.iloc[0]:.2f})' if len(el) else '')
          + ' and by the families at the Fortuna end (x ~ 30 km); the repeater rows are the migration-free subset of the region-1 data, not a second data set;')
    if len(r68):
        print(f'  - no-quake calibration: repeaters 2014-21 against log time since the 2014 M6.8 give {r68.L_est.iloc[0]:+.1f} ± {r68.L_sd.iloc[0]:.1f} ms/decade '
              '(short spans, mostly a linear trend); the pseudo-origin test has no power at the observed span distribution; the method is not calibrated '
              'at the 1 ms/decade level.')
    json.dump(dict(params=vars(a), on_fault=ONF, near=NEAR, products=PROD, main=list(main_), n_pairs=int(len(pr)), n_fam=int(pr.fam.nunique()),
                   ms_per_pct=msp, near_stations=near, hn_stations=hn), open(f'{OUT}/rep.json', 'w'), indent=1, default=str)
    print(f'\nwritten {OUT}/rep_*.csv')


if __name__ == '__main__':
    main()
