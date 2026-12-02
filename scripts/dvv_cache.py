#!/usr/bin/env python
"""(2026-11-30, user: 'we have a lot of plots in the future, optimise this') Fast access to the finalized dv/v back-stack products.
build (slow, once):  python -I scripts/dvv_cache.py build
  -> /data/wsd02/maleen_data/dvv_cache/back{10,30}_{LP,IS,SC}.npz, one file per product, arrays memory-mappable:
     X       float32 (n_entity, NDAYS) dv/v in % (LP/IS converted from fractions), day 0 = 2008-01-01, NaN = no value
     C       float32 (LP/IS only) stretching correlation coefficient of the same stack (for quality masks)
     ent     entity id: LP/IS 'PAIR|COMP|BAND', SC 'STA|BAND'
     pair, comp, band, a, b (SC: a = b = station), lat, lon (pair midpoint / station), dist_km
     ok      production selection flag (LP: sci_noise_lp_net.load 'ok' (ndays >= 120, medcc30 >= 0.5, 0.05-0.1 Hz BB-BB only);
             IS: sci_noise_is_net.load 'ok_series' (coh_series >= CCMIN); SC: True), kind (LP pair kind, IS 'sp' flag)
  Sources: LP /data/wsd02/maleen_data/MTJ_LH/dvv_back, IS /data/wsd02/maleen_data/MTJ_IS/dvv_2008_back (scripts/sci_noise_backstacks.py),
  SC data/sci/noise_dvv_sc_full/sc_{10,30}day_back.csv (combo SC). Only the 'both'-side dv/v is cached.
use:
  import dvv_cache as DC
  P = DC.load(30, 'LP')                              # dict of arrays (X memory-mapped)
  S, meta = DC.pairs(P, band='0.1-0.2', comps=None, ok=True)   # pair-level (mean over comps) matrix + metadata DataFrame
  DC.idx -> DatetimeIndex of the days;  DC.shift_stats(D, n, pre=False) -> vectorised step statistic on a 1-D series."""
import glob
import os
import sys

import numpy as np
import pandas as pd

R = '/home/seismic/LFE'
CD = '/data/wsd02/maleen_data/dvv_cache'
DAY0 = pd.Timestamp('2008-01-01')
NDAYS = (pd.Timestamp('2026-11-23') - DAY0).days + 1
idx = DAY0 + pd.to_timedelta(np.arange(NDAYS), 'D')
LPB = ['0.05-0.1', '0.1-0.2', '0.2-0.3']
ISB = ['0.1-1', '0.1-0.3', '0.3-0.6', '0.5-1', '1-2']
SCB = ['0.1-0.3Hz', '0.3-0.6Hz', '0.5-1Hz', '1-3Hz', '3-5Hz']        # SC 0.1-1 Hz not cached (microseism artefact; user 2026-11-30)


def _save(fn, rows, X, CC=None):
    M = pd.DataFrame(rows)
    extra = {} if CC is None else {'C': np.asarray(CC, np.float32)}
    np.savez(fn + '.tmp.npz', X=np.asarray(X, np.float32), **extra, **{c: M[c].values.astype(str if M[c].dtype == object else M[c].dtype) for c in M.columns})
    os.replace(fn + '.tmp.npz', fn)
    print('wrote', fn, len(M), 'entities', flush=True)


def build():
    os.makedirs(CD, exist_ok=True)
    sys.path.insert(0, f'{R}/scripts')
    os.environ['IS_SPAN'] = '2008'
    import sci_noise_lp_net as L
    import sci_noise_is_net as N
    assert N.SPAN2008
    El, _ = L.load()
    El = El.set_index(['pair', 'comp', 'band'])
    Ei, _ = N.load()
    Ei = Ei.set_index(['pair', 'comp', 'band'])
    CL = pd.read_csv(f'{R}/data/sci/noise_lp/sites.csv').set_index('site')
    SI = pd.read_csv(f'{R}/data/sci/noise_is/sites.csv').set_index('site'); SI.loc['KCPC'] = SI.loc['KCPB']
    for n in (10, 30):
        for meth, dirn, E, C, comps, bands in (('LP', '/data/wsd02/maleen_data/MTJ_LH/dvv_back', El, CL, L.COMPS, LPB),
                                               ('IS', '/data/wsd02/maleen_data/MTJ_IS/dvv_2008_back', Ei, SI, ['ZZ', 'TT'], ISB)):
            rows, X, CC = [], [], []
            for fn in sorted(glob.glob(f'{dirn}/*.npz')):
                if fn.endswith('.tmp.npz'):
                    continue
                p = os.path.basename(fn)[:-4]
                Z = np.load(fn)
                assert str(Z['day0']) == '2008-01-01' and int(Z['ndays']) == NDAYS
                for c in comps:
                    for b in bands:
                        k = f'{c}|{b}|s{n}_both_dvv'
                        if k not in Z.files or (p, c, b) not in E.index:
                            continue
                        e = E.loc[(p, c, b)]
                        a_, b_ = str(e.a), str(e.b)
                        ok = bool(e.ok) if meth == 'LP' else bool(e.ok_series)
                        if meth == 'LP' and b == '0.05-0.1':
                            ok = ok and e.kind == 'BB-BB'
                        rows.append(dict(ent=f'{p}|{c}|{b}', pair=p, comp=c, band=b, a=a_, b=b_,
                                         lat=(C.lat[a_] + C.lat[b_]) / 2, lon=(C.lon[a_] + C.lon[b_]) / 2, dist_km=float(e.dist),
                                         ok=ok, kind=str(e.kind) if meth == 'LP' else ('sp' if bool(e.sp) else 'bb')))
                        X.append(Z[k].astype(np.float32) * 100)
                        CC.append(Z[k.replace('_dvv', '_cc')].astype(np.float32))
            _save(f'{CD}/back{n}_{meth}.npz', rows, X, CC)
        D = pd.read_csv(f'{R}/data/sci/noise_dvv_sc_full/sc_{n}day_back.csv', usecols=['t', 'band', 'combo', 'dvv_pct', 'sta'], parse_dates=['t'])
        D = D[(D.combo == 'SC') & D.band.isin(SCB)]
        rows, X = [], []
        for (sta, b), h in D.groupby(['sta', 'band']):
            s = sta.split('.')[1]
            if s not in SI.index:
                print('SC station without coordinates skipped:', s); continue
            rows.append(dict(ent=f'{s}|{b}', pair=s, comp='SC', band=b, a=s, b=s, lat=SI.lat[s], lon=SI.lon[s], dist_km=0.0, ok=True, kind='sc'))
            X.append(h.set_index('t').dvv_pct.reindex(idx).values.astype(np.float32))
        _save(f'{CD}/back{n}_SC.npz', rows, X)


def load(n, meth):
    Z = np.load(f'{CD}/back{n}_{meth}.npz', mmap_mode='r')
    return {k: Z[k] for k in Z.files}


def pairs(P, band, comps=None, ok=True, ccmin=None):
    """pair-level matrix (mean over the requested comps) + metadata (pair, a, b, lat, lon, dist_km, n_comp).
    ccmin: LP/IS values whose stack cc < ccmin are set to NaN before averaging (Fable review 2026-11-30, fix 6)."""
    m = P['band'] == band
    if comps is not None:
        m &= np.isin(P['comp'], comps)
    if ok:
        m &= P['ok'].astype(bool)
    ii = np.where(m)[0]
    meta = pd.DataFrame({k: P[k][ii] for k in ('pair', 'a', 'b', 'lat', 'lon', 'dist_km')})
    meta['row'] = ii
    out, rows = [], []
    for p, g in meta.groupby('pair', sort=True):
        with np.errstate(all='ignore'):
            x = np.asarray(P['X'][g.row.values], np.float64)
            if ccmin is not None and 'C' in P:
                x[~(np.asarray(P['C'][g.row.values]) >= ccmin)] = np.nan
            out.append(np.nanmean(x, axis=0))
        r = g.iloc[0].drop('row').to_dict(); r['n_comp'] = len(g); rows.append(r)
    return (np.array(out) if out else np.empty((0, NDAYS))), pd.DataFrame(rows)


def shift_stats(D, n, pre=False):
    """vectorised step statistic for every day i: event-type D[i+n] - D[i-1] (n days after vs n days before, day i excluded),
    pre-type D[i-1] - D[i-n-1]. Returns an array aligned with D (NaN where undefined)."""
    D = np.asarray(D, float); out = np.full(len(D), np.nan)
    if pre:
        out[n + 1:] = D[n:-1] - D[:-n - 1]
    else:
        out[1:-n] = D[1 + n:] - D[:-n - 1]
    return out


def quake_free(n, quakes=('2010-01-10', '2014-03-10', '2016-12-08', '2021-12-20', '2022-12-20', '2024-12-05'), pad=10, start='2009-01-01'):
    """boolean mask of days whose +-(n + pad) window contains none of the listed quakes (and >= start)."""
    m = np.ones(NDAYS, bool)
    for q in pd.to_datetime(list(quakes)):
        i = (q - DAY0).days
        m[max(0, i - n - pad):min(NDAYS, i + n + pad + 1)] = False
    m &= idx >= pd.Timestamp(start)
    return m


if __name__ == '__main__':
    if sys.argv[1:] == ['build']:
        build()
