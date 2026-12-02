#!/usr/bin/env python
"""(2026-11-30) Near-vs-far dv/v, v2: one product for all methods (10/30-day backward stacks stepped 1 day, scripts/dvv_cache.py) with
the fixes of plans/nearfar_back_code_review.md:
  1-2 tests use PER-ENTITY steps: for each pair/station the change between the two back-stack days, only entities with a value on BOTH
      days; statistic = median(near steps) - median(far steps); a day (observed or null) counts only if >= 50 % of the episode's near
      AND far entities have both values (and >= 2 near, >= 3 far).
  3   null days need a quake-free window covering every day the statistic uses (+- 10 d pad).
  4   n_eff = n_null / (2 n).
  5   2014: the swarm start (03-02) and the M6.8 (03-10) are 8 days apart -> one test 'swarm start + M6.8' (event day = swarm start)
      plus the pre-swarm test; the M6.8-dated test is listed but flagged 'overlaps'.
  6   LP/IS values with stack cc < 0.3 masked (cache 'C'); LP/IS stacks already require >= n/3 good days; SC (production rule >= 1 day)
      noted, not changed.
Statistics: event = x[t0+n] - x[t0-1] (n days after vs n days before; event day excluded); pre = x[t0-1] - x[t0-n-1].
Entity sets for the figure (display only): pair/station with values on >= 70 % of REF..display end, referenced to its REF mean.
Episodes: fortuna2014 (near <= 30 km of the 2014 swarm), ferndale2022 (near <= 20 km of the M6.4 fault segment, az 74, 0-32 km).
Outputs data/sci/nearfar_v2/{ep}_n{n}_{tests,entities,series}.csv; figures/{ep}_dvv_back{n}_v2.png.
Usage: python -I scripts/sci_dvv_nearfar_v2.py [fortuna2014] [ferndale2022]"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

R = '/home/seismic/LFE'
sys.path.insert(0, f'{R}/scripts')
import dvv_cache as DC  # noqa: E402

OUT = f'{R}/data/sci/nearfar_v2'
os.makedirs(OUT, exist_ok=True)
KX = 111.195 * np.cos(np.radians(40.55)); KY = 111.195
EPI64 = (40.525, -124.423); AZ = 74.0
U = np.array([np.sin(np.radians(AZ)), np.cos(np.radians(AZ))]); V = np.array([-U[1], U[0]])
QK = pd.to_datetime(['2010-01-10', '2014-03-10', '2016-12-08', '2021-12-20', '2022-12-20', '2024-12-05'])
CCMIN = 0.3


def near_ferndale(lat, lon):
    e = (np.asarray(lon) - EPI64[1]) * KX; n = (np.asarray(lat) - EPI64[0]) * KY
    x = e * U[0] + n * U[1]; y = e * V[0] + n * V[1]
    return np.hypot(np.where(x < 0, -x, np.where(x > 32.0, x - 32.0, 0.0)), y) <= 20


def near_fortuna(lat, lon):
    return np.hypot((np.asarray(lon) + 124.086) * KX, (np.asarray(lat) - 40.586) * KY) <= 30


EPIS = {'fortuna2014': dict(near=near_fortuna, ref=('2013-09-01', '2014-02-27'), disp=('2013-09-01', '2015-03-01'),
                            tests=[('swarm start + M6.8', '2014-03-02', 'event', ''), ('pre swarm', '2014-03-02', 'pre', ''),
                                   ('2014 M6.8', '2014-03-10', 'event', 'overlaps the swarm-start test (8 d apart)')],
                            lines={'swarm start': ('2014-03-02', '#6a3d9a'), '2014 M6.8': ('2014-03-10', 'r')}),
        'ferndale2022': dict(near=near_ferndale, ref=('2021-06-01', '2021-12-15'), disp=('2021-06-01', '2023-06-30'),
                             tests=[('2021 doublet', '2021-12-20', 'event', ''), ('2022 M6.4', '2022-12-20', 'event', ''),
                                    ('pre 2022 M6.4', '2022-12-20', 'pre', '')],
                             lines={'2021 doublet': ('2021-12-20', '#6a3d9a'), '2022 M6.4': ('2022-12-20', 'r')})}
PRODS = [('LP', b) for b in ['0.05-0.1', '0.1-0.2', '0.2-0.3']] + [('IS', b) for b in ['0.1-0.3', '0.3-0.6', '0.5-1', '0.1-1', '1-2']] + \
        [('SC', b) for b in ['0.1-0.3Hz', '0.3-0.6Hz', '0.5-1Hz', '1-3Hz', '3-5Hz']]
NAMES = {'LP': 'long-period pairs', 'IS': 'short-period pairs', 'SC': 'single stations'}


def steps(X, n, kind):
    """per-entity step matrix aligned on the 'event day' index i (NaN where undefined)."""
    S = np.full(X.shape, np.nan)
    if kind == 'event':
        S[:, 1:-n] = X[:, 1 + n:] - X[:, :-n - 1]          # x[i+n] - x[i-1]
    else:
        S[:, n + 1:] = X[:, n:-1] - X[:, :-n - 1]          # x[i-1] - x[i-n-1]
    return S


def nearfar(S, near, nmin_frac_near, nmin_frac_far):
    fin = np.isfinite(S)
    cn, cf = fin[near].sum(0), fin[~near].sum(0)
    with np.errstate(all='ignore'):
        d = np.nanmedian(np.where(near[:, None], S, np.nan), axis=0) - np.nanmedian(np.where(~near[:, None], S, np.nan), axis=0)
    ok = (cn >= max(2, nmin_frac_near)) & (cf >= max(3, nmin_frac_far))
    d[~ok] = np.nan
    return d, cn, cf


def free_mask(n, kind, pad=10):
    m = np.ones(DC.NDAYS, bool)
    lo, hi = ((n, n) if kind == 'event' else (2 * n + 1, 1))      # days used: event i-n..i+n; pre i-2n-1..i-1
    for q in QK:
        iq = (q - DC.DAY0).days
        m[max(0, iq - hi - pad):min(DC.NDAYS, iq + lo + pad + 1)] = False
    return m & (DC.idx >= pd.Timestamp('2009-01-01'))


def run(ep, n):
    cfg = EPIS[ep]
    r0, r1 = (pd.Timestamp(x) for x in cfg['ref']); d0, d1 = (pd.Timestamp(x) for x in cfg['disp'])
    rs, ws = (DC.idx >= r0) & (DC.idx <= r1), (DC.idx >= r0) & (DC.idx <= d1)
    tests, ents, ser = [], [], []
    cache = {m: DC.load(n, m) for m in ('LP', 'IS', 'SC')}
    for meth, band in PRODS:
        X, meta = DC.pairs(cache[meth], band, ccmin=CCMIN if meth != 'SC' else None)
        if not len(meta):
            continue
        keep = (np.isfinite(X[:, ws]).mean(1) >= 0.7) & (np.isfinite(X[:, rs]).sum(1) >= 0.5 * rs.sum())
        X, meta = X[keep], meta[keep].reset_index(drop=True)
        near = cfg['near'](meta.lat.values, meta.lon.values)
        if near.sum() < 2 or (~near).sum() < 3:
            print(meth, band, n, 'too few near/far', near.sum(), (~near).sum()); continue
        Xr = X - np.nanmean(X[:, rs], axis=1, keepdims=True)
        with np.errstate(all='ignore'):
            nm = np.nanmedian(Xr[near], 0); fm = np.nanmedian(Xr[~near], 0)
        w = (DC.idx >= d0) & (DC.idx <= d1)
        ser.append(pd.DataFrame(dict(method=meth, band=band, n=n, t=DC.idx[w], near=nm[w], far=fm[w], n_near=int(near.sum()),
                                     n_far=int((~near).sum()), n_near_day=np.isfinite(Xr[near][:, w]).sum(0),
                                     n_far_day=np.isfinite(Xr[~near][:, w]).sum(0))))
        for tn, t0s, kind, note in cfg['tests']:
            S = steps(X, n, kind)
            d, cn, cf = nearfar(S, near, 0.5 * near.sum(), 0.5 * (~near).sum())
            i0 = (pd.Timestamp(t0s) - DC.DAY0).days
            obs = d[i0]
            fm_ = free_mask(n, kind) & np.isfinite(d); nl = d[fm_]
            doy = DC.idx.dayofyear.values; dd = np.abs(doy[fm_] - pd.Timestamp(t0s).dayofyear); ss = np.minimum(dd, 365 - dd) <= 21
            sn = S[near][:, i0]; sf = S[~near][:, i0]
            tests.append(dict(method=meth, band=band, n=n, test=tn, kind=kind, note=note, n_near_listed=int(near.sum()),
                              n_far_listed=int((~near).sum()), n_near_used=int(cn[i0]), n_far_used=int(cf[i0]), obs=obs,
                              near_med=np.nanmedian(sn) if np.isfinite(sn).any() else np.nan, far_med=np.nanmedian(sf) if np.isfinite(sf).any() else np.nan,
                              n_null=int(fm_.sum()), n_eff=round(fm_.sum() / (2 * n)),
                              pct_null_le=100 * np.mean(nl <= obs) if np.isfinite(obs) else np.nan,
                              n_seas=int(ss.sum()), pct_seas_le=100 * np.mean(nl[ss] <= obs) if np.isfinite(obs) and ss.any() else np.nan))
            for (_, r), v in zip(meta[near].iterrows(), sn):
                ents.append(dict(method=meth, band=band, n=n, test=tn, entity=r.pair, step=v))
    Te = pd.DataFrame(tests); En = pd.DataFrame(ents); Sr = pd.concat(ser, ignore_index=True)
    Te.to_csv(f'{OUT}/{ep}_n{n}_tests.csv', index=False); En.to_csv(f'{OUT}/{ep}_n{n}_entities.csv', index=False)
    Sr.to_csv(f'{OUT}/{ep}_n{n}_series.csv', index=False)
    figure(ep, n, Sr, cfg)
    return Te


def figure(ep, n, Sr, cfg):
    keys = Sr[['method', 'band']].drop_duplicates().values.tolist()
    d0, d1 = (pd.Timestamp(x) for x in cfg['disp'])
    g = pd.read_csv(f'{R}/data/sci/decline/raw/ghcn_USW00024213.csv', parse_dates=['DATE']); g['P'] = pd.to_numeric(g.PRCP, errors='coerce') / 10
    g = g[g.DATE.between(d0, d1)]
    fig, ax = plt.subplots(len(keys) + 1, 1, figsize=(12, 1.55 * len(keys) + 1.4), sharex=True, gridspec_kw=dict(height_ratios=[0.6] + [1] * len(keys)))
    ax[0].bar(g.DATE, g.P, width=1, color='#0072B2'); ax[0].set_ylabel('rain\n(mm/d)', fontsize=8)
    for a, (m, b) in zip(ax[1:], keys):
        q = Sr[(Sr.method == m) & (Sr.band == b)]
        a.plot(q.t, q.far, '-', lw=0.9, color='#666', label=f'far ({q.n_far.iloc[0]})')
        a.plot(q.t, q.near, '-', lw=1.2, color='#D55E00', label=f'near ({q.n_near.iloc[0]})')
        a.axhline(0, color='k', lw=0.4); a.grid(alpha=0.3); a.tick_params(labelsize=7)
        a.set_ylabel(f'{NAMES[m]}\n{b.replace("Hz", "")} Hz (%)', fontsize=8); a.legend(fontsize=7, loc='lower left', ncol=2)
    for a in ax:
        for nm_, (t, c) in cfg['lines'].items():
            a.axvline(pd.Timestamp(t), color=c, ls='--', lw=0.8)
    ax[0].set_title(f'{ep}: dv/v, {n}-day backward stacks stepped 1 day (all methods); display = median of pairs/stations with >= 70 % coverage; '
                    f'tests use per-pair changes (see tests csv)', fontsize=8.5, loc='left')
    ax[-1].set_xlim(d0, d1)
    fig.tight_layout(); fig.savefig(f'{R}/figures/{ep}_dvv_back{n}_v2.png', dpi=130); plt.close(fig)


if __name__ == '__main__':
    pd.set_option('display.width', 250)
    for ep in (sys.argv[1:] or list(EPIS)):
        for n in (10, 30):
            Te = run(ep, n)
            print(f'== {ep}, {n}-day back-stacks')
            print(Te.drop(columns=['note']).round(3).to_string(index=False))
