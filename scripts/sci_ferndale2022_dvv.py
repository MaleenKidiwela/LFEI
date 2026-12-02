#!/usr/bin/env python
"""(2026-11-30, user: 'we need the same dv/v comparisons') dv/v near vs far from the 2022 Ferndale M6.4 fault, through the 2021 doublet and
the M6.4 (plans/ferndale2022_episode_plan.md D + review changes 8): same idea as the 2014 Fortuna checks.

Fault segment (fixed): FFM strike az 74 through the M6.4 epicentre, x = 0..32 km (the aftershock line incl. the Fortuna end).
'Near' = pair midpoint (or station) within 20 km of the segment (primary); sensitivity: within 30 km of the segment midpoint.
Products (each entity referenced to its own mean over REF = 2021-06-01..2021-12-15, before the doublet; network = median of near /
far entities per 10-d bin):
  LP  long-period inter-station (sci_noise_lp_net.load; v2.1), 0.1-0.2 and 0.2-0.3 Hz, all comps averaged per pair, 10-d bins
  IS  short-period inter-station 2019+ run (sci_noise_is_net.load; ok_series entities, ZZ+TT averaged per pair), 0.1-1 / 0.3-0.6 /
      0.5-1 Hz, daily 2-day series -> 10-d bin medians
  SC  single-station (sc_10day.csv, combo SC), 0.3-0.6 / 1-3 / 3-5 Hz
Statistics on the near-minus-far series (10-d bins, bin centre t):
  doublet step = mean(TD, TD+30 d] - mean[TD-30 d, TD);  M6.4 step = same at T64;
  pre-M6.4 change = mean[T64-60 d, T64) - mean[T64-120 d, T64-60 d);  post-doublet drift = mean[T64-60, T64) - mean(TD+30, TD+90].
Null: the same statistic at every 10-d date of the product's span whose windows avoid +-(window + 10 d) of the six large quakes
(2010-01-10, 2014-03-10, 2016-12-08, 2021-12-20, 2022-12-20, 2024-12-05); report % of null <= observed (drop) and the same-season
subset (start within +-21 d of the target's day of year); 2023 and 2025 same-date controls listed separately.
Outputs data/sci/ferndale2022/dvv_{series,tests}.csv; figure figures/ferndale2022_dvv.png (time series 2021-06..2023-06)."""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

R = '/home/seismic/LFE'
sys.path.insert(0, f'{R}/scripts')
OUT = f'{R}/data/sci/ferndale2022'
EPI = (40.525, -124.423); AZ = 74.0; XMAX = 32.0
KX = 111.195 * np.cos(np.radians(40.55)); KY = 111.195
U = np.array([np.sin(np.radians(AZ)), np.cos(np.radians(AZ))]); V = np.array([-U[1], U[0]])
TD = pd.Timestamp('2021-12-20 20:10'); T64 = pd.Timestamp('2022-12-20 10:34')
REF = (pd.Timestamp('2021-06-01'), pd.Timestamp('2021-12-15'))
QK = pd.to_datetime(['2010-01-10', '2014-03-10', '2016-12-08', '2021-12-20', '2022-12-20', '2024-12-05'])
MIDF = (EPI[0] + XMAX / 2 * U[1] / KY, EPI[1] + XMAX / 2 * U[0] / KX)


def dist_fault(lat, lon):
    e = (np.asarray(lon) - EPI[1]) * KX; n = (np.asarray(lat) - EPI[0]) * KY
    x = e * U[0] + n * U[1]; y = e * V[0] + n * V[1]
    dx = np.where(x < 0, -x, np.where(x > XMAX, x - XMAX, 0.0))
    return np.hypot(dx, y)


def dist_mid(lat, lon):
    return np.hypot((np.asarray(lon) - MIDF[1]) * KX, (np.asarray(lat) - MIDF[0]) * KY)


def demean(s, idx):
    ref = (idx >= REF[0]) & (idx <= REF[1])
    if np.isfinite(s[ref]).sum() < 5:
        return None
    return s - np.nanmean(s[ref])


def lp(band):
    import sci_noise_lp_net as L
    E, data = L.load()
    sel = L.select(E, band, 'all', L.COMPS)
    nb = len(next(iter(data.values()))['bin10_full_both_dvv'])
    bt = L.DAY0 + pd.to_timedelta(np.arange(nb) * 10 + 5, 'D')
    CL = pd.read_csv(f'{R}/data/sci/noise_lp/sites.csv').set_index('site')
    rows = {}
    for e in sel.itertuples():
        v = demean(data[(e.pair, e.comp, band)]['bin10_full_both_dvv'].astype(float) * 100, bt)
        if v is not None:
            rows.setdefault(e.pair, []).append(v)
    P = list(rows); S = np.array([np.nanmean(rows[p], axis=0) for p in P])
    a = [p.split('_')[0] for p in P]; b = [p.split('_')[1] for p in P]
    la = (CL.lat[a].values + CL.lat[b].values) / 2; lo = (CL.lon[a].values + CL.lon[b].values) / 2
    return pd.DatetimeIndex(bt), S, la, lo, P


def is_(band):
    import sci_noise_is_net as N
    E, data = N.load()
    sel = E[E.ok_series & (E.band == band) & E.comp.isin(['ZZ', 'TT'])]
    days = N.DAY0 + pd.to_timedelta(np.arange(N.NDAYS), 'D')
    b0 = pd.date_range(N.DAY0, days[-1], freq='10D')
    lab = np.searchsorted(b0, days, side='right') - 1
    bt = b0 + pd.Timedelta(days=5)
    SI = pd.read_csv(f'{R}/data/sci/noise_is/sites.csv').set_index('site')
    rows = {}
    for e in sel.itertuples():
        s = data[(e.pair, e.comp, band)]['s2_both_dvv'].astype(float)[:N.NDAYS] * 100
        binned = pd.Series(s).groupby(lab).median().reindex(range(len(b0))).values
        v = demean(binned, bt)
        if v is not None:
            rows.setdefault((e.pair, e.a, e.b), []).append(v)
    K = list(rows); S = np.array([np.nanmean(rows[k], axis=0) for k in K])
    la = np.array([(SI.lat[a] + SI.lat[b]) / 2 for _, a, b in K]); lo = np.array([(SI.lon[a] + SI.lon[b]) / 2 for _, a, b in K])
    return pd.DatetimeIndex(bt), S, la, lo, [k[0] for k in K]


def sc(band):
    D = pd.read_csv(f'{R}/data/sci/noise_dvv_sc_full/sc_10day.csv', parse_dates=['t'])
    D = D[(D.combo == 'SC') & (D.band == band)]
    SI = pd.read_csv(f'{R}/data/sci/noise_is/sites.csv').set_index('site'); SI.loc['KCPC'] = SI.loc['KCPB']
    idx = pd.DatetimeIndex(sorted(D.t.unique()))
    rows, la, lo, P = [], [], [], []
    for sta, h in D.groupby('sta'):
        c = sta.split('.')[1]
        if c not in SI.index:
            continue
        s = h.set_index('t').dvv_pct.reindex(idx).values.astype(float)
        v = demean(s, idx)
        if v is not None:
            rows.append(v); la.append(SI.lat[c]); lo.append(SI.lon[c]); P.append(c)
    return idx, np.array(rows), np.array(la), np.array(lo), P


def stat(t, s, t0, kind):
    d = pd.Timedelta
    if kind in ('doublet step', 'M6.4 step'):
        a, b, c, e = t0 - d(days=30), t0, t0, t0 + d(days=30)
    elif kind == 'pre-M6.4 change':
        a, b, c, e = t0 - d(days=120), t0 - d(days=60), t0 - d(days=60), t0
    else:                                                   # post-doublet drift (t0 = T64)
        a, b, c, e = TD + d(days=30), TD + d(days=90), t0 - d(days=60), t0
    x0 = s[(t >= a) & (t < b)]; x1 = s[(t > c) & (t <= e)] if kind.endswith('step') else s[(t >= c) & (t < e)]
    if np.isfinite(x0).sum() < 2 or np.isfinite(x1).sum() < 2:
        return np.nan
    return np.nanmean(x1) - np.nanmean(x0)


def main():
    PRODUCTS = [('LP', '0.1-0.2', lambda: lp('0.1-0.2')), ('LP', '0.2-0.3', lambda: lp('0.2-0.3')),
                ('IS', '0.1-1', lambda: is_('0.1-1')), ('IS', '0.3-0.6', lambda: is_('0.3-0.6')), ('IS', '0.5-1', lambda: is_('0.5-1')),
                ('SC', '0.3-0.6Hz', lambda: sc('0.3-0.6Hz')), ('SC', '1-3Hz', lambda: sc('1-3Hz')), ('SC', '3-5Hz', lambda: sc('3-5Hz'))]
    ser, tests = [], []
    for meth, band, fn in PRODUCTS:
        t, S, la, lo, P = fn()
        for defn, near in (('<= 20 km of fault', dist_fault(la, lo) <= 20), ('<= 30 km of fault midpoint', dist_mid(la, lo) <= 30)):
            if near.sum() < 2 or (~near).sum() < 2:
                print(meth, band, defn, 'too few entities', near.sum(), (~near).sum()); continue
            with np.errstate(all='ignore'):
                nmed = np.nanmedian(S[near], axis=0); fmed = np.nanmedian(S[~near], axis=0)
            nn = np.isfinite(S[near]).sum(0); nf = np.isfinite(S[~near]).sum(0)
            nmed[nn < 2] = np.nan; fmed[nf < 2] = np.nan
            diff = nmed - fmed
            for ti, a_, b_, c_, n1, n2 in zip(t, nmed, fmed, diff, nn, nf):
                ser.append(dict(method=meth, band=band, near_def=defn, t=ti, near=a_, far=b_, near_minus_far=c_, n_near=n1, n_far=n2))
            for kind, t0 in (('doublet step', TD), ('M6.4 step', T64), ('pre-M6.4 change', T64), ('post-doublet drift', T64)):
                obs = stat(t, diff, t0, kind)
                drift = kind == 'post-doublet drift'
                lo_, hi_ = (355, 10) if drift else (140, 50)        # days before / after tt that must be free of large quakes
                nl, ss = [], []
                for tt in t[(t > t[0] + pd.Timedelta(days=lo_)) & (t < t[-1] - pd.Timedelta(days=hi_))]:
                    if any(-lo_ <= (q - tt).days <= hi_ for q in QK):
                        continue
                    v = stat_drift(t, diff, tt) if drift else stat(t, diff, tt, kind)
                    if np.isfinite(v):
                        nl.append(v); dd = abs(tt.dayofyear - t0.dayofyear); ss.append(min(dd, 365 - dd) <= 21)
                nl, ss = np.array(nl), np.array(ss)
                ctl = {y: (stat(t, diff, t0 + pd.DateOffset(years=y - 2022), kind) if kind != 'post-doublet drift' else
                           stat_drift(t, diff, t0 + pd.DateOffset(years=y - 2022))) for y in (2023, 2025)}
                tests.append(dict(method=meth, band=band, near_def=defn, n_near=int(near.sum()), n_far=int((~near).sum()), test=kind, obs=obs,
                                  n_null=len(nl), pct_null_le=100 * np.mean(nl <= obs) if len(nl) else np.nan, null_sd=np.std(nl) if len(nl) else np.nan,
                                  n_seas=int(ss.sum()), pct_seas_le=100 * np.mean(nl[ss] <= obs) if ss.any() else np.nan,
                                  ctl2023=ctl[2023], ctl2025=ctl[2025]))
        print(meth, band, 'done', S.shape)
    Sr = pd.DataFrame(ser); Sr.to_csv(f'{OUT}/dvv_series.csv', index=False)
    Te = pd.DataFrame(tests); Te.to_csv(f'{OUT}/dvv_tests.csv', index=False)
    pd.set_option('display.width', 250)
    print(Te[Te.near_def == '<= 20 km of fault'].round(3).to_string(index=False))
    figure(Sr)


def stat_drift(t, s, t0):
    """post-doublet-like drift for a generic date t0 (stands for the M6.4 date): mean[t0-60, t0) - mean(t0-335, t0-275]."""
    d = pd.Timedelta
    x0 = s[(t > t0 - d(days=335)) & (t <= t0 - d(days=275))]; x1 = s[(t >= t0 - d(days=60)) & (t < t0)]
    if np.isfinite(x0).sum() < 2 or np.isfinite(x1).sum() < 2:
        return np.nan
    return np.nanmean(x1) - np.nanmean(x0)


def figure(Sr):
    t1, t2 = pd.Timestamp('2021-06-01'), pd.Timestamp('2023-06-30')
    keys = [('LP', '0.1-0.2', 'pairs 0.1-0.2 Hz'), ('LP', '0.2-0.3', 'pairs 0.2-0.3 Hz'), ('IS', '0.1-1', 'short-period pairs 0.1-1 Hz'),
            ('IS', '0.5-1', 'short-period pairs 0.5-1 Hz'), ('SC', '1-3Hz', 'single stations 1-3 Hz'), ('SC', '3-5Hz', 'single stations 3-5 Hz')]
    g = pd.read_csv(f'{R}/data/sci/decline/raw/ghcn_USW00024213.csv', parse_dates=['DATE']); g['P'] = pd.to_numeric(g.PRCP, errors='coerce') / 10
    g = g[g.DATE.between(t1, t2)]
    fig, ax = plt.subplots(len(keys) + 1, 1, figsize=(12, 15), sharex=True, gridspec_kw=dict(height_ratios=[0.5] + [1] * len(keys)))
    ax[0].bar(g.DATE, g.P, width=1, color='#0072B2'); ax[0].set_ylabel('rain\n(mm/d)')
    for a, (m, b, lab) in zip(ax[1:], keys):
        q = Sr[(Sr.method == m) & (Sr.band == b) & (Sr.near_def == '<= 20 km of fault') & Sr.t.between(t1, t2)]
        if q.empty:
            continue
        a.plot(q.t, q.far, '-o', ms=2.5, color='#666', label=f'far (median of {int(q.n_far.median())})')
        a.plot(q.t, q.near, '-o', ms=2.5, color='#D55E00', label=f'<= 20 km of the M6.4 fault (median of {int(q.n_near.median())})')
        a.axhline(0, color='k', lw=0.4); a.set_ylabel(f'dv/v (%)\n{lab}'); a.legend(fontsize=7, loc='lower left', ncol=2); a.grid(alpha=0.3)
    for a in ax:
        a.axvline(TD, color='k', ls='--', lw=0.9); a.axvline(T64, color='r', ls='--', lw=0.9)
        a.axvspan(T64 - pd.Timedelta(days=60), T64, color='#f4a582', alpha=0.15, lw=0)
    ax[0].set_title('dv/v near vs far from the 2022 Ferndale M6.4 fault; black = 2021 doublet, red = M6.4, shaded = 60 d before the M6.4; '
                    'each series referenced to Jun-Dec 2021', fontsize=9, loc='left')
    ax[-1].set_xlim(t1, t2)
    fig.tight_layout(); fig.savefig(f'{R}/figures/ferndale2022_dvv.png', dpi=130)
    print('figure written')


if __name__ == '__main__':
    main()
