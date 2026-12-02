#!/usr/bin/env python
"""(2026-11-30; user: same stacking for single-station and inter-station; Fable code review plans/ferndale2022_code_review.md fixes 1-9)
Near-vs-far dv/v STEPS with one consistent statistic for every method: per entity, dv/v of the 30-day stack AFTER a date minus the
30-day stack BEFORE it (date itself excluded), computed on the date grid, then median over near entities minus median over far ones.
  LP  long-period pairs (v2.1, sci_noise_lp_net.load / select 'all'): 'step30_both' (stack first, then stretch), all comps averaged per
      pair; pairs with an EV_SITE_EXCL site of the target event dropped; grid = every 3rd day + event days
  IS  short-period pairs (2019+ run, sci_noise_is_net.load; ok_series, ZZ+TT averaged per pair): 'step30_both' with step30_both_cc >= 0.3
  SC  single stations: sc_30day_back.csv (30-day backward stack, 1-day step): step(d) = s(d+30) - s(d-1); bands incl. 0.1-1 Hz
Each entity's step uses only its own data on both sides (no changing-composition artefact; no reference demeaning).
Episodes (fixed): 'ferndale2022' near = within 20 km of the M6.4 fault segment (FFM strike az 74 through the epicentre, 0..32 km);
'fortuna2014' near = within 30 km of the 2014 Fortuna swarm. Tests: step at each listed event date, and 'pre' = step at
(event - 31 d), i.e. the 30 d before the event vs the 30 d before that. Null: the same near-minus-far statistic at every grid date of
the product whose +-35 d window is free of the six large quakes (2010-01-10, 2014-03-10, 2016-12-08, 2021-12-20, 2022-12-20,
2024-12-05); % of null <= observed (drop), same-season subset (+-21 d of day of year), effective N ~ n_null / 20 (30-d windows,
3-d grid). NaN observation -> NaN.
Outputs data/sci/nearfar_steps/{episode}_{series,tests,entities}.csv, figures/{episode}_dvv_steps.png.
Usage: python scripts/sci_dvv_nearfar_steps.py ferndale2022|fortuna2014"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

R = '/home/seismic/LFE'
sys.path.insert(0, f'{R}/scripts')
OUT = f'{R}/data/sci/nearfar_steps'
os.makedirs(OUT, exist_ok=True)
KX = 111.195 * np.cos(np.radians(40.55)); KY = 111.195
QK = pd.to_datetime(['2010-01-10', '2014-03-10', '2016-12-08', '2021-12-20', '2022-12-20', '2024-12-05'])
EPI64 = (40.525, -124.423); AZ = 74.0
U = np.array([np.sin(np.radians(AZ)), np.cos(np.radians(AZ))]); V = np.array([-U[1], U[0]])


def near_ferndale(lat, lon):
    e = (np.asarray(lon) - EPI64[1]) * KX; n = (np.asarray(lat) - EPI64[0]) * KY
    x = e * U[0] + n * U[1]; y = e * V[0] + n * V[1]
    dx = np.where(x < 0, -x, np.where(x > 32.0, x - 32.0, 0.0))
    return np.hypot(dx, y) <= 20


def near_fortuna(lat, lon):
    return np.hypot((np.asarray(lon) + 124.086) * KX, (np.asarray(lat) - 40.586) * KY) <= 30


EPIS = {'ferndale2022': dict(near=near_ferndale, events={'2021 doublet': ('2021-12-20', 'Petrolia_2021'), '2022 M6.4': ('2022-12-20', 'Ferndale_2022')},
                             pre='2022 M6.4', excl='Ferndale_2022', span=('2021-06-01', '2023-06-30'),
                             lp=['0.1-0.2', '0.2-0.3'], is_=['0.1-1', '0.3-0.6', '0.5-1'], sc=['0.1-1Hz', '0.3-0.6Hz', '1-3Hz', '3-5Hz']),
        'fortuna2014': dict(near=near_fortuna, events={'swarm start': ('2014-03-02', None), '2014 M6.8': ('2014-03-10', 'M6.8_2014')},
                            pre='swarm start', excl='M6.8_2014', span=('2013-09-01', '2015-03-01'),
                            lp=['0.1-0.2', '0.2-0.3'], is_=[], sc=['0.1-0.3Hz', '0.3-0.6Hz', '1-3Hz', '3-5Hz'])}


def lp(band, excl):
    import sci_noise_lp_net as L
    E, data = L.load()
    sel = L.select(E, band, 'all', L.COMPS)
    bad = L.EV_SITE_EXCL.get(excl, set())
    first = next(iter(data.values()))['dates']
    t = L.DAY0 + pd.to_timedelta(first, 'D')
    CL = pd.read_csv(f'{R}/data/sci/noise_lp/sites.csv').set_index('site')
    rows = {}
    for e in sel.itertuples():
        if {e.a, e.b} & bad:
            continue
        rows.setdefault(e.pair, []).append(data[(e.pair, e.comp, band)]['step30_both'].astype(float) * 100)
    P = list(rows); S = np.array([np.nanmean(rows[p], axis=0) for p in P])
    a = [p.split('_')[0] for p in P]; b = [p.split('_')[1] for p in P]
    return t, S, (CL.lat[a].values + CL.lat[b].values) / 2, (CL.lon[a].values + CL.lon[b].values) / 2, P


def is_(band):
    import sci_noise_is_net as N
    E, data = N.load()
    sel = E[E.ok_series & (E.band == band) & E.comp.isin(['ZZ', 'TT'])]
    first = next(iter(data.values()))['dates']
    t = N.DAY0 + pd.to_timedelta(first, 'D')
    SI = pd.read_csv(f'{R}/data/sci/noise_is/sites.csv').set_index('site')
    rows = {}
    for e in sel.itertuples():
        d = data[(e.pair, e.comp, band)]
        s = d['step30_both'].astype(float) * 100
        s[~(d['step30_both_cc'].astype(float) >= 0.3)] = np.nan
        rows.setdefault((e.pair, e.a, e.b), []).append(s)
    K = list(rows); S = np.array([np.nanmean(rows[k], axis=0) for k in K])
    return (t, S, np.array([(SI.lat[a] + SI.lat[b]) / 2 for _, a, b in K]), np.array([(SI.lon[a] + SI.lon[b]) / 2 for _, a, b in K]),
            [k[0] for k in K])


_SC = None


def sc(band):
    global _SC
    if _SC is None:
        _SC = pd.read_csv(f'{R}/data/sci/noise_dvv_sc_full/sc_30day_back.csv', parse_dates=['t'])
        _SC = _SC[_SC.combo == 'SC']
    D = _SC[_SC.band == band]
    SI = pd.read_csv(f'{R}/data/sci/noise_is/sites.csv').set_index('site'); SI.loc['KCPC'] = SI.loc['KCPB']
    t = pd.date_range(D.t.min(), D.t.max(), freq='D')
    rows, la, lo, P, skipped = [], [], [], [], []
    for sta, h in D.groupby('sta'):
        c = sta.split('.')[1]
        if c not in SI.index:
            skipped.append(c); continue
        s = h.set_index('t').dvv_pct.reindex(t).values.astype(float)
        st = np.full(len(t), np.nan)
        st[1:-30] = s[31:] - s[:-31]                                   # step(d) = s(d+30) - s(d-1)
        rows.append(st); la.append(SI.lat[c]); lo.append(SI.lon[c]); P.append(c)
    if skipped:
        print('   SC stations without coordinates (skipped):', skipped)
    g = np.arange(0, len(t), 3)                                        # 3-day grid like the pair products
    return t[g], np.array(rows)[:, g], np.array(la), np.array(lo), P, (t, np.array(rows))


def at(t, S, d):
    """values at the grid date closest to d (within 2 days)."""
    i = int(np.argmin(np.abs((t - d).days)))
    return S[:, i] if abs((t[i] - d).days) <= 2 else np.full(S.shape[0], np.nan)


def main(ep):
    cfg = EPIS[ep]
    prods = [('LP', b, lambda b=b: lp(b, cfg['excl'])) for b in cfg['lp']] + [('IS', b, lambda b=b: is_(b)) for b in cfg['is_']] + \
            [('SC', b, lambda b=b: sc(b)) for b in cfg['sc']]
    ser, tests, ents = [], [], []
    t1, t2 = pd.Timestamp(cfg['span'][0]), pd.Timestamp(cfg['span'][1])
    for meth, band, fn in prods:
        res = fn(); t, S, la, lo, P = res[:5]
        near = cfg['near'](la, lo)
        with np.errstate(all='ignore'):
            nm = np.nanmedian(np.where(near[:, None], S, np.nan), axis=0); fm = np.nanmedian(np.where(~near[:, None], S, np.nan), axis=0)
        nn = np.isfinite(S[near]).sum(0); nf = np.isfinite(S[~near]).sum(0)
        nm[nn < 2] = np.nan; fm[nf < 3] = np.nan
        diff = nm - fm
        w = (t >= t1) & (t <= t2)
        for ti, a_, b_, c_, n1, n2 in zip(t[w], nm[w], fm[w], diff[w], nn[w], nf[w]):
            ser.append(dict(method=meth, band=band, t=ti, near=a_, far=b_, near_minus_far=c_, n_near=n1, n_far=n2))
        okn = np.array([not any(abs((q - tt).days) <= 35 for q in QK) for tt in t]) & np.isfinite(diff)
        doy = t.dayofyear.values
        targets = {nm_: pd.Timestamp(d) for nm_, (d, _) in cfg['events'].items()}
        targets['30 d before ' + cfg['pre']] = targets[cfg['pre']] - pd.Timedelta(days=31)
        for tn, d in targets.items():
            vals = at(t, S, d)
            obs = np.nanmedian(vals[near]) - np.nanmedian(vals[~near]) if np.isfinite(vals[near]).sum() >= 2 and np.isfinite(vals[~near]).sum() >= 3 else np.nan
            nl = diff[okn]; dd = np.abs(doy[okn] - d.dayofyear); ss = np.minimum(dd, 365 - dd) <= 21
            tests.append(dict(method=meth, band=band, test=tn, date=d.date(), obs=obs, n_near=int(np.isfinite(vals[near]).sum()),
                              n_far=int(np.isfinite(vals[~near]).sum()), near_med=np.nanmedian(vals[near]) if near.any() else np.nan,
                              far_med=np.nanmedian(vals[~near]), n_null=int(len(nl)), n_eff=round(len(nl) / 20),
                              pct_null_le=(100 * np.mean(nl <= obs)) if np.isfinite(obs) else np.nan, null_sd=float(np.std(nl)),
                              n_seas=int(ss.sum()), pct_seas_le=(100 * np.mean(nl[ss] <= obs)) if np.isfinite(obs) and ss.any() else np.nan))
            for p, isn, v in zip(P, near, vals):
                if isn:
                    ents.append(dict(method=meth, band=band, test=tn, entity=p, step=v))
        print(meth, band, 'entities', len(P), 'near', int(near.sum()))
    Sr = pd.DataFrame(ser); Te = pd.DataFrame(tests); En = pd.DataFrame(ents)
    Sr.to_csv(f'{OUT}/{ep}_series.csv', index=False); Te.to_csv(f'{OUT}/{ep}_tests.csv', index=False); En.to_csv(f'{OUT}/{ep}_entities.csv', index=False)
    pd.set_option('display.width', 250)
    print(Te.round(3).to_string(index=False))
    print(f'{len(Te)} one-sided tests; effective null N ~ n_null/20')
    figure(ep, cfg, Sr)


def figure(ep, cfg, Sr):
    t1, t2 = pd.Timestamp(cfg['span'][0]), pd.Timestamp(cfg['span'][1])
    keys = Sr[['method', 'band']].drop_duplicates().values.tolist()
    fig, ax = plt.subplots(len(keys), 1, figsize=(12, 2.0 * len(keys) + 1), sharex=True)
    for a, (m, b) in zip(np.atleast_1d(ax), keys):
        q = Sr[(Sr.method == m) & (Sr.band == b)]
        a.plot(q.t, q.far, '-', lw=1.0, color='#666', label=f'far (median of up to {int(q.n_far.max())})')
        a.plot(q.t, q.near, '-', lw=1.2, color='#D55E00', label=f'near (median of up to {int(q.n_near.max())})')
        a.axhline(0, color='k', lw=0.4); a.grid(alpha=0.3); a.set_ylabel(f'{m} {b}\nstep (%)'); a.legend(fontsize=7, loc='lower left', ncol=2)
        for nm_, (d, _) in cfg['events'].items():
            a.axvline(pd.Timestamp(d), color='r' if 'M6' in nm_ else 'k', ls='--', lw=0.8)
    np.atleast_1d(ax)[0].set_title(f'{ep}: dv/v of the 30 d after minus the 30 d before each date (same statistic for all methods); '
                                   'a sudden drop at t0 shows as a V centred on t0', fontsize=9, loc='left')
    np.atleast_1d(ax)[-1].set_xlim(t1, t2)
    fig.tight_layout(); fig.savefig(f'{R}/figures/{ep}_dvv_steps.png', dpi=130)
    print('figure written')


if __name__ == '__main__':
    main(sys.argv[1])
