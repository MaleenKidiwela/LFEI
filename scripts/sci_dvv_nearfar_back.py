#!/usr/bin/env python
"""(2026-11-30) Near-vs-far dv/v with ONE product for every method: backward moving stacks stepped 1 day, n = 10 and 30 days.
  LP  long-period pairs  MTJ_LH/dvv_back  (scripts/sci_noise_backstacks.py lp), selection sci_noise_lp_net.load/select (kind 'all';
      0.05-0.1 Hz broadband pairs only), all comps averaged per pair; bands 0.05-0.1, 0.1-0.2, 0.2-0.3
  IS  short-period pairs MTJ_IS/dvv_2008_back (sci_noise_backstacks.py is), selection sci_noise_is_net.load (IS_SPAN=2008) ok_series,
      ZZ+TT averaged per pair; bands 0.1-0.3, 0.3-0.6, 0.5-1, 0.1-1, 1-2 (pairs <= 25 km)
  SC  single stations    sc_10day_back.csv / sc_30day_back.csv (combo SC); bands 0.1-0.3, 0.3-0.6, 0.5-1, 1-3, 3-5 Hz
FIXED entity sets (Fable review of the 2022 dv/v, fix 2): an entity enters an episode only if it has a value on >= 70 % of the days
of [REF start, display end]; each entity is referenced to its own mean over REF; near / far = median over the fixed sets.
Episodes: fortuna2014 near = <= 30 km of the 2014 swarm (REF 2013-09-01..2014-02-27, display 2013-09-01..2015-03-01);
ferndale2022 near = <= 20 km of the M6.4 fault segment (FFM strike az 74 through the epicentre, 0..32 km; REF 2021-06-01..2021-12-15,
display 2021-06-01..2023-06-30).
Tests on near-minus-far D(t) (n-day back-stack): event step = D(t0 + n) - D(t0 - 1) (stack of the n days after vs the n days before);
pre-event = D(t0 - 1) - D(t0 - n - 1). Null: the same at every day of 2009-2026 (IS 2008 run too) whose +-(n + 10) d is free of the six
large quakes; % of null <= observed (drop); same-season subset (+-21 d of day of year); n_eff ~ n_null / n.
Outputs data/sci/nearfar_back/{episode}_n{n}_{series,tests}.csv, figures/{episode}_dvv_back{n}.png.
Usage: python -I scripts/sci_dvv_nearfar_back.py fortuna2014|ferndale2022"""
import glob
import os
import sys

os.environ['IS_SPAN'] = '2008'
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

R = '/home/seismic/LFE'
sys.path.insert(0, f'{R}/scripts')
OUT = f'{R}/data/sci/nearfar_back'
os.makedirs(OUT, exist_ok=True)
KX = 111.195 * np.cos(np.radians(40.55)); KY = 111.195
QK = pd.to_datetime(['2010-01-10', '2014-03-10', '2016-12-08', '2021-12-20', '2022-12-20', '2024-12-05'])
DAY0 = pd.Timestamp('2008-01-01')
EPI64 = (40.525, -124.423); AZ = 74.0
U = np.array([np.sin(np.radians(AZ)), np.cos(np.radians(AZ))]); V = np.array([-U[1], U[0]])


def near_ferndale(lat, lon):
    e = (np.asarray(lon) - EPI64[1]) * KX; n = (np.asarray(lat) - EPI64[0]) * KY
    x = e * U[0] + n * U[1]; y = e * V[0] + n * V[1]
    return np.hypot(np.where(x < 0, -x, np.where(x > 32.0, x - 32.0, 0.0)), y) <= 20


def near_fortuna(lat, lon):
    return np.hypot((np.asarray(lon) + 124.086) * KX, (np.asarray(lat) - 40.586) * KY) <= 30


EPIS = {'fortuna2014': dict(near=near_fortuna, ref=('2013-09-01', '2014-02-27'), disp=('2013-09-01', '2015-03-01'),
                            events={'swarm start': '2014-03-02', '2014 M6.8': '2014-03-10'}, pre='swarm start'),
        'ferndale2022': dict(near=near_ferndale, ref=('2021-06-01', '2021-12-15'), disp=('2021-06-01', '2023-06-30'),
                             events={'2021 doublet': '2021-12-20', '2022 M6.4': '2022-12-20'}, pre='2022 M6.4')}
LPB = ['0.05-0.1', '0.1-0.2', '0.2-0.3']; ISB = ['0.1-0.3', '0.3-0.6', '0.5-1', '0.1-1', '1-2']
SCB = ['0.1-0.3Hz', '0.3-0.6Hz', '0.5-1Hz', '1-3Hz', '3-5Hz']


def load_pairs():
    """entity lists (pair, comp, band) per product with midpoints; daily index from 2008-01-01."""
    import sci_noise_lp_net as L
    E, _ = L.load()
    CL = pd.read_csv(f'{R}/data/sci/noise_lp/sites.csv').set_index('site')
    lp = {}
    for b in LPB:
        sel = L.select(E, b, 'BB' if b == '0.05-0.1' else 'all', L.COMPS)
        lp[b] = sel[['pair', 'comp', 'a', 'b']].copy()
    import sci_noise_is_net as N
    assert N.SPAN2008
    Ei, _ = N.load()
    is_ = {b: Ei[Ei.ok_series & (Ei.band == b) & Ei.comp.isin(['ZZ', 'TT'])][['pair', 'comp', 'a', 'b']].copy() for b in ISB}
    SI = pd.read_csv(f'{R}/data/sci/noise_is/sites.csv').set_index('site'); SI.loc['KCPC'] = SI.loc['KCPB']
    return lp, is_, CL, SI


def read_back(dirn, sel, band, n):
    """pair-level series (% ) averaged over comps; returns dict pair -> array (NDAYS from 2008-01-01)."""
    out = {}
    for p, g in sel.groupby('pair'):
        fn = f'{dirn}/{p}.npz'
        if not os.path.exists(fn):
            continue
        Z = np.load(fn)
        assert str(Z['day0']) == '2008-01-01'
        arrs = [Z[k].astype(float) * 100 for c in g.comp for k in [f'{c}|{band}|s{n}_both_dvv'] if k in Z.files]
        if arrs:
            with np.errstate(all='ignore'):
                out[p] = np.nanmean(arrs, axis=0)
    return out


def products(n, lp, is_, CL, SI):
    P = {}
    for b in LPB:
        d = read_back('/data/wsd02/maleen_data/MTJ_LH/dvv_back', lp[b], b, n)
        ab = lp[b].drop_duplicates('pair').set_index('pair')
        P[('LP', b)] = (d, {p: ((CL.lat[ab.a[p]] + CL.lat[ab.b[p]]) / 2, (CL.lon[ab.a[p]] + CL.lon[ab.b[p]]) / 2) for p in d})
    for b in ISB:
        d = read_back('/data/wsd02/maleen_data/MTJ_IS/dvv_2008_back', is_[b], b, n)
        ab = is_[b].drop_duplicates('pair').set_index('pair')
        P[('IS', b)] = (d, {p: ((SI.lat[ab.a[p]] + SI.lat[ab.b[p]]) / 2, (SI.lon[ab.a[p]] + SI.lon[ab.b[p]]) / 2) for p in d})
    D = pd.read_csv(f'{R}/data/sci/noise_dvv_sc_full/sc_{n}day_back.csv', parse_dates=['t'])
    D = D[D.combo == 'SC']
    idx = DAY0 + pd.to_timedelta(np.arange(len(next(iter(P[('LP', LPB[1])][0].values())))), 'D')
    for b in SCB:
        d, c = {}, {}
        for sta, h in D[D.band == b].groupby('sta'):
            s = sta.split('.')[1]
            if s not in SI.index:
                print('   SC station without coordinates skipped:', s); continue
            d[s] = h.set_index('t').dvv_pct.reindex(idx).values.astype(float); c[s] = (SI.lat[s], SI.lon[s])
        P[('SC', b)] = (d, c)
    return idx, P


def analyse(ep, n, idx, P):
    cfg = EPIS[ep]
    r0, r1 = (pd.Timestamp(x) for x in cfg['ref']); d0, d1 = (pd.Timestamp(x) for x in cfg['disp'])
    rs, ws = (idx >= r0) & (idx <= r1), (idx >= r0) & (idx <= d1)
    ser, tests = [], []
    for (m, b), (d, c) in P.items():
        ents = [k for k, v in d.items() if np.isfinite(v[ws]).mean() >= 0.7 and np.isfinite(v[rs]).sum() >= 0.5 * rs.sum()]
        if not ents:
            continue
        S = np.array([d[k] - np.nanmean(d[k][rs]) for k in ents])
        la = np.array([c[k][0] for k in ents]); lo = np.array([c[k][1] for k in ents])
        nr = cfg['near'](la, lo)
        if nr.sum() < 2 or (~nr).sum() < 3:
            print(m, b, n, 'too few near/far', nr.sum(), (~nr).sum()); continue
        with np.errstate(all='ignore'):
            nm = np.nanmedian(S[nr], axis=0); fm = np.nanmedian(S[~nr], axis=0)
        Dd = nm - fm
        w = (idx >= d0) & (idx <= d1)
        ser.append(pd.DataFrame(dict(method=m, band=b, n=n, t=idx[w], near=nm[w], far=fm[w], near_minus_far=Dd[w],
                                     n_near=int(nr.sum()), n_far=int((~nr).sum()))))
        ok = np.isfinite(Dd)
        for nm_, t0s in list(cfg['events'].items()) + [('pre ' + cfg['pre'], cfg['events'][cfg['pre']])]:
            t0 = pd.Timestamp(t0s); i0 = int((t0 - DAY0).days)
            pre = nm_.startswith('pre ')
            def stat(i):
                a, bb = (i - 1, i - n - 1) if pre else (i + n, i - 1)
                return Dd[a] - Dd[bb] if 0 <= bb and a < len(Dd) else np.nan
            obs = stat(i0)
            gi = np.arange(n + 2, len(Dd) - n - 1)
            free = np.array([not np.any(np.abs((QK - idx[i]).days) <= n + 10) for i in gi])
            gi = gi[free & (idx[gi] >= pd.Timestamp('2009-01-01'))]
            nl = np.array([stat(i) for i in gi]); fin = np.isfinite(nl); nl, gi = nl[fin], gi[fin]
            dd = np.abs(idx[gi].dayofyear - t0.dayofyear); ss = np.minimum(dd, 365 - dd) <= 21
            tests.append(dict(method=m, band=b, n=n, test=nm_, n_near=int(nr.sum()), n_far=int((~nr).sum()), obs=obs,
                              near_change=(nm[i0 - 1] - nm[i0 - n - 1]) if pre else (nm[i0 + n] - nm[i0 - 1]),
                              far_change=(fm[i0 - 1] - fm[i0 - n - 1]) if pre else (fm[i0 + n] - fm[i0 - 1]),
                              n_null=len(nl), n_eff=round(len(nl) / n), pct_null_le=100 * np.mean(nl <= obs) if np.isfinite(obs) else np.nan,
                              n_seas=int(ss.sum()), pct_seas_le=100 * np.mean(nl[ss] <= obs) if np.isfinite(obs) and ss.any() else np.nan))
    Sr = pd.concat(ser, ignore_index=True); Te = pd.DataFrame(tests)
    Sr.to_csv(f'{OUT}/{ep}_n{n}_series.csv', index=False); Te.to_csv(f'{OUT}/{ep}_n{n}_tests.csv', index=False)
    return Sr, Te


def figure(ep, n, Sr):
    cfg = EPIS[ep]
    keys = Sr[['method', 'band']].drop_duplicates().values.tolist()
    d0, d1 = (pd.Timestamp(x) for x in cfg['disp'])
    g = pd.read_csv(f'{R}/data/sci/decline/raw/ghcn_USW00024213.csv', parse_dates=['DATE']); g['P'] = pd.to_numeric(g.PRCP, errors='coerce') / 10
    g = g[g.DATE.between(d0, d1)]
    fig, ax = plt.subplots(len(keys) + 1, 1, figsize=(12, 1.55 * len(keys) + 1.4), sharex=True,
                           gridspec_kw=dict(height_ratios=[0.6] + [1] * len(keys)))
    ax[0].bar(g.DATE, g.P, width=1, color='#0072B2'); ax[0].set_ylabel('rain\n(mm/d)', fontsize=8)
    names = {'LP': 'long-period pairs', 'IS': 'short-period pairs', 'SC': 'single stations'}
    for a, (m, b) in zip(ax[1:], keys):
        q = Sr[(Sr.method == m) & (Sr.band == b)]
        a.plot(q.t, q.far, '-', lw=0.9, color='#666', label=f'far ({q.n_far.iloc[0]})')
        a.plot(q.t, q.near, '-', lw=1.2, color='#D55E00', label=f'near ({q.n_near.iloc[0]})')
        a.axhline(0, color='k', lw=0.4); a.grid(alpha=0.3)
        a.set_ylabel(f'{names[m]}\n{b.replace("Hz", "")} Hz (%)', fontsize=8); a.legend(fontsize=7, loc='lower left', ncol=2)
        a.tick_params(labelsize=7)
    for a in ax:
        for nm_, t in cfg['events'].items():
            a.axvline(pd.Timestamp(t), color='r' if 'M6' in nm_ else '#6a3d9a', ls='--', lw=0.8)
    ax[0].set_title(f'{ep}: dv/v, {n}-day backward stacks stepped 1 day (all methods); fixed sets of pairs/stations; '
                    f'near = {"<= 30 km of the swarm" if ep == "fortuna2014" else "<= 20 km of the M6.4 fault"}; dashed = events',
                    fontsize=9, loc='left')
    ax[-1].set_xlim(d0, d1)
    fig.tight_layout(); fig.savefig(f'{R}/figures/{ep}_dvv_back{n}.png', dpi=130)


def main(eps):
    lp, is_, CL, SI = load_pairs()
    pd.set_option('display.width', 250)
    for n in (10, 30):
        idx, P = products(n, lp, is_, CL, SI)
        for ep in eps:
            Sr, Te = analyse(ep, n, idx, P)
            figure(ep, n, Sr)
            print(f'== {ep}, {n}-day back-stacks'); print(Te.round(3).to_string(index=False))


if __name__ == '__main__':
    main(sys.argv[1:] or list(EPIS))
