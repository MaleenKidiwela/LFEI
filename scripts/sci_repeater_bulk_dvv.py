#!/usr/bin/env python3
"""Simple repeater time-lapse tests (Fable review 2026-11-28, plans/repeater_timelapse_inversion_plan.md 'NICE 10-12'),
done before any 3-D inversion.

Per pair (i,j) of a repeater family, one datum per station x phase (2-8 Hz, CC >= 0.9, not at search edge;
P = Z component, S = median of horizontals, Z if vertical-only):
    d = dt0 + g . dx + s * T          (ms; g = 3-D take-off gradient, T = 3-D travel time, event i)
s = fractional slowness change of the whole path (= -dv/v) between events i and j. P and S share dt0 and dx (origin
time cancels in the S-P contrast). Huber IRLS per pair. Needs >= 4 stations with both P and S.

Then per family, event series m_k by closure (s_ij = m_j - m_i, sum m = 0). Stacked event-level regression over
families: m_k = c_f + sum_q A_q H(t_k - D_q) [+ annual cos/sin], family offsets c_f, weights from closure variance;
uncertainty by block bootstrap over families; null by random sign flip of whole family series.

Tests: (A) bulk dv/v steps at the big quakes and seasonal; (B) the same by family depth class (<9, 9-17, >17 km);
(C) spread of s_ij vs time separation -> bound. Injection at raw-delay level (pattern added to delay_ms, everything
re-fitted): bulk path, deep-only (path below 12 km, straight-ray fraction), shallow-only (top 3 km under station).

Usage: python -I scripts/sci_repeater_bulk_dvv.py [fit|stack|all]   (env BD_OUT, default data/sci/repeater_bulk_dvv)
"""
import os
import sys

import numpy as np
import pandas as pd

R = '/home/seismic/LFE'
DL = f'{R}/data/sci/repeater_delays'
OUT = os.environ.get('BD_OUT', f'{R}/data/sci/repeater_bulk_dvv')
STEPS = {'2010 M6.5': '2010-01-10 00:27', '2014 M6.8': '2014-03-10 05:18', '2019 M5.6': '2019-06-23 03:53',
         '2021 M6.2': '2021-12-20 20:10', '2022 M6.4': '2022-12-20 10:34', '2024 M7.0': '2024-12-05 18:44'}
MIN_STA = 4
HUBER_K = 1.5
SIG_FLOOR = 1.0       # ms, added in quadrature to sigma_ms
NBOOT = 500


def catalog():
    C = pd.read_csv(f'{R}/data/sci/repeaters_2008_2026/clusters.csv')
    C['t'] = pd.to_datetime(C.Time)
    return C.sort_values('t').reset_index(drop=True)      # catalog order = event index i/j used everywhere


def load_data():
    """One datum per pair x station x phase."""
    d = pd.read_parquet(f'{DL}/direct.parquet', columns=['i', 'j', 'sta', 'comp', 'phase', 'band', 'delay_ms', 'cc',
                                                           'sigma_ms', 'edge'])
    d = d[(d.band == '2-8') & (d.cc >= 0.9) & (~d.edge)]
    P = d[(d.phase == 'P') & (d.comp == 0)]
    Sh = d[(d.phase == 'S') & (d.comp > 0)]
    Sz = d[(d.phase == 'S') & (d.comp == 0)]
    Sh = Sh.groupby(['i', 'j', 'sta'], as_index=False).agg(delay_ms=('delay_ms', 'median'), sigma_ms=('sigma_ms', 'median'))
    hz = Sh.set_index(['i', 'j', 'sta']).index
    Sz = Sz[~Sz.set_index(['i', 'j', 'sta']).index.isin(hz)]           # vertical only where no horizontal S
    out = pd.concat([P[['i', 'j', 'sta', 'delay_ms', 'sigma_ms']].assign(phase='P'),
                     Sh.assign(phase='S'), Sz[['i', 'j', 'sta', 'delay_ms', 'sigma_ms']].assign(phase='S')],
                    ignore_index=True)
    T = np.load(f'{R}/data/sci/repeaters_2008_2026/tt3d.npz', allow_pickle=True)   # our own file (object 'sta')
    col = {s: k for k, s in enumerate(T['sta'])}
    k = out.sta.map(col).values
    isP = (out.phase == 'P').values
    out['T_s'] = np.where(isP, T['tp'][out.i.values, k], T['ts'][out.i.values, k])
    G = np.where(isP[:, None], T['gp'][out.i.values, k], T['gs'][out.i.values, k])
    out['gx'], out['gy'], out['gz'] = G[:, 0], G[:, 1], G[:, 2]
    out = out[np.isfinite(out.T_s) & np.isfinite(G).all(1)]
    # straight-ray fractions for injection patterns
    C = catalog()
    z = C.depth.values[out.i.values]
    out['f_deep'] = np.clip((z - 12.0) / np.maximum(z, 0.1), 0, 1)
    v_top = np.where((out.phase == 'P').values, 3.5, 2.0)   # km/s, top 3 km (approx., vertical path)
    out['T_top_s'] = 3.0 / v_top
    return out.reset_index(drop=True)


def huber(A, y, w0):
    w = w0.copy()
    for _ in range(10):
        sw = np.sqrt(w)
        m, *_ = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)
        r = y - A @ m
        s = 1.4826 * np.median(np.abs(r) * np.sqrt(w0)) + 1e-6
        u = np.abs(r) * np.sqrt(w0) / s
        w = w0 * np.minimum(1.0, HUBER_K / np.maximum(u, 1e-9))
    cov = np.linalg.pinv((A * w[:, None]).T @ A) * max(1.0, np.sum(w * r ** 2) / max(1, len(y) - A.shape[1]))
    return m, cov, r


def fit_pairs(D, delay):
    """Per-pair fit; delay = array aligned with D (ms). Returns DataFrame i, j, s, s_err, dx, dy, dz, dt0, n."""
    rows = []
    for (i, j), idx in D.groupby(['i', 'j']).indices.items():
        q = D.iloc[idx]
        sp = q.groupby('sta').phase.nunique()
        if (sp == 2).sum() < MIN_STA:
            continue
        A = np.c_[np.ones(len(q)), q.gx.values, q.gy.values, q.gz.values, q.T_s.values * 1e3]  # s in fraction
        w0 = 1.0 / (q.sigma_ms.values ** 2 + SIG_FLOOR ** 2)
        m, cov, r = huber(A, delay[idx], w0)
        rows.append((i, j, m[4], np.sqrt(cov[4, 4]), m[1], m[2], m[3], m[0], len(q), 1.4826 * np.median(np.abs(r))))
    return pd.DataFrame(rows, columns=['i', 'j', 's', 's_err', 'dx_m', 'dy_m', 'dz_m', 'dt0_ms', 'n', 'res_mad_ms'])


def closure(F, fam):
    """Event series per family: s_ij = m_j - m_i, sum m = 0. Returns event, family, m, m_err."""
    out = []
    for f, q in F.groupby(fam):
        ev = np.unique(np.r_[q.i.values, q.j.values])
        if len(ev) < 2:
            continue
        loc = {e: k for k, e in enumerate(ev)}
        A = np.zeros((len(q) + 1, len(ev)))
        A[np.arange(len(q)), q.j.map(loc).values] = 1
        A[np.arange(len(q)), q.i.map(loc).values] = -1
        A[-1] = 1
        w = np.r_[1 / q.s_err.values ** 2, 1e6 * np.median(1 / q.s_err.values ** 2)]
        sw = np.sqrt(w)
        N = (A * w[:, None]).T @ A
        m = np.linalg.lstsq(A * sw[:, None], np.r_[q.s.values, 0] * sw, rcond=None)[0]
        Ci = np.linalg.pinv(N)
        r = q.s.values - (m[q.j.map(loc).values] - m[q.i.map(loc).values])
        chi = np.sum(r ** 2 / q.s_err.values ** 2) / max(1, len(q) - (len(ev) - 1))
        err = np.sqrt(np.clip(np.diag(Ci), 0, None) * max(1.0, chi))
        out.append(pd.DataFrame(dict(event=ev, family=f, m=m, m_err=err)))
    return pd.concat(out, ignore_index=True)


def stack_regress(E, t, steps, seasonal=True, nboot=NBOOT, seed=0):
    """m_k = c_f + sum A_q H(t_k - D_q) + a cos + b sin. Returns estimates, bootstrap sd (families), null 95 % |A|."""
    E = E.copy()
    E['t'] = t[E.event.values]
    fams = E.family.unique()
    def design(Ee):
        fi = pd.factorize(Ee.family)[0]
        Xf = np.zeros((len(Ee), fi.max() + 1)); Xf[np.arange(len(Ee)), fi] = 1
        cols = [(Ee.t >= pd.Timestamp(D)).astype(float).values for D in steps.values()]
        names = list(steps)
        if seasonal:
            doy = 2 * np.pi * Ee.t.dt.dayofyear.values / 365.25
            cols += [np.cos(doy), np.sin(doy)]; names += ['cos', 'sin']
        return np.c_[Xf, np.array(cols).T] if cols else Xf, names, Xf.shape[1]
    def solve(Ee, y):
        X, names, nf = design(Ee)
        w = 1 / (Ee.m_err.values ** 2 + 1e-12)
        sw = np.sqrt(w)
        b = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
        return pd.Series(b[nf:], index=names)
    est = solve(E, E.m.values)
    rng = np.random.default_rng(seed)
    boots, nulls = [], []
    g = {f: q for f, q in E.groupby('family')}
    for _ in range(nboot):
        pick = rng.choice(fams, len(fams))
        Eb = pd.concat([g[f].assign(family=k) for k, f in enumerate(pick)], ignore_index=True)
        boots.append(solve(Eb, Eb.m.values))
        sign = pd.Series(rng.choice([-1.0, 1.0], len(fams)), index=fams)
        nulls.append(solve(E, E.m.values * sign[E.family].values))
    B, Nl = pd.DataFrame(boots), pd.DataFrame(nulls)
    # how many families have events on both sides of each step (only they constrain it)
    nfam = {k: int(E.groupby('family').t.agg(lambda x: (x < pd.Timestamp(D)).any() and (x >= pd.Timestamp(D)).any()).sum())
            for k, D in steps.items()}
    return pd.DataFrame(dict(est=est, boot_sd=B.std(), null95=Nl.abs().quantile(0.95),
                             n_fam=pd.Series(nfam))).loc[est.index]


def inject(D, t, pattern, amp, date):
    """Raw-delay injection: slowness change amp (fraction) for events after date, pattern in {bulk, deep, shallow}."""
    h = (t[D.j.values] >= pd.Timestamp(date)).astype(float) - (t[D.i.values] >= pd.Timestamp(date)).astype(float)
    T = {'bulk': D.T_s.values, 'deep': D.T_s.values * D.f_deep.values, 'shallow': D.T_top_s.values}[pattern]
    return D.delay_ms.values + h * amp * T * 1e3


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else 'all'
    os.makedirs(OUT, exist_ok=True)
    C = catalog()
    t = C.t.values.astype('datetime64[ns]')
    t = pd.DatetimeIndex(t)
    Pp = pd.read_parquet(f'{DL}/pairs.parquet')
    D = load_data()
    D = D.merge(Pp[['i', 'j', 'cl95', 'cl90', 'within95']], on=['i', 'j'])
    print(f'{len(D)} station-phase data, {D.groupby(["i", "j"]).ngroups} pairs', flush=True)
    if stage in ('fit', 'all'):
        F = fit_pairs(D, D.delay_ms.values).merge(Pp[['i', 'j', 'cl95', 'cl90', 'within95']], on=['i', 'j'])
        F['dt_d'] = (t[F.j.values] - t[F.i.values]).days
        F['depth'] = C.depth.values[F.i.values]
        F['dxyz'] = np.sqrt(F.dx_m ** 2 + F.dy_m ** 2 + F.dz_m ** 2)
        F.to_parquet(f'{OUT}/pair_fits.parquet')
        inj = []
        for pat, amp, date in [('bulk', 1e-3, STEPS['2014 M6.8']), ('deep', 1e-3, STEPS['2014 M6.8']),
                               ('shallow', 1e-2, STEPS['2014 M6.8']), ('bulk', 1e-3, STEPS['2024 M7.0'])]:
            Fi = fit_pairs(D, inject(D, t, pat, amp, date))
            Fi = Fi.merge(F[['i', 'j', 's']], on=['i', 'j'], suffixes=('', '_0'))
            Fi['ds'] = Fi.s - Fi.s_0
            h = (t[Fi.j.values] >= pd.Timestamp(date)).astype(float) - (t[Fi.i.values] >= pd.Timestamp(date)).astype(float)
            sel = h != 0
            ratio = np.median(Fi.ds[sel] / (h[sel] * amp))
            inj.append(dict(pattern=pat, amp=amp, date=date, n_pairs=int(sel.sum()), recovered_over_injected=ratio,
                            leak_unstraddled=np.median(np.abs(Fi.ds[~sel]))))
            print('inject', pat, amp, date, 'pairs', sel.sum(), 'recovered/injected (as bulk s)', round(ratio, 3), flush=True)
        pd.DataFrame(inj).to_csv(f'{OUT}/injection_pairs.csv', index=False)
    F = pd.read_parquet(f'{OUT}/pair_fits.parquet')
    if stage in ('stack', 'all'):
        mad = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))
        F['sep'] = pd.cut(F.dt_d.abs(), [-1, 30, 365, 1825, 1e5], labels=['<30d', '30d-1y', '1-5y', '>5y'])
        res = []
        for lab, sel in [('within95 all', F.within95), ('within95 |dx|<100m', F.within95 & (F.dxyz < 100)),
                         ('cl90 all', F.cl90 >= 0)]:
            g = F[sel].groupby('sep', observed=True).s.agg(['size', 'median', mad])
            g['set'] = lab
            res.append(g.reset_index())
            print(lab); print((g[['size', 'median', '<lambda_0>']] * [1, 100, 100]).round(4).rename(
                columns={'median': 'median dv/v-ish %', '<lambda_0>': 'spread %'}))
        pd.concat(res).to_csv(f'{OUT}/s_vs_separation.csv', index=False)
        Fw = F[F.within95]
        E = closure(Fw, Fw.cl95)
        E['depth'] = C.depth.values[E.event.values]
        E.to_parquet(f'{OUT}/event_series.parquet')
        out = []
        for lab, sel in [('all', E.family >= 0), ('depth<9', E.groupby('family').depth.transform('median') < 9),
                         ('depth9-17', E.groupby('family').depth.transform('median').between(9, 17)),
                         ('depth>17', E.groupby('family').depth.transform('median') > 17)]:
            r = stack_regress(E[sel], t, STEPS)
            r['set'] = lab
            out.append(r)
            print('stacked regression', lab, ' families', E[sel].family.nunique(), ' (x100 = %, s = -dv/v)')
            print((r[['est', 'boot_sd', 'null95']] * 100).round(4).join(r.n_fam))
        pd.concat(out).to_csv(f'{OUT}/step_estimates.csv')


if __name__ == '__main__':
    main()
