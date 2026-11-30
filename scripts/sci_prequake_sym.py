"""Repeater rate in windows around the big quakes with exposure-based (symmetric) expectations - correction of scripts/sci_creep.py
'around quakes' (plan scratchpad plan_prequake_symmetric.md, revised after Fable plan review 2026-11-29; prototype scratchpad/pq/d2-d3.py).

Why: sci_creep scaled each synthetic realisation by LEVEL instead of thinning counts (null too narrow -> spurious p), counted young
families' early repeats in the baseline, and gave late-appearing families synthetic repeats before they existed.

Events/families exactly as sci_creep (data/sci/continuous_creep/creep_events_{FAM}_uniform.parquet: above-cut events, rep flag, region
W/CapeOff/Petrolia/E, depth class, set creep/burst). Quakes: the 8 of sci_creep. Between-quake time = outside 1 yr after any of them.
Expectation (counts primary): family at risk from first above-cut event + A (A = 1 yr primary; 0.5 and 2 yr shown); repeats counted only if
the family is >= A old. Baseline = mature repeats / mature at-risk family-years, between-quake time 2012.0 .. catalog end, excluding the
window itself. Window: pre windows between-quake parts only (effective length reported; 'not testable' if < 25 % of the nominal length or
< 1 at-risk family-year); post windows unmasked. Test: conditional binomial (P_lo, P_hi); rate ratio with Clopper-Pearson 95 %.
Variants: A 0.5/1/2; 'prosp' = at risk from the 2nd event, count 3rd+ events, creep class from past intervals only (no outcome selection);
'agestrat' = expectation stratified by family age (1-2, 2-5, 5-10, 10-20 yr); 'base<M7' = baseline ending at the M7.0; 'allfam' = creep
and burst families. Family bootstrap (1000) of the ratio for the primary variant. NJ slip (secondary): obs slip vs mature baseline slip
rate x window exposure, family bootstrap.
Calibration: for pre windows of the primary variant, the same statistic at up to 300 quiet dates (whole window + 1 yr before quake-free,
2013-2024.9); calibrated p = fraction of quiet dates with P_lo <= observed (power: fraction with 0 or <= 1 repeats also reported).
Yearly table: between-quake mature repeat rate per 100 at-risk family-years by year and region.
Outputs data/sci/prequake_sym/{windows_{FAM}.csv, yearly_{FAM}.csv}; figures/prequake_sym.png. Env PQ_FAM (fixed_90 | fixed_95).
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np, pandas as pd
from scipy.stats import binom, beta

R = '/home/seismic/LFE'; I = f'{R}/data/sci/continuous_creep'; O = f'{R}/data/sci/prequake_sym'; os.makedirs(O, exist_ok=True)
FAM = os.environ.get('PQ_FAM', 'fixed_90'); DAY = 1 / 365.25
QN = ['2010-01 M6.5', '2014 M6.8', '2015 M5.7', '2019 M5.6', '2020-03 M5.8', '2021-12 M6.2', '2022-12 M6.4', '2024 M7.0']


def dyr(t): t = pd.to_datetime(pd.Series(t)); return np.asarray(1970 + (t - pd.Timestamp('1970-01-01')) / pd.Timedelta(days=365.25))


QT = dyr(['2010-01-10 00:27:39', '2014-03-10 05:18:13', '2015-01-28 21:08:54', '2019-06-23 03:53:03', '2020-03-09 02:59:09',
          '2021-12-20 20:10:20', '2022-12-20 10:34:25', '2024-12-05 18:44:21'])
WIN = {'pre2y': (-2.0, 0.0), 'pre6m': (-0.5, 0.0), 'pre30d': (-30 * DAY, 0.0), 'post30d': (0.0, 30 * DAY), 'post1y': (30 * DAY, 1.0)}
REGS = ['W', 'CapeOff', 'Petrolia', 'E', 'all']


def aq(t): t = np.asarray(t, float); return np.any((t[:, None] >= QT[None, :]) & (t[:, None] < QT[None, :] + 1), axis=1)


E = pd.read_parquet(f'{I}/creep_events_{FAM}_uniform.parquet').sort_values(['fam', 'yr']).reset_index(drop=True)
T1 = float(E.yr.max()) + 1e-6
G = np.arange(2008.0, T1, DAY); GB = ~aq(G)                       # daily grid
E['k'] = E.groupby('fam').cumcount(); E['t0'] = E.groupby('fam').yr.transform('min'); E['age'] = E.yr - E.t0
E['t2'] = E.fam.map(E[E.k == 1].set_index('fam').yr)
E['aq'] = aq(E.yr.values)
F = E.groupby('fam').agg(t0=('yr', 'min'), t2=('t2', 'first'), reg=('reg', 'first'), set=('set', 'first'), n=('yr', 'size'))
FI = {f: k for k, f in enumerate(F.index)}


def prosp_risk(fams, A):
    """prospective rule: at risk from max(event j, t2 + A) to the next event while the median of past intervals (2nd..j) >= 30 d;
    the counted repeats are the 3rd+ events whose past-interval median (before them) >= 30 d."""
    risk = np.zeros((len(fams), len(G)), bool); keep = []
    for i, f in enumerate(fams):
        g = E[E.fam == f]; ty = g.yr.values; d = g.dt.values; t2 = F.at[f, 't2']
        for j in range(1, len(g)):
            if np.nanmedian(d[1:j + 1]) >= 30 * DAY:
                ta = max(ty[j], t2 + A); tb = ty[j + 1] if j + 1 < len(g) else T1
                risk[i] |= (G >= ta) & (G < tb)
                if j + 1 < len(g) and ty[j + 1] - t2 >= A: keep.append(g.index[j + 1])
    return risk, E.loc[keep]


_cache = {}


def setup(variant, A, rg, sets):
    key = (variant, A, rg, sets)
    if key in _cache: return _cache[key]
    f = F[((F.reg == rg) | (rg == 'all')) & F.set.isin(sets)]
    if variant == 'prosp':
        f = F[(F.reg == rg) | (rg == 'all')]; risk, e = prosp_risk(f.index, A)
    else:
        risk = G[None, :] >= (f.t0.values + A)[:, None]
        e = E[E.fam.isin(f.index) & E.rep & (E.age >= A)]
    fidx = np.array([np.flatnonzero(f.index.values == x)[0] for x in e.fam.values]) if len(e) else np.zeros(0, int)
    _cache[key] = (f, risk, e, fidx); return _cache[key]


def masks(tq, a, b, base_end):
    wm = (G >= tq + a) & (G < tq + b) & (GB if b <= 0 else True)
    bm = (G >= 2012.0) & (G < base_end) & GB & ~((G >= tq + a) & (G < tq + b))
    return wm, bm


def stat(variant, A, rg, tq, a, b, base_end=None, sets=('creep',), boot=0, slip=False, rng=None):
    f, risk, e, fidx = setup(variant, A, rg, sets); be = T1 if base_end is None else base_end
    wm, bm = masks(tq, a, b, be)
    xw_f = risk[:, wm].sum(1) * DAY; xb_f = risk[:, bm].sum(1) * DAY; xw, xb = xw_f.sum(), xb_f.sum()
    ty = e.yr.values; ea = e.aq.values
    inw = (ty >= tq + a) & (ty < tq + b) & ((~ea) if b <= 0 else True)
    inb = (ty >= 2012.0) & (ty < be) & (~ea) & ~((ty >= tq + a) & (ty < tq + b))
    nw, nb = int(inw.sum()), int(inb.sum())
    out = dict(obs=nw, base=nb, exp_fy=xw, base_fy=xb, eff_len=float(wm.sum() * DAY), exp=nb * xw / xb if xb > 0 else np.nan)
    if xb > 0 and xw > 0 and nw + nb > 0:
        p = xw / (xw + xb); n = nw + nb
        out['P_lo'] = binom.cdf(nw, n, p); out['P_hi'] = binom.sf(nw - 1, n, p)
        qlo = beta.ppf(0.025, nw, n - nw + 1) if nw > 0 else 0.0; qhi = beta.ppf(0.975, nw + 1, n - nw) if nw < n else 1.0
        out['ratio'] = nw / out['exp'] if out['exp'] > 0 else np.nan
        out['ratio_lo'] = qlo / (1 - qlo) * xb / xw; out['ratio_hi'] = (qhi / (1 - qhi) * xb / xw) if qhi < 1 else np.inf
    if boot and xb > 0 and xw > 0:
        cw = np.bincount(fidx[inw], minlength=len(f)); cb = np.bincount(fidx[inb], minlength=len(f)); rs = []
        for _ in range(boot):
            s = rng.integers(0, len(f), len(f)); XB = xb_f[s].sum(); XW = xw_f[s].sum()
            if XB > 0 and cb[s].sum() > 0 and XW > 0: rs.append(cw[s].sum() / (cb[s].sum() * XW / XB))
        if rs: out['boot_lo'], out['boot_hi'] = np.percentile(rs, [2.5, 97.5])
    if slip and xb > 0 and xw > 0:
        sw = e.s_nj.values[inw].sum(); sb = e.s_nj.values[inb].sum(); out['slip_obs_cm'] = sw; out['slip_exp_cm'] = sb * xw / xb
    return out


def agestrat(rg, tq, a, b, base_end=None):
    f = F[((F.reg == rg) | (rg == 'all')) & (F.set == 'creep')]; be = T1 if base_end is None else base_end
    wm, bm = masks(tq, a, b, be); age = G[None, :] - f.t0.values[:, None]
    ee = E[E.fam.isin(f.index) & E.rep]; ex, nb = 0.0, 0
    for lo, hi in ((1, 2), (2, 5), (5, 10), (10, 20)):
        m = (age >= lo) & (age < hi); xw = m[:, wm].sum() * DAY; xb = m[:, bm].sum() * DAY
        bb = ee[(ee.age >= lo) & (ee.age < hi) & (ee.yr >= 2012) & (ee.yr < be) & ~ee.aq & ~((ee.yr >= tq + a) & (ee.yr < tq + b))]
        if xb > 0: ex += len(bb) / xb * xw
        nb += len(bb)
    ty = ee[(ee.age >= 1)].yr.values; eaq = ee[(ee.age >= 1)].aq.values
    nw = int(((ty >= tq + a) & (ty < tq + b) & ((~eaq) if b <= 0 else True)).sum())
    return nw, ex


def main():
    rng = np.random.default_rng(5); rows = []
    cand = rng.uniform(2013.0, 2024.9, 6000)
    ntest = 0
    for qn, tq in zip(QN, QT):
        for wn, (a, b) in WIN.items():
            if tq + b > T1: continue
            for rg in REGS:
                ntest += 1
                base = dict(quake=qn, win=wn, reg=rg)
                p = stat('plan', 1.0, rg, tq, a, b, boot=1000, slip=True, rng=rng)
                testable = (p['eff_len'] >= 0.25 * (b - a)) and (p['exp_fy'] >= 1.0)
                row = dict(**base, variant='A1 (primary)', testable=testable, contaminated=bool(np.any((QT != tq) & (QT >= tq + a) & (QT < tq + b))), **p)
                if b <= 0 and testable:                                   # quiet-date calibration of the primary pre-window statistic
                    ok = [d for d in cand if not np.any((QT >= d + a - 1.0) & (QT < d + b))][:300]
                    z = [stat('plan', 1.0, rg, d, a, b) for d in ok]
                    pl = np.array([x.get('P_lo', np.nan) for x in z]); ob = np.array([x['obs'] for x in z])
                    row.update(calib_n=len(ok), calib_p=float(np.nanmean(pl <= row.get('P_lo', np.nan))) if 'P_lo' in row else np.nan,
                               quiet_frac_0=float(np.mean(ob == 0)), quiet_frac_le1=float(np.mean(ob <= 1)))
                rows.append(row)
                for var, A, kw in (('A0.5', 0.5, {}), ('A2', 2.0, {}), ('base<M7', 1.0, dict(base_end=QT[7])), ('allfam', 1.0, dict(sets=('creep', 'burst')))):
                    rows.append(dict(**base, variant=var, testable=testable, **stat('plan', A, rg, tq, a, b, **kw)))
                rows.append(dict(**base, variant='prosp', testable=testable, **stat('prosp', 0.0, rg, tq, a, b)))
                nw, ex = agestrat(rg, tq, a, b); rows.append(dict(**base, variant='agestrat', testable=testable, obs=nw, exp=ex, ratio=nw / ex if ex > 0 else np.nan))
        print('done', qn, flush=True)
    W = pd.DataFrame(rows); W.to_csv(f'{O}/windows_{FAM}.csv', index=False)
    # yearly mature rate (A = 1 yr, creep), per region
    yrows = []
    for rg in REGS:
        f, risk, e, _ = setup('plan', 1.0, rg, ('creep',))
        for y in range(2012, int(T1) + 1):
            m = (G >= y) & (G < y + 1) & GB; x = risk[:, m].sum() * DAY; n = int(((e.yr >= y) & (e.yr < y + 1) & ~e.aq).sum())
            yrows.append(dict(reg=rg, year=y, btw_share=float(m.sum() * DAY), fam_yr=x, n=n, per100=100 * n / x if x > 1 else np.nan))
    Y = pd.DataFrame(yrows); Y.to_csv(f'{O}/yearly_{FAM}.csv', index=False)
    pd.set_option('display.width', 250)
    show = ['quake', 'win', 'reg', 'testable', 'contaminated', 'eff_len', 'obs', 'exp', 'ratio', 'ratio_lo', 'ratio_hi', 'boot_lo', 'boot_hi', 'P_lo', 'P_hi',
            'calib_p', 'quiet_frac_0', 'slip_obs_cm', 'slip_exp_cm']
    P = W[W.variant == 'A1 (primary)']
    print(f'\n{FAM}: {ntest} quake x window x region tests (primary). PRIMARY (A = 1 yr, creep families, counts):')
    print(P[show].round(3).to_string(index=False))
    print('\nVARIANTS for the pre windows of 2024 M7.0 and 2021 M6.2:')
    v = W[W.quake.isin(['2024 M7.0', '2021-12 M6.2']) & W.win.isin(['pre6m', 'pre2y', 'pre30d'])]
    print(v[['quake', 'win', 'reg', 'variant', 'obs', 'exp', 'ratio', 'P_lo', 'P_hi']].round(3).to_string(index=False))
    sig = P[P.testable & ((P.P_lo < 0.05) | (P.P_hi < 0.05))]
    print(f'\nnominal P < 0.05 (either side) in {len(sig)} of {int(P.testable.sum())} testable primary tests:')
    print(sig[['quake', 'win', 'reg', 'obs', 'exp', 'ratio', 'P_lo', 'P_hi', 'calib_p']].round(4).to_string(index=False))
    print('\nyearly between-quake mature rate per 100 at-risk family-years:\n', Y.pivot(index='reg', columns='year', values='per100').round(0).to_string())
    fig(P, Y)


def fig(P, Y):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(16, 7))
    a = ax[0]; x = P[(P.reg == 'all') & P.testable].reset_index(drop=True); y = np.arange(len(x))
    r = x.ratio.replace(0, 0.02).clip(0.02, 200)
    lo = x.ratio_lo.clip(0.02, 200); hi = x.ratio_hi.replace(np.inf, 200).clip(0.02, 200)
    a.errorbar(r, y, xerr=[(r - lo).clip(lower=0), (hi - r).clip(lower=0)], fmt='o', color='k')
    a.set_xscale('log'); a.axvline(1, color='r', lw=0.6); a.set_yticks(y)
    a.set_yticklabels([f'{q} {w} (obs {o}, exp {e:.1f})' for q, w, o, e in zip(x.quake, x.win, x.obs, x.exp)], fontsize=7)
    a.set_xlabel('repeat-rate ratio window / between-quake baseline (95 %); 0 plotted at 0.02'); a.set_title(f'(a) all regions, {FAM}, A = 1 yr')
    a = ax[1]
    for rg in REGS:
        y_ = Y[Y.reg == rg]; a.plot(y_.year + 0.5, y_.per100, 'o-' if rg == 'all' else '.--', label=rg, lw=2 if rg == 'all' else 1)
    for q in QT: a.axvline(q, color='r', lw=0.5)
    a.set_xlabel('year'); a.set_ylabel('mature repeats per 100 at-risk family-years (between-quake time)'); a.legend(); a.set_title('(b) yearly rate')
    plt.tight_layout(); plt.savefig(f'{R}/figures/prequake_sym{"" if FAM == "fixed_90" else "_" + FAM}.png', dpi=120); plt.close(); print('figure written')


if __name__ == '__main__':
    main()
