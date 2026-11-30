"""Why do land repeater families decorrelate with time? Source offset vs medium change, from coda decorrelation of repeat pairs.
Plan: scratchpad plan_coda_decorrelation.md (revised after Fable plan review 2026-11-29). Repeaters only, NO ambient noise.

Data (no new waveform processing):
  data/sci/repeater_coda_all/windows.parquet  per window (i, j, sta, comp, band 2-4 / 1-2 Hz, tl = lapse after S, cc = max over +-0.1 s
                                               lag, snr = window rms / pre-P noise rms, min of the two events)
  data/sci/repeater_coda_all/pairs_selected.parquet  4138 within-family pairs, direct-wave source offset (dx, dy, dz, sep < 300 m, n delays)
  data/sci/repeaters_2008_2026/clusters.csv   family (fixed_90 of event i), locations, magnitudes
Cleaning: |cc| <= 1, snr <= 1e4; amplitude jumps (snr > 2 x the median of the 3 previous windows of that pair/station/
  component/band, tl > 3 s) dropped with the next 2 windows (aftershock/other-event contamination); surface (non PB.B) stations dropped for
  pairs with an event 2022-12-20 .. 2023-12-31 (Ferndale station-side decorrelation, NOTES 2026-11-2x).
Per pair x station x band: plateau D = 1 - median cc over windows tl 16-40 s with snr >= SNRMIN (5 primary; 10 check), >= 3 windows;
  components pooled (median). Noise: s = 1 - 1/snr^2 (snr = sqrt((S+N)/N)); bracket R/s ('both', over-corrects) and R/sqrt(s) ('one').
  Direct window D (tl -1.5..1.5 s) reported as a bound on source-time-function differences.
Classes: region land / off / coast (both events on one side of COAST); gap short < 30 d, long > 365 d (mid not used in the contrasts).
Tests
  T0 matched-separation table (all pairs): median plateau D by region x gap x sep bin (0-25, 25-50, 50-100, 100-150, 150-200, 200-300 m).
  T1 within family x station: D = c_{fam,sta} + k (sep/100 m)^2 + g * long (+ h |dM| in T1m), fit after demeaning within each
     family-station group that has >= 1 short and >= 1 long pair; g = extra decorrelation of long-gap pairs at the same separation,
     same family, same station (g > 0 -> medium change). Family bootstrap (1000) for 95 % ranges. By region, borehole/surface,
     SNR variant, noise-correction variant.
  T2 non-circular separation: same design with D(1-2 Hz) of the same pair-station as the separation covariate instead of the
     direct-wave sep (D_2-4 = c + k' D_1-2 + g' long).
  T3 triplet closure of direct-wave offset vectors (all a < b < c triplets in a family with all three pairs): |v_ab + v_bc - v_ac|;
     by gap class of the a-c pair -> separation noise; expected inflation of sep for long pairs.
  Theory: Snieder & Vrijlandt (2005) double couple, offset in the fault plane: 1 - R = <w^2> sigma_tau^2 / 2,
     delta^2 = 7 (2/a^6 + 3/b^6) / (6/a^8 + 7/b^8) sigma_tau^2 -> k_pred = <w^2> (0.1 km)^2 / (2 * 7 (2/a^6+3/b^6)/(6/a^8+7/b^8)) per (100 m)^2,
     a = 6.0, b = 3.5 km/s, <w^2> from the band (power-weighted, flat spectrum assumption: f_rms of the band).
Outputs data/sci/coda_decorr/{station_pairs.parquet, t0_matched.csv, t1_within.csv, t3_closure.csv, summary.json}; figures/coda_decorr.png
Usage: python -I scripts/sci_coda_decorr.py [--snrmin 5]
"""
import os, sys, json, argparse, warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np, pandas as pd, pyarrow.parquet as pq

R = '/home/seismic/LFE'; O = f'{R}/data/sci/coda_decorr'; os.makedirs(O, exist_ok=True)
COAST = np.array([(39.6, -123.79), (40.02, -124.07), (40.13, -124.20), (40.25, -124.35), (40.44, -124.41), (40.52, -124.39),
                  (40.64, -124.31), (40.77, -124.24), (41.06, -124.15), (41.29, -124.07)])   # as scripts/sci_repeat_timing.py
SEPB = [0, 25, 50, 100, 150, 200, 300]
FERN0, FERN1 = pd.Timestamp('2022-12-20'), pd.Timestamp('2023-12-31')
LAPSE = [(3, 8), (8, 16), (16, 24), (24, 40)]
LEAVE = ['PB.B046', 'PB.B045', 'NC.KMR']                              # stations carrying most of the offshore g (Fable code review)


def onshore(lat, lon): return np.asarray(lon) > np.interp(lat, COAST[:, 0], COAST[:, 1])


def k_pred(f1, f2, a=6.0, b=3.5):
    frms2 = (f2 ** 3 - f1 ** 3) / (3 * (f2 - f1))                     # <f^2> of a flat band
    w2 = (2 * np.pi) ** 2 * frms2
    fac = 7 * (2 / a ** 6 + 3 / b ** 6) / (6 / a ** 8 + 7 / b ** 8)  # delta^2 = fac * sigma_tau^2 (km^2 / s^2 units)
    return w2 * 0.1 ** 2 / (2 * fac)                                 # D per (100 m)^2


def load_pairs():
    P = pd.read_parquet(f'{R}/data/sci/repeater_coda_all/pairs_selected.parquet')
    C = pd.read_csv(f'{R}/data/sci/repeaters_2008_2026/clusters.csv')
    la, lo, M = C.Latitude.values, C.Longitude.values, C.Magnitude.values
    oi, oj = onshore(la[P.i], lo[P.i]), onshore(la[P.j], lo[P.j])
    P['reg'] = np.select([oi & oj, ~oi & ~oj], ['land', 'off'], 'coast')
    f90, f95 = C.fixed_90.values[P.i], C.fixed_95.values[P.i]
    P['fam'] = np.where(f90 >= 0, f90, np.where(f95 >= 0, 100000 + f95, -1))         # fixed_95-only pairs get their own ids
    P = P[P.fam >= 0].copy(); P['dM'] = np.abs(M[P.i] - M[P.j])
    P['gap'] = np.select([P.dt_d < 30, P.dt_d > 365], ['short', 'long'], 'mid')
    ti, tj = pd.to_datetime(P.ti), pd.to_datetime(P.tj)
    P['fern'] = ((ti >= FERN0) & (ti <= FERN1)) | ((tj >= FERN0) & (tj <= FERN1))
    P['pre24'] = tj < pd.Timestamp('2024-12-05')                                  # both events before the M7.0 (epoch control)
    return P


def load_windows(P):
    cols = ['i', 'j', 'sta', 'comp', 'band', 'tl', 'cc', 'snr']
    W = pq.read_table(f'{R}/data/sci/repeater_coda_all/windows.parquet', columns=cols).to_pandas()
    n0 = len(W)
    W = W[(W.cc.abs() <= 1) & (W.snr <= 1e4) & np.isfinite(W.snr)]
    W = W.merge(P[['i', 'j', 'fern']], on=['i', 'j'], how='inner')
    W['bh'] = W.sta.str.startswith('PB.B')
    W = W[~(W.fern & ~W.bh)]
    W = W.sort_values(['i', 'j', 'sta', 'comp', 'band', 'tl'])
    keys = [W.i, W.j, W.sta, W.comp, W.band]
    gs = W.groupby(keys, sort=False).snr
    sh = np.c_[gs.shift(1).values, gs.shift(2).values, gs.shift(3).values]           # 3 previous windows (vectorised)
    prev3 = np.where(np.isfinite(sh).sum(1) >= 2, np.nanmedian(np.where(np.isfinite(sh), sh, np.nan), axis=1), np.nan)
    rise = pd.Series((W.tl.values > 3) & (W.snr.values > 2.0 * prev3), index=W.index)   # amplitude jumps x2 above the recent coda level
    gr = rise.groupby(keys, sort=False)
    bad = rise | gr.shift(1, fill_value=False) | gr.shift(2, fill_value=False)          # the jump + next 2 windows
    print(f'windows {n0} -> clean {len(W)} -> after amplitude-rise cut {int((~bad).sum())}', flush=True)
    return W[~bad].drop(columns='fern')


def station_pairs(W, snrmin):
    s = 1 - 1 / np.maximum(W.snr.values, 1.0001) ** 2
    W = W.assign(cc1=np.clip(W.cc / np.sqrt(s), -1, 1), cc2=np.clip(W.cc / s, -1, 1))
    pl = W[(W.tl >= 16) & (W.tl <= 40) & (W.snr >= snrmin)]
    a = pl.groupby(['i', 'j', 'sta', 'comp', 'band']).agg(cc=('cc', 'median'), cc1=('cc1', 'median'), cc2=('cc2', 'median'), nw=('cc', 'size'))
    a = a[a.nw >= 3].groupby(['i', 'j', 'sta', 'band']).median()
    d = W[(W.tl >= -1.5) & (W.tl <= 1.5) & (W.snr >= snrmin)].groupby(['i', 'j', 'sta', 'band']).cc.median().rename('cc_dir')
    S = a.join(d, how='left')
    for k, (l0, l1) in enumerate(LAPSE):
        x = W[(W.tl >= l0) & (W.tl < l1) & (W.snr >= snrmin)].groupby(['i', 'j', 'sta', 'comp', 'band']).cc.median()
        S = S.join(x.groupby(['i', 'j', 'sta', 'band']).median().rename(f'cc_l{k}'), how='left')
        S[f'D_l{k}'] = 1 - S[f'cc_l{k}']
    S = S.reset_index()
    for c, n in (('cc', 'D'), ('cc1', 'D_one'), ('cc2', 'D_both'), ('cc_dir', 'D_dir')): S[n] = 1 - S[c]
    S['Dclip'] = S.D.clip(upper=0.3); S['logD'] = np.log(S.D.clip(lower=1e-3))           # robust variants
    S['bh'] = S.sta.str.startswith('PB.B')
    return S


def within_fit(X, ycol, xcols, rng, nboot=1000):
    """demean within (fam, sta) groups that have >= 1 short and >= 1 long pair; OLS; family bootstrap."""
    X = X[X.gap.isin(['short', 'long']) & X[ycol].notna() & X[xcols].notna().all(axis=1)].copy(); X['long'] = (X.gap == 'long').astype(float)
    g = X.groupby(['fam', 'sta']).long.agg(['min', 'max']); keep = g[(g['min'] == 0) & (g['max'] == 1)].index
    X = X.set_index(['fam', 'sta']).loc[lambda d: d.index.isin(keep)].reset_index()
    if len(X) < 20: return None
    cols = [ycol] + xcols + ['long']
    Z = X[cols] - X.groupby(['fam', 'sta'])[cols].transform('mean')

    def ols(Zs):
        A = Zs[xcols + ['long']].values; b = np.linalg.lstsq(A, Zs[ycol].values, rcond=None)[0]; return b
    b = ols(Z); fams = X.fam.unique(); idx = {f: np.flatnonzero(X.fam.values == f) for f in fams}; bs = []
    for _ in range(nboot):
        pick = rng.choice(fams, len(fams)); ii = np.concatenate([idx[f] for f in pick]); bs.append(ols(Z.iloc[ii]))
    bs = np.array(bs); lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    out = dict(n_rows=len(X), n_fam=len(fams), n_groups=len(keep), n_long=int(X.long.sum()), n_short=int((X.long == 0).sum()),
               med_sep_short=float(X[X.long == 0].sep.median()), med_sep_long=float(X[X.long == 1].sep.median()))
    for k, c in enumerate(xcols + ['long']):
        out[f'{c}'] = b[k]; out[f'{c}_lo'] = lo[k]; out[f'{c}_hi'] = hi[k]
    out['D_short_mean'] = float(X[X.long == 0][ycol].mean())
    gm = X.groupby(['fam', 'sta', 'long'])[ycol].median().unstack('long').dropna()
    out['grp_median_diff'] = float((gm[1.0] - gm[0.0]).median()) if len(gm) else np.nan   # robust: median over groups of (median long - median short)
    return out


def closure(P):
    rows = []
    for f, g in P.groupby('fam'):
        if len(g) < 3: continue
        v = {(a, b): np.array([x, y, z]) for a, b, x, y, z in zip(g.i, g.j, g.dx_m, g.dy_m, g.dz_m)}
        gp = {(a, b): (gg, s, dt, rr) for a, b, gg, s, dt, rr in zip(g.i, g.j, g.gap, g.sep, g.dt_d, g.reg)}
        ev = sorted(set(g.i) | set(g.j))
        for ia, a in enumerate(ev):
            for ib in range(ia + 1, len(ev)):
                b = ev[ib]
                if (a, b) not in v: continue
                for c in ev[ib + 1:]:
                    if (b, c) in v and (a, c) in v:
                        e = np.linalg.norm(v[(a, b)] + v[(b, c)] - v[(a, c)])
                        rows.append(dict(fam=f, reg=gp[(a, c)][3], gap_ac=gp[(a, c)][0], dt_ac=gp[(a, c)][2], sep_ac=gp[(a, c)][1], err=e))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--snrmin', type=float, default=5.0); a = ap.parse_args()
    rng = np.random.default_rng(3); P = load_pairs()
    print(pd.crosstab(P.reg, P.gap).to_string(), flush=True)
    W = load_windows(P)
    res = {'k_pred_2-4': k_pred(2, 4), 'k_pred_1-2': k_pred(1, 2)}
    T1rows = []
    for snrmin in sorted({a.snrmin, 10.0}):
        S = station_pairs(W, snrmin).merge(P[['i', 'j', 'reg', 'gap', 'sep', 'fam', 'dM', 'dt_d', 'n', 'nq', 'pre24']], on=['i', 'j'])
        S['sep2'] = (S.sep / 100) ** 2
        if snrmin == a.snrmin:
            S.to_parquet(f'{O}/station_pairs.parquet')
            # T0 matched-separation table
            pp = S.groupby(['i', 'j', 'band', 'reg', 'gap']).agg(D=('D', 'median'), sep=('sep', 'first')).reset_index()
            pp['sb'] = pd.cut(pp.sep, SEPB)
            T0 = pp[pp.gap != 'mid'].groupby(['band', 'reg', 'sb', 'gap'], observed=True).D.agg(['median', 'size']).unstack('gap')
            T0.to_csv(f'{O}/t0_matched.csv'); print('\nT0 plateau D (median over pairs) by separation, gap:\n', T0.round(3).to_string(), flush=True)
            # theory vs data: k from land + offshore short-gap pairs (attenuated by separation noise -> lower bound)
            for b in ('2-4', '1-2'):
                x = pp[(pp.band == b) & (pp.gap == 'short') & pp.reg.isin(['land', 'off'])]; A = np.c_[np.ones(len(x)), (x.sep / 100) ** 2]; m = np.linalg.lstsq(A, x.D, rcond=None)[0]
                res[f'k_obs_{b}'] = float(m[1]); res[f'floor_{b}'] = float(m[0])
        # T1 / T1m / T2
        for reg in ('land', 'off'):
            for b in ('2-4', '1-2'):
                for sub, m in (('all', np.ones(len(S), bool)), ('borehole', S.bh.values), ('surface', ~S.bh.values)):
                    X = S[(S.reg == reg) & (S.band == b) & m]
                    ys = ('D', 'Dclip', 'logD', 'D_one', 'D_both', 'D_dir') + tuple(f'D_l{k}' for k in range(len(LAPSE))) if sub == 'all' else ('D', 'Dclip')
                    for ycol in ys:
                        r = within_fit(X, ycol, ['sep2'], rng, nboot=1000 if ycol in ('D', 'Dclip', 'D_dir') else 300)
                        if r: T1rows.append(dict(test='T1', snrmin=snrmin, reg=reg, band=b, sub=sub, y=ycol, **r))
                    if sub == 'all':
                        r = within_fit(X, 'D', ['sep2', 'dM'], rng, nboot=300)
                        if r: T1rows.append(dict(test='T1m', snrmin=snrmin, reg=reg, band=b, sub=sub, y='D', **r))
                if snrmin == a.snrmin:
                    X = S[(S.reg == reg) & (S.band == b)]
                    for sub, m in (('leave_B046_B045_KMR', ~X.sta.isin(LEAVE)), ('epoch_nq0_pre24', (X.gap != 'long') | (X.nq == 0)),
                                   ('epoch_pre24', X.pre24), ('leave+pre24', ~X.sta.isin(LEAVE) & X.pre24)):
                        for ycol in ('D', 'Dclip', 'D_dir'):
                            Xs = X[m]
                            if sub in ('epoch_nq0_pre24',): Xs = Xs[Xs.pre24 | (Xs.gap == 'long')]
                            r = within_fit(Xs, ycol, ['sep2'], rng, nboot=300)
                            if r: T1rows.append(dict(test='T1', snrmin=snrmin, reg=reg, band=b, sub=sub, y=ycol, **r))
                    for sta, Xs in X.groupby('sta'):                                    # per-station g
                        r = within_fit(Xs, 'Dclip', ['sep2'], rng, nboot=200)
                        if r and r['n_short'] >= 5: T1rows.append(dict(test='T1sta', snrmin=snrmin, reg=reg, band=b, sub=sta, y='Dclip', **r))
            # T2: D(2-4) vs D(1-2) at the same pair-station
            Y = S[(S.reg == reg)].pivot_table(index=['i', 'j', 'sta', 'fam', 'gap', 'sep'], columns='band', values='D').dropna().reset_index()
            Y = Y.rename(columns={'2-4': 'D24', '1-2': 'D12'})
            r = within_fit(Y, 'D24', ['D12'], rng)
            if r: T1rows.append(dict(test='T2', snrmin=snrmin, reg=reg, band='2-4|1-2', sub='conservative (D12 also carries g)', y='D24', **r))
    T1 = pd.DataFrame(T1rows); T1.to_csv(f'{O}/t1_within.csv', index=False)
    pd.set_option('display.width', 250)
    show = ['test', 'snrmin', 'reg', 'band', 'sub', 'y', 'n_fam', 'n_groups', 'n_short', 'n_long', 'med_sep_short', 'med_sep_long',
            'D_short_mean', 'long', 'long_lo', 'long_hi', 'grp_median_diff', 'sep2', 'D12']
    print('\nT1/T2 within family x station: g = long-gap excess D at the same separation (95 % family bootstrap)\n',
          T1[T1.test != 'T1sta'][[c for c in show if c in T1]].round(4).to_string(index=False), flush=True)
    print('\nper-station g (Dclip, 2-4 Hz, primary SNR):\n', T1[(T1.test == 'T1sta') & (T1.band == '2-4')][['reg', 'sub', 'n_fam', 'n_short', 'n_long', 'long', 'long_lo', 'long_hi']].round(3).to_string(index=False), flush=True)
    # T3 closure
    T3 = closure(P); T3.to_csv(f'{O}/t3_closure.csv', index=False)
    t3 = T3[T3.reg != 'coast'].groupby(['reg', 'gap_ac']).agg(n=('err', 'size'), err_med=('err', 'median'), sep_med=('sep_ac', 'median'))
    print('\nT3 triplet closure |v_ab + v_bc - v_ac| (m):\n', t3.round(1).to_string(), flush=True)
    res['closure'] = t3.reset_index().to_dict('records')
    json.dump(res, open(f'{O}/summary.json', 'w'), indent=1, default=float); print(json.dumps({k: v for k, v in res.items() if k != 'closure'}, default=float))
    fig(pd.read_parquet(f'{O}/station_pairs.parquet'), T1[T1.snrmin == a.snrmin], T3, res)


def fig(S, T1, T3, res):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    pp = S.groupby(['i', 'j', 'band', 'reg', 'gap']).agg(D=('D', 'median'), sep=('sep', 'first')).reset_index()
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    a = ax[0, 0]; xc = np.array([(l + h) / 2 for l, h in zip(SEPB[:-1], SEPB[1:])])
    for k, (reg, gap) in enumerate([('land', 'short'), ('land', 'long'), ('off', 'short'), ('off', 'long')]):
        x = pp[(pp.band == '2-4') & (pp.reg == reg) & (pp.gap == gap)]
        md = x.groupby(pd.cut(x.sep, SEPB), observed=False).D.median().values
        a.plot(xc + 2 * k, md, 'o-' if gap == 'long' else 's--', color='C0' if reg == 'land' else 'C1', label=f'{reg} {gap}')
    s = np.linspace(0, 300, 50); a.plot(s, res['floor_2-4'] + res['k_pred_2-4'] * (s / 100) ** 2, 'k:', label='floor + SV2005 offset')
    a.set_xlabel('direct-wave source separation (m)'); a.set_ylabel('coda decorrelation 1 - CC (2-4 Hz, 16-40 s)'); a.legend(fontsize=8)
    a.set_title('(a) decorrelation vs separation')
    a = ax[0, 1]; t = T1[(T1.test == 'T1') & (T1.band == '2-4') & T1.y.isin(['Dclip', 'D_dir']) & T1['sub'].isin(['all', 'leave+pre24'])].reset_index(drop=True)
    y = np.arange(len(t)); col = np.where(t.reg == 'land', 'C0', 'C1')
    for k_ in range(len(t)): a.errorbar(t['long'][k_], y[k_], xerr=[[t['long'][k_] - t.long_lo[k_]], [t.long_hi[k_] - t['long'][k_]]], fmt='o' if t.y[k_] == 'Dclip' else 's', color=col[k_])
    a.set_yticks(y); a.set_yticklabels([f'{r.reg} {r.y} {r.sub}' for r in t.itertuples()], fontsize=7)
    a.axvline(0, color='k'); a.set_xlabel('long-gap excess decorrelation g (same family, station, separation)'); a.set_title('(b) long-gap excess g, 2-4 Hz (o coda clipped, s direct window)')
    a = ax[1, 0]
    for k, reg in enumerate(('land', 'off')):
        x = T3[T3.reg == reg]
        for gp, ls in (('short', '--'), ('long', '-')):
            v = np.sort(x[x.gap_ac == gp].err.values)
            if len(v): a.plot(v, np.linspace(0, 1, len(v)), ls, color=f'C{k}', label=f'{reg} a-c {gp} (n={len(v)})')
    a.set_xscale('log'); a.set_xlabel('triplet closure error (m)'); a.set_ylabel('CDF'); a.legend(fontsize=8); a.set_title('(c) direct-wave offset closure')
    a = ax[1, 1]
    Y = S.pivot_table(index=['i', 'j', 'sta', 'reg', 'gap'], columns='band', values='D').dropna().reset_index()
    for reg, c in (('land', 'C0'), ('off', 'C1')):
        x = Y[(Y.reg == reg) & (Y.gap != 'mid')]
        a.scatter(x['1-2'], x['2-4'], s=2, alpha=0.2, color=c, label=reg)
    a.plot([0, 0.5], [0, 2.0], 'k:', label='offset ~ f^2 (x4)'); a.plot([0, 0.5], [0, 0.5], 'k-', lw=0.5)
    a.set_xlim(0, 0.5); a.set_ylim(0, 0.8); a.set_xlabel('D 1-2 Hz'); a.set_ylabel('D 2-4 Hz'); a.legend(fontsize=8); a.set_title('(d) band comparison (same pair, station)')
    plt.tight_layout(); plt.savefig(f'{R}/figures/coda_decorr.png', dpi=120); plt.close(); print('figure written')


if __name__ == '__main__':
    main()
