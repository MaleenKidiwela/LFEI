"""Do the stations that slowed more at the 2024 M7.0 recover faster afterwards, with no shared events? (plan R9,
scratchpad plan_where_change_lives.md). Choices fixed in advance: cut 2025-06-01, >= 5 paths per station in both, recovery
span >= 0.25 yr.
Station step  = median over its paths of the path-median dvv of exclusive 2024 pairs whose post event is BEFORE the cut.
Station rate  = median over its paths of the path-median dvv/span of pairs spanning no quake that START at/after the cut.
r = Spearman rank correlation over stations with >= nmin paths in both. No event enters both numbers.
Tests: family-block bootstrap (resample families, 2000 draws); sensitivity table (cut 2025-03/06/09 x nmin 3/5 x span
0.25/0.5); random-date null test (same construction at quiet dates every 60 d + 5 December each year: step pairs pre-lag
<= 716 d, post event < tau + lag_cut, recovery pairs start >= tau + lag_cut, no quake spanned); gain-factor checks (2024
station step vs the 2021-12 / 2022-12 station steps from steps8_all and vs the seasonal amplitude of b(t); is rate = -k step
with zero intercept); instrument epochs 2022-12..2026 at the most-slowed stations.
Output data/sci/where_change/step_recovery_*.csv; prints a summary."""
import os, numpy as np, pandas as pd
R = '/home/seismic/LFE'; D = f'{R}/data/sci/repeater_coda_all'; O = f'{R}/data/sci/where_change'; os.makedirs(O, exist_ok=True)
C = pd.read_csv(f'{R}/data/sci/repeaters_2008_2026/clusters.csv'); TT = pd.to_datetime(C.Time).values
S = pd.read_parquet(f'{D}/station_fit.parquet')
S = S[(S.band == '2-4') & (S['var'] == 'c8') & (S.sep < 100) & np.isfinite(S.dvv)].copy()
S['fam'] = C.fixed_90.values[S.i]; S = S[(S.fam >= 0) & (C.fixed_90.values[S.j] == S.fam)].reset_index(drop=True)
QT = pd.to_datetime(['2010-01-10 00:27:39', '2014-03-10 05:18:13', '2015-01-28 21:08:54', '2019-06-23 03:53:03', '2020-03-09 02:59:09',
                     '2021-12-20 20:10:20', '2022-12-20 10:34:25', '2024-12-05 18:44:21']).values
DAY = np.timedelta64(1, 'D'); ti, tj = TT[S.i.values], TT[S.j.values]
H = np.stack([(tj > q).astype(int) - (ti > q).astype(int) for q in QT], 1); NSPAN = (H != 0).sum(1)
S['span'] = (tj - ti) / np.timedelta64(365, 'D')
Q24 = QT[7]; END = TT.max()
inv = []
for fn in ('cha_ncedc.txt', 'cha_iris.txt'):
    x = pd.read_csv(f'{R}/data/sci/repeater_stations/{fn}', sep='|', dtype=str); x.columns = [k.strip().lstrip('#').strip() for k in x.columns]; inv.append(x)
inv = pd.concat(inv); inv['sta'] = inv.Network.str.strip() + '.' + inv.Station.str.strip()
EPS = {k: np.unique(pd.to_datetime(v.str.strip().str[:19], errors='coerce').dropna().values)[1:] for k, v in inv.groupby('sta').StartTime}
S['epx'] = False
for s_, g in S.groupby('sta'):
    e = EPS.get(s_, np.array([], 'datetime64[ns]'))
    if len(e): S.loc[g.index, 'epx'] = ((e[None, :] > ti[g.index][:, None]) & (e[None, :] < tj[g.index][:, None])).any(1)

def station_vals(X, val):
    p = X.groupby(['fam', 'sta'])[val].median().reset_index()
    return p.groupby('sta')[val].agg(['median', 'size'])

def build(tau, lagcut, smin, quake=None):
    """returns (step rows, recovery rows) for a quake (index) or a random date tau"""
    c = tau + lagcut
    if quake is not None: ms = (H[:, quake] != 0) & (NSPAN == 1) & (tj < c) & ((tau - ti) / DAY <= 716)
    else: ms = (ti < tau) & (tj >= tau) & (tj < c) & (NSPAN == 0) & ((tau - ti) / DAY <= 716)
    nxt = QT[QT > tau].min() if (QT > tau).any() else END + DAY
    mr = (ti >= c) & (NSPAN == 0) & (S.span.values >= smin) & (tj < nxt)
    Xs = S[ms].assign(v=lambda x: x.dvv); Xr = S[mr].assign(v=lambda x: x.dvv / x.span); return Xs, Xr

def rcorr(Xs, Xr, nmin):
    a, b = station_vals(Xs, 'v'), station_vals(Xr, 'v'); m = a.join(b, lsuffix='_s', rsuffix='_r', how='inner')
    m = m[(m.size_s >= nmin) & (m.size_r >= nmin)]
    if len(m) < 6: return np.nan, len(m), m
    return m.median_s.rank().corr(m.median_r.rank()), len(m), m

def boot(Xs, Xr, nmin, nb=2000, seed=0):
    rng = np.random.default_rng(seed); fams = np.union1d(Xs.fam.unique(), Xr.fam.unique()); out = []
    gs, gr = Xs.groupby('fam').indices, Xr.groupby('fam').indices
    for _ in range(nb):
        pick = rng.choice(fams, len(fams)); parts_s, parts_r = [], []
        for k, f in enumerate(pick):     # each drawn copy becomes its own family (so a family drawn twice gives two paths per station)
            if f in gs: parts_s.append(Xs.iloc[gs[f]].assign(fam=k))
            if f in gr: parts_r.append(Xr.iloc[gr[f]].assign(fam=k))
        if not parts_s or not parts_r: continue
        out.append(rcorr(pd.concat(parts_s), pd.concat(parts_r), nmin)[0])
    return np.array(out)

if __name__ == '__main__':
    LC = np.datetime64('2025-06-01') - Q24   # main lag cut (178 d)
    Xs, Xr = build(Q24, LC, 0.25, quake=7); r, n, M = rcorr(Xs, Xr, 5); bt = boot(Xs, Xr, 5)
    print(f'MAIN (cut 2025-06-01, nmin 5, span >= 0.25 yr): r = {r:+.2f} over {n} stations; family-block bootstrap median '
          f'{np.nanmedian(bt):+.2f}, 95 % [{np.nanpercentile(bt, 2.5):+.2f}, {np.nanpercentile(bt, 97.5):+.2f}], frac >= 0: {np.mean(bt[np.isfinite(bt)] >= 0):.3f} '
          f'(NaN draws {np.mean(~np.isfinite(bt)):.3f})')
    rng = np.random.default_rng(1); pr = np.array([M.median_s.rank().corr(pd.Series(rng.permutation(M.median_r.values), index=M.index).rank()) for _ in range(20000)])
    loo = [M.drop(k).median_s.rank().corr(M.drop(k).median_r.rank()) for k in M.index]
    print(f'   station-permutation p (stations as units) {np.mean(pr <= r):.4f}; leave-one-station-out r {min(loo):+.2f}..{max(loo):+.2f}')
    print('   -> family-block interval includes 0: suggestive, not established' if np.nanpercentile(bt, 97.5) >= 0 else '   -> family-block interval excludes 0')
    # epoch check: drop rows whose pair spans a channel-epoch start at that station
    rr_, nn_, _ = rcorr(Xs[~Xs.epx], Xr[~Xr.epx], 5); print(f'   without epoch-spanning rows (step {Xs.epx.sum()}/{len(Xs)}, recovery {Xr.epx.sum()}/{len(Xr)} dropped): r = {rr_:+.2f} over {nn_} stations')
    for k in ('NC.KCPC', 'BK.HALS', 'BK.JEWT'):
        if k in M.index: print(f'   without {k}: r = {M.drop(k).median_s.rank().corr(M.drop(k).median_r.rank()):+.2f}')
    # replication at the 2021-12 and 2022-12 quakes (same construction, same lag cut)
    for qi in (5, 6):
        xs, xr = build(QT[qi], LC, 0.25, quake=qi); rq, nq, _ = rcorr(xs, xr, 5); rq3, nq3, _ = rcorr(xs, xr, 3)
        print(f'   replication at quake {qi} ({pd.Timestamp(QT[qi]).date()}): r = {rq:+.2f} ({nq} stations, nmin 5); {rq3:+.2f} ({nq3}, nmin 3)')
    print(f'   step rows {len(Xs)} ({Xs.fam.nunique()} fams), recovery rows {len(Xr)} ({Xr.fam.nunique()} fams); shared events: '
          f'{len(np.intersect1d(np.r_[Xs.i, Xs.j], np.r_[Xr.i, Xr.j]))}')
    M.to_csv(f'{O}/step_recovery_main_stations.csv')
    # gain factor: rate = a + k * step
    A = np.c_[np.ones(len(M)), M.median_s]; cf = np.linalg.lstsq(A, M.median_r, rcond=None)[0]
    print(f'   rate = {cf[0]:+.4f} {cf[1]:+.3f} x step  (%/yr vs %); if pure gain factor on a uniform change: intercept ~ 0')
    rows = []
    for cut in ('2025-03-01', '2025-06-01', '2025-09-01'):
        for nmin in (3, 5):
            for smin in (0.25, 0.5):
                xs, xr = build(Q24, np.datetime64(cut) - Q24, smin, quake=7); rr, nn, _ = rcorr(xs, xr, nmin)
                rows.append({'cut': cut, 'nmin': nmin, 'span_min': smin, 'r': rr, 'n_sta': nn})
    T = pd.DataFrame(rows); T.to_csv(f'{O}/step_recovery_sensitivity.csv', index=False); print('\nSENSITIVITY'); print(T.round(2).to_string(index=False))
    # random-date null test
    dates = list(pd.date_range('2008-07-01', '2025-12-01', freq='60D').values) + [np.datetime64(f'{y}-12-05T18:44', 'ns') for y in range(2008, 2024)]
    rows = []
    for d in dates:
        if np.min(np.abs((QT - d) / DAY)) <= 120: continue
        if (QT > d).any() and (QT[QT > d].min() - d) / DAY < 178 + 120: continue     # need room for recovery pairs before the next quake
        xs, xr = build(d, LC, 0.25); rr, nn, _ = rcorr(xs, xr, 5)
        rows.append({'date': pd.Timestamp(d), 'dec': pd.Timestamp(d).month == 12 and pd.Timestamp(d).day == 5, 'r': rr, 'n_sta': nn})
    N = pd.DataFrame(rows); N.to_csv(f'{O}/step_recovery_null.csv', index=False); v = N.dropna()
    print(f'\nRANDOM-DATE NULL: {len(N)} dates, {len(v)} with >= 6 stations; r median {v.r.median():+.2f}, 5th pct {v.r.quantile(0.05):+.2f}; '
          f'{(v.r <= r).sum()} as negative as the real {r:+.2f}; December dates: {v[v.dec].r.round(2).tolist()}')
    print('  usable dates by year:', v.date.dt.year.value_counts().sort_index().to_dict())
    # gain-factor checks against other quakes and seasonal amplitude
    st8 = pd.read_parquet(f'{D}/steps8_all_srw1_sep100.parquet')
    for q in ('2021-12 M6.2+5.7', '2022-12 M6.4+5.4', '2021-12 M6.2+5.7 + 2022-12 M6.4+5.4'):
        x = st8[(st8.quake == q) & np.isfinite(st8.step)].set_index('sta').step; m = M.join(x, how='inner')
        print(f'  2024 station step vs {q} station step: {len(m)} stations, rank corr {m.median_s.rank().corr(m.step.rank()) if len(m) >= 6 else np.nan:+.2f}')
    Z = np.load(f'{D}/steps8_bg_all_srw1_sep100.npz')  # own output, plain arrays
    nodes = Z['nodes'].astype('datetime64[ns]'); sel = (nodes >= np.datetime64('2009-01-01')) & (nodes < np.datetime64('2024-11-01'))
    tt = ((nodes[sel] - nodes[0]) / DAY / 365.25); Am = np.c_[np.ones(sel.sum()), tt, np.cos(2 * np.pi * tt), np.sin(2 * np.pi * tt)]
    sa = {k[5:].replace('_', '.', 1): np.hypot(*np.linalg.lstsq(Am, Z[k][sel], rcond=None)[0][2:]) for k in Z.files if k.startswith('all__')}
    m = M.join(pd.Series(sa, name='seas'), how='inner')
    print(f'  2024 station step vs seasonal amplitude of b(t): {len(m)} stations, rank corr {m.median_s.rank().corr(m.seas.rank()):+.2f}; '
          f'recovery rate vs seasonal amplitude {m.median_r.rank().corr(m.seas.rank()):+.2f}')
    # instrument epochs at the most-slowed stations
    worst = M.sort_values('median_s').index[:6]
    print('\nINSTRUMENT EPOCHS starting or ending 2022-12..2026-12 at the 6 most-slowed stations:')
    for s_ in worst:
        e = inv[inv.sta == s_]; e = e[e.StartTime.str[:7].between('2022-12', '2026-12') | e.EndTime.str[:7].between('2022-12', '2026-12')]
        print(f'  {s_} step {M.median_s[s_]:+.3f}: ' + ('; '.join(sorted(set(f"{c.strip()} {a[:10]}..{b[:10]}" for c, a, b in zip(e.Channel.fillna(""), e.StartTime.fillna(""), e.EndTime.fillna(""))))) or 'none'))
