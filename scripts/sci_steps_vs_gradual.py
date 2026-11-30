"""When did paths slow? Per station, all Cape-area families together (fixed_90 median within 40.15-40.45N, 124.75-124.05W),
pairs < 100 m, 2-4 Hz coda >= 8 s after S (var c8), no bias term.
Model:  d_ij = b(tj) - b(ti) + sum_q s_q [H(tj - tq) - H(ti - tq)]
  b   smooth background on monthly nodes, random walk sd SRW per sqrt(quarter) (gradual change)
  s_q free step at each big quake (sudden change)
Data sd sqrt(se^2 + (S0 * sfac(sep))^2), Huber IRLS. Errors: delete-20%-of-events jackknife (40 draws).
Random-date null test (network level, Fable review 2026-11-28): the SAME random date at all stations (> 120 d from any
real quake, 2010-2026), one extra step on top of the real-step model; network median over stations with >= 5 pairs
straddling it; 300 dates. A real quake step is reported only for stations with >= 5 EXCLUSIVE straddling pairs
(pairs spanning that quake and no other big quake). Usage: python steps.py [SRW multiplier]
Outputs: steps.parquet, steps_null.parquet, steps_network.png"""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from multiprocessing import Pool
R = '/home/seismic/LFE'; D = f'{R}/data/sci/repeater_coda_all'
S0 = 0.03
SRW = 0.008 * float(sys.argv[1]) if len(sys.argv) > 1 else 0.008     # smoothing multiplier as argv[1]
sfac = lambda sep: np.interp(sep, [0, 50, 75, 125], [1.0, 1.0, 1.8, 3.2])
QN = ['2010 M6.5', '2014 M6.8', '2019 M5.6', '2021 M6.2', '2022 M6.4', '2024 M7.0']
QT = pd.to_datetime(['2010-01-10 00:27', '2014-03-10 05:18', '2019-06-23 03:53', '2021-12-20 20:10', '2022-12-20 10:34', '2024-12-05 18:44']).values
nodes = pd.date_range('2008-01-01', '2027-01-01', freq='MS').values; K = len(nodes)
C = pd.read_csv(f'{R}/data/sci/repeaters_2008_2026/clusters.csv'); C['t'] = pd.to_datetime(C.Time)
fl = C[C.fixed_90 >= 0].groupby('fixed_90')[['Latitude', 'Longitude']].median()
cape = fl[fl.Latitude.between(40.15, 40.45) & fl.Longitude.between(-124.75, -124.05)].index
S = pd.read_parquet(f'{D}/station_fit.parquet'); S = S[(S.band == '2-4') & (S['var'] == 'c8') & (S.sep < 100) & np.isfinite(S.dvv)].copy()
S['fam'] = C.fixed_90.values[S.i]; S = S[S.fam.isin(cape) & (C.fixed_90.values[S.j] == S.fam)]
TT = C.t.values

def interp_row(t):
    x = (t - nodes[0]) / np.timedelta64(1, 'D'); xn = (nodes - nodes[0]) / np.timedelta64(1, 'D')
    k = np.clip(np.searchsorted(xn, x) - 1, 0, K - 2); w = (x - xn[k]) / (xn[k + 1] - xn[k]); return k, w

def fit(i, j, d, se, sp, qt, it=5):
    n = len(d); A = np.zeros((n, K + len(qt))); r = np.arange(n)
    ki, wi = interp_row(TT[i]); kj, wj = interp_row(TT[j])
    np.add.at(A, (r, kj), 1 - wj); np.add.at(A, (r, kj + 1), wj); np.add.at(A, (r, ki), -(1 - wi)); np.add.at(A, (r, ki + 1), -wi)
    for q, tq in enumerate(qt): A[:, K + q] = (TT[j] > tq).astype(float) - (TT[i] > tq).astype(float)
    Dm = np.zeros((K - 1, K + len(qt))); Dm[np.arange(K - 1), np.arange(K - 1)] = -1; Dm[np.arange(K - 1), np.arange(1, K)] = 1
    Dm /= SRW * np.sqrt(1 / 3)                                          # monthly nodes: sd per node = SRW * sqrt(1/3 quarter)
    g = np.zeros((1, K + len(qt))); g[0, :K] = 100 / K
    sig = np.sqrt(se ** 2 + (S0 * sfac(sp)) ** 2); hub = np.ones(n)
    for _ in range(it):
        W = hub / sig
        m = np.linalg.lstsq(np.vstack([A * W[:, None], Dm, g]), np.concatenate([d * W, np.zeros(K - 1), [0]]), rcond=None)[0]
        res = np.abs(d - A @ m) / sig; hub = np.where(res < 1.5, 1, np.sqrt(1.5 / res))
    return m

def station(s):
    g = S[S.sta == s]; rng = np.random.default_rng(0)
    i, j, d, se, sp = g.i.to_numpy(), g.j.to_numpy(), g.dvv.to_numpy(), g.dvv_se.to_numpy(), g.sep.to_numpy()
    ev = np.unique(np.r_[i, j])
    S_ = np.array([(TT[i] < tq) & (TT[j] > tq) for tq in QT])                 # straddle matrix (quake x pair)
    nstr = S_.sum(1); nexc = (S_ & (S_.sum(0) == 1)[None]).sum(1)          # exclusive = spans this quake only
    m = fit(i, j, d, se, sp, QT); steps = m[K:]
    n = len(ev); dd = max(1, int(0.2 * n)); B = []
    for _ in range(40):
        drop = rng.choice(ev, dd, replace=False); kk = ~(np.isin(i, drop) | np.isin(j, drop))
        B.append(fit(i[kk], j[kk], d[kk], se[kk], sp[kk], QT)[K:])
    sd = np.sqrt((n - dd) / dd * np.mean((np.array(B) - np.mean(B, 0)) ** 2, 0))
    out = [dict(sta=s, quake=q, step=steps[k], sd=sd[k], n_straddle=int(nstr[k]), n_excl=int(nexc[k]), npair=len(d), nev=n)
           for k, q in enumerate(QN)]
    return out, (s, m[:K], TT[ev].min(), TT[ev].max())

def null_date(tr):
    v = []
    for s in STS:
        g = S[S.sta == s]; i, j = g.i.to_numpy(), g.j.to_numpy()
        if ((TT[i] < tr) & (TT[j] > tr)).sum() < 5: continue
        v.append(fit(i, j, g.dvv.to_numpy(), g.dvv_se.to_numpy(), g.sep.to_numpy(), np.r_[QT, tr])[-1])
    return dict(t=tr, n=len(v), median=np.median(v) if len(v) >= 5 else np.nan)

cnt = S.groupby('sta').size(); STS = list(cnt[cnt >= 80].index)
if __name__ == '__main__':
    tag = f'srw{SRW / 0.008:g}'
    with Pool(12) as p: R_ = p.map(station, STS)
    T = pd.DataFrame([x for o, _ in R_ for x in o]); T['srw_mult'] = SRW / 0.008
    rng = np.random.default_rng(7); lo, hi = np.datetime64('2010-01-01'), np.datetime64('2026-06-01'); dates = []
    while len(dates) < 300:
        tr = lo + np.timedelta64(int(rng.uniform(0, (hi - lo) / np.timedelta64(1, 'D'))), 'D')
        if (np.abs((QT - tr) / np.timedelta64(1, 'D')) < 120).any(): continue
        dates.append(tr)
    with Pool(12) as p: N = pd.DataFrame(p.map(null_date, dates))
    N = N.dropna()
    T.to_parquet(f'{D}/steps_{tag}.parquet'); N.to_parquet(f'{D}/steps_netnull_{tag}.parquet')
    np.savez(f'{D}/steps_bg_{tag}.npz', nodes=nodes, **{k.replace('.', '_'): v for _, (k, v, a, b) in R_},
             **{'span_' + k.replace('.', '_'): np.array([a, b]) for _, (k, v, a, b) in R_})
    nm = N['median'].values; nsd = nm.std()
    print(f'[{tag}] stations {len(STS)}; network random-date null: {len(nm)} dates, mean {nm.mean():+.4f}, sd {nsd:.4f}, 95% {np.quantile(nm, 0.025):+.4f} .. {np.quantile(nm, 0.975):+.4f}')
    for q in QN:
        x = T[(T.quake == q) & (T.n_excl >= 5)]
        if len(x) < 3: print(f'  {q}: only {len(x)} stations with >= 5 exclusive pairs'); continue
        md = x.step.median(); frac = (nm <= md).mean() if md < 0 else (nm >= md).mean()
        print(f'  {q}: {len(x):2d} stations, median step {md:+.4f}; slower at {(x.step < 0).mean():.0%}; |step|>2sd {(np.abs(x.step) > 2 * x.sd).sum()} (slower {(x.step < -2 * x.sd).sum()}); '
              f'{(md - nm.mean()) / nsd:+.1f} sd of null; fraction of random dates as extreme: {frac:.3f}')
