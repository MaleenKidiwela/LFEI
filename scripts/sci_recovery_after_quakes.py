"""Recovery after the big quakes, Cape-area families, pairs < 100 m, 2-4 Hz coda >= 8 s (c8).
(a) model-free: pairs spanning ONLY quake q (first event before, second after), dv/v vs time of the second event after q.
    If velocity drops at q and then heals, these pairs start negative and climb back toward 0 with time.
(b) model: d_ij = b(tj) - b(ti) + sum_q A_q [g_q(tj) - g_q(ti)],   g_q(t) = 0 before tq,
    after tq the relaxation function (Snieder et al. 2017): g = [E1(dt/tmax) - E1(dt/tmin)] / ln(tmax/tmin)
    (= -1 just after the quake, i.e. a drop of A_q, healing ~ log t between tmin and tmax, gone after tmax; tmin = 1 d)
    A_q per station (drop size, + = slower), tmax per quake from a grid search on total misfit: tmax_2024, tmax_2022, and one
    common tmax for 2010/2014/2019/2021. b = random-walk background (smoothing x SRWM).
    Event jackknife (delete 20 %, 10 draws) of the network best tmax and median drop.
Usage: python recovery.py [SRW multiplier]"""
import os, sys, itertools, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from multiprocessing import Pool
from scipy.special import exp1
R = '/home/seismic/LFE'; D = f'{R}/data/sci/repeater_coda_all'
SRWM = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0; SRW = 0.008 * SRWM; S0 = 0.03
sfac = lambda sep: np.interp(sep, [0, 50, 75, 125], [1.0, 1.0, 1.8, 3.2])
QN = ['2010 M6.5', '2014 M6.8', '2019 M5.6', '2021 M6.2', '2022 M6.4', '2024 M7.0']
QT = pd.to_datetime(['2010-01-10 00:27', '2014-03-10 05:18', '2019-06-23 03:53', '2021-12-20 20:10', '2022-12-20 10:34', '2024-12-05 18:44']).values
TMIN = 1.0                                                                    # days
TGRID = [30, 100, 300, 1000, 3000, 1e6]                                # tmax, days (1e6 ~ permanent step)
nodes = pd.date_range('2008-01-01', '2027-01-01', freq='MS').values; K = len(nodes)
C = pd.read_csv(f'{R}/data/sci/repeaters_2008_2026/clusters.csv'); C['t'] = pd.to_datetime(C.Time); TT = C.t.values
fl = C[C.fixed_90 >= 0].groupby('fixed_90')[['Latitude', 'Longitude']].median()
cape = fl[fl.Latitude.between(40.15, 40.45) & fl.Longitude.between(-124.75, -124.05)].index
S = pd.read_parquet(f'{D}/station_fit.parquet'); S = S[(S.band == '2-4') & (S['var'] == 'c8') & (S.sep < 100) & np.isfinite(S.dvv)].copy()
S['fam'] = C.fixed_90.values[S.i]; S = S[S.fam.isin(cape) & (C.fixed_90.values[S.j] == S.fam)]
cnt = S.groupby('sta').size(); STS = list(cnt[cnt >= 80].index)

def _r(x, tmax):
    # Snieder: R(t) = int_{tmin}^{tmax} exp(-t/tau)/tau dtau / ln(tmax/tmin) = [E1(t/tmax) - E1(t/tmin)] / ln(tmax/tmin)
    # R(0+) = 1, R(t >> tmax) = 0; velocity change = -A * R
    return -(exp1(x / tmax) - exp1(x / TMIN)) / np.log(tmax / TMIN)

def gfun(t, tq, tmax):
    dt = (t - tq) / np.timedelta64(1, 'D'); out = np.zeros(len(t)); a = dt > 0
    out[a] = -1.0 if tmax >= 1e5 else _r(dt[a], tmax)
    return out

def interp_row(t):
    x = (t - nodes[0]) / np.timedelta64(1, 'D'); xn = (nodes - nodes[0]) / np.timedelta64(1, 'D')
    k = np.clip(np.searchsorted(xn, x) - 1, 0, K - 2); w = (x - xn[k]) / (xn[k + 1] - xn[k]); return k, w

def fit(i, j, d, se, sp, tm, it=5):
    """tm: tmax per quake (6). Returns model (b nodes, A per quake), weighted misfit (data rows only)."""
    n = len(d); A = np.zeros((n, K + 6)); r = np.arange(n)
    ki, wi = interp_row(TT[i]); kj, wj = interp_row(TT[j])
    np.add.at(A, (r, kj), 1 - wj); np.add.at(A, (r, kj + 1), wj); np.add.at(A, (r, ki), -(1 - wi)); np.add.at(A, (r, ki + 1), -wi)
    for q in range(6): A[:, K + q] = gfun(TT[j], QT[q], tm[q]) - gfun(TT[i], QT[q], tm[q])
    Dm = np.zeros((K - 1, K + 6)); Dm[np.arange(K - 1), np.arange(K - 1)] = -1; Dm[np.arange(K - 1), np.arange(1, K)] = 1
    Dm /= SRW * np.sqrt(1 / 3)
    gg = np.zeros((1, K + 6)); gg[0, :K] = 100 / K
    sig = np.sqrt(se ** 2 + (S0 * sfac(sp)) ** 2); hub = np.ones(n)
    for _ in range(it):
        W = hub / sig
        M = np.vstack([A * W[:, None], Dm, gg]); y = np.concatenate([d * W, np.zeros(K - 1), [0]])
        m = np.linalg.lstsq(M, y, rcond=None)[0]
        res = (d - A @ m) / sig; hub = np.where(np.abs(res) < 1.5, 1, np.sqrt(1.5 / np.abs(res)))
    tot = np.sum((M @ m - y) ** 2)                                              # full objective (data + smoothing)
    return m, tot

COMBOS = list(itertools.product(TGRID, TGRID, TGRID))                         # (t2024, t2022, t_other)
def tm_of(c): return [c[2], c[2], c[2], c[2], c[1], c[0]]

def station_grid(args):
    s, drop = args
    q = S[S.sta == s]
    if drop is not None: q = q[~(q.i.isin(drop) | q.j.isin(drop))]
    i, j, d, se, sp = q.i.to_numpy(), q.j.to_numpy(), q.dvv.to_numpy(), q.dvv_se.to_numpy(), q.sep.to_numpy()
    out = []
    for c in COMBOS:
        m, tot = fit(i, j, d, se, sp, tm_of(c)); out.append((s, c, tot, m[K:]))
    return out

if __name__ == '__main__':
    tag = f'srw{SRWM:g}'
    # ---------- (a) model-free
    rows = []
    for q, (qn, tq) in enumerate(zip(QN, QT)):
        sp_ = (TT[S.i.values] < tq) & (TT[S.j.values] > tq)
        others = np.zeros(len(S), bool)
        for k2, t2 in enumerate(QT):
            if k2 != q: others |= (TT[S.i.values] < t2) & (TT[S.j.values] > t2)
        x = S[sp_ & ~others].copy(); x['dt_after'] = (TT[x.j.values] - tq) / np.timedelta64(1, 'D'); x['quake'] = qn; rows.append(x)
    MF = pd.concat(rows); MF.to_parquet(f'{D}/recovery_modelfree.parquet')
    # ---------- (b) grid search, all data
    with Pool(12) as p: G = [x for o in p.map(station_grid, [(s, None) for s in STS]) for x in o]
    tot = pd.DataFrame([(s, c, t) for s, c, t, _ in G], columns=['sta', 'combo', 'tot'])
    prof = tot.groupby('combo').tot.sum(); best = prof.idxmin()
    print(f'[{tag}] best (tmax 2024, tmax 2022, tmax others) days: {best};  misfit {prof[best]:.1f}')
    for k, nm in enumerate(('2024', '2022', 'others')):
        pk = prof.groupby(lambda c: c[k]).min(); print(f'  profile tmax {nm}: ' + '  '.join(f'{t:g}d:{v - prof[best]:+.1f}' for t, v in pk.items()))
    Abest = pd.DataFrame([dict(sta=s, **{qn: a[k] for k, qn in enumerate(QN)}) for s, c, t, a in G if c == best])
    # drop is only constrained where exclusive pairs straddle the quake
    for k, qn in enumerate(QN):
        okst = MF[MF.quake == qn].groupby('sta').size(); okst = okst[okst >= 5].index
        v = Abest.set_index('sta').loc[Abest.sta.isin(okst).values, qn]
        print(f'  {qn}: drop A (+ = slower) median {np.median(v):+.4f} over {len(v)} stations, {np.mean(v > 0):.0%} positive')
    # ---------- event jackknife of best tmax and median drop
    rng = np.random.default_rng(0); ev = np.unique(np.r_[S.i, S.j]); dd = int(0.2 * len(ev)); JK = []
    for b in range(10):
        drop = set(rng.choice(ev, dd, replace=False))
        with Pool(12) as p: Gb = [x for o in p.map(station_grid, [(s, drop) for s in STS]) for x in o]
        pb = pd.DataFrame([(s, c, t) for s, c, t, _ in Gb], columns=['sta', 'combo', 'tot']).groupby('combo').tot.sum(); bb = pb.idxmin()
        Ab = pd.DataFrame([dict(sta=s, **{qn: a[k] for k, qn in enumerate(QN)}) for s, c, t, a in Gb if c == best])
        JK.append(dict(t2024=bb[0], t2022=bb[1], toth=bb[2], A2024=Ab['2024 M7.0'].median(), A2022=Ab['2022 M6.4'].median()))
        print(f'  jackknife {b}: best {bb}', flush=True)
    JK = pd.DataFrame(JK); n = len(ev); fac = (n - dd) / dd
    print('  jackknife best tmax 2024 counts:', JK.t2024.value_counts().to_dict(), ' 2022:', JK.t2022.value_counts().to_dict())
    for c in ('A2024', 'A2022'): print(f'  {c} median drop jackknife sd {np.sqrt(fac * JK[c].var(ddof=0)):.4f}')
    pd.to_pickle(dict(prof=prof, best=best, Abest=Abest, JK=JK), f'{D}/recovery_{tag}.pkl')
