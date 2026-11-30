"""Where does the 2024 M7.0 dv/v change live? Competing simple models scored by leave-one-family-out (LOFO) prediction.
Plan: scratchpad plan_where_change_lives.md (revision after Fable plan review).
Data: station_fit.parquet, 2-4 Hz, c8, within-family pairs < 100 m. Rows = pairs spanning the M7.0 and no other of the 8 quakes.
d = dvv - [b_sta(tj) - b_sta(ti)] (station background from steps8_bg_all_srw1_sep100.npz; BG=0 -> no correction),
sd = sqrt(se^2 + (0.03 sfac(sep))^2).
Level A (receiver / path), within-event-pair station contrasts (event-pair fixed effects removed by weighted demeaning):
  A0 none, A1 station terms, A2 log10 PGV slope, A3 borehole flag, A4 seasonal amplitude, A5 station + path cells,
  A6 path cells, A7 PGV + borehole + seasonal. Ridge (tau_a, tau_g) by inner 5-fold family CV inside each training fold.
  Score: Huber loss (k 1.5) of held-out contrasts / sd, mean per family.
Level B (source): family means of (d - fold A1 station terms); B0 mu, B1 mu + beta log10 dpost, B2 B1 + source region,
  B3 mu + source region; family random effect tau_f by max likelihood in each fold; score (y - yhat)^2 / (tau_f^2 + v_f).
Runs: 'real' (2024, BG on), 'nobg' (2024, BG off, level B also + log10 pre-lag), random dates (null), synthetic recovery
tests S0-S5 x NSYN on the real 2024 rows.
Usage: python -I sci_where_change.py [NSYN=50] [NPROC=12]
Outputs data/sci/where_change/: scores_A.parquet, scores_B.parquet (dataset x family x model), terms_real.csv, datasets.csv"""
import os, sys
os.environ['OMP_NUM_THREADS'] = '1'   # before numpy (shared machine, 12 processes)
import numpy as np, pandas as pd, scipy.sparse as sp
from multiprocessing import Pool
R = '/home/seismic/LFE'; D = f'{R}/data/sci/repeater_coda_all'; O = f'{R}/data/sci/where_change'; os.makedirs(O, exist_ok=True)
NSYN = int(sys.argv[1]) if len(sys.argv) > 1 else 50; NPROC = int(sys.argv[2]) if len(sys.argv) > 2 else 12
# WC_BG=0: no background correction anywhere (real, nulls, subsamples, synthetics); the correction leaks the held-out family
# (b was fitted with all families) and alone gives an A1 gain of +0.14 -> BG-off is the clean test. Outputs get suffix _nobg.
BGON = os.environ.get('WC_BG', '1') == '1'; SUF = '' if BGON else '_nobg'
# WC_CAP: lag caps (days) for pre-lag (tau - ti) and post-lag (tj - tau), applied to 2024 AND to the random dates
CAP = os.environ.get('WC_CAP', 'all'); MAXPRE, MAXPOST = {'all': (716, 713), 'post180': (716, 180), 'short365': (365, 365)}[CAP]
SUF += '' if CAP == 'all' else f'_{CAP}'
S0 = 0.03; HK = 1.5; TAU_A = [0.005, 0.01, 0.02, 0.04, 0.08]; TAU_G = [0.005, 0.01, 0.02, 0.04]; NIN = 5
sfac = lambda sep: np.interp(sep, [0, 50, 75, 125], [1.0, 1.0, 1.8, 3.2])
C = pd.read_csv(f'{R}/data/sci/repeaters_2008_2026/clusters.csv'); TT = pd.to_datetime(C.Time).values
fl = C[C.fixed_90 >= 0].groupby('fixed_90')[['Latitude', 'Longitude']].median()
S = pd.read_parquet(f'{D}/station_fit.parquet')
S = S[(S.band == '2-4') & (S['var'] == 'c8') & (S.sep < 100) & np.isfinite(S.dvv)].copy()
S['fam'] = C.fixed_90.values[S.i]; S = S[(S.fam >= 0) & (C.fixed_90.values[S.j] == S.fam)].reset_index(drop=True)
QT = pd.to_datetime(['2010-01-10 00:27:39', '2014-03-10 05:18:13', '2015-01-28 21:08:54', '2019-06-23 03:53:03', '2020-03-09 02:59:09',
                     '2021-12-20 20:10:20', '2022-12-20 10:34:25', '2024-12-05 18:44:21']).values
EPI = (40.374, -125.022); DAY = np.timedelta64(1, 'D')
ti, tj = TT[S.i.values], TT[S.j.values]
H = np.stack([(tj > q).astype(int) - (ti > q).astype(int) for q in QT], 1); NSPAN = (H != 0).sum(1)
S['sd'] = np.sqrt(S.dvv_se ** 2 + (S0 * sfac(S.sep)) ** 2)
# station background b(t)
Z = np.load(f'{D}/steps8_bg_all_srw1_sep100.npz')  # own output, plain arrays (no pickle)
nd = (Z['nodes'].astype('datetime64[ns]') - QT[0]) / DAY
BGS = {k[5:].replace('_', '.', 1): Z[k] for k in Z.files if k.startswith('all__')}
def bat(sta, t):
    return np.interp((t - QT[0]) / DAY, nd, BGS[sta]) if sta in BGS else np.full(len(t), np.nan)
S['dbg'] = np.nan
for s_, g in S.groupby('sta'): S.loc[g.index, 'dbg'] = bat(s_, tj[g.index]) - bat(s_, ti[g.index])
# station attributes
inv = []
for fn in ('cha_ncedc.txt', 'cha_iris.txt'):
    x = pd.read_csv(f'{R}/data/sci/repeater_stations/{fn}', sep='|', dtype=str); x.columns = [k.strip().lstrip('#').strip() for k in x.columns]; inv.append(x)
inv = pd.concat(inv); inv['sta'] = inv.Network.str.strip() + '.' + inv.Station.str.strip()
st = inv.groupby('sta').agg(lat=('Latitude', lambda v: v.astype(float).median()), lon=('Longitude', lambda v: v.astype(float).median()))
def dist_km(lat, lon, la2, lo2): return 111.2 * np.hypot(lat - la2, (lon - lo2) * np.cos(np.radians(40.3)))
STAS = sorted(set(S.sta) & set(st.index)); S = S[S.sta.isin(STAS)].reset_index(drop=True)
ti, tj = TT[S.i.values], TT[S.j.values]
# channel-epoch starts (after the first) per station; flag rows whose pair spans one (possible instrument/metadata change)
EPS = {k: np.unique(pd.to_datetime(v.str.strip().str[:19], errors='coerce').dropna().values)[1:] for k, v in inv.groupby('sta').StartTime}
S['epx'] = False
for s_, g in S.groupby('sta'):
    e = EPS.get(s_, np.array([], 'datetime64[ns]'))
    if len(e): S.loc[g.index, 'epx'] = ((e[None, :] > ti[g.index][:, None]) & (e[None, :] < tj[g.index][:, None])).any(1)
H = np.stack([(tj > q).astype(int) - (ti > q).astype(int) for q in QT], 1); NSPAN = (H != 0).sum(1)
SI = {s: k for k, s in enumerate(STAS)}; NS = len(STAS)
SREG = pd.cut(dist_km(fl.Latitude.values, fl.Longitude.values, *EPI), [0, 30, 60, 1e4], labels=False, right=False)
SREG = pd.Series(SREG, index=fl.index)                                     # 0 near (<30 km), 1 mid, 2 far
stl = st.loc[STAS]; STREG = np.where(stl.lon < -124.0, 0, np.where(stl.lat >= 40.25, 1, 2))   # 0 coast, 1 inland N, 2 inland S
G = pd.read_csv(f'{R}/data/sci/quake_steps/pgv_at_stations.csv'); g = G[G.id == 'nc75095651'].iloc[0]
pgv = np.array([float(g[s]) if s in G.columns and pd.notna(g[s]) else np.nan for s in STAS])
NOPGV = [s for s, v in zip(STAS, pgv) if not np.isfinite(v)]; lp = np.log10(pgv); lp[~np.isfinite(lp)] = np.nanmedian(lp)
bh = np.array([s.startswith('PB.') for s in STAS], float)
def seas_amp(s):
    if s not in BGS: return np.nan
    t = nd; m = (Z['nodes'].astype('datetime64[ns]') >= np.datetime64('2009-01-01')) & (Z['nodes'].astype('datetime64[ns]') < np.datetime64('2024-11-01'))
    y = BGS[s][m]; tt = t[m] / 365.25; A = np.c_[np.ones(m.sum()), tt, np.cos(2 * np.pi * tt), np.sin(2 * np.pi * tt)]
    c = np.linalg.lstsq(A, y, rcond=None)[0]; return np.hypot(c[2], c[3])
seas = np.array([seas_amp(s) for s in STAS]); NOSEAS = [s for s, v in zip(STAS, seas) if not np.isfinite(v)]; seas[~np.isfinite(seas)] = np.nanmedian(seas)
z_ = lambda v: (v - v.mean()) / v.std()
ATTR = np.c_[z_(lp), bh - bh.mean(), z_(seas)]                              # station predictors (centred)

def rows_at(tau, quake=None, BG=True):
    """pairs spanning tau and no quake (or exactly `quake` index only), lags <= 2024 maxima"""
    if quake is not None: m = (H[:, quake] != 0) & (NSPAN == 1); tau = QT[quake]
    else: m = (ti < tau) & (tj > tau) & (NSPAN == 0)
    m = m & ((tau - ti) / DAY <= MAXPRE) & ((tj - tau) / DAY <= MAXPOST)
    X = S[m].copy(); X['d'] = X.dvv - (X.dbg.fillna(0) if BG else 0)
    X['xpost'] = np.log10(np.maximum((tj[m] - tau) / DAY, 0.1)); X['xpre'] = np.log10(np.maximum((tau - ti[m]) / DAY, 0.1))
    X['s'] = X.sta.map(SI).values; X['sreg'] = SREG.reindex(X.fam).values; X['cell'] = X.sreg * 3 + STREG[X.s.values]
    X['pair'] = X.groupby(['i', 'j']).ngroup(); return X.reset_index(drop=True)

# ---------------- level A: contrasts
def design(X, mod):
    n = len(X); blocks, pen = [], []
    if mod in ('A1', 'A5'): blocks.append(sp.csr_matrix((np.ones(n), (np.arange(n), X.s.values)), shape=(n, NS))); pen.append(('a', NS))
    if mod in ('A5', 'A6'): blocks.append(sp.csr_matrix((np.ones(n), (np.arange(n), X.cell.values)), shape=(n, 9))); pen.append(('g', 9))
    if mod == 'A2': blocks.append(sp.csr_matrix(ATTR[X.s.values, :1])); pen.append(('0', 1))
    if mod == 'A3': blocks.append(sp.csr_matrix(ATTR[X.s.values, 1:2])); pen.append(('0', 1))
    if mod == 'A4': blocks.append(sp.csr_matrix(ATTR[X.s.values, 2:3])); pen.append(('0', 1))
    if mod == 'A7': blocks.append(sp.csr_matrix(ATTR[X.s.values])); pen.append(('0', 3))
    return sp.hstack(blocks).toarray(), pen

def pmean(v, pair, w):
    return (np.bincount(pair, w * v) / np.maximum(np.bincount(pair, w), 1e-30))[pair]

def huber_w(z): a = np.abs(z); return np.where(a <= HK, 1.0, HK / np.maximum(a, 1e-12))
def huber_rho(z): a = np.abs(z); return np.where(a <= HK, 0.5 * a ** 2, HK * a - 0.5 * HK ** 2)

def fitA(A, d, sdv, pair, penv, it=3):
    w = np.ones(len(d))
    for _ in range(it):
        ww = w / sdv ** 2; dc = d - pmean(d, pair, ww); Ac = A - np.stack([pmean(A[:, k], pair, ww) for k in range(A.shape[1])], 1)
        M = (Ac * ww[:, None]).T @ Ac + np.diag(penv); th = np.linalg.solve(M + 1e-12 * np.eye(len(penv)), (Ac * ww[:, None]).T @ dc)
        w = huber_w((dc - Ac @ th) / sdv)
    return th

def penvec(pen, ta, tg): return np.concatenate([np.full(k, {'a': 1 / ta ** 2, 'g': 1 / tg ** 2, '0': 0.0}[c]) for c, k in pen])

def lossA(A, d, sdv, pair, th):
    ww = 1 / sdv ** 2; c = d - pmean(d, pair, ww); p = A @ th; cp = p - pmean(p, pair, ww); return huber_rho((c - cp) / sdv)

def multi(X):   # keep rows of event pairs seen at >= 2 stations
    return X[X.groupby('pair').s.transform('size') >= 2].reset_index(drop=True)

def chooseA(A, X, pen, fams, rng):
    """inner 5-fold family CV over the tau grid; returns (ta, tg)"""
    grid = [(ta, tg) for ta in (TAU_A if any(c == 'a' for c, _ in pen) else [1.0]) for tg in (TAU_G if any(c == 'g' for c, _ in pen) else [1.0])]
    if len(grid) == 1: return grid[0]
    fold = dict(zip(fams, rng.permutation(len(fams)) % NIN)); fo = X.fam.map(fold).values; sc = np.zeros(len(grid))
    for k in range(NIN):
        tr, te = fo != k, fo == k
        if not te.any() or not tr.any(): continue
        for gi, (ta, tg) in enumerate(grid):
            th = fitA(A[tr], X.d.values[tr], X.sd.values[tr], X.pair.values[tr], penvec(pen, ta, tg))
            sc[gi] += lossA(A[te], X.d.values[te], X.sd.values[te], X.pair.values[te], th).sum()
    return grid[int(np.argmin(sc))]

MODA = ['A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'A7']
def levelA(X, seed=0):
    """LOFO over families; returns per-family mean loss per model, station terms of the full A1 fit, fold A1 station terms"""
    Xm = multi(X); fams = np.sort(Xm.fam.unique()); rng = np.random.default_rng(seed); out = []; staterm = {}
    DES = {m: design(Xm, m) for m in MODA}
    for f in fams:
        te = (Xm.fam == f).values; tr = ~te; trf = fams[fams != f]
        rec = {'fam': f, 'n': te.sum(), 'n_unseen': int((~np.isin(Xm.s.values[te], Xm.s.values[tr])).sum())}
        z0 = lossA(np.zeros((te.sum(), 1)), Xm.d.values[te], Xm.sd.values[te], Xm.pair.values[te], np.zeros(1)); rec['A0'] = z0.mean()
        for m in MODA:
            A, pen = DES[m]; Xt = Xm[tr]; ta, tg = chooseA(A[tr], Xt, pen, trf, rng)
            th = fitA(A[tr], Xt.d.values, Xt.sd.values, Xt.pair.values, penvec(pen, ta, tg))
            rec[m] = lossA(A[te], Xm.d.values[te], Xm.sd.values[te], Xm.pair.values[te], th).mean(); rec[f'tau_{m}'] = (ta, tg)
            if m == 'A1': staterm[f] = th
        out.append(rec)
    A, pen = DES['A1']; ta, tg = chooseA(A, Xm, pen, fams, rng); full = fitA(A, Xm.d.values, Xm.sd.values, Xm.pair.values, penvec(pen, ta, tg))
    A5, pen5 = DES['A5']; ta5, tg5 = chooseA(A5, Xm, pen5, fams, rng); full5 = fitA(A5, Xm.d.values, Xm.sd.values, Xm.pair.values, penvec(pen5, ta5, tg5))
    return pd.DataFrame(out), full, staterm, (ta, full5, ta5, tg5)

# ---------------- level B: family means
def fam_table(X, a):
    v = X.d.values - a[X.s.values]; w = 1 / X.sd.values ** 2
    T = pd.DataFrame({'fam': X.fam, 'v': v * w, 'w': w, 'xp': X.xpost * w, 'xq': X.xpre * w}).groupby('fam').sum()
    T['y'] = T.v / T.w; T['vv'] = 1 / T.w; T['xpost'] = T.xp / T.w; T['xpre'] = T.xq / T.w; T['sreg'] = SREG.reindex(T.index).values
    return T[['y', 'vv', 'xpost', 'xpre', 'sreg']]

def Bdesign(T, mod, pre=False):
    c = [np.ones(len(T))]
    if mod in ('B1', 'B2'): c.append(T.xpost.values); c += [T.xpre.values] if pre else []
    if mod in ('B2', 'B3'): c += [(T.sreg.values == 0).astype(float), (T.sreg.values == 2).astype(float)]
    return np.stack(c, 1)

def fitB(Xd, y, vv):
    best = None
    for tf in np.r_[0, np.geomspace(0.002, 0.1, 25)]:
        w = 1 / (vv + tf ** 2); th = np.linalg.lstsq(Xd * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
        ll = -0.5 * np.sum(w * (y - Xd @ th) ** 2) + 0.5 * np.sum(np.log(w))
        if best is None or ll > best[0]: best = (ll, th, tf)
    return best[1], best[2]

MODB = ['B0', 'B1', 'B2', 'B3']
def levelB(X, staterm, pre=False):
    out = []; fams = np.sort(X.fam.unique())
    for f in fams:
        a = staterm.get(f, np.zeros(NS)); T = fam_table(X, a); tr = T.index != f; rec = {'fam': f}
        for m in MODB:
            Xd = Bdesign(T, m, pre); th, tf = fitB(Xd[tr], T.y.values[tr], T.vv.values[tr])
            e = T.y.values[~tr][0] - (Xd[~tr] @ th)[0]; v = T.vv.values[~tr][0] + tf ** 2; rec[m] = 0.5 * np.log(v) + 0.5 * e ** 2 / v   # log predictive score
        rec['y'] = T.y[f]; out.append(rec)
    return pd.DataFrame(out)

def run(job):
    name, X, pre, seed = job
    if X is None or len(X) == 0 or multi(X).fam.nunique() < 8: return name, None, None, None
    sA, full, sterm, extra = levelA(X, seed)
    # families without multi-station pairs: station terms from the full fit (they were not in any A1 training fold as test)
    for f in X.fam.unique():
        if f not in sterm: sterm[f] = full
    sB = levelB(X, sterm, pre)
    return name, sA.assign(ds=name), sB.assign(ds=name), (full, extra)

# ---------------- synthetic recovery tests
def make_syn(X, base, kind, seed):
    rng = np.random.default_rng(seed); full, (ta, full5, ta5, tg5) = base
    Xm = X.copy(); w = 1 / Xm.sd.values ** 2
    # row contrast residuals after the A5 fit
    A5, _ = design(Xm, 'A5'); p = A5 @ full5; r = (Xm.d.values - p) - pmean(Xm.d.values - p, Xm.pair.values, w)
    rr = np.empty(len(r)); zr = r / Xm.sd.values; ok = Xm.groupby('pair').s.transform('size').values >= 2; allz = zr[ok]
    for s_, idx in Xm.groupby('s').indices.items():
        pool = zr[idx[ok[idx]]]; pool = pool if len(pool) >= 3 else allz
        rr[idx] = rng.choice(pool, len(idx)) * Xm.sd.values[idx]
    # pair-level component: family residual (permuted across families, random sign) + pair deviation within family
    pm = pd.Series(pmean(Xm.d.values - p, Xm.pair.values, w)).groupby(Xm.pair.values).first()
    pf = Xm.groupby('pair').fam.first(); fmean = pm.groupby(pf).mean(); fres = fmean - fmean.mean(); dev = pm - pf.map(fmean)
    fams = fres.index.values; perm = dict(zip(fams, fres.values[rng.permutation(len(fams))] * rng.choice([-1, 1], len(fams))))
    pdev = pd.Series(index=dev.index, dtype=float)
    for f, idx in pf.groupby(pf).groups.items(): pdev[idx] = rng.permutation(dev[idx].values)
    noise = rr + Xm.pair.map(pf.map(perm) + pdev).values
    a = full; sreg = Xm.sreg.values; streg = STREG[Xm.s.values]
    sig = {'S0': 0.0, 'S1': a[Xm.s.values], 'S1h': 0.5 * a[Xm.s.values], 'S2': -0.02 - 0.03 * (sreg == 0), 'S3': np.full(len(Xm), -0.02),
           'S4': -0.04 * (((sreg == 0) & (streg == 2)) | ((sreg == 1) & (streg == 0))), 'S5': -0.04 + 0.012 * Xm.xpost.values}[kind]
    Xm['d'] = sig + noise; return Xm

def gains(df, ref, mods):
    o = {}
    for m in mods:
        g = (df[ref] - df[m]).values; o[m] = (g.mean(), g.std(ddof=1) / np.sqrt(len(g)), (g > 0).sum(), len(g))
    return o

if __name__ == '__main__':
    NSUB = 20
    Xr = rows_at(None, quake=7, BG=BGON); Xn = rows_at(None, quake=7, BG=False)
    print(f'BACKGROUND CORRECTION {"ON" if BGON else "OFF"}; lag caps pre <= {MAXPRE} d, post <= {MAXPOST} d'); print(f'2024 rows {len(Xr)}, event pairs {Xr.pair.max() + 1}, families {Xr.fam.nunique()}, stations {Xr.s.nunique()}; rows without background '
          f'{Xr.dbg.isna().sum()} (left uncorrected); multi-station rows {len(multi(Xr))}; no PGV {NOPGV}; no seasonal {NOSEAS}; mean d with / without '
          f'background correction {Xr.d.mean():+.4f} / {Xn.d.mean():+.4f}', flush=True)
    # instrument-epoch check: station contrast (row minus weighted mean of the other stations of the same event pair)
    Xm_ = multi(Xr); w_ = 1 / Xm_.sd ** 2; sw = Xm_.groupby('pair').apply(lambda g: (g.d / g.sd ** 2).sum()); sww = Xm_.groupby('pair').apply(lambda g: (1 / g.sd ** 2).sum())
    Xm_['con'] = Xm_.d - (Xm_.pair.map(sw) - Xm_.d * w_) / (Xm_.pair.map(sww) - w_)
    print(f'rows whose pair spans a channel-epoch start: {Xr.epx.sum()} of {len(Xr)}; station contrast spanning {Xm_.con[Xm_.epx].median():+.4f} '
          f'(n {Xm_.epx.sum()}) vs not {Xm_.con[~Xm_.epx].median():+.4f}')
    for s_, g in Xm_[Xm_.epx].groupby('sta'):
        h = Xm_[(Xm_.sta == s_) & ~Xm_.epx]; print(f'   {s_}: contrast spanning {g.con.median():+.4f} (n {len(g)}), not spanning {h.con.median() if len(h) else np.nan:+.4f} (n {len(h)})')
    Xe = Xr[~Xr.epx].copy(); Xe['pair'] = Xe.groupby(['i', 'j']).ngroup(); Xe = Xe.reset_index(drop=True)
    dates = [d for d in pd.date_range('2008-07-01', '2026-05-01', freq='182D').values] + \
            [np.datetime64(f'{y}-12-05T18:44', 'ns') for y in range(2008, 2024)]
    dates = [d for d in dates if np.min(np.abs((QT - d) / DAY)) > 120]
    jobs = [('real', Xr, not BGON, 0), ('noepoch', Xe, not BGON, 0)] + ([('nobg', Xn, True, 0)] if BGON else [])
    for d in dates:
        X = rows_at(np.datetime64(d, 'ns'), BG=BGON); typ = 'recov' if d > QT[7] else ('dec' if pd.Timestamp(d).month == 12 and pd.Timestamp(d).day == 5 else 'grid')
        jobs.append((f'{"recov" if typ == "recov" else "null"}_{typ}_{pd.Timestamp(d):%Y-%m-%d}', X, not BGON, 0))
    # size-matched 2024 subsamples: for each usable null date with F multi-station families, NSUB draws of F 2024 families
    fams24 = multi(Xr).fam.unique(); rng = np.random.default_rng(7)
    for nm, X, _, _ in list(jobs):
        if not nm.startswith('null_'): continue
        F = multi(X).fam.nunique() if len(X) else 0
        if F < 8: continue
        for k in range(NSUB):
            pick = rng.choice(fams24, min(F, len(fams24)), replace=False); Xs = Xr[Xr.fam.isin(pick)].copy()
            Xs['pair'] = Xs.groupby(['i', 'j']).ngroup(); jobs.append((f'sub_{nm[5:]}_{k}', Xs.reset_index(drop=True), not BGON, k))
    with Pool(NPROC) as P: res = P.map(run, jobs, chunksize=1)
    base = [r for r in res if r[0] == 'real'][0][3]
    syn = [(f'syn_{k}_{s}', make_syn(Xr, base, k, 1000 * s + j), not BGON, s) for j, k in enumerate(['S0', 'S1', 'S1h', 'S2', 'S3', 'S4', 'S5']) for s in range(NSYN)]
    with Pool(NPROC) as P: res += P.map(run, syn, chunksize=2)
    A = pd.concat([r[1] for r in res if r[1] is not None]); B = pd.concat([r[2] for r in res if r[2] is not None])
    for c in [c for c in A.columns if c.startswith('tau_')]: A[c] = A[c].astype(str)
    A.to_parquet(f'{O}/scores_A{SUF}.parquet'); B.to_parquet(f'{O}/scores_B{SUF}.parquet')
    full, (ta, full5, ta5, tg5) = base
    pd.DataFrame({'sta': STAS, 'a_A1': full, 'a_A5': full5[:NS], 'pgv': pgv, 'borehole': bh, 'seas': seas, 'streg': STREG,
                  'lat': stl.lat.values, 'lon': stl.lon.values}).to_csv(f'{O}/terms_real{SUF}.csv', index=False)
    ne = [r for r in res if r[0] == 'noepoch'][0][3]
    if ne is not None: pd.DataFrame({'sta': STAS, 'a_A1_noepoch': ne[0]}).to_csv(f'{O}/terms_noepoch{SUF}.csv', index=False)
    np.save(f'{O}/cells_A5_real{SUF}.npy', full5[NS:])
    dsx = pd.DataFrame([{'ds': j[0], 'rows': len(j[1]), 'fams': j[1].fam.nunique() if len(j[1]) else 0, 'multi_fams': multi(j[1]).fam.nunique() if len(j[1]) else 0,
                         'stas': j[1].s.nunique() if len(j[1]) else 0, 'med_xpost': j[1].xpost.median() if len(j[1]) else np.nan,
                         'med_xpre': j[1].xpre.median() if len(j[1]) else np.nan} for j in jobs if not j[0].startswith('sub_')])
    dsx.to_csv(f'{O}/datasets{SUF}.csv', index=False)
    # ---- summary
    nulls = sorted(d for d in A.ds.unique() if d.startswith('null_')); recs = sorted(d for d in A.ds.unique() if d.startswith('recov_'))
    S0ds = [d for d in A.ds.unique() if d.startswith('syn_S0_')]
    def fpr(T, ref, m): return np.mean([(lambda g: g.mean() > 2 * g.std(ddof=1) / np.sqrt(len(g)))((T[T.ds == d][ref] - T[T.ds == d][m]).values) for d in S0ds])
    print(f'\nusable null dates (>= 8 multi-station families, before the M7.0): {len(nulls)}: {[d[5:] for d in nulls]}  (neighbouring dates share pairs; ~5 independent epochs)')
    print('LEVEL A (per-family mean Huber-loss gain vs reference; + = better prediction of held-out station contrasts)')
    for ref, mods in (('A0', MODA), ('A1', ['A5']), ('A6', ['A5'])):
        gr = gains(A[A.ds == 'real'], ref, mods)
        for m in mods:
            g, se, k, n = gr[m]; win = []
            for d in nulls:   # size-matched comparison per null date
                gn = gains(A[A.ds == d], ref, [m])[m][0]; subs = [gains(A[A.ds == x], ref, [m])[m][0] for x in A.ds.unique() if x.startswith(f'sub_{d[5:]}_')]
                win.append((d[5:], gn, np.median(subs) if subs else np.nan, np.mean(np.array(subs) > gn) if subs else np.nan))
            allw = all(np.isfinite(x[2]) and x[2] > x[1] for x in win)
            print(f'  {m} vs {ref}: gain {g:+.4f} +- {se:.4f} ({k}/{n} fams better); S0 false-preference rate {fpr(A, ref, m):.2f}; '
                  f'size-matched 2024 median > null at {sum(x[2] > x[1] for x in win)}/{len(win)} dates -> {"PREFERRED" if (g > 2 * se and allw) else "not preferred"}')
            print('      ' + '  '.join(f'{d}: null {gn:+.3f} / 2024-sub {gs:+.3f} ({fr:.0%})' for d, gn, gs, fr in win))
            for d in recs: print(f'      recovery-period dataset {d}: gain {gains(A[A.ds == d], ref, [m])[m][0]:+.4f}')
            for d in [x for x in ('nobg', 'noepoch') if (A.ds == x).any()]: print(f'      {d}: gain {gains(A[A.ds == d], ref, [m])[m][0]:+.4f} +- {gains(A[A.ds == d], ref, [m])[m][1]:.4f}')
    print('\nLEVEL B (family means, log predictive score; gain + = better). LOW POWER: xpost spans ~1.2 decades, 7 near / 5 far families')
    for ds in [x for x in ('real', 'nobg', 'noepoch') if (B.ds == x).any()]:
        for ref, mods in (('B0', ['B1', 'B3']), ('B1', ['B2'])):
            gr = gains(B[B.ds == ds], ref, mods)
            for m in mods:
                g, se, k, n = gr[m]; gn = [gains(B[B.ds == d], ref, [m])[m][0] for d in nulls] if (ds != 'nobg' or not BGON) else []
                print(f'  [{ds}] {m} vs {ref}: gain {g:+.4f} +- {se:.4f} ({k}/{n}); S0 false-pref {fpr(B, ref, m):.2f}; '
                      + (f'null dates max {np.max(gn):+.4f}' if gn else 'no BG-off null') + f' -> {"PREFERRED" if (g > 2 * se and (not gn or g > np.max(gn))) else "not preferred"}')
    print('\nSYNTHETIC RECOVERY TESTS (fraction of realisations where the model is preferred by gain > 2 se)')
    for k in ['S0', 'S1', 'S1h', 'S2', 'S3', 'S4', 'S5']:
        ds = [d for d in A.ds.unique() if d.startswith(f'syn_{k}_')]; fr = {}
        for ref, m, T in (('A0', 'A1', A), ('A0', 'A2', A), ('A0', 'A7', A), ('A1', 'A5', A), ('A0', 'A6', A), ('B0', 'B1', B), ('B1', 'B2', B), ('B0', 'B3', B)):
            fr[f'{m}>{ref}'] = np.mean([(lambda g: g.mean() > 2 * g.std(ddof=1) / np.sqrt(len(g)))((T[T.ds == d][ref] - T[T.ds == d][m]).values) for d in ds])
        print(f'  {k}: ' + '  '.join(f'{a} {b:.2f}' for a, b in fr.items()))
    print(f'\nreal A1 ridge choices: {A[A.ds == "real"].tau_A1.value_counts().to_dict()}')
