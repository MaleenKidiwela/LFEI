"""Continuous dv/v(t) curves on the full all-pairs data (plan A, revised) and the coda depth lever (plan B, revised).
Plan: scratchpad plan_continuous_and_creep.md (REVISION section = Fable's required changes).
Data: data/sci/repeater_coda_all/station_fit.parquet, within-family (fixed_90) pairs < 100 m; sd = sqrt(se^2 + (0.03
sfac(sep))^2); Huber IRLS. Time in decimal years; monthly nodes 2008-2027, linear interpolation, random walk penalty (sd SRW %
per sqrt(quarter), scaled by sqrt(dt); Huber on the increments; a double node at each of the 8 quake times with a weak jump penalty
(sd 0.02 %) ALLOWS but does not force a jump at a quake, with no backward leak; env CURVE_QNODES=0 = monthly nodes only,
CURVE_ROBUST=0 = Gaussian walk); time resolution 1-2 months for changes not at a quake date; gauge mean v over 2013-2018 = 0.
A1 curves per station group (coast lon < -124.0; inland N lat >= 40.25; inland S) and per station; SRW chosen by 5-fold
   FAMILY-holdout cross-validation (grid x0.5..x8 of 0.008); errors by delete-10 %-of-families jackknife (10 folds);
   'family-polarity null' band = family-level random sign flip (conservative: widens when a real signal exists), 100 draws;
   jackknife errors are relative to the 2013-2018 gauge; ramp recovery for every curve (between-quake ramps);
   synthetic recovery test: add a -0.03 % step at 2018.5 and a -0.03 % ramp over 2016-2018 to the real data, refit, subtract.
A2 per source: the 14 families with >= 8 events in >= 8 years, one curve per family pooled over its stations (only its own
   data), event jackknife.
A3 (i) 2024 paired difference family 320 (11 km) minus 259 (20 km): per common station, median of pairs spanning only the
   M7.0, then median over stations; event jackknife over 320's post-quake events; n = 1 shallow family.
   (ii) delta(t) = deep group (259, 148, 623, 229, 404, 40, 369) minus shallow group (320, 208, 1043, 86), 2010-2021 only,
   masked where either group has no event within 1 yr; (iii) depth-shuffle null: random relabelling into groups of the same
   sizes, 200 draws.
B  matched rows (same pair and station in both): c15 vs c8 and c25 vs c8 (2-4 Hz), 1-2 Hz vs 2-4 Hz (c8). 2024 station step =
   median of pairs spanning only the M7.0 (>= 5 pairs, >= 2 families); errors-in-variables slope through the origin of
   step(variant) on step(c8) across stations; error by family bootstrap. Calibration: network annual cos/sin + quake steps +
   trend fit per variant on the same matched rows -> seasonal ratio projected on the c8 phase (family bootstrap).
   Synthetic recovery test: quiet random dates, matched pairs spanning the date, -0.03 % added to both -> recovered slope.
   REVISED after Fable code review: the seasonal reference is unusable (ratio -0.49 +- 5.2) and the slope has no power, so B is
   now descriptive and uncalibrated: family-median 2024 step for c8 and the variant on matched rows, their paired difference
   (variant - c8), family bootstrap, random-date null test of the paired difference. No depth verdict.
Usage: python -I sci_continuous_curves.py [NPROC=12]. Outputs data/sci/continuous_creep/curves_*.npz/csv, depth_lever_*.csv"""
import os, sys
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np, pandas as pd
from multiprocessing import Pool
R = '/home/seismic/LFE'; D = f'{R}/data/sci/repeater_coda_all'; O = f'{R}/data/sci/continuous_creep'; os.makedirs(O, exist_ok=True)
NPROC = int(sys.argv[1]) if len(sys.argv) > 1 else 12
S0 = 0.03; HK = 1.5; SRW0 = 0.008; ROBUST_RW = os.environ.get('CURVE_ROBUST', '1') == '1'
sfac = lambda sep: np.interp(sep, [0, 50, 75, 125], [1.0, 1.0, 1.8, 3.2])
def dyr(t): t = pd.to_datetime(t); return 1970 + (t - pd.Timestamp('1970-01-01')) / pd.Timedelta(days=365.25)
C = pd.read_csv(f'{R}/data/sci/repeaters_2008_2026/clusters.csv'); TY = np.asarray(dyr(C.Time)); FAMV = C.fixed_90.values
QT = np.asarray(dyr(pd.Series(['2010-01-10 00:27:39', '2014-03-10 05:18:13', '2015-01-28 21:08:54', '2019-06-23 03:53:03', '2020-03-09 02:59:09',
                                '2021-12-20 20:10:20', '2022-12-20 10:34:25', '2024-12-05 18:44:21'])))
SALL = pd.read_parquet(f'{D}/station_fit.parquet')
SALL = SALL[(SALL.sep < 100) & np.isfinite(SALL.dvv)].copy()
SALL['fam'] = FAMV[SALL.i]; SALL = SALL[(SALL.fam >= 0) & (FAMV[SALL.j] == SALL.fam)]
SALL['ti'] = TY[SALL.i]; SALL['tj'] = TY[SALL.j]; SALL['sd'] = np.sqrt(SALL.dvv_se ** 2 + (S0 * sfac(SALL.sep)) ** 2)
H = np.stack([(SALL.tj.values > q).astype(int) - (SALL.ti.values > q).astype(int) for q in QT], 1); SALL['nspan'] = (H != 0).sum(1)
SALL['ex24'] = (H[:, 7] != 0) & (SALL.nspan == 1)
inv = []
for fn in ('cha_ncedc.txt', 'cha_iris.txt'):
    x = pd.read_csv(f'{R}/data/sci/repeater_stations/{fn}', sep='|', dtype=str); x.columns = [k.strip().lstrip('#').strip() for k in x.columns]; inv.append(x)
inv = pd.concat(inv); inv['sta'] = inv.Network.str.strip() + '.' + inv.Station.str.strip()
st = inv.groupby('sta').agg(lat=('Latitude', lambda v: v.astype(float).median()), lon=('Longitude', lambda v: v.astype(float).median()))
SALL = SALL[SALL.sta.isin(st.index)]
SALL['sgrp'] = np.where(st.lon.reindex(SALL.sta).values < -124.0, 'coast', np.where(st.lat.reindex(SALL.sta).values >= 40.25, 'inN', 'inS'))
MAIN = SALL[(SALL.band == '2-4') & (SALL['var'] == 'c8')].reset_index(drop=True)

QNODES = os.environ.get('CURVE_QNODES', '1') == '1'; JUMP_SD = 0.02
_mon = np.arange(2008.0, 2027.0 + 1e-9, 1 / 12)
NODES = np.sort(np.r_[_mon, QT, QT + 1e-6]) if QNODES else _mon; K = len(NODES)
DT = np.diff(NODES); JUMP = np.isin(np.round(NODES[:-1], 9), np.round(QT, 9)) if QNODES else np.zeros(K - 1, bool)
INC_SD = lambda srw: np.where(JUMP, JUMP_SD, srw * np.sqrt(np.maximum(DT, 1e-6) / 0.25))   # increment sd: srw per sqrt(quarter); weak at quake jumps
GAUGE = (NODES >= 2013.0) & (NODES < 2019.0)
def interp_w(t):
    k = np.clip(np.searchsorted(NODES, t) - 1, 0, K - 2); w = (t - NODES[k]) / (NODES[k + 1] - NODES[k]); return k, np.clip(w, 0, 1)
def design(ti, tj):
    n = len(ti); G = np.zeros((n, K)); r = np.arange(n)
    for t, sgn in ((tj, 1.0), (ti, -1.0)):
        k, w = interp_w(t); np.add.at(G, (r, k), sgn * (1 - w)); np.add.at(G, (r, k + 1), sgn * w)
    return G
LD = np.diff(np.eye(K), axis=0)                                              # first differences
def fit_curve(ti, tj, d, sd, srw, it=5):
    G = design(ti, tj); isd = INC_SD(srw); lam = 1.0 / isd ** 2
    gw = np.where(GAUGE, 1.0, 0.0) / max(GAUGE.sum(), 1)
    w = np.ones(len(d)); wr = np.ones(K - 1)
    for _ in range(it if not ROBUST_RW else max(it, 10)):
        W = w / sd ** 2; A = G.T @ (G * W[:, None]) + LD.T @ (LD * (lam * wr)[:, None]) + 1e4 * np.outer(gw, gw)
        v = np.linalg.solve(A + 1e-9 * np.eye(K), G.T @ (W * d))
        z = (d - G @ v) / sd; a = np.abs(z); w = np.where(a <= HK, 1.0, HK / np.maximum(a, 1e-12))
        if ROBUST_RW:                                                        # Huber on the monthly increments: allows sudden steps
            zi = np.abs(LD @ v) / isd; wr = np.where(zi <= HK, 1.0, HK / np.maximum(zi, 1e-12))
    return v
def huber_rho(z): a = np.abs(z); return np.where(a <= HK, 0.5 * a ** 2, HK * a - 0.5 * HK ** 2)
def cv_srw(X, grid, nf=5, seed=0):
    fams = X.fam.unique(); rng = np.random.default_rng(seed); fold = dict(zip(fams, rng.permutation(len(fams)) % nf)); fo = X.fam.map(fold).values
    sc = []
    for srw in grid:
        s = 0.0
        for k in range(nf):
            tr, te = fo != k, fo == k
            if te.sum() == 0 or tr.sum() < 20: continue
            v = fit_curve(X.ti.values[tr], X.tj.values[tr], X.dvv.values[tr], X.sd.values[tr], srw)
            p = design(X.ti.values[te], X.tj.values[te]) @ v; s += huber_rho((X.dvv.values[te] - p) / X.sd.values[te]).sum()
        sc.append(s)
    return grid[int(np.argmin(sc))], sc
GRID = [SRW0 * m for m in (0.5, 1, 2, 4, 8)]
def coverage(X):
    """pairs straddling each node and events within 6 months"""
    c = np.array([((X.ti.values < t) & (X.tj.values > t)).sum() for t in NODES])
    ev = np.unique(np.r_[X.ti.values, X.tj.values]); e6 = np.array([(np.abs(ev - t) < 0.5).sum() for t in NODES]); return c, e6

def curve_job(job):
    name, X, srw_fixed = job
    if len(X) < 30 or X.fam.nunique() < 3: return name, None
    srw, sc = (srw_fixed, None) if srw_fixed else cv_srw(X, GRID)
    v = fit_curve(X.ti.values, X.tj.values, X.dvv.values, X.sd.values, srw)
    fams = X.fam.unique(); rng = np.random.default_rng(1); fold = dict(zip(fams, rng.permutation(len(fams)) % 10)); fo = X.fam.map(fold).values
    jk = np.array([fit_curve(X.ti.values[fo != k], X.tj.values[fo != k], X.dvv.values[fo != k], X.sd.values[fo != k], srw) for k in range(10) if (fo == k).any()])
    nj = len(jk); jsd = np.sqrt((nj - 1) / nj * ((jk - jk.mean(0)) ** 2).sum(0))
    sg = {f: s for f, s in zip(fams, rng.choice([-1, 1], (100, len(fams))).T)}
    flips = np.array([fit_curve(X.ti.values, X.tj.values, X.dvv.values * X.fam.map({f: sg[f][b] for f in fams}).values, X.sd.values, srw) for b in range(100)])
    lo, hi = np.percentile(flips, [2.5, 97.5], axis=0)
    out = {'v': v, 'jsd': jsd, 'null_lo': lo, 'null_hi': hi, 'srw': srw, 'cv': sc, 'cov': coverage(X)[0], 'ev6': coverage(X)[1],
           'nfam': X.fam.nunique(), 'nrow': len(X)}
    # synthetic recovery tests: between-quake ramps (every curve) and a step at a non-quake date (groups)
    sig = lambda t: sum(-0.02 * np.clip((t - a) / (b - a), 0, 1) for a, b in RAMPS)
    vs = fit_curve(X.ti.values, X.tj.values, X.dvv.values + sig(X.tj.values) - sig(X.ti.values), X.sd.values, srw) - v
    out['ramp_rec'] = np.array([(np.interp(b, NODES, vs) - np.interp(a, NODES, vs)) / -0.02 for a, b in RAMPS])
    if name.startswith('grp_'):
        sg2 = lambda t: -0.03 * (t > 2018.5)
        vs = fit_curve(X.ti.values, X.tj.values, X.dvv.values + sg2(X.tj.values) - sg2(X.ti.values), X.sd.values, srw)
        out['syn_step'] = vs - v; out['syn_step_true'] = sg2(NODES) - sg2(NODES)[GAUGE].mean()
    return name, out

RAMPS = [(2015.2, 2019.4), (2022.05, 2022.9), (2023.1, 2024.9)]
LONG = [259, 369, 148, 695, 904, 623, 1001, 320, 208, 229, 404, 40, 86, 1043]
SHALLOW = [320, 208, 1043, 86]; DEEP = [259, 148, 623, 229, 404, 40, 369]

import itertools
LABELS = [tuple(c) for c in itertools.combinations(SHALLOW + DEEP, len(SHALLOW))]          # all 330 relabellings (real one included)
def delta_job(ix):
    """deep-group curve minus shallow-group curve, all stations pooled, for relabelling ix (shallow set = LABELS[ix])"""
    sh = list(LABELS[ix]); dp = [f for f in SHALLOW + DEEP if f not in sh]
    out = []
    for grp in (dp, sh):
        X = MAIN[MAIN.fam.isin(grp)]; out.append(fit_curve(X.ti.values, X.tj.values, X.dvv.values, X.sd.values, SRW0))
    return ix, out[0] - out[1]

def matched(var_v, band_v):
    a = SALL[(SALL['var'] == 'c8') & (SALL.band == '2-4')]; b = SALL[(SALL['var'] == var_v) & (SALL.band == band_v)]
    key = ['i', 'j', 'sta']; return a.merge(b[key + ['dvv']], on=key, suffixes=('', '_v'))
def fam_stat(X):
    """median over families of the family-median of c8 step, variant step and paired difference (variant - c8)"""
    g = X.groupby('fam'); f8 = g.dvv.median(); fv = g.dvv_v.median(); fd = (X.dvv_v - X.dvv).groupby(X.fam).median()
    return np.median(f8), np.median(fv), np.median(fd), len(f8)
def lever(job):
    """B (revised after Fable code review): descriptive, uncalibrated. 2024 pairs spanning only the M7.0, matched rows; family
    bootstrap; random-date null test of the same statistics from quiet dates (pairs spanning the date and no quake, lags <= 2 yr)."""
    name, var_v, band_v = job; M = matched(var_v, band_v); X = M[M.ex24]
    if X.fam.nunique() < 3: return name, None
    s8, sv, sd_, nf = fam_stat(X); fams = X.fam.unique(); rng = np.random.default_rng(3); bs = []
    for _ in range(300):
        pick = rng.choice(fams, len(fams)); bs.append(fam_stat(pd.concat([X[X.fam == f].assign(fam=k) for k, f in enumerate(pick)]))[:3])
    bs = np.array(bs); e8, ev, ed = bs.std(0)
    rng = np.random.default_rng(5); nul = []
    for tau in rng.uniform(2010.5, 2024.5, 400):
        if np.min(np.abs(QT - tau)) < 0.33: continue
        Y = M[(M.ti < tau) & (M.tj > tau) & (M.nspan == 0) & (tau - M.ti <= 1.96) & (M.tj - tau <= 1.95)]
        if Y.fam.nunique() >= 3: nul.append(fam_stat(Y)[:3])
    nul = np.array(nul)
    return name, {'rows': len(X), 'families': nf, 'step_c8': s8, 'step_c8_sd': e8, 'step_var': sv, 'step_var_sd': ev, 'diff': sd_, 'diff_sd': ed,
                  'null_n': len(nul), 'null_diff_p05': np.percentile(nul[:, 2], 5) if len(nul) else np.nan, 'null_diff_p95': np.percentile(nul[:, 2], 95) if len(nul) else np.nan,
                  'null_frac_as_extreme': np.mean(np.abs(nul[:, 2]) >= abs(sd_)) if len(nul) else np.nan}

if __name__ == '__main__':
    jobs = [(f'grp_{g}', MAIN[MAIN.sgrp == g], None) for g in ('coast', 'inN', 'inS')] + [('grp_all', MAIN, None)]
    jobs += [(f'sta_{s}', MAIN[MAIN.sta == s], SRW0) for s, n in MAIN.sta.value_counts().items() if n >= 40]
    jobs += [(f'fam_{f}', MAIN[MAIN.fam == f].assign(fam=lambda x: x.i), SRW0) for f in LONG]        # per source: event jackknife (fam := event i)
    with Pool(NPROC) as P: res = dict(P.map(curve_job, jobs, chunksize=1))
    out = {'nodes': NODES}
    rows = []
    for k, v in res.items():
        if v is None: continue
        for kk in ('v', 'jsd', 'null_lo', 'null_hi', 'cov', 'ev6', 'ramp_rec') + tuple(x for x in v if x.startswith('syn_')): out[f'{k}__{kk}'] = v[kk]
        rows.append({'name': k, 'srw': v['srw'], 'nfam': v['nfam'], 'nrow': v['nrow'], 'cv': v['cv'],
                     **{f'ramp_rec_{a:.1f}_{b:.1f}': r for (a, b), r in zip(RAMPS, v['ramp_rec'])}})
    pd.DataFrame(rows).to_csv(f'{O}/curves_index.csv', index=False)
    print(pd.DataFrame(rows).drop(columns=['cv']).round(3).to_string(index=False), flush=True)
    # A3 delta(t) with depth-shuffle null
    with Pool(NPROC) as P: dres = dict(P.map(delta_job, range(len(LABELS)), chunksize=4))
    ireal = LABELS.index(tuple(SHALLOW)); dl = dres[ireal]; dn = np.array([dres[s] for s in range(len(LABELS)) if s != ireal]); lo, hi = np.percentile(dn, [2.5, 97.5], axis=0)
    evS = np.unique(np.r_[MAIN[MAIN.fam.isin(SHALLOW)].ti.values, MAIN[MAIN.fam.isin(SHALLOW)].tj.values])
    evD = np.unique(np.r_[MAIN[MAIN.fam.isin(DEEP)].ti.values, MAIN[MAIN.fam.isin(DEEP)].tj.values])
    mask = (NODES >= 2010.0) & (NODES <= 2021.99) & np.array([(np.abs(evS - t) < 1).any() and (np.abs(evD - t) < 1).any() for t in NODES])
    rms = lambda x: np.sqrt(np.mean((x[mask] - x[mask].mean()) ** 2)); mx = lambda x: np.max(np.abs(x[mask] - x[mask].mean()))
    r_real, m_real = rms(dl), mx(dl); r_null = np.array([rms(x) for x in dn]); m_null = np.array([mx(x) for x in dn])
    out.update({'delta': dl, 'delta_lo': lo, 'delta_hi': hi, 'delta_mask': mask}); np.savez(f'{O}/curves.npz', **out)
    print(f'\nA3(ii) deep-minus-shallow delta(t), 2010-2021, {mask.sum()} usable nodes: RMS {r_real:.4f} (rank among {len(dn)} relabellings: '
          f'{(np.sum(r_null >= r_real) + 1) / (len(r_null) + 1):.3f} as large), max |delta| {m_real:.4f} ({(np.sum(m_null >= m_real) + 1) / (len(m_null) + 1):.3f} as large)')
    # A3(i) paired 320 - 259 at 2024
    x = MAIN[MAIN.ex24 & MAIN.fam.isin([320, 259])]; ps = x.groupby(['sta', 'fam']).dvv.median().unstack()
    ps = ps.dropna(); diff = (ps[320] - ps[259]); post = np.unique(x[x.fam == 320].j.values); jkv = []
    for e in post:
        y = x[~((x.fam == 320) & (x.j == e))].groupby(['sta', 'fam']).dvv.median().unstack().dropna()
        if 320 in y and 259 in y: jkv.append((y[320] - y[259]).median())
    jkv = np.array(jkv); jsd = np.sqrt((len(jkv) - 1) / len(jkv) * ((jkv - jkv.mean()) ** 2).sum()) if len(jkv) > 1 else np.nan
    print(f'A3(i) 2024 step, family 320 (11 km) minus 259 (20 km), {len(diff)} common stations: median {diff.median():+.4f} +- {jsd:.4f} '
          f'(event jackknife over {len(post)} post events of 320); 320 alone {ps[320].median():+.4f}, 259 alone {ps[259].median():+.4f}; n = 1 shallow family')
    pd.DataFrame({'d320': ps[320], 'd259': ps[259], 'diff': diff}).to_csv(f'{O}/a3_pair_320_259.csv')
    np.savez(f'{O}/curves.npz', **out)
    # B depth lever
    with Pool(3) as P: lres = dict(P.map(lever, [('c15_vs_c8', 'c15', '2-4'), ('c25_vs_c8', 'c25', '2-4'), ('b12_vs_b24', 'c8', '1-2')]))   # descriptive only
    L = pd.DataFrame({k: v for k, v in lres.items() if v is not None}).T; L.to_csv(f'{O}/depth_lever.csv')
    print('\nB (descriptive, uncalibrated: no known-shallow reference in these data): 2024 family-median steps, matched rows, family bootstrap sd; random-date null of the paired difference (400 dates, overlapping pairs, not independent, not size-matched):'); print(L.to_string())
    # headline numbers for A1
    for g in ('grp_coast', 'grp_inN', 'grp_inS', 'grp_all'):
        v = res.get(g)
        if v is None: continue
        at = lambda t: np.interp(t, NODES, v['v'])
        print(f'{g}: srw {v["srw"]:.3f}; v(2024-11) {at(2024.85):+.4f}, v(2025-03) {at(2025.2):+.4f}, v(2026-09) {at(2026.7):+.4f}; '
              f'max |v| 2010-2024 {np.max(np.abs(v["v"][(NODES >= 2010) & (NODES < 2024.9)])):.4f}; syn step recovered {np.interp(2020, NODES, v["syn_step"]) - np.interp(2017, NODES, v["syn_step"]):+.4f} (true -0.03)')
