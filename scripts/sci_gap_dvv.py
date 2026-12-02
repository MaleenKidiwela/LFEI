#!/usr/bin/env python
"""Velocity change in and across the 2024 M7.0 slipped stretch (the repeater gap): lead-up, jump, healing (user 2026-11-30).
Plan plans/gap_dvv_plan_v2.md + Fable plan review v2 (GO-with-changes, required changes 1-8 implemented here).

Groups (fixed_90 families, median location 40.2-40.6 N; fixed_95 as variant): G gap sources 125.10-124.65 W; C creeping zone
124.65-124.45 W. Boundary variants: shifted +-0.05 deg, and G = inside the USGS FFM (nc75095651) >= 20 % slip hull.
Data: data/sci/repeater_coda_all/windows.parquet (2-4 Hz coda windows) for within-family pairs < 100 m (pairs_fit sep).
STAGE refit (change 4): per station a COMMON ABSOLUTE lapse range from origin [Tlo_s, Thi_s] for G and C rows:
  Tlo_s = 85th percentile of (tS + TLMIN) over the station's rows, Thi_s = min(50 s, 10th percentile of record end); rows with
  tS + TLMIN > Tlo_s are dropped; >= 10 s span required. Per pair x station: Huber line delay = a + 10 b t (b = -dv/v %), windows
  cc >= 0.6 and snr >= 3, weights cc^2/(1-cc^2) (as sci_repeater_coda_joint.py). TLMIN 8 (c8) and 15 (c15).
  Exclusions: rows where another ComCat event (M >= M_event - 1) occurs within [origin, origin + Thi + 5 s] of either event;
  BK.HALS, BK.JEWT, NC.KCPC (instrument epochs) dropped in the primary run (variant 'inst' keeps them); NC.KMR rows with an
  event after 2025-08-01 dropped.
STAGE model (A, changes 1-3, 5, 8): one shared station curve v_s(t) from G and C rows (monthly nodes + double node at each of the
  8 quakes; random-walk smoothing SRW chosen by family-holdout CV on C rows only, Huber), plus network terms on rows
  f(tj) - f(ti):
    G rows: L * ramp(t) [0 before 2022-12-20 10:34, linear to 1 at the M7.0]  +  J * H(t - T7)  +  A * H(t - T7) * lg(t)
    all rows: (tS - tS0) * [Jts * H(t - T7) + Ats * H(t - T7) * lg(t)]       lg(t) = log10(max(t - T7, 1 d) / 30 d)
  Pre-declared numbers: L (G minus C change over the 2 yr before the M7.0, %), J (G minus C at 30 d after the M7.0, %),
  A (G minus C healing per decade of time after the M7.0, %). Errors: family bootstrap (200); covariance of (L, J, A) reported.
  Variant 'preonly': G rows with any event after the M7.0 removed (lead-up L only; upper limit).
  Nulls: label permutation (G/C labels shuffled among families, 200); C-only random-date null (pseudo date T* 2011-2021, >= 1 yr
  from any M >= 5.5 within 100 km; C families split at random into pseudo-G/pseudo-C of the real sizes; 60 dates) = noise floor.
  Synthetic recovery test (change 5): kernel weight per row w = fraction of the map-view single-scattering ellipse (foci source,
  station; sum of distances = 3.5 km/s x mid-lapse) inside the FFM >= 20 % slip hull; two weightings (uniform over the ellipse;
  concentrated, ~1/(r_source r_station)). Injected into G AND C rows: (a) -0.03 % ramp over the 2 yr before the M7.0; (b) -0.05 %
  local drop at the M7.0 healing to 0 at 1 yr (log time). Recovered = estimate(injected) - estimate(real); true G-C contrast =
  (median w over G rows - median w over C rows) x injected signal at the reference time.
STAGE table (B): per path (family x station) lead-up numbers for G paths: clean pre-M7 pairs (both events after 2022-12-20,
  span >= 0.25 yr) and late pairs (second event within 2 yr before the M7.0); rate %/yr; percentile among C rows at the same
  station and |tS difference| <= 3 s with the same criteria; flags: multi (spans > 1 big quake), burst (both events 2024-04..06).
STAGE heal (C, changes 6-7): post-post pairs with both events > 30 d after the M7.0 at stations with both groups: dvv = A_g *
  log10(t2'/t1') through zero (t' = time since the M7.0), weighted Huber; A_G - A_C; family bootstrap and label permutation.
  Guards: c15 vs c8 agreement; CC-vs-lapse slope of each row vs time since the M7.0 (G vs C); magnitude-matched subset
  (mean pair magnitude 2.2-2.8).
STAGE jump (D): exclusive M7.0 pairs (span only the M7.0), family medians at matched stations in post bins 180-365 d and > 1 yr;
  G - C with family bootstrap; 'multi' pairs as a secondary column; per-family values for a dot plot.
v2 (Fable code review 2026-11-30, NO-GO -> fixes 1-11): contamination hi split; common lapse range from windows BEFORE the cc/snr
filter, Tlo = max over G and C of the 85th pct of tS + TLMIN, Thi = min(54 s, 10th pct of record end), stations need both groups;
model adds a per-station log-healing column and network common post/lg terms (J, A are then true G-minus-C contrasts), tS*ramp,
optional G step at the 2022 M6.4 (L reported with and without); refit once on the union of all variant families, regroup in rows();
stations need >= 3 families of each group (also inside bootstrap/permutation draws); synthetic true contrast = 1/sd^2-weighted mean
w over touched rows, recovered L, J, A all reported, plus a common-mode injection (must give ~0); random-date null matched to the
post-date record length, grid from 2011.02; healing = station-specific slopes + one G term; jump relative to the per-station,
per-bin C median; table: rate errors, percentile among C PATH medians, W paths, c15 and 1-2 Hz; p = (1+count)/(1+n); same it
everywhere; weights clip(cc^2/(1-cc^2+0.01), 0, 50); kernel weights before the pool.
Usage: python -I scripts/sci_gap_dvv.py {refit,model,table,heal,jump,source,all} [--procs 8] [--rule fixed_90] [--variant primary|inst|lonm|lonp|ffm]
Outputs data/sci/gap_dvv/"""
import os, sys, json, argparse, importlib.util
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np, pandas as pd
import pyarrow.parquet as pq
from multiprocessing import Pool
from matplotlib.path import Path as MPath

R = '/home/seismic/LFE'; D = f'{R}/data/sci/repeater_coda_all'; O = f'{R}/data/sci/gap_dvv'; os.makedirs(O, exist_ok=True)
spec = importlib.util.spec_from_file_location('sh', f'{R}/scripts/sci_slip_history.py'); sh = importlib.util.module_from_spec(spec); spec.loader.exec_module(sh)
def dyr(t): t = pd.to_datetime(t); return np.asarray(1970 + (t - pd.Timestamp('1970-01-01')) / pd.Timedelta(days=365.25), float)
T7 = float(dyr(pd.Series(['2024-12-05 18:44:21']))[0]); T22 = float(dyr(pd.Series(['2022-12-20 10:34:25']))[0])
QT = dyr(pd.Series(['2010-01-10 00:27:39', '2014-03-10 05:18:13', '2015-01-28 21:08:54', '2019-06-23 03:53:03', '2020-03-09 02:59:09',
                    '2021-12-20 20:10:20', '2022-12-20 10:34:25', '2024-12-05 18:44:21']))
DAY = 1 / 365.25; S0 = 0.03; HK = 1.5
sfac = lambda sep: np.interp(sep, [0, 50, 75, 125], [1.0, 1.0, 1.8, 3.2])
INST = {'BK.HALS', 'BK.JEWT', 'NC.KCPC'}
CC_MIN, SNR_MIN = 0.6, 3.0


# ------------------------------------------------------------------ catalogue, groups, stations
def load_cat():
    C = pd.read_csv(f'{R}/data/sci/repeaters_2008_2026/clusters.csv'); C['ty'] = dyr(C.Time); return C


def groups(C, rule='fixed_90', variant='primary'):
    """G gap, C creeping zone, W west of the gap (west flank, < 125.10 W + shift; descriptive in the table only)."""
    f = C[C[rule] >= 0].groupby(rule).agg(lon=('Longitude', 'median'), lat=('Latitude', 'median'))
    f = f[f.lat.between(40.2, 40.6)]
    sh_ = {'lonm': -0.05, 'lonp': 0.05}.get(variant, 0.0)
    a, b, c = -125.10 + sh_, -124.65 + sh_, -124.45 + sh_
    g = np.where((f.lon >= a) & (f.lon < b), 'G', np.where((f.lon >= b) & (f.lon <= c), 'C', np.where(f.lon < a, 'W', 'x')))
    if variant == 'ffm':
        hull = slip_hull(); ins = hull.contains_points(np.c_[f.lon, f.lat])
        g = np.where(ins, 'G', np.where(g == 'G', 'x', g))           # outside the hull but inside the band -> not used
    f['g'] = g; return f[f.g != 'x']


def groups_union(C, rule):
    """all families any variant uses (refit once, regroup in rows())"""
    idx = set()
    for v in ('primary', 'lonm', 'lonp', 'ffm'): idx |= set(groups(C, rule, v).index)
    return idx


def slip_hull(frac=0.2):
    from scipy.spatial import ConvexHull
    ff = sh.read_fsp(f'{R}/data/faults/ffm/nc75095651_complete_inversion.fsp'); ff = ff[ff.slip_m >= frac * ff.slip_m.max()]
    p = np.c_[ff.lon, ff.lat]; h = ConvexHull(p); return MPath(p[h.vertices])


def stations():
    inv = []
    for fn in ('cha_ncedc.txt', 'cha_iris.txt'):
        x = pd.read_csv(f'{R}/data/sci/repeater_stations/{fn}', sep='|', dtype=str); x.columns = [k.strip().lstrip('#').strip() for k in x.columns]; inv.append(x)
    inv = pd.concat(inv); inv['sta'] = inv.Network.str.strip() + '.' + inv.Station.str.strip()
    return inv.groupby('sta').agg(lat=('Latitude', lambda v: v.astype(float).median()), lon=('Longitude', lambda v: v.astype(float).median()))


# ------------------------------------------------------------------ refit (common absolute lapse range per station)
def robust(G, d, w0, it=8):
    w = w0.copy()
    for _ in range(it):
        sw = np.sqrt(w); m, *_ = np.linalg.lstsq(G * sw[:, None], d * sw, rcond=None)
        r = d - G @ m; s = 1.4826 * np.median(np.abs(r)) + 1e-6; w = w0 * np.minimum(1.0, 1.5 * s / (np.abs(r) + 1e-9))
    return m, r, s, w


def refit(args):
    rule = args.rule; inst = args.variant == 'inst'
    C = load_cat(); U = groups_union(C, rule); F0 = groups(C, rule, 'primary'); fam = C[rule].values
    P = pd.read_parquet(f'{D}/pairs_fit.parquet', columns=['i', 'j', 'sep', 'band', 'tau']); P = P[(P.band == '2-4') & (P.tau == 5.0)].drop_duplicates(['i', 'j'])
    P = P[(P.sep < 100) & (fam[P.i] >= 0) & (fam[P.i] == fam[P.j])].copy(); P['fam'] = fam[P.i]; P = P[P.fam.isin(U)]
    P['g0'] = P.fam.map(F0.g).fillna('x')                # primary grouping, used only to set the common lapse range
    print('pairs by primary group:', P.g0.value_counts().to_dict(), flush=True)
    # other catalogue events inside either record (aftershock contamination)
    Q = sh.load_comcat(); qt = Q.yr.values.astype(float); qm = Q.mag.values; o = np.argsort(qt); qt, qm = qt[o], qm[o]
    def contaminated(ev, tmax):
        t0 = C.ty.values[ev]; m0 = C.Magnitude.values[ev]
        lo = np.searchsorted(qt, t0 + 3.0 / 86400 / 365.25)   # 3 s: skip the event itself (NCEDC vs ComCat origin)
        hi = np.searchsorted(qt, t0 + (tmax + 5) / 86400 / 365.25)
        return np.array([(qm[a:b] >= mm - 1.0).any() for a, b, mm in zip(lo, hi, m0)])
    rows = []
    for band in ('2-4', '1-2'):
        W = pq.read_table(f'{D}/windows.parquet', filters=[('band', '=', band)], columns=['i', 'j', 'sta', 't', 'tl', 'delay_ms', 'cc', 'snr']).to_pandas()
        W = W.merge(P[['i', 'j', 'g0']], on=['i', 'j'])               # only the selected pairs
        W['tS'] = W.t - W.tl
        for tlmin, var in (((8.0, 'c8'), (15.0, 'c15')) if band == '2-4' else ((8.0, 'b12c8'),)):
            for st, ws in W.groupby('sta'):
                if not inst and st in INST: continue
                g = ws.groupby(['i', 'j']).agg(tS=('tS', 'first'), tend=('t', 'max'), grp=('g0', 'first'))   # before the cc/snr filter
                if not ({'G', 'C'} <= set(g.grp)): continue
                Tlo = max(np.percentile(g.tS[g.grp == k] + tlmin, 85) for k in 'GC'); Thi = min(54.0, np.percentile(g.tend, 10))
                if Thi - Tlo < 10: continue
                ok = g.index[(g.tS + tlmin) <= Tlo]
                wf = ws[(ws.cc >= CC_MIN) & (ws.snr >= SNR_MIN) & np.isfinite(ws.delay_ms) & (ws.t >= Tlo) & (ws.t <= Thi)]
                wsel = wf.set_index(['i', 'j']).loc[lambda x: x.index.isin(ok)]
                nkeep = {'G': 0, 'C': 0}
                for (i, j), q in wsel.groupby(level=[0, 1]):
                    if len(q) < 6 or np.ptp(q.t.values) < 8: continue
                    Gm = np.c_[np.ones(len(q)), 10.0 * q.t.values]; w0 = np.clip(q.cc.values ** 2 / (1 - q.cc.values ** 2 + 0.01), 0, 50)
                    m, r, s_, wr = robust(Gm, q.delay_ms.values, w0)
                    sw = np.sqrt(wr); Gw = Gm * sw[:, None]
                    try: cov = np.linalg.inv(Gw.T @ Gw)
                    except np.linalg.LinAlgError: continue
                    s2 = np.sum(wr * r ** 2) / max(1, len(q) - 2)
                    ccs = np.polyfit(q.t.values, q.cc.values, 1)[0]
                    gg = q.g0.iloc[0]; nkeep[gg] = nkeep.get(gg, 0) + 1
                    rows.append(dict(i=i, j=j, sta=st, var=var, dvv=-m[1], dvv_se=np.sqrt(s2 * cov[1, 1]), n_win=len(q), tS=q.tS.iloc[0],
                                     Tlo=Tlo, Thi=Thi, cc_slope=ccs, cc_mean=q.cc.mean()))
                print(f'  {var} {st}: Tlo {Tlo:.1f} Thi {Thi:.1f} kept G {nkeep.get("G", 0)} C {nkeep.get("C", 0)} other {sum(v for k, v in nkeep.items() if k not in "GC")}', flush=True)
            print('refit', var, len(rows), flush=True)
        del W
    X = pd.DataFrame(rows)
    X = X.merge(P[['i', 'j', 'sep', 'fam']], on=['i', 'j'])
    X['ti'] = C.ty.values[X.i]; X['tj'] = C.ty.values[X.j]; X['Mi'] = C.Magnitude.values[X.i]; X['Mj'] = C.Magnitude.values[X.j]
    X['contam'] = contaminated(X.i.values, X.Thi.values) | contaminated(X.j.values, X.Thi.values)
    X['kmr_bad'] = (X.sta == 'NC.KMR') & ((X.ti > 2025.58) | (X.tj > 2025.58))
    H = np.stack([(X.tj.values > q).astype(int) - (X.ti.values > q).astype(int) for q in QT], 1); X['nq'] = (H != 0).sum(1); X['sp7'] = H[:, 7] != 0
    X['sd'] = np.sqrt(X.dvv_se ** 2 + (S0 * sfac(X.sep)) ** 2)
    X.to_parquet(f'{O}/rows_{rule}_{"inst" if inst else "primary"}.parquet')
    print('rows', X.groupby('var').size().to_dict(), 'contam', int(X.contam.sum()), flush=True)


def rows(rule, variant, var='c8', keep=('G', 'C')):
    X = pd.read_parquet(f'{O}/rows_{rule}_{"inst" if variant == "inst" else "primary"}.parquet')
    X = X[(X['var'] == var) & ~X.contam & ~X.kmr_bad & np.isfinite(X.dvv)]
    F = groups(load_cat(), rule, 'primary' if variant == 'inst' else variant)
    X = X[X.fam.isin(F.index)].copy(); X['g'] = X.fam.map(F.g).values
    return X[X.g.isin(keep)].reset_index(drop=True)


def keep_both(X, k=3):
    """stations with >= k families of each of G and C"""
    n = X.groupby(['sta', 'g']).fam.nunique().unstack(fill_value=0)
    ok = n.index[(n.get('G', 0) >= k) & (n.get('C', 0) >= k)]
    return X[X.sta.isin(ok)].reset_index(drop=True)


# ------------------------------------------------------------------ model A: shared station curves + network G-C terms
K1 = float(np.log10(365.25 / 30))                                       # J + K1*A = G minus C at 1 yr after the M7.0
NAMES = ['L_leadup_2yr', 'J_at_30d', 'A_per_decade', 'Jts_per_s', 'Ats_per_s', 'post_all', 'lg_all', 'Lts_per_s', 'G_step_2022']


def nodes_for(qt):
    mon = np.arange(2008.0, 2027.0 + 1e-9, 1 / 12); return np.sort(np.r_[mon, qt, qt + 1e-6])


def interp_rows(N, t):
    k = np.clip(np.searchsorted(N, t) - 1, 0, len(N) - 2); w = np.clip((t - N[k]) / (N[k + 1] - N[k]), 0, 1); return k, w


def lgf(t, tq): post = (t > tq).astype(float); return post, post * np.log10(np.maximum(t - tq, DAY) / (30 * DAY))


def gterms(t, isG, tS, tq, t22, nuis22):
    post, lg = lgf(t, tq); ramp = np.clip((t - t22) / (tq - t22), 0, 1)
    cols = [isG * ramp, isG * post, isG * lg, tS * post, tS * lg, post, lg, tS * ramp]
    if nuis22: cols.append(isG * (t > t22))
    return np.stack(cols, 1)


def fit_model(X, srw, tq=T7, t22=T22, inject=None, it=8, nuis22=False, extra=None, no_ts=False):
    """Shared station curve (monthly nodes, double node at each quake, Huber random walk) + one per-station log-healing column
    (common post-quake healing, Fable code review fix 3) + network terms: G-minus-C lead-up ramp L, jump J (at 30 d) and healing
    A (per decade); S-time covariates on ramp, jump and healing; network common post/lg terms; optional G step at the 2022 M6.4.
    Returns p (NAMES order; G_step_2022 only if nuis22), station curves V, nodes N."""
    qt = QT if tq == T7 else np.sort(np.r_[QT, tq])
    N = nodes_for(qt); K = len(N); DTn = np.diff(N); jump = np.isin(np.round(N[:-1], 9), np.round(qt, 9))
    isd = np.where(jump, 0.02, srw * np.sqrt(np.maximum(DTn, 1e-6) / 0.25))
    LD = np.c_[np.diff(np.eye(K), axis=0), np.zeros(K - 1)]                 # no smoothing on the station log column
    gauge = np.r_[((N >= 2013) & (N < 2019)).astype(float), 0.0]; gauge /= max(gauge.sum(), 1)
    isG = X.wz.values.astype(float) if 'wz' in X.columns else (X.g.values == 'G').astype(float)   # sampling stage: w replaces the G label
    tS = X.tS.values - np.median(X.tS.values)
    Xg = gterms(X.tj.values, isG, tS, tq, t22, nuis22) - gterms(X.ti.values, isG, tS, tq, t22, nuis22)
    if no_ts: Xg = np.delete(Xg, [3, 4, 7], axis=1)                       # drop tS x post, tS x lg, tS x ramp
    if extra is not None: Xg = np.c_[Xg, extra]                          # row-level covariates (source stage)
    ng = Xg.shape[1]
    lgcol = lgf(X.tj.values, tq)[1] - lgf(X.ti.values, tq)[1]
    d = X.dvv.values.copy()
    if inject is not None: d = d + inject
    sd = X.sd.values; st = X.sta.values; ust = np.unique(st); idx = {s_: np.where(st == s_)[0] for s_ in ust}
    w = np.ones(len(d)); wr = {s_: np.ones(K - 1) for s_ in ust}; Gcache = {}
    for s_ in ust:
        ii = idx[s_]; Gs = np.zeros((len(ii), K + 1)); r_ = np.arange(len(ii))
        for t, sg in ((X.tj.values[ii], 1.0), (X.ti.values[ii], -1.0)):
            k, ww = interp_rows(N, t); np.add.at(Gs, (r_, k), sg * (1 - ww)); np.add.at(Gs, (r_, k + 1), sg * ww)
        Gs[:, K] = lgcol[ii]; Gcache[s_] = Gs
    for _ in range(it):
        Ctot = np.zeros((ng, ng)); rtot = np.zeros(ng); cache = {}
        for s_ in ust:
            ii = idx[s_]; Gs = Gcache[s_]; Wv = w[ii] / sd[ii] ** 2
            A_ = Gs.T @ (Gs * Wv[:, None]) + LD.T @ (LD * (wr[s_] / isd ** 2)[:, None]) + 1e4 * np.outer(gauge, gauge) + 1e-9 * np.eye(K + 1)
            B_ = Gs.T @ (Xg[ii] * Wv[:, None]); Cs = Xg[ii].T @ (Xg[ii] * Wv[:, None])
            Ai_B = np.linalg.solve(A_, np.c_[B_, Gs.T @ (Wv * d[ii])])
            Ctot += Cs - B_.T @ Ai_B[:, :ng]; rtot += Xg[ii].T @ (Wv * d[ii]) - B_.T @ Ai_B[:, ng]; cache[s_] = Ai_B
        p = np.linalg.solve(Ctot + 1e-9 * np.eye(ng), rtot)
        res = np.empty(len(d)); V = {}
        for s_ in ust:
            ii = idx[s_]; Ai_B = cache[s_]; v = Ai_B[:, ng] - Ai_B[:, :ng] @ p; V[s_] = v
            res[ii] = d[ii] - Gcache[s_] @ v - Xg[ii] @ p
            zi = np.abs(LD @ v) / isd; wr[s_] = np.where(zi <= HK, 1.0, HK / np.maximum(zi, 1e-12))
        z = np.abs(res / sd); w = np.where(z <= HK, 1.0, HK / np.maximum(z, 1e-12))
    return p, V, N


def cv_srw(X, grid, nf=5):
    Cx = X[X.g == 'C'].reset_index(drop=True); fams = Cx.fam.unique(); rng = np.random.default_rng(0)
    fold = dict(zip(fams, rng.permutation(len(fams)) % nf)); fo = Cx.fam.map(fold).values; sc = []
    for srw in grid:
        s = 0.0
        for k in range(nf):
            tr = Cx[fo != k].reset_index(drop=True); te = Cx[fo == k].reset_index(drop=True)
            if len(te) == 0: continue
            p, V, N = fit_model(tr, srw)
            for st_, q in te.groupby('sta'):
                if st_ not in V: continue
                v = V[st_]; pr = np.interp(q.tj.values, N, v[:-1]) - np.interp(q.ti.values, N, v[:-1]) + v[-1] * (lgf(q.tj.values, T7)[1] - lgf(q.ti.values, T7)[1])
                z = np.abs((q.dvv.values - pr) / q.sd.values); s += np.where(z <= HK, 0.5 * z ** 2, HK * z - 0.5 * HK ** 2).sum()
        sc.append(s)
    return grid[int(np.argmin(sc))], sc


def _boot(a):
    X, srw, seed, kind, nuis22 = a; rng = np.random.default_rng(seed)
    if kind == 'boot':
        parts = []
        for g in ('G', 'C'):
            f = X[X.g == g].fam.unique()
            for fm in rng.choice(f, len(f), replace=True): parts.append(X[X.fam == fm])
        Xb = pd.concat(parts, ignore_index=True)
    else:                                                    # label permutation among families
        f = X.drop_duplicates('fam')[['fam', 'g']]; lab = dict(zip(f.fam, rng.permutation(f.g.values)))
        Xb = X.copy(); Xb['g'] = Xb.fam.map(lab).values
    Xb = keep_both(Xb)
    return fit_model(Xb, srw, nuis22=nuis22)[0][:8]


def _rdate(a):
    X, srw, seed, tstar = a; rng = np.random.default_rng(seed)
    Cx = X[(X.g == 'C') & (X.tj <= tstar + (X.tj.max() - T7))].copy()      # same post-date length as the real record
    f = Cx.fam.unique(); nG = min(X[X.g == 'G'].fam.nunique(), len(f) // 2)
    pg = set(rng.choice(f, nG, replace=False)); Cx['g'] = np.where(Cx.fam.isin(pg), 'G', 'C'); Cx = keep_both(Cx)
    return tstar, fit_model(Cx, srw, tq=tstar, t22=tstar - (T7 - T22))[0][:8]


def kernel_weights(X):
    C = load_cat(); stn = stations(); hull = slip_hull(); lat0 = 40.4; kx = 111.2 * np.cos(np.radians(lat0))
    rng = np.random.default_rng(5); u = rng.uniform(-1, 1, (4000, 2)); u = u[(u ** 2).sum(1) <= 1]
    out = {}
    for (fm, st_, t1), q in X.groupby(['fam', 'sta', 'Thi']):
        s_ = np.array([C.Longitude.values[q.i.iloc[0]], C.Latitude.values[q.i.iloc[0]]]); r = np.array([stn.lon[st_], stn.lat[st_]])
        S_ = np.array([s_[0] * kx, s_[1] * 111.2]); Rr = np.array([r[0] * kx, r[1] * 111.2])
        c = (S_ + Rr) / 2; dvec = Rr - S_; dist = np.linalg.norm(dvec); Lsum = 3.5 * (q.Tlo.iloc[0] + t1) / 2
        a = max(Lsum / 2, dist / 2 + 1); b = np.sqrt(max(a ** 2 - (dist / 2) ** 2, 1.0)); th = np.arctan2(dvec[1], dvec[0])
        P_ = c + np.c_[u[:, 0] * a * np.cos(th) - u[:, 1] * b * np.sin(th), u[:, 0] * a * np.sin(th) + u[:, 1] * b * np.cos(th)]
        inside = hull.contains_points(np.c_[P_[:, 0] / kx, P_[:, 1] / 111.2])
        rs = np.linalg.norm(P_ - S_, axis=1) + 1.0; rr = np.linalg.norm(P_ - Rr, axis=1) + 1.0; wc = 1 / (rs * rr)
        out[(fm, st_, t1)] = (inside.mean(), (wc * inside).sum() / wc.sum())
    k = list(zip(X.fam, X.sta, X.Thi)); return np.array([out[x][0] for x in k]), np.array([out[x][1] for x in k])


def pval(null, obs): null = np.asarray(null); return float((1 + (np.abs(null) >= abs(obs)).sum()) / (1 + len(null)))


def model(args):
    X = keep_both(rows(args.rule, args.variant)); grid = [0.008 * m for m in (0.5, 1, 2, 4, 8)]
    print('model rows', X.g.value_counts().to_dict(), 'families', X.groupby('g').fam.nunique().to_dict(), 'stations', X.sta.nunique(), flush=True)
    srw, sc = cv_srw(X, grid); print('srw', srw, sc, flush=True)
    p, V, N = fit_model(X, srw); p22 = fit_model(X, srw, nuis22=True)[0]
    Xp = keep_both(X[~((X.g == 'G') & (X.tj > T7))]); pp = fit_model(Xp, srw)[0]
    wu, wc = kernel_weights(X)                                           # before the pool (fix 11)
    np.savez(f'{O}/kernel_{args.rule}_{args.variant}.npz', wu=wu, wc=wc)
    syn = {}
    ramp = lambda t: -0.03 * np.clip((t - T22) / (T7 - T22), 0, 1)
    step = lambda t: -0.05 * (t > T7) * np.clip(1 - np.log10(np.maximum((t - T7) / DAY, 1)) / np.log10(365), 0, 1)
    sdw = 1 / X.sd.values ** 2; isG = X.g.values == 'G'
    for wname, wv in (('uniform', wu), ('concentrated', wc), ('common_mode', np.ones(len(X)))):
        for sname, fn in (('ramp', ramp), ('step', step)):
            dsig = fn(X.tj.values) - fn(X.ti.values); touch = dsig != 0
            ps = fit_model(X, srw, inject=wv * dsig)[0]
            wm = lambda m: np.average(wv[m & touch], weights=sdw[m & touch]) if (m & touch).any() else np.nan
            dw = wm(isG) - wm(~isG)
            true = dw * (-0.03 if sname == 'ramp' else -0.05 * (1 - np.log10(30) / np.log10(365)))
            rec = ps - p
            syn[f'{wname}_{sname}'] = dict(dw=float(dw), true_contrast=float(true), rec_L=float(rec[0]), rec_J=float(rec[1]), rec_A=float(rec[2]),
                                          frac=float(rec[0 if sname == 'ramp' else 1] / true) if true else np.nan)
    with Pool(args.procs) as pool:
        B = np.array(pool.map(_boot, [(X, srw, s_, 'boot', False) for s_ in range(200)]))
        Pm = np.array(pool.map(_boot, [(X, srw, 1000 + s_, 'perm', False) for s_ in range(200)]))
        big = sh.load_comcat(); big = big[(big.mag >= 5.5) & (np.hypot((big.longitude + 124.7) * 85.0, (big.latitude - 40.4) * 111.2) <= 100)]; by = big.yr.values
        cand = [t for t in np.arange(2011.02, 2021.9, 0.05) if np.all(np.abs(t - by) > 1.0)]
        rng = np.random.default_rng(9); dates = rng.choice(cand, min(60, len(cand)), replace=False)
        RD = pool.map(_rdate, [(X, srw, 2000 + k, t) for k, t in enumerate(dates)])
    RDp = np.array([x[1] for x in RD]); nm = NAMES[:8]
    S = dict(rule=args.rule, variant=args.variant, srw=srw, cv=sc, n_rows=X.g.value_counts().to_dict(), n_fam=X.groupby('g').fam.nunique().to_dict(),
             n_sta=int(X.sta.nunique()), est=dict(zip(nm, p[:8].tolist())), est_with_G_step_2022=dict(zip(NAMES, p22.tolist())), est_preonly_L=float(pp[0]),
             boot_sd=dict(zip(nm, B.std(0).tolist())), boot_ci=dict(zip(nm, np.percentile(B, [2.5, 97.5], 0).T.tolist())),
             cov_LJA=np.cov(B[:, :3].T).tolist(), perm_p=dict(zip(nm[:3], [pval(Pm[:, k], p[k]) for k in range(3)])),
             rdate_C_only_sd=dict(zip(nm[:3], RDp[:, :3].std(0).tolist())), rdate_n=len(RDp),
             rdate_note='C-only pseudo split, pseudo lead-up window has no quake at its start: noise floor only', synthetic=syn,
             G_minus_C_at_1yr=dict(est=float(p[1] + K1 * p[2]), boot_sd=float((B[:, 1] + K1 * B[:, 2]).std()), boot_ci=np.percentile(B[:, 1] + K1 * B[:, 2], [2.5, 97.5]).tolist(),
                                   perm_p=pval(Pm[:, 1] + K1 * Pm[:, 2], p[1] + K1 * p[2]), rdate_C_only_sd=float((RDp[:, 1] + K1 * RDp[:, 2]).std())),
             note_lg_all='lg_all is collinear with the per-station healing columns: not interpretable')
    json.dump(S, open(f'{O}/model_{args.rule}_{args.variant}.json', 'w'), indent=1, default=float)
    np.savez(f'{O}/model_{args.rule}_{args.variant}.npz', p=p, p22=p22, B=B, Pm=Pm, RD=RDp, N=N, sta=np.array(list(V)), V=np.array(list(V.values())))
    print(json.dumps(S, indent=1, default=float)[:3500])


# ------------------------------------------------------------------ B: single-path lead-up table
def table(args):
    out = []
    for var in ('c8', 'c15', 'b12c8'):
        X = rows(args.rule, args.variant, var, keep=('G', 'C', 'W')); X['span'] = X.tj - X.ti
        clean = (X.ti > T22) & (X.tj < T7) & (X.span >= 0.25); late = (X.tj < T7) & (X.tj >= T7 - 2)
        X['kind'] = np.where(clean, 'clean', np.where(late, 'late', ''))
        X['burst'] = (X.ti >= 2024.25) & (X.tj < 2024.5)
        Y = X[(X.kind != '') & ~X.burst].copy(); Y['rate'] = Y.dvv / Y.span.clip(lower=0.25); Y['rsd'] = Y.sd / Y.span.clip(lower=0.25)
        paths = Y.groupby(['g', 'fam', 'sta']).agg(rate=('rate', 'median'), tS=('tS', 'median'), kinds=('kind', lambda k: '/'.join(sorted(set(k))))).reset_index()
        for (gg, fm, st_), q in Y[Y.g.isin(['G', 'W'])].groupby(['g', 'fam', 'sta']):
            r = q.rate.median(); kk = set(q.kind)
            ref = paths[(paths.g == 'C') & (paths.sta == st_) & (np.abs(paths.tS - q.tS.median()) <= 3) & paths.kinds.apply(lambda s_: bool(kk & set(s_.split('/'))))]
            out.append(dict(var=var, group=gg, fam=fm, sta=st_, kind='/'.join(sorted(kk)), n_pairs=len(q), rate_pct_yr=r, dvv=q.dvv.median(),
                            err_rate=float(np.median(q.rsd) / np.sqrt(len(q))), first=q.ti.min(), last=q.tj.max(), span_med=q.span.median(),
                            sep_med=q.sep.median(), multi=bool((q.nq > 1).any()), tS=q.tS.median(), n_C_paths=len(ref),
                            pct_among_C_paths=float((ref.rate < r).mean() * 100) if len(ref) >= 5 else np.nan))
        print(var, 'burst rows excluded:', int(X.burst.sum()))
    T = pd.DataFrame(out).sort_values(['var', 'last']); T.to_csv(f'{O}/leadup_table_{args.rule}_{args.variant}.csv', index=False)
    print(T[T['var'] == 'c8'].round(4).to_string(index=False))


# ------------------------------------------------------------------ C: healing from post-post pairs (station-matched)
def heal(args):
    out = {}
    for var in ('c8', 'c15'):
        X = rows(args.rule, args.variant, var)
        P = X[(X.ti > T7 + 30 * DAY) & (X.tj > X.ti)].copy()
        P = keep_both(P, 2)
        P['x'] = np.log10((P.tj - T7) / (P.ti - T7)); P['Mbar'] = (P.Mi + P.Mj) / 2
        def est(Q):
            """dvv = sum_s A_s x [sta = s] + dA isG x  (station-specific healing, one G-minus-C term)"""
            if (Q.g == 'G').sum() < 5 or (Q.g == 'C').sum() < 5: return np.nan
            sv = Q.sta.to_numpy(dtype=object); ust = np.unique(sv); Ist = (sv[:, None] == ust[None, :]).astype(float)
            Gm = np.c_[Ist * Q.x.values[:, None], (Q.g == 'G').to_numpy(float) * Q.x.values]
            m, *_ = robust(Gm, Q.dvv.values, 1 / Q.sd.values ** 2); return float(m[-1])
        def est_groups(Q):
            r = {}
            for g in ('G', 'C'):
                q = Q[Q.g == g]
                if len(q) < 5: r[g] = np.nan; continue
                m, *_ = robust(q.x.values[:, None], q.dvv.values, 1 / q.sd.values ** 2); r[g] = float(m[0])
            return r
        dA = est(P); rng = np.random.default_rng(3); B = []; Pm = []
        for b in range(500):
            parts = []
            for g in ('G', 'C'):
                f = P[P.g == g].fam.unique(); parts += [P[P.fam == fm] for fm in rng.choice(f, len(f), replace=True)]
            B.append(est(pd.concat(parts)))
            f = P.drop_duplicates('fam')[['fam', 'g']]; lab = dict(zip(f.fam, rng.permutation(f.g.values))); Q = P.copy(); Q['g'] = Q.fam.map(lab); Pm.append(est(Q))
        dAm = est(P[P.Mbar.between(2.2, 2.8)])
        P['tpost'] = np.log10((P.tj - T7) * 365.25); okc = np.isfinite(P.cc_slope.values)
        ccg = {g: float(np.polyfit(P.tpost[okc & (P.g == g)], P.cc_slope[okc & (P.g == g)], 1)[0]) if (okc & (P.g == g)).sum() > 5 else np.nan for g in ('G', 'C')}
        out[var] = dict(dA_station_matched=dA, A_pooled_by_group=est_groups(P), boot_ci=np.nanpercentile(B, [2.5, 97.5]).tolist(), boot_sd=float(np.nanstd(B)),
                        perm_p=pval([x for x in Pm if np.isfinite(x)], dA), dA_mag_matched=dAm, n_rows=P.g.value_counts().to_dict(),
                        n_fam=P.groupby('g').fam.nunique().to_dict(), n_sta=int(P.sta.nunique()), cc_slope_trend_vs_log_tpost=ccg)
    json.dump(out, open(f'{O}/heal_{args.rule}_{args.variant}.json', 'w'), indent=1, default=float); print(json.dumps(out, indent=1, default=float))


# ------------------------------------------------------------------ D: jump across the M7.0 (bound, station-matched)
def jump(args):
    X = rows(args.rule, args.variant); X['post_d'] = (X.tj - T7) * 365.25
    X = X[(X.ti < T7) & (X.tj > T7)].copy(); X['excl'] = X.nq == 1
    X['bin'] = pd.cut(X.post_d, [180, 365, 1e5], labels=['180-365 d', '>1 yr'])
    res = {}; fams = []
    for lab, sel in (('exclusive', X.excl.values), ('multi_incl', np.ones(len(X), bool))):
        Y = X[sel & X.bin.notna().values].copy()
        cmed = Y[Y.g == 'C'].groupby(['sta', 'bin'], observed=True).dvv.median()        # per-station, per-bin C reference
        Y['rel'] = Y.dvv.values - cmed.reindex(list(zip(Y.sta, Y.bin))).values
        Y = Y[np.isfinite(Y.rel)]
        fm = Y.groupby(['g', 'bin', 'fam'], observed=True).agg(rel=('rel', 'median'), dvv=('dvv', 'median'), n_sta=('sta', 'nunique')).reset_index()
        fams.append(fm.assign(set=lab)); rng = np.random.default_rng(4); r = {}
        for b_ in ('180-365 d', '>1 yr'):
            q = fm[fm.bin == b_]; G_, C_ = q[q.g == 'G'].rel.values, q[q.g == 'C'].rel.values
            if len(G_) == 0 or len(C_) == 0: r[b_] = None; continue
            bs = [np.median(rng.choice(G_, len(G_))) - np.median(rng.choice(C_, len(C_))) for _ in range(2000)]
            r[b_] = dict(G_rel=float(np.median(G_)), C_rel=float(np.median(C_)), diff=float(np.median(G_) - np.median(C_)), ci=np.percentile(bs, [2.5, 97.5]).tolist(), nG=len(G_), nC=len(C_))
        res[lab] = r
    pd.concat(fams).to_csv(f'{O}/jump_families_{args.rule}_{args.variant}.csv', index=False)
    json.dump(res, open(f'{O}/jump_{args.rule}_{args.variant}.json', 'w'), indent=1); print(json.dumps(res, indent=1))


# ------------------------------------------------------------------ source-effect tests (follow-up plan part 1 + Fable review changes 1-5)
VERDICT_RULE = ('These tests can show source effects or bound them; they cannot prove a damage zone. A source effect is indicated if the '
                'G-minus-C contrast at 1 yr or the healing contrast changes by more than its bootstrap sd when the signed magnitude '
                'difference or separation covariates are added, or under magnitude matching / separation < 50 m; otherwise source '
                'effects are bounded by those changes.')


def zone_weights(X, buf_km, C=None, stn=None):
    """kernel weights (uniform, concentrated) of the coda ellipse inside the FFM >= 20 % slip hull buffered by buf_km (map view)"""
    C = load_cat() if C is None else C; stn = stations() if stn is None else stn
    kx = 111.2 * np.cos(np.radians(40.4)); hv = slip_hull().vertices * np.array([kx, 111.2]); hp = MPath(hv)
    segA, segB = hv, np.roll(hv, -1, 0)
    def inzone(Pk):
        ins = hp.contains_points(Pk)
        if buf_km <= 0: return ins
        ab = segB - segA; t = np.clip(((Pk[:, None, :] - segA[None]) * ab[None]).sum(-1) / (ab ** 2).sum(-1)[None], 0, 1)
        dmin = np.linalg.norm(Pk[:, None, :] - (segA[None] + t[..., None] * ab[None]), axis=-1).min(1)
        return ins | (dmin <= buf_km)
    rng = np.random.default_rng(5); u = rng.uniform(-1, 1, (3000, 2)); u = u[(u ** 2).sum(1) <= 1]; out = {}
    for (fm, st_, t1), q in X.groupby(['fam', 'sta', 'Thi']):
        S_ = np.array([C.Longitude.values[q.i.iloc[0]] * kx, C.Latitude.values[q.i.iloc[0]] * 111.2]); Rr = np.array([stn.lon[st_] * kx, stn.lat[st_] * 111.2])
        c = (S_ + Rr) / 2; dvec = Rr - S_; dist = np.linalg.norm(dvec); Lsum = 3.5 * (q.Tlo.iloc[0] + t1) / 2
        a = max(Lsum / 2, dist / 2 + 1); b = np.sqrt(max(a ** 2 - (dist / 2) ** 2, 1.0)); th = np.arctan2(dvec[1], dvec[0])
        P_ = c + np.c_[u[:, 0] * a * np.cos(th) - u[:, 1] * b * np.sin(th), u[:, 0] * a * np.sin(th) + u[:, 1] * b * np.cos(th)]
        ins = inzone(P_); rs = np.linalg.norm(P_ - S_, axis=1) + 1.0; rr = np.linalg.norm(P_ - Rr, axis=1) + 1.0; wc = 1 / (rs * rr)
        out[(fm, st_, t1)] = (ins.mean(), (wc * ins).sum() / wc.sum())
    k = list(zip(X.fam, X.sta, X.Thi)); return np.array([out[x][0] for x in k]), np.array([out[x][1] for x in k])


def _bootx(a):
    X, srw, seed, cols = a; rng = np.random.default_rng(seed); parts = []
    for g in ('G', 'C'):
        f = X[X.g == g].fam.unique()
        for fm in rng.choice(f, len(f), replace=True): parts.append(X[X.fam == fm])
    Xb = keep_both(pd.concat(parts, ignore_index=True))
    return fit_model(Xb, srw, extra=covars(Xb, cols))[0]


def covars(X, cols):
    if not cols: return None
    isG = (X.g.values == 'G').astype(float); dM = (X.Mj - X.Mi).values; sp = X.sep.values / 100.0
    M = {'dM': dM, 'dM_G': dM * isG, 'sep': sp, 'sep_G': sp * isG}
    if 'lk' in X: M['lk'] = X.lk.values
    return np.stack([M[c] for c in cols], 1)


def counts(X):
    sp = X[(X.ti < T7) & (X.tj > T7)]; pp = X[X.ti > T7 + 30 * DAY]
    return dict(G_span_fams=int(sp[sp.g == 'G'].fam.nunique()), G_span_excl_fams=int(sp[(sp.g == 'G') & (sp.nq == 1)].fam.nunique()),
                C_span_fams=int(sp[sp.g == 'C'].fam.nunique()), G_postpost_fams=int(pp[pp.g == 'G'].fam.nunique()), C_postpost_fams=int(pp[pp.g == 'C'].fam.nunique()),
                stations=int(X.sta.nunique()))


def summ(p, B=None):
    d = dict(J30=float(p[1]), G_minus_C_1yr=float(p[1] + K1 * p[2]), A=float(p[2]), L=float(p[0]))
    if B is not None:
        d.update(G_minus_C_1yr_sd=float((B[:, 1] + K1 * B[:, 2]).std()), A_sd=float(B[:, 2].std()), J30_sd=float(B[:, 1].std()))
    return d


def source(args):
    X0 = keep_both(rows(args.rule, args.variant)); srw = json.load(open(f'{O}/model_{args.rule}_{args.variant}.json'))['srw']
    out = dict(verdict_rule=VERDICT_RULE, srw=srw)
    # (a, b) covariates and subsets, each with a 100-draw family bootstrap
    cases = [('base', X0, []), ('cov_dM', X0, ['dM', 'dM_G']), ('cov_sep', X0, ['sep', 'sep_G']), ('cov_dM_sep', X0, ['dM', 'dM_G', 'sep', 'sep_G']),
             ('mag_matched', keep_both(X0[((X0.Mj - X0.Mi).abs() <= 0.3) & ((X0.Mi + X0.Mj) / 2).between(2.2, 2.8)]), []),
             ('sep_lt50', keep_both(X0[X0.sep < 50]), [])]
    with Pool(args.procs) as pool:
        for name, X, cols in cases:
            p = fit_model(X, srw, extra=covars(X, cols))[0]
            B = np.array(pool.map(_bootx, [(X, srw, 500 + s_, cols) for s_ in range(100)]))
            r = summ(p, B); r['counts'] = counts(X)
            if cols: r['covariate_coefs'] = dict(zip(cols, p[-len(cols):].tolist())); r['covariate_sd'] = dict(zip(cols, B[:, -len(cols):].std(0).tolist()))
            out[name] = r; print(name, json.dumps(r, default=float), flush=True)
    # (d) buffer trade-off on M7.0-spanning rows + common-mode consistency check
    C = load_cat(); stn = stations(); sp = (X0.ti < T7) & (X0.tj > T7); w_ = 1 / X0.sd.values ** 2; isG = X0.g.values == 'G'
    Mm = np.load(f'{O}/model_{args.rule}_{args.variant}.npz', allow_pickle=True); pm = Mm['p']
    tS0 = X0.tS - X0.tS.median(); tSg, tSc = float(tS0[isG].mean()), float(tS0[~isG].mean())
    base1 = out['base']['G_minus_C_1yr']; base_own = base1 + (tSg - tSc) * (pm[3] + K1 * pm[4]); tab = []
    out['contrast_1yr_at_own_tS'] = float(base_own); out['tS_mean_offsets'] = dict(G=tSg, C=tSc)
    for buf in (0, 5, 10, 20, 40):
        wu, wc = zone_weights(X0, buf, C, stn)
        for nm_, wv in (('uniform', wu), ('concentrated', wc)):
            mG = np.average(wv[sp & isG], weights=w_[sp & isG]); mC = np.average(wv[sp & ~isG], weights=w_[sp & ~isG]); dw = mG - mC
            drop = base1 / dw if dw > 0 else np.nan; drop_own = base_own / dw if dw > 0 else np.nan
            tab.append(dict(buffer_km=buf, weighting=nm_, w_G=mG, w_C=mC, dw=dw, implied_zone_drop_pct=drop, implied_C_common_mode_pct=drop * mC if np.isfinite(drop) else np.nan,
                            implied_zone_drop_own_tS_pct=drop_own, implied_C_common_mode_own_tS_pct=drop_own * mC if np.isfinite(drop_own) else np.nan))
    out['buffer_tradeoff'] = tab; out['buffer_note'] = 'map view only (depth not modelled); trade-off drop x weight, not a unique size'
    M = np.load(f'{O}/model_{args.rule}_{args.variant}.npz', allow_pickle=True); N, V, sta = M['N'], M['V'], M['sta']; p0 = M['p']
    ta, tb = T7 - 0.1, T7 + 1.0; lga = lgf(np.array([ta]), T7)[1][0]; lgb = lgf(np.array([tb]), T7)[1][0]
    cs = [np.interp(tb, N, v[:-1]) - np.interp(ta, N, v[:-1]) + v[-1] * (lgb - lga) for v in V]
    out['fitted_C_change_T7_to_1yr'] = dict(station_median=float(np.median(cs)) + float(p0[5] + p0[6] * (lgb - lga)) + tSc * float(p0[3] + p0[4] * (lgb - lga)), station_iqr=np.percentile(cs, [25, 75]).tolist(),
                                            note='station curve + per-station log term + network post/lg (lg_all collinear: total only)')
    # (c) per-station contrast vs kernel-predicted weight difference (10 km buffer, concentrated)
    wu, wc = zone_weights(X0, 10, C, stn); X0 = X0.assign(w10=wc)
    S = X0[sp & ((X0.tj - T7) * 365.25 >= 180)].copy(); S['b'] = np.digitize((S.tj - T7) * 365.25, [365]); cm = S[S.g == 'C'].groupby(['sta', 'b']).dvv.median()
    S['rel'] = S.dvv.values - cm.reindex(list(zip(S.sta, S.b))).values; S = S[np.isfinite(S.rel)]
    per = []
    for st_, q in S.groupby('sta'):
        g = q[q.g == 'G'].groupby('fam').rel.median()
        if len(g) == 0 or (q.g == 'C').sum() == 0: continue
        per.append(dict(sta=st_, contrast=float(g.median()), nG=len(g), dw=float(q[q.g == 'G'].w10.mean() - q[q.g == 'C'].w10.mean())))
    per = pd.DataFrame(per); per.to_csv(f'{O}/source_station_contrast_{args.rule}_{args.variant}.csv', index=False)
    wt = per.nG.values; slope = float(np.sum(wt * per.dw * per.contrast) / np.sum(wt * per.dw ** 2)) if len(per) else np.nan
    rng = np.random.default_rng(8); bsl = []
    for _ in range(300):
        fams = S[S.g == 'G'].fam.unique(); pick = pd.Series(rng.choice(fams, len(fams))).value_counts()
        q2 = []
        for st_, q in S.groupby('sta'):
            g = q[q.g == 'G'].groupby('fam').rel.median(); g = g[g.index.isin(pick.index)]
            if len(g) == 0: continue
            g = np.repeat(g.values, pick.reindex(g.index).values); q2.append((np.median(g), len(g), float(q[q.g == 'G'].w10.mean() - q[q.g == 'C'].w10.mean())))
        if q2: a_ = np.array(q2); bsl.append(np.sum(a_[:, 1] * a_[:, 2] * a_[:, 0]) / np.sum(a_[:, 1] * a_[:, 2] ** 2))
    out['station_regression'] = dict(n_sta=len(per), slope_implied_zone_drop=slope, slope_boot_sd=float(np.std(bsl)), bins='post-M7 delay >= 180 d only (as the jump stage)', dw_range=[float(per.dw.min()), float(per.dw.max())] if len(per) else None,
                                     lever_arm_note='kernel-predicted weight difference varies only ~x2 across stations: weak discrimination')
    # (e) early vs late halves of the common window (refit from windows)
    out['halves'] = halves(args, X0, srw)
    json.dump(out, open(f'{O}/source_{args.rule}_{args.variant}.json', 'w'), indent=1, default=float); print(json.dumps(out, indent=1, default=float)[:4000])


def halves(args, X0, srw):
    keys = X0[['i', 'j', 'sta', 'Tlo', 'Thi']].drop_duplicates()
    W = pq.read_table(f'{D}/windows.parquet', filters=[('band', '=', '2-4')], columns=['i', 'j', 'sta', 't', 'delay_ms', 'cc', 'snr']).to_pandas()
    W = W.merge(keys, on=['i', 'j', 'sta']); W = W[(W.cc >= CC_MIN) & (W.snr >= SNR_MIN) & np.isfinite(W.delay_ms) & (W.t >= W.Tlo) & (W.t <= W.Thi)]
    W['mid'] = (W.Tlo + W.Thi) / 2; res = {}; Hs = {}
    for half, sel in (('early', W.t <= W.mid), ('late', W.t > W.mid)):
        rows_ = []
        for (i, j, st_), q in W[sel].groupby(['i', 'j', 'sta']):
            if len(q) < 4 or np.ptp(q.t.values) < 4: continue
            Gm = np.c_[np.ones(len(q)), 10.0 * q.t.values]; w0 = np.clip(q.cc.values ** 2 / (1 - q.cc.values ** 2 + 0.01), 0, 50)
            m, r, s_, wr = robust(Gm, q.delay_ms.values, w0); sw = np.sqrt(wr); Gw = Gm * sw[:, None]
            try: cov = np.linalg.inv(Gw.T @ Gw)
            except np.linalg.LinAlgError: continue
            rows_.append(dict(i=i, j=j, sta=st_, dvv_h=-m[1], se_h=np.sqrt(np.sum(wr * r ** 2) / max(1, len(q) - 2) * cov[1, 1])))
        H = X0.drop(columns=['dvv', 'sd']).merge(pd.DataFrame(rows_), on=['i', 'j', 'sta'])
        H['dvv'] = H.dvv_h; H['sd'] = np.sqrt(H.se_h ** 2 + (S0 * sfac(H.sep)) ** 2); Hs[half] = H
    common = set(zip(Hs['early'].i, Hs['early'].j, Hs['early'].sta)) & set(zip(Hs['late'].i, Hs['late'].j, Hs['late'].sta))
    with Pool(args.procs) as pool:
        for half, H in Hs.items():
            H = keep_both(H[[k in common for k in zip(H.i, H.j, H.sta)]].reset_index(drop=True))
            B = np.array(pool.map(_bootx, [(H, srw, 900 + s_, []) for s_ in range(100)]))
            res[half] = dict(summ(fit_model(H, srw)[0], B), counts=counts(H)); print('half', half, res[half], flush=True)
    res['note'] = 'same (pair, station) rows in both halves'
    return res


# ------------------------------------------------------------------ leakage tests (user 2026-11-30: decide source leakage vs near-source change)
# srcfit sign convention verified 2026-11-30: S delay (j vs i) = dt0 + gs[i] . (dx, dy, dz) with offset = j minus i (slope 1.00, r 0.99).
def leak_dvv(X, tau, gdx):
    """predicted apparent dv/v (%) of each row from the leftover direct-wave delay gdx (ms) decaying in the coda as exp(-(tl-3)/tau),
    fitted over the row's common window [Tlo, Thi] (1.5 s window step) exactly like the data (delay = a + 10 b t, dvv = -b)."""
    out = np.empty(len(X))
    for n, (tlo, thi, ts, g) in enumerate(zip(X.Tlo.values, X.Thi.values, X.tS.values, gdx)):
        t = np.arange(tlo, thi + 1e-6, 1.5); L = g * np.exp(-np.maximum(t - ts - 3.0, 0) / tau)
        out[n] = -np.polyfit(10.0 * t, L, 1)[0]
    return out


def gdx_rows(X):
    T = np.load(f'{R}/data/sci/repeaters_2008_2026/tt3d.npz', allow_pickle=True); sta = list(T['sta'])
    sf = pd.read_csv(f'{R}/data/sci/repeater_coda/srcfit_pairs.csv')[['i', 'j', 'dx_m', 'dy_m', 'dz_m']]
    Y = X.merge(sf, on=['i', 'j'], how='left'); k = np.array([sta.index(x) for x in Y.sta]); g = T['gs'][Y.i.values, k]
    return (g[:, 0] * Y.dx_m.values + g[:, 1] * Y.dy_m.values + g[:, 2] * Y.dz_m.values)       # s/km x m = ms


def segments(args, X0, srw, nseg):
    keys = X0[['i', 'j', 'sta', 'Tlo', 'Thi']].drop_duplicates()
    W = pq.read_table(f'{D}/windows.parquet', filters=[('band', '=', '2-4')], columns=['i', 'j', 'sta', 't', 'tl', 'delay_ms', 'cc', 'snr']).to_pandas()
    W = W.merge(keys, on=['i', 'j', 'sta']); W = W[(W.cc >= CC_MIN) & (W.snr >= SNR_MIN) & np.isfinite(W.delay_ms) & (W.t >= W.Tlo) & (W.t <= W.Thi)]
    W['seg'] = np.minimum(((W.t - W.Tlo) / (W.Thi - W.Tlo) * nseg).astype(int), nseg - 1); Hs = {}
    for sg in range(nseg):
        rows_ = []
        for (i, j, st_), q in W[W.seg == sg].groupby(['i', 'j', 'sta']):
            if len(q) < 3 or np.ptp(q.t.values) < 2.5: continue
            Gm = np.c_[np.ones(len(q)), 10.0 * q.t.values]; w0 = np.clip(q.cc.values ** 2 / (1 - q.cc.values ** 2 + 0.01), 0, 50)
            m, r, s_, wr = robust(Gm, q.delay_ms.values, w0); sw = np.sqrt(wr); Gw = Gm * sw[:, None]
            try: cov = np.linalg.inv(Gw.T @ Gw)
            except np.linalg.LinAlgError: continue
            rows_.append(dict(i=i, j=j, sta=st_, dvv_h=-m[1], se_h=np.sqrt(np.sum(wr * r ** 2) / max(1, len(q) - 2) * cov[1, 1]), tl_mean=q.tl.mean(),
                              t0=q.t.min(), t1=q.t.max()))
        H = X0.drop(columns=['dvv', 'sd']).merge(pd.DataFrame(rows_), on=['i', 'j', 'sta']); H['dvv'] = H.dvv_h
        H['sd'] = np.sqrt(H.se_h ** 2 + (S0 * sfac(H.sep)) ** 2); Hs[sg] = H
    common = set.intersection(*[set(zip(H.i, H.j, H.sta)) for H in Hs.values()]); res = {}
    with Pool(args.procs) as pool:
        for sg, H in Hs.items():
            H = keep_both(H[[k in common for k in zip(H.i, H.j, H.sta)]].reset_index(drop=True))
            B = np.array(pool.map(_bootx, [(H, srw, 1300 + s_, []) for s_ in range(100)]))
            # predicted leakage contrast in this segment (tau 10 s): G minus C mean of the per-row predicted dv/v, M7-spanning rows
            g_ = gdx_rows(H); Hl = H.assign(Tlo=H.t0, Thi=H.t1); lk = leak_dvv(Hl, 10.0, g_); sp = (H.ti < T7) & (H.tj > T7); isG = H.g == 'G'
            res[f'seg{sg}'] = dict(summ(fit_model(H, srw)[0], B), tl_mean_G=float(H.tl_mean[isG].mean()), tl_mean_C=float(H.tl_mean[~isG].mean()), counts=counts(H),
                                   predicted_leak_G_minus_C_spanning=float(np.nanmean(lk[sp & isG]) - np.nanmean(lk[sp & ~isG])))
            print('segment', sg, res[f'seg{sg}'], flush=True)
    return res


def leak(args):
    X0 = keep_both(rows(args.rule, args.variant)); srw = json.load(open(f'{O}/model_{args.rule}_{args.variant}.json'))['srw']
    out = dict(sign_convention='S delay = dt0 + gs . (j - i offset); verified slope 1.00, r 0.99')
    g = gdx_rows(X0); X0 = X0.assign(gdx=g); sp = (X0.ti < T7) & (X0.tj > T7); isG = X0.g == 'G'
    out['gdx_ms_spanning'] = dict(G_median=float(np.median(g[sp & isG])), C_median=float(np.median(g[sp & ~isG])),
                                  G_frac_positive=float((g[sp & isG] > 0).mean()), C_frac_positive=float((g[sp & ~isG] > 0).mean()))
    with Pool(args.procs) as pool:
        # (1) physical leakage covariate (coefficient free; ~1 if the contrast were leakage) and fixed subtraction
        for tau in (5.0, 10.0, 20.0, 40.0):
            lk = leak_dvv(X0, tau, g); Xa = X0.assign(lk=lk)
            p1 = fit_model(Xa, srw, extra=lk[:, None])[0]
            B1 = np.array(pool.map(_bootx, [(Xa, srw, 1400 + s_, ['lk']) for s_ in range(100)]))
            Xs = Xa.assign(dvv=Xa.dvv - Xa.lk); p2 = fit_model(Xs, srw)[0]
            B = np.array(pool.map(_bootx, [(Xs, srw, 1500 + s_, []) for s_ in range(100)]))
            out[f'leak_tau{int(tau)}'] = dict(pred_leak_G_minus_C_spanning=float(lk[sp & isG].mean() - lk[sp & ~isG].mean()),
                                              covariate_model=dict(summ(p1, B1), leak_coef=float(p1[-1]), leak_coef_sd=float(B1[:, -1].std())), subtracted=summ(p2, B))
            print('tau', tau, out[f'leak_tau{int(tau)}'], flush=True)
        # (2) existing per-station coda fits with a decaying source-leak term (c8d5, c8d10) vs plain c8, same (pair, station) keys
        SF = pd.read_parquet(f'{D}/station_fit.parquet'); SF = SF[(SF.band == '2-4') & np.isfinite(SF.dvv)]
        ck = set.intersection(*[set(zip(*[SF[SF['var'] == v_][c] for c in ('i', 'j', 'sta')])) for v_ in ('c8', 'c8d5', 'c8d10')])
        SF = SF[[k in ck for k in zip(SF.i, SF.j, SF.sta)]]; out['stationfit_note'] = 'S+8 s to record end (not the common window); same keys for c8, c8d5, c8d10'
        for var in ('c8', 'c8d5', 'c8d10'):
            v = SF[SF['var'] == var][['i', 'j', 'sta', 'dvv', 'dvv_se']].rename(columns={'dvv': 'dv2', 'dvv_se': 'se2'})
            Xv = X0.merge(v, on=['i', 'j', 'sta']); Xv = Xv[np.isfinite(Xv.dv2)].assign(dvv=lambda d: d.dv2, sd=lambda d: np.sqrt(d.se2 ** 2 + (S0 * sfac(d.sep)) ** 2))
            Xv = keep_both(Xv.reset_index(drop=True)); B = np.array(pool.map(_bootx, [(Xv, srw, 1700 + s_, []) for s_ in range(100)]))
            out[f'stationfit_{var}'] = dict(summ(fit_model(Xv, srw)[0], B), counts=counts(Xv)); print(var, out[f'stationfit_{var}'], flush=True)
        # (4) separation < 75 m
        X75 = keep_both(X0[X0.sep < 75]); B = np.array(pool.map(_bootx, [(X75, srw, 1900 + s_, []) for s_ in range(100)]))
        out['sep_lt75'] = dict(summ(fit_model(X75, srw)[0], B), counts=counts(X75)); print('sep75', out['sep_lt75'], flush=True)
    # (3) lapse shape: thirds of the common window, same rows, with the predicted leakage per third
    out['thirds'] = segments(args, X0.drop(columns=['gdx']), srw, 3)
    json.dump(out, open(f'{O}/leak_{args.rule}_{args.variant}.json', 'w'), indent=1, default=float); print(json.dumps(out, indent=1, default=float)[:4000])


# ------------------------------------------------------------------ sampling fraction (plan plans/gap_dvv_sampling_plan.md + Fable review changes 1-9)
# 3-D diffusion sensitivity kernel (Pacheco & Snieder 2005) with an image source for the free surface; w = path fraction of coda
# sensitivity inside a slab (half-thickness b) around the FFM subfaults with slip >= 20 % of peak; zone coefficients are dv/v
# inside the slab; reported also as dv/v x width (% km). w mostly tracks along-strike source position and S time (review), so the
# fits are run with and without the tS terms; zone shifts are a resolution profile; significance from family-w permutation.
KXs = 111.2 * np.cos(np.radians(40.4)); KYs = 111.2; STK = np.radians(96.0)
ES = np.array([np.sin(STK), np.cos(STK)]); EN = np.array([np.cos(STK), -np.sin(STK)])


def zone_pts(b, shift=(0.0, 0.0, 0.0), npt=40, seed=1):
    ff = sh.read_fsp(f'{R}/data/faults/ffm/nc75095651_complete_inversion.fsp'); pk = ff.slip_m.max(); ff = ff[ff.slip_m >= 0.2 * pk]
    c = np.c_[ff.lon * KXs, ff.lat * KYs, ff.z]; u = np.random.default_rng(seed).uniform(-1, 1, (len(c), npt, 3))
    # FSP header says 'center' but the shallowest row z equals Htop (0.41 km): z is taken as the top edge, centre = z + 1.2 km
    P = c[:, None, :].repeat(npt, 1).astype(float); P[:, :, :2] += u[:, :, [0]] * 1.2 * ES + u[:, :, [2]] * b * EN; P[:, :, 2] += 1.2 + u[:, :, 1] * 1.2
    P = P.reshape(-1, 3) + np.array(shift); P[:, 2] = np.abs(P[:, 2]); return P, 2.4 * 2.4 * 2 * b / npt


def kfrac(P, dV, s, r, ts, D, reg=0.3):
    R1 = np.linalg.norm(P - s, axis=1); R2 = np.linalg.norm(P - r, axis=1); Rr = np.linalg.norm(s - r)
    R1i = np.linalg.norm(P - s * np.array([1, 1, -1]), axis=1); out = 0.0
    for t in ts:
        out += (((1 / (R1 + reg) + 1 / (R2 + reg)) * np.exp(-((R1 + R2) ** 2 - Rr ** 2) / (4 * D * t)) + (1 / (R1i + reg) + 1 / (R2 + reg)) * np.exp(-((R1i + R2) ** 2 - Rr ** 2) / (4 * D * t)))
                / (4 * np.pi * D)).sum() * dV / t
    return out / len(ts)


def check_norm(D=35.0, t=40.0):
    """integral over z >= 0 of the image-source kernel must equal t (fraction 1)"""
    g = np.arange(-300, 300.1, 3.0); zz = np.arange(0.0, 300.1, 3.0); X_, Y_, Z_ = np.meshgrid(g, g, zz, indexing='ij')
    P = np.c_[X_.ravel(), Y_.ravel(), Z_.ravel() + 1.5]; return kfrac(P, 27.0, np.array([0.0, 0.0, 10.0]), np.array([60.0, 0.0, 0.0]), [t], D)


def path_w(X, P, dV, lstar, dz=0.0, rule='fixed_90'):
    C = load_cat(); stn = stations(); F = C[C[rule] >= 0].groupby(rule).agg(lon=('Longitude', 'median'), lat=('Latitude', 'median'), z=('depth', 'median'))
    D = 3.5 * lstar / 3; out = {}
    for (fm, st_), q in X.groupby(['fam', 'sta']):
        f = F.loc[fm]; s_ = np.array([f.lon * KXs, f.lat * KYs, max(f.z + dz, 0.0)]); r = np.array([stn.lon[st_] * KXs, stn.lat[st_] * KYs, 0.0])
        out[(fm, st_)] = kfrac(P, dV, s_, r, np.arange(q.Tlo.iloc[0], q.Thi.iloc[0] + 1e-6, 3.0), D)
    return np.array([out[k] for k in zip(X.fam, X.sta)])


def _bootw(a):
    X, srw, seed, kind, no_ts = a; rng = np.random.default_rng(seed)
    if kind == 'boot':
        parts = []
        for g in ('G', 'C'):
            f = X[X.g == g].fam.unique()
            for fm in rng.choice(f, len(f), replace=True): parts.append(X[X.fam == fm])
        Xb = keep_both(pd.concat(parts, ignore_index=True))
    else:                                    # family-w permutation: swap the families' overall sampling level, keep their station pattern
        m = X.groupby('fam').wz.mean(); perm = dict(zip(m.index, rng.permutation(m.values)))
        Xb = X.assign(wz=X.wz.values / X.fam.map(m).values * X.fam.map(perm).values)
    return fit_model(Xb, srw, no_ts=no_ts)[0]


def wsumm(p, B, b, no_ts):
    k = 1.085468969886672; z1 = p[1] + k * p[2]; d = dict(Jz30=float(p[1]), Az=float(p[2]), Lz=float(p[0]), zone_1yr=float(z1), zone_1yr_x_width_pct_km=float(z1 * 2 * b))
    if B is not None:
        zb = B[:, 1] + k * B[:, 2]; d.update(zone_1yr_sd=float(zb.std()), zone_1yr_ci=np.percentile(zb, [2.5, 97.5]).tolist(), Az_sd=float(B[:, 2].std()))
        if not no_ts: d['corr_zone1yr_vs_tSpost'] = float(np.corrcoef(zb, B[:, 3])[0, 1])
    return d


def sampling(args):
    X0 = keep_both(rows(args.rule, args.variant)); srw = json.load(open(f'{O}/model_{args.rule}_{args.variant}.json'))['srw']
    out = dict(norm_check_fraction=float(check_norm()), note='coefficients = dv/v inside the slab (%); w fraction 0-1; l*=100 km outside the diffusion regime; no ballistic causality cut; surface-wave coda ignored; FSP z taken as top edge')
    print('kernel normalisation (must be ~1):', out['norm_check_fraction'], flush=True)
    W = {}
    for b in (3.0, 5.0):
        P, dV = zone_pts(b)
        for ls in (10, 30, 100):
            W[(b, ls)] = path_w(X0, P, dV, ls, rule=args.rule); print('w', b, ls, np.median(W[(b, ls)]), flush=True)
    P, dV = zone_pts(3.0); W['dz+3'] = path_w(X0, P, dV, 30, 3.0, args.rule); W['dz-3'] = path_w(X0, P, dV, 30, -3.0, args.rule)
    out['source_depth_stability_corr'] = dict(plus3=float(np.corrcoef(W[(3.0, 30)], W['dz+3'])[0, 1]), minus3=float(np.corrcoef(W[(3.0, 30)], W['dz-3'])[0, 1]))
    sp = (X0.ti < T7) & (X0.tj > T7); isG = X0.g == 'G'; dep = load_cat().pipe(lambda C: C[C.fixed_90 >= 0].groupby('fixed_90').depth.median())
    X0['fdep'] = X0.fam.map(dep).values
    wp = W[(3.0, 30)]
    out['w_distribution_primary'] = {k: np.percentile(wp[m], [5, 50, 95]).tolist() for k, m in
                                     (('G_shallow', isG & (X0.fdep < 15)), ('G_deep', isG & (X0.fdep >= 15)), ('C', ~isG))}
    fam_w = pd.Series(wp, index=X0.index).groupby(X0.fam).mean()
    out['spanning_G_family_w'] = {int(f): float(fam_w[f]) for f in X0[sp & isG].fam.unique()}
    wc_ = wp - pd.Series(wp).groupby(X0.sta.values).transform('mean').values                    # centred within station
    lev = pd.Series((wc_ ** 2 / X0.sd.values ** 2)[sp.values]).groupby(X0.fam.values[sp.values]).sum().sort_values(ascending=False)
    out['leverage_top_share'] = dict(top5=float(lev.iloc[:5].sum() / lev.sum()), top10=float(lev.iloc[:10].sum() / lev.sum()), top5_fams=[int(x) for x in lev.index[:5]])
    res = {}
    with Pool(args.procs) as pool:
        for key, wv in W.items():
            if not isinstance(key, tuple): continue
            b, ls = key; X = X0.assign(wz=wv); mw = float(wv[(X0.ti < T7) & (X0.tj > T7)].mean())
            for no_ts in (False, True):
                prim = (key == (3.0, 30))
                p = fit_model(X, srw, no_ts=no_ts)[0]
                B = np.array(pool.map(_bootw, [(X, srw, 2100 + s_, 'boot', no_ts) for s_ in range(200 if prim else 60)]))
                r = wsumm(p, B, b, no_ts); r['apparent_1yr_at_mean_spanning_w'] = r['zone_1yr'] * mw
                if prim:
                    Pm = np.array(pool.map(_bootw, [(X, srw, 2400 + s_, 'perm', no_ts) for s_ in range(200)]))
                    r['perm_p_zone_1yr'] = pval(Pm[:, 1] + K1 * Pm[:, 2], p[1] + K1 * p[2]); r['perm_p_Az'] = pval(Pm[:, 2], p[2])
                res[f'b{int(b)}_l{ls}_{"noTS" if no_ts else "withTS"}'] = r; print(f'b{b} l{ls} noTS={no_ts}', r, flush=True)
    out['fits'] = res
    # zone shifts along strike and in depth: resolution profile (primary kernel, with tS terms) + joint fit with -20 km and +15 km depth shifts
    prof = {}; WS = {}
    for name, sh_ in [(f'strike{d:+d}', (d * ES[0], d * ES[1], 0.0)) for d in (-60, -40, -20, 20, 40, 60)] + [('depth+15', (0.0, 0.0, 15.0))]:
        P, dV = zone_pts(3.0, sh_); WS[name] = path_w(X0, P, dV, 30, rule=args.rule)
        p = fit_model(X0.assign(wz=WS[name]), srw)[0]; mws = float(WS[name][sp].mean())
        prof[name] = dict(zone_1yr=float(p[1] + K1 * p[2]), apparent_1yr=float((p[1] + K1 * p[2]) * mws), mean_w_spanning=mws, corr_with_real_w=float(np.corrcoef(WS[name], wp)[0, 1]))
    p_r = fit_model(X0.assign(wz=wp), srw)[0]; prof['real'] = dict(zone_1yr=float(p_r[1] + K1 * p_r[2]), apparent_1yr=float((p_r[1] + K1 * p_r[2]) * wp[sp].mean()), mean_w_spanning=float(wp[sp].mean()))
    out['shift_profile'] = prof
    Xj = X0.assign(wz=wp); ex = []
    for name in ('strike-20', 'depth+15'):
        ws = WS[name]; post = lambda t: (t > T7).astype(float); lgx = lambda t: lgf(t, T7)[1]
        ex += [ws * (post(X0.tj.values) - post(X0.ti.values)), ws * (lgx(X0.tj.values) - lgx(X0.ti.values))]
    pj = fit_model(Xj, srw, extra=np.stack(ex, 1))[0]
    out['joint_real_and_shifts'] = dict(real_zone_1yr=float(pj[1] + K1 * pj[2]), shift_terms=pj[-4:].tolist(), note='extra = [strike-20 post, lg, depth+15 post, lg]')
    # synthetic recovery (primary kernel): each injection's zone coefficient minus the real fit's
    X = X0.assign(wz=wp); p0 = fit_model(X, srw)[0]; syn = {}
    step = lambda t: (t > T7) * np.clip(1 - np.log10(np.maximum((t - T7) / DAY, 1)) / np.log10(3 * 365.25), 0, 1)
    for nm_, sig in (('zone_-0.5pct_same_kernel', -0.5 * wp), ('zone_-0.5pct_kernel_l10', -0.5 * W[(3.0, 10)]), ('zone_-0.5pct_kernel_l100', -0.5 * W[(3.0, 100)]),
                     ('tS_proportional_post', -0.002 * (X0.tS.values - np.median(X0.tS.values))), ('G_label_step_-0.035', -0.035 * isG.values.astype(float)), ('zero', 0 * wp)):
        dsig = sig * (step(X0.tj.values) - step(X0.ti.values)); ps = fit_model(X, srw, inject=dsig)[0] - p0
        syn[nm_] = dict(rec_zone_1yr=float(ps[1] + K1 * ps[2]), rec_Jz30=float(ps[1]), rec_Az=float(ps[2]), true_Az=(0.164 if nm_.startswith('zone') else None), true_zone_1yr=(-0.5 * (1 - np.log10(365.25) / np.log10(3 * 365.25)) if nm_.startswith('zone') else None))
    out['synthetic'] = syn
    # label checks: shallow G (< 15 km) vs C and deep G (>= 15 km) vs C with the label model
    for nm_, m in (('shallowG_vs_C', ~(isG & (X0.fdep >= 15))), ('deepG_vs_C', ~(isG & (X0.fdep < 15)))):
        Xl = keep_both(X0[m.values]); pl = fit_model(Xl, srw)[0]
        with Pool(args.procs) as pool: Bl = np.array(pool.map(_bootx, [(Xl, srw, 2700 + s_, []) for s_ in range(100)]))
        out[nm_] = dict(summ(pl, Bl), counts=counts(Xl)); print(nm_, out[nm_], flush=True)
    pd.DataFrame({'fam': X0.fam, 'sta': X0.sta, 'g': X0.g, 'fdep': X0.fdep, **{f'w_b{int(k[0])}_l{k[1]}': v for k, v in W.items() if isinstance(k, tuple)}}).drop_duplicates(['fam', 'sta']).to_parquet(f'{O}/sampling_w_paths.parquet')
    json.dump(out, open(f'{O}/sampling_{args.rule}_{args.variant}.json', 'w'), indent=1, default=float); print(json.dumps(out, indent=1, default=float)[:5000])


# ------------------------------------------------------------------ deep-gap healing (plan plans/deep_gap_healing_plan.md + Fable review changes 1-8)
# PRIMARY (one number): Gd - C healing per decade of time since the M7.0, station-matched, post-post pairs > 30 d. Gd = gap families
# with median depth >= 15 km; the definition was chosen after seeing the data (stated in the output). Everything else is secondary.
def dgroups(X, thr=15.0, rule='fixed_90'):
    C = load_cat(); dep = C[C[rule] >= 0].groupby(rule).depth.median(); first = C[C[rule] >= 0].groupby(rule).ty.min()
    X = X.copy(); X['fdep'] = X.fam.map(dep).values; X['born_post'] = (X.fam.map(first).values > T7)
    X['grp'] = np.where(X.g == 'G', np.where(X.fdep >= thr, 'Gd', 'Gs'), np.where(X.fdep >= thr, 'Cd', 'Cs')); return X


def post_pairs(X, mind=30):
    P = X[(X.ti > T7 + mind * DAY) & (X.tj > X.ti)].copy(); P['x'] = np.log10((P.tj - T7) / (P.ti - T7)); return P.reset_index(drop=True)


def heal_fit(Q, terms, cov=None, famw=False):
    """dvv = sum_s A_s x [sta = s] + sum_k b_k x [term_k] (+ covariates); robust weighted LS. terms: dict name -> boolean mask."""
    sv = Q.sta.to_numpy(dtype=object); ust = np.unique(sv); I = (sv[:, None] == ust[None, :]).astype(float)
    cols = [I * Q.x.values[:, None]] + [(m.astype(float) * Q.x.values)[:, None] for m in terms.values()]
    if cov is not None: cols.append(cov)
    Gm = np.concatenate(cols, 1); w = 1 / Q.sd.values ** 2
    if famw:                                               # equal total weight per family
        tot = pd.Series(w).groupby(Q.fam.values).transform('sum').values; w = w / tot
    m, *_ = robust(Gm, Q.dvv.values, w / w.mean()); k = len(ust)
    return dict(zip(terms.keys(), m[k:k + len(terms)].tolist()))


def boot_heal(P, terms_fn, n, seed, cov_fn=None, famw=False, groups=('Gd', 'Gs', 'Cd', 'Cs')):
    rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        parts = []
        for g in groups:
            f = P[P.grp == g].fam.unique()
            if len(f): parts += [P[P.fam == fm] for fm in rng.choice(f, len(f), replace=True)]
        Q = pd.concat(parts, ignore_index=True)
        try: out.append(heal_fit(Q, terms_fn(Q), cov_fn(Q) if cov_fn else None, famw))
        except Exception: pass
    return pd.DataFrame(out)


def ci(B, k):
    if len(B) == 0 or k not in B: return None
    v = B[k].dropna(); return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) > 10 else None


def deepheal(args):
    out = dict(primary='Gd - C healing per decade (station-matched, post-post pairs > 30 d); Gd defined after seeing the data',
               multiplicity='secondary results: ~25 numbers; none is claimed on its own at p ~ 0.05')
    X = dgroups(rows(args.rule, args.variant), rule=args.rule); P = post_pairs(X)
    keep = set(P[P.grp.isin(['Cs', 'Cd'])].sta) & set(P[P.grp.isin(['Gs', 'Gd'])].sta); P = P[P.sta.isin(keep)].reset_index(drop=True)
    out['counts'] = P.groupby('grp').agg(rows=('dvv', 'size'), fams=('fam', 'nunique')).to_dict()
    T1 = lambda Q: {'Gd_minus_C': (Q.grp == 'Gd').values, 'Gs_minus_C': (Q.grp == 'Gs').values}
    est = heal_fit(P, T1(P)); B = boot_heal(P, T1, 1000, 11)
    rng = np.random.default_rng(12); Pm = []
    sub = P[P.grp.isin(['Gd', 'Cs', 'Cd'])].reset_index(drop=True); f = sub.drop_duplicates('fam')[['fam', 'grp']]
    for _ in range(1000):
        lab = dict(zip(f.fam, rng.permutation(np.where(f.grp == 'Gd', 'Gd', 'C')))); Q = sub.assign(grp=sub.fam.map(lab).values)
        Pm.append(heal_fit(Q, {'Gd_minus_C': (Q.grp == 'Gd').values})['Gd_minus_C'])
    obs_sub = heal_fit(sub, {'Gd_minus_C': (sub.grp == 'Gd').values})['Gd_minus_C']
    out['PRIMARY_Gd_minus_C'] = dict(est=est['Gd_minus_C'], ci=ci(B, 'Gd_minus_C'), n_boot_ok=len(B), perm_est_GdC_rows_only=obs_sub, perm_p_vs_C=pval(Pm, obs_sub))
    out['Gs_minus_C'] = dict(est=est['Gs_minus_C'], ci=ci(B, 'Gs_minus_C'))
    # leverage and effective sample size
    w = 1 / P.sd.values ** 2; gd = P.grp.values == 'Gd'
    lev = pd.Series((w * P.x.values ** 2)[gd]).groupby(P.fam.values[gd]).sum(); lev = (lev / lev.sum()).sort_values(ascending=False)
    npairs = P[gd].groupby('fam')[['i', 'j']].apply(lambda d: len(d.drop_duplicates()))
    out['Gd_leverage'] = {int(k): dict(share=float(v), n_pairs=int(npairs[k])) for k, v in lev.items()}
    out['Gd_effective_families'] = float(1 / (lev ** 2).sum())
    multi = set(npairs[npairs >= 2].index); Pm2 = P[(P.grp != 'Gd') | P.fam.isin(multi)].reset_index(drop=True)
    out['variant_Gd_families_ge2_pairs'] = dict(est=heal_fit(Pm2, T1(Pm2))['Gd_minus_C'], n_fams=len(multi))
    out['variant_equal_family_weight'] = dict(est=heal_fit(P, T1(P), famw=True)['Gd_minus_C'], ci=ci(boot_heal(P, T1, 300, 13, famw=True), 'Gd_minus_C'))
    dd = {}
    for k in P[P.grp == 'Gd'].fam.unique():
        Q = P[P.fam != k].reset_index(drop=True); dd[int(k)] = heal_fit(Q, T1(Q))['Gd_minus_C']
    out['delete_one_Gd_family'] = dd
    # (1) depth controls
    T2 = lambda Q: {g: (Q.grp == g).values for g in ('Gd', 'Gs', 'Cd')}          # relative to Cs
    e2 = heal_fit(P, T2(P)); B2 = boot_heal(P, T2, 1000, 14)
    for nm_, a, b in (('Gd_minus_Cd', 'Gd', 'Cd'), ('Cd_minus_Cs', 'Cd', None), ('Gd_minus_Cs', 'Gd', None), ('Gs_minus_Cs', 'Gs', None)):
        v = e2[a] - (e2[b] if b else 0.0); bv = B2[a] - (B2[b] if b else 0.0)
        out[nm_] = dict(est=float(v), ci=[float(np.nanpercentile(bv, 2.5)), float(np.nanpercentile(bv, 97.5))])
    zc = lambda Q: ((Q.fdep.values - 15.0) / 10.0)
    def fit3(Q):
        sv = Q.sta.to_numpy(dtype=object); ust = np.unique(sv); I = (sv[:, None] == ust[None, :]).astype(float)
        Gm = np.c_[I * Q.x.values[:, None], zc(Q) * Q.x.values, (Q.g.values == 'G') * Q.x.values]; m, *_ = robust(Gm, Q.dvv.values, 1 / Q.sd.values ** 2 / np.mean(1 / Q.sd.values ** 2))
        return dict(depth_per_10km=float(m[-2]), gap=float(m[-1]))
    e3 = fit3(P); rng = np.random.default_rng(15); b3 = []
    for _ in range(500):
        parts = []
        for g in ('Gd', 'Gs', 'Cd', 'Cs'):
            ff_ = P[P.grp == g].fam.unique(); parts += [P[P.fam == fm] for fm in rng.choice(ff_, len(ff_), replace=True)]
        b3.append(fit3(pd.concat(parts, ignore_index=True)))
    b3 = pd.DataFrame(b3); out['continuous_depth'] = dict(est=e3, ci={k: ci(b3, k) for k in e3})
    for thr in (12.0, 18.0):
        Pt = dgroups(rows(args.rule, args.variant), thr, args.rule).pipe(post_pairs); Pt = Pt[Pt.sta.isin(keep)].reset_index(drop=True)
        out[f'threshold_{int(thr)}km'] = dict(est=heal_fit(Pt, T1(Pt))['Gd_minus_C'], n_Gd=int(Pt[Pt.grp == 'Gd'].fam.nunique()))
    # (2) age control: post-M7-born vs pre-existing families within Gs and within C
    for g_, mask in (('Gs', P.grp == 'Gs'), ('C', P.grp.isin(['Cs', 'Cd'])), ('Gd', P.grp == 'Gd')):
        Q = P[mask].reset_index(drop=True)                         # within one group: station slopes absorb the group level
        if Q.born_post.nunique() < 2: out[f'age_{g_}'] = 'only one age class'; continue
        out[f'age_{g_}'] = dict(est=heal_fit(Q, {'born_post_minus_pre': Q.born_post.values})['born_post_minus_pre'],
                                n_born_post=int(Q[Q.born_post].fam.nunique()), n_pre=int(Q[~Q.born_post].fam.nunique()))
    out['Gd_born_post_families'] = int(P[(P.grp == 'Gd') & P.born_post].fam.nunique())
    # (3) slip rate (NJ from clusters.csv fixed_90 magnitudes; first event of a family contributes 0) vs per-family healing slope
    C = load_cat(); cf = C[C[args.rule] >= 0].sort_values('ty'); cf['rep'] = cf.duplicated(args.rule)
    cf['slip'] = np.where(cf.rep, slip_nj(cf.Magnitude.values), 0.0); po = cf[cf.ty > T7]
    first = po.groupby(args.rule).head(1); po = po[~po.index.isin(first[first.rep].index)]   # slip of the first post-M7 repeat accumulated before the M7.0
    rate = po.groupby(args.rule).slip.sum() / (C.ty.max() - T7); fam_sl = []                # common end date
    for fm, q in P.groupby('fam'):
        if len(q) < 3: continue
        m, *_ = robust(q.x.values[:, None], q.dvv.values, 1 / q.sd.values ** 2); fam_sl.append(dict(fam=fm, grp=q.grp.iloc[0], slope=float(m[0]), n=len(q), slip_rate=float(rate.get(fm, 0.0))))
    FS = pd.DataFrame(fam_sl); FS.to_csv(f'{O}/deepheal_family_slopes.csv', index=False)
    if len(FS) > 5:
        A_ = np.c_[np.ones(len(FS)), FS.slip_rate]; ww = np.sqrt(FS.n.values); m, *_ = np.linalg.lstsq(A_ * ww[:, None], FS.slope.values * ww, rcond=None)
        rng = np.random.default_rng(16); bs = []
        for _ in range(1000):
            k = rng.integers(0, len(FS), len(FS)); mb, *_ = np.linalg.lstsq(A_[k] * ww[k, None], FS.slope.values[k] * ww[k], rcond=None); bs.append(mb[1])
        out['between_family_slope_vs_sliprate'] = dict(slope_per_cm_yr=float(m[1]), ci=np.percentile(bs, [2.5, 97.5]).tolist(), n_fams=len(FS),
                                                       note='per-family slopes not station-matched; slip rate = post-M7 NJ slip (first repeat of pre-existing families excluded) / common span')
    gd_ = P[P.grp == 'Gd']
    if len(gd_) > 5:
        def cum(fm, t): q = po[(po[args.rule] == fm) & (po.ty <= t)]; return q.slip.sum()
        ds = np.array([cum(fm, b) - cum(fm, a) for fm, a, b in zip(gd_.fam, gd_.ti, gd_.tj)]); lt = (gd_.tj - gd_.ti).values
        Z = np.c_[gd_.x.values, ds, lt]; out['Gd_regressor_collinearity'] = dict(corr=np.corrcoef(Z.T).round(3).tolist(), order=['log-time x', 'dslip', 'linear dt'])
    # (4) early vs late half of the common window (same rows), healing per half
    halves_ = {}
    keys = P[['i', 'j', 'sta', 'Tlo', 'Thi']].drop_duplicates()
    Wn = pq.read_table(f'{D}/windows.parquet', filters=[('band', '=', '2-4')], columns=['i', 'j', 'sta', 't', 'delay_ms', 'cc', 'snr']).to_pandas().merge(keys, on=['i', 'j', 'sta'])
    Wn = Wn[(Wn.cc >= CC_MIN) & (Wn.snr >= SNR_MIN) & np.isfinite(Wn.delay_ms) & (Wn.t >= Wn.Tlo) & (Wn.t <= Wn.Thi)]; Wn['mid'] = (Wn.Tlo + Wn.Thi) / 2
    for half, sel in (('early', Wn.t <= Wn.mid), ('late', Wn.t > Wn.mid)):
        rr = []
        for (i, j, st_), q in Wn[sel].groupby(['i', 'j', 'sta']):
            if len(q) < 4 or np.ptp(q.t.values) < 4: continue
            Gm = np.c_[np.ones(len(q)), 10.0 * q.t.values]; w0 = np.clip(q.cc.values ** 2 / (1 - q.cc.values ** 2 + 0.01), 0, 50)
            m, r, s_, wr = robust(Gm, q.delay_ms.values, w0); sw = np.sqrt(wr); Gw = Gm * sw[:, None]
            try: cv = np.linalg.inv(Gw.T @ Gw)
            except np.linalg.LinAlgError: continue
            rr.append(dict(i=i, j=j, sta=st_, dvv_h=-m[1], se_h=np.sqrt(np.sum(wr * r ** 2) / max(1, len(q) - 2) * cv[1, 1])))
        halves_[half] = pd.DataFrame(rr)
    ck = set(zip(halves_['early'].i, halves_['early'].j, halves_['early'].sta)) & set(zip(halves_['late'].i, halves_['late'].j, halves_['late'].sta))
    Hh = {}
    for half, R_ in halves_.items():
        Q = P.drop(columns=['dvv', 'sd']).merge(R_, on=['i', 'j', 'sta']); Q = Q[[k in ck for k in zip(Q.i, Q.j, Q.sta)]].reset_index(drop=True)
        Q['dvv'] = Q.dvv_h; Q['sd'] = np.sqrt(Q.se_h ** 2 + (S0 * sfac(Q.sep)) ** 2); Hh[half] = Q
    eh = {h: heal_fit(Q, T1(Q))['Gd_minus_C'] for h, Q in Hh.items()}
    rng = np.random.default_rng(17); bd = []
    for _ in range(500):
        picks = {g: rng.choice(Hh['early'][Hh['early'].grp == g].fam.unique(), Hh['early'][Hh['early'].grp == g].fam.nunique()) for g in ('Gd', 'Gs', 'Cd', 'Cs') if (Hh['early'].grp == g).any()}
        vals = []
        for h in ('early', 'late'):
            Q = pd.concat([Hh[h][Hh[h].fam == fm] for g in picks for fm in picks[g]], ignore_index=True); vals.append(heal_fit(Q, T1(Q))['Gd_minus_C'])
        bd.append(vals[0] - vals[1])
    out['early_vs_late'] = dict(early=eh['early'], late=eh['late'], diff=eh['early'] - eh['late'], diff_ci=np.percentile(bd, [2.5, 97.5]).tolist(),
                                note='early > late is predicted by both a near-source medium change and source effects; separates local from path-uniform only')
    # (5) source covariates and drift checks
    lk = leak_dvv(P, 10.0, gdx_rows(P)); sf = pd.read_csv(f'{R}/data/sci/repeater_coda/srcfit_pairs.csv')[['i', 'j', 'dx_m', 'dy_m', 'dz_m']]
    Pc = P.merge(sf, on=['i', 'j'], how='left').fillna({'dx_m': 0.0, 'dy_m': 0.0, 'dz_m': 0.0}); Pc['lk'] = lk
    covf = lambda Q: np.c_[Q.Mj - Q.Mi, Q.dx_m / 100, Q.dy_m / 100, Q.dz_m / 100, Q.lk]
    out['with_source_covariates'] = dict(est=heal_fit(Pc, T1(Pc), covf(Pc))['Gd_minus_C'], ci=ci(boot_heal(Pc, T1, 300, 18, cov_fn=covf), 'Gd_minus_C'),
                                        covariates='dM, dx, dy, dz (per 100 m), predicted leakage (tau 10 s)')
    dr = {}
    for g in ('Gd', 'Gs', 'Cs', 'Cd'):
        q = Pc[Pc.grp == g].drop_duplicates(['i', 'j'])
        if len(q) < 5: continue
        off = np.sqrt(q.dx_m ** 2 + q.dy_m ** 2 + q.dz_m ** 2)
        dr[g] = dict(offset_vs_x_r=float(np.corrcoef(off, q.x)[0, 1]), dM_vs_x_slope=float(np.polyfit(q.x, q.Mj - q.Mi, 1)[0]),
                     cc_slope_vs_x_r=float(np.corrcoef(q.cc_slope.fillna(q.cc_slope.median()), q.x)[0, 1]), median_offset_m=float(off.median()))
    out['source_drift_checks'] = dr
    # (6) variants
    for var in ('c15', 'b12c8'):
        Pv = post_pairs(dgroups(rows(args.rule, args.variant, var), rule=args.rule)); Pv = Pv[Pv.sta.isin(keep)].reset_index(drop=True)
        try: out[f'variant_{var}'] = dict(est=heal_fit(Pv, T1(Pv))['Gd_minus_C'], n_Gd=int(Pv[Pv.grp == 'Gd'].fam.nunique()))
        except Exception as e: out[f'variant_{var}'] = str(e)
    tsf = lambda Q: ((Q.tS.values - np.median(P.tS.values)) * Q.x.values)[:, None]
    qf = lambda Q: (np.log10((Q.tj.values - T7) * 365.25) ** 2 - np.log10((Q.ti.values - T7) * 365.25) ** 2)[:, None]
    for nm_, cf_ in (('variant_Stime_control', tsf), ('variant_quadratic_logtime', qf)):
        Bv = boot_heal(P, T1, 300, 19, cov_fn=cf_); out[nm_] = dict(est=heal_fit(P, T1(P), cf_(P))['Gd_minus_C'], ci=ci(Bv, 'Gd_minus_C'), n_boot_ok=len(Bv))
    Pmm = P[((P.Mj - P.Mi).abs() <= 0.3) & ((P.Mi + P.Mj) / 2).between(2.2, 2.8)].reset_index(drop=True)
    out['variant_magnitude_matched'] = dict(est=heal_fit(Pmm, T1(Pmm))['Gd_minus_C'], n_Gd=int(Pmm[Pmm.grp == 'Gd'].fam.nunique()))
    P90 = post_pairs(X, 90); P90 = P90[P90.sta.isin(keep)].reset_index(drop=True)
    out['variant_pairs_after_90d'] = dict(est=heal_fit(P90, T1(P90))['Gd_minus_C'], n_Gd=int(P90[P90.grp == 'Gd'].fam.nunique()))
    json.dump(out, open(f'{O}/deepheal_{args.rule}_{args.variant}.json', 'w'), indent=1, default=float); print(json.dumps(out, indent=1, default=float)[:6000])


def slip_nj(M): return 10 ** (-2.36 + 0.17 * (1.2 * np.asarray(M, float) + 17.0))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('stage'); ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--rule', default='fixed_90'); ap.add_argument('--variant', default='primary'); a = ap.parse_args()
    for s in (['refit', 'model', 'table', 'heal', 'jump'] if a.stage == 'all' else [a.stage]):
        {'refit': refit, 'model': model, 'table': table, 'heal': heal, 'jump': jump, 'source': source, 'leak': leak, 'sampling': sampling, 'deepheal': deepheal}[s](a)
