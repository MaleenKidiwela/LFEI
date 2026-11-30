"""Repeating earthquakes as creepmeters, ALL families (onshore + offshore). Plan C of
scratchpad plan_continuous_and_creep.md, revised after Fable plan review and Fable code review (fixes 1-9 applied).
Main product: slip-rate history BETWEEN the big quakes per region x depth, relative to a constant-rate expectation that
includes the catalog's edge censoring and magnitude cut.

Catalog: data/sci/repeaters_2008_2026/clusters.csv (8000 NCSN M>=1.5 events 2008-01..2026-11-18; family column FAM).
Regions (lon): W < -124.75 (M7.0 zone), CapeOff -124.75..-124.35, Petrolia -124.35..-124.05, E >= -124.05.
Depth classes: < 13, 13-25, > 25 km.
Magnitude cut: max-curvature Mc + 0.2 (+ CUTSHIFT) per region and epoch (2008-2018, 2019-2026). CUTMODE 'uniform' (primary):
  one cut per region = the larger of the two epochs; 'epoch': epoch-specific cuts. Events below the cut are dropped;
  families need >= 2 events above it.
Slip per event: 'nj' Nadeau & Johnson (1998) d[cm] = 10^(-2.36 + 0.17 log10 M0), Bakun (1984) log10 M0 = 1.2 M + 17 (dyne cm);
  'crack' circular crack 3 MPa, mu 30 GPa; 'count' = 1 per repeat. Only repeats (2nd event on) carry slip; repeats < 1 d
  after the previous family event are 'quick' (excluded in '_noquick').
Family sets: creep = median inter-event time >= 30 d; burst = < 30 d (burst test only). Also 'pre2019' subset (first event
  before 2019) so post-2019 afterslip families do not set the level.
Constant-rate synthetic recovery test: each creep family = renewal process, lognormal intervals (COV observed, 0.5 for 2-event
  families), random phase from 1950, magnitudes resampled from ALL its catalog events, then the same window, cut and
  >= 2-event rule. Mean recurrence Tr = sum_e L_e p_e / n (L_e epoch length, p_e share of the family's magnitudes above the
  epoch cut). Relative rate = obs / mean syn, normalised by the BETWEEN-QUAKE level (time > 1 yr after any of the 8 quakes).
  A year is starred only if outside the constant-rate band AND the family-bootstrap 95 % interval excludes 1, nfam >= 10;
  2008-2011 masked (start-up bias). Also repeats per background (non-family) event above the cut, per year.
Around quakes: windows -2 yr, -0.5 yr, -30 d, 0-30 d, 30-365 d; level-normalised ratio, p from the realisations,
  random-date null test from 300 quiet dates whose whole window is quake-free and before 2024.9; windows that contain another
  of the 8 quakes are flagged; stack over uncontaminated quakes.
Bursts: activations = one per family per day; windows (1, 7, 30 d) anchored at an activation; k = distinct families;
  p_op = binom.sf(k-2, N_act-1, (n_bg+1)/(N_bg+1)) in operational time (non-family events above the cut, same region x depth);
  strong p_op < 1e-4, weak 1e-4..1e-3; requires k >= 3, family centroids within 10 km of their median, and no M >= 4
  within 30 km from t0 - max(w, 30 d) to the window end.
1992 M7.2: first 13.6 h of ComCat M>=2 aftershocks (before the 04-26 M6.5) and depth <= 15 km define the box.
2024 afterslip: W + CapeOff, M >= 3.5: repeater fraction (binomial errors; last bin censored) and cumulative repeat slip vs
  log time. Detection: base stations with SNR >= 5 for events within 0.5 above the cut, and operating base stations, per
  calendar year x region.
Env: CREEP_FAM (fixed_90 | fixed_95), CREEP_DMMAX, CREEP_CUTSHIFT, CREEP_CUTMODE (uniform | epoch), CREEP_NSYN (200).
Outputs data/sci/continuous_creep/creep_*{tag}.*"""
import os
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np, pandas as pd
from scipy.stats import binom
R = '/home/seismic/LFE'; O = f'{R}/data/sci/continuous_creep'; os.makedirs(O, exist_ok=True)
FAM = os.environ.get('CREEP_FAM', 'fixed_90'); DMMAX = float(os.environ.get('CREEP_DMMAX', '99'))
CUTSHIFT = float(os.environ.get('CREEP_CUTSHIFT', '0')); NSYN = int(os.environ.get('CREEP_NSYN', '200'))
CUTMODE = os.environ.get('CREEP_CUTMODE', 'uniform')
TAG = f'_{FAM}_{CUTMODE}' + ('' if DMMAX >= 99 else f'_dm{DMMAX:g}') + ('' if CUTSHIFT == 0 else f'_cut{CUTSHIFT:+g}')
DAY = 1 / 365.25
def dyr(t): t = pd.to_datetime(t); return 1970 + (t - pd.Timestamp('1970-01-01')) / pd.Timedelta(days=365.25)

C = pd.read_csv(f'{R}/data/sci/repeaters_2008_2026/clusters.csv'); C['yr'] = np.asarray(dyr(C.Time)); C['cal'] = pd.to_datetime(C.Time).dt.year
T0, T1, TE = 2008.0, float(C.yr.max()), 2019.0
LEP = (TE - T0, T1 - TE)
def region(lon): return np.where(lon < -124.75, 'W', np.where(lon < -124.35, 'CapeOff', np.where(lon < -124.05, 'Petrolia', 'E')))
C['reg'] = region(C.Longitude.values); C['ep'] = np.where(C.yr < TE, 0, 1)
REGS = ['W', 'CapeOff', 'Petrolia', 'E']; ZC = ['<13', '13-25', '>25']
def zclass(z): return np.where(z < 13, '<13', np.where(z <= 25, '13-25', '>25'))
QN = ['2010-01 M6.5', '2014 M6.8', '2015 M5.7', '2019 M5.6', '2020-03 M5.8', '2021-12 M6.2', '2022-12 M6.4', '2024 M7.0']
QT = np.asarray(dyr(pd.Series(['2010-01-10 00:27:39', '2014-03-10 05:18:13', '2015-01-28 21:08:54', '2019-06-23 03:53:03', '2020-03-09 02:59:09',
                                '2021-12-20 20:10:20', '2022-12-20 10:34:25', '2024-12-05 18:44:21'])))
def after_quake(t, L=1.0): return np.any((t[:, None] >= QT[None, :]) & (t[:, None] < QT[None, :] + L), axis=1)

# ---------------- completeness / cuts
def mc_maxcurv(m): return float(pd.Series(np.round(m, 1)).value_counts().idxmax())
MC0 = {(rg, ep): mc_maxcurv(g.Magnitude.values) + 0.2 for (rg, ep), g in C.groupby(['reg', 'ep'])}
MC = {}
for rg in REGS:
    for ep in (0, 1): MC[(rg, ep)] = (max(MC0[(rg, 0)], MC0[(rg, 1)]) if CUTMODE == 'uniform' else MC0[(rg, ep)]) + CUTSHIFT
C['cut'] = [MC[(r, e)] for r, e in zip(C.reg, C.ep)]; C['above'] = C.Magnitude >= C.cut - 1e-9
pd.DataFrame([{'reg': r, 'epoch': ['2008-2018', '2019-2026'][e], 'mc_epoch': MC0[(r, e)], 'cut': v, 'n_all': int(((C.reg == r) & (C.ep == e)).sum()),
               'n_above': int(((C.reg == r) & (C.ep == e) & C.above).sum())} for (r, e), v in MC.items()]).to_csv(f'{O}/creep_cuts{TAG}.csv', index=False)
print('cuts:', {f'{r}/{e}': round(v, 2) for (r, e), v in MC.items()}, flush=True)

# ---------------- families above the cut
def slip_cm(M, kind):
    M = np.asarray(M, float); M0 = 10 ** (1.2 * M + 17.0)
    if kind == 'nj': return 10 ** (-2.36 + 0.17 * np.log10(M0))
    if kind == 'crack':
        m0 = M0 * 1e-7; r = (7 * m0 / (16 * 3e6)) ** (1 / 3); return m0 / (3e10 * np.pi * r ** 2) * 100
    return np.ones_like(M)
KINDS = ['nj', 'crack', 'count']
ALLF = C[C[FAM] >= 0]                                                        # all catalog events of each family (for magnitudes)
E = C[(C[FAM] >= 0) & C.above].copy(); E['fam'] = E[FAM]
E = E[E.groupby('fam').fam.transform('size') >= 2].sort_values(['fam', 'yr'])
F = E.groupby('fam').agg(n=('yr', 'size'), t0=('yr', 'min'), t1=('yr', 'max'), lon=('Longitude', 'median'), lat=('Latitude', 'median'),
                         dep=('depth', 'median'), Mmin=('Magnitude', 'min'), Mmax=('Magnitude', 'max'), Mmed=('Magnitude', 'median'))
E['dt'] = E.groupby('fam').yr.diff(); F['dt_med'] = E.groupby('fam').dt.median()
F['cov'] = E.groupby('fam').dt.agg(lambda v: v.std() / v.mean() if v.notna().sum() >= 2 else np.nan)
F['reg'] = region(F.lon.values); F['zc'] = zclass(F.dep.values); F['dM'] = F.Mmax - F.Mmin
F = F[F.dM <= DMMAX + 1e-9]; E = E[E.fam.isin(F.index)]
F['set'] = np.where(F.dt_med >= 30 * DAY, 'creep', 'burst')
E['rep'] = E.dt.notna(); E['quick'] = E.dt < 1 * DAY
for k in KINDS: E[f's_{k}'] = np.where(E.rep, slip_cm(E.Magnitude.values, k), 0.0)
E['reg'] = E.fam.map(F.reg); E['zc'] = E.fam.map(F.zc); E['set'] = E.fam.map(F.set)
E[['EventID', 'yr', 'Magnitude', 'Latitude', 'Longitude', 'depth', 'fam', 'dt', 'rep', 'quick', 'reg', 'zc', 'set'] +
  [f's_{k}' for k in KINDS]].to_parquet(f'{O}/creep_events{TAG}.parquet')
print(f'families above cut: {len(F)} (creep {int((F.set == "creep").sum())}, burst {int((F.set == "burst").sum())}); events {len(E)}; '
      f'repeats {int(E.rep.sum())} (quick < 1 d: {int(E.quick.sum())})', flush=True)
print(pd.crosstab([F.reg, F.zc], F.set).to_string(), flush=True)

# ---------------- constant-rate synthetic
CF = F[F.set == 'creep'].copy(); CE = E[E.fam.isin(CF.index)].copy()
fam_idx = {f: k for k, f in enumerate(CF.index)}; NF = len(CF)
mags = {f: g.Magnitude.values for f, g in ALLF[ALLF[FAM].isin(CF.index)].groupby(FAM)}
cutf = {f: (MC[(r, 0)], MC[(r, 1)]) for f, r in zip(CF.index, CF.reg)}
CF['p0'] = [np.mean(mags[f] >= cutf[f][0] - 1e-9) for f in CF.index]; CF['p1'] = [np.mean(mags[f] >= cutf[f][1] - 1e-9) for f in CF.index]
CF['Tr'] = (LEP[0] * CF.p0 + LEP[1] * CF.p1) / CF.n                            # count-based, cut-aware mean recurrence
CF['covu'] = CF['cov'].fillna(0.5).clip(0.1, 2.0); CF['pre2019'] = CF.t0 < TE
def synth(seed):
    rng = np.random.default_rng(seed); out_f, out_t, out_m = [], [], []
    for f, row in CF.iterrows():
        Tr, cv = row.Tr, row.covu; s2 = np.log(1 + cv ** 2); mu = np.log(Tr) - s2 / 2
        nmax = int((T1 + Tr - 1950) / Tr * 3) + 10; iv = rng.lognormal(mu, np.sqrt(s2), nmax)
        t = 1950 - rng.uniform(0, 1) * Tr + np.cumsum(iv); t = t[(t >= T0) & (t <= T1)]
        if len(t) == 0: continue
        m = rng.choice(mags[f], len(t)); c = np.where(t < TE, cutf[f][0], cutf[f][1]); keep = m >= c - 1e-9
        t, m = t[keep], m[keep]
        if len(t) < 2: continue
        out_f.append(np.full(len(t) - 1, fam_idx[f])); out_t.append(t[1:]); out_m.append(m[1:])
    if not out_f: return np.array([], int), np.array([]), np.array([])
    return np.concatenate(out_f), np.concatenate(out_t), np.concatenate(out_m)
SYN = [synth(1000 + s) for s in range(NSYN)]
BINS = np.arange(2008.0, 2027.01, 1.0); NB = len(BINS) - 1
def binmat(fi, t, w):
    M = np.zeros((NF, NB)); b = np.clip(np.searchsorted(BINS, t, side='right') - 1, 0, NB - 1); np.add.at(M, (fi, b), w); return M
def levmat(fi, t, w):
    """per-family sum over between-quake time (not within 1 yr after any of the 8 quakes)"""
    M = np.zeros(NF); m = (~after_quake(t) & (t >= 2012.0)) if len(t) else np.zeros(0, bool); np.add.at(M, fi[m], w[m]); return M
oi = CE.fam.map(fam_idx).values; R_ = CE.rep.values
# background events above the cut (not in any family) per region x year, for repeats / background
bgc = C[C.above & (C[FAM] < 0)].groupby(['reg', 'cal']).size()
_tt = np.arange(2008.0, 2027.0, 1 / 365.25); _bq = ~after_quake(_tt)
BSHARE = np.array([_bq[(_tt >= BINS[b]) & (_tt < BINS[b + 1])].mean() for b in range(NB)])   # share of between-quake time per bin
series = []; LEVEL = {}
for k in KINDS:
    for nq in (False, True):
        sel = R_ & (~CE.quick.values if nq else True)
        Lo = levmat(oi[sel], CE.yr.values[sel], CE[f's_{k}'].values[sel])
        bq = ~after_quake(CE.yr.values[sel])
        Mo_all = binmat(oi[sel], CE.yr.values[sel], CE[f's_{k}'].values[sel])
        Mo_btw = binmat(oi[sel][bq], CE.yr.values[sel][bq], CE[f's_{k}'].values[sel][bq])
        Ms_all = np.stack([binmat(fi, t, slip_cm(m, k)) for fi, t, m in SYN])
        Ms_btw = np.stack([(lambda q_: binmat(fi[q_], t[q_], slip_cm(m[q_], k)))(~after_quake(t) if len(t) else np.zeros(0, bool)) for fi, t, m in SYN])
        Lsm = np.mean([levmat(fi, t, slip_cm(m, k)) for fi, t, m in SYN], axis=0)
        for ser, Mo, Ms in (('between', Mo_btw, Ms_btw), ('all_time', Mo_all, Ms_all)):
          Msm = Ms.mean(0)
          for fs in ('all', 'pre2019'):
            for rg in REGS + ['all']:
                for zc in ZC + ['all']:
                    fm = ((CF.reg == rg) | (rg == 'all')).values & ((CF.zc == zc) | (zc == 'all')).values & (CF.pre2019.values | (fs == 'all'))
                    if fm.sum() < 3: continue
                    ob = Mo[fm].sum(0); ex = Msm[fm].sum(0); sy = Ms[:, fm].sum(1)
                    lev = Lo[fm].sum() / max(Lsm[fm].sum(), 1e-12); LEVEL[(k + ('_noquick' if nq else ''), fs, rg, zc)] = lev
                    lo, hi = np.percentile(sy / np.maximum(ex, 1e-12), [2.5, 97.5], axis=0)
                    rng = np.random.default_rng(7); idx = np.flatnonzero(fm)
                    bt = []
                    for _ in range(300):
                        b_ = rng.choice(idx, len(idx)); lv = Lo[b_].sum() / max(Lsm[b_].sum(), 1e-12)
                        bt.append(Mo[b_].sum(0) / np.maximum(Msm[b_].sum(0), 1e-12) / max(lv, 1e-12))
                    blo, bhi = np.nanpercentile(np.array(bt), [2.5, 97.5], axis=0)
                    for b in range(NB):
                        r = ob[b] / ex[b] if ex[b] > 0 else np.nan; rn = r / lev if lev > 0 else np.nan
                        star = bool(ser == 'between' and np.isfinite(rn) and (r < lo[b] * lev or r > hi[b] * lev) and (blo[b] > 1 or bhi[b] < 1) and fm.sum() >= 10 and BINS[b] >= 2012 and BSHARE[b] >= 0.5)
                        nbg = int(bgc.get((rg, int(BINS[b])), 0)) if rg != 'all' else int(bgc.xs(int(BINS[b]), level='cal').sum() if int(BINS[b]) in bgc.index.get_level_values('cal') else 0)
                        series.append({'series': ser, 'btw_share': BSHARE[b], 'kind': k + ('_noquick' if nq else ''), 'famset': fs, 'reg': rg, 'zc': zc, 'bin0': BINS[b], 'nfam': int(fm.sum()),
                                       'obs': ob[b], 'exp': ex[b], 'level': lev, 'ratio': r, 'ratio_norm': rn, 'null_lo': lo[b], 'null_hi': hi[b],
                                       'boot_lo': blo[b], 'boot_hi': bhi[b], 'star': star, 'masked': BINS[b] < 2012 or (ser == 'between' and BSHARE[b] < 0.25), 'n_bg': nbg})
S = pd.DataFrame(series)
cnt = S[['famset', 'reg', 'zc', 'bin0']]
cnt = cnt.drop_duplicates(['famset', 'reg', 'zc', 'bin0'])
S = S.merge(S[(S.kind == 'count') & (S.series == 'all_time')][['famset', 'reg', 'zc', 'bin0', 'obs']].rename(columns={'obs': 'n_rep'}), on=['famset', 'reg', 'zc', 'bin0'], how='left')
S['rep_per_bg'] = np.where(S.zc == 'all', S.n_rep / S.n_bg.where(S.n_bg > 0), np.nan)
S.to_csv(f'{O}/creep_series{TAG}.csv', index=False)
print('\nRELATIVE RATE between quakes (events within 1 yr after any of the 8 quakes removed from obs and synthetic before binning; level from 2012 on), nj slip, all depths; -- = masked; * = significant')
print(' between-quake share of each year:', ' '.join(f'{int(b) % 100:02d}:{v:.2f}' for b, v in zip(BINS[:-1], BSHARE)))
for fs in ('all', 'pre2019'):
    print(f' family set: {fs}')
    for rg in REGS + ['all']:
        x = S[(S.series == 'between') & (S.kind == 'nj') & (S.famset == fs) & (S.reg == rg) & (S.zc == 'all')]
        if len(x) and not np.isfinite(x.level.iloc[0]) or (len(x) and x.level.iloc[0] == 0):
            print(f'  {rg:<9} nfam {x.nfam.iloc[0]:3d}: no between-quake repeats above the cut; obs/exp per year ' + ' '.join(f'{int(b) % 100:02d}:{o:.0f}/{e:.0f}' for b, o, e in zip(x.bin0, x.obs, x.exp))); continue
        if len(x): print(f'  {rg:<9} nfam {x.nfam.iloc[0]:3d} level {x.level.iloc[0]:.2f}: ' +
                         ' '.join(f'{int(b) % 100:02d}:' + ('--' if m else f'{r:.1f}' + ('*' if s else '')) for b, r, s, m in zip(x.bin0, x.ratio_norm, x.star, x.masked)))
x = S[(S.series == 'between') & (S.kind == 'nj') & (S.famset == 'all') & (S.zc == 'all')]
print(' repeats per 100 background events above the cut:')
for rg in REGS:
    y = x[x.reg == rg]; print(f'  {rg:<9} ' + ' '.join(f'{int(b) % 100:02d}:{100 * v:.0f}' if np.isfinite(v) else f'{int(b) % 100:02d}:-' for b, v in zip(y.bin0, y.rep_per_bg)))

# ---------------- windows around quakes
WIN = {'pre2y': (-2.0, 0.0), 'pre6m': (-0.5, 0.0), 'pre30d': (-30 * DAY, 0.0), 'post30d': (0.0, 30 * DAY), 'post1y': (30 * DAY, 1.0)}
def win_sum(fi, t, w, fmask, a, b):
    m = fmask[fi] & (t >= a) & (t < b); return w[m].sum()
rng = np.random.default_rng(11); CANDQ = rng.uniform(2010.0, 2024.9, 20000)
def quiet_dates(a, b, n=300):
    ok = [d for d in CANDQ if d + b < 2024.9 and not np.any((QT >= d + a - 1.0) & (QT < d + b))]; return np.array(ok[:n])
rows = []
SW = [(fi, t, slip_cm(m, 'nj')) for fi, t, m in SYN]
for nq in (False, True):
    sel = R_ & (~CE.quick.values if nq else True); ofi, ot, ow = oi[sel], CE.yr.values[sel], CE.s_nj.values[sel]
    for rg in REGS + ['all']:
        for zc in ['all'] + ZC:
            fm = ((CF.reg == rg) | (rg == 'all')).values & ((CF.zc == zc) | (zc == 'all')).values
            if fm.sum() < 3: continue
            lev = LEVEL[('nj' + ('_noquick' if nq else ''), 'all', rg, zc)]
            for wn, (a, b) in WIN.items():
                def at(tq):
                    ob = win_sum(ofi, ot, ow, fm, tq + a, tq + b); sy = np.array([win_sum(fi, t, w, fm, tq + a, tq + b) for fi, t, w in SW]); return ob, sy
                qd = []
                for d in quiet_dates(a, b):
                    ob, sy = at(d); qd.append(ob / sy.mean() / lev if sy.mean() > 0 and lev > 0 else np.nan)
                qd = np.array(qd)
                for qn, tq in zip(QN, QT):
                    if tq + b > T1: continue
                    ob, sy = at(tq); ex = sy.mean() * lev
                    contam = bool(np.any((QT != tq) & (QT >= tq + a) & (QT < tq + b)))
                    rows.append({'noquick': nq, 'reg': rg, 'zc': zc, 'win': wn, 'quake': qn, 'nfam': int(fm.sum()), 'obs': ob, 'exp_level': ex,
                                 'ratio_norm': ob / ex if ex > 0 else np.nan, 'p_hi': np.mean(sy * lev >= ob), 'p_lo': np.mean(sy * lev <= ob),
                                 'quiet_p05': np.nanpercentile(qd, 5) if len(qd) else np.nan, 'quiet_p95': np.nanpercentile(qd, 95) if len(qd) else np.nan,
                                 'quiet_n': int(np.isfinite(qd).sum()), 'contaminated': contam})
Q = pd.DataFrame(rows); Q.to_csv(f'{O}/creep_quakewin{TAG}.csv', index=False)
print('\nAROUND QUAKES (nj slip, all repeats, all depths): level-normalised ratio [p_hi]; c = window contains another quake; quiet-date 5-95 %')
for rg in REGS + ['all']:
    x = Q[(~Q.noquick) & (Q.reg == rg) & (Q.zc == 'all')]
    if not len(x): continue
    print(f'  {rg} (nfam {x.nfam.iloc[0]}):')
    for wn in WIN:
        y = x[x.win == wn]
        if len(y): print(f'    {wn:<8} quiet {y.quiet_p05.iloc[0]:.1f}-{y.quiet_p95.iloc[0]:.1f} (n {y.quiet_n.iloc[0]}): ' +
                         '  '.join(f'{q[:7]} {r:.1f}[{p:.2f}]' + ('c' if c else '') for q, r, p, c in zip(y.quake, y.ratio_norm, y.p_hi, y.contaminated)))
for wn in ('pre2y', 'pre6m', 'pre30d'):
    for rg in REGS + ['all']:
        y = Q[(~Q.noquick) & (Q.reg == rg) & (Q.zc == 'all') & (Q.win == wn) & (~Q.contaminated)]
        if len(y) and y.exp_level.sum() > 0: print(f'  STACK {wn} {rg}: obs {y.obs.sum():.1f} exp {y.exp_level.sum():.1f} ratio {y.obs.sum() / y.exp_level.sum():.2f} ({len(y)} quakes)')

# ---------------- bursts in operational time
allev = C[C.above].copy(); allev['zc'] = zclass(allev.depth.values); fam_ev = set(E.EventID); allev['isfam'] = allev.EventID.isin(fam_ev)
big = C[C.Magnitude >= 4.0]
def near_big(ta_, tb_, lat, lon):
    m = (big.yr >= ta_) & (big.yr <= tb_)
    if not m.any(): return False
    d = 111.2 * np.hypot(big.Latitude[m] - lat, (big.Longitude[m] - lon) * np.cos(np.radians(40.3))); return bool((d < 30).any())
def compact(fs, km=10.0):
    la, lo = F.loc[fs, 'lat'].values, F.loc[fs, 'lon'].values
    d = 111.2 * np.hypot(la - np.median(la), (lo - np.median(lo)) * np.cos(np.radians(40.3))); return bool(np.all(d <= km))
eps = []; ntest = 0
for rg in REGS:
    for zc in ZC:
        A = E[(E.reg == rg) & (E.zc == zc)].copy()
        if A.fam.nunique() < 3: continue
        A['day'] = np.floor(A.yr / DAY); A = A.drop_duplicates(['fam', 'day'])
        bg = np.sort(allev[(allev.reg == rg) & (allev.zc == zc) & (~allev.isfam)].yr.to_numpy()); NBG = len(bg)
        A = A.sort_values('yr'); ta = A.yr.values; fa = A.fam.values; NACT = len(ta)
        for wd in (1, 7, 30):
            w = wd * DAY; cand = []
            for t0 in ta:
                m = (ta >= t0) & (ta < t0 + w); fs = sorted(set(fa[m])); kd = len(fs); ntest += 1
                if kd < 3: continue
                nbg = np.searchsorted(bg, t0 + w) - np.searchsorted(bg, t0)
                p_op = binom.sf(kd - 2, NACT - 1, (nbg + 1) / (NBG + 1)); p_ck = binom.sf(kd - 2, NACT - 1, w / (T1 - T0))
                if p_op >= 1e-3 or not compact(fs): continue
                Am = A[m]
                if near_big(t0 - max(w, 30 * DAY), t0 + w, Am.Latitude.median(), Am.Longitude.median()): continue
                cand.append((t0, t0 + w, kd, p_op, p_ck, nbg, fs))
            for c in cand:
                if eps and eps[-1]['reg'] == rg and eps[-1]['zc'] == zc and eps[-1]['w_d'] == wd and c[0] <= eps[-1]['t1']:
                    e = eps[-1]; e['t1'] = max(e['t1'], c[1]); e['fams'] = sorted(set(e['fams']) | set(c[6])); e['k'] = len(e['fams'])
                    e['p_op'] = min(e['p_op'], c[3]); e['p_clock'] = min(e['p_clock'], c[4]); e['n_bg'] = max(e['n_bg'], c[5])
                else:
                    eps.append({'reg': rg, 'zc': zc, 'w_d': wd, 't0': c[0], 't1': c[1], 'k': c[2], 'p_op': c[3], 'p_clock': c[4], 'n_bg': c[5], 'fams': c[6]})
EP = pd.DataFrame(eps)
if len(EP):
    def cen(fs, col): return float(F.loc[fs, col].median())
    EP['strength'] = np.where(EP.p_op < 1e-4, 'strong', 'weak')
    EP['lat'] = [cen(f, 'lat') for f in EP.fams]; EP['lon'] = [cen(f, 'lon') for f in EP.fams]; EP['dep'] = [cen(f, 'dep') for f in EP.fams]
    EP['n_creepfam'] = [int((F.loc[f, 'set'] == 'creep').sum()) for f in EP.fams]
    EP['dq_days'] = [float(((t - QT)[np.argmin(np.abs(t - QT))]) / DAY) for t in EP.t0]
    EP['start'] = [pd.Timestamp('1970-01-01') + pd.Timedelta(days=(t - 1970) * 365.25) for t in EP.t0]
    EP['fams'] = EP.fams.apply(lambda v: ' '.join(map(str, v)))
EP.to_csv(f'{O}/creep_bursts{TAG}.csv', index=False)
print(f'\nBURST CANDIDATES ({ntest} windows tested; strong p_op < 1e-4, weak < 1e-3; k >= 3, within 10 km, no M>=4 within 30 km from '
      f't0 - max(w, 30 d)): {len(EP)}')
if len(EP): print(EP[['strength', 'reg', 'zc', 'w_d', 'start', 'k', 'n_creepfam', 'p_op', 'p_clock', 'n_bg', 'dq_days', 'lat', 'lon', 'dep', 'fams']].to_string(index=False))

# ---------------- 1992 M7.2 footprint
A92 = pd.read_csv(f'{O}/comcat_1992_first7d.csv'); A92['t'] = pd.to_datetime(A92.time)
A92 = A92[(A92.t < pd.Timestamp('1992-04-26T07:41:00Z')) & (A92.depth <= 15)]
la0, la1 = A92.latitude.quantile([0.05, 0.95]); lo0, lo1 = A92.longitude.quantile([0.05, 0.95])
inb = F.lat.between(la0, la1) & F.lon.between(lo0, lo1) & (F.dep <= 15)
print(f'\n1992 M7.2 footprint (5-95 % of {len(A92)} M>=2 aftershocks in the first 13.6 h, depth <= 15 km): lat {la0:.2f}-{la1:.2f}, lon {lo0:.2f}-{lo1:.2f}')
print(f'  families above the cut inside (depth <= 15 km): {int(inb.sum())} (creep {int((inb & (F.set == "creep")).sum())}, '
      f'>= 3 events {int((inb & (F.n >= 3)).sum())}); by region {F[inb].reg.value_counts().to_dict()}')
F.assign(in1992=inb).to_csv(f'{O}/creep_families{TAG}.csv')

# ---------------- 2024 afterslip (M >= 3.5)
q = QT[7]; Aall = C[(C.reg.isin(['W', 'CapeOff'])) & (C.Magnitude >= 3.5)].copy(); Aall['isfam'] = Aall.EventID.isin(set(ALLF.EventID))
Aall['d'] = (Aall.yr - q) / DAY; edges = np.r_[-730, -365, 0, 0.1, 1, 3, 10, 30, 100, 300, (T1 - q) / DAY]
tab = Aall.groupby(pd.cut(Aall.d, edges), observed=False).agg(n_all=('isfam', 'size'), n_fam=('isfam', 'sum'))
tab['frac'] = tab.n_fam / tab.n_all.where(tab.n_all > 0)
_n = tab.n_all.where(tab.n_all > 0); _p = tab.frac; _z = 1.0; _c = (_p + _z ** 2 / (2 * _n)) / (1 + _z ** 2 / _n); _h = _z * np.sqrt(_p * (1 - _p) / _n + _z ** 2 / (4 * _n ** 2)) / (1 + _z ** 2 / _n)
tab['wilson_lo'] = _c - _h; tab['wilson_hi'] = _c + _h; tab['frac_se'] = _h
tab['censored'] = False; tab.iloc[-1, tab.columns.get_loc('censored')] = True; tab.to_csv(f'{O}/creep_afterslip_frac{TAG}.csv')
print('\n2024 M7.0, W + CapeOff, M >= 3.5 (any family, before the cut): repeater fraction by days after the quake (last bin censored)'); print(tab.round(3).to_string())
X = ALLF[(ALLF.reg.isin(['W', 'CapeOff'])) & (ALLF.Magnitude >= 3.5)].sort_values('yr'); X = X[X.groupby(FAM)[FAM].transform('size') >= 2]
X['rep'] = X.groupby(FAM).cumcount() > 0; X = X[X.rep & (X.yr >= q)]; X['d'] = (X.yr - q) / DAY; X['s'] = slip_cm(X.Magnitude.values, 'nj')
ld = np.r_[0.1, 1, 3, 10, 30, 100, 300, (T1 - q) / DAY]; cum = [X.s[X.d <= v].sum() for v in ld]
pd.DataFrame({'days': ld, 'cum_slip_cm': cum, 'n_rep': [int((X.d <= v).sum()) for v in ld]}).to_csv(f'{O}/creep_afterslip_cum{TAG}.csv', index=False)
print('  cumulative repeat slip (cm, nj) after the M7.0 at days', ' '.join(f'{v:.0f}:{c:.0f}' for v, c in zip(ld, cum)))

# ---------------- detection
z = np.load(f'{R}/data/sci/repeaters_2008_2026/snr.npz'); sta = [str(s) for s in z['sta']]
stl = pd.read_csv(f'{R}/data/sci/repeater_stations/final_stations.csv'); base = set(stl[stl.stage.str.startswith('base')].station)
bm = np.array([s in base for s in sta]); snr = z['snr'][:, bm]
band = (C.Magnitude >= C.cut - 1e-9) & (C.Magnitude < C.cut + 0.5)
Dt = pd.DataFrame({'year': C.cal, 'reg': C.reg, 'n_snr5': (snr >= 5).sum(1), 'n_oper': np.isfinite(snr).sum(1)})[band.values]
D = Dt.groupby(['year', 'reg']).agg(n_snr5=('n_snr5', 'median'), n_oper=('n_oper', 'median')).unstack(); D.to_csv(f'{O}/creep_detection{TAG}.csv')
print('\nmedian base stations with SNR >= 5 / operating, events within 0.5 above the cut (year x region):'); print(D.to_string())
