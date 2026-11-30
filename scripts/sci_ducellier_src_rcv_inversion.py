#!/usr/bin/env python
"""Source / receiver separation of LFE coda dv/v (many families x many stations).

Data: per (family j, station k) dv/v time series from sci_ducellier_swave_dvv.py (coda S+1..S+5 s, joint shift+stretch, channels
combined by cc-weighted mean) on 90-day-bin stacks: data/sci/ducellier/timelapse/swave_dvv_family<F>_<tpl>_min2_G15_bins90_ALL_tau1-5_joint_<STA>.csv
Model (per time bin b):   d_jkb = C_b + s_jb + r_kb + o_jk + noise
   C_b   : change common to every family and station
   s_jb  : source-side anomaly of family j (seen at all its stations)       sum over SAMPLED j of s_jb = 0, sum_b s_jb = 0
   r_kb  : receiver-side anomaly of station k (seen for all its families)   sum over SAMPLED k of r_kb = 0, sum_b r_kb = 0
   o_jk  : offset per pair (each series is relative to its own reference); sum_b C_b = 0
The split of the all-common mode C between 'all sources' and 'all receivers' is not identifiable; C is reported as common.
Pruning: stations seen by < 2 families and families seen at < 2 stations are dropped (iteratively).
Regularisation: first-difference smoothing in time; lambda by 5-fold leave-pairs-out CV with the 1-SE rule toward LESS smoothing
(review 2026-11-26: the CV minimum over-smooths); weak damping of unsampled s/r.
Weights: sigma = Weaver (joint-fit lever arm) x per-station scale (pooled ratio of empirical bin-to-bin scatter to Weaver), floor 0.1 %.
Huber IRLS (row weights sqrt). Errors: full covariance x reduced chi2 (dof = N - tr(H)); trends and chi2 use the full covariance
blocks; jackknife (delete-one-family / -station) for C. Injection-recovery on the real sampling gives the amplitude recovery factor.
Usage: python -I scripts/sci_ducellier_src_rcv_inversion.py [pattern] [tag]"""
import sys, glob, re, os
import numpy as np, pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import lsqr
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

PAT = sys.argv[1] if len(sys.argv) > 1 else 'data/sci/ducellier/timelapse/swave_dvv_family*_min2_G15_bins90_ALL_tau1-5_joint_*.csv'
TAG = sys.argv[2] if len(sys.argv) > 2 else 'G15_bins90_tau1-5'
OUT = f'data/sci/ducellier/srcrcv_{TAG}'; os.makedirs(OUT, exist_ok=True)
EDGE, SFLOOR, HUBER = 1.9, 0.10, 2.0

# ---------------------------------------------------------------- data
rows = []
for f in sorted(glob.glob(PAT)):
    m = re.search(r'swave_dvv_(?:family|shelly)([A-Za-z0-9]+?)_.*_tau[0-9.]+-[0-9.]+_(?:joint_)?([A-Z0-9]+)\.csv$', f)
    if not m:
        continue
    fam, sta = m.groups()
    D = pd.read_csv(f, parse_dates=['date'])
    D = D[np.isfinite(D.dvv_joint_pct) & np.isfinite(D.err_joint_pct) & (D.dvv_joint_pct.abs() < EDGE)]
    for r in D.itertuples():
        rows.append((fam, sta, r.date, r.dvv_joint_pct, r.err_joint_pct, r.cc_joint))
P = pd.DataFrame(rows, columns=['fam', 'sta', 'date', 'd', 'weaver', 'cc'])
P = P.groupby(['fam', 'sta']).filter(lambda g: len(g) >= 5)
while True:   # prune: stations with >= 2 families, families with >= 2 stations
    n0 = len(P)
    P = P[P.sta.map(P.groupby('sta').fam.nunique()) >= 2]; P = P[P.fam.map(P.groupby('fam').sta.nunique()) >= 2]
    if len(P) == n0:
        break
# sigma: Weaver x per-station scale factor (median over that station's pairs of empirical scatter / median Weaver)
def emp(z):
    dz = np.diff(z.sort_values('date').d.values); return 1.4826 * np.median(np.abs(dz - np.median(dz))) / np.sqrt(2)
ratio = P.groupby(['fam', 'sta']).apply(lambda g: emp(g) / np.median(g.weaver)).rename('ratio').reset_index()
scale = ratio.groupby('sta').ratio.median().clip(lower=1.0)
P['sig'] = np.maximum(P.weaver * P.sta.map(scale), SFLOOR)
bins = np.sort(P.date.unique()); nb = len(bins); bidx = {b: i for i, b in enumerate(bins)}
fams = sorted(P.fam.unique()); stas = sorted(P.sta.unique()); J, K = len(fams), len(stas)
pairs = sorted(set(zip(P.fam, P.sta))); pidx = {p: i for i, p in enumerate(pairs)}; NP = len(pairs)
fj = {f: i for i, f in enumerate(fams)}; sk = {s: i for i, s in enumerate(stas)}
P['b'] = P.date.map(bidx); P['j'] = P.fam.map(fj); P['k'] = P.sta.map(sk); P['p'] = [pidx[(a, b)] for a, b in zip(P.fam, P.sta)]
P = P.reset_index(drop=True)
print(f'{len(P)} measurements, {J} families, {K} stations, {NP} pairs, {nb} time bins; '
      f'families per bin median {P.groupby("b").j.nunique().median():.0f}, stations per bin median {P.groupby("b").k.nunique().median():.0f}', flush=True)
print('station noise scale (empirical/Weaver): ' + ', '.join(f'{s}:{v:.1f}' for s, v in scale.items()), flush=True)

oC, oS, oR, oO = 0, nb, nb + J * nb, nb + J * nb + K * nb
NU = oO + NP
iC = lambda b: oC + b
iS = lambda j, b: oS + j * nb + b
iR = lambda k, b: oR + k * nb + b
iO = lambda p: oO + p
SJB = set(zip(P.j, P.b)); SKB = set(zip(P.k, P.b))     # sampled entries


def design(D):
    n = len(D); r = np.repeat(np.arange(n), 4)
    c = np.c_[iC(D.b.values), iS(D.j.values, D.b.values), iR(D.k.values, D.b.values), iO(D.p.values)].ravel()
    return sp.csr_matrix((np.ones(4 * n), (r, c)), shape=(n, NU))


def constraints(D, W=1e3):
    """Gauge from the data subset D (review 2): per bin, sum over ALL families / stations present in D (sampled or not, so the
    reference set does not change when one drops out); per family / station, sum over its sampled bins; sum_b C_b = 0."""
    js_all = sorted(D.j.unique()); ks_all = sorted(D.k.unique())
    sjb = set(zip(D.j, D.b)); skb = set(zip(D.k, D.b))
    r, c, v = [], [], []; k = 0
    for b in range(nb):
        r += [k] * len(js_all); c += [iS(j, b) for j in js_all]; v += [W] * len(js_all); k += 1
        r += [k] * len(ks_all); c += [iR(kk, b) for kk in ks_all]; v += [W] * len(ks_all); k += 1
    for j in js_all:
        bs = [b for b in range(nb) if (j, b) in sjb]; r += [k] * len(bs); c += [iS(j, b) for b in bs]; v += [W] * len(bs); k += 1
    for kk in ks_all:
        bs = [b for b in range(nb) if (kk, b) in skb]; r += [k] * len(bs); c += [iR(kk, b) for b in bs]; v += [W] * len(bs); k += 1
    r += [k] * nb; c += [iC(b) for b in range(nb)]; v += [W] * nb; k += 1
    return sp.csr_matrix((v, (r, c)), shape=(k, NU))


QUAKES = {'Petrolia 2021': '2021-12-20T20:10', 'Ferndale 2022': '2022-12-20T10:34', 'M7 2024': '2024-12-05T18:44'}
# SRCRCV_BREAKS: 'quakes' (default) | 'none' (no smoothing breaks; steps still measured at the quakes) | 'placebo' (breaks AND step
# windows at three quake-free dates instead) -> tests that the breaks do not create the steps
BREAKS = os.environ.get('SRCRCV_BREAKS', 'quakes')
if BREAKS == 'placebo':
    QUAKES = {'placebo 2013': '2013-06-15T00:00', 'placebo 2016': '2016-03-01T00:00', 'placebo 2019': '2019-02-01T00:00'}
QT = [np.datetime64(pd.Timestamp(q)) for q in QUAKES.values()]


def smoothing(lam, damp=0.02):
    r, c, v = [], [], []; k = 0
    dt = np.diff(bins).astype('timedelta64[D]').astype(float) / 90.0
    for base in [lambda b: iC(b)] + [lambda b, j=j: iS(j, b) for j in range(J)] + [lambda b, kk=kk: iR(kk, b) for kk in range(K)]:
        for b in range(nb - 1):
            if BREAKS != 'none' and any(bins[b] < q <= bins[b + 1] for q in QT):   # allow a step at the break dates
                continue
            w = lam / np.sqrt(max(dt[b], 1.0)); r += [k, k]; c += [base(b), base(b + 1)]; v += [-w, w]; k += 1
    for u in range(oS, oO):
        r.append(k); c.append(u); v.append(damp); k += 1
    return sp.csr_matrix((v, (r, c)), shape=(k, NU))


def solve(D, lam, iters=3, dvals=None):
    G = design(D); w0 = 1.0 / D.sig.values; w = w0.copy(); R = smoothing(lam); d = D.d.values if dvals is None else dvals
    CON = constraints(D)
    for _ in range(iters):
        A = sp.vstack([G.multiply(w[:, None]).tocsr(), R, CON]).tocsr()
        x = lsqr(A, np.r_[d * w, np.zeros(R.shape[0] + CON.shape[0])], atol=1e-10, btol=1e-10, iter_lim=20000)[0]
        z = (d - G @ x) * w0; s = 1.4826 * np.median(np.abs(z)) + 1e-12
        w = w0 * np.sqrt(np.where(np.abs(z) / s <= HUBER, 1.0, HUBER * s / np.abs(z)))     # Huber row weights
    return x, w, G


# ---------------------------------------------------------------- lambda: 5-fold leave-pairs-out CV, 1-SE rule toward less smoothing
rng = np.random.default_rng(1); fold = rng.permutation(NP) % 5
LAMS = [0.3, 1, 3, 10, 30, 100, 300]; cvm, cvs = [], []
for lam in LAMS:
    ef = []
    for f in range(5):
        tr = fold[P.p.values] != f; x, _, _ = solve(P[tr], lam, iters=2)
        te = P[~tr]; pred = design(te) @ x
        rr = pd.Series(te.d.values - pred).groupby(te.p.values).transform(lambda z: z - z.mean()).values
        ef.append(np.mean((rr / te.sig.values) ** 2))
    cvm.append(np.mean(ef)); cvs.append(np.std(ef) / np.sqrt(5))
i0 = int(np.argmin(cvm)); lam = next(l for l, m in zip(LAMS, cvm) if m <= cvm[i0] + cvs[i0])
print('CV: ' + ', '.join(f'{l:g}:{m:.3f}±{s:.3f}' for l, m, s in zip(LAMS, cvm, cvs)) + f' -> min {LAMS[i0]:g}, 1-SE choice {lam:g}', flush=True)

x, w, G = solve(P, lam)
R_ = smoothing(lam); A = sp.vstack([G.multiply(w[:, None]).tocsr(), R_, constraints(P)]).tocsr()
NOCOV = os.environ.get('SRCRCV_NOCOV', '0') == '1' or NU > 9000     # dense covariance too big (30-d bins): skip; errors come from MC / empirical null
res = P.d.values - G @ x
if NOCOV:
    trH = float('nan'); chi2 = np.sum((res * w) ** 2) / len(P); Cov = None; err = np.full(NU, np.nan)
else:
    Cov0 = np.linalg.pinv((A.T @ A).toarray())
    Gw = G.multiply(w[:, None]).tocsr(); trH = float(np.sum((Gw @ Cov0) * Gw.toarray()))
    chi2 = np.sum((res * w) ** 2) / (len(P) - trH)
    Cov = Cov0 * chi2; err = np.sqrt(np.clip(np.diag(Cov), 0, None))
print(f'reduced chi2 {chi2:.2f} (N {len(P)}, tr(H) {trH:.0f})', flush=True)

JK = []
for f in fams:
    JK.append(solve(P[P.fam != f], lam, iters=2)[0][oC:oC + nb])
for s_ in stas:
    JK.append(solve(P[P.sta != s_], lam, iters=2)[0][oC:oC + nb])
JK = np.array(JK); nj = len(JK); errC_jk = np.sqrt((nj - 1) / nj * np.sum((JK - JK.mean(0)) ** 2, 0))

# ---------------------------------------------------------------- trends / significance with the full covariance
t = pd.to_datetime(bins); yr = ((t - t[0]).days / 365.25).values


def stats(ix, bsel):
    v = x[ix]; X_ = np.c_[np.ones(len(ix)), yr[bsel]]
    if Cov is None:
        return float(np.linalg.pinv(X_)[1] @ v), np.nan, np.nan, np.sqrt(np.mean(v ** 2))
    Cb = Cov[np.ix_(ix, ix)]
    L = np.linalg.pinv(X_)[1]; tr_ = L @ v; te_ = np.sqrt(max(L @ Cb @ L, 0))
    try:
        chi = float(v @ np.linalg.pinv(Cb, rcond=1e-8) @ v) / len(ix)
    except Exception:
        chi = np.nan
    return tr_, te_, chi, np.sqrt(np.mean(v ** 2))


ixC = np.arange(oC, oC + nb); pC, eC, chiC, rmsC = stats(ixC, np.arange(nb))
C = pd.DataFrame(dict(date=t, C=x[ixC], C_err_formal=err[ixC], C_err_jk=errC_jk))
fsum = pd.read_csv('data/sci/ducellier/families_summary.csv', dtype={'template': str, 'fam': str}).drop_duplicates('fam').set_index('fam')
sh = pd.read_csv('data/families/shelly_family_locations.csv'); shc = [c for c in sh.columns if c.lower() in ('family', 'fam', 'id', 'idnum')][0]
sh = sh.assign(fam=sh[shc].astype(int).map(lambda v: f'{v:02d}')).set_index('fam').rename(columns={'depth_km': 'depth'})
fsum = pd.concat([fsum[['lat', 'lon', 'depth']], sh[['lat', 'lon', 'depth']]])
REPO = '/data/wsd02/maleen_data/ducellier/gh_catalog/catalog-master'
ST = pd.read_csv(f"{REPO}/data/Ducellier/stations_permanent.txt", sep=r"\s+", header=None,
                 names=["station", "network", "channels", "location", "server", "lat", "lon", "on", "off", "dt"]).drop_duplicates("station").set_index("station")
ST = pd.concat([ST[['lat', 'lon']], pd.read_csv('data/stations/candidate_channels_65km_2008_2026.csv').drop_duplicates('sta').set_index('sta')[['lat', 'lon']]])
ST = ST[~ST.index.duplicated()]
Srows, Rrows = [], []
for j, f in enumerate(fams):
    bs = np.array(sorted(P[P.j == j].b.unique())); ix = np.array([iS(j, b) for b in bs]); tr_, te_, chi, rms = stats(ix, bs)
    Srows.append(dict(fam=f, lat=fsum.lat.get(f, np.nan), lon=fsum.lon.get(f, np.nan), depth=fsum.depth.get(f, np.nan), nbins=len(bs),
                      n_sta=P[P.j == j].sta.nunique(), trend=tr_, trend_err=te_, rms=rms, chi2_vs0=chi))
for k, s_ in enumerate(stas):
    bs = np.array(sorted(P[P.k == k].b.unique())); ix = np.array([iR(k, b) for b in bs]); tr_, te_, chi, rms = stats(ix, bs)
    Rrows.append(dict(sta=s_, lat=ST.lat.get(s_, np.nan), lon=ST.lon.get(s_, np.nan), nbins=len(bs), n_fam=P[P.k == k].fam.nunique(),
                      trend=tr_, trend_err=te_, rms=rms, chi2_vs0=chi, noise_scale=scale.get(s_, np.nan)))
SR, RR = pd.DataFrame(Srows), pd.DataFrame(Rrows)
s_all = np.array([x[iS(j, 0):iS(j, 0) + nb] for j in range(J)]); r_all = np.array([x[iR(k, 0):iR(k, 0) + nb] for k in range(K)])

# ---------------------------------------------------------------- injection-recovery on the real sampling (same sigma, lambda)
QSPAN = np.timedelta64(400, 'D')


QNWIN = max(2, int(round(360 / np.median(np.diff(bins).astype('timedelta64[D]').astype(float)))))   # ~1 yr each side


def qstep(ixf, bsel, q, nwin=None, xv=None, cov=True):
    nwin = QNWIN if nwin is None else nwin
    """mean of up to nwin sampled bins after quake q minus up to nwin before; windows stop at the neighbouring quakes and +-400 d."""
    xv = x if xv is None else xv
    qi = QT.index(q); qprev = QT[qi - 1] if qi > 0 else np.datetime64('1900-01-01'); qnext = QT[qi + 1] if qi + 1 < len(QT) else np.datetime64('2100-01-01')
    pre = [b for b in bsel if max(qprev, q - QSPAN) <= bins[b] < q][-nwin:]
    post = [b for b in bsel if q <= bins[b] < min(qnext, q + QSPAN)][:nwin]
    if len(pre) < 2 or len(post) < 2:
        return np.nan, np.nan
    L = np.zeros(nb); L[post] = 1 / len(post); L[pre] = -1 / len(pre); ix = ixf(np.arange(nb))
    return float(L @ xv[ix]), (float(np.sqrt(max(L @ Cov[np.ix_(ix, ix)] @ L, 0))) if (cov and Cov is not None) else np.nan)


QIN = [q for q in QT if t[0] < pd.Timestamp(q) < t[-1]]
QINJ = QIN[-1] if QIN else None          # inject at the last mainshock in range (M7) if any, else mid-record


def inject(kind, idx, amp=0.5, seed=None):
    """'amp' % step on one family ('s') / station ('r') / everything ('C') at QINJ (or mid-record); returns recovered/true."""
    tb = np.datetime64(QINJ) if QINJ is not None else bins[len(bins) // 2]
    stepb = (bins >= tb).astype(float) * amp
    sel = {'s': P.j.values == idx, 'r': P.k.values == idx, 'C': np.ones(len(P), bool)}[kind]
    truth = np.where(sel, stepb[P.b.values], 0.0); noise = np.random.default_rng(idx + 7 if seed is None else seed).normal(0, P.sig.values)
    xx, _, _ = solve(P, lam, iters=2, dvals=truth + noise)
    ixf = {'C': lambda b: iC(b), 's': lambda b: iS(idx, b), 'r': lambda b: iR(idx, b)}[kind]
    bsel = np.array(sorted(P[sel].b.unique()))
    if QINJ is not None:
        return qstep(ixf, bsel, QINJ, xv=xx, cov=False)[0] / amp
    est = xx[ixf(np.arange(nb))]; return np.polyfit(stepb[bsel], est[bsel], 1)[0] if len(bsel) > 2 else np.nan


recC = (inject('C', 0),)
SR['recovery_0.5pct_step'] = [inject('s', j) for j in range(J)]
RR['recovery_0.5pct_step'] = [inject('r', k) for k in range(K)]
# null calibration: noise only, same sampling/sigma/lambda -> false-alarm rate of |z|>2 for the quake steps
NULL = {}
if QIN:
    zs_s, zs_r = [], []
    for seed in (101, 202):
        xx, _, _ = solve(P, lam, iters=2, dvals=np.random.default_rng(seed).normal(0, P.sig.values))
        for q in QIN:
            for j in range(J):
                v, e = qstep(lambda b, j=j: iS(j, b), sorted(P[P.j == j].b.unique()), q, xv=xx)
                if np.isfinite(v) and e > 0: zs_s.append(v / e)
            for k in range(K):
                v, e = qstep(lambda b, k=k: iR(k, b), sorted(P[P.k == k].b.unique()), q, xv=xx)
                if np.isfinite(v) and e > 0: zs_r.append(v / e)
    NULL = dict(source_false_rate=float(np.mean(np.abs(zs_s) > 2)), receiver_false_rate=float(np.mean(np.abs(zs_r) > 2)),
                source_z_sd=float(np.std(zs_s)), receiver_z_sd=float(np.std(zs_r)))
    print('null calibration (noise only): |z|>2 rate source %.2f, receiver %.2f; sd(z) source %.2f, receiver %.2f (ideal 0.05 / 1.0)' %
          (NULL['source_false_rate'], NULL['receiver_false_rate'], NULL['source_z_sd'], NULL['receiver_z_sd']), flush=True)
# ---------------------------------------------------------------- Monte Carlo errors (review 2 / formal covariance unreliable near
# the quake breaks): NMC noise-only solves with the same sampling, sigma (x sqrt(chi2)) and lambda; error = sd of each estimate
NMC = int(os.environ.get('SRCRCV_NMC', 20))
mcC, mcS, mcR = [], {qn: [] for qn in QUAKES}, {qn: [] for qn in QUAKES}
mcCstep = {qn: [] for qn in QUAKES}; mcStr, mcRtr = [], []; mcSser = []
for i in range(NMC):
    xx, _, _ = solve(P, lam, iters=2, dvals=np.random.default_rng(1000 + i).normal(0, P.sig.values * np.sqrt(max(chi2, 1e-3))))
    mcC.append(xx[oC:oC + nb])
    mcSser.append(xx[oS:oR].reshape(J, nb))          # full source series of each noise-only solve (pair-correlation null)
    for qn, q in zip(QUAKES, QT):
        mcCstep[qn].append(qstep(lambda b: iC(b), np.arange(nb), q, xv=xx, cov=False)[0])
        mcS[qn].append([qstep(lambda b, j=j: iS(j, b), sorted(P[P.j == j].b.unique()), q, xv=xx, cov=False)[0] for j in range(J)])
        mcR[qn].append([qstep(lambda b, k=k: iR(k, b), sorted(P[P.k == k].b.unique()), q, xv=xx, cov=False)[0] for k in range(K)])
    yrs = lambda ix, bs: np.linalg.pinv(np.c_[np.ones(len(bs)), yr[bs]])[1] @ xx[ix]
    mcStr.append([yrs(np.array([iS(j, b) for b in sorted(P[P.j == j].b.unique())]), np.array(sorted(P[P.j == j].b.unique()))) for j in range(J)])
    mcRtr.append([yrs(np.array([iR(k, b) for b in sorted(P[P.k == k].b.unique())]), np.array(sorted(P[P.k == k].b.unique()))) for k in range(K)])
np.savez(f'{OUT}/mc_source_series.npz', S=np.array(mcSser, np.float32), C=np.array(mcC, np.float32), fams=np.array(fams), dates=np.array([str(b) for b in bins]))
# leakage null (pair-pattern review 2026-11-27): data = fitted C + r + o with s = 0, plus real residuals with random signs per
# (station, bin) block (keeps residual correlation shared by families at the same station and bin), through the same solver
NLEAK = int(os.environ.get('SRCRCV_NLEAK', 0))
if NLEAK:
    xl = x.copy(); xl[oS:oR] = 0.0; base = G @ xl; grp = pd.factorize(pd.Series(list(zip(P.k.values, P.b.values))))[0]; lk = []
    for i in range(NLEAK):
        fl = np.random.default_rng(5000 + i).choice([-1.0, 1.0], size=grp.max() + 1)[grp]
        lk.append(solve(P, lam, iters=2, dvals=base + fl * res)[0][oS:oR].reshape(J, nb))
    np.savez(f'{OUT}/leak_source_series.npz', S=np.array(lk, np.float32), fams=np.array(fams), dates=np.array([str(b) for b in bins]))
    print(f'leakage null: {NLEAK} solves saved', flush=True)
C['C_err_mc'] = np.std(mcC, 0); SR['trend_err'] = np.std(mcStr, 0); RR['trend_err'] = np.std(mcRtr, 0)
print(f'Monte Carlo errors from {NMC} noise-only solves: C sd median {np.median(C.C_err_mc):.3f} %', flush=True)
QS = {}
for qn, q in zip(QUAKES, QT):
    QS[qn] = (qstep(lambda b: iC(b), np.arange(nb), q, cov=False)[0], float(np.nanstd(mcCstep[qn])))
    # jackknife spread of the common step as a second error
    SR[f'step_{qn}'] = [qstep(lambda b, j=j: iS(j, b), sorted(P[P.j == j].b.unique()), q, cov=False)[0] for j in range(J)]
    RR[f'step_{qn}'] = [qstep(lambda b, k=k: iR(k, b), sorted(P[P.k == k].b.unique()), q, cov=False)[0] for k in range(K)]
    SR[f'step_err_{qn}'] = np.nanstd(np.array(mcS[qn], float), 0); RR[f'step_err_{qn}'] = np.nanstd(np.array(mcR[qn], float), 0)
    if np.isfinite(QS[qn][0]):
        print(f'{qn}: common step {QS[qn][0]:+.3f} ± {QS[qn][1]:.3f} %; source steps |z|>2: {(np.abs(SR[f"step_{qn}"] / SR[f"step_err_{qn}"]) > 2).sum()}/{SR[f"step_{qn}"].notna().sum()}, '
              f'median {SR[f"step_{qn}"].median():+.3f} %; receiver steps |z|>2: {(np.abs(RR[f"step_{qn}"] / RR[f"step_err_{qn}"]) > 2).sum()}/{RR[f"step_{qn}"].notna().sum()}, '
              f'median {RR[f"step_{qn}"].median():+.3f} %', flush=True)
SR.to_csv(f'{OUT}/source_terms.csv', index=False); RR.to_csv(f'{OUT}/receiver_terms.csv', index=False); C.to_csv(f'{OUT}/common.csv', index=False)
pd.DataFrame(s_all.T, columns=fams).assign(date=t).to_csv(f'{OUT}/source_series.csv', index=False)
pd.DataFrame(r_all.T, columns=stas).assign(date=t).to_csv(f'{OUT}/receiver_series.csv', index=False)
eC = float(np.std([np.linalg.pinv(np.c_[np.ones(nb), yr])[1] @ c_ for c_ in mcC])); print(f'common C: trend {pC:+.4f} ± {eC:.4f} %/yr (MC), chi2/n vs 0 {chiC:.2f}, rms {rmsC:.3f} %; 0.5 % common step recovered x{recC[0]:.2f}')
print(f'source terms: median rms {SR.rms.median():.3f} %, chi2/n vs 0 median {SR.chi2_vs0.median():.2f}, |trend|>2σ: {(SR.trend.abs() > 2 * SR.trend_err).sum()}/{J}; '
      f'step recovery median x{SR["recovery_0.5pct_step"].median():.2f}')
print(f'receiver terms: median rms {RR.rms.median():.3f} %, chi2/n vs 0 median {RR.chi2_vs0.median():.2f}, |trend|>2σ: {(RR.trend.abs() > 2 * RR.trend_err).sum()}/{K}; '
      f'step recovery median x{RR["recovery_0.5pct_step"].median():.2f}')
print(SR.round(3).to_string(index=False)); print(RR.round(3).to_string(index=False))

# ---------------------------------------------------------------- figure
fig = plt.figure(figsize=(16, 12)); gs = fig.add_gridspec(3, 3, height_ratios=[1, 1.2, 1.2])
a = fig.add_subplot(gs[0, :]); eb = np.maximum(C.C_err_jk, C.C_err_mc)
a.fill_between(t, C.C - 2 * eb, C.C + 2 * eb, color='0.85', label='±2σ (max of Monte Carlo, jackknife)'); a.plot(t, C.C, 'k.-', label='common to all families and stations')
a.axhline(0, color='r', lw=0.5); a.set_ylabel('dv/v (%)'); a.legend(fontsize=8)
a.set_title(f'Common change C(t): trend {pC:+.4f} ± {eC:.4f} %/yr; {J} families, {K} stations, {len(P)} measurements; λ={lam:g} (1-SE); '
            f'0.5 % step recovered ×{recC[0]:.2f}', fontsize=10)
a = fig.add_subplot(gs[1, :2])
for j, f in enumerate(fams):
    m_ = np.isin(np.arange(nb), P[P.j == j].b.unique()); a.plot(t[m_], s_all[j][m_], '.-', lw=0.8, ms=3, label=f)
a.axhline(0, color='k', lw=0.5); a.set_ylabel('source term s_j (%)'); a.legend(fontsize=6, ncol=6)
a.set_title(f'Source-side (deep) anomalies per family; median 0.5 % step recovery ×{SR["recovery_0.5pct_step"].median():.2f}', fontsize=10)
a = fig.add_subplot(gs[2, :2])
for k, s_ in enumerate(stas):
    m_ = np.isin(np.arange(nb), P[P.k == k].b.unique()); a.plot(t[m_], r_all[k][m_], '.-', lw=0.8, ms=3, label=s_)
a.axhline(0, color='k', lw=0.5); a.set_ylabel('receiver term r_k (%)'); a.legend(fontsize=6, ncol=8)
a.set_title(f'Receiver-side (shallow) anomalies per station; median 0.5 % step recovery ×{RR["recovery_0.5pct_step"].median():.2f}', fontsize=10)
for a_ in fig.axes:
    for q in QT:
        if t[0] < pd.Timestamp(q) < t[-1]: a_.axvline(pd.Timestamp(q), color='tab:red', lw=0.8, ls='--')
coast = pd.read_csv('data/maps/coast_ne10m_mtj.csv')
for gi, (T_, lab) in enumerate([(SR, 'source'), (RR, 'receiver')]):
    a = fig.add_subplot(gs[1 + gi, 2]); a.plot(coast.lon, coast.lat, 'k-', lw=0.6)
    z = (T_.trend / T_.trend_err).values
    sc = a.scatter(T_.lon, T_.lat, c=z, s=70, cmap='RdBu_r', vmin=-3, vmax=3, marker='*' if lab == 'source' else '^', edgecolors='k')
    for r in T_.itertuples(): a.text(r.lon + 0.02, r.lat + 0.02, r.fam if lab == 'source' else r.sta, fontsize=6, clip_on=True)
    a.set_xlim(T_.lon.min() - 0.2, T_.lon.max() + 0.25); a.set_ylim(T_.lat.min() - 0.15, T_.lat.max() + 0.15); a.set_aspect(1.3); plt.colorbar(sc, ax=a, shrink=0.7, label=f'{lab} trend / σ')
    a.set_title(f'{lab} trends (blue = slowing, red = speeding)', fontsize=9)
fig.tight_layout(); png = f'figures/ducellier_srcrcv_{TAG}.png'; fig.savefig(png, dpi=110); print(png)
