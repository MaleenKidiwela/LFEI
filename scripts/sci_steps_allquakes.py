"""Steps at ALL big quakes, several family sets, more paths (plan + Fable plan review + Fable code review, 2026-11-28).
Step times = quakes with PGV >= 1 cm/s at >= 20 stations (data/sci/quake_steps/quake_candidates.csv), events < 30 d apart merged:
  2010-01 M6.5 (+2010-02 M5.9), 2014 M6.8, 2015 M5.7, 2019 M5.6, 2020-03 M5.8 (+03-18 M5.2), 2021-12 M6.2+M5.7,
  2022-12 M6.4 (+2023-01-01 M5.4), 2024 M7.0.
Model per station (as scripts/sci_steps_vs_gradual.py): d_ij = b(tj) - b(ti) + sum_q s_q [H(tj - tq) - H(ti - tq)];
  b random walk on monthly nodes (sd SRW per sqrt(quarter)); data sd sqrt(se^2 + (S0 sfac(sep))^2); Huber IRLS.
Per station and quake: step; sd_ev (delete-20%-of-events jackknife), sd_fam (family jackknife); exclusive pairs (span only this
  quake), distinct pre/post events and families in them; median delay of the post-quake event; model-free median of exclusive pairs;
  synthetic recovery test of the step-vs-gradual trade-off: a GRADUAL -0.03 % change (linear over the year before, or after, the
  quake; no step) is added to the real data -> apparent step / 0.03. (A pure injected step is recovered exactly: unpenalised column.)
Station gate: >= 5 exclusive pairs, >= 3 pre and >= 3 post distinct events, >= 2 families.
Network quantities (median over gated stations), with
  * family table: families with exclusive pairs, their distinct pre-quake events, family-median dv/v (all its exclusive pairs, all
    stations), mean +- se, number slower. Stations see the SAME pre-quake events, so the station count is not independent evidence.
  * network delete-one-family jackknife sd (family dropped at all stations, refit, network median recomputed).
  * random-date null test, matched to the reporting stations and gate; dates stratified (one random day per NBIN-day bin, > 120 d
    from any step time, 2010-01..2026-06, unique); strict (>= 60 % of the reporting stations pass at a date) and conservative
    (>= 3 pass). Reported: z, two-sided empirical fraction about the null mean, largest null excursion, n dates, stations per date.
    Neighbouring dates are correlated (same bracketing events), so z is indicative only.
Close quake pairs (2014+2015, 2019+2020, 2021+2022): also the SUM of the two steps (gated on pairs spanning both and nothing else);
  its null is the single-date null (approximate).
SET: cape | all | near15 (per quake, families within 15 km of any of its epicentres; only that quake)
     nearfar (set all; the target quake's step split into near / far family columns with one shared station background; the null
              fits keep the real split and add a split random-date step; plus a random family-label test at the real quake:
              the same number of near families drawn from the families straddling the quake, NLABEL draws)
     targets: 2024 epicentre < 15 km; 2024 first-7-day aftershock zone; 2015 epicentre < 15 km.
PRIMARY test (declared before running): set all + nearfar 2024 (epicentre 15 km), SRW x1, sep < 100 m. The latter is known to be
  under-powered (5 near families with exclusive pairs, one pre-quake event each) -> expected outcome an upper limit.
Usage: python -I sci_steps_allquakes.py SET [SRW multiplier] [SEPMAX]"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, numpy as np, pandas as pd
from multiprocessing import Pool
R = '/home/seismic/LFE'; DATA = f'{R}/data/sci/repeater_coda_all'; D = os.environ.get('STEPS8_OUT', DATA)   # D = output dir
SET = sys.argv[1]; SRWM = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0; SEPMAX = float(sys.argv[3]) if len(sys.argv) > 3 else 100.0
SRW = 0.008 * SRWM; S0 = 0.03; MINROWS = 20; NJK = 40; SYN = -0.03
NBIN = int(os.environ.get('STEPS8_NULLBIN', 30)); NLABEL = int(os.environ.get('STEPS8_NLABEL', 300))
sfac = lambda sep: np.interp(sep, [0, 50, 75, 125], [1.0, 1.0, 1.8, 3.2])
EQ = [('2010-01 M6.5', '2010-01-10 00:27:39', [(40.652, -124.693), (40.412, -124.961)]),
      ('2014 M6.8', '2014-03-10 05:18:13', [(40.829, -125.134)]),
      ('2015 M5.7', '2015-01-28 21:08:54', [(40.318, -124.607)]),
      ('2019 M5.6', '2019-06-23 03:53:03', [(40.274, -124.300)]),
      ('2020-03 M5.8+5.2', '2020-03-09 02:59:09', [(40.392, -125.094), (40.348, -124.456)]),
      ('2021-12 M6.2+5.7', '2021-12-20 20:10:20', [(40.390, -124.298), (40.298, -124.626)]),
      ('2022-12 M6.4+5.4', '2022-12-20 10:34:25', [(40.525, -124.423), (40.409, -123.971)]),
      ('2024 M7.0', '2024-12-05 18:44:21', [(40.374, -125.022)])]
QN = [e[0] for e in EQ]; QT = pd.to_datetime([e[1] for e in EQ]).values; NQ = len(QN)
OLD6 = [0, 1, 3, 5, 6, 7]                                                 # the 6 step times used before (steps.py)
SUMS = [(1, 2), (3, 4), (5, 6)]
nodes = pd.date_range('2008-01-01', '2027-01-01', freq='MS').values; K = len(nodes)
C = pd.read_csv(f'{R}/data/sci/repeaters_2008_2026/clusters.csv'); C['t'] = pd.to_datetime(C.Time); TT = C.t.values
fl = C[C.fixed_90 >= 0].groupby('fixed_90')[['Latitude', 'Longitude']].median()
incape = fl.Latitude.between(40.15, 40.45) & fl.Longitude.between(-124.75, -124.05)
SALL = pd.read_parquet(f'{DATA}/station_fit.parquet')
SALL = SALL[(SALL.band == '2-4') & (SALL['var'] == 'c8') & (SALL.sep < SEPMAX) & np.isfinite(SALL.dvv)].copy()
SALL['fam'] = C.fixed_90.values[SALL.i]; SALL = SALL[(SALL.fam >= 0) & (C.fixed_90.values[SALL.j] == SALL.fam)]

def dist_km(lat, lon, la2, lo2): return 111.2 * np.hypot(lat - la2, (lon - lo2) * np.cos(np.radians(40.3)))
def near_epi(q, Rk): return fl.index[np.min([dist_km(fl.Latitude.values, fl.Longitude.values, la, lo) for la, lo in EQ[q][2]], 0) < Rk]
def near_aftershock_zone(q, days=7, rk=5.0, nmin=3):
    """families with >= nmin catalog events within rk km (epicentral) in the first `days` after quake q"""
    ev = pd.read_csv(f'{R}/data/sci/repeaters_2008_2026/ncedc_events.txt', sep='|'); ev.columns = [c.strip('# ').strip() for c in ev.columns]
    t = pd.to_datetime(ev.Time).values; a = ev[(t > QT[q]) & (t < QT[q] + np.timedelta64(days, 'D'))]
    n = np.array([(dist_km(a.Latitude.values, a.Longitude.values, la, lo) < rk).sum() for la, lo in zip(fl.Latitude, fl.Longitude)])
    return fl.index[n >= nmin]

def gate(n_excl, n_pre, n_post, nfam): return (n_excl >= 5) & (n_pre >= 3) & (n_post >= 3) & (nfam >= 2)

def interp_row(t):
    x = (t - nodes[0]) / np.timedelta64(1, 'D'); xn = (nodes - nodes[0]) / np.timedelta64(1, 'D')
    k = np.clip(np.searchsorted(xn, x) - 1, 0, K - 2); w = (x - xn[k]) / (xn[k + 1] - xn[k]); return k, w

def hcol(i, j, tq): return (TT[j] > tq).astype(float) - (TT[i] > tq).astype(float)

def ramp(i, j, t0, t1, amp=SYN):
    """pair difference of a gradual change: 0 before t0, linear to amp at t1, amp after"""
    f = lambda t: amp * np.clip((t - t0) / (t1 - t0), 0, 1); return f(TT[j]) - f(TT[i])

def fit(i, j, d, se, sp, qt, splits=(), it=5):
    """steps at qt; splits = [(q, nearmask), ...]: step q then applies to near pairs only, and an extra column (index len(qt) + k)
    to the far pairs. Step columns without any data -> NaN."""
    nq = len(qt); nc = nq + len(splits); n = len(d); A = np.zeros((n, K + nc)); r = np.arange(n)
    ki, wi = interp_row(TT[i]); kj, wj = interp_row(TT[j])
    np.add.at(A, (r, kj), 1 - wj); np.add.at(A, (r, kj + 1), wj); np.add.at(A, (r, ki), -(1 - wi)); np.add.at(A, (r, ki + 1), -wi)
    for q, tq in enumerate(qt): A[:, K + q] = hcol(i, j, tq)
    for k, (q, nm) in enumerate(splits):
        h = A[:, K + q].copy(); A[:, K + q] = h * nm; A[:, K + nq + k] = h * ~nm
    empty = ~np.any(A[:, K:] != 0, 0)
    Dm = np.zeros((K - 1, K + nc)); Dm[np.arange(K - 1), np.arange(K - 1)] = -1; Dm[np.arange(K - 1), np.arange(1, K)] = 1
    Dm /= SRW * np.sqrt(1 / 3)
    g = np.zeros((1, K + nc)); g[0, :K] = 100 / K
    sig = np.sqrt(se ** 2 + (S0 * sfac(sp)) ** 2); hub = np.ones(n)
    for _ in range(it):
        W = hub / sig
        m = np.linalg.lstsq(np.vstack([A * W[:, None], Dm, g]), np.concatenate([d * W, np.zeros(K - 1), [0]]), rcond=None)[0]
        res = np.abs(d - A @ m) / sig; hub = np.where(res < 1.5, 1, np.sqrt(1.5 / res))
    st = m[K:].copy(); st[empty] = np.nan
    return st, m[:K]

def counts(i, j, fam, sel):
    return int(sel.sum()), len(np.unique(i[sel])), len(np.unique(j[sel])), len(np.unique(fam[sel]))

def jk_sd(B, fac):
    B = np.array(B, float)
    if B.ndim == 1: B = B[:, None]
    mu = np.nanmean(B, 0); return np.sqrt(fac * np.nanmean((B - mu) ** 2, 0))

G = {}; STS = []; SPLITQ = None; SPLIT_MASK = None; LABEL_POOL = None; LABEL_K = 0     # set before each Pool (fork)

def splits_for(fam, nearfams=None):
    if SPLITQ is None: return [], None
    nm = np.isin(fam, SPLIT_MASK if nearfams is None else nearfams); return [(SPLITQ, nm)], nm

def straddle(i, j): return np.array([(TT[i] < tq) & (TT[j] > tq) for tq in QT])

def station(s):
    i, j, d, se, sp, fam = G[s]; rng = np.random.default_rng(0)
    spl, nm = splits_for(fam)
    sub = lambda kk: [(SPLITQ, nm[kk])] if nm is not None else []
    S_ = straddle(i, j); ns = S_.sum(0); excl = S_ & (ns == 1)[None]
    st, bg = fit(i, j, d, se, sp, QT, spl)
    ev = np.unique(np.r_[i, j]); n = len(ev); dd = max(1, int(0.2 * n)); Bev = []
    for _ in range(NJK):
        drop = rng.choice(ev, dd, replace=False); kk = ~(np.isin(i, drop) | np.isin(j, drop))
        Bev.append(fit(i[kk], j[kk], d[kk], se[kk], sp[kk], QT, sub(kk))[0])
    Bev = np.array(Bev); fev = (n - dd) / dd; sdev = jk_sd(Bev, fev)
    uf = np.unique(fam); nf = len(uf); Bf = np.full((0, len(st)), np.nan); ffac = np.nan
    if nf >= 2:
        if nf <= 30: draws = [[f] for f in uf]; ffac = nf - 1
        else: dfm = max(1, int(0.2 * nf)); draws = [rng.choice(uf, dfm, replace=False) for _ in range(30)]; ffac = (nf - dfm) / dfm
        Bf = np.array([fit(i[kk], j[kk], d[kk], se[kk], sp[kk], QT, sub(kk))[0] if kk.sum() >= 5 else np.full(len(st), np.nan)
                       for kk in (~np.isin(fam, dr) for dr in draws)])
    sdf = jk_sd(Bf, ffac) if len(Bf) >= 2 else np.full(len(st), np.nan)
    yr = np.timedelta64(365, 'D'); rows = []
    for q in range(NQ):
        sel = excl[q]; c = counts(i, j, fam, sel)
        lpre = (fit(i, j, d + ramp(i, j, QT[q] - yr, QT[q]), se, sp, QT, spl)[0][q] - st[q]) / SYN
        lpost = (fit(i, j, d + ramp(i, j, QT[q], QT[q] + yr), se, sp, QT, spl)[0][q] - st[q]) / SYN
        row = dict(sta=s, quake=QN[q], step=st[q], sd_ev=sdev[q], sd_fam=sdf[q],
                   jk_nan=int(np.isnan(Bev[:, q]).sum() + (np.isnan(Bf[:, q]).sum() if len(Bf) else 0)),
                   n_excl=c[0], n_pre=c[1], n_post=c[2], nfam_excl=c[3],
                   delay_med=np.median((TT[j[sel]] - QT[q]) / np.timedelta64(1, 'D')) if sel.any() else np.nan,
                   mf=np.median(d[sel]) if sel.any() else np.nan, syn_ramp_pre=lpre, syn_ramp_post=lpost, npair=len(d), nev=n, nfam=nf)
        if nm is not None and q == SPLITQ:
            cn = counts(i, j, fam, sel & nm); cf = counts(i, j, fam, sel & ~nm)
            row.update(step=np.nan, step_near=st[q], step_far=st[NQ], sd_ev_near=sdev[q], sd_ev_far=sdev[NQ],
                       sd_ev_diff=jk_sd(Bev[:, q] - Bev[:, NQ], fev)[0],
                       sd_fam_diff=jk_sd(Bf[:, q] - Bf[:, NQ], ffac)[0] if len(Bf) >= 2 else np.nan,
                       n_excl_near=cn[0], n_pre_near=cn[1], n_post_near=cn[2], nfam_near=cn[3],
                       n_excl_far=cf[0], n_pre_far=cf[1], n_post_far=cf[2], nfam_far=cf[3],
                       mf_near=np.median(d[sel & nm]) if (sel & nm).any() else np.nan, mf_far=np.median(d[sel & ~nm]) if (sel & ~nm).any() else np.nan)
        rows.append(row)
    for a, b in SUMS:
        if SPLITQ in (a, b): continue
        sel = S_[a] & S_[b] & (ns == 2); c = counts(i, j, fam, sel)
        rows.append(dict(sta=s, quake=f'{QN[a]} + {QN[b]}', step=st[a] + st[b], sd_ev=jk_sd(Bev[:, a] + Bev[:, b], fev)[0],
                         sd_fam=jk_sd(Bf[:, a] + Bf[:, b], ffac)[0] if len(Bf) >= 2 else np.nan,
                         n_excl=c[0], n_pre=c[1], n_post=c[2], nfam_excl=c[3], npair=len(d), nev=n, nfam=nf,
                         mf=np.median(d[sel]) if sel.any() else np.nan,
                         delay_med=np.median((TT[j[sel]] - QT[b]) / np.timedelta64(1, 'D')) if sel.any() else np.nan))
    if SET == 'cape':                                                           # old 6-step model, same station + pairs
        s6 = fit(i, j, d, se, sp, QT[OLD6])[0]
        for k, q in enumerate(OLD6): rows[q]['step_old6'] = s6[k]
    return rows, (s, st, bg, TT[ev].min(), TT[ev].max())

def null_date(tr):
    out = []
    for s in STS:
        i, j, d, se, sp, fam = G[s]
        sel = (TT[i] < tr) & (TT[j] > tr)
        if sel.sum() < 5: continue
        sel = sel & ~straddle(i, j).any(0)
        spl, nm = splits_for(fam)
        if nm is not None: spl = spl + [(NQ, nm)]                              # keep the real split, split the random step too
        st = fit(i, j, d, se, sp, np.r_[QT, tr], spl)[0]
        c = counts(i, j, fam, sel); row = dict(t=tr, sta=s, step=st[NQ], n_excl=c[0], n_pre=c[1], n_post=c[2], nfam_excl=c[3])
        if nm is not None:
            cn = counts(i, j, fam, sel & nm); cf = counts(i, j, fam, sel & ~nm)
            row.update(step=np.nan, step_near=st[NQ], step_far=st[NQ + 2], ok_near=bool(gate(*cn)), ok_far=bool(gate(*cf)))
        out.append(row)
    return out

def fam_refit(f):
    """network delete-one-family: refit every station where family f has data"""
    out = {}
    for s in STS:
        i, j, d, se, sp, fam = G[s]
        if not (fam == f).any(): continue
        kk = fam != f
        if kk.sum() < 5: out[s] = None; continue
        spl, nm = splits_for(fam[kk]); out[s] = fit(i[kk], j[kk], d[kk], se[kk], sp[kk], QT, spl)[0]
    return f, out

def label_draw(seed):
    """random family-label test: same number of 'near' families drawn among the families straddling the split quake"""
    rng = np.random.default_rng(1000 + seed); nearf = rng.choice(LABEL_POOL, LABEL_K, replace=False); v = []
    for s in STS:
        i, j, d, se, sp, fam = G[s]
        spl, nm = splits_for(fam, nearf); st = fit(i, j, d, se, sp, QT, spl)[0]
        S_ = straddle(i, j); sel = S_[SPLITQ] & (S_.sum(0) == 1)
        if gate(*counts(i, j, fam, sel & nm)) and gate(*counts(i, j, fam, sel & ~nm)): v.append(st[SPLITQ] - st[NQ])
    return np.median(v) if len(v) >= 3 else np.nan

def dates_null():
    rng = np.random.default_rng(7); lo, hi = np.datetime64('2010-01-01'), np.datetime64('2026-06-01'); out = []
    for e in np.arange(lo, hi, np.timedelta64(NBIN, 'D')):
        tr = e + np.timedelta64(int(rng.uniform(0, NBIN)), 'D')
        if tr < hi and not (np.abs((QT - tr) / np.timedelta64(1, 'D')) < 120).any(): out.append(tr)
    return out

def matched_null(N, stas, col, okcol, frac):
    need = max(3, int(np.ceil(frac * len(stas)))); x = N[N.sta.isin(stas)]
    ok = gate(x.n_excl, x.n_pre, x.n_post, x.nfam_excl) if okcol is None else x[okcol].astype(bool)
    v = [(np.median(gg[col]), gg.sta.nunique()) for t, gg in x[ok].groupby('t') if gg.sta.nunique() >= need]
    return np.array([a for a, _ in v]), np.array([b for _, b in v])

def fam_table(sub, q, famsel=None, label=''):
    """families with exclusive pairs at quake q (or a sum pair (a, b)): family-median dv/v over all its exclusive pairs, all stations"""
    rows = []
    for s in STS:
        i, j, d, se, sp, fam = G[s]; S_ = straddle(i, j); ns = S_.sum(0)
        sel = (S_[q[0]] & S_[q[1]] & (ns == 2)) if isinstance(q, tuple) else (S_[q] & (ns == 1))
        if famsel is not None: sel &= np.isin(fam, famsel)
        rows += [dict(fam=f, i=a, d=b, sta=s) for f, a, b in zip(fam[sel], i[sel], d[sel])]
    X = pd.DataFrame(rows, columns=['fam', 'i', 'd', 'sta'])
    F = X.groupby('fam').agg(fam_med=('d', 'median'), n_rows=('d', 'size'), n_pre=('i', 'nunique'), n_sta=('sta', 'nunique')).reset_index()
    F['subset'] = sub; F['quake'] = QN[q] if not isinstance(q, tuple) else f'{QN[q[0]]} + {QN[q[1]]}'; F['group'] = label
    return F

def fam_summary(F):
    if not len(F): return dict(fam_n=0)
    v = F.fam_med.values
    return dict(fam_n=len(v), fam_npre=int(F.n_pre.sum()), fam_median=np.median(v), fam_mean=v.mean(),
                fam_se=v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan, fam_nslower=int((v < 0).sum()))

def report(sub, T, N, FJ, STF, nfam_set, qlab, x, idx, ncol='step', okcol=None, mfcol='mf', famtab=None, extra=None):
    """x = gated station rows; idx(vec) -> the quantity from a station step vector"""
    r = dict(subset=sub, quake=qlab, n_sta=len(x))
    if famtab is not None: r.update(fam_summary(famtab))
    if len(x) < 3: print(f'{sub} | {qlab}: {len(x)} stations pass the gate -> not reported', flush=True); return r
    stas = list(x.sta); md = np.median([idx(STF[s]) for s in stas])
    th = []                                                                     # network delete-one-family jackknife
    for f, out in FJ.items():
        v = [idx(out.get(s, STF[s])) for s in stas if out.get(s, STF[s]) is not None]; v = [a for a in v if np.isfinite(a)]
        th.append(np.median(v) if v else np.nan)
    th = np.array(th + [md] * max(0, nfam_set - len(th))); th = th[np.isfinite(th)]
    r.update(median=md, fjk_sd=np.sqrt((len(th) - 1) / len(th) * np.sum((th - th.mean()) ** 2)),
             frac_slower=float(np.mean([idx(STF[s]) < 0 for s in stas])), mf=x[mfcol].median() if mfcol in x else np.nan,
             delay=x.delay_med.median() if 'delay_med' in x else np.nan,
             ramp_pre=x.syn_ramp_pre.median() if 'syn_ramp_pre' in x else np.nan, ramp_post=x.syn_ramp_post.median() if 'syn_ramp_post' in x else np.nan)
    txt = []
    for lab, fr in (('strict', 0.6), ('cons', 0.0)):
        nm, nst = matched_null(N, stas, ncol, okcol, fr); r[f'n_null_{lab}'] = len(nm)
        if len(nm) < 30: txt.append(f'{lab}: {len(nm)} dates -> not testable'); continue
        mu, sd = nm.mean(), nm.std()
        r.update({f'null_mean_{lab}': mu, f'null_sd_{lab}': sd, f'z_{lab}': (md - mu) / sd, f'frac2_{lab}': np.mean(np.abs(nm - mu) >= abs(md - mu)),
                  f'maxexc_{lab}': np.max(np.abs(nm - mu)), f'null_nsta_{lab}': np.median(nst)})
        txt.append(f'{lab}: z {r[f"z_{lab}"]:+.1f}, {np.sum(np.abs(nm - mu) >= abs(md - mu))}/{len(nm)} dates as extreme, largest null {r[f"maxexc_{lab}"]:.4f}, ~{np.median(nst):.0f} sta/date')
    if extra: r.update(extra if isinstance(extra, dict) else dict(note=extra))
    fs = f'families {r["fam_n"]} ({r.get("fam_nslower", 0)} slower), family mean {r.get("fam_mean", np.nan):+.4f}+-{r.get("fam_se", np.nan):.4f}' if famtab is not None else ''
    print(f'{sub} | {qlab}: {len(x)} sta; median {md:+.4f} +- {r["fjk_sd"]:.4f} (family jackknife); model-free {r["mf"]:+.4f}; {fs}; '
          + '; '.join(txt) + f'; post delay {r["delay"]:.0f} d; ramp leak pre {r["ramp_pre"]:.2f} post {r["ramp_post"]:.2f}'
          + (f'; {extra}' if extra else ''), flush=True)
    return r

def run(sub, fams, split=None):
    global G, STS, SPLITQ, SPLIT_MASK
    CUR = SALL[SALL.fam.isin(fams)]; cnt = CUR.groupby('sta').size(); STS = list(cnt[cnt >= MINROWS].index)
    G = {s: tuple(g[c].to_numpy() for c in ('i', 'j', 'dvv', 'dvv_se', 'sep', 'fam')) for s, g in CUR[CUR.sta.isin(STS)].groupby('sta')}
    SPLITQ, SPLIT_MASK = split if split is not None else (None, None)
    if not STS: return None
    with Pool(12) as p: R_ = p.map(station, STS)
    T = pd.DataFrame([x for o, _ in R_ for x in o]); T['subset'] = sub; T['nfam_set'] = CUR.fam.nunique()
    T['cape_frac'] = incape[CUR.fam.unique()].mean()
    STF = {s: st for _, (s, st, bg, a, b) in R_}
    with Pool(12) as p: N = pd.DataFrame([x for o in p.map(null_date, dates_null()) for x in o])
    N['subset'] = sub
    # families straddling any step time (deleting any other family leaves the steps essentially unchanged)
    fstr = np.unique(np.concatenate([g[5][straddle(g[0], g[1]).any(0)] for g in G.values()]))
    with Pool(12) as p: FJ = dict(p.map(fam_refit, fstr))
    return dict(T=T, N=N, STF=STF, FJ=FJ, nfam=CUR[CUR.sta.isin(STS)].fam.nunique(),
                BG={f'{sub}__{s.replace(".", "_")}': bg for _, (s, st, bg, a, b) in R_})

if __name__ == '__main__':
    tag = f'srw{SRWM:g}_sep{SEPMAX:g}'; TA, NA, SA, FA, BG = [], [], [], [], {}
    gated = lambda x: x[gate(x.n_excl, x.n_pre, x.n_post, x.nfam_excl)]
    if SET in ('cape', 'all') or (SET.startswith('near') and SET != 'nearfar'):
        if SET in ('cape', 'all'): jobs = [(SET, fl.index[incape] if SET == 'cape' else fl.index, list(range(NQ)) + SUMS)]
        else: jobs = [(f'{SET}_{QN[q].split()[0]}', near_epi(q, float(SET[4:])), [q]) for q in range(NQ)]
        for sub, fams, targets in jobs:
            o = run(sub, fams)
            if o is None: print(f'{sub}: no stations ({len(fams)} families)'); continue
            print(f'{sub}: {len(fams)} families in set, {incape[fams].mean():.0%} inside the Cape box', flush=True)
            T, N = o['T'], o['N']
            for q in targets:
                qlab = QN[q] if not isinstance(q, tuple) else f'{QN[q[0]]} + {QN[q[1]]}'
                idx = (lambda v, q=q: v[q]) if not isinstance(q, tuple) else (lambda v, q=q: v[q[0]] + v[q[1]])
                F = fam_table(sub, q); FA.append(F)
                SA.append(report(sub, T, N, o['FJ'], o['STF'], o['nfam'], qlab, gated(T[T.quake == qlab]), idx, famtab=F,
                                 extra='sum: single-date null, approximate' if isinstance(q, tuple) else None))
            if SET == 'cape':
                x = gated(T[T.step_old6.notna()])
                for q in x.quake.unique():
                    y = x[x.quake == q]; print(f'  same stations/pairs, {q}: 8-step median {y.step.median():+.4f} vs old 6-step {y.step_old6.median():+.4f} ({len(y)} sta)')
            TA.append(T); NA.append(N); BG.update(o['BG'])
    elif SET == 'nearfar':
        q24, q15 = QN.index('2024 M7.0'), QN.index('2015 M5.7')
        for sub, q, fams in (('nearfar_2024_epi15', q24, near_epi(q24, 15)), ('nearfar_2024_aftzone', q24, near_aftershock_zone(q24)),
                             ('nearfar_2015_epi15', q15, near_epi(q15, 15))):
            print(f'{sub}: near families {len(fams)} ({incape[fams].mean():.0%} in Cape box)', flush=True)
            o = run(sub, fl.index, (q, np.asarray(fams))); T, N = o['T'], o['N']
            N['diff'] = N.step_near - N.step_far; N['ok_nf'] = N.ok_near & N.ok_far
            x = T[T.quake == QN[q]]
            x = x[gate(x.n_excl_near, x.n_pre_near, x.n_post_near, x.nfam_near) & gate(x.n_excl_far, x.n_pre_far, x.n_post_far, x.nfam_far)]
            Fn = fam_table(sub, q, np.asarray(fams), 'near'); Ff = fam_table(sub, q, np.setdiff1d(fl.index, fams), 'far'); FA += [Fn, Ff]
            pool_f = np.unique(np.concatenate([g[5][straddle(g[0], g[1])[q]] for g in G.values()]))
            LABEL_POOL, LABEL_K = pool_f, int(np.isin(pool_f, fams).sum())          # module globals, read by label_draw after fork
            with Pool(12) as p: LN = np.array(p.map(label_draw, range(NLABEL))); LN = LN[np.isfinite(LN)]
            for col, idx, F, mfc in (('step_near', lambda v: v[q], Fn, 'mf_near'), ('step_far', lambda v: v[NQ], Ff, 'mf_far'),
                                     ('diff', lambda v: v[q] - v[NQ], None, None)):
                ex = None
                if col == 'diff':
                    md = np.median([idx(o['STF'][s]) for s in x.sta]) if len(x) else np.nan
                    ex = dict(label_n=len(LN), label_K=LABEL_K, label_pool=len(pool_f), label_mean=LN.mean() if len(LN) else np.nan,
                              label_sd=LN.std() if len(LN) else np.nan,
                              label_frac2=np.mean(np.abs(LN - LN.mean()) >= abs(md - LN.mean())) if len(LN) else np.nan)
                SA.append(dict(report(f'{sub}:{col}', T, N, o['FJ'], o['STF'], o['nfam'], QN[q], x, idx, ncol=col, okcol='ok_nf',
                                      mfcol=mfc, famtab=F, extra=ex), quantity=col))
            TA.append(T); NA.append(N); BG.update(o['BG'])
    else: raise SystemExit(f'unknown SET {SET}')
    pd.concat(TA).to_parquet(f'{D}/steps8_{SET}_{tag}.parquet'); pd.concat(NA).to_parquet(f'{D}/steps8_null_{SET}_{tag}.parquet')
    pd.DataFrame(SA).to_csv(f'{D}/steps8_summary_{SET}_{tag}.csv', index=False); pd.concat(FA).to_csv(f'{D}/steps8_families_{SET}_{tag}.csv', index=False)
    np.savez(f'{D}/steps8_bg_{SET}_{tag}.npz', nodes=nodes, **BG)
