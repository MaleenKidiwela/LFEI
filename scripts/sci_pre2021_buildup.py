#!/usr/bin/env python
"""Did repeaters (and seismicity) build up before the 2021-12-20 Petrolia doublet (ML 5.65 16.5 km + Mw 6.2 27 km, 11 s apart)?

User's finding (2026-11-29, interactive atlas): 19-22 km MFZ-east families near the ML 5.65 (patch S) and 28-31 km families near the
Mw 6.2 (patch D) active 2016/2020 -> 2021-12. Plan: scratchpad plan_pre2021_buildup.md (Fable plan review GO-with-changes, 14 changes
adopted; see the REVISION section there).

Primary statistic = fixed (prospective) family sets: families with >= K events before a set date; only their later events are counted
(a family can never be created by the events it is counted in). Product events (data/sci/slip_history/events.csv, version allM) are
already chain-collapsed (< 1 d chains keep the largest).

Stages (all run by `python -I scripts/sci_pre2021_buildup.py [NSIM]`):
  series     yearly fixed-set series of S (sets 2012/2014/2015/2017, K = 2/3), exposure-rate series, catalog series, D series
  tests      H_ramp, H_step, H_recovery, H_drop (conditional binomial / Poisson log-linear); R(T) T = 2, 3, 5 (prospective and two-sided)
  variants   magnitude floor 2.2, no foreshock, in-patch M>=4 aftershock mask, local quake mask, K = 3, _90 catalog, event-location
             assignment, box jitter, leave-one-family-out
  synth      synthetic null (gamma renewal, constant rate, detection thinning) -> P of every statistic; synthetic recovery test; drop power
  randdate   random-date null test of R(T) for S (repeaters and catalog), with effective number of independent windows
  scan       look-elsewhere scan of R(T) over all patches x end dates; S's rank globally / at the doublet / among pre-mainshock patches
  q2         same statistics before every other M >= 5.5 (patches within 30 km of the hypocentre)
  q3         foreshock statistics: M >= 5 within R km / dt yr before M >= 6 (time-shuffle null), forward fraction; D before the M5.1
  q4         descriptive timeline of M >= 4 near the doublet line
Outputs: data/sci/pre2021_buildup/*.csv, summary.json; figures/pre2021_buildup.png
"""
import sys, json, glob, importlib.util
import numpy as np, pandas as pd
from scipy.stats import binom, norm, chi2
from scipy.optimize import minimize

R = '/home/seismic/LFE'; OUT = f'{R}/data/sci/pre2021_buildup'; FIG = f'{R}/figures/pre2021_buildup.png'
NSIM = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
rng = np.random.default_rng(20261129)
spec = importlib.util.spec_from_file_location('sh', f'{R}/scripts/sci_slip_history.py'); sh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sh)
dyr, km = sh.dyr, sh.km

# ---------------------------------------------------------------- definitions (fixed before computing; from the user's selection)
TD = float(dyr(['2021-12-20T20:10:20.31'])[0])          # doublet (ML 5.65 origin; Mw 6.2 11.0 s later)
T_M64 = float(dyr(['2022-12-20T10:34:24.77'])[0])       # 2022 M6.4 (ends the 1-yr post window)
T_M51 = float(dyr(['2021-07-18T06:46:12.65'])[0])       # deep M5.12 under patch D
HYP_S = (40.297833, -124.626, 16.51); HYP_D = (40.3901667, -124.298, 27.04)
S_BOX = dict(lat=(40.27, 40.345), lon=(-124.645, -124.455), z=(17.5, 25.0))
D_CEN = (40.31, -124.37); D_RH = 10.0; D_ZMIN = 24.0
B0 = 2012.0                                              # product: before 2012 = ramp (left-censored), never baseline
TS = (2, 3, 5)
FORESHOCK_ID = 'nc73664101'                              # placeholder; resolved below from time 2021-12-20 14:25 (M3.98)
MFLOOR = 2.2


def inbox(la, lo, z, b=S_BOX, dlat=(0, 0), dlon=(0, 0), dz=(0, 0)):
    la, lo, z = np.asarray(la), np.asarray(lo), np.asarray(z)
    return ((la >= b['lat'][0] + dlat[0]) & (la <= b['lat'][1] + dlat[1]) & (lo >= b['lon'][0] + dlon[0]) & (lo <= b['lon'][1] + dlon[1])
            & (z >= b['z'][0] + dz[0]) & (z <= b['z'][1] + dz[1]))


def in_d(la, lo, z): return (km(la, lo, *D_CEN) <= D_RH) & (np.asarray(z) > D_ZMIN)


# ---------------------------------------------------------------- data
def load(suffix=''):
    E = pd.read_csv(f'{R}/data/sci/slip_history/events{suffix}.csv'); E = E[E.version == 'allM'].copy()
    F = pd.read_csv(f'{R}/data/sci/slip_history/families{suffix}.csv'); F = F[F.n_allM.notna()].set_index('fam')
    E = E[E.fam.isin(F.index)].sort_values('yr').reset_index(drop=True)
    E['flat'] = E.fam.map(F.Latitude); E['flon'] = E.fam.map(F.Longitude); E['fz'] = E.fam.map(F.depth)
    return E, F


E, F = load()
T_END = float(E.yr.max())
C = sh.load_comcat(); C = C[C.yr >= 2008].reset_index(drop=True)
T_END = min(T_END, float(C.yr.max()))
QS = C[C.mag >= 5.5][['id', 'yr', 'latitude', 'longitude', 'depth', 'mag']].sort_values('yr').reset_index(drop=True)
fs = E[(E.yr > TD - 6 / 24 / 365.25 - 0.001) & (E.yr < TD) & (E.Magnitude > 3.9)]
FORESHOCK_ID = fs.EventID.iloc[0] if len(fs) else None
print(f'T_END {T_END:.3f}; doublet {TD:.4f}; foreshock event in families: {FORESHOCK_ID} '
      f'{fs[["yr","Magnitude","fam"]].values.tolist() if len(fs) else ""}', flush=True)


def local_quakes(la, lo):
    """quakes within 3 Wells & Coppersmith rupture lengths of a point (variant mask, 1 yr)."""
    d = km(QS.latitude.values, QS.longitude.values, la, lo); return QS[d <= 3 * sh.wc_length_km(QS.mag.values)].yr.values


def mask_intervals(qt, L=1.0): return [(t, t + L) for t in qt]


def overlap(a, b, iv):
    """length of [a, b) covered by the union of intervals iv."""
    if not iv or b <= a: return 0.0
    s = sorted((max(a, x), min(b, y)) for x, y in iv if y > a and x < b)
    tot, cur0, cur1 = 0.0, None, None
    for x, y in s:
        if cur1 is None or x > cur1:
            if cur1 is not None: tot += cur1 - cur0
            cur0, cur1 = x, y
        else: cur1 = max(cur1, y)
    if cur1 is not None: tot += cur1 - cur0
    return tot


def inmask(t, iv):
    t = np.asarray(t, float); m = np.zeros(len(t), bool)
    for x, y in iv: m |= (t >= x) & (t < y)
    return m


# ---------------------------------------------------------------- core statistics on an event table (columns fam, yr)
def fixed_set(Ep, tdef, K=2):
    """families with >= K events before tdef; returns (family ids, their events at or after tdef)."""
    pre = Ep[Ep.yr < tdef].groupby('fam').size(); fam = pre[pre >= K].index
    return fam, Ep[Ep.fam.isin(fam) & (Ep.yr >= tdef)]


def counts_in(ev_t, a, b, iv=None):
    t = np.asarray(ev_t); m = (t >= a) & (t < b)
    if iv: m &= ~inmask(t, iv)
    return int(m.sum()), (b - a) - (overlap(a, b, iv) if iv else 0.0)


def ratio_test(nw, xw, nb, xb):
    """conditional binomial test of rate nw/xw vs nb/xb (exposures in any common unit). returns ratio, lo, hi, P_ge, P_le."""
    out = sh.binom_test(nw, nb, xw, xb); return dict(ratio=out[0], lo=out[1], hi=out[2], P_ge=out[4], P_le=out[3], n_w=nw, n_b=nb,
                                                    x_w=round(xw, 3), x_b=round(xb, 3))


def poisson_slope(counts, expo, tmid):
    """log-linear Poisson regression rate = exp(a + b (t - mean)); returns b (per yr), LR chi2 1-sided P (b > 0)."""
    counts, expo, tmid = map(np.asarray, (counts, expo, tmid)); x = tmid - tmid.mean()
    nll = lambda p: -(counts * (p[0] + p[1] * x + np.log(expo)) - expo * np.exp(p[0] + p[1] * x)).sum()
    a0 = np.log(max(counts.sum(), 0.5) / expo.sum())
    r = minimize(nll, [a0, 0.0], method='Nelder-Mead', options=dict(xatol=1e-8, fatol=1e-10, maxiter=4000))
    n0 = -(counts * (a0 + np.log(expo)) - expo * np.exp(a0)).sum() if counts.sum() > 0 else 0.0
    lr = max(2 * (n0 - r.fun), 0.0); b = r.x[1]
    return float(b), float(0.5 * chi2.sf(lr, 1)) if b > 0 else 1.0


def hyp_tests(Ep, iv=None, K=2):
    """H_ramp, H_step, H_recovery, H_drop for one patch event table (fixed sets). Exposures in family-years."""
    res = {}
    f17, e17 = fixed_set(Ep, 2017.0, K); n17 = len(f17)
    edges = [2017, 2018, 2019, 2020, 2021, TD]; cnt, ex, tm = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        n, x = counts_in(e17.yr, a, b, iv); cnt.append(n); ex.append(max(x, 1e-6) * max(n17, 1)); tm.append((a + b) / 2)
    b_, p_ = poisson_slope(cnt, ex, tm) if n17 else (np.nan, np.nan)
    res['H_ramp'] = dict(nfam=n17, counts=cnt, slope_per_yr=b_, P=p_)
    f15, e15 = fixed_set(Ep, 2015.0, K)
    nw, xw = counts_in(e15.yr, 2017.0, TD, iv); nb, xb = counts_in(e15.yr, 2015.0, 2017.0, iv)
    res['H_step'] = dict(nfam=len(f15), **ratio_test(nw, xw, nb, xb))
    f12, e12 = fixed_set(Ep, B0, K)
    nw, xw = counts_in(e12.yr, 2017.0, TD, iv); nb, xb = counts_in(e12.yr, B0, 2014.186779, iv)
    res['H_recovery'] = dict(nfam=len(f12), **ratio_test(nw, xw, nb, xb))
    nw, xw = counts_in(e12.yr, 2021.0, TD, iv)
    res['H_recovery_2021'] = dict(nfam=len(f12), **ratio_test(nw, xw, nb, xb))
    nb, xb = counts_in(e17.yr, 2017.0, TD, iv)
    nw, xw = counts_in(e17.yr, TD, min(TD + 1, T_M64), iv); res['H_drop'] = dict(nfam=n17, **ratio_test(nw, xw, nb, xb))
    nw, xw = counts_in(e17.yr, TD, TD + 2, iv); res['H_drop_2yr'] = dict(nfam=n17, **ratio_test(nw, xw, nb, xb))
    return res


RS_RNG = np.random.default_rng(7)


def r_stat(Ep, te, T, K=2, two_sided=False, iv=None, nmc=4000):
    """R(T) at end date te, per-family conditional test (Fable code review fix 3). Fixed set = families with >= K events before t0 = te - T.
    Family i: nb_i = events after its K-th event in [max(B0, t_K), t0) (two-sided: also [te, T_END)), exposure x_i; nw_i = events in
    [t0, te), exposure xw (masks removed). Under a constant per-family rate nw_i | n_i ~ Binomial(n_i, xw / (xw + x_i)).
    Statistic: sum nw_i; expected sum n_i p_i; P_ge by Monte Carlo. returns obs, exp, P_ge, total baseline exposure (fam-yr)."""
    t0 = te - T; pre = Ep[Ep.yr < t0]                     # Ep is sorted by time
    rk = pre.groupby('fam').cumcount().values; tk = pre[rk == K - 1].set_index('fam').yr
    if len(tk) == 0: return np.nan, np.nan, np.nan, 0.0
    ev = Ep[Ep.fam.isin(tk.index)]; et = ev.yr.values; ef = ev.fam.map(tk).values; fi = pd.Index(tk.index).get_indexer(ev.fam.values)
    mw = (et >= t0) & (et < te); xw = T - (overlap(t0, te, iv) if iv else 0.0)
    st = np.maximum(tk.values, B0)
    mb = (et > ef) & (et >= B0) & (et < t0)
    xb = np.array([max(t0 - s_, 0) - (overlap(s_, t0, iv) if iv and t0 > s_ else 0.0) for s_ in st])
    if two_sided:
        mb |= (et >= te) & (et < T_END); xb = xb + (T_END - te) - (overlap(te, T_END, iv) if iv else 0.0)
    if iv: mw &= ~inmask(et, iv); mb &= ~inmask(et, iv)
    nwi = np.bincount(fi[mw], minlength=len(tk)); nbi = np.bincount(fi[mb], minlength=len(tk))
    ni = nwi + nbi; pi = np.where(xw + xb > 0, xw / np.maximum(xw + xb, 1e-12), 0.0)
    use = (ni > 0) & (xb > 0)                              # families without baseline exposure carry no information
    nw = int(nwi.sum()); xbs = float(xb.sum())
    if not use.any(): return nw, np.nan, np.nan, xbs
    exp = float((ni[use] * pi[use]).sum()) + float(nwi[~use].sum())
    sim = RS_RNG.binomial(ni[use][None, :], pi[use][None, :], size=(nmc, int(use.sum()))).sum(1) + int(nwi[~use].sum())
    P = float(((sim >= nw).sum() + 1) / (nmc + 1))
    return nw, exp, P, xbs


def patch_events(Ep, by='family', **jit):
    if by == 'family': return Ep[inbox(Ep.flat, Ep.flon, Ep.fz, **jit)]
    return Ep[inbox(Ep.Latitude, Ep.Longitude, Ep.depth, **jit)]


def period_bins(y0):
    """calendar years from y0 up to the doublet (2021 truncated at it), then doublet-anchored years (TD + k)."""
    b = [(float(y), float(y + 1)) for y in range(y0, 2021)] + [(2021.0, TD)]
    t = TD
    while t < T_END: b.append((t, min(t + 1, T_END))); t += 1
    return b


def yearly(Ep, tdef, K=2, iv=None):
    f, e = fixed_set(Ep, tdef, K); rows = []
    for a, b in period_bins(int(tdef)):
        b = min(b, T_END)
        if b <= a: continue
        n, x = counts_in(e.yr, a, b, iv)
        rows.append(dict(set=tdef, K=K, nfam=len(f), a=round(a, 3), b=round(b, 3), n=n, famyr=round(x * len(f), 2),
                         rate_per100fy=round(100 * n / (x * len(f)), 2) if x > 0 and len(f) else np.nan))
    return rows


# ---------------------------------------------------------------- catalog in patch
def cat_patch(which='S'):
    if which == 'S': m = inbox(C.latitude, C.longitude, C.depth)
    else: m = in_d(C.latitude, C.longitude, C.depth)
    return C[m & (C.mag.notna())].copy()


def aftershock_iv(cat_big, days=30, days5=180):
    return [(t, t + (days5 if M >= 5 else days) / 365.25) for t, M in zip(cat_big.yr, cat_big.mag)]


def near_big(la, lo, z, Mmin=4.0, rad=5.0, which='S'):
    """M >= Mmin catalog events inside the patch or within rad km of it (for in-patch aftershock masks)."""
    if which == 'S':
        b = S_BOX; dl = rad / 111.2; dn = rad / (111.2 * np.cos(np.radians(40.3)))
        m = inbox(C.latitude, C.longitude, C.depth, dlat=(-dl, dl), dlon=(-dn, dn), dz=(-rad, rad))
    else:
        m = (km(C.latitude, C.longitude, *D_CEN) <= D_RH + rad) & (C.depth > D_ZMIN - rad)
    return C[m & (C.mag >= Mmin)].sort_values('yr')


# ---------------------------------------------------------------- synthetic null (gamma renewal, constant true rate, detection thinning)
MC_Y = None; MC_ARR = None


def mc_at(t): return MC_ARR[np.clip(np.floor(np.asarray(t)).astype(int), 2008, 2026) - 2008]


def synth_catalogs(Ep, n, exclude=None, sigma=None, mc_arr=None):
    """n synthetic histories of the patch families (constant per-family true rate, gamma renewal with pooled CV). Each family keeps
    its first event; the next interval is a full gamma interval. sigma=None: no detection thinning (primary null, Fable fix 1).
    Otherwise detection p = Phi((M - Mc(yr)) / sigma) with mc_arr (yearly Mc 2008..2026), magnitudes resampled from the family's
    observed magnitudes + N(0, 0.1); the rate is calibrated with the same p averaged over those magnitudes (fix 2), so the expected
    detected count equals the observed count. exclude=(a, b): rate estimated without events/time in [a, b)."""
    g = Ep.groupby('fam'); iv_all = []
    for f, s_ in g:
        t = np.sort(s_.yr.values); iv_all.extend(np.diff(t))
    iv_all = np.asarray(iv_all); iv_all = iv_all[iv_all > 1 / 365.25]
    cv = float(np.std(iv_all) / np.mean(iv_all)) if len(iv_all) > 3 else 1.0; shape = 1 / cv ** 2
    grid = np.arange(2008, T_END, 1 / 52); gi = np.clip(np.floor(grid).astype(int), 2008, 2026) - 2008
    fams = []
    for f, s_ in g:
        s_ = s_.sort_values('yr'); t1 = s_.yr.values[0]; mags = s_.Magnitude.values
        if sigma is None: pm = np.ones(len(grid))
        else:
            mm = (mags[None, :] + rng.normal(0, 0.1, (200, len(mags)))).ravel()
            pm = norm.cdf((mm[None, :] - mc_arr[gi][:, None]) / sigma).mean(1)
        tm = grid > t1
        if exclude: tm &= ~((grid >= exclude[0]) & (grid < exclude[1]))
        eff = pm[tm].sum() / 52; nobs = len(s_) - 1
        if exclude: nobs = int(((s_.yr.values[1:] < exclude[0]) | (s_.yr.values[1:] >= exclude[1])).sum())
        lam = nobs / eff if eff > 0 else 0.0
        fams.append((f, t1, mags, lam))
    out = []
    for _ in range(n):
        rows_f, rows_t = [], []
        for f, t1, mags, lam in fams:
            rows_f.append(f); rows_t.append(t1)
            if lam <= 0: continue
            mu = 1 / lam; t = t1 + rng.gamma(shape, mu / shape)
            while t < T_END:
                if sigma is None: rows_f.append(f); rows_t.append(t)
                else:
                    M = rng.choice(mags) + rng.normal(0, 0.1); mc = mc_arr[min(max(int(t), 2008), 2026) - 2008]
                    if rng.uniform() < norm.cdf((M - mc) / sigma): rows_f.append(f); rows_t.append(t)
                t += rng.gamma(shape, mu / shape)
        out.append(pd.DataFrame(dict(fam=rows_f, yr=rows_t)).sort_values('yr', kind='stable'))
    return out, cv


def null_selfcheck(Ep, sims, label):
    """mean synthetic total must match the observed total within Poisson scatter (abort otherwise); yearly table reported."""
    obs_tot = len(Ep); m = np.mean([len(x) for x in sims])
    yrs = np.arange(2008, 2027); oy = np.histogram(Ep.yr, np.r_[yrs, 2027])[0]
    sy = np.mean([np.histogram(x.yr, np.r_[yrs, 2027])[0] for x in sims], axis=0)
    ok = abs(m - obs_tot) <= 3 * np.sqrt(obs_tot)
    print(f'null self-check {label}: synthetic mean total {m:.1f} vs observed {obs_tot} -> {"OK" if ok else "FAIL"}', flush=True)
    if not ok: raise SystemExit(f'synthetic null total mismatch ({label})')
    return dict(label=label, obs_total=obs_tot, synth_mean_total=round(float(m), 2),
                yearly_obs=dict(zip(yrs.tolist(), oy.tolist())), yearly_synth_mean=dict(zip(yrs.tolist(), np.round(sy, 2).tolist())))


def scan_patch(job):
    la, lo_, b_ = job; m0 = (np.abs(E.flat - la) <= 0.05) & (np.abs(E.flon - lo_) <= 0.05) & (E.bin == b_); Ep = E[m0]; out = []
    for T in TS:
        for te in np.arange(B0 + 2 + T, T_END, 60 / 365.25):
            nw, ex, P, _ = r_stat(Ep, te, T)
            if ex == ex and ex >= 8: out.append(dict(la=la, lo=lo_, bin=b_, T=T, te=round(te, 3), obs=nw, exp=round(ex, 2), P=P))
    return out


def stat_vector(Ep):
    h = hyp_tests(Ep); v = dict(ramp_slope=h['H_ramp']['slope_per_yr'], step_ratio=h['H_step']['ratio'],
                               recov_ratio=h['H_recovery']['ratio'], drop_ratio=h['H_drop']['ratio'],
                               step_P=h['H_step']['P_ge'], drop_P=h['H_drop']['P_le'], ramp_P=h['H_ramp']['P'])
    best = 1.0
    for T in TS:
        nw, ex, P, _ = r_stat(Ep, TD, T); v[f'R{T}_P'] = P; best = min(best, P if P == P else 1.0)
    v['Rmin_P'] = best
    return v


def main():
    global MC_Y, MC_ARR
    import os; os.makedirs(OUT, exist_ok=True); summary = {}
    cy = pd.read_csv(f'{R}/data/sci/slip_history/completeness_yearly.csv')
    MC_Y = cy[cy.unit == 'MFZ_E_lower'].set_index('year').mc_maxcurv; MC_ARR = MC_Y.reindex(range(2008, 2027)).ffill().bfill().values

    # ---------------- series
    S = patch_events(E); D = E[in_d(E.flat, E.flon, E.fz)]
    print(f'S: {S.fam.nunique()} families, {len(S)} events; D: {D.fam.nunique()} families, {len(D)} events', flush=True)
    rows = []
    for tdef in (B0, 2014.0, 2015.0, 2017.0):
        for K in (2, 3): rows += [dict(patch='S', **r) for r in yearly(S, tdef, K)]
    for tdef in (2017.0,): rows += [dict(patch='D', **r) for r in yearly(D, tdef, 2)]
    ys = pd.DataFrame(rows); ys.to_csv(f'{OUT}/fixed_set_yearly.csv', index=False)
    # creep (Nadeau & Johnson slip of the counted repeats, per family of the fixed set; crack 3 MPa ~x10 lower) - user request 2026-11-29
    cr = []
    for tdef in (B0, 2015.0, 2017.0):
        f_, e_ = fixed_set(S, tdef, 2)
        for a, b in period_bins(int(tdef)):
            m = (e_.yr >= a) & (e_.yr < b)
            cr.append(dict(set=tdef, nfam=len(f_), a=round(a, 3), b=round(b, 3), n=int(m.sum()),
                           creep_nj_mm_yr=10 * e_.slip_nj_cm[m].sum() / len(f_) / (b - a), creep_crack_mm_yr=10 * e_.slip_crack_cm[m].sum() / len(f_) / (b - a)))
    cr = pd.DataFrame(cr); cr['cum_nj_mm'] = cr.groupby('set').apply(lambda g: (g.creep_nj_mm_yr * (g.b - g.a)).cumsum()).reset_index(level=0, drop=True)
    cr.to_csv(f'{OUT}/creep_S.csv', index=False); print(cr[cr.set == 2015.0].round(2).to_string(), flush=True)
    print(ys[(ys.patch == 'S') & (ys.K == 2)].pivot_table(index=['a'], columns='set', values='n').to_string(), flush=True)
    # catalog yearly (S and D), raw and aftershock-masked
    crow = []
    for which in ('S', 'D'):
        cp = cat_patch(which); big = near_big(0, 0, 0, which=which); iv = aftershock_iv(big)
        for mmin in (2.2, 2.6):
            cc = cp[cp.mag >= mmin]
            for a, b in period_bins(2008):
                    lab = f'{a:.0f}' if a < 2021 else ('2021_to_doublet' if a == 2021.0 else f'doublet+{a - TD:.0f}yr')
                    n, x = counts_in(cc.yr, a, b); nm, xm = counts_in(cc.yr, a, b, iv)
                    crow.append(dict(patch=which, mmin=mmin, period=lab, a=a, b=b, n=n, yrs=round(x, 3), n_masked=nm, yrs_masked=round(xm, 3)))
    cs = pd.DataFrame(crow); cs.to_csv(f'{OUT}/catalog_yearly.csv', index=False)
    bigS = near_big(0, 0, 0, which='S'); bigD = near_big(0, 0, 0, which='D')
    summary['in_patch_M4_S'] = bigS[['id', 'yr', 'mag', 'depth']].round(3).values.tolist()
    summary['in_patch_M4_D'] = bigD[['id', 'yr', 'mag', 'depth']].round(3).values.tolist()
    # detection covariate
    um = pd.read_csv(f'{R}/data/sci/slip_history/unit_monthly.csv')
    um = um[(um.unit == 'MFZ_E_lower') & (um.version == 'allM') & (um.variant == 'all')]
    um['year'] = um.month.str[:4].astype(int)
    summary['eligible_stations_median_MFZ_E_lower'] = um.groupby('year').eligible_stations_median.median().round(1).to_dict()

    # ---------------- tests (primary + variants)
    ivS_after = aftershock_iv(bigS[~bigS.id.isin(['nc71127029', 'nc73666231']) & (bigS.yr < TD)]); ivloc = mask_intervals(local_quakes(40.30, -124.55))
    var = {'primary': (S, None, 2), 'K3': (S, None, 3), 'mag_floor_2.2': (S[S.Magnitude >= MFLOOR], None, 2),
           'no_foreshock': (S[S.EventID != FORESHOCK_ID], None, 2), 'inpatch_M4_aftershock_mask': (S, ivS_after, 2),
           'local_quake_mask': (S, ivloc, 2), 'event_location': (patch_events(E, by='event'), None, 2)}
    E90, F90 = load('_90'); var['catalog_90'] = (patch_events(E90), None, 2)
    trows = []
    for k, (Ep, iv, K) in var.items():
        h = hyp_tests(Ep, iv, K)
        for T in TS:
            for two in (False, True):
                nw, ex, P, xb = r_stat(Ep, TD, T, K, two, iv); h[f'R{T}{"_2s" if two else ""}'] = dict(obs=nw, exp=ex, P_ge=P, base_famyr=xb)
        for hk, hv in h.items(): trows.append(dict(variant=k, test=hk, **{a: (json.dumps(b) if isinstance(b, list) else b) for a, b in hv.items()}))
        print(f'{k:28s} step {h["H_step"]["ratio"]:.2f} P{h["H_step"]["P_ge"]:.3f} | recov {h["H_recovery"]["ratio"]:.2f} '
              f'| ramp b {h["H_ramp"]["slope_per_yr"]:+.2f} P{h["H_ramp"]["P"]:.3f} {h["H_ramp"]["counts"]} | drop {h["H_drop"]["ratio"]:.2f} '
              f'P{h["H_drop"]["P_le"]:.3f} | R5 {h["R5"]["obs"]}/{h["R5"]["exp"]:.1f} P{h["R5"]["P_ge"]:.3f}', flush=True)
    # catalog as parallel observable: same ratios (no family sets: plain counts per yr)
    for which, mmin, masked in [('S', 2.2, False), ('S', 2.2, True), ('S', 2.6, False), ('S', 2.6, True), ('D', 2.2, False), ('D', 2.2, True)]:
        cp = cat_patch(which); cp = cp[cp.mag >= mmin]; bg = bigS if which == 'S' else bigD
        bg = bg[~bg.id.isin(['nc71127029', 'nc73666231']) & (bg.yr < TD)]
        iv = aftershock_iv(bg) if masked else None          # pre-doublet in-patch events only; post-doublet aftershocks stay in (conservative for drop)
        def rt(a, b, c, d):
            n1, x1 = counts_in(cp.yr, a, b, iv); n2, x2 = counts_in(cp.yr, c, d, iv); return ratio_test(n1, x1, n2, x2)
        lab = f'catalog_{which}_M{mmin}{"_masked" if masked else ""}'
        for hk, args in [('H_step', (2017, TD, 2015, 2017)), ('H_recovery', (2017, TD, B0, 2014.186779)),
                         ('H_drop', (TD, min(TD + 1, T_M64), 2017, TD)), ('pre_M51_vs_2012_16', (2017, T_M51, B0, 2017))]:
            trows.append(dict(variant=lab, test=hk, **rt(*args)))
    # jitter: one-at-a-time edges +-0.02 deg / depth +-2 km, then 40 random combos
    jit = []
    for key, d in [('dlat', 0.02), ('dlon', 0.02), ('dz', 2.0)]:
        for i in (0, 1):
            for s in (-1, 1):
                kw = {key: tuple(s * d if j == i else 0 for j in (0, 1))}; Ep = patch_events(E, **kw); h = hyp_tests(Ep)
                nw, ex, P, _ = r_stat(Ep, TD, 5); jit.append(dict(jit=f'{key}{i}{s:+d}', nfam=Ep.fam.nunique(), step=h['H_step']['ratio'],
                                     step_P=h['H_step']['P_ge'], drop=h['H_drop']['ratio'], drop_P=h['H_drop']['P_le'], R5_P=P))
    for r_ in range(40):
        kw = dict(dlat=tuple(rng.uniform(-.02, .02, 2)), dlon=tuple(rng.uniform(-.02, .02, 2)), dz=tuple(rng.uniform(-2, 2, 2)))
        Ep = patch_events(E, **kw); h = hyp_tests(Ep); nw, ex, P, _ = r_stat(Ep, TD, 5)
        jit.append(dict(jit=f'rand{r_}', nfam=Ep.fam.nunique(), step=h['H_step']['ratio'], step_P=h['H_step']['P_ge'],
                        drop=h['H_drop']['ratio'], drop_P=h['H_drop']['P_le'], R5_P=P))
    jit = pd.DataFrame(jit); jit.to_csv(f'{OUT}/jitter.csv', index=False)
    summary['jitter'] = {c: [float(jit[c].min()), float(jit[c].median()), float(jit[c].max())] for c in ['step', 'step_P', 'drop', 'drop_P', 'R5_P']}
    # leave-one-family-out
    lo = []
    for f in S.fam.unique():
        h = hyp_tests(S[S.fam != f]); lo.append(dict(fam=f, step=h['H_step']['ratio'], step_P=h['H_step']['P_ge'], drop=h['H_drop']['ratio'],
                                                     drop_P=h['H_drop']['P_le']))
    lo = pd.DataFrame(lo); lo.to_csv(f'{OUT}/leave_one_family_out.csv', index=False)
    summary['lofo'] = {c: [float(lo[c].min()), float(lo[c].max())] for c in ['step', 'step_P', 'drop', 'drop_P']}
    pd.DataFrame(trows).to_csv(f'{OUT}/tests.csv', index=False)

    # ---------------- synthetic null + synthetic recovery test + drop power (all magnitudes and the M >= 2.2 floor, both reported)
    mc_s = pd.Series(MC_ARR).rolling(3, center=True, min_periods=1).median().values      # smoothed yearly Mc (Fable fix 1)
    sides = dict(ramp_slope='ge', step_ratio='ge', recov_ratio='ge', drop_ratio='le', step_P='le', drop_P='le', ramp_P='le', Rmin_P='le',
                 R2_P='le', R3_P='le', R5_P='le')
    summary['synth_null'] = {}; summary['null_selfcheck'] = []; rec = []
    for dlab, Sx in (('allM', S), ('floor2.2', S[S.Magnitude >= MFLOOR])):
        obs = stat_vector(Sx)
        def pnull(sv_, k, side):
            x = sv_[k].astype(float).fillna(-np.inf if side == 'ge' else np.inf).values; o = obs[k]
            if o != o: return None
            return float(((x >= o).sum() + 1) / (len(x) + 1)) if side == 'ge' else float(((x <= o).sum() + 1) / (len(x) + 1))
        res = dict(obs={k: obs[k] for k in sides})
        sims, cv = synth_catalogs(Sx, NSIM); summary['null_selfcheck'].append(null_selfcheck(Sx, sims, f'{dlab} no-thinning'))
        sv = pd.DataFrame([stat_vector(x) for x in sims]); sv.to_csv(f'{OUT}/synth_null_{dlab}.csv', index=False)
        res['cv'] = cv; res['nsim'] = NSIM; res['P_no_thinning'] = {k: pnull(sv, k, sd) for k, sd in sides.items()}
        res['joint_step_and_drop'] = float((((sv.step_P <= obs['step_P']) & (sv.drop_P <= obs['drop_P'])).sum() + 1) / (len(sv) + 1))
        sx, _ = synth_catalogs(Sx, NSIM // 2, exclude=(2017.0, TD)); svx = pd.DataFrame([stat_vector(x) for x in sx])
        res['P_rate_excl_2017_doublet'] = {k: pnull(svx, k, sd) for k, sd in sides.items()}
        for sg in (0.1, 0.2, 0.4):
            st_, _ = synth_catalogs(Sx, NSIM // 4, sigma=sg, mc_arr=mc_s)
            summary['null_selfcheck'].append(null_selfcheck(Sx, st_, f'{dlab} thinning sigma {sg}'))
            svt = pd.DataFrame([stat_vector(x) for x in st_]); res[f'P_thinning_smoothMc_sigma{sg}'] = {k: pnull(svt, k, sd) for k, sd in sides.items()}
        summary['synth_null'][dlab] = res
        print(f'synthetic null {dlab}:', json.dumps(res, default=float)[:1500], flush=True)
        # synthetic recovery test: inject into synthetic null catalogs; family set and rates from EACH base table (Fable fix 5)
        thr = {k: np.nanpercentile(sv[k].astype(float), 5) for k in ('step_P', 'ramp_P', 'R5_P', 'drop_P')}
        NR = min(max(NSIM // 10, 100), len(sims))
        for shape_, fac in [('step', 1.5), ('step', 2.0), ('ramp', 2.0), ('ramp', 3.0)]:
            hits = {k: 0 for k in thr if k != 'drop_P'}
            for i_ in range(NR):
                B = sims[i_]; f17, _ = fixed_set(B, 2017.0); bb = B[(B.yr >= 2015.0) & (B.yr < 2017) & B.fam.isin(f17)]
                lam_f = bb.groupby('fam').size().reindex(f17, fill_value=0) / 2.0     # relative to the H_step baseline years (2015-16)
                add_f, add_t = [], []; tt = np.arange(2017.0, TD, 1 / 52)
                for f, l in lam_f.items():
                    if l <= 0: continue
                    ext = (fac - 1) * l * (np.ones_like(tt) if shape_ == 'step' else (tt - 2017) / (TD - 2017))
                    k_ = rng.poisson(ext / 52); add_t += list(np.repeat(tt, k_)); add_f += [f] * int(k_.sum())
                Ei = pd.concat([B, pd.DataFrame(dict(fam=add_f, yr=add_t))]).sort_values('yr', kind='stable'); v = stat_vector(Ei)
                for k in hits: hits[k] += bool(v[k] <= thr[k])
            rec.append(dict(data=dlab, shape=shape_, factor=fac, n=NR, **{f'power_{k}': hits[k] / NR for k in hits}))
        for keep in (0.5, 0.25):
            hit = 0; NRd = min(len(sims), 400)
            for x in sims[:NRd]:
                m = (x.yr >= TD) & (x.yr < min(TD + 1, T_M64)); drop = m & (rng.uniform(size=len(x)) > keep)
                hit += bool(stat_vector(x[~drop])['drop_P'] <= thr['drop_P'])
            rec.append(dict(data=dlab, shape='drop', factor=keep, n=NRd, power_drop_P=hit / NRd))
    rec = pd.DataFrame(rec); rec.to_csv(f'{OUT}/synthetic_recovery.csv', index=False); print(rec.to_string(), flush=True)

    # ---------------- random-date null test (S repeaters primary; catalog S M>=2.2)
    te_grid = np.arange(B0 + 2 + 2, T_END, 30 / 365.25); rds = {}; rd_all = []
    catS = cat_patch('S'); catS = catS[catS.mag >= MFLOOR]
    def cat_r(te, T):
        """catalog S (M >= 2.2): window [te - T, te) vs prospective baseline [2008, te - T), conditional binomial P_ge."""
        nw, xw = counts_in(catS.yr, te - T, te); nb, xb = counts_in(catS.yr, 2008.0, te - T); return ratio_test(nw, xw, nb, xb)['P_ge']
    for dlab, Sx in (('allM', S), ('floor2.2', S[S.Magnitude >= MFLOOR]), ('catalog_M2.2', None)):
        rd = []
        for te in te_grid:
            for T in TS:
                if te - T < B0 + 2: continue
                if Sx is None: rd.append(dict(data=dlab, te=te, T=T, P=cat_r(te, T), P_2s=np.nan)); continue
                nw, ex, P, _ = r_stat(Sx, te, T); nw2, ex2, P2, _ = r_stat(Sx, te, T, two_sided=True)
                rd.append(dict(data=dlab, te=te, T=T, obs=nw, exp=ex, P=P, P_2s=P2))
        rd = pd.DataFrame(rd); rd_all.append(rd)
        for T in TS:
            x = rd[rd['T'] == T]
            if Sx is None: o = (None, None, cat_r(TD, T)); o2 = (None, None, np.nan)
            else: o = r_stat(Sx, TD, T); o2 = r_stat(Sx, TD, T, two_sided=True)
            far = x[np.abs(x.te - TD) >= T]
            rds[f'{dlab}_T{T}'] = dict(P_obs=o[2], P_obs_2s=o2[2], frac_le_all=float((x.P <= o[2]).mean()),
                                       frac_le_nonoverlap=float((far.P <= o[2]).mean()) if len(far) else None,
                                       frac_le_2s=float((x.P_2s <= o2[2]).mean()) if o2[2] == o2[2] else None, n_dates=len(x),
                                       n_indep=round((x.te.max() - x.te.min()) / T + 1, 1))
    rd = pd.concat(rd_all); rd.to_csv(f'{OUT}/random_date_S.csv', index=False); rd = rd[rd.data == 'allM']
    summary['random_date_S'] = rds; print('random-date S:', rds, flush=True)

    # ---------------- look-elsewhere scan (all patches x end dates, T = 5 primary, also 2, 3)
    E['bin'] = np.where(E.flon < -124.75, 'all', pd.cut(E.fz, [-5, 10, 17.5, 25, 60], labels=['0-10', '10-17.5', '17.5-25', '25+']).astype(str))
    jobs = []
    for la in np.arange(39.85, 41.25, 0.05):
        for lo_ in np.arange(-127.25, -123.25, 0.05):
            m0 = (np.abs(E.flat - la) <= 0.05) & (np.abs(E.flon - lo_) <= 0.05)
            if m0.sum() < 10: continue
            for b_ in E[m0].bin.unique():
                if E[m0 & (E.bin == b_)].fam.nunique() >= 5: jobs.append((round(la, 3), round(lo_, 3), b_))
    print(f'scan: {len(jobs)} patches', flush=True)
    from multiprocessing import get_context
    with get_context('fork').Pool(8) as pool: sc = sum(pool.map(scan_patch, jobs, chunksize=4), [])
    sc = pd.DataFrame(sc); sc.to_csv(f'{OUT}/scan.csv', index=False)
    scs = {}
    for T in TS:
        P_S = r_stat(S, TD, T)[2]; x = sc[sc['T'] == T]
        near_td = x[np.abs(x.te - TD) < 30 / 365.25]
        permin = x.groupby(['la', 'lo', 'bin']).P.min()
        scs[T] = dict(P_S=P_S, n_patch_dates=len(x), frac_le_global=float((x.P <= P_S).mean()) if len(x) else None,
                      frac_patches_with_min_le=float((permin <= P_S).mean()) if len(permin) else None, n_patches=len(permin),
                      at_doublet_n=len(near_td), at_doublet_frac_le=float((near_td.P <= P_S).mean()) if len(near_td) else None)
    # plan 7c: S's P among patches within 30 km of each M >= 5.5 (and the doublet) at that quake's date (+-60 d)
    PS5 = {T: r_stat(S, TD, T)[2] for T in TS}; near = []
    for q in list(QS.itertuples()) + [None]:
        la_, lo_q, tq, nm = (HYP_S[0], HYP_S[1], TD, 'doublet') if q is None else (q.latitude, q.longitude, q.yr, q.id)
        if q is not None and abs(q.yr - TD) < 1e-3: continue
        x = sc[(np.abs(sc.te - tq) <= 60 / 365.25) & (km(sc.la.values, sc.lo.values, la_, lo_q) <= 30)]
        for T in TS:
            xx = x[x['T'] == T]
            if len(xx): near.append(dict(quake=nm, T=T, n=len(xx), min_P=float(xx.P.min()), frac_le_PS=float((xx.P <= PS5[T]).mean())))
    near = pd.DataFrame(near); near.to_csv(f'{OUT}/scan_near_mainshocks.csv', index=False)
    summary['scan_note'] = 'about 5 independent patches (20 of 25 scan patches are in the S neighbourhood); ranks are descriptive'
    summary['scan'] = scs; print('scan:', scs, flush=True); print(near.to_string(), flush=True)

    # ---------------- Q2: other mainshocks (doublet merged)
    q2 = []
    QQ = QS[(QS.yr >= 2014) & (QS.yr < T_END)].copy()       # need >= 2 yr baseline from 2012 before a T = 2 window
    for _, q in QQ.iterrows():
        if abs(q.yr - TD) < 1e-3: continue
        for T in TS:
            if q.yr - T < B0 + 2: continue
            m = km(E.flat, E.flon, q.latitude, q.longitude) <= 30
            for b_ in E[m].bin.unique():
                Ep = E[m & (E.bin == b_)]
                if Ep.fam.nunique() < 5: continue
                nw, ex, P, _ = r_stat(Ep, q.yr, T)
                if not (ex == ex and ex >= 4): continue
                f_, e_ = fixed_set(Ep, q.yr - T); nb, xb = counts_in(e_.yr, q.yr - T, q.yr); na, xa = counts_in(e_.yr, q.yr, min(q.yr + 1, T_END))
                dr = ratio_test(na, xa, nb, xb)
                q2.append(dict(quake=q.id, yr=round(q.yr, 3), mag=q.mag, bin=b_, T=T, nfam=Ep.fam.nunique(), obs=nw, exp=round(ex, 2), P_rise=P,
                               drop_ratio=dr['ratio'], P_drop=dr['P_le']))
    # the doublet itself, same patch definition (30 km of either hypocentre)
    for T in TS:
        m = (km(E.flat, E.flon, HYP_S[0], HYP_S[1]) <= 30) | (km(E.flat, E.flon, HYP_D[0], HYP_D[1]) <= 30)
        for b_ in E[m].bin.unique():
            Ep = E[m & (E.bin == b_)]
            if Ep.fam.nunique() < 5: continue
            nw, ex, P, _ = r_stat(Ep, TD, T)
            if not (ex == ex and ex >= 4): continue
            f_, e_ = fixed_set(Ep, TD - T); nb, xb = counts_in(e_.yr, TD - T, TD); na, xa = counts_in(e_.yr, TD, min(TD + 1, T_M64))
            dr = ratio_test(na, xa, nb, xb)
            q2.append(dict(quake='doublet_2021', yr=round(TD, 3), mag=6.2, bin=b_, T=T, nfam=Ep.fam.nunique(), obs=nw, exp=round(ex, 2), P_rise=P,
                           drop_ratio=dr['ratio'], P_drop=dr['P_le']))
    q2 = pd.DataFrame(q2); q2.to_csv(f'{OUT}/other_mainshocks.csv', index=False)
    # catalog seismicity version for every M >= 5.5 (M >= 2.2 within 30 km horizontally; baseline 2008 .. quake - T; doublet merged)
    qc = []
    for q in list(QS.itertuples()) + [None]:
        if q is not None and abs(q.yr - TD) < 1e-3: continue
        nm, tq, mg = ('doublet_2021', TD, 6.2) if q is None else (q.id, q.yr, q.mag)
        if q is None: cm = (km(C.latitude, C.longitude, HYP_S[0], HYP_S[1]) <= 30) | (km(C.latitude, C.longitude, HYP_D[0], HYP_D[1]) <= 30)
        else: cm = km(C.latitude, C.longitude, q.latitude, q.longitude) <= 30
        cc = C[cm & (C.mag >= MFLOOR)]
        for T in TS:
            if tq - T < 2009: continue
            nw, xw = counts_in(cc.yr, tq - T, tq); nb, xb = counts_in(cc.yr, 2008.0, tq - T); r1 = ratio_test(nw, xw, nb, xb)
            na, xa = counts_in(cc.yr[cc.yr > tq + 1 / 365.25], tq + 1 / 365.25, min(tq + 1, T_END)); r2 = ratio_test(na, xa, nw, xw)
            qc.append(dict(quake=nm, yr=round(tq, 3), mag=mg, T=T, n_window=nw, rise_ratio=r1['ratio'], P_rise=r1['P_ge'], n_after_1d_1yr=na,
                           after_vs_before=r2['ratio'], P_after_lower=r2['P_le']))
    qc = pd.DataFrame(qc); qc.to_csv(f'{OUT}/other_mainshocks_catalog.csv', index=False); print(qc.round(3).to_string(), flush=True)
    summary['q2_note'] = 'minP over up to 6 tests per quake (depth bins x T), uncorrected; the 2022 M6.4 window contains the doublet'
    if len(q2):
        g = q2.groupby('quake').agg(yr=('yr', 'first'), mag=('mag', 'first'), n_tests=('P_rise', 'size'), minP_rise=('P_rise', 'min'), minP_drop=('P_drop', 'min'))
        summary['q2_cases'] = g.round(4).reset_index().values.tolist()
        summary['q2_n_quakes'] = int(len(g)); summary['q2_n_rise_P05'] = int((g.minP_rise < 0.05).sum())
        summary['q2_n_rise_and_drop_P05'] = int(((g.minP_rise < 0.05) & (g.minP_drop < 0.05)).sum())
        print(g.round(4).to_string(), flush=True)

    # ---------------- Q3 foreshocks (not declustered) + D before the M5.1
    old = pd.read_csv(f'{R}/data/sci/continuous_creep/comcat_m5_1970_2008.csv'); old['yr'] = dyr(old.time)
    old = old[old.yr < 2008][['time', 'yr', 'latitude', 'longitude', 'depth', 'mag', 'id']]
    new = C[C.mag >= 5.0][['time', 'yr', 'latitude', 'longitude', 'depth', 'mag', 'id']]
    K5 = pd.concat([old, new]).drop_duplicates('id').sort_values('yr').reset_index(drop=True)
    mid = ((HYP_S[0] + HYP_D[0]) / 2, (HYP_S[1] + HYP_D[1]) / 2)
    K5 = K5[km(K5.latitude, K5.longitude, *mid) <= 80].reset_index(drop=True)      # common region (the 1970-2008 file covers it)
    # M >= 6 'mainshocks': drop M >= 6 that are aftershocks (an equal or larger event within 50 km in the year before: 1992 M6.45/M6.57)
    big6 = K5[K5.mag >= 6.0]
    is_as = [bool(((K5.yr < r.yr) & (K5.yr >= r.yr - 1) & (K5.mag >= r.mag) & (km(K5.latitude, K5.longitude, r.latitude, r.longitude) <= 50)).any())
             for r in big6.itertuples()]
    summary['q3_M6_dropped_as_aftershocks'] = big6[is_as][['id', 'yr', 'mag']].round(3).values.tolist(); big6 = big6[~np.asarray(is_as)]
    q3 = []; DAY1 = 1 / 365.25
    t_lo, t_hi = float(K5.yr.min()), T_END
    for Rk in (10, 20, 30):
        for dt in (0.5, 1, 2):
            def has_pre(t, la, lo, M6, excl_id=None):
                # precursor: M >= 5 smaller than the M >= 6, in [t - dt, t - 1 d) (the 1-d gap leaves out immediate foreshocks and the
                # 11-s doublet partner), within Rk km (epicentral)
                m = (K5.yr < t - DAY1) & (K5.yr >= t - dt) & (K5.mag < M6) & (km(K5.latitude, K5.longitude, la, lo) <= Rk)
                if excl_id is not None: m &= K5.id != excl_id
                return bool(m.any())
            hits_ = [r.id for r in big6.itertuples() if has_pre(r.yr, r.latitude, r.longitude, r.mag, r.id)]; obs_ = len(hits_)
            sim = []
            for _ in range(500):
                tt = rng.uniform(t_lo + dt, t_hi, len(big6)); sim.append(sum(has_pre(t, r.latitude, r.longitude, r.mag, r.id) for t, r in zip(tt, big6.itertuples())))
            sim = np.asarray(sim)
            fw = [(big6[(big6.yr > r.yr + DAY1) & (big6.yr <= r.yr + dt) & (km(big6.latitude, big6.longitude, r.latitude, r.longitude) <= Rk)].shape[0] > 0)
                  for r in K5[K5.mag < 6.0].itertuples()]
            nd = [h_ for h_ in hits_ if h_ not in ('nc73666231', 'nc73821036')]
            q3.append(dict(R_km=Rk, dt_yr=dt, n_M6=len(big6), M6_with_M5_before=obs_, which=' '.join(hits_), hits_without_doublet_and_M64=len(nd),
                           n_M6_without_doublet_and_M64=len(big6) - int(big6.id.isin(['nc73666231', 'nc73821036']).sum()), expected_random_time=float(sim.mean()),
                           P_ge=float(((sim >= obs_).sum() + 1) / (len(sim) + 1)), n_M5=int((K5.mag < 6).sum()), frac_M5_followed_by_M6=float(np.mean(fw)) if fw else np.nan))
    q3 = pd.DataFrame(q3); q3.to_csv(f'{OUT}/foreshock_m5.csv', index=False); print(q3.to_string(), flush=True)
    summary['q3_M6_list'] = big6[['id', 'yr', 'mag', 'depth']].round(3).values.tolist()
    # D catalog before the M5.1 (and before the 2020 M5.21), masked
    cpD = cat_patch('D'); cpD = cpD[cpD.mag >= 2.2]; ivD = aftershock_iv(bigD)
    dser = {}
    for y in range(2012, 2022):
        b = min(y + 1, T_M51); n, x = counts_in(cpD.yr, y, b); nm, xm = counts_in(cpD.yr, y, b, ivD)
        dser[y] = dict(n=n, yrs=round(x, 3), n_masked=nm, yrs_masked=round(xm, 3))
    summary['D_catalog_M2.2_before_M51'] = dser

    # ---------------- Q4 timeline
    k = 111.2 * np.cos(np.radians(40.3))
    def dseg(la, lo, z):
        P = np.c_[(np.asarray(lo) - HYP_S[1]) * k, (np.asarray(la) - HYP_S[0]) * 111.2, np.asarray(z, float)]
        A = np.array([0, 0, HYP_S[2]]); B = np.array([(HYP_D[1] - HYP_S[1]) * k, (HYP_D[0] - HYP_S[0]) * 111.2, HYP_D[2]])
        t = np.clip(((P - A) @ (B - A)) / ((B - A) @ (B - A)), 0, 1); return np.linalg.norm(P - (A + t[:, None] * (B - A)), axis=1)
    C4 = C[(C.mag >= 4.0)].copy(); C4['dseg'] = dseg(C4.latitude, C4.longitude, C4.depth); C4 = C4[C4.dseg <= 15]
    C4[['id', 'time', 'yr', 'latitude', 'longitude', 'depth', 'mag', 'dseg']].to_csv(f'{OUT}/timeline_M4_doublet_line.csv', index=False)
    summary['q4_M4_per_year_within15km_of_line'] = C4.assign(y=np.floor(C4.yr).astype(int)).groupby('y').size().to_dict()
    summary['q4_M5_per_year_within15km_of_line'] = C4[C4.mag >= 5].assign(y=np.floor(C4[C4.mag >= 5].yr).astype(int)).groupby('y').size().to_dict()

    json.dump(summary, open(f'{OUT}/summary.json', 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    fig(ys, cs, C4, sv, obs, rd, q2, cr)
    print('done', flush=True)


def fig(ys, cs, C4, sv, obs, rd, q2, cr):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    f, ax = plt.subplots(4, 2, figsize=(14, 16)); ax = ax.ravel()
    a = ax[0]
    for st, c in [(B0, 'C0'), (2015.0, 'C2'), (2017.0, 'C3')]:
        x = ys[(ys.patch == 'S') & (ys.K == 2) & (ys.set == st)]
        a.step(np.r_[x.a.values, x.b.values[-1]], np.r_[x.rate_per100fy.values, x.rate_per100fy.values[-1]], where='post', c=c, label=f'families with >= 2 events before {int(st)} (n={x.nfam.iloc[0]})')
    a.set_ylabel('repeats per 100 family-yr'); a.set_title('A  patch S (19-22 km, MFZ east): fixed family sets')
    a = ax[1]
    for which, c in [('S', 'C0'), ('D', 'C1')]:
        x = cs[(cs.patch == which) & (cs.mmin == 2.2)]
        a.step(x.a.values, x.n / x.yrs, where='post', c=c, label=f'catalog M>=2.2 in {which}')
        a.step(x.a.values, x.n_masked / x.yrs_masked.replace(0, np.nan), where='post', c=c, ls=':', label=f'{which}, in-patch M>=4 aftershocks masked')
    a.set_ylabel('events / yr'); a.set_title('B  catalog seismicity in the patches'); a.set_yscale('log')
    for a in ax[:2]:
        a.axvline(TD, c='k', lw=1.5); a.axvline(T_M51, c='C1', lw=1, ls='--'); a.axvline(T_M64, c='grey', lw=1, ls='--')
        for t, M in zip(C4.yr, C4.mag):
            if M >= 5: a.axvline(t, c='r', lw=0.6, alpha=0.6)
        a.set_xlim(2010, T_END); a.legend(fontsize=7)
    a = ax[2]
    for k, c in [('step_ratio', 'C2'), ('drop_ratio', 'C3')]:
        a.hist(sv[k].astype(float).replace([np.inf], np.nan).dropna(), bins=40, alpha=0.5, color=c, label=f'synthetic null {k}')
        a.axvline(obs[k], c=c, lw=2)
    a.set_title('C  synthetic null (constant rate per family, no detection thinning): step and drop ratios; lines = observed'); a.legend(fontsize=7)
    a = ax[3]
    for T, c in zip(TS, ['C0', 'C1', 'C2']):
        x = rd[rd['T'] == T]; a.plot(x.te, -np.log10(x.P), c=c, lw=1, label=f'R({T} yr) window ending at date')
    a.axvline(TD, c='k'); a.set_ylabel('-log10 P (window excess vs prospective baseline)'); a.set_title('D  random-date null test, patch S'); a.legend(fontsize=7)
    a = ax[4]
    if len(q2):
        for T, mk in zip(TS, ['o', 's', '^']):
            x = q2[q2['T'] == T]; a.scatter(x.yr + 0.02 * T, -np.log10(x.P_rise), marker=mk, s=18, label=f'rise before, T={T} yr')
        a.axhline(-np.log10(0.05), c='grey', ls=':'); a.set_ylabel('-log10 P rise'); a.set_title('E  same statistic before each M>=5.5 (patches within 30 km)'); a.legend(fontsize=7)
    a = ax[5]
    a.scatter(C4.yr, C4.dseg, s=(C4.mag - 3.5) ** 3 * 20, c=C4.depth, cmap='viridis'); a.set_xlim(2010, T_END)
    a.axvline(TD, c='k'); a.set_ylabel('km from the doublet line'); a.set_title('F  M>=4 within 15 km of the line ML5.65 -> Mw6.2 (colour depth)')
    a = ax[6]
    for st, c in [(B0, 'C0'), (2015.0, 'C2'), (2017.0, 'C3')]:
        x = cr[cr.set == st]
        a.step(np.r_[x.a.values, x.b.values[-1]], np.r_[x.creep_nj_mm_yr.values, x.creep_nj_mm_yr.values[-1]], where='post', c=c,
               label=f'families with >= 2 events before {int(st)} (n={x.nfam.iloc[0]})')
    a.axvline(TD, c='k', lw=1.5); a.set_xlim(2010, T_END); a.set_ylabel('creep, mm/yr (Nadeau & Johnson; crack ~x10 lower)')
    a.set_title('G  creep from repeaters, patch S'); a.legend(fontsize=7)
    a = ax[7]
    for st, c in [(B0, 'C0'), (2015.0, 'C2'), (2017.0, 'C3')]:
        x = cr[cr.set == st]; a.plot(np.r_[x.a.values[0], x.b.values], np.r_[0, x.cum_nj_mm.values], c=c, marker='.', label=f'set {int(st)}')
    a.axvline(TD, c='k', lw=1.5); a.set_xlim(2010, T_END); a.set_ylabel('cumulative creep per family, mm'); a.set_title('H  cumulative creep, patch S'); a.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(FIG, dpi=130); print('figure', FIG, flush=True)


if __name__ == '__main__':
    main()
