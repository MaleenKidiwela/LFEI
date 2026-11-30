"""Creep analysis with the west/north-extended repeater families (plan scratchpad plan_creep_west.md, revised after Fable plan review
2026-11-29). Repeaters only; no ambient-noise work.

Catalog: data/sci/repeaters_west/clusters_merged.csv (9440 events; fam = union of old fixed_90 and west_90 families via shared EventIDs;
source old/west/both; west_link = event in a strict-west-rule link). Old-box catalog data/sci/repeaters_2008_2026/clusters.csv for the
consistency check.
Regions: N (lat > 40.8), W2 (lon < -125.5), W1b (-125.5 .. -125.2), W1a (-125.2 .. -124.75), CapeOff (-124.75 .. -124.35),
  Petrolia (-124.35 .. -124.05), E (>= -124.05). W1 = W1a + W1b (reported together and split). Family region = median of its events.
Cuts: max-curvature Mc + 0.2 per region from PRE-M7 events only, epochs 2008-2018 and 2019-M7; uniform cut = larger of the two
  (aftershocks would otherwise push W1 to 3.6 and empty it). Events below the cut are dropped; repeats = 2nd+ event above the cut of a family.
Quakes: 15 M >= 5.5 (MAINS); a quake 'affects' a region if it is within 100 km of the region's family centroid; between-quake time =
  outside 1 yr after any affecting quake.
Pre-M7 test (pre-declared underpowered, Fable review): families with first above-cut event >= 1 yr before the M7.0. Baseline rate =
  repeats per year of between-quake time 2012.0 .. M7 - 0.5 yr (pre-6 mo window) or M7 - 1.5 yr (pre-1.5 yr window). Expected count in the
  window = rate x between-quake time in the window. Report obs, expected, Poisson P(obs or fewer), P(0) and the 95 % upper bound of the
  window/baseline rate ratio (the lower bound is 0 whenever obs is 0-1: no drop can be detected). Windows containing an affecting quake are
  flagged. Symmetric age rule: a repeat counts (baseline and window) only if its family's first above-cut event is >= 1 yr
  earlier ('nolimit' = all repeats both sides, as a check). Conditional binomial test. Only the 6-month window is reported (the 2023-05 M5.6
  is 15 d before a 1.5-yr window; after masking it duplicates the 6-month test). Sensitivity: west_link-only, >= 3-event families.
Afterslip after the 2024 M7.0: repeats 0-30 d and 30-365 d vs the same baseline (pre-existing families) and with all families (incl. the
  families that start after the M7); NJ slip as well as counts; repeater fraction of M >= cut events by days after (Wilson 68 %);
  cumulative NJ slip. Also repeats per background (non-family) event above the cut, per year and region.
Consistency: for the old-box regions, repeats in the M7 windows from the merged catalog vs the old fixed_90 catalog (same cuts).
Not done: fixed-network (2023-surviving stations) re-clustering; recall west only declines with time (fewer stations after 2019-2022),
  so post-M7 increases are conservative and pre-M7 drops could be partly detection (stated).
Slip: Nadeau & Johnson 1998 with Bakun 1984 (as scripts/sci_creep.py).
Outputs data/sci/creep_west/{cuts.csv, premain.csv, afterslip.csv, afterslip_frac.csv, rep_per_bg.csv, consistency.csv}; figures/creep_west.png
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np, pandas as pd
from scipy.stats import poisson, binom, beta

R = '/home/seismic/LFE'; O = f'{R}/data/sci/creep_west'; os.makedirs(O, exist_ok=True)
DAY = 1 / 365.25
MAINS = {'2008 M5.9': ('2008-11-28T13:42:18', 40.33, -126.98), '2010 M6.5': ('2010-01-10T00:27:39', 40.652, -124.693),
         '2010 M5.9': ('2010-02-04T20:20:21', 40.412, -124.961), '2014 M6.8': ('2014-03-10T05:18:13', 40.829, -125.134),
         '2015 M5.7': ('2015-01-28T21:08:53', 40.318, -124.607), '2016-09 M5.6': ('2016-09-03T03:27:57', None, None),
         '2016-12 M6.6': ('2016-12-08T14:49:45', 40.45, -126.19), '2017 M5.7': ('2017-09-22T19:50:15', None, None),
         '2018 M5.8': ('2018-01-25T16:39:43', None, None), '2019 M5.6': ('2019-06-23T03:53:02', 40.274, -124.300),
         '2020 M5.8': ('2020-03-09T02:59:08', 40.392, -125.094), '2021 M6.2': ('2021-12-20T20:10:20', 40.390, -124.298),
         '2022 M6.4': ('2022-12-20T10:34:24', 40.525, -124.423), '2023 M5.6': ('2023-05-21T18:44:01', 40.378, -125.563),
         '2024 M7.0': ('2024-12-05T18:44:21', 40.374, -125.022)}
REGS = ['N', 'W2', 'W1b', 'W1a', 'W1', 'CapeOff', 'Petrolia', 'E']
BASE_REGS = ['N', 'W2', 'W1b', 'W1a', 'CapeOff', 'Petrolia', 'E']


def dyr(t):
    t = pd.to_datetime(pd.Series(t)); return np.asarray(1970 + (t - pd.Timestamp('1970-01-01')) / pd.Timedelta(days=365.25))


def slip_cm(M): return 10 ** (-2.36 + 0.17 * (1.2 * np.asarray(M, float) + 17.0))


def region(lat, lon):
    lat, lon = np.asarray(lat), np.asarray(lon)
    return np.select([lat > 40.8, lon < -125.5, lon < -125.2, lon < -124.75, lon < -124.35, lon < -124.05],
                     ['N', 'W2', 'W1b', 'W1a', 'CapeOff', 'Petrolia'], 'E')


def mc_maxcurv(m): return float(pd.Series(np.round(m, 1)).value_counts().idxmax())


def fill_quake_locs(C):
    """quakes without a stored location: take the largest catalog event within 2 min of the origin time."""
    out = {}
    for k, (t, la, lo) in MAINS.items():
        ty = dyr([t])[0]
        if la is None:
            m = np.abs(C.yr - ty) < 2 / 1440
            if m.any():
                r = C[m].sort_values('Magnitude').iloc[-1]; la, lo = r.Latitude, r.Longitude
        out[k] = (ty, la, lo)
    return out


def km(la1, lo1, la2, lo2): return 111.2 * np.hypot(la1 - la2, (lo1 - lo2) * np.cos(np.radians(40.4)))


def main():
    C = pd.read_csv(f'{R}/data/sci/repeaters_west/clusters_merged.csv'); C['yr'] = dyr(C.Time)
    C['west_link'] = C.west_link.fillna(False).astype(bool)
    Q = fill_quake_locs(C); TM7 = Q['2024 M7.0'][0]; T1 = float(C.yr.max())
    C['reg'] = region(C.Latitude.values, C.Longitude.values)
    # ---------------- cuts from pre-M7 events
    rows = []; CUT = {}
    for rg in BASE_REGS:
        x = C[(C.reg == rg) & (C.yr < TM7)]
        e0, e1 = x[x.yr < 2019.0].Magnitude, x[x.yr >= 2019.0].Magnitude
        m0 = mc_maxcurv(e0) + 0.2 if len(e0) >= 30 else np.nan; m1 = mc_maxcurv(e1) + 0.2 if len(e1) >= 30 else np.nan
        CUT[rg] = float(np.nanmax([m0, m1])); rows.append(dict(reg=rg, mc_2008_2018=m0, mc_2019_M7=m1, cut=CUT[rg], n_preM7=len(x),
                                                                 n_above_all=int(((C.reg == rg) & (C.Magnitude >= CUT[rg] - 1e-9)).sum())))
    K = pd.DataFrame(rows); K.to_csv(f'{O}/cuts.csv', index=False); print(K.round(2).to_string(index=False), flush=True)
    # ---------------- families
    A = C[C.fam >= 0].copy()
    cen = A.groupby('fam')[['Latitude', 'Longitude']].median(); cen['reg'] = region(cen.Latitude.values, cen.Longitude.values)
    A['freg'] = A.fam.map(cen.reg); A['cut'] = A.freg.map(CUT)
    E = A[A.Magnitude >= A.cut - 1e-9].sort_values(['fam', 'yr']).copy()
    E['rep'] = E.groupby('fam').cumcount() > 0; E['s'] = slip_cm(E.Magnitude)
    E['dtprev'] = E.groupby('fam').yr.diff()
    F = E.groupby('fam').agg(n=('yr', 'size'), t0=('yr', 'min'), t1=('yr', 'max'), reg=('freg', 'first'), wl=('west_link', 'any'))
    F = F[F.n >= 2]; E = E[E.fam.isin(F.index)].copy()
    E['age'] = E.yr - E.fam.map(F.t0)                                            # years since the family's first above-cut event
    E['mature'] = E.age >= 1.0                                                    # symmetric age rule (Fable code review fix 1)
    F['pre'] = F.t0 <= TM7 - 1.0                                                   # first above-cut event >= 1 yr before the M7
    print('\nfamilies with >= 2 events above the cut, by region (pre = first event >= 1 yr before M7):')
    print(pd.crosstab(F.reg, F.pre).to_string(), flush=True)
    # affecting quakes per base region (within 100 km of the region's family centroid)
    rc = {rg: (cen[cen.reg == rg].Latitude.median(), cen[cen.reg == rg].Longitude.median()) for rg in BASE_REGS}
    AFF = {rg: [k for k, (t, la, lo) in Q.items() if la is not None and np.isfinite(rc[rg][0]) and km(la, lo, *rc[rg]) <= 100] for rg in BASE_REGS}
    GROUPS = {**{rg: [rg] for rg in BASE_REGS}, 'W1': ['W1a', 'W1b'], 'oldbox': ['CapeOff', 'Petrolia', 'E'], 'all': BASE_REGS}

    def between(t, rg):
        t = np.asarray(t, float); m = np.zeros(len(t), bool)
        for k in AFF[rg]: m |= (t >= Q[k][0]) & (t < Q[k][0] + 1.0)
        return ~m

    def btw_len(a, b, rg):
        tt = np.arange(a, b, 1 / 3652.5); return float(between(tt, rg).mean() * (b - a)) if b > a else 0.0

    def fsel(rgs, sub):
        f = F[F.reg.isin(rgs)]
        if sub == 'westlink': f = f[f.wl]
        if sub == 'ge3': f = f[f.n >= 3]
        if sub == 'pre': f = f[f.pre]
        return f.index

    def cond_test(obs, nb, wl, bl):
        """conditional binomial: given obs + nb repeats, share expected in the window = wl / (wl + bl). Returns P(X <= obs), P(X >= obs),
        and the 95 % Clopper-Pearson interval of the rate ratio window/baseline."""
        n = obs + nb
        if n == 0 or wl <= 0 or bl <= 0: return np.nan, np.nan, np.nan, np.nan
        p = wl / (wl + bl); ple = binom.cdf(obs, n, p); pge = binom.sf(obs - 1, n, p)
        qlo = beta.ppf(0.025, obs, n - obs + 1) if obs > 0 else 0.0; qhi = beta.ppf(0.975, obs + 1, n - obs) if obs < n else 1.0
        f = lambda q: q / (1 - q) * bl / wl if q < 1 else np.inf
        return ple, pge, f(qlo), f(qhi)

    def count(ev, rgs, a, b, mature_only):
        """per base region: between-quake repeats in [a, b) and between-quake time; summed over the group."""
        n, L = 0, 0.0
        for rg in rgs:
            x = ev[(ev.freg == rg) & (ev.yr >= a) & (ev.yr < b)]
            if mature_only: x = x[x.mature]
            n += int(between(x.yr, rg).sum()); L += btw_len(a, b, rg)
        return n, L / len(rgs)

    # ---------------- pre-M7 windows (symmetric age rule; 'nolimit' = all repeats on both sides as a check)
    rows = []
    for gname, rgs in GROUPS.items():
        for sub in ('all', 'westlink', 'ge3'):
            fi = fsel(rgs, sub)
            if not len(fi): continue
            ev = E[E.fam.isin(fi) & E.rep]
            for rule in ('age1y', 'nolimit'):
                wn, L = 'pre6m', 0.5
                a = TM7 - L; nb, bl = count(ev, rgs, 2012.0, a, rule == 'age1y'); obs, wl = count(ev, rgs, a, TM7, rule == 'age1y')
                exp = nb * wl / bl if bl > 0 else np.nan
                ple, pge, rlo, rhi = cond_test(obs, nb, wl, bl)
                rows.append(dict(group=gname, families=sub, rule=rule, n_fam=len(fi), win=wn, baseline_repeats=nb, baseline_yr=round(bl, 2),
                                 obs=obs, expected=exp, p_le_obs=ple, p0=poisson.pmf(0, exp) if exp > 0 else np.nan, ratio_lo95=rlo, ratio_hi95=rhi))
    PM = pd.DataFrame(rows); PM.to_csv(f'{O}/premain.csv', index=False)
    pd.set_option('display.width', 250)
    print('\nPRE-M7, 6 months (between-quake repeats; conditional binomial; ratio = window / baseline rate, 95 %).'
          ' The 1.5-yr window is not reported: after masking the 2023 M5.6 it duplicates the 6-month test for W1/W2.\n',
          PM.round(3).to_string(index=False), flush=True)

    # ---------------- afterslip
    def postcut(rgs):
        x = C[C.reg.isin(rgs) & (C.yr >= TM7) & (C.yr < TM7 + 30 * DAY)].Magnitude
        return mc_maxcurv(x) + 0.2 if len(x) >= 30 else np.nan
    nevt = lambda rgs, a, b, cut: int((C.reg.isin(rgs) & (C.yr >= a) & (C.yr < b) & (C.Magnitude >= cut - 1e-9)).sum())
    WINS = (('post30d', (0, 30 * DAY)), ('post30d-1y', (30 * DAY, 1.0)), ('post1y-end', (1.0, T1 - TM7)))
    rows = []
    for gname, rgs in GROUPS.items():
        fpre = fsel(rgs, 'pre'); fall = fsel(rgs, 'all'); cutg = max(CUT[r] for r in rgs); pc = postcut(rgs)
        bev = E[E.fam.isin(fpre) & E.rep]; nb, bl = count(bev, rgs, 2012.0, TM7 - 0.5, True)
        ball = E[E.fam.isin(fall) & E.rep & (E.yr >= 2012.0) & (E.yr < TM7 - 0.5)]
        b_rpe = len(ball) / max(nevt(rgs, 2012.0, TM7 - 0.5, cutg), 1)
        for wn, (a, b) in WINS:
            ta, tb = TM7 + a, TM7 + b
            ev = E[E.fam.isin(fpre) & E.rep & (E.yr >= ta) & (E.yr < tb)]; obs = len(ev); wl = b - a      # after the M7: no masking
            ple, pge, rlo, rhi = cond_test(obs, nb, wl, bl)
            ea = E[E.fam.isin(fall) & E.rep & (E.yr >= ta) & (E.yr < tb)]
            ne = nevt(rgs, ta, tb, cutg); act = ea.fam.nunique(); q = ea.dtprev >= DAY
            row = dict(group=gname, win=wn, n_fam_pre=len(fpre), pre_obs=obs, pre_exp=nb * wl / bl if bl > 0 else np.nan, pre_ratio=(obs / wl) / (nb / bl) if nb > 0 else np.nan,
                       pre_ratio_lo95=rlo, pre_ratio_hi95=rhi, pre_p_ge=pge,
                       all_repeats=len(ea), all_events_above_cut=ne, all_rep_per_event=len(ea) / ne if ne else np.nan, baseline_rep_per_event=b_rpe,
                       new_fams=int(((F.loc[fall].t0 >= TM7) & (F.loc[fall].t0 < tb)).sum()), active_fams=act,
                       slip_per_active_fam_cm=ea.s.sum() / act if act else np.nan,
                       slip_per_active_fam_no_lt1d_cm=ea.s[q].sum() / max(ea[q].fam.nunique(), 1) if q.any() else np.nan,
                       n_lt1d=int((~q).sum()), post_cut=pc)
            if np.isfinite(pc):                                                    # post-M7 completeness cut (first-30-d Mc + 0.2)
                ep = ea[ea.Magnitude >= pc - 1e-9]; nep = nevt(rgs, ta, tb, pc)
                bp = ball[ball.Magnitude >= pc - 1e-9]; nbp = nevt(rgs, 2012.0, TM7 - 0.5, pc)
                row.update(postcut_repeats=len(ep), postcut_events=nep, postcut_rep_per_event=len(ep) / nep if nep else np.nan,
                           postcut_baseline_repeats=len(bp), postcut_baseline_events=nbp)
            rows.append(row)
    AF = pd.DataFrame(rows); AF.to_csv(f'{O}/afterslip.csv', index=False)
    print('\nAFTER THE M7.0. pre_* = pre-existing families vs their own baseline (mature repeats, between-quake 2012..M7-0.5 yr, conditional '
          'binomial); all_* = all families, counts and repeats per above-cut event (no ratio: aftershock productivity); postcut = first-30-d Mc + 0.2.\n',
          AF.round(3).to_string(index=False), flush=True)
    # repeater fraction after the M7
    famev = set(C.EventID[C.fam >= 0]); repev = set(E.EventID[E.rep]); rows = []
    edges = np.r_[-730, -365, 0, 0.1, 1, 3, 10, 30, 100, 300, (T1 - TM7) / DAY]
    for gname in ('W1', 'CapeOff', 'oldbox'):
        rgs = GROUPS[gname]; cutg = max(CUT[r] for r in rgs)
        x = C[C.reg.isin(rgs) & (C.Magnitude >= cutg - 1e-9)].copy(); x['isrep'] = x.EventID.isin(repev); x['d'] = (x.yr - TM7) / DAY
        t = x.groupby(pd.cut(x.d, edges), observed=False).agg(n_all=('isrep', 'size'), n_rep=('isrep', 'sum'))
        n = t.n_all.where(t.n_all > 0); p = t.n_rep / n; c_ = (p + 1 / (2 * n)) / (1 + 1 / n); h = np.sqrt(p * (1 - p) / n + 1 / (4 * n ** 2)) / (1 + 1 / n)
        t['frac'] = p; t['lo'] = c_ - h; t['hi'] = c_ + h; t['grp'] = gname
        t = t.reset_index(); t['d_mid'] = [iv.mid for iv in t.d]; t['d'] = t.d.astype(str); rows.append(t)
    FR = pd.concat(rows); FR.to_csv(f'{O}/afterslip_frac.csv', index=False)
    print('\nrepeat fraction of above-cut events (repeats = 2nd+ family events) by days after the M7 (early bins partly completeness):\n',
          FR.pivot_table(index='d_mid', columns='grp', values='frac').round(2).to_string())
    # repeats per background event per year (repeats by family region; background = events in no family, by event region)
    C['cut'] = C.reg.map(CUT); bg = C[(C.Magnitude >= C.cut - 1e-9) & ~C.EventID.isin(famev)]
    yrs = np.arange(2008, 2027); rows = []
    for rg in BASE_REGS:
        r_ = E[E.rep & (E.freg == rg)]
        for y in yrs:
            nb_ = int(((bg.reg == rg) & (bg.yr >= y) & (bg.yr < y + 1)).sum()); nr = int(((r_.yr >= y) & (r_.yr < y + 1)).sum())
            rows.append(dict(reg=rg, year=y, n_rep=nr, n_bg=nb_, rep_per_bg=nr / nb_ if nb_ else np.nan))
    RB = pd.DataFrame(rows); RB.to_csv(f'{O}/rep_per_bg.csv', index=False)
    print('\nrepeats per year (family region):\n', RB.pivot(index='reg', columns='year', values='n_rep').to_string())
    # ---------------- consistency with the old-box catalog
    Old = pd.read_csv(f'{R}/data/sci/repeaters_2008_2026/clusters.csv'); Old['yr'] = dyr(Old.Time)
    Old['reg'] = region(Old.Latitude.values, Old.Longitude.values); rows = []
    for name, X, col in (('old_fixed_90', Old, 'fixed_90'), ('merged', C, 'fam')):
        Y = X[X[col] >= 0].copy(); Y['f'] = Y[col]; ce = Y.groupby('f')[['Latitude', 'Longitude']].median()
        Y['freg'] = Y.f.map(pd.Series(region(ce.Latitude.values, ce.Longitude.values), index=ce.index)); Y = Y[Y.freg.isin(['CapeOff', 'Petrolia', 'E'])]
        Y = Y[Y.Magnitude >= Y.freg.map(CUT) - 1e-9].sort_values(['f', 'yr']); Y = Y[Y.groupby('f').f.transform('size') >= 2]
        Y['rep'] = Y.groupby('f').cumcount() > 0
        for rg in ('CapeOff', 'Petrolia', 'E'):
            y = Y[(Y.freg == rg) & Y.rep]
            rows.append(dict(catalog=name, reg=rg, n_fam=Y[Y.freg == rg].f.nunique(), reps_2012_M7m6=int(((y.yr >= 2012) & (y.yr < TM7 - 0.5)).sum()),
                             pre6m=int(((y.yr >= TM7 - 0.5) & (y.yr < TM7)).sum()), post30d=int(((y.yr >= TM7) & (y.yr < TM7 + 30 * DAY)).sum()),
                             post30d_1y=int(((y.yr >= TM7 + 30 * DAY) & (y.yr < TM7 + 1)).sum())))
    CS = pd.DataFrame(rows); CS.to_csv(f'{O}/consistency.csv', index=False); print('\nCONSISTENCY (same cuts):\n', CS.to_string(index=False))
    fig(E, F, Q, TM7, T1, FR, PM)


def fig(E, F, Q, TM7, T1, FR, PM):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    a = ax[0]
    for k, rg in enumerate(['W2', 'W1b', 'W1a', 'CapeOff']):
        fi = F[F.reg == rg].sort_values('t0').index
        for j, f in enumerate(fi):
            e = E[E.fam == f]; a.plot(e.yr, np.full(len(e), k * 60 + j % 60), '.', ms=3, color=f'C{k}')
        a.text(2008.2, k * 60 + 30, rg, color=f'C{k}', fontsize=9)
    for kq, (t, la, lo) in Q.items(): a.axvline(t, color='r' if kq == '2024 M7.0' else '0.6', lw=0.6)
    a.set_xlabel('year'); a.set_yticks([]); a.set_title('(a) family events above the cut (rows = families)')
    a = ax[1]
    for g, x in FR.groupby('grp'):
        a.errorbar(x.d_mid, x.frac, yerr=[(x.frac - x.lo).fillna(0).clip(lower=0), (x.hi - x.frac).fillna(0).clip(lower=0)], fmt='o-', label=g, ms=4)
    a.set_xscale('symlog', linthresh=1); a.axvline(0, color='r', lw=0.6); a.set_xlabel('days after the M7.0 (bin centre)')
    a.set_ylabel('repeat fraction of events above cut'); a.legend(); a.set_title('(b) repeat fraction (early bins partly completeness)')
    a = ax[2]; x = PM[(PM.families == 'all') & (PM.rule == 'age1y') & PM.group.isin(['W1a', 'W1b', 'W2', 'CapeOff', 'Petrolia', 'E', 'oldbox'])].reset_index(drop=True)
    y = np.arange(len(x)); a.barh(y - 0.2, x.expected, height=0.4, color='0.7', label='expected (baseline)'); a.barh(y + 0.2, x.obs, height=0.4, color='C3', label='observed')
    a.set_yticks(y); a.set_yticklabels([f'{g} (P0 {p:.2f})' for g, p in zip(x.group, x.p0)]); a.set_xlabel('repeats in the 6 months before the M7.0')
    a.legend(); a.set_title('(c) pre-M7 6-month window (symmetric age rule)')
    plt.tight_layout(); plt.savefig(f'{R}/figures/creep_west.png', dpi=120); plt.close(); print('figure written')


if __name__ == '__main__':
    main()
