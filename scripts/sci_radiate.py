#!/usr/bin/env python
"""Do the triggered earthquakes radiate outward from a rupture? Repeaters and non-repeaters (user request 2026-11-29).
Plan scratchpad plan_radiate.md; Fable plan review GO-with-changes (10 changes adopted, see below); user: use the jump in cumulative count.

Cases: 2021-12-20 doublet (distance = 3-D to the nearer hypocentre; window to the 2022 M6.4) and 2022-12-20 M6.4 (distance = 3-D to the
nearest finite-fault subfault with slip >= 20 % of max, USGS model, Fable change 6; 1 yr). 2021-07-18 M5.12: counts table only (change 10).
Within RMAX km, M >= 2. Background = the quiet years 2012, 2013, 2017, 2018, 2019 at their actual distances (changes 1, 2):
  non-repeaters: catalog events that are not family events; repeaters of EXISTING families: events of families that existed before each
  quiet year; NEW-family events: events of families born in that year, 2017-2019 only (2012-13 are left-censored).
Jump (user): log-time bins with excess >= 10 events and Poisson P < 0.01 (change 5); the jump ends at the last such bin.
Non-repeaters inside the jump: background-corrected median distance per bin (unclipped cumulative excess) with bootstrap 90 %;
Spearman(distance, log t) against a synthetic recovery test without migration (kernel = events 0.1-3 d, leave-one-bin-out, change 8) and a
positive control with an injected log-time front (+3 km per decade) to show what is detectable.
Repeaters: dots only + three-bin observed/expected (0-10, 10-100, 100-end d) by events and by families (changes 4, 9); 'pushed repeats'
reported as a count only (change 3). Outputs data/sci/radiate/*.csv, summary.json; figures/radiate.png. Usage: python -I scripts/sci_radiate.py [NSYN]
"""
import sys, json, os, importlib.util
import numpy as np, pandas as pd
from scipy.stats import spearmanr, poisson

R = '/home/seismic/LFE'; OUT = f'{R}/data/sci/radiate'; FIG = f'{R}/figures/radiate.png'
NSYN = int(sys.argv[1]) if len(sys.argv) > 1 else 500
rng = np.random.default_rng(20261201)
spec = importlib.util.spec_from_file_location('sh', f'{R}/scripts/sci_slip_history.py'); sh = importlib.util.module_from_spec(spec); spec.loader.exec_module(sh)
spec2 = importlib.util.spec_from_file_location('da', f'{R}/scripts/sci_doublet_after.py'); da = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(da)
dyr = sh.dyr; excess_stats = da.excess_stats
TD = float(dyr(['2021-12-20T20:10:20.31'])[0]); T64 = float(dyr(['2022-12-20T10:34:24.77'])[0]); T51 = float(dyr(['2021-07-18T06:46:12.65'])[0])
K = 111.2 * np.cos(np.radians(40.4))
RMAX = 40.0; MMIN = 2.0
BINS = [0.01, 0.1, 0.3, 1, 3, 10, 30, 100, 200, 365.25]
DB = np.r_[np.arange(0, 30, 2.5), 30, 35, RMAX + 1e-6]
BG_YEARS = [2012, 2013, 2017, 2018, 2019]; NEW_BG_YEARS = [2017, 2018, 2019]
WC = lambda M: 10 ** (-2.44 + 0.59 * M)          # Wells & Coppersmith (1994) subsurface rupture length, km


def pts_dist(la, lo, z, P):
    la, lo, z = np.asarray(la, float), np.asarray(lo, float), np.asarray(z, float)
    out = np.full(len(la), np.inf)
    for p in P:
        out = np.minimum(out, np.hypot(np.hypot((la - p[0]) * 111.2, (lo - p[1]) * K), z - p[2]))
    return out


def main():
    os.makedirs(OUT, exist_ok=True); summary = {}
    C = sh.load_comcat(); C = C[(C.yr >= 2008) & (C.mag >= MMIN)].reset_index(drop=True)
    E = pd.read_csv(f'{R}/data/sci/slip_history/events.csv'); E = E[E.version == 'allM']
    famid = dict(zip('nc' + E.EventID.astype(str), E.fam)); tf = E.groupby('fam').yr.min()
    C['fam'] = C.id.map(famid); C['is_rep'] = C.fam.notna(); C['tfam'] = C.fam.map(tf)
    ff = sh.read_fsp(f'{R}/data/faults/ffm/nc73821036_complete_inversion.fsp'); ff = ff[ff.slip_m >= 0.2 * ff.slip_m.max()]
    CASES = {'doublet': dict(t0=TD, t1=T64, P=[(40.297833, -124.626, 16.51), (40.3901667, -124.298, 27.04)], rup=[('ML 5.65', WC(5.65) / 2), ('Mw 6.2', WC(6.2) / 2)]),
             'M6.4': dict(t0=T64, t1=T64 + 1.0, P=list(zip(ff.lat, ff.lon, ff.z)), rup=[]),
             'M5.12': dict(t0=T51, t1=TD, P=[(40.3235, -124.4255, 30.91)], rup=[('M5.12', WC(5.12) / 2)])}
    summary['ffm_M64_subfaults_used'] = int(len(ff)); summary['ffm_M64_depth_range'] = [float(ff.z.min()), float(ff.z.max())]
    bins_rows, ev_rows, syn_rows, rep_rows, bg_rows = [], [], [], [], []
    for name, cs in CASES.items():
        t0, t1 = cs['t0'], cs['t1']; L = (t1 - t0) * 365.25
        C['d'] = pts_dist(C.latitude, C.longitude, C.depth, cs['P'])
        A = C[(C.yr > t0 + 1e-6) & (C.yr < t1 - 1e-6) & (C.d <= RMAX)].copy(); A['dt_d'] = (A.yr - t0) * 365.25; A = A[A.dt_d >= BINS[0]]
        A['cls'] = np.where(~A.is_rep, 'non', np.where(A.tfam < t0, 'rep_existing', 'rep_new'))
        Q = C[np.floor(C.yr).isin(BG_YEARS) & (C.d <= RMAX)].copy(); Qy = np.floor(Q.yr)
        Q['cls'] = np.where(~Q.is_rep, 'non', np.where(Q.tfam < Qy, 'rep_existing', 'rep_new'))
        bgd = {'non': (Q[Q.cls == 'non'], float(len(BG_YEARS))), 'rep_existing': (Q[Q.cls == 'rep_existing'], float(len(BG_YEARS))),
               'rep_new': (Q[(Q.cls == 'rep_new') & np.floor(Q.yr).isin(NEW_BG_YEARS)], float(len(NEW_BG_YEARS)))}
        for k_, (b, dur) in bgd.items():
            bg_rows.append(dict(case=name, cls=k_, n_per_yr=len(b) / dur, median_d=float(b.d.median()) if len(b) else np.nan,
                                q25=float(b.d.quantile(.25)) if len(b) else np.nan, q75=float(b.d.quantile(.75)) if len(b) else np.nan))
        bins = [x for x in BINS if x < L] + [L]
        if name == 'M5.12':        # counts table only
            for k_ in ('non', 'rep_existing', 'rep_new'):
                b, dur = bgd[k_]
                for a_, b_ in [(0.01, 10), (10, 100), (100, L)]:
                    n = int(((A.cls == k_) & (A.dt_d >= a_) & (A.dt_d < b_)).sum()); e = len(b) * (b_ - a_) / 365.25 / dur
                    rep_rows.append(dict(case=name, cls=k_, a_d=a_, b_d=round(b_, 1), n_events=n, n_families=int(A[(A.cls == k_) & (A.dt_d >= a_) & (A.dt_d < b_)].fam.nunique()),
                                         expected=round(e, 2), P_ge=float(poisson.sf(n - 1, e)) if e > 0 else (0.0 if n else 1.0)))
            continue
        # --- non-repeaters: bins, jump, corrected median, synthetic + positive control
        a = A[A.cls == 'non']; b, dur = bgd['non']
        jump_end = None; open_jump = True                 # the jump = contiguous significant bins from the start (later isolated excess is not part of it)
        for lo_, hi_ in zip(bins[:-1], bins[1:]):
            o = a[(a.dt_d >= lo_) & (a.dt_d < hi_)]; scale = (hi_ - lo_) / 365.25 / dur
            d50, d25, d75, no, nb = excess_stats(o.d, b.d, scale, DB); pe = float(poisson.sf(no - 1, nb)) if nb > 0 else 0.0
            sig = (no - nb >= 10) and pe < 0.01
            boot = []
            if sig and no >= 10:
                for _ in range(300):
                    ob = o.d.values[rng.integers(0, len(o), len(o))]; bs = b.d.values[rng.integers(0, len(b), rng.poisson(len(b)))]
                    boot.append(excess_stats(ob, bs, scale, DB)[0])
            if sig and open_jump: jump_end = hi_
            elif not sig: open_jump = False
            bins_rows.append(dict(case=name, cls='non', a_d=lo_, b_d=round(hi_, 3), n_obs=int(no), n_bg=round(nb, 2), P_excess=pe, in_jump=bool(sig and jump_end is not None and hi_ <= jump_end),
                                  excess_d50=d50 if sig else np.nan, lo90=np.nanpercentile(boot, 5) if boot else np.nan, hi90=np.nanpercentile(boot, 95) if boot else np.nan,
                                  raw_d50=float(o.d.median()) if len(o) else np.nan))
        jb = [(lo_, hi_) for lo_, hi_ in zip(bins[:-1], bins[1:]) if jump_end and hi_ <= jump_end + 1e-9]
        aj = a[a.dt_d < (jump_end or 0)]
        bg_in_jump = sum(len(b) * (hi_ - lo_) / 365.25 / dur for lo_, hi_ in jb)
        summary[f'{name}_jump'] = dict(end_d=jump_end, n_events=int(len(aj)), expected_background=round(bg_in_jump, 2),
                                       background_fraction=round(bg_in_jump / max(len(aj), 1), 3))
        if len(aj) >= 10:
            rho = spearmanr(np.log10(aj.dt_d), aj.d).statistic
            def synth(front=0.0):
                dd, tt = [], []
                for lo_, hi_ in jb:
                    ker = a[(a.dt_d >= 0.1) & (a.dt_d < 3) & ~((a.dt_d >= lo_) & (a.dt_d < hi_))].d.values      # leave-one-bin-out kernel
                    no = int(((a.dt_d >= lo_) & (a.dt_d < hi_)).sum()); nexp = len(b) * (hi_ - lo_) / 365.25 / dur
                    nbg = rng.poisson(nexp); na = max(0, no - nbg)
                    t_af = np.exp(rng.uniform(np.log(lo_), np.log(hi_), na)); t_bg = np.exp(rng.uniform(np.log(lo_), np.log(hi_), nbg))
                    if na and len(ker): dd += list(ker[rng.integers(0, len(ker), na)] + front * np.log10(t_af / 0.1)); tt += list(t_af)
                    if nbg: dd += list(b.d.values[rng.integers(0, len(b), nbg)]); tt += list(t_bg)
                return spearmanr(np.log10(tt), dd).statistic if len(dd) > 3 else np.nan
            null = np.array([synth() for _ in range(NSYN)]); thr = np.nanpercentile(null, 95)
            pos = np.array([synth(3.0) for _ in range(max(NSYN // 2, 100))])
            syn_rows.append(dict(case=name, n=len(aj), rho_obs=float(rho), rho_null_median=float(np.nanmedian(null)), rho_null_p95=float(thr),
                                 P=float((np.sum(null >= rho) + 1) / (np.sum(~np.isnan(null)) + 1)), power_front_3km_per_decade=float(np.mean(pos >= thr))))
        # --- repeaters: three bins observed vs expected, existing and new, by events and by families
        for k_ in ('rep_existing', 'rep_new'):
            b2, dur2 = bgd[k_]
            for a_, b_ in [(0.01, 10), (10, 100), (100, L)]:
                x = A[(A.cls == k_) & (A.dt_d >= a_) & (A.dt_d < b_)]; e = len(b2) * (b_ - a_) / 365.25 / dur2
                # expected families: quiet-year windows of the same length, distinct families (sliding, monthly)
                nf = []
                for y in (BG_YEARS if k_ == 'rep_existing' else NEW_BG_YEARS):
                    for s in np.arange(y, y + 1 - (b_ - a_) / 365.25 + 1e-9, 1 / 12):
                        nf.append(b2[(b2.yr >= s) & (b2.yr < s + (b_ - a_) / 365.25)].fam.nunique())
                rep_rows.append(dict(case=name, cls=k_, a_d=a_, b_d=round(b_, 1), n_events=int(len(x)), n_families=int(x.fam.nunique()), expected=round(e, 2),
                                     expected_families=round(float(np.mean(nf)), 2) if nf else np.nan,
                                     P_ge=float(poisson.sf(len(x) - 1, e)) if e > 0 else (0.0 if len(x) else 1.0)))
        for r_ in A.itertuples():
            ev_rows.append(dict(case=name, cls=r_.cls, id=r_.id, dt_d=round(r_.dt_d, 4), d=round(r_.d, 2), mag=r_.mag, depth=r_.depth,
                                lat=r_.latitude, lon=r_.longitude, fam=None if pd.isna(r_.fam) else int(r_.fam)))
        # background dots for the figure: quiet-year events, random times over the window (random-date null at the same density)
        for k_, (b2, dur2) in bgd.items():
            n = rng.poisson(len(b2) * L / 365.25 / dur2)
            if n and len(b2):
                pick = b2.iloc[rng.integers(0, len(b2), n)]
                for d_, t_ in zip(pick.d, np.exp(rng.uniform(np.log(BINS[0]), np.log(L), n))):
                    ev_rows.append(dict(case=name, cls='bg_' + k_, id='', dt_d=round(float(t_), 4), d=round(float(d_), 2), mag=np.nan, depth=np.nan, lat=np.nan, lon=np.nan, fam=None))
        summary[f'{name}_rupture_half_lengths_km'] = {n_: round(v, 2) for n_, v in cs['rup']}
    # pushed repeats (change 3): families with >= 3 events before t0, post-t0 interval < 0.5 x prior median
    Es = E.sort_values('yr'); pr = {}
    for name, t0, t1 in (('doublet', TD, T64), ('M6.4', T64, T64 + 1)):
        cnt = tot = 0
        for f, g in Es.groupby('fam'):
            pre = g[g.yr < t0].yr.values; post = g[(g.yr >= t0) & (g.yr < t1)].yr.values
            if len(pre) >= 3 and len(post):
                tot += 1; cnt += int((post[0] - pre[-1]) < 0.5 * np.median(np.diff(pre)))
        pr[name] = dict(families_with_3plus_prior_and_a_repeat=tot, pushed=cnt)
    summary['pushed_repeats'] = pr
    pd.DataFrame(bins_rows).to_csv(f'{OUT}/bins.csv', index=False); pd.DataFrame(ev_rows).to_csv(f'{OUT}/events.csv', index=False)
    pd.DataFrame(syn_rows).to_csv(f'{OUT}/synthetic.csv', index=False); pd.DataFrame(rep_rows).to_csv(f'{OUT}/repeaters_obs_exp.csv', index=False)
    pd.DataFrame(bg_rows).to_csv(f'{OUT}/background.csv', index=False)
    print(pd.DataFrame(bins_rows).round(3).to_string(), flush=True); print(pd.DataFrame(syn_rows).round(3).to_string(), flush=True)
    print(pd.DataFrame(rep_rows).round(3).to_string(), flush=True); print(pd.DataFrame(bg_rows).round(2).to_string(), flush=True)
    summary['synthetic'] = syn_rows
    json.dump(summary, open(f'{OUT}/summary.json', 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print(json.dumps({k: v for k, v in summary.items() if k != 'synthetic'}, default=str), flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    main()
