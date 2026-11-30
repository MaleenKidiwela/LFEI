#!/usr/bin/env python
"""Tidal response of the MTJ repeaters, phase-free primary test (user 2026-11-29; plan scratchpad plan_tides_repeaters.md,
Fable plan review GO-with-changes: changes 1, 2, 5, 6, 7, 8 implemented here; the stress model (changes 3, 4, 9) only
interprets a detected phase and is a later stage).

Data: data/sci/slip_history/events.csv, version allM (1149 repeater events, 390 families, chains < 1 d collapsed).
Comparison: ordinary ComCat earthquakes (sci_slip_history.load_comcat), repeater events removed, same volumes, M >= 2.0.

Estimator (as scripts/sci_repeater_tides.py / sci_ducellier_tides_time.py): M2 (primary), N2, O1 rate-modulation amplitude,
signed and day-block debiased (expected 0 under no modulation); K1, S2 report-only (day-night detection leaks into them).
Nulls: (a) off-tide periods (semidiurnal band for M2/N2/S2, diurnal band for O1/K1); (b) independent integer-day shifts of
15-350 d per 30-day block of events (keeps day-night and seasonal detection patterns and burstiness, randomises tidal phase;
Fable code review fix 1); p = (1 + #null >= observed) / (N + 1), 1000 shifts; S2 untestable this way. Five predeclared groups:
M2 significant at p < 0.01. Uncertainty: day-block bootstrap. Repeaters and ordinary events both within 80 km of 40.35 N 124.5 W.
Primary variant excludes 60 d after every M >= 5.5 within 100 km of 40.35 N 124.5 W (post-mainshock rate decay); the
'all' variant keeps them. Check variant: M >= 2.0.
Synthetic recovery test: the real event times of a group are thinned with 1 + a cos(phi - phi0) (phi0 from the full set) after
random integer-day shifts; detection = amplitude above the shift-null 95th percentile.
Q3 (one predeclared contrast per mainshock): M2 amplitude projected on the full-set phase phi0, last 3 yr before the
mainshock minus 2008-2018 background, against the same statistic for 3-yr windows ending at all other dates (random-date null).
Outputs data/sci/repeater_tides_v2/: groups.csv, power.csv, q3.csv, q3_null.csv, ordinary_q3_counts.csv, summary.json
"""
import os, sys, json
import numpy as np, pandas as pd
os.environ.setdefault('OMP_NUM_THREADS', '1')
R = '/home/seismic/LFE'; sys.path.insert(0, f'{R}/scripts')
import sci_ducellier_compare as C
import sci_ducellier_tides_time as T
import importlib.util
spec = importlib.util.spec_from_file_location('sh', f'{R}/scripts/sci_slip_history.py'); sh = importlib.util.module_from_spec(spec); spec.loader.exec_module(sh)

OUT = f'{R}/data/sci/repeater_tides_v2'; os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(29)
CONST = ['M2', 'N2', 'O1', 'K1', 'S2']; PRIMARY = ['M2', 'N2', 'O1']
NSHIFT = 1000; NBOOT = 300
OFF_SD = np.r_[np.linspace(10.6, 11.7, 125), np.linspace(13.0, 14.2, 125)]      # semidiurnal off-tide periods (h)
OFF_D = np.r_[np.linspace(20.0, 22.0, 125), np.linspace(27.2, 29.5, 125)]       # diurnal off-tide periods, avoiding Q1/OO1
HYP_S = (40.297833, -124.626, 16.51); HYP_D = (40.3901667, -124.298, 27.04); H64 = (40.525, -124.423, 17.91)
MAIN = {'doublet': pd.Timestamp('2021-12-20 20:10:20'), 'M6.4': pd.Timestamp('2022-12-20 10:34:24'), 'M7.0': pd.Timestamp('2024-12-05 18:44:21')}
CEN = (40.35, -124.5)


def epi(la, lo, p):
    k = 111.2 * np.cos(np.radians(p[0]))
    return np.hypot((np.asarray(lo, float) - p[1]) * k, (np.asarray(la, float) - p[0]) * 111.2)


def masks(D):
    la, lo, z = D.lat.values, D.lon.values, D.depth.values
    return {
        'all': np.ones(len(D), bool),
        'patch S (creeping, 17.5-25 km)': (la >= 40.27) & (la <= 40.345) & (lo >= -124.645) & (lo <= -124.455) & (z >= 17.5) & (z <= 25),
        'creeping zone 124.65-124.45 W': (lo >= -124.65) & (lo <= -124.45) & (la >= 40.2) & (la <= 40.45),
        'Mendocino fault offshore W of 124.65 W': (lo < -124.65) & (lo >= -125.6) & (la >= 40.2) & (la <= 40.6),
        'onshore E of 124.35 W': (lo > -124.35) & (la >= 39.9) & (la <= 40.8),
        'deep >= 20 km (report only)': z >= 20,
        'shallow < 20 km (report only)': z < 20,
    }


def tsec(t): return (pd.to_datetime(t) - C.TREF).dt.total_seconds().to_numpy()


def amp(ts, c): return T.amp_signed(*T.parts(ts, T.PER_H[c]))


def phase(ts, c):
    phi = 2 * np.pi * np.mod(ts / 3600.0 / T.PER_H[c], 1.0); return np.angle(np.exp(1j * phi).sum())


def proj(ts, c, phi0):
    if len(ts) == 0: return np.nan
    phi = 2 * np.pi * np.mod(ts / 3600.0 / T.PER_H[c], 1.0); return 2 * np.mean(np.cos(phi - phi0))


def block_shift(ts):
    """independent integer-day shift (15-350 d, either sign) per 30-day block of events (code review fix 1: a common shift
    leaves the phase-free amplitude unchanged)."""
    blk = np.floor(ts / (30 * 86400.0)).astype(np.int64); ub, inv = np.unique(blk, return_inverse=True)
    return ts + (rng.integers(15, 351, len(ub)) * rng.choice([-1, 1], len(ub)))[inv] * 86400.0


def shift_null(ts, c, n): return np.array([amp(block_shift(ts), c) for _ in range(n)])


def boot_sd(ts, c):
    day = np.floor(ts / 86400).astype(np.int64); ud, inv = np.unique(day, return_inverse=True); out = []
    for _ in range(NBOOT):
        w = rng.poisson(1.0, len(ud)); idx = np.repeat(np.arange(len(ts)), w[inv])
        if len(idx) >= 20: out.append(amp(ts[idx], c))
    return float(np.nanstd(out))


def group_stats(ts, c):
    a = amp(ts, c); sh_ = shift_null(ts, c, NSHIFT)
    off = np.array([T.amp_signed(*T.parts(ts, p)) for p in (OFF_D if c in ('O1', 'K1') else OFF_SD)])
    pz = float((1 + (sh_ >= a).sum()) / (len(sh_) + 1)) if c != 'S2' else np.nan     # S2 is degenerate under integer-day shifts
    return dict(n=len(ts), a=a, boot_sd=boot_sd(ts, c), shift_null95=float(np.nanpercentile(sh_, 95)), shift_null_sd=float(np.nanstd(sh_)), p_shift=pz,
                off_null95=float(np.nanpercentile(np.abs(off), 95)), phase_deg=float(np.degrees(phase(ts, c)) % 360))


def excl_mask(t, big):
    m = np.ones(len(t), bool); tt = pd.to_datetime(t).values
    for tq in big: m &= ~((tt >= tq) & (tt < tq + np.timedelta64(60, 'D')))
    return m


def main():
    E = pd.read_csv(f'{R}/data/sci/slip_history/events.csv'); E = E[E.version == 'allM'].copy()
    E = E.rename(columns={'Latitude': 'lat', 'Longitude': 'lon', 'Magnitude': 'mag'}); E['t'] = pd.to_datetime(E.Time)
    assert len(E) == 1149, len(E)
    E = E[epi(E.lat, E.lon, CEN) <= 80].copy()      # same 80 km volume as the ordinary earthquakes (review fix 6)
    print('repeater events within 80 km:', len(E), flush=True)
    Q = sh.load_comcat(); Q['t'] = pd.to_datetime(Q.time, utc=True).dt.tz_convert(None)
    big = Q[(Q.mag >= 5.5) & (epi(Q.latitude, Q.longitude, CEN) <= 100)].sort_values('t')
    print('M>=5.5 within 100 km:', [(str(a)[:10], round(b, 2)) for a, b in zip(big.t, big.mag)], flush=True)
    BIG = big.t.values
    O = Q[~Q.id.isin(E.comcat_id.dropna()) & (Q.mag >= 2.0)].rename(columns={'latitude': 'lat', 'longitude': 'lon'}).copy()
    O = O[(epi(O.lat, O.lon, CEN) <= 80)]
    E['keep'] = excl_mask(E.t, BIG); O['keep'] = excl_mask(O.t, BIG)
    E['ts'] = tsec(E.t); O['ts'] = tsec(O.t)

    rows = []
    for cat, D in (('repeaters', E), ('ordinary M>=2', O)):
        for gname, m in masks(D).items():
            for variant, vm in (('excl 60 d after M5.5', D.keep.values), ('all times', np.ones(len(D), bool)), ('M>=2, excl', D.keep.values & (D.mag.values >= 2.0))):
                if cat != 'repeaters' and variant == 'M>=2, excl': continue
                ts = D.ts.values[m & vm]
                if len(ts) < 30: continue
                for c in CONST:
                    r = group_stats(ts, c); r.update(cat=cat, group=gname, variant=variant, const=c, primary=c in PRIMARY); rows.append(r)
                print(cat, gname, variant, len(ts), 'M2 a=%.3f' % [x for x in rows if x['group'] == gname and x['cat'] == cat and x['variant'] == variant and x['const'] == 'M2'][0]['a'], flush=True)
    G = pd.DataFrame(rows); G.to_csv(f'{OUT}/groups.csv', index=False)

    # phase of the full repeater set (primary variant) for projections
    tsA = E.ts.values[E.keep.values]; phi0 = phase(tsA, 'M2')
    pA = float(G[(G.cat == 'repeaters') & (G.group == 'all') & (G.variant == 'excl 60 d after M5.5') & (G.const == 'M2')].p_shift.iloc[0])

    # synthetic recovery test (power): thinning of shifted real times
    prow = []
    for gname, m in masks(E).items():
        ts0 = E.ts.values[m & E.keep.values]
        if len(ts0) < 30: continue
        thr = float(G[(G.cat == 'repeaters') & (G.group == gname) & (G.variant == 'excl 60 d after M5.5') & (G.const == 'M2')].shift_null95.iloc[0])
        for a_true in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4):
            det, nd = [], []
            for _ in range(200):
                # 4 block-shifted copies, Bernoulli-thinned with probability (1 + a cos(phi - phi0)) / (4 (1 + a)) (review fix 2)
                pool = np.concatenate([block_shift(ts0) for _ in range(4)])
                phi = 2 * np.pi * np.mod(pool / 3600.0 / T.PER_H['M2'], 1.0); w = 1 + a_true * np.cos(phi - phi0)
                sel = pool[rng.random(len(pool)) < w / (4 * (1 + a_true))]; nd.append(len(sel))
                det.append(amp(sel, 'M2') > thr)
            prow.append(dict(group=gname, n=len(ts0), n_drawn_mean=float(np.mean(nd)), a_true=a_true, detect_frac=float(np.mean(det)), threshold=thr))
        print('power', gname, [(p['a_true'], p['detect_frac']) for p in prow if p['group'] == gname], flush=True)
    P = pd.DataFrame(prow); P.to_csv(f'{OUT}/power.csv', index=False)

    # Q3: projected M2 amplitude, last 3 yr before each mainshock vs 2008-2018 background
    def sel_main(D, name):
        if name == 'doublet': return (epi(D.lat, D.lon, HYP_S) <= 15) | (epi(D.lat, D.lon, HYP_D) <= 15)
        if name == 'M6.4': return epi(D.lat, D.lon, H64) <= 15
        return (D.lon.values >= -125.3) & (D.lon.values <= -124.45) & (D.lat.values >= 40.2) & (D.lat.values <= 40.6)
    q3, qn, oc = [], [], []
    y3 = pd.Timedelta(days=int(3 * 365.25)); BG0, BG1 = np.datetime64('2008-01-01'), np.datetime64('2019-01-01')
    for name, tq in MAIN.items():
        for cat, D in (('repeaters', E), ('ordinary M>=2', O)):
            m = sel_main(D, name) & D.keep.values; tt = D.t.values; ts = D.ts.values
            bg = m & (tt >= BG0) & (tt < BG1)
            pre = m & (tt >= np.datetime64(tq - y3)) & (tt < np.datetime64(tq))
            a_bg, a_pre = proj(ts[bg], 'M2', phi0), proj(ts[pre], 'M2', phi0); d = a_pre - a_bg
            if cat != 'repeaters':
                oc.append(dict(mainshock=name, n_bg=int(bg.sum()), n_pre=int(pre.sum())))
            res = {}
            for nv, last in (('all ends', pd.Timestamp('2026-06-01')), ('ends <= 2018-12', pd.Timestamp('2018-12-31'))):
                null = []
                for end in pd.date_range('2011-01-01', last, freq='30D'):
                    if (end > tq - y3) and (end - y3 < tq): continue          # no overlap with the pre-mainshock window (review fix 4)
                    w = m & (tt >= np.datetime64(end - y3)) & (tt < np.datetime64(end))
                    if w.sum() >= 10 and (bg & ~w).sum() >= 10:
                        null.append(proj(ts[w], 'M2', phi0) - proj(ts[bg & ~w], 'M2', phi0))      # leave-window-out background
                        if nv == 'all ends': qn.append(dict(mainshock=name, cat=cat, end=str(end.date()), n=int(w.sum()), d=null[-1]))
                null = np.array(null)
                ok = pre.sum() >= 10 and bg.sum() >= 10 and len(null) >= 20
                res[nv] = (float((1 + (null >= d).sum()) / (len(null) + 1)) if ok else np.nan, len(null))
            # block-shift null for d (event times in the selection shifted per 30-day block; selection by true time kept)
            ok = pre.sum() >= 10 and bg.sum() >= 10
            if ok:
                tsm = ts.copy(); dn = []
                for _ in range(NSHIFT):
                    tsm[m] = block_shift(ts[m]); dn.append(proj(tsm[pre], 'M2', phi0) - proj(tsm[bg], 'M2', phi0))
                p_bs = float((1 + (np.array(dn) >= d).sum()) / (NSHIFT + 1))
            else:
                p_bs = np.nan
            span_yr = (min(pd.Timestamp('2026-06-01'), pd.Timestamp('2026-11-01')) - pd.Timestamp('2008-01-01')).days / 365.25
            q3.append(dict(mainshock=name, cat=cat, n_bg=int(bg.sum()), n_pre=int(pre.sum()), a_bg=a_bg, a_pre=a_pre, diff=d,
                           amp_free_bg=amp(ts[bg], 'M2') if bg.sum() >= 10 else np.nan, amp_free_pre=amp(ts[pre], 'M2') if pre.sum() >= 10 else np.nan,
                           p_random_date=res['all ends'][0], n_windows=res['all ends'][1], p_random_date_pre2019=res['ends <= 2018-12'][0],
                           n_windows_pre2019=res['ends <= 2018-12'][1], n_independent=round(span_yr / 3, 1), p_block_shift=p_bs,
                           detectable_diff_95=float(1.96 * np.sqrt(2 / max(pre.sum(), 1) + 2 / max(bg.sum(), 1))),
                           note='pre window spans earlier mainshocks beyond the 60 d cut' if name != 'doublet' else ''))
            print('Q3', name, cat, q3[-1], flush=True)
    pd.DataFrame(q3).to_csv(f'{OUT}/q3.csv', index=False); pd.DataFrame(qn).to_csv(f'{OUT}/q3_null.csv', index=False)
    pd.DataFrame(oc).to_csv(f'{OUT}/ordinary_q3_counts.csv', index=False)

    S = dict(n_repeaters=len(E), n_repeaters_kept=int(E.keep.sum()), n_ordinary=len(O), phi0_M2_deg=float(np.degrees(phi0) % 360), p_M2_full_set=pA, phi0_note='phase from the full kept set; meaningful only if p_M2_full_set is small',
             big=[(str(a)[:19], float(b)) for a, b in zip(big.t, big.mag)],
             primary=G[(G.const == 'M2') & (G.variant == 'excl 60 d after M5.5')][['cat', 'group', 'n', 'a', 'boot_sd', 'shift_null95', 'shift_null_sd', 'p_shift']].to_dict('records'))
    json.dump(S, open(f'{OUT}/summary.json', 'w'), indent=1, default=float)
    print(json.dumps(S, indent=1, default=float)[:3000])


if __name__ == '__main__':
    main()
