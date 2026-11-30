#!/usr/bin/env python
"""2024-12-05 M7.0: did it rupture a repeater-poor (locked) segment and stop at a repeater-rich (creeping) zone? (user 2026-11-29)
Plan: scratchpad plan_m7_v2.md; Fable plan reviews (plan_m7.md 11 changes; plan_m7_v2.md 12 changes) adopted. Priority E7, E1, E4, E6.

Denominator = the searched candidate lists of the two repeater runs (data/sci/repeaters_2008_2026/clusters.csv = old box, rule fixed_95;
data/sci/repeaters_west/clusters.csv = west run, rule west_95), with per-event station counts (base stations SNR >= 5, snr.npz). Each run is
analysed on its own (no 125.2 W seam); they overlap at 125.2-124.9 W. Pre-M7 repeater = event in a cluster with >= 2 members before the M7.
Distance = to the M7 FFM top trace (<= 10 km); along-strike x = km along the trace from the hypocentre (east positive).
E7 detectability (synthetic recovery test): template = repeater fraction per (magnitude, station-count) stratum in the creeping strip
    (Cape offshore, 124.65-124.45 W) of the old run; expected repeater events in each offshore segment if it had the template's fraction;
    observed vs expected and the 95 % upper limit on the intrinsic fraction relative to the template.
E1 profile: per FFM-defined segment, repeater fraction at a common cut (M >= 2.9) with Wilson 95 % intervals, FFM mean slip; where the slip
    ends vs where the repeater fraction jumps; block circular-shift null (10 km blocks) for corr(slip, repeater fraction) (p floor ~ 1/n_blocks);
    aftershock extent (first 3 days, ComCat) as an FFM-independent end of rupture.
E4 filling: post-M7 (2 d .. end) candidate events in each segment: fraction in families with >= 3 post-M7 events, persistence beyond 1 yr,
    at the same cut, rupture vs flanks.
E6 2024 west side: family events in 125.4-125.0 W, max-over-windows (same 7-week length) random-date null 2012-2024; swarm criteria; F6107
    hindsight null: fraction of pre-M7 candidate events within 10 km of the hypocentre whose cluster partners are all after the M7.
Outputs data/sci/m7_locked/*.csv, summary.json. Usage: python -I scripts/sci_m7_locked.py
"""
import json, os, importlib.util
import numpy as np, pandas as pd
from scipy.stats import binom, poisson, pearsonr

import sys
LOOSE = len(sys.argv) > 1 and sys.argv[1] == 'loose'      # user 2026-11-29: looser-rule version (fixed_90 / west_90)
R = '/home/seismic/LFE'; OUT = f'{R}/data/sci/m7_locked' + ('_90' if LOOSE else ''); os.makedirs(OUT, exist_ok=True)
spec = importlib.util.spec_from_file_location('sh', f'{R}/scripts/sci_slip_history.py'); sh = importlib.util.module_from_spec(spec); spec.loader.exec_module(sh)
T7 = float(sh.dyr(['2024-12-05T18:44:21.11'])[0]); HYP = (40.374, -125.0217); D = 1 / 365.25
K = 111.2 * np.cos(np.radians(40.37)); MCUT = 2.9
SEG = [('W2', -125.55, -125.30), ('W1', -125.30, -125.10), ('R_hyp', -125.10, -124.95), ('R_peak', -124.95, -124.75), ('R_fade', -124.75, -124.65),
       ('E_creep', -124.65, -124.45), ('E2', -124.45, -124.30)]


def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def main():
    S = {}
    ff = sh.read_fsp(f'{R}/data/faults/ffm/nc75095651_complete_inversion.fsp')
    top = ff[ff.z == ff.z.min()].sort_values('lon')
    def trace(lat, lon):
        x = (np.asarray(lon, float)[:, None] - top.lon.values[None]) * K; y = (np.asarray(lat, float)[:, None] - top.lat.values[None]) * 111.2
        return np.sqrt(x * x + y * y).min(1)
    def along(lon): return (np.asarray(lon, float) - HYP[1]) * K
    stS = pd.read_csv(f'{R}/data/sci/repeater_stations/final_stations.csv'); base = set(stS.station[stS.stage.str.startswith('base')])
    runs = {}
    for name, d, col in (('old', 'repeaters_2008_2026', 'fixed_90' if LOOSE else 'fixed_95'), ('west', 'repeaters_west', 'west_90' if LOOSE else 'west_95')):
        c = pd.read_csv(f'{R}/data/sci/{d}/clusters.csv'); z = np.load(f'{R}/data/sci/{d}/snr.npz')
        bm = np.array([str(s) in base for s in z['sta']]); c['nsta'] = (z['snr'][:, bm] >= 5).sum(1)      # rows match clusters.csv
        nt = pd.read_csv(f'{R}/data/sci/{d}/ncedc_events.txt', sep='|'); nt.columns = [x.strip('# ').strip() for x in nt.columns]
        c['magtype'] = c.EventID.map(dict(zip(nt.EventID, nt.MagType.astype(str).str.strip().str.lower())))
        c = c[c.magtype != 'mh'].reset_index(drop=True); bmask = None      # NCEDC placeholder magnitudes (Mh, mostly right after the M7) excluded
        c['yr'] = sh.dyr(c.Time); c['lab'] = c[col]; c['d'] = trace(c.Latitude, c.Longitude); c['x'] = along(c.Longitude)
        pre = c[c.yr < T7]; npre = pre[pre.lab >= 0].groupby('lab').size()
        c['rep_pre'] = c.lab.isin(npre[npre >= 2].index) & (c.yr < T7)
        post = c[c.yr >= T7]; npost = post[post.lab >= 0].groupby('lab').size()
        c['fam3_post'] = c.lab.isin(npost[npost >= 3].index) & (c.yr >= T7)
        c['seg'] = None
        for s_, a, b in SEG: c.loc[(c.Longitude >= a) & (c.Longitude < b), 'seg'] = s_
        runs[name] = c
    # FFM slip per segment (mean over subfaults whose lon falls in the segment)
    ffseg = {s_: float(ff[(ff.lon >= a) & (ff.lon < b)].slip_m.mean()) if ((ff.lon >= a) & (ff.lon < b)).any() else 0.0 for s_, a, b in SEG}
    # ---------------- E1 profile per run (pre-M7, within 10 km of the trace, M >= cut)
    rows = []
    for name, c in runs.items():
        p = c[(c.yr < T7) & (c.d <= 10) & (c.Magnitude >= MCUT) & c.seg.notna()]
        for s_, a, b in SEG:
            q = p[p.seg == s_]
            if len(q) == 0: continue
            k = int(q.rep_pre.sum()); lo, hi = wilson(k, len(q))
            rows.append(dict(run=name, seg=s_, lon_a=a, lon_b=b, n_events=len(q), n_rep=k, frac=k / len(q), lo95=lo, hi95=hi,
                             n_fams=int(q[q.rep_pre].lab.nunique()), med_nsta=float(q.nsta.median()), ffm_mean_slip_m=ffseg[s_]))
    prof = pd.DataFrame(rows); prof.to_csv(f'{OUT}/profile_M{MCUT}.csv', index=False); print(prof.round(3).to_string(), flush=True)
    # same without a magnitude cut (descriptive)
    rows2 = []
    for name, c in runs.items():
        p = c[(c.yr < T7) & (c.d <= 10) & c.seg.notna()]
        for s_, a, b in SEG:
            q = p[p.seg == s_]
            if len(q): rows2.append(dict(run=name, seg=s_, n_events=len(q), n_rep=int(q.rep_pre.sum()), frac=q.rep_pre.mean(), med_mag=float(q.Magnitude.median())))
    pd.DataFrame(rows2).to_csv(f'{OUT}/profile_allM.csv', index=False)
    # block circular-shift null on 10 km blocks along strike (old run, which covers the rupture and the east end)
    o = runs['old']; po = o[(o.yr < T7) & (o.d <= 10) & (o.Magnitude >= MCUT) & (o.Longitude >= -125.2) & (o.Longitude < -124.3)]
    edges = np.arange(-125.2, -124.3 + 1e-9, 10 / K)
    fr = np.array([po[(po.Longitude >= a) & (po.Longitude < b)].rep_pre.mean() if ((po.Longitude >= a) & (po.Longitude < b)).sum() else np.nan for a, b in zip(edges[:-1], edges[1:])])
    sl = np.array([ff[(ff.lon >= a) & (ff.lon < b)].slip_m.mean() if ((ff.lon >= a) & (ff.lon < b)).any() else 0.0 for a, b in zip(edges[:-1], edges[1:])])
    ok = ~np.isnan(fr); r_obs = pearsonr(sl[ok], fr[ok]).statistic
    shifts = [pearsonr(np.roll(sl, s)[ok], fr[ok]).statistic for s in range(1, len(sl))]
    S['E1_blocks'] = dict(block_km=10, edges=[round(e, 3) for e in edges], frac=[None if np.isnan(f) else round(float(f), 3) for f in fr], slip=[round(float(x), 3) for x in sl],
                         r_obs=float(r_obs), r_shifts=[round(float(x), 3) for x in shifts], P_le=float((np.sum(np.array(shifts) <= r_obs) + 1) / (len(shifts) + 1)),
                         note='p floor = 1/n_blocks; negative r = repeaters where slip is low')
    # where does the slip end vs where the repeater fraction jumps; aftershock extent (first 3 days, ComCat)
    prof_e = ff.groupby(ff.lon.round(2)).slip_m.mean(); east_end = float(prof_e[prof_e >= 0.2 * prof_e.max()].index.max())
    C = sh.load_comcat(); af = C[(C.yr > T7) & (C.yr < T7 + 3 * D) & (C.mag >= 2.5)]; af = af[trace(af.latitude, af.longitude) <= 10]
    S['E1_ends'] = dict(ffm_slip_ge20pct_east_end_lon=east_end, aftershocks_3d_lon_p95=float(af.longitude.quantile(.95)), aftershocks_3d_lon_p05=float(af.longitude.quantile(.05)),
                        n_aftershocks_3d=int(len(af)), creeping_strip_west_edge_lon=-124.65)
    # ---------------- E7 detectability: template = creeping strip fractions per (magnitude, station count) stratum
    tm = o[(o.yr < T7) & (o.d <= 10) & (o.seg == 'E_creep') & (o.Magnitude >= MCUT)]
    mb = [MCUT, 3.2, 3.6, 9]; sb = [0, 10, 20, 30, 99]
    def strat(df): return pd.cut(df.Magnitude, mb, right=False).astype(str) + '|' + pd.cut(df.nsta, sb, right=False).astype(str)
    tm = tm.assign(st=strat(tm)); tf = tm.groupby('st').rep_pre.agg(['mean', 'size'])
    glob_f = float(tm.rep_pre.mean())
    e7 = []
    for name, c in runs.items():
        p = c[(c.yr < T7) & (c.d <= 10) & (c.Magnitude >= MCUT) & c.seg.notna()].copy(); p['st'] = strat(p)
        p['f_t'] = p.st.map(tf['mean']).fillna(glob_f)
        for s_, a, b in SEG:
            q = p[p.seg == s_]
            if len(q) == 0 or s_ == 'E_creep' and name == 'old': continue
            exp = float(q.f_t.sum()); k = int(q.rep_pre.sum()); up = poisson.ppf(0.975, k + 0.5) if k else 3.0
            e7.append(dict(run=name, seg=s_, n_events=len(q), observed=k, expected_if_like_creeping_strip=round(exp, 1),
                           P_le=float(poisson.cdf(k, exp)), upper95_fraction_of_template=round(float(poisson.ppf(0.975, k) + 1) / exp, 3) if exp > 0 else None,
                           med_nsta=float(q.nsta.median()), template_med_nsta=float(tm.nsta.median())))
    e7 = pd.DataFrame(e7); e7.to_csv(f'{OUT}/E7_detectability.csv', index=False); print(e7.to_string(), flush=True)
    S['E7_template'] = dict(segment='E_creep (124.65-124.45 W), old run', n=int(len(tm)), frac=glob_f, note='west run linking recall ~55 % (NOTES): its expected values are upper bounds')
    # ---------------- E4 filling after the M7 (2 d .. end), same cut, within 10 km
    e4 = []
    for name, c in runs.items():
        p = c[(c.yr >= T7 + 2 * D) & (c.d <= 10) & (c.Magnitude >= MCUT) & c.seg.notna()]
        for s_, a, b in SEG:
            q = p[p.seg == s_]
            if len(q) == 0: continue
            f3 = q[q.fam3_post]; late = f3[f3.yr >= T7 + 1].lab.nunique()
            e4.append(dict(run=name, seg=s_, n_events=len(q), in_fam3=int(len(f3)), frac_fam3=len(f3) / len(q), n_fam3=int(f3.lab.nunique()), fams_repeating_after_1yr=int(late)))
    e4 = pd.DataFrame(e4); e4.to_csv(f'{OUT}/E4_filling.csv', index=False); print(e4.to_string(), flush=True)
    # ---------------- E6 2024 west side (125.4-125.0 W)
    w = pd.concat([runs['old'].assign(run='old'), runs['west'].assign(run='west')])
    w = w[(w.Longitude >= -125.4) & (w.Longitude < -125.0) & (w.d <= 10) & (w.lab >= 0)].drop_duplicates('EventID')
    ws = w.groupby(['run', 'lab']).yr.transform('size'); w = w[ws >= 2]
    L = 49 * D; obs = int(((w.yr >= 2024.28) & (w.yr < 2024.28 + L)).sum())
    starts = np.arange(2012.0, T7 - L, 7 * D); cnt = np.array([int(((w.yr >= s) & (w.yr < s + L)).sum()) for s in starts])
    other = cnt[(starts + L < 2024.0) | (starts > 2024.6)]
    S['E6_window'] = dict(window='2024-04-12 .. +7 weeks (chosen after seeing it)', observed=obs, max_other_windows=int(other.max()), frac_other_ge=float((other >= obs).mean()),
                          n_windows=int(len(other)), note='family events incl. families defined by post-M7 partners')
    sw = C[(C.yr >= 2024.2) & (C.yr < 2024.5) & C.longitude.between(-125.4, -125.0) & C.latitude.between(40.3, 40.48)].sort_values('yr')
    S['E6_swarm'] = dict(n=int(len(sw)), largest=float(sw.mag.max()), largest_rank_in_time=int(np.argmax(sw.mag.values)) + 1,
                         moment_total_over_largest=float((10 ** (1.5 * sw.mag)).sum() / 10 ** (1.5 * sw.mag.max())),
                         lon_first_half=float(sw.longitude.iloc[:len(sw) // 2].median()), lon_second_half=float(sw.longitude.iloc[len(sw) // 2:].median()))
    # F6107-type hindsight null: pre-M7 events within 10 km of the hypocentre whose cluster partners are all after the M7
    hh = []
    for name, c in runs.items():
        near = c[(np.hypot((c.Latitude - HYP[0]) * 111.2, (c.Longitude - HYP[1]) * K) <= 10) & (c.yr < T7) & (c.yr >= 2012)]
        g = c[c.lab >= 0].groupby('lab').yr
        only_post = set(l for l, s in g if (s < T7).sum() == 1 and (s >= T7).sum() >= 1)
        hh.append(dict(run=name, n_pre_events=int(len(near)), n_gaining_only_post_partners=int(near.lab.isin(only_post).sum()),
                       of_which_last_year=int(near[near.yr >= T7 - 1].lab.isin(only_post).sum()), n_last_year=int((near.yr >= T7 - 1).sum()),
                       of_which_last_week=int(near[near.yr >= T7 - 7 * D].lab.isin(only_post).sum()), n_last_week=int((near.yr >= T7 - 7 * D).sum())))
    S['E6_hindsight'] = hh
    json.dump(S, open(f'{OUT}/summary.json', 'w'), indent=1, default=lambda o_: o_.item() if hasattr(o_, 'item') else str(o_))
    print(json.dumps({k: v for k, v in S.items()}, default=str)[:3000], flush=True)


if __name__ == '__main__':
    main()
