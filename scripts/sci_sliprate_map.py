"""Repeater creep-rate map (option 1 of scratchpad plan_sliprate_map.md, revised after Fable plan review 2026-11-29).

Stages
  relink  : re-cluster the 2008-2026 pair table (data/sci/repeaters_2008_2026/pairs_cc.parquet) with looser rules, to test
            whether land families fall apart because waveforms decorrelate with time (repeat-timing v2: land in-family CC
            0.94 (< 1 d) -> 0.80 (1-5 yr)). Variants (base stations, SNR >= 5 both, same band, co-located sites once):
              fixed_90  votes >= 2 and >= 50 % of eligible, CC >= 0.90   (current catalog)
              fixed_85  same, CC >= 0.85
              any_85    votes >= 1, CC >= 0.85                           (loosest)
              mat_97    votes >= 2, no 50 % rule, CC >= 0.97             (closest to Materna et al. 2018: coherence > 0.97 at >= 2 stations)
            False-link check: pass fraction of each rule vs catalog 3-D separation of the pair (0-1, 1-2, 2-3, 3-5 km).
            Families of a few-hundred-metre patch should not link events 3-5 km apart (catalog errors onshore 0.5-0.7 km).
            Lifetimes of land families per variant.  -> relink_clusters.csv, relink_null.csv, relink_land.csv
  rates   : per family creep rate (mm/yr) above the region magnitude cut (data/sci/continuous_creep/creep_cuts_fixed_90_uniform.csv).
            Slip per event: 'nj' Nadeau & Johnson 1998 d[cm] = 10^(-2.36 + 0.17 log10 M0), Bakun 1984 log10 M0 = 1.2 M + 17
            (stated convention); 'crack' circular crack 3 MPa ('normal stress drop' case).
            Repeats < 1 d after the previous family event are dropped (later event); burst families (median interval
            < 30 d) are excluded.
            Window estimator  v = sum(slip of events in window) / T_obs  (T_obs = 2008.0 .. catalog end, minus masked time).
              'all'     : all time;  'between': events within 1 yr after any of the 8 quakes removed and that time removed from T_obs.
            Calibration (synthetic recovery test): a family with true rate v has recurrence Tr = dbar / v (dbar = mean slip
              of all its catalog magnitudes); renewal process, lognormal intervals, COV = observed (clipped 0.1-1, 0.5 if
              < 3 intervals), random phase, magnitudes resampled from all its catalog events, the same cut, mask and
              selection rule. A Neyman belt over a grid of v gives the 68 % interval of true v given the observed estimate;
              'floor' = v where P(selected) = 0.5.
            Per family (rate families: >= 3 events above the cut, span >= 2 yr): window estimate, belt interval, floor,
              span estimator (sum slip of events 2..n / (t_n - t_1), upper bound), cumulative-slip slope (n >= 5).
            Per zone (common-rate model): all non-burst families with >= 2 events above the cut; zone estimate
              V = sum slip / N_fam / T_obs; belt from simulating every family of the zone at a common v; median of
              rate-family belt centres shown next to it; family-bootstrap range of V.
            Zones: MFZ band 40.22-40.40 N:  MFZ_W (lon < -124.6); MFZ_E (-124.6 .. -124.0) by depth up 10-17.5 /
              low 17.5-25 / deep >= 25 / shallow < 10 km (poor depths); off_N (offshore, lat > 40.40, Gorda);
              land (coastline as scripts/sci_repeat_timing.py) split land_S (lat < 40.40) / land_N.
            Reference: Pacific-Gorda 47 mm/yr (DeMets et al. 2010, range 35-50); MORVEL 44 mm/yr (Materna's 65 %).
            -> rates_family_{fam}.csv, rates_zone_{fam}.csv
  materna : like-for-like reproduction of Materna, Taira & Burgmann 2018 (GRL 45, 699-707; papers/Materna_Taira_Burgmann_2018_GRL.txt):
            Oct 2008 - Jul 2017, sequences spanning > 1 yr inside that window, NO magnitude cut, NJ slip, rate per zone =
            sum of slip of all CREs / N_seq / T (Nadeau & McEvilly 2004). Zones: upper 10-17 km and lower 18-25 km on the
            40.3 N structure east of 124.6 W (to 124.0 W), and 'west of 124.6 W'. Their values: 23 +- 4, 29 +- 12, 27 +- 3 mm/yr;
            29/44 = 65 %. Also repeats-only slip, and a cumulative-slip history 2008-2026 per zone (their Fig. 2 extended).
            -> materna_compare.csv, materna_cumslip.csv
  fig     : figures/sliprate_map.png, figures/sliprate_materna.png
Env: SR_FAM (fixed_90), SR_NSIM (300).  No ambient-noise work here.
"""
import os, sys, json
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np, pandas as pd

R = '/home/seismic/LFE'; O = f'{R}/data/sci/sliprate'; os.makedirs(O, exist_ok=True)
REP = f'{R}/data/sci/repeaters_2008_2026'
FAMV = os.environ.get('SR_FAM', 'fixed_95'); NSIM = int(os.environ.get('SR_NSIM', '2000'))   # fixed_95 primary (fixed_90 chains patches; Fable review)
DAY = 1 / 365.25
COAST = np.array([(39.6, -123.79), (40.02, -124.07), (40.13, -124.20), (40.25, -124.35), (40.44, -124.41), (40.52, -124.39),
                  (40.64, -124.31), (40.77, -124.24), (41.06, -124.15), (41.29, -124.07)])   # as scripts/sci_repeat_timing.py
QT_S = ['2010-01-10 00:27:39', '2014-03-10 05:18:13', '2015-01-28 21:08:54', '2019-06-23 03:53:03', '2020-03-09 02:59:09',
        '2021-12-20 20:10:20', '2022-12-20 10:34:25', '2024-12-05 18:44:21']                  # as scripts/sci_creep.py
PLATE, PLATE_LO, PLATE_HI, MORVEL = 47.0, 35.0, 50.0, 44.0
KMC = 111.195 * np.cos(np.radians(40.3))


def dyr(t):
    t = pd.to_datetime(pd.Series(t)); return np.asarray(1970 + (t - pd.Timestamp('1970-01-01')) / pd.Timedelta(days=365.25))


QT = dyr(QT_S)


def onshore(lat, lon): return np.asarray(lon) > np.interp(lat, COAST[:, 0], COAST[:, 1])


def region(lon): return np.where(lon < -124.75, 'W', np.where(lon < -124.35, 'CapeOff', np.where(lon < -124.05, 'Petrolia', 'E')))


def zone(lat, lon, z):
    lat, lon, z = map(np.asarray, (lat, lon, z)); land = onshore(lat, lon); band = (lat >= 40.22) & (lat <= 40.40)
    out = np.full(len(lat), 'off_other', dtype=object)
    out[~land & (lat > 40.40)] = 'off_N'
    out[band & (lon < -124.6)] = 'MFZ_W'
    e = band & (lon >= -124.6) & (lon < -124.0)
    out[e & (z < 10)] = 'MFZ_E_shallow'; out[e & (z >= 10) & (z < 17.5)] = 'MFZ_E_up'
    out[e & (z >= 17.5) & (z < 25)] = 'MFZ_E_low'; out[e & (z >= 25)] = 'MFZ_E_deep'
    out[land & ~(e & (z >= 10))] = np.where(lat[land & ~(e & (z >= 10))] < 40.40, 'land_S', 'land_N')
    return out
# note: onshore families on the MFZ band east of 124.6 W at >= 10 km stay in MFZ_E_* (Materna's 'eastward continuation below land')


def slip_cm(M, kind):
    M = np.asarray(M, float); M0 = 10 ** (1.2 * M + 17.0)
    if kind == 'nj': return 10 ** (-2.36 + 0.17 * np.log10(M0))
    m0 = M0 * 1e-7; r = (7 * m0 / (16 * 3e6)) ** (1 / 3); return m0 / (3e10 * np.pi * r ** 2) * 100


def after_quake(t, L=1.0):
    t = np.asarray(t); return np.any((t[:, None] >= QT[None, :]) & (t[:, None] < QT[None, :] + L), axis=1) if len(t) else np.zeros(0, bool)


def catalog():
    C = pd.read_csv(f'{REP}/clusters.csv'); C['yr'] = dyr(C.Time); return C


# ------------------------------------------------------------------------------------------------------------- relink
def stage_relink():
    sys.path.insert(0, f'{R}/scripts'); os.environ.setdefault('REP2_OUT', REP)
    import sci_repeaters_2008_2026 as RP
    C = catalog(); D = pd.read_parquet(f'{REP}/pairs_cc.parquet')
    S = RP.stations(); base = list(S.station[S.stage.str.startswith('base')])
    la, lo, z = C.Latitude.values, C.Longitude.values, C.depth.values
    rules = {'fixed_95': (0.95, 2, 0.5), 'fixed_90': (0.90, 2, 0.5), 'fixed_85': (0.85, 2, 0.5), 'any_85': (0.85, 1, 0.0), 'mat_97': (0.97, 2, 0.0)}
    yr_ = C.yr.values; inwin = (yr_ >= MAT_T0) & (yr_ <= MAT_T1)
    RC = RP.catalog(); assert (RC.EventID.values == C.EventID.values).all(), 'pair indices must match clusters.csv rows'
    nulls, out = [], C[['EventID', 'Time', 'Latitude', 'Longitude', 'depth', 'Magnitude']].copy()
    for name, (thr, nmin, frac) in rules.items():
        g, _ = RP.votes(D, thr, base, 5.0, 0.0, True, 'cc')
        ok = (g.n_v >= nmin) & (g.n_v >= frac * g.n_el)
        i = g.index.get_level_values(0).values; j = g.index.get_level_values(1).values
        sep = np.sqrt(((la[i] - la[j]) * 111.195) ** 2 + ((lo[i] - lo[j]) * KMC) ** 2 + (z[i] - z[j]) ** 2)
        land = onshore(la[i], lo[i]) & onshore(la[j], lo[j])
        for reg, m in (('land', land), ('offshore', ~onshore(la[i], lo[i]) & ~onshore(la[j], lo[j]))):
            for a, b in ((0, 1), (1, 2), (2, 3), (3, 5), (5, 99)):
                s = m & (sep >= a) & (sep < b)
                nulls.append(dict(rule=name, reg=reg, sep=f'{a}-{b}', n_pairs=int(s.sum()), n_pass=int(ok.values[s].sum()),
                                  frac=float(ok.values[s].mean()) if s.sum() else np.nan))
        pr = list(zip(i[ok.values], j[ok.values]))
        out[name] = RP.components(len(C), pr) if pr else -1
        pw = [(a_, b_) for a_, b_ in pr if inwin[a_] and inwin[b_]]                  # links inside the Materna window only
        out[name + '_w17'] = RP.components(len(C), pw) if pw else -1
        if name == 'fixed_85':                                                          # link-separation cap 2 km horizontal
            hs = np.hypot((la[i] - la[j]) * 111.195, (lo[i] - lo[j]) * KMC)[ok.values]
            pc = [q for q, h in zip(pr, hs) if h <= 2.0]; out['fixed_85_cap2'] = RP.components(len(C), pc)
            print('fixed_85_cap2 links', len(pc), 'families', len(set(out['fixed_85_cap2'][out['fixed_85_cap2'] >= 0])), flush=True)
        print(name, 'links', len(pr), 'families', len(set(out[name][out[name] >= 0])), flush=True)
    N = pd.DataFrame(nulls); N.to_csv(f'{O}/relink_null.csv', index=False)
    print(N[N.reg == 'land'].pivot(index='rule', columns='sep', values='frac').round(4).to_string())
    print(N[N.reg == 'land'].pivot(index='rule', columns='sep', values='n_pass').to_string())
    out.to_csv(f'{O}/relink_clusters.csv', index=False)
    rows = []
    yr = dyr(out.Time)
    for name in list(rules) + ['fixed_85_cap2']:
        if name == 'fixed_95': continue
        F = pd.DataFrame({'fam': out[name], 'yr': yr, 'lat': out.Latitude, 'lon': out.Longitude, 'M': out.Magnitude})
        F = F[F.fam >= 0].groupby('fam').agg(n=('yr', 'size'), t0=('yr', 'min'), t1=('yr', 'max'), lat=('lat', 'median'), lon=('lon', 'median'))
        F['life'] = F.t1 - F.t0; L = F[onshore(F.lat.values, F.lon.values)]
        rows.append(dict(rule=name, land_fams=len(L), land_events=int(L.n.sum()), life_lt1d=int((L.life < DAY).sum()),
                         life_1d_30d=int(((L.life >= DAY) & (L.life < 30 * DAY)).sum()), life_30d_1y=int(((L.life >= 30 * DAY) & (L.life < 1)).sum()),
                         life_gt1y=int((L.life >= 1).sum()), life_gt5y=int((L.life >= 5).sum()), n_ge3_span2y=int(((L.n >= 3) & (L.life >= 2)).sum()),
                         max_fam_size=int(L.n.max()) if len(L) else 0))
    T = pd.DataFrame(rows); T.to_csv(f'{O}/relink_land.csv', index=False); print(T.to_string(index=False))


# ------------------------------------------------------------------------------------------------------------- rates
def load_cuts():
    K = pd.read_csv(f'{R}/data/sci/continuous_creep/creep_cuts_fixed_90_uniform.csv')
    return K.groupby('reg').cut.max().to_dict()       # uniform: one cut per region


def family_table(C, famcol, cuts):
    """events above the region cut of each family (region of the family median lon); quick repeats dropped."""
    A = C[C[famcol] >= 0].copy(); A['fam'] = A[famcol]
    med = A.groupby('fam')[['Latitude', 'Longitude', 'depth']].median()
    med['reg'] = region(med.Longitude.values); med['cut'] = med.reg.map(cuts)
    med['zone'] = zone(med.Latitude.values, med.Longitude.values, med.depth.values)
    A = A.sort_values(['fam', 'yr']); gap = A.groupby('fam').yr.diff()
    A['grp'] = (gap.isna() | (gap >= DAY)).cumsum()                                          # chains of < 1 d gaps
    A = A.loc[A.groupby('grp').Magnitude.idxmax()].sort_values(['fam', 'yr'])                   # keep the largest event of each chain
    nsub = A.fixed_95.where(A.fixed_95 >= 0).groupby(A.fam).nunique() if 'fixed_95' in A and famcol != 'fixed_95' else None   # fixed_95 sub-families
    mags = {f: g.Magnitude.values for f, g in A.groupby('fam')}
    A['cut'] = A.fam.map(med.cut); E = A[A.Magnitude >= A.cut - 1e-9].sort_values(['fam', 'yr']).copy()
    E['dt'] = E.groupby('fam').yr.diff(); E = E[~(E.dt < DAY)].copy()                     # drop quick (< 1 d) repeats
    E['dt'] = E.groupby('fam').yr.diff()
    n = E.groupby('fam').size(); E = E[E.fam.map(n) >= 2]
    F = E.groupby('fam').agg(n=('yr', 'size'), t0=('yr', 'min'), t1=('yr', 'max'), dt_med=('dt', 'median'),
                             cov=('dt', lambda v: v.std() / v.mean() if v.notna().sum() >= 3 else np.nan))   # COV from >= 3 intervals, else 0.5
    F = F.join(med); F['burst'] = F.dt_med < 30 * DAY
    F['Mrange'] = pd.Series({f: np.ptp(m) for f, m in mags.items()}).reindex(F.index)
    F['n_sub95'] = nsub.reindex(F.index) if nsub is not None else 1
    F['multi_patch'] = (F.Mrange > 1.0) | (F.n_sub95 > 1)
    F['slip_nocut_nj'] = pd.Series({f: slip_cm(m, 'nj').sum() * 10 for f, m in mags.items()}).reindex(F.index)   # mm, all magnitudes
    return F, E[E.fam.isin(F.index[~F.burst])], mags


_WML = {}
def window_mask_len(T0, T1, mask):
    if mask == 'all': return T1 - T0
    if (T0, T1) in _WML: return _WML[(T0, T1)]
    tt = np.arange(T0, T1, 1 / 3652.5); _WML[(T0, T1)] = float((~after_quake(tt)).mean() * (T1 - T0)); return _WML[(T0, T1)]


def sim_counts(Tr, cov, mags, cut, T0, T1, mask, rng, nsim, kind):
    """renewal sequences for nsim realisations at recurrence Tr -> per realisation: n events above the cut (all time), slip sum
    over the events of the estimator ('all' or 'between' = outside 1 yr after the quakes), span (all time). Selection is always
    on all-time events, as for the observed families."""
    s2 = np.log(1 + cov ** 2); mu = np.log(Tr) - s2 / 2
    burn = max(5 * Tr, 20.0); nmax = int((T1 - T0 + burn) / Tr * 2.5) + 10
    iv = rng.lognormal(mu, np.sqrt(s2), (nsim, nmax))
    t = (T0 - burn) - rng.uniform(0, 1, (nsim, 1)) * Tr + np.cumsum(iv, axis=1)
    m = rng.choice(mags, (nsim, nmax)); keep = (t >= T0) & (t <= T1) & (m >= cut - 1e-9)
    ke = keep & ~after_quake(t.ravel()).reshape(t.shape) if mask == 'between' else keep
    sl = np.where(ke, slip_cm(m, kind), 0.0)
    n = keep.sum(1); tt = np.where(keep, t, np.nan)
    with np.errstate(all='ignore'):
        span = np.nanmax(tt, 1) - np.nanmin(tt, 1)
    return n, sl.sum(1), np.nan_to_num(span)


VGRID = np.exp(np.linspace(np.log(0.3), np.log(300.0), 121))          # mm/yr


def belt_family(mags, cut, cov, T0, T1, mask, kind, rng, nmin=3, spanmin=2.0):
    """for each v on VGRID: P(selected), 16/50/84 % of the window estimate among selected realisations (mm/yr)."""
    Tobs = window_mask_len(T0, T1, mask); dbar = slip_cm(mags, kind).mean() * 10    # mm
    res = []
    for v in VGRID:
        n, ssum, span = sim_counts(dbar / v, cov, mags, cut, T0, T1, mask, rng, NSIM, kind)
        sel = (n >= nmin) & (span >= spanmin); res.append((sel.mean(), ssum[sel] * 10 / Tobs))
    return res, Tobs


def invert(belt, x, tol=1e-6):
    """Neyman belt from inclusive tail probabilities: v accepted if P(est <= x | v, sel) >= 0.16 and P(est >= x | v, sel) >= 0.16
    (>= 20 selected realisations). Centre: v where the mid-rank P(est < x) + 0.5 P(est = x) crosses 0.5.
    If x is consistent with the lowest testable v (floor plateau: 3-event families sit at ~3 x slip / T), report an upper
    limit only: vlo = 0, centre NaN, ulim True. Returns vc, vlo, vhi, floor, ulim."""
    p = np.array([b[0] for b in belt]); ok = np.array([len(b[1]) >= 20 for b in belt])
    ple = np.array([np.mean(b[1] <= x + tol) if o else np.nan for b, o in zip(belt, ok)])
    pge = np.array([np.mean(b[1] >= x - tol) if o else np.nan for b, o in zip(belt, ok)])
    mid = np.array([np.mean(b[1] < x - tol) + 0.5 * np.mean(np.abs(b[1] - x) <= tol) if o else np.nan for b, o in zip(belt, ok)])
    acc = ok & (ple >= 0.16) & (pge >= 0.16)
    floor = float(np.exp(np.interp(0.5, p, np.log(VGRID)))) if (p.max() >= 0.5 and p.min() < 0.5) else np.nan
    if not acc.any(): return np.nan, np.nan, np.nan, floor, False
    vlo, vhi = VGRID[acc].min(), VGRID[acc].max(); i0 = np.flatnonzero(ok)[0]
    if acc[i0]: return np.nan, 0.0, vhi, floor, True
    k = np.flatnonzero(ok[:-1] & ok[1:] & (mid[:-1] >= 0.5) & (mid[1:] < 0.5))
    vc = float(np.exp(np.interp(0.5, [mid[k[0] + 1], mid[k[0]]], np.log([VGRID[k[0] + 1], VGRID[k[0]]])))) if len(k) else np.nan
    return vc, vlo, vhi, floor, False


def stage_rates(famcol=FAMV, src='catalog'):
    C = pd.read_csv(f'{O}/relink_clusters.csv') if src == 'relink' else catalog()
    C['yr'] = dyr(C.Time); cuts = load_cuts(); T0, T1 = 2008.0, float(C.yr.max())
    F, E, mags = family_table(C, famcol, cuts)
    rng = np.random.default_rng(42); rows = []
    for f, r in F[~F.burst].iterrows():
        e = E[E.fam == f]; cov = float(np.clip(r['cov'], 0.1, 1.0)) if np.isfinite(r['cov']) else 0.5
        row = dict(fam=f, zone=r.zone, reg=r.reg, lat=r.Latitude, lon=r.Longitude, dep=r.depth, n=int(r.n), t0=r.t0, t1=r.t1,
                   span=r.t1 - r.t0, cov=cov, Mmed=float(np.median(mags[f])), rate_fam=bool(r.n >= 3 and r.t1 - r.t0 >= 2),
                   n_all=len(mags[f]), Mrange=r.Mrange, n_sub95=r.n_sub95, multi_patch=bool(r.multi_patch),
                   nocut_nj=r.slip_nocut_nj / (T1 - T0))
        for kind in ('nj', 'crack'):
            sl = slip_cm(e.Magnitude.values, kind) * 10
            row[f'span_{kind}'] = sl[1:].sum() / (r.t1 - r.t0) if r.t1 > r.t0 else np.nan
            if len(e) >= 5:
                row[f'slope_{kind}'] = np.polyfit(e.yr.values, np.cumsum(sl), 1)[0]
            for mask in ('all', 'between'):
                keep = ~after_quake(e.yr.values) if mask == 'between' else np.ones(len(e), bool)
                Tobs = window_mask_len(T0, T1, mask); x = sl[keep].sum() / Tobs
                row[f'win_{kind}_{mask}'] = x
                if row['rate_fam'] and (kind == 'nj' or mask == 'all'):
                    belt, _ = belt_family(mags[f], cuts[r.reg], cov, T0, T1, mask, kind, rng)
                    vc, vlo, vhi, fl, ul = invert(belt, x)
                    row.update({f'v_{kind}_{mask}': vc, f'vlo_{kind}_{mask}': vlo, f'vhi_{kind}_{mask}': vhi, f'floor_{kind}_{mask}': fl,
                                f'ulim_{kind}_{mask}': ul})
        rows.append(row)
    P = pd.DataFrame(rows); tag = famcol + ('_relink' if src == 'relink' else '')
    P.to_csv(f'{O}/rates_family_{tag}.csv', index=False)
    print(f'{famcol}: non-burst families with >= 2 events above cut {len(P)}, rate families {int(P.rate_fam.sum())}, burst excluded {int(F.burst.sum())}')
    print(pd.crosstab(P.zone, P.rate_fam).to_string())
    # ---- zone common-rate model
    zrows = []
    for zn, g in P.groupby('zone'):
        for kind, mask in (('nj', 'all'), ('nj', 'between'), ('crack', 'all')):
            Tobs = window_mask_len(T0, T1, mask); x = g[f'win_{kind}_{mask}'].values; V = x.mean()
            bt = np.array([rng.choice(x, len(x)).mean() for _ in range(1000)])
            res, npred = [], []
            for v in VGRID:
                tot = np.zeros(NSIM); nsel = np.zeros(NSIM)
                for _, r in g.iterrows():
                    mg = mags[r.fam]; dbar = slip_cm(mg, kind).mean() * 10
                    cv = float(np.clip(r['cov'], 0.1, 1.0)) if np.isfinite(r['cov']) else 0.5
                    n, ss, sp = sim_counts(dbar / v, cv, mg, cuts[r.reg], T0, T1, mask, rng, NSIM, kind)
                    s = n >= 2; tot += np.where(s, ss * 10 / Tobs, 0); nsel += s
                est = tot / np.maximum(nsel, 1); est = est[nsel > 0]
                res.append(np.median(est) if len(est) >= 20 else np.nan); npred.append(nsel.mean())
            res = np.array(res); npred = np.array(npred); ok = np.isfinite(res)

            def centre(X):                  # common-rate v whose median zone estimate equals X (monotone part, log-interp)
                o = ok & (np.maximum.accumulate(np.where(ok, res, -np.inf)) == res)
                if o.sum() < 2 or not (res[o].min() <= X <= res[o].max()): return np.nan
                return float(np.exp(np.interp(np.log(X), np.log(res[o]), np.log(VGRID[o]))))
            vc = centre(V) if V > 0 else np.nan
            vb = np.array([centre(b) if b > 0 else np.nan for b in bt[:300]])     # family bootstrap mapped through the model
            vlo, vhi = (np.nanpercentile(vb, [2.5, 97.5]) if np.isfinite(vb).sum() >= 100 else (np.nan, np.nan))
            rf = g[g.rate_fam]; vk = f'v_{kind}_{mask}'; nok = int(rf[vk].notna().sum()) if vk in rf else 0
            nc = g.nocut_nj.values if kind == 'nj' and mask == 'all' else np.full(len(g), np.nan)
            ncb = np.array([rng.choice(nc, len(nc)).mean() for _ in range(1000)])
            zrows.append(dict(zone=zn, kind=kind, mask=mask, n_fam=len(g), n_ratefam=len(rf), n_ratefam_centre=nok, n_multi_patch=int(g.multi_patch.sum()),
                              V_raw=V, V_boot_lo=np.percentile(bt, 2.5), V_boot_hi=np.percentile(bt, 97.5),
                              V_nocut=np.nanmean(nc), V_nocut_lo=np.nanpercentile(ncb, 2.5), V_nocut_hi=np.nanpercentile(ncb, 97.5),
                              v_zone=vc, v_zone_lo=vlo, v_zone_hi=vhi,
                              n_sel_pred=float(np.interp(np.log(vc), np.log(VGRID), npred)) if np.isfinite(vc) else np.nan,
                              ratefam_median=float(rf[vk].median()) if nok >= 3 else np.nan,
                              frac_plate=vc / PLATE, frac_lo=vlo / PLATE_HI, frac_hi=vhi / PLATE_LO))
    Z = pd.DataFrame(zrows); Z.to_csv(f'{O}/rates_zone_{tag}.csv', index=False)
    pd.set_option('display.width', 250); print(Z.round(2).to_string(index=False))
    show = ['zone', 'n', 'n_all', 'span', 'Mmed', 'multi_patch', 'win_nj_all', 'v_nj_all', 'vlo_nj_all', 'vhi_nj_all', 'ulim_nj_all', 'floor_nj_all', 'span_nj', 'nocut_nj', 'v_crack_all']
    print(P[P.rate_fam][show].sort_values(['zone', 'v_nj_all']).round(2).to_string(index=False))


# ------------------------------------------------------------------------------------------------------------- materna
MAT_T0, MAT_T1 = dyr(['2008-10-01'])[0], dyr(['2017-07-31'])[0]
MAT_REF = {'upper 10-17 km': (23, 4, 17), 'lower 18-25 km': (29, 12, 38), 'west of 124.6W': (27, 3, np.nan)}


def mat_zone(lat, lon, z):
    band = (lat >= 40.22) & (lat <= 40.40)
    e = band & (lon >= -124.6) & (lon < -124.0)
    return np.select([e & (z >= 10) & (z < 17.5), e & (z >= 17.5) & (z < 25), band & (lon < -124.6)],
                     ['upper 10-17 km', 'lower 18-25 km', 'west of 124.6W'], 'other')


def stage_materna():
    C = pd.read_csv(f'{O}/relink_clusters.csv'); C['yr'] = dyr(C.Time)
    rows, cum = [], []
    for famcol in ('fixed_95', 'fixed_95_w17', 'mat_97', 'mat_97_w17', 'fixed_90', 'fixed_90_w17'):
        W = C[(C[famcol] >= 0) & (C.yr >= MAT_T0) & (C.yr <= MAT_T1)].copy(); W['fam'] = W[famcol]
        G = W.groupby('fam').agg(n=('yr', 'size'), t0=('yr', 'min'), t1=('yr', 'max'), lat=('Latitude', 'median'),
                                 lon=('Longitude', 'median'), z=('depth', 'median'))
        G = G[(G.n >= 2) & (G.t1 - G.t0 > 1.0)]; G['mz'] = mat_zone(G.lat.values, G.lon.values, G.z.values)
        W = W[W.fam.isin(G.index)].sort_values(['fam', 'yr']); W['mz'] = W.fam.map(G.mz)
        W['s'] = slip_cm(W.Magnitude.values, 'nj') * 10; W['first'] = ~W.fam.duplicated()
        T = MAT_T1 - MAT_T0
        for mz, ref in MAT_REF.items():
            g = W[W.mz == mz]; nseq = g.fam.nunique()
            v_all = g.s.sum() / max(nseq, 1) / T; v_rep = g.s[~g['first']].sum() / max(nseq, 1) / T
            per = g.groupby('fam').s.sum() / T; bt = [per.sample(len(per), replace=True).mean() for _ in range(1000)] if len(per) else [np.nan]
            rows.append(dict(catalog=famcol, zone=mz, n_seq=nseq, n_ev=len(g), Mmed=g.Magnitude.median(), v_all=v_all, v_repeats=v_rep,
                             boot_lo=np.nanpercentile(bt, 2.5), boot_hi=np.nanpercentile(bt, 97.5), materna=ref[0], materna_err=ref[1],
                             materna_nseq=ref[2], frac_morvel=v_all / MORVEL))
        # cumulative slip history 2008-2026 per zone (families spanning > 1 yr over the whole catalog)
        if famcol.endswith('_w17'): continue                                          # history only for full-catalog linking
        A = C[C[famcol] >= 0].copy(); A['fam'] = A[famcol]
        H = A.groupby('fam').agg(t0=('yr', 'min'), t1=('yr', 'max'), lat=('Latitude', 'median'), lon=('Longitude', 'median'), z=('depth', 'median'))
        H = H[H.t1 - H.t0 > 1.0]; H['mz'] = mat_zone(H.lat.values, H.lon.values, H.z.values)
        A = A[A.fam.isin(H.index)].sort_values('yr'); A['mz'] = A.fam.map(H.mz); A['s'] = slip_cm(A.Magnitude.values, 'nj') * 10
        for mz in MAT_REF:
            g = A[A.mz == mz]; ns = max(g.fam.nunique(), 1)
            cum.append(pd.DataFrame({'catalog': famcol, 'zone': mz, 'yr': g.yr.values, 'cum_mm_per_seq': np.cumsum(g.s.values) / ns, 'n_seq': ns}))
    M = pd.DataFrame(rows); M.to_csv(f'{O}/materna_compare.csv', index=False)
    pd.concat(cum).to_csv(f'{O}/materna_cumslip.csv', index=False)
    print(M.round(2).to_string(index=False))


# ------------------------------------------------------------------------------------------------------------- figures
def stage_fig():
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    P = pd.read_csv(f'{O}/rates_family_{FAMV}.csv'); Z = pd.read_csv(f'{O}/rates_zone_{FAMV}.csv')
    Q = pd.read_csv(f'{R}/data/faults/qf_Qfaults_US_Database_mtj.csv') if os.path.exists(f'{R}/data/faults/qf_Qfaults_US_Database_mtj.csv') else None
    fig, ax = plt.subplots(2, 2, figsize=(14, 10))
    a = ax[0, 0]
    if Q is not None:
        for _, q in Q.groupby(['fid', 'part']): a.plot(q.lon, q.lat, color='0.7', lw=0.5)
    a.plot(COAST[:, 1], COAST[:, 0], 'k-', lw=0.8)
    rf = P[P.rate_fam & P.v_nj_all.notna()]; ul = P[P.rate_fam & P.v_nj_all.isna() & P.vhi_nj_all.notna()]; nr = P[~P.rate_fam]
    a.scatter(nr.lon, nr.lat, s=8, c='0.6', label='2-event / short families (not rates)')
    a.scatter(ul.lon, ul.lat, s=40, marker='v', facecolor='none', edgecolor='k', label='rate family, upper limit only (at floor)')
    sc = a.scatter(rf.lon, rf.lat, c=np.log10(rf.v_nj_all.clip(1, 100)), s=20 + 6 * rf.n, cmap='viridis', vmin=0, vmax=2, edgecolor='k', lw=0.4)
    cb = plt.colorbar(sc, ax=a); cb.set_ticks([0, 1, np.log10(47), 2]); cb.set_ticklabels(['1', '10', '47 (plate)', '100']); cb.set_label('creep rate mm/yr (NJ, calibrated)')
    a.axhspan(40.22, 40.40, xmin=0, xmax=1, color='C1', alpha=0.08); a.set_xlim(-125.25, -123.2); a.set_ylim(39.8, 40.85)
    a.set_title('(a) repeater families: rate families coloured (size = n events)'); a.legend(loc='lower left', fontsize=8)
    a = ax[0, 1]
    for k_, (z_, g) in enumerate(rf.groupby('zone')):
        lo_ = (g.v_nj_all - g.vlo_nj_all).clip(lower=0).fillna(0); hi_ = (g.vhi_nj_all - g.v_nj_all).clip(lower=0).fillna(0)
        a.errorbar(-g.lon, g.v_nj_all, yerr=[lo_, hi_], fmt='o', ms=4, label=z_, alpha=0.8, color=f'C{k_}')
    a.scatter(-ul.lon, ul.vhi_nj_all, marker='v', facecolor='none', edgecolor='k', label='upper limit (84 %)')
    a.axhline(PLATE, color='k'); a.axhspan(PLATE_LO, PLATE_HI, color='k', alpha=0.08); a.axhline(29, color='r', ls='--', label='Materna 2018 lower 29')
    a.axhline(23, color='m', ls='--', label='Materna 2018 upper 23')
    a.set_yscale('log'); a.set_xlabel('longitude W'); a.set_ylabel('mm/yr'); a.invert_xaxis(); a.legend(fontsize=7); a.set_title('(b) along strike, 68 % belt; black = Pacific-Gorda 47 (35-50)')
    a = ax[1, 0]
    a.scatter(-ul.lon, ul.dep, s=40, marker='v', facecolor='none', edgecolor='k')
    s = a.scatter(-rf.lon, rf.dep, c=np.log10(rf.v_nj_all.clip(1, 100)), s=20 + 6 * rf.n, cmap='viridis', vmin=0, vmax=2, edgecolor='k', lw=0.4)
    a.scatter(-nr.lon, nr.dep, s=6, c='0.6'); a.invert_yaxis(); a.invert_xaxis(); a.set_xlabel('longitude W'); a.set_ylabel('depth km')
    a.axhline(17.5, color='C1', ls=':'); a.axhline(10, color='C1', ls=':'); a.axhline(25, color='C1', ls=':'); a.set_title('(c) depth section')
    a = ax[1, 1]
    z1 = Z[(Z.kind == 'nj') & (Z['mask'] == 'all') & (Z.n_fam >= 3)].sort_values('zone').reset_index(drop=True)
    y = np.arange(len(z1)); solid = (z1.n_ratefam >= 3).values
    xe = [(z1.v_zone - z1.v_zone_lo).clip(lower=0).fillna(0), (z1.v_zone_hi - z1.v_zone).clip(lower=0).fillna(0)]
    a.errorbar(z1.v_zone[solid], y[solid], xerr=[xe[0][solid], xe[1][solid]], fmt='o', color='C0', label='zone common-rate, above cut (>= 3 rate families)')
    a.errorbar(z1.v_zone[~solid], y[~solid], xerr=[xe[0][~solid], xe[1][~solid]], fmt='o', mfc='none', color='C0', label='zone with < 3 rate families')
    a.errorbar(z1.V_nocut, y + 0.2, xerr=[(z1.V_nocut - z1.V_nocut_lo).fillna(0), (z1.V_nocut_hi - z1.V_nocut).fillna(0)], fmt='s', ms=4, color='C2', label='no cut, sum slip / N / T')
    zc = Z[(Z.kind == 'crack') & (Z['mask'] == 'all')].set_index('zone').reindex(z1.zone)
    a.plot(zc.v_zone.values, y, 'x', color='C3', label='crack 3 MPa')
    a.set_yticks(y); a.set_yticklabels([f'{zn} ({n}/{m})' for zn, n, m in zip(z1.zone, z1.n_fam, z1.n_ratefam)]); a.set_xscale('log')
    a.axvline(PLATE, color='k'); a.axvspan(PLATE_LO, PLATE_HI, color='k', alpha=0.08); a.legend(fontsize=8); a.set_xlabel('mm/yr')
    a.set_title('(d) zone creep rate (families / rate families); bars = family bootstrap 95 %')
    plt.tight_layout(); plt.savefig(f'{R}/figures/sliprate_map.png', dpi=130); plt.close()
    # Materna comparison
    M = pd.read_csv(f'{O}/materna_compare.csv'); H = pd.read_csv(f'{O}/materna_cumslip.csv')
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    for k, mz in enumerate(MAT_REF):
        a = ax[k]
        for cat, g in H[H.zone == mz].groupby('catalog'):
            a.step(g.yr, g.cum_mm_per_seq, where='post', label=f'{cat} ({int(g.n_seq.iloc[0])} seq)')
        t = np.array([2008.75, 2026.9]); a.plot(t, (t - 2008.75) * MAT_REF[mz][0], 'k--', lw=0.8, label=f'Materna {MAT_REF[mz][0]} mm/yr')
        for q in QT: a.axvline(q, color='r', lw=0.5, alpha=0.6)
        a.axvspan(MAT_T0, MAT_T1, color='y', alpha=0.08); a.set_title(mz); a.set_xlabel('year'); a.set_ylabel('cumulative slip per sequence, mm (NJ)'); a.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(f'{R}/figures/sliprate_materna.png', dpi=130); plt.close()
    print('figures written')


if __name__ == '__main__':
    st = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if st in ('relink', 'all'): stage_relink()
    if st in ('rates', 'all'):
        stage_rates(FAMV)
        if FAMV != 'fixed_90': stage_rates('fixed_90')   # sensitivity
    if st in ('rates_relink', 'all'):
        for fc in ('fixed_85', 'fixed_85_cap2'): stage_rates(fc, 'relink')     # any_85 dropped (chaining; Fable review)
    if st in ('materna', 'all'): stage_materna()
    if st in ('fig', 'all'): stage_fig()
