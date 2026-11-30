"""Space-time slip history of the Mendocino Triple Junction, 2008-01 .. 2026-11 (product for the user's time-lapse comparison).
Plan: scratchpad plan_slip_history.md (Fable plan review 2026-11-29 GO-with-changes, all 12 changes implemented; user: 2008-2026).
Repeaters, catalog seismicity, finite-fault coseismic slip, LFE rates. No ambient-noise work.

UNITS (each event/family in exactly one; family = median location of all its events; priority order):
  onshore (coastline as scripts/sci_repeat_timing.py):
    MFZ_E_{upper,lower,deep}  if 40.22 <= lat <= 40.40, lon >= -124.6 and depth >= 10 km (MFZ onshore continuation, Materna 2018);
    Land_E (lon >= -123.9), Land_N (lat >= 40.45), Petrolia_TJ_land (rest).
  offshore: North_2014 (lat >= 40.8), Far_west (lon < -125.5), MFZ_M7 (-125.5 <= lon < -124.75); east of 124.75 W:
    MFZ_E_{shallow <10, upper 10-17.5, lower 17.5-25, deep >=25 km} for 40.22 <= lat <= 40.40, Gorda_offshore (lat > 40.40),
    Offshore_S (lat < 40.22). Depth is not used west of 124.75 W (14-23 % fixed depths).
  LFE_interface: the 27 Shelly LFE families (by data type; they sit inside Land_E's area at 22-30 km).
  Gorda_offshore, MFZ_E_deep and North_2014 hold intraslab mainshocks: VOLUMES, not single faults. 'no_constraint' units (< 3 rate
  families: families with >= 3 events above the cut spanning >= 2 yr) are flagged.
  Grid product: 0.1 x 0.1 deg cells; depth bins 0-10, 10-17.5, 17.5-25, >=25 km east of 124.75 W, one depth bin west of it.
MAGNITUDES: one source for everything = USGS ComCat preferred magnitude (data/faults/cat_ext, all networks, 2008+); repeater events
  matched by NCEDC EventID ('nc' + id); unmatched events keep the NCEDC magnitude (flag mag_src). Conventions differ on purpose:
  repeater slip uses Nadeau & Johnson (1998) d[cm] = 10^(-2.36 + 0.17 log10 M0) with Bakun (1984) log10 M0[dyn cm] = 1.2 M + 17
  (and a 3 MPa crack, ~x10 lower); catalog moment uses Hanks & Kanamori M0[N m] = 10^(1.5 M + 9.1) treating M as Mw (Md/ML offsets
  not corrected; Bakun and HK differ by ~x2 at M2). The 2021-12-20 pair (ML 5.65 offshore at 124.63 W + Mw 6.2 at 124.30 W, 11 s
  apart) is kept as two events; ML 5.65 under-states its moment.
REPEATER FAMILIES (primary 95 level): old-box fixed_95 (data/sci/repeaters_2008_2026/clusters.csv) + west_95 components
  (data/sci/repeaters_west/clusters.csv) that contain at least one event outside the old box (lon < -125.2 or lat > 40.8), merged by
  shared EventIDs (union-find). Families wholly inside the old box come from the old run only (the west run is more sensitive in the
  124.9-125.2 W overlap strip). Sensitivity 90 level: fixed_90 + west_90, same rule.
  Per family: chains of < 1 d intervals keep their largest event; repeat = 2nd+ event. Versions: 'allM' (all magnitudes; most data, but
  detection of small events changes with the network), 'mc' (events >= the unit's completeness Mc = cut - 0.2) and 'cut' (events >=
  max-curvature Mc + 0.2 from pre-M7 data, larger of 2008-2018 and 2019-M7; most robust in time but sparse: 127 of 759 repeats).
  completeness_yearly.csv gives the yearly max-curvature Mc per unit as a detection covariate. Variants: 'all' families, 'ge3' (>= 3 events in the version), 'no_lt30d' (repeats < 30 d after the previous event
  dropped). Flags: burst (median interval < 30 d), born_after_quake (first event within 1 yr after an M >= 5.5 within its affecting radius max(100 km, 3 Wells & Coppersmith rupture lengths)).
UNIT-MONTH REPEATER QUANTITIES: n_repeats; slip_nj_cm, slip_crack_cm (sums); n_fam (time-fixed: families of the variant in the unit);
  cum_slip_per_fam_mm (cumulative NJ slip / n_fam, from 2008) with a family-bootstrap 95 % band (500); at-risk family-years (family
  >= 1 yr after its first event in the version), mature repeats, rate per 100 at-risk family-years with exact Poisson 95 % interval;
  slip_quantum_mm = median repeat slip / n_fam (the step one repeat makes); eligible stations = median number of base stations with
  SNR >= 5 for events of that unit-month with M in [cut, cut + 0.5] (from snr.npz of each run).
  Validity: 'ramp' (before 2012: left-censoring, a repeat needs an earlier partner), 'post_quake_30d' (within 30 d after an M >= 5.5
  within max(100 km, 3 W&C rupture lengths) of the unit centroid), 'no_constraint' unit. Zero repeats in a month means 'no detected repeat', not 'no slip':
  compare with slip_quantum_mm and the rate interval.
SEISMIC MOMENT: ComCat, unit-month sum of M0 for M < 5.5 ('m0_background') and for M >= 5.5 ('m0_mainshock'); M >= 5.5 events with
  a USGS finite-fault model (2022 M6.4 nc73821036, 2024 M7.0 nc75095651; data/faults/ffm/*.fsp) are distributed over units by subfault
  location; others are assigned to their hypocentre unit (flag 'hypocentre'). No equivalent-slip conversion (moment only). Counts of
  events >= unit cut.
COSEISMIC: per finite-fault quake x unit: subfault moment (scaled to the catalog moment), fraction of the model moment, mean, slip-weighted
  mean and max subfault slip. seismic_monthly.n_events counts all M < 5.5 events (absent unit-months = zero).
LFE: data/merged/LFEcat_MTJ_merged_v1v2.csv, source != 'v1_only' (v1 exists only 2018-2024), 2009-01 .. 2026-06 (catalog ends
  2026-06-30; later months NaN). Per family monthly counts and the rate normalised by the family's median monthly count over
  between-quake months 2012-2024.11; network monthly median nchan_v2 and thresh_v2 (detection changes: channels 40 -> 61-64, threshold
  4.2 -> 5.4; a normalisation does not remove this). Quakes affecting the LFE array: within 100 km of the LFE centroid or M >= 6.5 at any
  distance; months containing the first 10 d after one are flagged; between-quake = not within 1 yr after one.
  LFE rates are a RELATIVE deep-slip-rate proxy only.
RESPONSE MATRIX (quake x unit): coseismic moment in the unit; seismic moment 0-30 d and 30-365 d (the quake itself excluded); repeater
  mature counts in 0-30 d and 30-365 d vs the unit's between-quake baseline (2012..end, mature, cut version, exposure-based; conditional
  binomial; ratio with 95 % interval); repeat slip per family in the windows; LFE ratio 0-10 d, 10-30 d, 30-365 d (LFE unit).
  Between-quake = outside 1 yr after any M >= 5.5 within its affecting radius of the unit centroid (exact event times); the quake's own
  year is never in its baseline. LFE response uses exact event times and also a 365-d pre-quake baseline.
EPOCHS: 2012.0 to the exact origin times of the 2014 M6.8, 2019 M5.6, 2024 M7.0, to the end: per unit mature rate per 100 at-risk family-years and cut-version
  slip per family per yr.
SELF-CHECKS (assert): NJ(M2) = 8.67 cm; HK(M6) = 1.26e18 N m; unique EventIDs; every event/family in one unit; unit sums = totals;
  finite-fault subfault moment vs catalog Mw within 0.2; Materna reproduction (old fixed_95, NCEDC magnitudes, Oct 2008-Jul 2017):
  25.9/37.3/29.1 mm/yr within 0.5; LFE per-family totals = filtered catalog.
Outputs data/sci/slip_history/: units.csv, events.csv, families.csv, unit_monthly.csv, cell_monthly.parquet, seismic_monthly.csv,
  coseismic.csv, lfe_family_monthly.csv, lfe_network_monthly.csv, response_matrix.csv, epochs.csv, checks.json, README.md;
  figures/slip_history_{spacetime,units,response,epochs,lfe}.png.  Env SH_LEVEL = 95 (primary) | 90.
"""
import os, sys, glob, json
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np, pandas as pd
from scipy.stats import binom, chi2

R = '/home/seismic/LFE'; O = f'{R}/data/sci/slip_history'; os.makedirs(O, exist_ok=True)
LEVEL = os.environ.get('SH_LEVEL', '95'); SFX = '' if LEVEL == '95' else '_90'
DAY = 1 / 365.25; T0 = 2008.0; RAMP_END = 2012.0; A_MATURE = 1.0
COAST = np.array([(39.6, -123.79), (40.02, -124.07), (40.13, -124.20), (40.25, -124.35), (40.44, -124.41), (40.52, -124.39),
                  (40.64, -124.31), (40.77, -124.24), (41.06, -124.15), (41.29, -124.07)])
UNITS = ['Far_west', 'MFZ_M7', 'North_2014', 'Gorda_offshore', 'MFZ_E_shallow', 'MFZ_E_upper', 'MFZ_E_lower', 'MFZ_E_deep',
         'Offshore_S', 'Petrolia_TJ_land', 'Land_N', 'Land_E', 'LFE_interface']
UNIT_NOTE = {'Gorda_offshore': 'volume (2010 M6.5 hypocentre; 9 % of the 2022 M6.4 finite-fault moment)',
             'Land_N': 'includes 91 % of the 2022 M6.4 finite-fault moment (onshore subfaults 2-38 km)', 'MFZ_E_deep': 'volume (2021 Mw6.2 at 27 km)',
             'North_2014': 'volume (2014 M6.8)', 'LFE_interface': 'LFE families, deep plate interface 22-30 km (relative rate only)'}
EPOCH_QUAKES = ['nc72182046', 'nc73201181', 'nc75095651']        # epoch boundaries = exact times of 2014 M6.8, 2019 M5.6, 2024 M7.0
MU = 3e10


def dyr(t):
    t = pd.to_datetime(pd.Series(t), utc=True).dt.tz_localize(None)
    return np.asarray(1970 + (t - pd.Timestamp('1970-01-01')) / pd.Timedelta(days=365.25))


def onshore(lat, lon): return np.asarray(lon) > np.interp(lat, COAST[:, 0], COAST[:, 1])


def unit_of(lat, lon, z):
    lat, lon, z = (np.asarray(x, float) for x in (lat, lon, z)); on = onshore(lat, lon)
    band = (lat >= 40.22) & (lat <= 40.40)
    zc = np.where(z < 10, 'shallow', np.where(z < 17.5, 'upper', np.where(z < 25, 'lower', 'deep')))
    out = np.full(len(lat), '', dtype=object)
    # onshore
    mfz_on = on & band & (lon >= -124.6) & (z >= 10)
    out[mfz_on] = np.array(['MFZ_E_' + c for c in zc])[mfz_on]
    r = on & (out == '')
    out[r & (lon >= -123.9)] = 'Land_E'; r = on & (out == '')
    out[r & (lat >= 40.45)] = 'Land_N'; r = on & (out == '')
    out[r] = 'Petrolia_TJ_land'
    # offshore
    off = ~on
    out[off & (lat >= 40.8)] = 'North_2014'; r = off & (out == '')
    out[r & (lon < -125.5)] = 'Far_west'; r = off & (out == '')
    out[r & (lon < -124.75)] = 'MFZ_M7'; r = off & (out == '')
    out[r & band] = np.array(['MFZ_E_' + c for c in zc])[r & band]; r = off & (out == '')
    out[r & (lat > 40.40)] = 'Gorda_offshore'; r = off & (out == '')
    out[r] = 'Offshore_S'
    assert (out != '').all()
    return out


def cell_of(lat, lon, z):
    lat, lon, z = (np.asarray(x, float) for x in (lat, lon, z))
    la = np.floor(lat * 10) / 10; lo = np.floor(lon * 10) / 10
    zb = np.where(lon < -124.75, 'all', np.where(z < 10, '0-10', np.where(z < 17.5, '10-17.5', np.where(z < 25, '17.5-25', '25+'))))
    return [f'{a:.1f}_{b:.1f}_{c}' for a, b, c in zip(la, lo, zb)]


def slip_nj_cm(M): return 10 ** (-2.36 + 0.17 * (1.2 * np.asarray(M, float) + 17.0))


def slip_crack_cm(M):
    m0 = 10 ** (1.2 * np.asarray(M, float) + 17.0) * 1e-7; r = (7 * m0 / (16 * 3e6)) ** (1 / 3); return m0 / (MU * np.pi * r ** 2) * 100


def m0_hk(M): return 10 ** (1.5 * np.asarray(M, float) + 9.1)


def wc_length_km(M): return 10 ** (-2.44 + 0.59 * np.asarray(M, float))      # Wells & Coppersmith (1994) subsurface rupture length


def radius_km(M): return np.maximum(100.0, 3 * wc_length_km(M))                # 'affecting' radius: max(100 km, 3 rupture lengths)


def km(la1, lo1, la2, lo2): return 111.2 * np.hypot(np.asarray(la1) - la2, (np.asarray(lo1) - lo2) * np.cos(np.radians(40.4)))


def mc_maxcurv(m): return float(pd.Series(np.round(m, 1)).value_counts().idxmax())


def poisson_ci(n, x):
    """exact 95 % interval of a rate n / x."""
    lo = chi2.ppf(0.025, 2 * n) / 2 / x if n > 0 else 0.0; hi = chi2.ppf(0.975, 2 * n + 2) / 2 / x; return lo, hi


CHECKS = {}


def check(name, ok, info=''):
    CHECKS[name] = dict(ok=bool(ok), info=str(info)); print(('PASS ' if ok else 'FAIL ') + name + ' ' + str(info), flush=True)
    if not ok: raise AssertionError(name)


# ================================================================ inputs
def ncedc_table():
    nt = pd.concat([pd.read_csv(f'{R}/data/sci/{d}/ncedc_events.txt', sep='|') for d in ('repeaters_2008_2026', 'repeaters_west')])
    nt.columns = [c.strip().lstrip('#') for c in nt.columns]; nt['MagType'] = nt.MagType.astype(str).str.strip()
    return nt.drop_duplicates('EventID').set_index('EventID')


def load_comcat():
    C = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{R}/data/faults/cat_ext/comcat_*.csv'))], ignore_index=True)
    C = C.drop_duplicates('id'); C['yr'] = dyr(C.time); C = C[C.yr >= T0].copy()
    # ComCat magnitudes with status 'automatic' (mostly the first weeks after the M7.0) are ~0.7 low: use the reviewed NCEDC magnitude
    # where NCEDC has the event with a non-placeholder MagType (NCEDC vs reviewed ComCat differ by 0.04 on average)
    nt = ncedc_table(); eid = C.id.str.extract(r'^nc(\d+)$')[0].astype(float)
    nm = eid.map(nt.Magnitude); ntp = eid.map(nt.MagType).fillna('')
    rep = (C.status == 'automatic') & nm.notna() & (ntp.str.lower() != 'mh')
    C['mag_comcat'] = C.mag; C['mag_replaced_ncedc'] = rep; C.loc[rep, 'mag'] = nm[rep]
    print(f'ComCat automatic magnitudes replaced by NCEDC: {int(rep.sum())} of {int((C.status == "automatic").sum())} automatic', flush=True)
    C['depth'] = C.depth.astype(float); C['unit'] = unit_of(C.latitude, C.longitude, C.depth)
    C['cell'] = cell_of(C.latitude, C.longitude, C.depth); C['m0'] = m0_hk(C.mag)
    return C.reset_index(drop=True)


def merge_families(C):
    old = pd.read_csv(f'{R}/data/sci/repeaters_2008_2026/clusters.csv'); west = pd.read_csv(f'{R}/data/sci/repeaters_west/clusters.csv')
    oc, wc = ('fixed_95', 'west_95') if LEVEL == '95' else ('fixed_90', 'west_90')
    ev = pd.concat([old[['EventID', 'Time', 'Latitude', 'Longitude', 'depth', 'Magnitude']].assign(src='old'),
                    west[['EventID', 'Time', 'Latitude', 'Longitude', 'depth', 'Magnitude']].assign(src='west')]).drop_duplicates('EventID').reset_index(drop=True)
    pos = {e: k for k, e in enumerate(ev.EventID)}; par = np.arange(len(ev))

    def find(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for _, g in old[old[oc] >= 0].groupby(oc):
        ks = [pos[e] for e in g.EventID]
        for k in ks[1:]: par[find(k)] = find(ks[0])
    nw = 0
    for _, g in west[west[wc] >= 0].groupby(wc):
        outside = ((g.Longitude < -125.2) | (g.Latitude > 40.8)).any()
        if not outside: continue                                            # old-box-only components come from the old run
        nw += 1; ks = [pos[e] for e in g.EventID]
        for k in ks[1:]: par[find(k)] = find(ks[0])
    root = np.array([find(k) for k in range(len(ev))]); sz = np.bincount(root, minlength=len(ev))
    ev['fam'] = np.where(sz[root] >= 2, root, -1)
    check('unique EventIDs in merged catalog', ev.EventID.is_unique, f'{len(ev)} events, {nw} west components used')
    # magnitudes from ComCat: (1) 'nc' + EventID; (2) fallback: any ComCat event within 16 s and 50 km (other networks, e.g. us/uw)
    mt = ncedc_table().MagType
    ev['magtype_ncedc'] = ev.EventID.map(mt); ev['yr'] = dyr(ev.Time)
    Ci = C.set_index('id'); key = 'nc' + ev.EventID.astype(str)
    ev['comcat_id'] = np.where(key.isin(Ci.index), key, None)
    um = ev.comcat_id.isna().values; ct = C.yr.values; order = np.argsort(ct); cts = ct[order]
    for k in np.flatnonzero(um):
        t = ev.yr.values[k]; i0, i1 = np.searchsorted(cts, [t - 16 / 86400 / 365.25, t + 16 / 86400 / 365.25])
        cand = order[i0:i1]
        if len(cand):
            d = km(C.latitude.values[cand], C.longitude.values[cand], ev.Latitude.values[k], ev.Longitude.values[k])
            j = cand[np.argmin(np.abs(ct[cand] - t) + d / 1e4)]
            if km(C.latitude.values[j], C.longitude.values[j], ev.Latitude.values[k], ev.Longitude.values[k]) <= 50: ev.loc[k, 'comcat_id'] = C.id.values[j]
    ev['mag_ncedc'] = ev.Magnitude; ev['Magnitude'] = ev.comcat_id.map(Ci.mag).astype(float)
    ev['comcat_status'] = ev.comcat_id.map(Ci.status); ev['comcat_magtype'] = ev.comcat_id.map(Ci.magType)
    ev['mag_src'] = np.where(ev.Magnitude.notna(), 'comcat', 'ncedc'); ev['Magnitude'] = ev.Magnitude.fillna(ev.mag_ncedc)
    auto = (ev.comcat_status == 'automatic') & ev.mag_ncedc.notna() & (ev.magtype_ncedc.str.lower() != 'mh')
    ev.loc[auto, 'Magnitude'] = ev.mag_ncedc[auto]; ev.loc[auto, 'mag_src'] = 'ncedc_for_automatic'
    # NCEDC 'Mh' placeholder magnitudes (post-M7 spikes at 3.2/3.4) are not usable for magnitude cuts
    ev['mag_unusable'] = (ev.mag_src == 'ncedc') & (ev.magtype_ncedc.str.lower() == 'mh')
    print(f'merged ({LEVEL}): {len(ev)} events, {int((ev.fam >= 0).sum())} family events, {ev[ev.fam >= 0].fam.nunique()} families; '
          f'ComCat magnitude for {np.mean(ev.mag_src == "comcat"):.3f} of events (fallback matches {int((ev.comcat_id.notna() & ~ev.comcat_id.astype(str).str.startswith("nc" )).sum())}); '
          f'unmatched with NCEDC Mh (excluded from mc/cut): {int(ev.mag_unusable.sum())}; ComCat automatic status: {int((ev.comcat_status == "automatic").sum())}', flush=True)
    return ev, old, west


def station_counts(ev, old, west):
    """per event: number of base stations with SNR >= 5 (from the run that holds the event; old preferred)."""
    S = pd.read_csv(f'{R}/data/sci/repeater_stations/final_stations.csv'); base = set(S.station[S.stage.str.startswith('base')])
    out = {}
    for tab, d in ((west, 'repeaters_west'), (old, 'repeaters_2008_2026')):
        z = np.load(f'{R}/data/sci/{d}/snr.npz'); bm = np.array([str(s) in base for s in z['sta']])
        assert z['snr'].shape[0] == len(tab)
        n = (z['snr'][:, bm] >= 5).sum(1); out.update(dict(zip(tab.EventID.values, n)))
    return ev.EventID.map(out)


# ================================================================ families
def family_tables(ev, C):
    QS = C[C.mag >= 5.5][['id', 'yr', 'latitude', 'longitude', 'mag']].reset_index(drop=True)
    A = ev[ev.fam >= 0].sort_values(['fam', 'yr']).copy()
    med = A.groupby('fam')[['Latitude', 'Longitude', 'depth']].median()
    med['unit'] = unit_of(med.Latitude, med.Longitude, med.depth)
    # cuts per unit from pre-M7 catalog (ComCat), larger of 2008-2018 and 2019-M7
    TM7 = float(QS.yr.max()); cuts = {}
    for u in UNITS[:-1]:
        x = C[(C.unit == u) & (C.yr < TM7)]
        m = [mc_maxcurv(x[(x.yr < 2019)].mag) + 0.2 if (x.yr < 2019).sum() >= 30 else np.nan,
             mc_maxcurv(x[(x.yr >= 2019)].mag) + 0.2 if (x.yr >= 2019).sum() >= 30 else np.nan]
        cuts[u] = float(np.nanmax(m)) if np.isfinite(m).any() else np.nan
    A['unit'] = A.fam.map(med.unit); A['cut'] = A.unit.map(cuts)
    # chains of < 1 d keep the largest event
    gap = A.groupby('fam').yr.diff(); A['chain'] = (gap.isna() | (gap >= DAY)).cumsum()
    A = A.loc[A.groupby('chain').Magnitude.idxmax()].sort_values(['fam', 'yr']).copy()
    rows = []
    for ver in ('allM', 'mc', 'cut'):
        X = A if ver == 'allM' else A[(A.Magnitude >= A.cut - (0.2 if ver == 'mc' else 0.0) - 1e-9) & ~A.mag_unusable]
        X = X[X.groupby('fam').fam.transform('size') >= 2].copy()
        X['k'] = X.groupby('fam').cumcount(); X['dt'] = X.groupby('fam').yr.diff(); X['rep'] = X.k > 0
        X['t_first'] = X.groupby('fam').yr.transform('min'); X['n_ver'] = X.groupby('fam').fam.transform('size')
        X['slip_nj_cm'] = np.where(X.rep, slip_nj_cm(X.Magnitude), 0.0); X['slip_crack_cm'] = np.where(X.rep, slip_crack_cm(X.Magnitude), 0.0)
        X['version'] = ver; rows.append(X)
    EV = pd.concat(rows, ignore_index=True)
    # family table
    F = med.copy(); F['n_all'] = A.groupby('fam').size()
    for ver in ('allM', 'mc', 'cut'):
        X = EV[EV.version == ver]; g = X.groupby('fam')
        F[f'n_{ver}'] = g.size(); F[f't_first_{ver}'] = g.yr.min(); F[f't_last_{ver}'] = g.yr.max()
        F[f'med_dt_{ver}_d'] = g.dt.median() / DAY; F[f'slip_nj_cm_{ver}'] = g.slip_nj_cm.sum()
    F['burst'] = F.med_dt_allM_d < 30; F['src'] = A.groupby('fam').src.agg(lambda s: ','.join(sorted(set(s))))
    F['Mmed'] = A.groupby('fam').Magnitude.median(); F['Mrange'] = A.groupby('fam').Magnitude.agg(np.ptp)
    F['rate_family'] = (F.n_cut >= 3) & ((F.t_last_cut - F.t_first_cut) >= 2)

    def born_after(t, la, lo):
        return bool(np.any((t >= QS.yr) & (t < QS.yr + 1) & (km(la, lo, QS.latitude.values, QS.longitude.values) <= radius_km(QS.mag.values))))
    F['born_after_quake'] = [born_after(t, la, lo) for t, la, lo in zip(F.t_first_allM, F.Latitude, F.Longitude)]
    F['cell'] = cell_of(F.Latitude, F.Longitude, F.depth)
    EV['cell'] = EV.fam.map(F.cell)
    # magnitude provenance columns (mag_src, mag_ncedc, magtype_ncedc, comcat_id, comcat_status, comcat_magtype, mag_unusable) come with A
    nrf = F.groupby('unit').rate_family.sum().reindex(UNITS[:-1]).fillna(0)
    no_con = [u for u in UNITS[:-1] if nrf[u] < 3]
    return EV, F, cuts, QS, no_con


# ================================================================ helpers on a daily grid
def make_grid(T1):
    G = np.arange(T0, T1, DAY); M = pd.PeriodIndex(pd.to_datetime('1970-01-01') + pd.to_timedelta((G - 1970) * 365.25, unit='D'), freq='M')
    return G, M


def affecting(QS, la, lo):
    return QS[km(QS.latitude.values, QS.longitude.values, la, lo) <= radius_km(QS.mag.values)]


def quake_mask(G, QS, la, lo, L=1.0):
    """True for times (grid or exact event times) within L yr after an affecting quake (radius max(100 km, 3 W&C rupture lengths))."""
    q = affecting(QS, la, lo); G = np.asarray(G, float); m = np.zeros(len(G), bool)
    for t in q.yr: m |= (G >= t) & (G < t + L)
    return m, q


def unit_monthly(EV, F, cuts, QS, no_con, nsta, G, MON, T1):
    months = pd.period_range('2008-01', MON.max(), freq='M'); rng = np.random.default_rng(11); rows = []
    for u in UNITS[:-1]:
        cen = F[F.unit == u][['Latitude', 'Longitude']].median() if (F.unit == u).any() else pd.Series({'Latitude': np.nan, 'Longitude': np.nan})
        pq30, _ = quake_mask(G, QS, cen.Latitude, cen.Longitude, L=30 * DAY)
        post30 = pd.Series(pq30).groupby(MON).any().reindex(months, fill_value=False)
        for ver in ('cut', 'mc', 'allM'):
            for var in ('all', 'ge3', 'no_lt30d'):
                X = EV[(EV.version == ver) & (EV.unit == u)]
                if var == 'ge3': X = X[X.n_ver >= 3]
                fams = np.sort(X.fam.unique()); nf = len(fams)
                R_ = X[X.rep] if var != 'no_lt30d' else X[X.rep & (X.dt >= 30 * DAY)]
                mon = pd.PeriodIndex(pd.to_datetime('1970-01-01') + pd.to_timedelta((R_.yr.values - 1970) * 365.25, unit='D'), freq='M')
                g = R_.assign(month=mon).groupby('month')
                n = g.size().reindex(months, fill_value=0); s_nj = g.slip_nj_cm.sum().reindex(months, fill_value=0.0)
                s_cr = g.slip_crack_cm.sum().reindex(months, fill_value=0.0)
                # at-risk exposure (mature families) and mature repeats
                tf = X.groupby('fam').t_first.first().reindex(fams).values if nf else np.zeros(0)
                risk = (G[None, :] >= (tf + A_MATURE)[:, None]).sum(0) * DAY if nf else np.zeros(len(G))
                fy = pd.Series(risk).groupby(MON).sum().reindex(months, fill_value=0.0)
                Rm = R_[R_.yr - R_.t_first >= A_MATURE]
                monm = pd.PeriodIndex(pd.to_datetime('1970-01-01') + pd.to_timedelta((Rm.yr.values - 1970) * 365.25, unit='D'), freq='M')
                nm = Rm.assign(month=monm).groupby('month').size().reindex(months, fill_value=0)
                cum = (s_nj.cumsum() * 10 / nf) if nf else s_nj * np.nan
                # family bootstrap of the cumulative slip per family (primary version/variant only)
                blo = bhi = pd.Series(np.nan, index=months)
                if var == 'all' and nf >= 3:
                    M_ = np.zeros((nf, len(months))); fi = {f: k for k, f in enumerate(fams)}
                    mi = {m: k for k, m in enumerate(months)}
                    np.add.at(M_, ([fi[f] for f in R_.fam], [mi[m] for m in mon]), R_.slip_nj_cm.values)
                    C_ = np.cumsum(M_, 1); bs = np.array([C_[rng.integers(0, nf, nf)].sum(0) * 10 / nf for _ in range(500)])
                    blo = pd.Series(np.percentile(bs, 2.5, 0), index=months); bhi = pd.Series(np.percentile(bs, 97.5, 0), index=months)
                q = float(np.median(slip_nj_cm(X.Magnitude)) * 10 / nf) if nf else np.nan
                # eligible stations (events of the unit in [cut, cut + 0.5]) - same for all variants
                for k, m in enumerate(months):
                    ci = poisson_ci(int(nm[m]), fy[m]) if fy[m] > 0 else (np.nan, np.nan)
                    rows.append(dict(unit=u, version=ver, variant=var, month=str(m), n_fam=nf, n_repeats=int(n[m]), slip_nj_cm=float(s_nj[m]),
                                     slip_crack_cm=float(s_cr[m]), cum_slip_per_fam_mm=float(cum[m]) if nf else np.nan,
                                     cum_lo95=float(blo[m]), cum_hi95=float(bhi[m]), atrisk_fam_yr=float(fy[m]), mature_repeats=int(nm[m]),
                                     rate_per100fy=100 * nm[m] / fy[m] if fy[m] > 0 else np.nan, rate_lo95=100 * ci[0], rate_hi95=100 * ci[1],
                                     slip_quantum_mm=q, ramp=m.year < RAMP_END, post_quake_30d=bool(post30[m]), no_constraint=u in no_con))
    U = pd.DataFrame(rows)
    # eligible stations per unit-month
    ev = nsta.copy(); ev['unit'] = unit_of(ev.Latitude, ev.Longitude, ev.depth); ev['cut'] = ev.unit.map(cuts)
    ev = ev[(ev.Magnitude >= ev.cut - 1e-9) & (ev.Magnitude < ev.cut + 0.5) & ev.n_sta.notna()]
    ev['month'] = pd.PeriodIndex(pd.to_datetime('1970-01-01') + pd.to_timedelta((ev.yr.values - 1970) * 365.25, unit='D'), freq='M').astype(str)
    st = ev.groupby(['unit', 'month']).n_sta.median().rename('eligible_stations_median').reset_index()
    U = U.merge(st, on=['unit', 'month'], how='left')
    xu = EV[(EV.version == 'allM') & EV.mag_unusable]
    xu = xu.assign(month=pd.PeriodIndex(pd.to_datetime('1970-01-01') + pd.to_timedelta((xu.yr.values - 1970) * 365.25, unit='D'), freq='M').astype(str))
    U = U.merge(xu.groupby(['unit', 'month']).size().rename('n_fam_events_mag_unusable').reset_index(), on=['unit', 'month'], how='left')
    U['n_fam_events_mag_unusable'] = U.n_fam_events_mag_unusable.fillna(0).astype(int)
    return U


# ================================================================ seismic moment and coseismic
def read_fsp(fn):
    d = np.loadtxt(fn, comments='%'); return pd.DataFrame(d[:, [0, 1, 4, 5, 9]], columns=['lat', 'lon', 'z', 'slip_m', 'm0'])


FFM = {'nc73821036': 'nc73821036_complete_inversion.fsp', 'nc75095651': 'nc75095651_complete_inversion.fsp'}


def seismic(C, MON_all):
    big = C[C.mag >= 5.5]; rows = []; cos = []
    small = C[C.mag < 5.5].copy()
    for _, q in big.iterrows():
        if q.id in FFM:
            S = read_fsp(f'{R}/data/faults/ffm/{FFM[q.id]}'); S['unit'] = unit_of(S.lat, S.lon, S.z)
            mw_ffm = (np.log10(S.m0.sum()) - 9.1) / 1.5
            check(f'finite-fault moment vs catalog Mw {q.id}', abs(mw_ffm - q.mag) <= 0.2, f'Mw_ffm {mw_ffm:.2f} vs {q.mag:.2f}')
            for u, g in S.groupby('unit'):
                cos.append(dict(quake=q.id, time=q.time, mag=q.mag, unit=u, method='finite-fault', m0_Nm=g.m0.sum() * q.m0 / S.m0.sum(),
                                n_subfaults=len(g), mean_slip_m=g.slip_m.mean(), slipweighted_mean_slip_m=(g.slip_m ** 2).sum() / g.slip_m.sum() if g.slip_m.sum() > 0 else 0.0,
                                max_slip_m=g.slip_m.max(), frac_moment=g.m0.sum() / S.m0.sum()))
        else:
            cos.append(dict(quake=q.id, time=q.time, mag=q.mag, unit=q.unit, method='hypocentre', m0_Nm=q.m0, n_subfaults=0,
                            mean_slip_m=np.nan, slipweighted_mean_slip_m=np.nan, max_slip_m=np.nan, frac_moment=1.0))
    COS = pd.DataFrame(cos)
    small['month'] = pd.PeriodIndex(pd.to_datetime(small.time, utc=True).dt.tz_localize(None), freq='M').astype(str)
    COS['month'] = pd.PeriodIndex(pd.to_datetime(COS.time, utc=True).dt.tz_localize(None), freq='M').astype(str)
    a = small.groupby(['unit', 'month']).agg(m0_background=('m0', 'sum'), n_events=('m0', 'size')).reset_index()
    b = COS.groupby(['unit', 'month']).m0_Nm.sum().rename('m0_mainshock').reset_index()
    SM = pd.merge(a, b, on=['unit', 'month'], how='outer').fillna({'m0_background': 0.0, 'n_events': 0, 'm0_mainshock': 0.0})
    tot = C.m0.sum(); check('seismic moment conserved', abs(SM.m0_background.sum() + SM.m0_mainshock.sum() - tot) / tot < 1e-6)
    return SM, COS


# ================================================================ LFE
def lfe_quakes(QS, cen):
    """quakes that affect the LFE array: within 100 km of the LFE centroid or M >= 6.5 at any distance (all show 0-10 d drops)."""
    d = km(QS.latitude.values, QS.longitude.values, *cen); return QS[(d <= 100) | (QS.mag.values >= 6.5)]


def lfe_mask(t, QS, cen, L):
    t = np.asarray(t, float); m = np.zeros(len(t), bool)
    for tq in lfe_quakes(QS, cen).yr: m |= (t >= tq) & (t < tq + L)
    return m


def lfe(QS):
    L = pd.read_csv(f'{R}/data/merged/LFEcat_MTJ_merged_v1v2.csv'); n0 = len(L)
    L = L[L.source != 'v1_only'].copy(); L['t'] = pd.to_datetime(L.time_utc); L = L[(L.t >= '2009-01-01') & (L.t < '2026-07-01')]
    L['month'] = L.t.dt.to_period('M').astype(str); L['yr'] = dyr(L.t)
    fam = pd.read_csv(f'{R}/data/families/shelly_family_locations.csv'); cla, clo = fam.lat.mean(), fam.lon.mean()
    months = pd.period_range('2009-01', '2026-06', freq='M').astype(str)
    q = lfe_quakes(QS, (cla, clo))
    print('quakes affecting the LFE array (<= 100 km or M >= 6.5):', q.id.tolist(), flush=True)
    flag10 = set(); btw_bad = set()
    to_month = lambda x: str(pd.Period(pd.Timestamp('1970-01-01') + pd.Timedelta(days=(x - 1970) * 365.25), freq='M'))
    for t in q.yr:
        for d in np.arange(0, 10.01, 0.25): flag10.add(to_month(t + d * DAY))
        for d in np.arange(0, 365.01, 1.0): btw_bad.add(to_month(t + d * DAY))
    rows = []
    for var, X in (('all', L),):                                                   # fixed-ccsum variant removed (ccsum grows with channels)
        c = X.groupby(['idnum', 'month']).size().unstack(fill_value=0).reindex(columns=months, fill_value=0)
        c = c.reindex(sorted(fam.idnum), fill_value=0)
        base_m = [m for m in months if '2012-01' <= m <= '2024-11' and m not in btw_bad]
        med = c[base_m].median(1).replace(0, np.nan)
        for f in c.index:
            for m in months:
                rows.append(dict(variant=var, family=int(f), month=m, count=int(c.at[f, m]), rate_norm=c.at[f, m] / med[f] if np.isfinite(med[f]) else np.nan,
                                 first10d_after_quake=m in flag10, between_quake=m not in btw_bad))
        if var == 'all':
            check('LFE per-family totals = filtered catalog', int(c.values.sum()) == len(X), f'{len(X)} of {n0} catalog events kept')
    LF = pd.DataFrame(rows)
    net = L.groupby('month').agg(n=('idnum', 'size'), nchan_v2_median=('nchan_v2', 'median'), thresh_v2_median=('thresh_v2', 'median')).reindex(months).rename_axis('month').reset_index()
    net['first10d_after_quake'] = net.month.isin(flag10)
    return LF, net, L, q, (cla, clo)


# ================================================================ response matrix and epochs
def binom_test(nw, nb, xw, xb):
    if xw <= 0 or xb <= 0 or nw + nb == 0: return (np.nan,) * 5
    p = xw / (xw + xb); n = nw + nb; ple = binom.cdf(nw, n, p); pge = binom.sf(nw - 1, n, p)
    from scipy.stats import beta
    qlo = beta.ppf(0.025, nw, n - nw + 1) if nw > 0 else 0.0; qhi = beta.ppf(0.975, nw + 1, n - nw) if nw < n else 1.0
    f = lambda qq: qq / (1 - qq) * xb / xw if qq < 1 else np.inf
    return (nw / xw) / (nb / xb) if nb > 0 else np.inf, f(qlo), f(qhi), ple, pge


def response(EV, F, QS, C, COS, G, T1, L, lfe_q, lfe_cen):
    rows = []
    for ver, u in [(v, u) for v in ('cut', 'mc', 'allM') for u in UNITS[:-1]]:
        X = EV[(EV.version == ver) & (EV.unit == u)]; fams = X.fam.unique()
        cen = F[F.unit == u][['Latitude', 'Longitude']].median()
        btw = ~quake_mask(G, QS, cen.Latitude, cen.Longitude)[0]
        tf = X.groupby('fam').t_first.first().values
        risk = (G[None, :] >= (tf + A_MATURE)[:, None]).sum(0) * DAY if len(tf) else np.zeros(len(G))
        Rm = X[X.rep & (X.yr - X.t_first >= A_MATURE)]
        btw_ev = ~quake_mask(Rm.yr.values, QS, cen.Latitude, cen.Longitude)[0]          # exact event times
        for _, q in QS.iterrows():
            d = km(q.latitude, q.longitude, cen.Latitude, cen.Longitude)
            own = (G >= q.yr) & (G < q.yr + 1.0); own_ev = (Rm.yr.values >= q.yr) & (Rm.yr.values < q.yr + 1.0)
            bm = (G >= RAMP_END) & btw & ~own; xb = risk[bm].sum()                     # baseline never contains this quake's own year
            nb = int((btw_ev & ~own_ev & (Rm.yr.values >= RAMP_END)).sum())
            row = dict(version=ver, quake=q.id, quake_time=q.yr, mag=q.mag, unit=u, dist_km=d, within_radius=bool(d <= radius_km(q.mag)), n_fam=len(fams),
                       coseismic_m0=COS[(COS.quake == q.id) & (COS.unit == u)].m0_Nm.sum())
            for wn, (a, b) in (('0-30d', (0, 30 * DAY)), ('30-365d', (30 * DAY, 1.0))):
                w = (G >= q.yr + a) & (G < q.yr + b); xw = risk[w].sum()
                nw = int(((Rm.yr >= q.yr + a) & (Rm.yr < q.yr + b)).sum())
                r, rlo, rhi, ple, pge = binom_test(nw, nb, xw, xb)
                sl = X[X.rep & (X.yr >= q.yr + a) & (X.yr < q.yr + b)].slip_nj_cm.sum() * 10 / max(len(fams), 1)
                sm = C[(C.unit == u) & (C.yr >= q.yr + a) & (C.yr < q.yr + b) & (C.mag < 5.5)].m0.sum()     # mainshocks (M >= 5.5) excluded
                nall = int((X.rep & (X.yr >= q.yr + a) & (X.yr < q.yr + b)).sum())
                nnew = int((X.rep & (X.yr >= q.yr + a) & (X.yr < q.yr + b) & (X.t_first >= q.yr)).sum())
                row.update({f'rep_all_{wn}': nall, f'rep_newfam_{wn}': nnew, f'rep_obs_{wn}': nw, f'rep_exp_{wn}': nb * xw / xb if xb > 0 else np.nan, f'rep_ratio_{wn}': r, f'rep_ratio_lo_{wn}': rlo,
                            f'rep_ratio_hi_{wn}': rhi, f'rep_P_hi_{wn}': pge, f'rep_P_lo_{wn}': ple, f'slip_per_fam_mm_{wn}': sl, f'seis_m0_{wn}': sm})
            rows.append(row)
    RM = pd.DataFrame(rows)
    # LFE response with exact event times: rate in [q + a, q + b) vs (1) between-quake mean rate 2012-2024.92 and (2) the 365 d before q
    ty = np.sort(L.yr.values); V0, V1 = dyr(['2009-01-01'])[0], dyr(['2026-07-01'])[0]
    fine = np.arange(V0, V1, DAY / 24); fbt = (fine >= 2012) & (fine < 2024.92) & ~lfe_mask(fine, QS, lfe_cen, 1.0)
    nbase = int((np.searchsorted(ty, fine[fbt] + DAY / 24) - np.searchsorted(ty, fine[fbt])).sum()); base = nbase / (fbt.sum() * DAY / 24)
    def rate(a, b):
        a, b = max(a, V0), min(b, V1)
        return (np.searchsorted(ty, b) - np.searchsorted(ty, a)) / (b - a) if b > a else np.nan
    lrows = []
    for _, q in QS.iterrows():
        d = km(q.latitude, q.longitude, *lfe_cen); pre = rate(q.yr - 1.0, q.yr)
        row = dict(quake=q.id, mag=q.mag, unit='LFE_interface', dist_km=d, lfe_base_per_day=base * DAY, lfe_pre365_per_day=pre * DAY if np.isfinite(pre) else np.nan)
        for wn, (a, b) in (('0-10d', (0, 10)), ('10-30d', (10, 30)), ('30-365d', (30, 365))):
            r_ = rate(q.yr + a * DAY, q.yr + b * DAY)
            row[f'lfe_ratio_{wn}'] = r_ / base; row[f'lfe_ratio_pre365_{wn}'] = r_ / pre if pre and np.isfinite(pre) else np.nan
        lrows.append(row)
    return RM, pd.DataFrame(lrows)


def epochs(EV, F, QS, G, T1):
    qt = [float(QS.set_index('id').yr[i]) for i in EPOCH_QUAKES]
    EPOCHS = [(RAMP_END, qt[0]), (qt[0], qt[1]), (qt[1], qt[2]), (qt[2], None)]
    rows = []
    for ver, u in [(v, u) for v in ('cut', 'mc', 'allM') for u in UNITS[:-1]]:
        X = EV[(EV.version == ver) & (EV.unit == u)]; fams = X.fam.unique(); nf = len(fams)
        cen = F[F.unit == u][['Latitude', 'Longitude']].median(); btw = ~quake_mask(G, QS, cen.Latitude, cen.Longitude)[0]
        tf = X.groupby('fam').t_first.first().values
        risk = (G[None, :] >= (tf + A_MATURE)[:, None]).sum(0) * DAY if nf else np.zeros(len(G))
        Rm = X[X.rep & (X.yr - X.t_first >= A_MATURE)]
        for a, b in EPOCHS:
            b = T1 if b is None else b; w = (G >= a) & (G < b)
            n_all = int(((Rm.yr >= a) & (Rm.yr < b)).sum()); x_all = risk[w].sum()
            btw_ev = ~quake_mask(Rm.yr.values, QS, cen.Latitude, cen.Longitude)[0]
            n_b = int((((Rm.yr >= a) & (Rm.yr < b)).values & btw_ev).sum()); x_b = risk[w & btw].sum()
            sl = X[X.rep & (X.yr >= a) & (X.yr < b)].slip_nj_cm.sum() * 10 / max(nf, 1) / (b - a)
            lo, hi = poisson_ci(n_all, x_all) if x_all > 0 else (np.nan, np.nan)
            rows.append(dict(version=ver, unit=u, epoch=f'{a:.3f}-{b:.3f}', n_fam=nf, mature_repeats=n_all, atrisk_fam_yr=x_all,
                             rate_per100fy=100 * n_all / x_all if x_all > 0 else np.nan, lo95=100 * lo, hi95=100 * hi,
                             between_quake_rate_per100fy=100 * n_b / x_b if x_b > 0 else np.nan, slip_per_fam_mm_yr=sl))
    return pd.DataFrame(rows)


def cells(EV, C):
    X = EV[(EV.version == 'mc') & EV.rep].copy()
    X['month'] = pd.PeriodIndex(pd.to_datetime('1970-01-01') + pd.to_timedelta((X.yr.values - 1970) * 365.25, unit='D'), freq='M').astype(str)
    nf = EV[EV.version == 'mc'].groupby('cell').fam.nunique()
    a = X.groupby(['cell', 'month']).agg(n_repeats=('fam', 'size'), slip_nj_cm=('slip_nj_cm', 'sum')).reset_index()
    a['n_fam_cell'] = a.cell.map(nf); a['slip_per_fam_mm'] = a.slip_nj_cm * 10 / a.n_fam_cell
    c = C.copy(); c['month'] = pd.PeriodIndex(pd.to_datetime(c.time, utc=True).dt.tz_localize(None), freq='M').astype(str)
    b = c.groupby(['cell', 'month']).agg(m0_all=('m0', 'sum'), n_events=('m0', 'size')).reset_index()
    return pd.merge(a, b, on=['cell', 'month'], how='outer')


def materna_check(old):
    """old fixed_95, NCEDC magnitudes, Oct 2008 - Jul 2017, span > 1 yr in window, sum slip / N_seq / T (sci_sliprate_map stage_materna)."""
    T0m, T1m = dyr(['2008-10-01'])[0], dyr(['2017-07-31'])[0]; o = old.copy(); o['yr'] = dyr(o.Time)
    W = o[(o.fixed_95 >= 0) & (o.yr >= T0m) & (o.yr <= T1m)].copy(); W['fam'] = W.fixed_95
    G_ = W.groupby('fam').agg(n=('yr', 'size'), t0=('yr', 'min'), t1=('yr', 'max'), lat=('Latitude', 'median'), lon=('Longitude', 'median'), z=('depth', 'median'))
    G_ = G_[(G_.n >= 2) & (G_.t1 - G_.t0 > 1)]
    band = (G_.lat >= 40.22) & (G_.lat <= 40.40); e = band & (G_.lon >= -124.6) & (G_.lon < -124.0)
    G_['mz'] = np.select([e & (G_.z >= 10) & (G_.z < 17.5), e & (G_.z >= 17.5) & (G_.z < 25), band & (G_.lon < -124.6)], ['up', 'low', 'west'], 'x')
    W = W[W.fam.isin(G_.index)]; W['mz'] = W.fam.map(G_.mz); W['s'] = slip_nj_cm(W.Magnitude) * 10
    v = {z: W[W.mz == z].s.sum() / W[W.mz == z].fam.nunique() / (T1m - T0m) for z in ('up', 'low', 'west')}
    ok = abs(v['up'] - 25.9) < 0.5 and abs(v['low'] - 37.3) < 0.5 and abs(v['west'] - 29.1) < 0.5
    check('Materna reproduction (old fixed_95)', ok, {k: round(x, 1) for k, x in v.items()})


# ================================================================ main
def main():
    check('NJ slip M2 = 8.67 cm', abs(slip_nj_cm(2.0) - 8.67) < 0.01, f'{slip_nj_cm(2.0):.3f}')
    check('HK moment M6 = 1.26e18', abs(m0_hk(6.0) / 1.2589e18 - 1) < 1e-3, f'{m0_hk(6.0):.4g}')
    C = load_comcat(); T1 = float(C.yr.max()) + 1e-6
    check('every catalog event in one unit', C.unit.isin(UNITS).all(), C.unit.value_counts().to_dict())
    ev, old, west = merge_families(C)
    materna_check(old)
    ev['n_sta'] = station_counts(ev, old, west)
    EV, F, cuts, QS, no_con = family_tables(ev, C)
    check('every family in one unit', F.unit.isin(UNITS).all(), F.unit.value_counts().to_dict())
    print('cuts:', {k: round(v, 2) for k, v in cuts.items()}, '\nno_constraint units:', no_con, flush=True)
    G, MON = make_grid(T1)
    U = unit_monthly(EV, F, cuts, QS, no_con, ev[['EventID', 'yr', 'Latitude', 'Longitude', 'depth', 'Magnitude', 'n_sta']], G, MON, T1)
    p = U[(U.version == 'cut') & (U.variant == 'all')]
    tot = EV[(EV.version == 'cut') & EV.rep]
    check('unit sums = totals (repeats, cut)', int(p.n_repeats.sum()) == len(tot), f'{int(p.n_repeats.sum())} vs {len(tot)}')
    SM, COS = seismic(C, MON)
    LF, NET, L, lq, lcen = lfe(QS)
    RM, LR = response(EV, F, QS, C, COS, G, T1, L, lq, lcen)
    EP = epochs(EV, F, QS, G, T1)
    CE = cells(EV, C)
    # unit table
    UT = pd.DataFrame({'unit': UNITS})
    UT['note'] = UT.unit.map(UNIT_NOTE).fillna('')
    UT['cut'] = UT.unit.map(cuts); UT['n_fam_cut'] = UT.unit.map(F[F.n_cut >= 2].groupby('unit').size()).fillna(0).astype(int)
    UT['n_rate_families'] = UT.unit.map(F.groupby('unit').rate_family.sum()).fillna(0).astype(int)
    UT['n_born_after_quake'] = UT.unit.map(F[F.n_cut >= 2].groupby('unit').born_after_quake.sum()).fillna(0).astype(int)
    UT['n_burst'] = UT.unit.map(F[F.n_cut >= 2].groupby('unit').burst.sum()).fillna(0).astype(int)
    UT['no_constraint'] = UT.unit.isin(no_con)
    # write
    mcy = [dict(unit=u, year=y, n=int(((C.unit == u) & (C.yr >= y) & (C.yr < y + 1)).sum()),
                mc_maxcurv=mc_maxcurv(C[(C.unit == u) & (C.yr >= y) & (C.yr < y + 1)].mag) if ((C.unit == u) & (C.yr >= y) & (C.yr < y + 1)).sum() >= 30 else np.nan)
           for u in UNITS[:-1] for y in range(2008, 2027)]
    MY = pd.DataFrame(mcy); MY['mc_threshold'] = MY.unit.map(cuts) - 0.2; MY['cut_threshold'] = MY.unit.map(cuts)
    MY['exceeds_mc'] = MY.mc_maxcurv > MY.mc_threshold + 1e-9; MY['exceeds_cut'] = MY.mc_maxcurv > MY.cut_threshold + 1e-9
    MY.to_csv(f'{O}/completeness_yearly.csv', index=False)
    print('\nunit-years where the yearly Mc exceeds the mc threshold:\n', MY[MY.exceeds_mc][['unit', 'year', 'n', 'mc_maxcurv', 'mc_threshold', 'exceeds_cut']].to_string(index=False))
    UT.to_csv(f'{O}/units{SFX}.csv', index=False); F.to_csv(f'{O}/families{SFX}.csv')
    EV.to_csv(f'{O}/events{SFX}.csv', index=False); U.to_csv(f'{O}/unit_monthly{SFX}.csv', index=False)
    CE.to_parquet(f'{O}/cell_monthly{SFX}.parquet'); SM.to_csv(f'{O}/seismic_monthly.csv', index=False); COS.to_csv(f'{O}/coseismic.csv', index=False)
    LF.to_csv(f'{O}/lfe_family_monthly.csv', index=False); NET.to_csv(f'{O}/lfe_network_monthly.csv', index=False)
    RM.to_csv(f'{O}/response_matrix{SFX}.csv', index=False); LR.to_csv(f'{O}/response_lfe.csv', index=False); EP.to_csv(f'{O}/epochs{SFX}.csv', index=False)
    json.dump(CHECKS, open(f'{O}/checks{SFX}.json', 'w'), indent=1)
    pd.set_option('display.width', 250)
    print('\nUNITS:\n', UT.to_string(index=False))
    print('\nEPOCHS (mature rate per 100 at-risk family-yr; slip per family mm/yr NJ), units with >= 3 families:\n', EP[EP.n_fam >= 3].round(2).to_string(index=False))
    show = ['version', 'quake', 'mag', 'unit', 'dist_km', 'n_fam', 'coseismic_m0', 'rep_all_0-30d', 'rep_newfam_0-30d', 'rep_obs_0-30d', 'rep_exp_0-30d', 'rep_ratio_0-30d',
            'rep_P_hi_0-30d', 'slip_per_fam_mm_0-30d', 'rep_all_30-365d', 'rep_obs_30-365d', 'rep_exp_30-365d', 'rep_ratio_30-365d', 'rep_P_hi_30-365d', 'slip_per_fam_mm_30-365d']
    sel = (RM.dist_km <= 60) & (RM.n_fam >= 3) & ((RM['rep_all_0-30d'] + RM['rep_all_30-365d']) > 0)
    print('\nRESPONSE (units within 60 km with >= 3 families and any repeat after the quake):\n', RM[sel][show].round(3).to_string(index=False))
    print('\nLFE response:\n', LR.round(3).to_string(index=False))
    print('\nCOSEISMIC:\n', COS.round(3).to_string(index=False))
    if LEVEL == '95': figs(U, F, EV, RM, EP, LF, NET, COS, QS, C)


def figs(U, F, EV, RM, EP, LF, NET, COS, QS, C):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    qy = QS.yr.values
    # space-time
    fig, ax = plt.subplots(2, 1, figsize=(15, 10), sharex=True)
    X = EV[(EV.version == 'mc') & EV.rep].merge(F[['Longitude', 'Latitude', 'depth', 'unit']], left_on='fam', right_index=True, suffixes=('', '_f'))
    for a, (yv, lab) in zip(ax, (('Longitude_f', 'family longitude'), ('depth_f', 'family depth (km; east of 124.75 W only)'))):
        x = X if yv == 'Longitude_f' else X[X.Longitude_f >= -124.75]
        s = a.scatter(x.yr, x[yv], s=4 + 3 * x.slip_nj_cm, c=np.where(x.unit.str.startswith('MFZ'), 'C3', np.where(x.unit.str.contains('Land|Petrolia'), 'C2', 'C0')), alpha=0.6)
        for t in qy: a.axvline(t, color='r', lw=0.5, alpha=0.7)
        a.set_ylabel(lab)
    ax[1].invert_yaxis(); ax[0].set_title('repeats above the unit Mc (mc version; size ~ NJ slip; red dots MFZ units, green land, blue other; red lines M>=5.5)'); ax[1].set_xlabel('year')
    plt.tight_layout(); plt.savefig(f'{R}/figures/slip_history_spacetime.png', dpi=110); plt.close()
    # units panels
    us = [u for u in UNITS[:-1] if U[(U.unit == u) & (U.version == 'mc')].n_fam.max() > 0]
    fig, ax = plt.subplots(len(us), 1, figsize=(14, 2.1 * len(us)), sharex=True)
    for a, u in zip(ax, us):
        p = U[(U.unit == u) & (U.version == 'mc') & (U.variant == 'all')]; t = np.array([pd.Period(m).start_time.year + (pd.Period(m).start_time.dayofyear - 1) / 365.25 for m in p.month])
        a.plot(t, p.cum_slip_per_fam_mm, 'k-', lw=1.2); a.fill_between(t, p.cum_lo95, p.cum_hi95, color='0.8')
        a.axvspan(2008, RAMP_END, color='y', alpha=0.15)
        for tq in qy: a.axvline(tq, color='r', lw=0.5, alpha=0.7)
        a.set_ylabel('mm', fontsize=7); a.text(0.01, 0.8, f'{u} (n_fam {int(p.n_fam.iloc[0])})' + (' NO CONSTRAINT' if p.no_constraint.iloc[0] else ''), transform=a.transAxes, fontsize=8)
    ax[-1].set_xlabel('year'); ax[0].set_title('cumulative repeat slip per family (NJ, mc version, 95 % family bootstrap; yellow = ramp, red = M>=5.5)')
    plt.tight_layout(); plt.savefig(f'{R}/figures/slip_history_units.png', dpi=100); plt.close()
    # response heatmap
    R_ = RM[RM.version == 'allM']; order = QS.sort_values('yr').id.tolist(); uo = [u for u in UNITS[:-1] if R_[R_.unit == u].n_fam.max() > 0]
    P = R_.pivot_table(index='unit', columns='quake', values='rep_all_0-30d').reindex(index=uo, columns=order)
    Pp = R_.pivot_table(index='unit', columns='quake', values='slip_per_fam_mm_0-30d').reindex(index=uo, columns=order)
    Wr = R_.pivot_table(index='unit', columns='quake', values='within_radius').reindex(index=uo, columns=order).astype(bool)
    img = np.log10(Pp.clip(lower=0.1)).where(Pp > 0, -1.2)
    fig, a = plt.subplots(figsize=(16, 6.5)); im = a.imshow(img, cmap='viridis', vmin=-1.2, vmax=2.5, aspect='auto')
    for i in range(P.shape[0]):
        for j in range(P.shape[1]):
            v = P.values[i, j]
            if np.isfinite(v) and v > 0: a.text(j, i, f'{v:.0f}', ha='center', va='center', fontsize=7, color='w' if img.values[i, j] < 1.5 else 'k')
            if not Wr.values[i, j]: a.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, hatch='///', edgecolor='0.6', lw=0))
    lab = QS.set_index('id'); a.set_xticks(range(P.shape[1]))
    a.set_xticklabels([f"{pd.Timestamp('1970-01-01') + pd.Timedelta(days=(lab.loc[c].yr - 1970) * 365.25):%Y-%m-%d} M{lab.loc[c].mag:.1f}" for c in P.columns], rotation=90, fontsize=7)
    a.set_yticks(range(P.shape[0])); a.set_yticklabels(P.index)
    a.set_title('repeat slip per family in the 30 d after each M >= 5.5 (colour, log10 mm, NJ, allM version: post-quake repeats are often below the unit Mc; darkest = none); numbers = repeats; hatched = outside the affecting radius', fontsize=8)
    plt.colorbar(im, label='log10 mm')
    plt.tight_layout(); plt.savefig(f'{R}/figures/slip_history_response.png', dpi=110); plt.close()
    # epochs
    fig, a = plt.subplots(figsize=(13, 5)); e = EP[EP.version == 'mc'].pivot(index='unit', columns='epoch', values='slip_per_fam_mm_yr').reindex(UNITS[:-1])
    e.plot.bar(ax=a); a.set_ylabel('repeat slip per family, mm/yr (NJ, mc version)'); a.set_title('epochs'); plt.tight_layout(); plt.savefig(f'{R}/figures/slip_history_epochs.png', dpi=110); plt.close()
    # LFE
    x = LF[LF.variant == 'all'].pivot(index='family', columns='month', values='rate_norm')
    fig, ax = plt.subplots(2, 1, figsize=(15, 9), sharex=True, gridspec_kw=dict(height_ratios=[3, 1]))
    ax[0].imshow(np.log2(x.clip(0.125, 8)), aspect='auto', cmap='RdBu_r', vmin=-3, vmax=3); ax[0].set_ylabel('LFE family'); ax[0].set_yticks(range(len(x))); ax[0].set_yticklabels(x.index, fontsize=6)
    ax[0].set_title('LFE monthly rate / family between-quake median (log2); relative deep-slip-rate proxy')
    ax[1].plot(range(len(NET)), NET.nchan_v2_median, label='median channels'); ax[1].plot(range(len(NET)), NET.thresh_v2_median * 10, label='threshold x10'); ax[1].legend(fontsize=7)
    ax[1].set_xticks(range(0, len(NET), 12)); ax[1].set_xticklabels(NET.month[::12], rotation=90, fontsize=7)
    plt.tight_layout(); plt.savefig(f'{R}/figures/slip_history_lfe.png', dpi=110); plt.close()
    print('figures written')


if __name__ == '__main__':
    main()
