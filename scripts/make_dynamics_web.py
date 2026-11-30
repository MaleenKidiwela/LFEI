#!/usr/bin/env python
"""Export data for the page 'Dynamics before large earthquake rupture' (web/dynamics/) from the reviewed products:
data/sci/pre2021_buildup (before: repeaters, creep, tests) and data/sci/doublet_after (after: aftershocks, repeaters, M6.4 lead-in)."""
import json, os, importlib.util
import numpy as np, pandas as pd

R = '/home/seismic/LFE'; W = f'{R}/web/dynamics/data'; os.makedirs(W, exist_ok=True)
P1 = f'{R}/data/sci/pre2021_buildup'; P2 = f'{R}/data/sci/doublet_after'
spec = importlib.util.spec_from_file_location('sh', f'{R}/scripts/sci_slip_history.py'); sh = importlib.util.module_from_spec(spec); spec.loader.exec_module(sh)
TD = float(sh.dyr(['2021-12-20T20:10:20.31'])[0]); T64 = float(sh.dyr(['2022-12-20T10:34:24.77'])[0])
HYP = dict(S=[40.297833, -124.626, 16.51, 5.65, 'ML 5.65'], D=[40.3901667, -124.298, 27.04, 6.2, 'Mw 6.2'], M64=[40.525, -124.423, 17.91, 6.4, 'M 6.4 (2022-12-20)'])
BOX = dict(lat=[40.27, 40.345], lon=[-124.645, -124.455], z=[17.5, 25])
LON0, LON1, LAT0, LAT1 = -125.0, -123.85, 40.10, 40.70


def r(x, n=3): return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), n)


def clean(o):
    if isinstance(o, dict): return {str(k_): clean(v) for k_, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)): return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.bool_): return bool(o)
    return o


def dump(name, obj):
    s = json.dumps(clean(obj), separators=(',', ':'), allow_nan=False); open(f'{W}/{name}.json', 'w').write(s); print(f'{name}.json {len(s) / 1e3:.0f} kB')


S1 = json.load(open(f'{P1}/summary.json')); S2 = json.load(open(f'{P2}/summary.json'))
# ---------------- geography: coast, faults (decimated Qfaults in the window), hypocentres, patch
coast = [[r(lo), r(la)] for la, lo in sh.COAST if LAT0 - .2 <= la <= LAT1 + .2]
faults = [ln for ln in json.load(open(f'{R}/web/slip_atlas/data/faults.json'))
          if any(LON0 <= p[0] <= LON1 and LAT0 <= p[1] <= LAT1 for p in ln)]
C = sh.load_comcat(); C = C[(C.yr >= 2008) & C.latitude.between(LAT0, LAT1) & C.longitude.between(LON0, LON1)]
k = 111.2 * np.cos(np.radians(40.35)); sx, sy = 0.0, 0.0
dx, dy = (HYP['D'][1] - HYP['S'][1]) * k, (HYP['D'][0] - HYP['S'][0]) * 111.2; L = np.hypot(dx, dy); ux, uy = dx / L, dy / L
def along(la, lo): x = (np.asarray(lo) - HYP['S'][1]) * k; y = (np.asarray(la) - HYP['S'][0]) * 111.2; return x * ux + y * uy, -x * uy + y * ux
C['al'], C['ac'] = along(C.latitude, C.longitude)
ev = C[(C.yr >= 2016) & (C.yr < TD + 3) & (C.mag >= 1.5)]
dump('geo', dict(coast=coast, faults=faults, hyp=HYP, box=BOX, bounds=[LON0, LON1, LAT0, LAT1], line_len_km=r(L, 2), TD=TD, T64=T64,
                 events=[[r(t, 4), r(la), r(lo), r(z, 1), r(m, 2), r(a, 2), r(c, 2)] for t, la, lo, z, m, a, c in
                         zip(ev.yr, ev.latitude, ev.longitude, ev.depth, ev.mag, ev.al, ev.ac)],
                 events_cols=['yr', 'lat', 'lon', 'depth', 'mag', 'along_km', 'across_km']))
# ---------------- before
fy = pd.read_csv(f'{P1}/fixed_set_yearly.csv'); fy = fy[(fy.patch == 'S') & (fy.K == 2)]
cr = pd.read_csv(f'{P1}/creep_S.csv'); cy = pd.read_csv(f'{P1}/catalog_yearly.csv'); tl = pd.read_csv(f'{P1}/timeline_M4_doublet_line.csv')
rd = pd.read_csv(f'{P1}/random_date_S.csv'); rd = rd[rd.data == 'allM']
sv = pd.read_csv(f'{P1}/synth_null_allM.csv'); tests = pd.read_csv(f'{P1}/tests.csv')
E = pd.read_csv(f'{R}/data/sci/slip_history/events.csv'); E = E[E.version == 'allM']
F = pd.read_csv(f'{R}/data/sci/slip_history/families.csv'); F = F[F.n_allM.notna()].set_index('fam')
inS = F.Latitude.between(*BOX['lat']) & F.Longitude.between(*BOX['lon']) & F.depth.between(*BOX['z'])
fS = F[inS].sort_values('depth'); eS = E[E.fam.isin(fS.index)]
fam_rows = [dict(fam=int(f), depth=r(fS.loc[f, 'depth'], 1), lat=r(fS.loc[f, 'Latitude']), lon=r(fS.loc[f, 'Longitude']),
                 ev=[[r(t, 4), r(m, 2), r(s_, 2)] for t, m, s_ in zip(g.yr, g.Magnitude, g.slip_nj_cm)])
            for f, g in eS.sort_values('yr').groupby('fam')]
fam_rows.sort(key=lambda d: d['ev'][0][0])
def T(var, test, col): x = tests[(tests.variant == var) & (tests.test == test)]; return r(x[col].iloc[0], 4) if len(x) else None
variants = ['primary', 'K3', 'mag_floor_2.2', 'inpatch_M4_aftershock_mask', 'local_quake_mask', 'event_location', 'catalog_90', 'no_foreshock']
dump('before', dict(
    fixed_sets=[dict(set=int(st), nfam=int(g.nfam.iloc[0]), bins=[[r(a, 3), r(b, 3), int(n), r(x, 2)] for a, b, n, x in zip(g.a, g.b, g.n, g.rate_per100fy)])
                for st, g in fy.groupby('set')],
    creep=[dict(set=int(st), nfam=int(g.nfam.iloc[0]), bins=[[r(a, 3), r(b, 3), int(n), r(c, 2), r(cc, 3), r(cu, 1)] for a, b, n, c, cc, cu in
                                                             zip(g.a, g.b, g.n, g.creep_nj_mm_yr, g.creep_crack_mm_yr, g.cum_nj_mm)]) for st, g in cr.groupby('set')],
    catalog=[dict(patch=p, mmin=m, bins=[[r(a, 3), r(b, 3), int(n), r(y, 3), int(nm), r(ym, 3)] for a, b, n, y, nm, ym in zip(g.a, g.b, g.n, g.yrs, g.n_masked, g.yrs_masked)])
             for (p, m), g in cy.groupby(['patch', 'mmin'])],
    m4=[[r(t, 4), r(m, 2), r(z, 1), r(d, 1), i] for t, m, z, d, i in zip(tl.yr, tl.mag, tl.depth, tl.dseg, tl.id)],
    random_date=[dict(T=int(Tt), te=[r(x, 3) for x in g.te], P=[r(x, 4) for x in g.P]) for Tt, g in rd.groupby('T')],
    null_step=np.histogram(sv.step_ratio.replace([np.inf], np.nan).dropna().clip(upper=8), np.arange(0, 8.01, 0.2))[0].tolist(),
    null_drop=np.histogram(sv.drop_ratio.replace([np.inf], np.nan).dropna().clip(upper=3), np.arange(0, 3.01, 0.1))[0].tolist(),
    variants={v: dict(step=T(v, 'H_step', 'ratio'), step_P=T(v, 'H_step', 'P_ge'), drop=T(v, 'H_drop', 'ratio'), drop_P=T(v, 'H_drop', 'P_le'),
                      recov=T(v, 'H_recovery', 'ratio'), ramp_P=T(v, 'H_ramp', 'P')) for v in variants},
    synth=S1['synth_null'], random_date_summary=S1['random_date_S'], jitter=S1['jitter'], lofo=S1['lofo'],
    q3=pd.read_csv(f'{P1}/foreshock_m5.csv').to_dict('records'), eligible_stations=S1['eligible_stations_median_MFZ_E_lower'],
    families=fam_rows))
# ---------------- the user's own selections from the atlas (2026-11-29)
USER = {'S': [1636, 269, 2512, 96, 654, 835, 2032, 154, 1468, 4305, 3381, 2694, 3031, 386, 953],
        'D': [4401, 4410, 4390], 'M64': [2551, 4815, 4878, 4725, 4749]}
user = {}
for k_, ids in USER.items():
    rows_ = []
    for f in ids:
        g = E[E.fam == f].sort_values('yr')
        rows_.append(dict(fam=f, lat=r(F.loc[f, 'Latitude']), lon=r(F.loc[f, 'Longitude']), depth=r(F.loc[f, 'depth'], 1), unit=F.loc[f, 'unit'],
                          ev=[[r(t, 4), r(m, 2), r(z, 1), r(s_, 2), str(i)] for t, m, z, s_, i in zip(g.yr, g.Magnitude, g.depth, g.slip_nj_cm, g.EventID)]))
    user[k_] = rows_
dump('user', user)
# ---------------- after
fr = pd.read_csv(f'{P2}/front_bins.csv'); syn = pd.read_csv(f'{P2}/front_synthetic.csv')
ea = pd.read_csv(f'{P2}/events_after.csv'); ra = pd.read_csv(f'{P2}/repeaters_after.csv'); lead = pd.read_csv(f'{P2}/m64_leadin.csv')
zm = pd.read_csv(f'{P2}/m64_zone_monthly.csv')
fq = fr[fr.variant == 'bg_quiet']
dump('after', dict(
    front=[dict(cluster=c, rows=[[r(a, 2), r(b, 2), r(m, 1), int(n), r(e, 2), r(oe, 2), r(d, 2), r(lo, 2), r(hi, 2), r(z, 2), r(rd_, 2), r(pe, 5)]
                                for a, b, m, n, e, oe, d, lo, hi, z, rd_, pe in zip(g.a_d, g.b_d, g.M_cut, g.n_obs, g.n_bg_exp, g.O_over_E, g.excess_d50,
                                                                                    g.excess_d50_lo90, g.excess_d50_hi90, g.excess_z50, g.raw_d50, g.P_excess)])
           for c, g in fq[fq.cluster.isin(['S', 'D'])].groupby('cluster')],
    front_cols=['a_d', 'b_d', 'M_cut', 'n_obs', 'n_bg_exp', 'O_over_E', 'excess_d50', 'lo90', 'hi90', 'excess_z50', 'raw_d50', 'P_excess'],
    frac_S=[[r(a, 2), int(n), r(v, 3)] for a, n, v in zip(fq[fq.cluster == 'frac_nearer_S'].a_d, fq[fq.cluster == 'frac_nearer_S'].n_obs, fq[fq.cluster == 'frac_nearer_S'].frac_nearer_S)],
    synthetic=syn.groupby(['cluster', 'a_d'])[['raw_d50', 'excess_d50']].median().round(2).reset_index().values.tolist(),
    events=[[r(t, 4), r(dd, 3), r(la), r(lo), r(z, 1), r(m, 2), c, r(a, 2), r(d64, 1), bool(am)] for t, dd, la, lo, z, m, c, a, d64, am in
            zip(ea.yr, ea.dt_d, ea.latitude, ea.longitude, ea.depth, ea.mag, ea.clu, ea.along, ea.d64, ea.after_M64)],
    events_cols=['yr', 'dt_d', 'lat', 'lon', 'depth', 'mag', 'cluster', 'along_km', 'dist_M64_km', 'after_M64'],
    repeaters=[dict(fam=int(f), lat=r(la), lon=r(lo), depth=r(z, 1), region=rg, new=bool(nw), first=r(fi, 4), times=[r(float(x), 4) for x in str(ts).split(';')],
                    mags=[r(float(x), 2) for x in str(ms).split(';')], slip_mm=r(sl, 1), d64=r(d64, 1), dD=r(dD, 1))
               for f, la, lo, z, rg, nw, fi, ts, ms, sl, d64, dD in zip(ra.fam, ra.lat, ra.lon, ra.depth, ra.region, ra.new, ra['first'], ra.times, ra.mags,
                                                                       ra.slip_nj_mm_window, ra.d64, ra.dD)],
    leadin=lead.to_dict('records'), m64_monthly=zm.values.tolist(), summary=S2))
print('done')
# ---------------- radiate (sci_radiate.py): triggered earthquakes and repeaters after the doublet and the M6.4
P3 = f'{R}/data/sci/radiate'
rb = pd.read_csv(f'{P3}/bins.csv'); rs = pd.read_csv(f'{P3}/synthetic.csv'); ro = pd.read_csv(f'{P3}/repeaters_obs_exp.csv')
rg = pd.read_csv(f'{P3}/background.csv'); re_ = pd.read_csv(f'{P3}/events.csv'); S3 = json.load(open(f'{P3}/summary.json'))
rad = {}
for c in ('doublet', 'M6.4'):
    e = re_[re_.case == c]
    rad[c] = dict(bins=rb[rb.case == c].to_dict('records'), synth=rs[rs.case == c].to_dict('records'),
                  reps=ro[ro.case == c].to_dict('records'), bg=rg[rg.case == c].to_dict('records'),
                  jump=S3[f'{c}_jump'], rup=S3.get(f'{c}_rupture_half_lengths_km', {}),
                  ev=[[k_, r(t, 4), r(d, 2), r(m, 2)] for k_, t, d, m in zip(e.cls, e.dt_d, e.d, e.mag)])
for c in ('doublet', 'M6.4'):
    e = re_[(re_.case == c) & re_.cls.isin(['non', 'rep_existing', 'rep_new']) & (re_.dt_d <= S3[f'{c}_jump']['end_d'])]
    rad[c]['ev_map'] = [[k_, r(t, 4), r(la), r(lo), r(z, 1), r(m, 2)] for k_, t, la, lo, z, m in zip(e.cls, e.dt_d, e.lat, e.lon, e.depth, e.mag)]
ffm = sh.read_fsp(f'{R}/data/faults/ffm/nc73821036_complete_inversion.fsp')
rad['M6.4']['ffm'] = [[r(a), r(b), r(z, 1), r(sl, 2)] for a, b, z, sl in zip(ffm.lat, ffm.lon, ffm.z, ffm.slip_m)]
rad['M5.12'] = dict(reps=ro[ro.case == 'M5.12'].to_dict('records'))
rad['pushed'] = S3['pushed_repeats']; rad['ffm'] = dict(n=S3['ffm_M64_subfaults_used'], z=S3['ffm_M64_depth_range'])
dump('radiate', rad)
