"""Export compact JSON for the interactive slip atlas (web/slip_atlas/) from the reviewed product data/sci/slip_history/ and the ComCat
catalog. No new science. Usage: python -I scripts/make_slip_atlas_web.py"""
import glob, json, os
import numpy as np, pandas as pd
R = '/home/seismic/LFE'; D = f'{R}/data/sci/slip_history'; O = f'{R}/web/slip_atlas/data'; os.makedirs(O, exist_ok=True)
UNITS = ['Far_west', 'MFZ_M7', 'North_2014', 'Gorda_offshore', 'MFZ_E_shallow', 'MFZ_E_upper', 'MFZ_E_lower', 'MFZ_E_deep', 'Offshore_S',
         'Petrolia_TJ_land', 'Land_N', 'Land_E']
UI = {u: k for k, u in enumerate(UNITS)}
def dyr(t):
    t = pd.to_datetime(pd.Series(t), utc=True).dt.tz_localize(None); return np.asarray(1970 + (t - pd.Timestamp('1970-01-01')) / pd.Timedelta(days=365.25))
def dump(name, obj):
    s = json.dumps(obj, separators=(',', ':')); open(f'{O}/{name}.json', 'w').write(s); print(name, len(s) // 1024, 'KB')
# catalog (ComCat, 2008+, all magnitudes, as in the product)
C = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{R}/data/faults/cat_ext/comcat_*.csv'))], ignore_index=True).drop_duplicates('id')
C['yr'] = dyr(C.time); C = C[(C.yr >= 2008.0) & C.mag.notna()].sort_values('yr')
dump('catalog', [[round(t, 5), round(la, 3), round(lo, 3), round(z, 1), round(m, 1), i] for t, la, lo, z, m, i in zip(C.yr, C.latitude, C.longitude, C.depth, C.mag, C.id)])   # + ComCat event id
Q = C[C.mag >= 5.0]   # user 2026-11-30: stars for M >= 5 (was 5.5)
dump('quakes', [[round(t, 5), round(la, 3), round(lo, 3), round(z, 1), round(m, 2), i, f'{pd.Timestamp(tt):%Y-%m-%d} M{m:.1f}'] for t, la, lo, z, m, i, tt in
                zip(Q.yr, Q.latitude, Q.longitude, Q.depth, Q.mag, Q.id, pd.to_datetime(Q.time, utc=True).dt.tz_localize(None))])
# repeater events (allM version: every family event; rep = 2nd+ event after the < 1 d chain rule) + mc flag
E = pd.read_csv(f'{D}/events.csv'); A = E[E.version == 'allM'].sort_values('yr')
mc = set(zip(E[E.version == 'mc'].EventID, E[E.version == 'mc'].rep))
dump('repeaters', [[round(t, 5), round(la, 3), round(lo, 3), round(z, 1), round(m, 2), int(f), int(r), round(s * 10, 1), UI[u], int((e, True) in mc), int(e)]
                   for t, la, lo, z, m, f, r, s, u, e in zip(A.yr, A.Latitude, A.Longitude, A.depth, A.Magnitude, A.fam, A.rep, A.slip_nj_cm, A.unit, A.EventID)])   # + NCEDC EventID
F = pd.read_csv(f'{D}/families.csv', index_col=0); F = F[F.n_allM >= 2]
dump('families', [[int(f), round(r.Latitude, 3), round(r.Longitude, 3), round(r.depth, 1), UI[r.unit], int(r.n_allM), round(r.t_first_allM, 4),
                   round(r.t_last_allM, 4), int(bool(r.born_after_quake)), int(bool(r.burst)), round(r.Mmed, 2)] for f, r in F.iterrows()])
# monthly cumulative repeat slip per family (mc, all) per unit + seismic moment (all units) + LFE network monthly count
U = pd.read_csv(f'{D}/unit_monthly.csv'); U = U[(U.version == 'mc') & (U.variant == 'all')]
months = sorted(U.month.unique()); mt = [round(pd.Period(m).start_time.year + (pd.Period(m).start_time.dayofyear - 1) / 365.25, 4) for m in months]
cum = {u: [None if pd.isna(v) else round(v, 1) for v in U[U.unit == u].set_index('month').cum_slip_per_fam_mm.reindex(months)] for u in UNITS if (U[U.unit == u].n_fam > 0).any()}
nf = {u: int(U[U.unit == u].n_fam.iloc[0]) for u in cum}
S = pd.read_csv(f'{D}/seismic_monthly.csv'); S['m0'] = S.m0_background + S.m0_mainshock; m0 = S.groupby('month').m0.sum().reindex(months).fillna(0)
L = pd.read_csv(f'{D}/lfe_network_monthly.csv').set_index('month').n.reindex(months)
dump('monthly', dict(t=mt, months=months, cum=cum, nfam=nf, m0=[float(f'{v:.3e}') for v in m0], lfe=[None if pd.isna(v) else int(v) for v in L]))
# finite-fault slip (subfaults with > 5 % of max slip)
ff = {}
for qid, fn in (('nc73821036', 'nc73821036_complete_inversion.fsp'), ('nc75095651', 'nc75095651_complete_inversion.fsp')):
    d = np.loadtxt(f'{R}/data/faults/ffm/{fn}', comments='%'); d = d[d[:, 5] > 0.05 * d[:, 5].max()]
    ff[qid] = [[round(a, 3), round(b, 3), round(s, 2), round(z, 1)] for a, b, s, z in d[:, [0, 1, 5, 4]]]
dump('ffm', ff)
# LFE families
LF = pd.read_csv(f'{R}/data/families/shelly_family_locations.csv')
dump('lfe', [[int(i), round(a, 3), round(b, 3), round(z, 1)] for i, a, b, z in zip(LF.idnum, LF.lat, LF.lon, LF.depth_km)])
# faults (Qfaults, decimated) + coastline
lines = []
for f in glob.glob(f'{R}/data/faults/qf_*_mtj.csv'):
    q = pd.read_csv(f)
    for _, g in q.groupby(['fid', 'part']):
        xy = g[['lon', 'lat']].values
        if len(xy) > 4: xy = np.vstack([xy[::3], xy[-1:]])
        lines.append([[round(x, 3), round(y, 3)] for x, y in xy])
dump('faults', lines)
# Slab2 (Hayes et al. 2018) plate-interface depth, as mesh lines (every 0.1 deg lat and every 0.2 deg lon) for the 3-D view
sl = pd.read_csv(f'{R}/data/slab/cas_slab2_dep_02.24.18.xyz', header=None, names=['lon', 'lat', 'dep']).dropna()
sl['lon'] = sl.lon - 360; sl = sl[(sl.lat >= 39.5) & (sl.lat <= 41.5) & (sl.lon >= -127.5) & (sl.lon <= -123.0)]
sl['z'] = -sl.dep; mesh = []
for la, g in sl[np.isclose((sl.lat * 10) % 1, 0, atol=1e-6)].groupby('lat'):
    g = g.sort_values('lon'); mesh.append([[round(x, 2), round(la, 2), round(z, 1)] for x, z in zip(g.lon, g.z)])
for lo, g in sl[np.isclose((sl.lon * 5) % 1, 0, atol=1e-6) | np.isclose((sl.lon * 5) % 1, 1, atol=1e-6)].groupby('lon'):
    g = g.sort_values('lat'); mesh.append([[round(lo, 2), round(y, 2), round(z, 1)] for y, z in zip(g.lat, g.z)])
dump('slab', mesh)
# ---------------- plate structure (Shelly et al. 2026 Science; McCrory et al. 2012; Furlong et al. 2024)
# (a) Mendocino transform trace offshore, seismicity-defined: median latitude of M >= 1.5 events, depth < 35 km, 40.15-40.55 N, per 0.25 deg lon bin
cc = C[(C.mag >= 1.5) & (C.depth < 35) & (C.latitude > 40.15) & (C.latitude < 40.55)]
mfz = []
for lo in np.arange(-127.25, -124.49, 0.25):
    g = cc[(cc.longitude >= lo - 0.125) & (cc.longitude < lo + 0.125)]
    if len(g) >= 10: mfz.append([round(lo, 3), round(float(g.latitude.median()), 3)])
# (b) eastward extension under land: from the coast end of the MFZ trace through the LFE-array centroid (Shelly et al. 2026: LFEs on an
#     eastward extension of the Mendocino transform), continued along the same bearing to 123.0 W (schematic beyond the LFE array)
LFc = LF[['lat', 'lon', 'depth_km']].mean(); p0 = np.array(mfz[-1]); p1 = np.array([LFc.lon, LFc.lat])
k = np.cos(np.radians(40.2)); d = (p1 - p0); brg = np.degrees(np.arctan2(d[0] * k, d[1])) % 360
ext = [[round(float(x), 3), round(float(y), 3)] for x, y in (p1, p0 + d * ((-123.0 - p0[0]) / d[0]))]
edge = mfz + ext
print(f'Gorda southern edge: {len(mfz)} MFZ points, bearing coast->LFE centroid {brg:.0f} deg (Shelly strike 293/113)')
# (c) LFE fault plane: strike 293, dip 45 NNE, 22-31 km, +-9 km along strike around the LFE centroid
def offs(lat, lon, de_km, dn_km): return [round(lon + de_km / (111.2 * np.cos(np.radians(lat))), 4), round(lat + dn_km / 111.2, 4)]
sv = np.array([np.sin(np.radians(293)), np.cos(np.radians(293))]); dv = np.array([np.sin(np.radians(23)), np.cos(np.radians(23))])
plane = []
for a_, z_ in ((-9, 22), (9, 22), (9, 31), (-9, 31)):
    h = (z_ - LFc.depth_km) / np.tan(np.radians(45)); e_, n_ = a_ * sv + h * dv
    plane.append(offs(LFc.lat, LFc.lon, e_, n_) + [z_])
# (d) McCrory et al. (2012) modelled interface, 0.083 deg grid; class Gorda (north of the edge) / Pioneer (south of it)
mc_ = pd.read_csv(f'{R}/data/slab/mccrory/DS633_Data/DS633_ASCII_GIS_Data/Modeled_slab_XYZ_Grid_GCS_WGS84.txt')
mc_ = mc_[(mc_.Latitude >= 39.5) & (mc_.Latitude <= 41.5) & (mc_.Longitude >= -127.5) & (mc_.Longitude <= -123.0)].copy()
ex = np.array(edge); mc_['edge_lat'] = np.interp(mc_.Longitude, ex[:, 0], ex[:, 1]); mc_['g'] = (mc_.Latitude > mc_.edge_lat).astype(int)
rows = []
for la, g in mc_.groupby(mc_.Latitude.round(4)):
    g = g.sort_values('Longitude'); rows.append([[round(x, 3), round(la, 3), round(-z, 1), int(c_)] for x, z, c_ in zip(g.Longitude, g.Depth_km, g.g)])
for lo, g in mc_.groupby(mc_.Longitude.round(4)):
    g = g.sort_values('Latitude'); rows.append([[round(lo, 3), round(y, 3), round(-z, 1), int(c_)] for y, z, c_ in zip(g.Latitude, g.Depth_km, g.g)])
# (e) Furlong et al. (2024) P-velocity slices (pm model), every 2nd node
vp = pd.read_csv(f'{R}/data/velocity/furlong2024/pm.llzv.gz', sep=r'\s+', header=None, names=['lon', 'lat', 'z', 'v'])
sl_ = {}
for z in (10.25, 17.25, 22.25, 27.25):
    q = vp[np.isclose(vp.z, z) & (vp.lon >= -127.5) & (vp.lon <= -123.0) & (vp.lat >= 39.5) & (vp.lat <= 41.5)].copy()
    # the Furlong mesh is rotated (not regular in lon/lat): average its nodes onto a regular 0.05 deg grid
    q['ix'] = np.floor((q.lon + 127.5) / 0.05).astype(int); q['iy'] = np.floor((q.lat - 39.5) / 0.05).astype(int)
    g = q.groupby(['ix', 'iy']).v.mean().reset_index()
    sl_[str(z)] = [[round(-127.5 + (i + 0.5) * 0.05, 3), round(39.5 + (j + 0.5) * 0.05, 3), round(v, 2)] for i, j, v in zip(g.ix, g.iy, g.v)]
dump('structure', dict(mfz=mfz, edge=edge, lfe_plane=plane, mccrory=rows, vp=sl_, vp_step=[0.05, 0.05],
     lfe_centroid=[round(LFc.lon, 4), round(LFc.lat, 4), round(LFc.depth_km, 1)]))
# ---------------- v2 (three.js) surfaces: McCrory grid as a regular lon/lat matrix with Gorda/Pioneer class, 10 km contours, 3-D edge line
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.interpolate import griddata
gl = np.sort(mc_.Longitude.round(4).unique()); ga = np.sort(mc_.Latitude.round(4).unique())
Z = mc_.assign(lo=mc_.Longitude.round(4), la=mc_.Latitude.round(4)).pivot_table(index='la', columns='lo', values='Depth_km').reindex(index=ga, columns=gl)
K = mc_.assign(lo=mc_.Longitude.round(4), la=mc_.Latitude.round(4)).pivot_table(index='la', columns='lo', values='g').reindex(index=ga, columns=gl)
depth = -Z.values                                     # positive km
cs = plt.contour(gl, ga, np.where(np.isfinite(depth), depth, np.nan), levels=np.arange(10, 61, 10)); cont = []
for lev, segs in zip(cs.levels, cs.allsegs):
    for sg in segs:
        if len(sg) > 1: cont.append([[round(float(x), 3), round(float(y), 3), float(lev)] for x, y in sg])
plt.close('all')
pts = np.c_[mc_.Longitude, mc_.Latitude]; e3 = []
for (x0_, y0_), (x1_, y1_) in zip(edge[:-1], edge[1:]):
    n_ = max(2, int(np.hypot((x1_ - x0_) * 84.7, (y1_ - y0_) * 111.2) / 2))
    for f in np.linspace(0, 1, n_, endpoint=False):
        x, y = x0_ + f * (x1_ - x0_), y0_ + f * (y1_ - y0_); z = griddata(pts, -mc_.Depth_km.values, (x, y), method='linear')
        e3.append([round(x, 3), round(y, 3), None if not np.isfinite(z) else round(float(z), 1)])
S2 = json.load(open(f'{O}/structure.json'))
S2.update(mc_grid=dict(lons=[float(v) for v in gl], lats=[float(v) for v in ga],
                       depth=[[None if not np.isfinite(v) else round(float(v), 2) for v in row] for row in depth],
                       cls=[[None if not np.isfinite(v) else int(v) for v in row] for row in K.values]),
          contours=cont, edge3d=e3)
S2.pop('mccrory', None); dump('structure', S2)
print('grid', depth.shape, 'contours', len(cont), 'edge3d', len(e3), 'edge pts with depth', sum(p[2] is not None for p in e3))
# ---------------- LFE daily counts per family (merged catalog, v1-only events removed, 2009-01-01 .. 2026-06-30), for LFE on/off animation
Lc = pd.read_csv(f'{R}/data/merged/LFEcat_MTJ_merged_v1v2.csv', usecols=['time_utc', 'idnum', 'source'])
Lc = Lc[Lc.source != 'v1_only']; Lc['t'] = pd.to_datetime(Lc.time_utc); Lc = Lc[(Lc.t >= '2009-01-01') & (Lc.t < '2026-07-01')]
d0 = pd.Timestamp('2009-01-01'); nd = (pd.Timestamp('2026-07-01') - d0).days; Lc['d'] = (Lc.t - d0).dt.days
fams = sorted(LF.idnum.astype(int)); cnt = np.zeros((len(fams), nd), int)
for k, f in enumerate(fams):
    np.add.at(cnt[k], Lc[Lc.idnum == f].d.values, 1)
b0, b1 = (pd.Timestamp('2012-01-01') - d0).days, (pd.Timestamp('2024-12-01') - d0).days
mean = [round(float(cnt[k, b0:b1].mean()), 3) for k in range(len(fams))]
start_yr = 1970 + (d0 - pd.Timestamp('1970-01-01')) / pd.Timedelta(days=365.25)
dump('lfe_daily', dict(start='2009-01-01', start_yr=round(start_yr, 6), ndays=nd, fam=fams, mean=mean,
                       counts=[''.join(np.base_repr(min(int(v), 35), 36) for v in row) for row in cnt]))   # one base-36 char per day (capped at 35)
print('LFE daily: families', len(fams), 'days', nd, 'events', int(cnt.sum()), 'max/day', int(cnt.max()), 'days capped', int((cnt > 35).sum()))
# ---------------- schematic down-dip fault surfaces (assumed geometry; USGS Qfaults gives surface traces + dip direction only)
# depth = local 90 % depth of onshore crustal seismicity (events > 3 km above the McCrory interface, 2008-2026): 22 km S of 40.2 N,
# 17 km 40.2-40.6 N, 17.5 km N of 40.6 N; never deeper than 1 km above the McCrory interface. Dip: right-lateral 88 deg (toward the mapped
# dip direction if one is given, else vertical), thrust/reverse 30 deg, normal 60 deg. Unspecified sense and the Cascadia deformation front skipped.
Qf = pd.read_csv(f'{R}/data/faults/qf_Qfaults_US_Database_mtj.csv')
AZ = {'N': 0, 'NE': 45, 'E': 90, 'SE': 135, 'S': 180, 'SW': 225, 'W': 270, 'NW': 315}
slab_at = lambda lo, la: griddata(np.c_[mc_.Longitude, mc_.Latitude], -mc_.Depth_km.values, (lo, la), method='linear')
zbot_at = lambda la: 22.0 if la < 40.2 else (17.0 if la < 40.6 else 17.5)
surf = []
for (fid, part), g in Qf.groupby(['fid', 'part']):
    sense, name, dd = str(g.slip_sense.iloc[0]), str(g.fault_name.iloc[0]), str(g.dip_direct.iloc[0])
    if 'Cascadia' in name or sense not in ('Right lateral', 'Thrust', 'Reverse', 'Normal') or len(g) < 2: continue
    dip = 88.0 if sense == 'Right lateral' else (60.0 if sense == 'Normal' else 30.0)
    az = AZ.get(dd, 45.0 if sense in ('Thrust', 'Reverse') else None)
    xy = g[['lon', 'lat']].values
    if len(xy) > 4: xy = np.vstack([xy[::3], xy[-1:]])
    row = []
    for lo, la in xy:
        zb = zbot_at(la); sz = slab_at(lo, la)
        if np.isfinite(sz): zb = min(zb, float(sz) - 1.0)
        if zb < 2: zb = 2.0
        h = 0.0 if az is None or dip >= 89.9 else zb / np.tan(np.radians(dip))
        de, dn = (h * np.sin(np.radians(az)), h * np.cos(np.radians(az))) if az is not None else (0.0, 0.0)
        row.append([round(lo, 3), round(la, 3), round(lo + de / (111.2 * np.cos(np.radians(la))), 3), round(la + dn / 111.2, 3), round(zb, 1)])
    surf.append([{'Right lateral': 0, 'Thrust': 1, 'Reverse': 1, 'Normal': 2}[sense], name, row])
S3 = json.load(open(f'{O}/structure.json')); S3['fault_surfaces'] = surf; dump('structure', S3)
print('fault surfaces', len(surf), {k: sum(1 for s in surf if s[0] == k) for k in (0, 1, 2)})
# ---------------- fault display v2 (Fable design advice): 9 merged major zones with one centreline each + all traces tagged by slip sense
ZONES = [('Bartlett Springs fault system', 'Bartlett Springs', 0), ('Maacama fault zone', 'Maacama', 0), ('Garberville-Briceland fault zone', 'Garberville', 0),
         ('Eaton Roughs fault zone', 'Eaton Roughs', 0), ('Grogan fault', 'Grogan', 0), ('Little Salmon fault zone', 'Little Salmon', 1),
         ('Mad River fault zone', 'Mad River', 1), ('Bald Mountain-Big Lagoon fault zone', 'Big Lagoon', 1), ('King Range thrust zone', 'King Range', 1)]
zinfo = []
for full, short, kind in ZONES:
    g = Qf[Qf.fault_name == full]; lo0, la0 = g.lon.mean(), g.lat.mean(); kx = 111.2 * np.cos(np.radians(la0))
    P_ = np.c_[(g.lon - lo0) * kx, (g.lat - la0) * 111.2]; w_, v_ = np.linalg.eigh(np.cov(P_.T)); ax_ = v_[:, 1]
    if ax_[1] < 0: ax_ = -ax_                                                     # axis points north-ish
    nrm = np.array([-ax_[1], ax_[0]]); s_ = P_ @ ax_; u_ = P_ @ nrm
    bins = np.arange(s_.min(), s_.max() + 5, 5.0); cl = []
    for b0 in bins[:-1]:
        m = (s_ >= b0) & (s_ < b0 + 5)
        if m.sum() >= 3: cl.append([b0 + 2.5, float(np.median(u_[m]))])
    cl = np.array(cl); cl[:, 1] = np.convolve(np.pad(cl[:, 1], 1, mode='edge'), np.ones(3) / 3, mode='valid')
    xy = cl[:, :1] * ax_ + cl[:, 1:2] * nrm; lon_ = lo0 + xy[:, 0] / kx; lat_ = la0 + xy[:, 1] / 111.2
    dip = 88.0 if kind == 0 else 30.0; az = None if kind == 0 else 45.0          # thrusts dip NE as mapped (King Range: assumed NE)
    top, bot = [], []
    for lo, la in zip(lon_, lat_):
        zb = zbot_at(la); sz = slab_at(lo, la)
        if np.isfinite(sz): zb = min(zb, float(sz) - 1.0)
        zb = max(zb, 2.0); h = 0.0 if az is None else zb / np.tan(np.radians(dip))
        top.append([round(float(lo), 4), round(float(la), 4)])
        bot.append([round(float(lo + h * np.sin(np.radians(az)) / (111.2 * np.cos(np.radians(la)))) if az is not None else round(float(lo), 4), 4),
                    round(float(la + h * np.cos(np.radians(az)) / 111.2) if az is not None else round(float(la), 4), 4), round(zb, 1)])
    zinfo.append(dict(name=short, full=full, kind=kind, dip=dip, top=top, bot=bot))
    print(f'{short:16s} centreline {len(top)} pts, {np.ptp(cl[:, 0]):.0f} km long, base depth {min(b[2] for b in bot):.0f}-{max(b[2] for b in bot):.0f} km')
zidx = {z['full']: k for k, z in enumerate(zinfo)}
SENSE = {'Right lateral': 0, 'Thrust': 1, 'Reverse': 1, 'Normal': 2}
tr = []
for (fid, part), g in Qf.groupby(['fid', 'part']):
    xy = g[['lon', 'lat']].values
    if len(xy) > 4: xy = np.vstack([xy[::2], xy[-1:]])
    nm = str(g.fault_name.iloc[0]); tr.append([SENSE.get(str(g.slip_sense.iloc[0]), 3), zidx.get(nm, -1), [[round(a, 3), round(b, 3)] for a, b in xy]])
S4 = json.load(open(f'{O}/structure.json')); S4['fault_zones'] = zinfo; S4['fault_traces'] = tr; S4.pop('fault_surfaces', None); dump('structure', S4)
