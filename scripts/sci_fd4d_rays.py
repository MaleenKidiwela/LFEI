#!/usr/bin/env python3
"""Ferndale time-lapse Vp/Vs tomography (plans/ferndale_timelapse_vpvs_plan.md), stage 1: 3-D eikonal rays.
Events: hypoDD relocations data/sci/ferndale_hypodd/run_main/reloc.csv (fixed); picks: data/sci/ferndale_hypodd/run/pick_table.csv
(<= MAXD km). Reference model: Furlong et al. (2024) 3-D Vp; Vs = Vp / VPVS (default 1.78, as hypoDD) or the Furlong 3-D Vs (--vs furlong).
PyKonal by reciprocity (source at each station, z = -elevation), 0.5 km grid in the model's TM frame (as scripts/sci_repeater_4d_rays.py).
Per pick: eikonal time T_eik, gradient of T at the hypocentre (s/km, TM x/y/z; for location partials), and the ray's time in 1-km
bookkeeping cells in FAULT coordinates (x along az of the fitted trace, y across, z depth; cells (floor(x), floor(y), floor(z))).
Outputs data/sci/ferndale_4d/{rays_cells.parquet, rays_summary.parquet, obs.parquet}.
Usage: python -I scripts/sci_fd4d_rays.py [procs] [--vs ratio|furlong] [--vpvs 1.78] [--maxd 100] [--test N]"""
import os, sys, argparse
from multiprocessing import Pool
import numpy as np
np.infty = np.inf                     # pykonal 0.4.1 uses np.infty
import pandas as pd
import pykonal
from pyproj import Transformer
from scipy.interpolate import RegularGridInterpolator

ROOT = '/home/seismic/LFE'
sys.path.insert(0, f'{ROOT}/scripts')
from fig_repeater_raypaths_3d import load_model, TM          # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument('procs', nargs='?', type=int, default=12)
ap.add_argument('--vs', default='ratio'); ap.add_argument('--vpvs', type=float, default=1.78); ap.add_argument('--maxd', type=float, default=100.0)
ap.add_argument('--test', type=int, default=0, help='only the N most-used stations (quick check)')
ap.add_argument('--out', default=f'{ROOT}/data/sci/ferndale_4d')
ap.add_argument('--all56', action='store_true', help='rays from EVERY event to the 56 waveform stations (cross-correlation Vp/Vs), no pick table')
ap.add_argument('--stations', nargs='*', help='explicit station list instead of the pick table: NET.STA (coordinates from data/stations/sta_*_wide.txt, '
                'code = STA) or CODE=lat,lon,elev_m; rays from EVERY event to these stations (as --all56)')
ap.add_argument('--d', type=float, default=0.5, help='eikonal grid spacing km (1.0 used for speed, user 2026-12-01)')
A = ap.parse_args()
D = A.d
_G = {}


def fault_xy_factory():
    """Fault coordinates exactly as scripts/poster_ferndale_fault_slip.py (trace fitted to the M6.4 aftershocks)."""
    src = open(f'{ROOT}/scripts/poster_ferndale_fault_slip.py').read()
    g = {}
    _argv = sys.argv; sys.argv = sys.argv[:1]
    exec(src[:src.index('Ev = pd.read_csv')], g)
    sys.argv = _argv
    return g['xy'], g['AZF']


def solve(args):
    code, ph, src = args
    g = _G['grid']
    s = pykonal.solver.PointSourceSolver(coord_sys='cartesian')
    s.velocity.min_coords = g['x0'], g['y0'], g['z0']
    s.velocity.node_intervals = D, D, D
    s.velocity.npts = len(g['gx']), len(g['gy']), len(g['gz'])
    s.velocity.values = _G['vel'][ph]
    s.src_loc = np.array(src)
    s.solve()
    lo, hi = np.array([g['gx'][0], g['gy'][0], g['gz'][0]]), np.array([g['gx'][-1], g['gy'][-1], g['gz'][-1]])
    ftt = RegularGridInterpolator((g['gx'], g['gy'], g['gz']), s.tt.values)
    fv = RegularGridInterpolator((g['gx'], g['gy'], g['gz']), _G['vel'][ph])
    cells, summ = [], []
    ev = _G['jobs'][(code, ph.upper())]
    for eid in ev:
        h = np.clip(np.array(_G['hypo'][eid]), lo + D, hi - D)
        r = np.asarray(s.trace_ray(h), float)
        if len(r) < 2:
            continue
        seg = np.diff(r, axis=0); L = np.linalg.norm(seg, axis=1); mid = 0.5 * (r[1:] + r[:-1])
        t = L / fv(np.clip(mid, lo, hi))
        fx, fy = _G['tm2fault'](mid[:, 0], mid[:, 1])
        k = pd.DataFrame(dict(ix=np.floor(fx).astype(np.int16), iy=np.floor(fy).astype(np.int16),
                              iz=np.floor(np.clip(mid[:, 2], -3, None)).astype(np.int16), t_s=t))
        k = k.groupby(['ix', 'iy', 'iz'], as_index=False).t_s.sum()
        cells.append(k.assign(eid=eid))
        e = max(0.25, D / 2)                                        # km, central differences for the location gradient
        gr = [(ftt(np.clip(h + d, lo, hi))[0] - ftt(np.clip(h - d, lo, hi))[0]) / (2 * e) for d in np.eye(3) * e]
        summ.append((eid, float(ftt(h)[0]), t.sum(), *gr, len(r)))
    C = pd.concat(cells, ignore_index=True).assign(code=code, phase=ph.upper()) if cells else pd.DataFrame()
    S = pd.DataFrame(summ, columns=['eid', 'T_eik', 'T_ray', 'dTdx', 'dTdy', 'dTdz', 'n_pts']).assign(code=code, phase=ph.upper())
    return C, S


def main():
    os.makedirs(A.out, exist_ok=True)
    xy, AZF = fault_xy_factory()
    tr = Transformer.from_crs('EPSG:4326', TM, always_xy=True); itr = Transformer.from_crs(TM, 'EPSG:4326', always_xy=True)
    _G['tm2fault'] = lambda x, y: xy(*itr.transform(x, y)[::-1])
    R = pd.read_csv(f'{ROOT}/data/sci/ferndale_hypodd/run_main/reloc.csv')
    R['ot'] = pd.to_datetime(dict(year=R.yr, month=R.mo, day=R.dy, hour=R.hr, minute=R.mi)) + pd.to_timedelta(R.sc, unit='s')
    R['X'], R['Y'] = tr.transform(R.lon.values, R.lat.values)
    P = pd.read_csv(f'{ROOT}/data/sci/ferndale_hypodd/run/pick_table.csv', usecols=['event_id', 'phase', 'pick_time', 'w', 'dist_km', 'code',
                                                                                    'slat', 'slon', 'selev', 'uncertainty_s'])
    P = P[P.event_id.isin(R.id) & (P.dist_km <= A.maxd)].copy()
    P = P.merge(R[['id', 'ot']], left_on='event_id', right_on='id')
    P['t_obs'] = (pd.to_datetime(P.pick_time) - P.ot).dt.total_seconds()
    st = P.groupby('code')[['slat', 'slon', 'selev']].median()
    if A.all56:                                                  # all events x 56 waveform stations (code = STA, as in the arrays)
        T56 = np.load(f'{ROOT}/data/sci/repeaters_2008_2026/tt3d.npz', allow_pickle=True)['sta']
        sl = []
        for fn in ('sta_ncedc', 'sta_iris', 'sta_ncedc_wide', 'sta_iris_wide'):
            d = pd.read_csv(f'{ROOT}/data/stations/{fn}.txt', sep='|', comment='#', header=None, usecols=[0, 1, 2, 3, 4], names=['net', 'sta', 'lat', 'lon', 'elev'])
            sl.append(d)
        sl = pd.concat(sl); sl['ns'] = sl.net.str.strip() + '.' + sl.sta.str.strip()
        st = sl[sl.ns.isin(T56)].groupby('ns')[['lat', 'lon', 'elev']].median().rename(columns={'lat': 'slat', 'lon': 'slon', 'elev': 'selev'})
        st.index = [i.split('.')[1] for i in st.index]
        P = pd.DataFrame([(int(e), c, ph) for c in st.index for e in R.id for ph in ('P', 'S')], columns=['event_id', 'code', 'phase'])
        print('all56 mode:', len(st), 'stations with coordinates of', len(T56), flush=True)
    if A.stations:                                               # explicit list (e.g. strong-motion stations for the cc Vp/Vs)
        sl = pd.concat([pd.read_csv(f'{ROOT}/data/stations/{fn}.txt', sep='|', comment='#', header=None, usecols=[0, 1, 2, 3, 4],
                                    names=['net', 'sta', 'lat', 'lon', 'elev'], dtype={'sta': str}) for fn in ('sta_ncedc_wide', 'sta_iris_wide')])
        sl['ns'] = sl.net.str.strip() + '.' + sl.sta.str.strip()
        rows = []
        for q in A.stations:
            if '=' in q:
                la, lo, el = map(float, q.split('=')[1].split(','))
                rows.append((q.split('=')[0], la, lo, el))
            else:
                g = sl[sl.ns == q]
                assert len(g), f'{q} not in data/stations/sta_*_wide.txt'
                rows.append((q.split('.')[1], g.lat.median(), g.lon.median(), g.elev.median()))
        st = pd.DataFrame(rows, columns=['code', 'slat', 'slon', 'selev']).set_index('code')
        P = pd.DataFrame([(int(e), c, ph) for c in st.index for e in R.id for ph in ('P', 'S')], columns=['event_id', 'code', 'phase'])
        print('station-list mode:', len(st), 'stations', flush=True)
    if A.test:
        keep = P.code.value_counts().index[:A.test]; P = P[P.code.isin(keep)]; st = st.loc[keep]
    st['X'], st['Y'] = tr.transform(st.slon.values, st.slat.values); st['Z'] = -st.selev / 1000
    _G['hypo'] = {int(r.id): (r.X, r.Y, r.depth) for r in R.itertuples()}
    _G['jobs'] = {k: sorted(set(g.event_id.astype(int))) for k, g in P.groupby(['code', 'phase'])}
    x0 = np.floor((min(R.X.min(), st.X.min()) - 10) / D) * D; x1 = np.ceil((max(R.X.max(), st.X.max()) + 10) / D) * D
    y0 = np.floor((min(R.Y.min(), st.Y.min()) - 10) / D) * D; y1 = np.ceil((max(R.Y.max(), st.Y.max()) + 10) / D) * D
    z0, z1 = -3.0, 45.0
    gx, gy, gz = np.arange(x0, x1 + D / 2, D), np.arange(y0, y1 + D / 2, D), np.arange(z0, z1 + D / 2, D)
    X, Y, Z = np.meshgrid(gx, gy, gz, indexing='ij')
    vel = {}
    xs, ys, zs, cube = load_model('p')
    pts = np.c_[np.clip(X.ravel(), xs[0], xs[-1]), np.clip(Y.ravel(), ys[0], ys[-1]), np.clip(Z.ravel(), zs[0], zs[-1])]
    vel['p'] = RegularGridInterpolator((xs, ys, zs), cube)(pts).reshape(X.shape)
    if A.vs == 'furlong':
        xs, ys, zs, cube = load_model('s')
        vel['s'] = RegularGridInterpolator((xs, ys, zs), cube)(pts).reshape(X.shape)
    else:
        vel['s'] = vel['p'] / A.vpvs
    del X, Y, Z, pts
    _G.update(grid=dict(x0=x0, y0=y0, z0=z0, gx=gx, gy=gy, gz=gz), vel=vel)
    print(f'grid {len(gx)}x{len(gy)}x{len(gz)}; {len(R)} events; {len(st)} stations; {len(P)} picks (P {int((P.phase == "P").sum())}, '
          f'S {int((P.phase == "S").sum())}); Vs {A.vs} {A.vpvs}', flush=True)
    jobs = [(c, ph, (r.X, r.Y, r.Z)) for c, r in st.iterrows() for ph in ('p', 's') if (c, ph.upper()) in _G['jobs']]
    Cs, Ss = [], []
    with Pool(A.procs) as p:
        for c, s in p.imap_unordered(solve, jobs):
            if len(c):
                Cs.append(c)
            Ss.append(s)
            print('done', s.code.iloc[0] if len(s) else '?', s.phase.iloc[0] if len(s) else '', len(s), flush=True)
    Cc = pd.concat(Cs, ignore_index=True); Sc = pd.concat(Ss, ignore_index=True)
    if A.all56 or A.stations:
        Cc.to_parquet(f'{A.out}/rays_cells.parquet'); Sc.to_parquet(f'{A.out}/rays_summary.parquet'); print('saved all-event rays'); return
    O = P[['event_id', 'code', 'phase', 't_obs', 'w', 'uncertainty_s', 'dist_km']].rename(columns={'event_id': 'eid'})
    O = O.merge(Sc, on=['eid', 'code', 'phase'], how='inner'); O['res0'] = O.t_obs - O.T_eik
    Cc.to_parquet(f'{A.out}/rays_cells.parquet'); Sc.to_parquet(f'{A.out}/rays_summary.parquet'); O.to_parquet(f'{A.out}/obs.parquet')
    rel = (Sc.T_ray - Sc.T_eik) / Sc.T_eik
    print('ray-integrated / eikonal time - 1: median', round(rel.median(), 4), ' 5/95 %', np.percentile(rel, [5, 95]).round(4))
    for ph in ('P', 'S'):
        q = O[O.phase == ph]
        print(ph, 'picks', len(q), 'residual (obs - 3-D eikonal) median %.3f s, MAD %.3f s' % (q.res0.median(), (q.res0 - q.res0.median()).abs().median()))


if __name__ == '__main__':
    main()
