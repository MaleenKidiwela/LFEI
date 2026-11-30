#!/usr/bin/env python3
"""Stage 2 of plans/repeater_timelapse_inversion_plan_v2.md: 3-D P/S rays (Furlong 2024, PyKonal, reciprocity: source
at the station) from every repeater family's median hypocentre (fixed_95 and fixed_90 families) to the 56 stations.
Per ray: travel time in each cell of a fine bookkeeping grid (10 km x 10 km x 5 km in the TM frame), so blocks can be
re-drawn later without re-tracing.
Grid / velocity extension as scripts/sci_repeaters_tt3d.py (0.5 km, nearest-edge outside the model, depth -3..45 km).
Output data/sci/repeater_4d/rays_cells.parquet: fam_set, family, sta, phase, ix, iy, iz, t_s (s in the cell);
rays_summary.parquet: fam_set, family, sta, phase, T_ray_s (sum over cells), T_eik_s (eikonal time), n_pts.
Usage: python -I scripts/sci_repeater_4d_rays.py [procs]
"""
import os
import sys
from multiprocessing import Pool

import numpy as np
np.infty = np.inf   # pykonal 0.4.1 uses np.infty (removed in NumPy 2)
import pandas as pd
import pykonal
from pyproj import Transformer
from scipy.interpolate import RegularGridInterpolator

ROOT = '/home/seismic/LFE'
sys.path.insert(0, f'{ROOT}/scripts')
from fig_repeater_raypaths_3d import load_model, TM          # noqa: E402

OUT = os.environ.get('R4D_OUT', f'{ROOT}/data/sci/repeater_4d')
D = 0.5
CELL = (10.0, 10.0, 5.0)     # km bookkeeping grid
_G = {}


def solve(args):
    name, ph, src = args
    g = _G['grid']
    s = pykonal.solver.PointSourceSolver(coord_sys='cartesian')
    s.velocity.min_coords = g['x0'], g['y0'], g['z0']
    s.velocity.node_intervals = D, D, D
    s.velocity.npts = len(g['gx']), len(g['gy']), len(g['gz'])
    s.velocity.values = _G['vel'][ph]
    s.src_loc = np.array(src)
    s.solve()
    ftt = RegularGridInterpolator((g['gx'], g['gy'], g['gz']), s.tt.values)
    fv = RegularGridInterpolator((g['gx'], g['gy'], g['gz']), _G['vel'][ph])
    cells, summ = [], []
    for (fs, fam), h in _G['hypo'].items():
        r = np.asarray(s.trace_ray(np.array(h)), float)          # from hypocentre toward the station
        if len(r) < 2:
            continue
        seg = np.diff(r, axis=0)
        L = np.linalg.norm(seg, axis=1)
        mid = 0.5 * (r[1:] + r[:-1])
        lo, hi = np.array([g['gx'][0], g['gy'][0], g['gz'][0]]), np.array([g['gx'][-1], g['gy'][-1], g['gz'][-1]])
        t = L / fv(np.clip(mid, lo, hi))
        ix = np.floor(mid[:, 0] / CELL[0]).astype(int)
        iy = np.floor(mid[:, 1] / CELL[1]).astype(int)
        iz = np.floor(np.clip(mid[:, 2], 0, None) / CELL[2]).astype(int)
        k = pd.DataFrame(dict(ix=ix, iy=iy, iz=iz, t_s=t)).groupby(['ix', 'iy', 'iz'], as_index=False).t_s.sum()
        cells.append(k.assign(fam_set=fs, family=fam))
        summ.append((fs, fam, t.sum(), float(ftt(np.clip(h, lo, hi))[0]), len(r)))
    C = pd.concat(cells, ignore_index=True).assign(sta=name, phase=ph.upper())
    S = pd.DataFrame(summ, columns=['fam_set', 'family', 'T_ray_s', 'T_eik_s', 'n_pts']).assign(sta=name, phase=ph.upper())
    return C, S


def main():
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    os.makedirs(OUT, exist_ok=True)
    tr = Transformer.from_crs('EPSG:4326', TM, always_xy=True)
    C = pd.read_csv(f'{ROOT}/data/sci/repeaters_2008_2026/clusters.csv')
    C['x'], C['y'] = tr.transform(C.Longitude.values, C.Latitude.values)
    hypo = {}
    for fs in ('fixed_95', 'fixed_90'):
        g = C[C[fs] >= 0].groupby(fs)[['x', 'y', 'depth']].median()
        for fam, r in g.iterrows():
            hypo[(fs, int(fam))] = (r.x, r.y, min(r.depth, 44.9))
    T = np.load(f'{ROOT}/data/sci/repeaters_2008_2026/tt3d.npz', allow_pickle=True)   # our own file
    # station coordinates: same as tt3d (recompute from inventories)
    inv = []
    for f in ('cha_ncedc.txt', 'cha_iris.txt'):
        x = pd.read_csv(f'{ROOT}/data/sci/repeater_stations/{f}', sep='|', dtype=str)
        x.columns = [k.strip().lstrip('#').strip() for k in x.columns]
        inv.append(x)
    inv = pd.concat(inv)
    inv['station'] = inv.Network + '.' + inv.Station
    st = pd.DataFrame(dict(station=T['sta']))
    meta = inv.groupby('station').agg(lat=('Latitude', lambda v: v.astype(float).median()),
                                      lon=('Longitude', lambda v: v.astype(float).median()),
                                      elev=('Elevation', lambda v: v.astype(float).median()),
                                      dep=('Depth', lambda v: v.astype(float).max()))
    st = st.join(meta, on='station')
    st['x'], st['y'] = tr.transform(st.lon.values, st.lat.values)
    st['z'] = -st.elev / 1000 + st.dep / 1000
    hx = np.array([h[0] for h in hypo.values()]); hy = np.array([h[1] for h in hypo.values()])
    x0 = np.floor((min(hx.min(), st.x.min()) - 10) / D) * D; x1 = np.ceil((max(hx.max(), st.x.max()) + 10) / D) * D
    y0 = np.floor((min(hy.min(), st.y.min()) - 10) / D) * D; y1 = np.ceil((max(hy.max(), st.y.max()) + 10) / D) * D
    z0, z1 = -3.0, 45.0
    gx, gy, gz = np.arange(x0, x1 + D / 2, D), np.arange(y0, y1 + D / 2, D), np.arange(z0, z1 + D / 2, D)
    X, Y, Z = np.meshgrid(gx, gy, gz, indexing='ij')
    vel = {}
    for ph in ('p', 's'):
        xs, ys, zs, cube = load_model(ph)
        pts = np.c_[np.clip(X.ravel(), xs[0], xs[-1]), np.clip(Y.ravel(), ys[0], ys[-1]), np.clip(Z.ravel(), zs[0], zs[-1])]
        vel[ph] = RegularGridInterpolator((xs, ys, zs), cube)(pts).reshape(X.shape)
    del X, Y, Z
    _G.update(grid=dict(x0=x0, y0=y0, z0=z0, gx=gx, gy=gy, gz=gz), vel=vel, hypo=hypo)
    print(f'grid {len(gx)}x{len(gy)}x{len(gz)}; {len(hypo)} family hypocentres; {len(st)} stations', flush=True)
    jobs = [(r.station, ph, (r.x, r.y, r.z)) for r in st.itertuples() for ph in ('p', 's')]
    Cs, Ss = [], []
    with Pool(procs) as p:
        for c, s in p.imap_unordered(solve, jobs):
            Cs.append(c); Ss.append(s)
            print('done', s.sta.iloc[0], s.phase.iloc[0], flush=True)
    Cc = pd.concat(Cs, ignore_index=True)
    Sc = pd.concat(Ss, ignore_index=True)
    # cell-centre lon/lat for block definitions
    inv_tr = Transformer.from_crs(TM, 'EPSG:4326', always_xy=True)
    lon, lat = inv_tr.transform((Cc.ix.values + 0.5) * CELL[0], (Cc.iy.values + 0.5) * CELL[1])
    Cc['lon'], Cc['lat'], Cc['zc'] = lon, lat, (Cc.iz.values + 0.5) * CELL[2]
    Cc.to_parquet(f'{OUT}/rays_cells.parquet')
    Sc.to_parquet(f'{OUT}/rays_summary.parquet')
    rel = (Sc.T_ray_s - Sc.T_eik_s) / Sc.T_eik_s
    print('ray-integrated / eikonal time - 1: median', round(rel.median(), 4), ' 5/95 %', np.percentile(rel, [5, 95]).round(4))
    for ph in ('P', 'S'):
        q = Cc[Cc.phase == ph]
        tot = q.t_s.sum()
        print(ph, 'fraction of ray time by depth:', (q.groupby(pd.cut(q.zc, [0, 5, 10, 15, 20, 25, 30, 50])).t_s.sum() / tot).round(3).to_dict())


if __name__ == '__main__':
    main()
