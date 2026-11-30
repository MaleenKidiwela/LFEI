#!/usr/bin/env python3
"""Ray paths from every repeating-earthquake cluster to every station, traced in the Furlong et al. (2024)
3-D model (Benz 2024, doi 10.5066/P14QGYIY; same model and projection as scripts/traveltimes_3d.py).

Method: PyKonal eikonal solve with the source at each station (reciprocity) on a 0.5 km grid covering all
clusters and stations, then trace_ray from the cluster's median hypocentre back down the travel-time gradient
to the station. S and P waves (--phase).
Model edge: the model ends at lon -124.81; clusters further west sit in velocities held constant at the edge
(nearest-node extension) - flagged in the summary CSV (in_model = False).

Input : data/sci/dvv_deep_shallow/rep/clusters.csv (cl95 >= 0)   [or --clusters]
Output: data/sci/repeater_rays/rays_{phase}.npz (ray polylines, x/y/z km in model TM frame + lon/lat),
        data/sci/repeater_rays/rays_{phase}_summary.csv, figures/repeater_raypaths_3d_{phase}[_9sta].png
"""
import argparse
import os
from multiprocessing import Pool

import numpy as np
np.infty = np.inf   # pykonal 0.4.1 trace_ray uses np.infty (removed in NumPy 2)
import pandas as pd
import pykonal
from pyproj import Transformer
from scipy.interpolate import RegularGridInterpolator

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                   # noqa: E402
from matplotlib.collections import LineCollection                 # noqa: E402

ROOT = '/home/seismic/LFE'
TM = "+proj=tmerc +lon_0=-122.7 +lat_0=40.4 +k=1 +units=km +ellps=WGS84"
MODEL_DIR = f'{ROOT}/data/velocity/furlong2024'
OUT = f'{ROOT}/data/sci/repeater_rays'
USED9 = ['BK.BRIC', 'BK.HAYF', 'NC.KMPB', 'NC.KMR', 'PB.B045', 'PB.B046', 'PB.B047', 'PB.B049', 'PB.B932']
D = 0.5
_G = {}


def load_model(ph):
    tr = Transformer.from_crs('EPSG:4326', TM, always_xy=True)
    d = pd.read_csv(f'{MODEL_DIR}/{ph}m.llzv.gz', sep=r'\s+', header=None, names=['lon', 'lat', 'z', 'v'])
    x, y = tr.transform(d.lon.values, d.lat.values)
    d['x'], d['y'] = np.round(x, 1), np.round(y, 1)
    xs, ys, zs = np.unique(d.x), np.unique(d.y), np.unique(d.z)
    cube = d.set_index(['x', 'y', 'z']).v.unstack('z').reindex(
        pd.MultiIndex.from_product([xs, ys])).values.reshape(len(xs), len(ys), len(zs))
    assert np.isfinite(cube).all()
    return xs, ys, zs, cube


def solve(args):
    sta, src = args
    g = _G['grid']
    s = pykonal.solver.PointSourceSolver(coord_sys='cartesian')
    s.velocity.min_coords = g['x0'], g['y0'], g['z0']
    s.velocity.node_intervals = D, D, D
    s.velocity.npts = g['nx'], g['ny'], g['nz']
    s.velocity.values = _G['vel']
    s.src_loc = np.array(src)
    s.solve()
    rays, tts = [], []
    f = RegularGridInterpolator((g['gx'], g['gy'], g['gz']), s.tt.values)
    for h in _G['hypo']:
        r = s.trace_ray(np.array(h))
        rays.append(r.astype(np.float32))
        tts.append(float(f(h)[0]))
    return sta, rays, tts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=['s', 'p'], default='s')
    ap.add_argument('--clusters', default=f'{ROOT}/data/sci/dvv_deep_shallow/rep/clusters.csv')
    ap.add_argument('--procs', type=int, default=12)
    ap.add_argument('--stations', nargs='*', help='test: only these NET.STA (no figures)')
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    tr = Transformer.from_crs('EPSG:4326', TM, always_xy=True)
    inv = Transformer.from_crs(TM, 'EPSG:4326', always_xy=True)

    c = pd.read_csv(a.clusters)
    c = c[c.cl95 >= 0]
    cl = c.groupby('cl95').agg(n=('EventID', 'size'), lat=('Latitude', 'median'), lon=('Longitude', 'median'),
                               dep=('depth', 'median'), t0=('Time', 'min'), t1=('Time', 'max')).reset_index()
    cl['x'], cl['y'] = tr.transform(cl.lon.values, cl.lat.values)
    st = pd.read_csv(f'{ROOT}/data/stations/candidate_channels_65km_2008_2026.csv').groupby(['net', 'sta']).agg(
        lat=('lat', 'first'), lon=('lon', 'first'), elev=('elev', 'first'), depth=('depth', 'max'),
        start=('start', 'min'), end=('end', 'max')).reset_index()
    st['name'] = st.net + '.' + st.sta
    if a.stations:
        st = st[st.name.isin(a.stations)].reset_index(drop=True)
    st['x'], st['y'] = tr.transform(st.lon.values, st.lat.values)
    st['z'] = -st.elev / 1000.0 + st.depth / 1000.0          # km below sea level (boreholes deeper)

    # grid covering clusters + stations (+5 km), depth -3 .. 45 km
    x0 = np.floor((min(cl.x.min(), st.x.min()) - 5) / D) * D
    x1 = np.ceil((max(cl.x.max(), st.x.max()) + 5) / D) * D
    y0 = np.floor((min(cl.y.min(), st.y.min()) - 5) / D) * D
    y1 = np.ceil((max(cl.y.max(), st.y.max()) + 5) / D) * D
    z0, z1 = -3.0, 45.0
    gx, gy, gz = np.arange(x0, x1 + D / 2, D), np.arange(y0, y1 + D / 2, D), np.arange(z0, z1 + D / 2, D)
    grid = dict(x0=x0, y0=y0, z0=z0, nx=len(gx), ny=len(gy), nz=len(gz), gx=gx, gy=gy, gz=gz)
    xs, ys, zs, cube = load_model(a.phase)
    X, Y, Z = np.meshgrid(gx, gy, gz, indexing='ij')
    # nearest-edge extension outside the model (clip coordinates into the model box)
    pts = np.c_[np.clip(X.ravel(), xs[0], xs[-1]), np.clip(Y.ravel(), ys[0], ys[-1]), np.clip(Z.ravel(), zs[0], zs[-1])]
    vel = RegularGridInterpolator((xs, ys, zs), cube)(pts).reshape(X.shape)
    del X, Y, Z, pts
    assert np.isfinite(vel).all() and vel.min() > 0.5
    cl['in_model'] = (cl.x >= xs[0]) & (cl.x <= xs[-1]) & (cl.y >= ys[0]) & (cl.y <= ys[-1])
    print(f'grid {len(gx)}x{len(gy)}x{len(gz)} ({vel.size / 1e6:.1f} M nodes); {len(cl)} clusters '
          f'({(~cl.in_model).sum()} outside model box); {len(st)} stations', flush=True)

    _G.update(grid=grid, vel=vel, hypo=cl[['x', 'y', 'dep']].values)
    jobs = [(r.name, (r.x, r.y, r.z)) for r in st.itertuples()]
    res = {}
    with Pool(a.procs) as p:
        for sta, rays, tts in p.imap_unordered(solve, jobs):
            res[sta] = (rays, tts)
            print('done', sta, flush=True)

    src = {j[0]: j[1] for j in jobs}
    # save: flatten polylines
    pts_all, idx, rows = [], [0], []
    for s in st.name:
        rays, tts = res[s]
        for k, r in enumerate(rays):
            lo, la = inv.transform(r[:, 0], r[:, 1])
            pts_all.append(np.c_[r, lo, la])
            idx.append(idx[-1] + len(r))
            q = cl.iloc[k]
            L = np.sum(np.linalg.norm(np.diff(r, axis=0), axis=1))
            rows.append(dict(station=s, cl95=int(q.cl95), n_events=int(q.n), lat=q.lat, lon=q.lon, depth=q.dep,
                             t_first=q.t0, t_last=q.t1, tt_s=tts[k], ray_len_km=L, max_ray_depth=float(r[:, 2].max()),
                             end_err_km=float(min(np.linalg.norm(r[e] - np.array(src[s])) for e in (0, -1))),
                             src_err_km=float(min(np.linalg.norm(r[e] - q[['x', 'y', 'dep']].values.astype(float)) for e in (0, -1))),
                             in_model=bool(q.in_model)))
    S = pd.DataFrame(rows)
    S.to_csv(f'{OUT}/rays_{a.phase}_summary.csv', index=False)
    np.savez_compressed(f'{OUT}/rays_{a.phase}.npz', pts=np.vstack(pts_all).astype(np.float32), idx=np.array(idx),
                        station=S.station.values, cl95=S.cl95.values)
    print(S[['tt_s', 'ray_len_km', 'end_err_km', 'src_err_km']].describe().to_string(), flush=True)
    if a.stations:
        print(S.head(10).to_string()); return
    for sub in (None, USED9):
        plot(S, np.vstack(pts_all), np.array(idx), st, cl, a.phase, sub)


def plot(S, P, idx, st, cl, phase, sub):
    coast = pd.read_csv(f'{ROOT}/data/maps/coast_ne10m_mtj.csv')
    fam = pd.read_csv(f'{ROOT}/data/families/shelly_family_locations.csv')
    keep = np.ones(len(S), bool) if sub is None else S.station.isin(sub).values
    segs_map, segs_lon, segs_lat, cols = [], [], [], []
    cmap = plt.get_cmap('viridis_r')
    for k in np.where(keep)[0]:
        r = P[idx[k]:idx[k + 1]]
        segs_map.append(r[:, [3, 4]])
        segs_lon.append(r[:, [3, 2]])
        segs_lat.append(r[:, [4, 2]])
        cols.append(cmap(min(S.depth.iloc[k], 35) / 35))
    fig = plt.figure(figsize=(16, 10))
    ax = fig.add_axes([0.05, 0.36, 0.55, 0.58])
    axl = fig.add_axes([0.05, 0.06, 0.55, 0.24])
    axr = fig.add_axes([0.66, 0.36, 0.24, 0.58])
    lw, al = (0.25, 0.25) if sub is None else (0.4, 0.4)
    for a_, sg in ((ax, segs_map), (axl, segs_lon)):
        a_.add_collection(LineCollection(sg, colors=cols, linewidths=lw, alpha=al, zorder=2))
    ss = st if sub is None else st[st.name.isin(sub)]
    ax.plot(coast.lon, coast.lat, 'k-', lw=0.8, zorder=1)
    ax.scatter(cl.lon, cl.lat, s=8, c=cmap(np.minimum(cl.dep, 35) / 35), edgecolors='k', linewidths=0.2, zorder=4)
    ax.scatter(fam.lon, fam.lat, marker='*', s=50, c='darkorange', edgecolors='k', linewidths=0.3, zorder=5, label='LFE families')
    ax.plot(ss.lon, ss.lat, 'r^', ms=7, mec='k', mew=0.4, zorder=6, label=f'{len(ss)} stations')
    for r in ss.itertuples():
        ax.text(r.lon + 0.015, r.lat + 0.012, r.sta, fontsize=6.5, zorder=7)
    ax.axvline(-124.812, color='0.4', ls='--', lw=0.8)
    ax.text(-124.80, 40.83, 'model edge', fontsize=7, color='0.3')
    ax.set_xlim(-125.3, -123.0); ax.set_ylim(39.75, 40.9); ax.set_aspect(1 / np.cos(np.radians(40.3)))
    ax.set_xlabel('longitude'); ax.set_ylabel('latitude'); ax.grid(alpha=.3); ax.legend(fontsize=8, loc='lower left')
    axl.scatter(cl.lon, cl.dep, s=6, c=cmap(np.minimum(cl.dep, 35) / 35), edgecolors='k', linewidths=0.2, zorder=4)
    axl.scatter(fam.lon, fam.depth_km, marker='*', s=40, c='darkorange', edgecolors='k', linewidths=0.3, zorder=5)
    axl.set_xlim(-125.3, -123.0); axl.set_ylim(40, -3); axl.set_xlabel('longitude'); axl.set_ylabel('depth (km)'); axl.grid(alpha=.3)
    axr.add_collection(LineCollection([s_[:, ::-1] for s_ in segs_lat], colors=cols, linewidths=lw, alpha=al))
    axr.scatter(cl.dep, cl.lat, s=6, c=cmap(np.minimum(cl.dep, 35) / 35), edgecolors='k', linewidths=0.2, zorder=4)
    axr.scatter(fam.depth_km, fam.lat, marker='*', s=40, c='darkorange', edgecolors='k', linewidths=0.3, zorder=5)
    axr.set_ylim(39.75, 40.9); axr.set_xlim(-3, 40); axr.set_xlabel('depth (km)'); axr.set_ylabel('latitude'); axr.grid(alpha=.3)
    cax = fig.add_axes([0.93, 0.36, 0.012, 0.58])
    fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 35)), cax=cax, label='source depth (km)')
    nm = 'all candidate stations' if sub is None else 'the 9 repeater dv/v stations'
    ax.set_title(f'{phase.upper()} ray paths, Furlong et al. (2024) 3-D model: {len(cl)} repeater clusters '
                 f'(NCSN 2015–2026, CC ≥ 0.95) → {nm}\n{keep.sum()} rays (one per cluster median hypocentre per '
                 f'station, regardless of station operating dates)', fontsize=10)
    tag = '' if sub is None else '_9sta'
    f = f'{ROOT}/figures/repeater_raypaths_3d_{phase}{tag}.png'
    fig.savefig(f, dpi=140)
    print(f, flush=True)


if __name__ == '__main__':
    main()
