#!/usr/bin/env python3
"""P and S travel times (Furlong et al. 2024 3-D model) from every catalog event to every station of the repeater study,
for the CC / SNR windows of scripts/sci_repeaters_2008_2026.py (replaces homogeneous Vp 6.0 / Vs 3.5, which put S
~3 s early at 70 km for offshore events).

PyKonal eikonal with the source at each station (reciprocity), 0.5 km grid covering all events + stations, depth -3..45 km;
velocities outside the model box held at the nearest edge (model ends at lon -124.81). Travel time at each hypocentre by
trilinear interpolation. Events deeper than 45 km are clipped to the grid bottom (flagged).
Output data/sci/repeaters_2008_2026/tt3d.npz: evid, sta, tp, ts (n_ev, n_sta) seconds; gp, gs (n_ev, n_sta, 3) travel-time
gradient at the hypocentre (s/km, x=east, y=north, z=down in the TM frame; a source moved by dx changes the time by gp.dx); also a check against the
homogeneous model.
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

OUT = os.environ.get('REP2_OUT', f'{ROOT}/data/sci/repeaters_2008_2026')
D = 0.5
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
    f = RegularGridInterpolator((g['gx'], g['gy'], g['gz']), s.tt.values)
    H = _G['hypo']
    t = f(H).astype(np.float32)
    # travel-time gradient at the hypocentre (s/km; = slowness vector pointing away from the station), central differences
    h = 0.25
    gr = np.zeros((len(H), 3), np.float32)
    for k in range(3):
        e = np.zeros(3); e[k] = h
        lo, hi = np.array(g['lo']) + 1e-6, np.array(g['hi']) - 1e-6
        gr[:, k] = (f(np.clip(H + e, lo, hi)) - f(np.clip(H - e, lo, hi))) / (2 * h)
    return name, ph, t, gr


def main():
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    tr = Transformer.from_crs('EPSG:4326', TM, always_xy=True)
    c = pd.read_csv(f'{OUT}/ncedc_events.txt', sep='|')
    c.columns = [x.strip().lstrip('#') for x in c.columns]
    c['t'] = pd.to_datetime(c.Time)
    c = c.sort_values('t').reset_index(drop=True)          # same order as sci_repeaters_2008_2026.catalog()
    F = pd.read_csv(f'{ROOT}/data/stations/candidate_channels_65km_2008_2026.csv')
    inv = []
    for f in ('cha_ncedc.txt', 'cha_iris.txt'):
        x = pd.read_csv(f'{ROOT}/data/sci/repeater_stations/{f}', sep='|', dtype=str)
        x.columns = [k.strip().lstrip('#').strip() for k in x.columns]
        inv.append(x)
    inv = pd.concat(inv)
    inv['station'] = inv.Network + '.' + inv.Station
    st = pd.read_csv(f'{ROOT}/data/sci/repeater_stations/final_stations.csv')[['station']]
    meta = inv.groupby('station').agg(lat=('Latitude', lambda v: v.astype(float).median()),
                                      lon=('Longitude', lambda v: v.astype(float).median()),
                                      elev=('Elevation', lambda v: v.astype(float).median()),
                                      dep=('Depth', lambda v: v.astype(float).max()))
    st = st.join(meta, on='station')
    assert st.lat.notna().all()
    st['x'], st['y'] = tr.transform(st.lon.values, st.lat.values)
    st['z'] = -st.elev / 1000 + st.dep / 1000
    ex, ey = tr.transform(c.Longitude.values, c.Latitude.values)
    ez = c['Depth/km'].values
    x0 = np.floor((min(ex.min(), st.x.min()) - 5) / D) * D
    x1 = np.ceil((max(ex.max(), st.x.max()) + 5) / D) * D
    y0 = np.floor((min(ey.min(), st.y.min()) - 5) / D) * D
    y1 = np.ceil((max(ey.max(), st.y.max()) + 5) / D) * D
    z0, z1 = -3.0, 45.0
    gx, gy, gz = np.arange(x0, x1 + D / 2, D), np.arange(y0, y1 + D / 2, D), np.arange(z0, z1 + D / 2, D)
    deep = ez > z1 - 0.5
    hypo = np.c_[ex, ey, np.clip(ez, gz[0], gz[-1] - 0.01)]
    vel = {}
    X, Y, Z = np.meshgrid(gx, gy, gz, indexing='ij')
    for ph in ('p', 's'):
        xs, ys, zs, cube = load_model(ph)
        pts = np.c_[np.clip(X.ravel(), xs[0], xs[-1]), np.clip(Y.ravel(), ys[0], ys[-1]), np.clip(Z.ravel(), zs[0], zs[-1])]
        vel[ph] = RegularGridInterpolator((xs, ys, zs), cube)(pts).reshape(X.shape)
        assert np.isfinite(vel[ph]).all() and vel[ph].min() > 0.5
    del X, Y, Z
    print(f'grid {len(gx)}x{len(gy)}x{len(gz)}; {len(c)} events ({deep.sum()} deeper than {z1 - 0.5} km, clipped); '
          f'{len(st)} stations', flush=True)
    _G.update(grid=dict(x0=x0, y0=y0, z0=z0, gx=gx, gy=gy, gz=gz, lo=[gx[0], gy[0], gz[0]], hi=[gx[-1], gy[-1], gz[-1]]),
              vel=vel, hypo=hypo)
    jobs = [(r.station, ph, (r.x, r.y, r.z)) for r in st.itertuples() for ph in ('p', 's')]
    tp = np.full((len(c), len(st)), np.nan, np.float32)
    ts = tp.copy()
    gp = np.full((len(c), len(st), 3), np.nan, np.float32)
    gs = gp.copy()
    col = {s: k for k, s in enumerate(st.station)}
    with Pool(procs) as p:
        for name, ph, t, gr in p.imap_unordered(solve, jobs):
            (tp if ph == 'p' else ts)[:, col[name]] = t
            (gp if ph == 'p' else gs)[:, col[name]] = gr
            print('done', name, ph, flush=True)
    np.savez(f'{OUT}/tt3d.npz', evid=c.EventID.values, sta=st.station.values, tp=tp, ts=ts, gp=gp, gs=gs,
             deep_clipped=deep, frame=TM)
    # check vs homogeneous
    h = np.hypot(np.hypot(ex[:, None] - st.x.values[None], ey[:, None] - st.y.values[None]), ez[:, None])
    print('S(3-D) - S(homog 3.5 km/s), s: median', np.nanmedian(ts - h / 3.5), ' 5/95 %',
          np.nanpercentile(ts - h / 3.5, [5, 95]))
    print('P(3-D) - P(homog 6.0 km/s), s: median', np.nanmedian(tp - h / 6.0), ' 5/95 %',
          np.nanpercentile(tp - h / 6.0, [5, 95]))


if __name__ == '__main__':
    main()
