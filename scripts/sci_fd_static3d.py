#!/usr/bin/env python3
"""Static (time-independent) 3-D Vp and Vp/Vs model around the 2022 M6.4 Ferndale fault (user 2026-12-01).
Design basis: plans/ferndale_timelapse_vpvs_plan_v2.md step B, plans/ferndale_timelapse_vpvs_review.md (changes 4, 5, 7, 8, 11)
and plans/ferndale_timelapse_vpvs_code_review.md (fix 12); cc usage rule R5 of plans/ferndale_ccdt_code_review.md.

WHAT IS SOLVED  (one linearised step about the Furlong et al. 2024 3-D Vp model, Vs = Vp / 1.78; rays are NOT re-traced)
  unknowns  u_c = d ln Vp          per model cell c   (Vp   = Vp_Furlong * exp(u))
            r_c = d ln (Vp/Vs)     per model cell c   (Vp/Vs = 1.78 * exp(r))
            dt0_e                  origin-time term per event (s; relative to the catalogue origin time), nearly free
            dx_e (3)               location term per event (km; TM east, north, depth), prior sd SIGX (ladder 0 / 0.2 / 0.5 / 1 km)
            s_k                    station term per station code x data kind (P, S-P) x channel band (EH/HH/HN/BH), prior sd 0.3 s
  data      (0) catP  catalogue P travel time:        res = -sum_c tP_c u_c + dt0 + gP.dx + s
            (1) catSP catalogue S-P, same event+station: res = sum_c [tS_c (r_c - u_c) + tP_c u_c] + (gS - gP).dx + s
                      (no origin time; with Vs = Vp/1.78 the S ray = P ray and tS = 1.78 tP, so this is tP (1.78 r - 0.78 u))
            (2) ccP   cross-correlation P differential time of an event pair (i, j) at one station (dt.cc, tt_i - tt_j):
                      res = -(row_i - row_j) u + dt0_i - dt0_j + g_i.dx_i - g_j.dx_j           (station term cancels)
            (3) ccS   same for S:  res = (rowS_i - rowS_j)(r - u) + dt0_i - dt0_j + gS_i.dx_i - gS_j.dx_j
  t_c = ray time in cell c (ray times in 1-km cells in fault coordinates from scripts/sci_fd4d_rays.py, rescaled per ray so that
  they sum to the eikonal time, code-review fix 12), g = gradient of the travel time at the hypocentre.
  Reference times: rays were traced from the catalogue-hypoDD positions (run_main); events are placed at the cc-hypoDD positions
  (run_cc_main) by T = T_eik + g.(x_cc - x_main) (shift median 0.20 km, max 1.5 km). All travel times are referred to the
  catalogue origin time (the reference of dt.cc; checked: cc minus catalogue-pick differences MAD 27 ms P / 52 ms S with this
  reference, 71 / 86 ms with the hypoDD origin times).
  cc product: --cc DIR (default data/sci/ferndale_ccdt_v2, the reviewed v2 selection; version recorded in summary.json);
  cc rays from --rays DIRS. cc rows across a station response era (era_major where present) are dropped (R5). cc rows are weighted by the hypoDD weight (cc^2) and by
  FCC = sqrt(unique event-station-phase / rows), because every event enters many pairs (rows are not independent).

GRID (fault coordinates: x along az 72 deg, y across (+NNW), z depth; 1-km lattice cells grouped into model cells)
  main grid 'fault' (user 2026-12-01: focus on Vp/Vs in the fault): plane band |y| <= 3 km, x -16..50, z 8..32 km in cells of
  3 km (x) x 6 km (y, one cell across the band) x 3 km (z); rest of the source region x -15..50, y -15..11, z 8..32 km in
  5 x 4 x 4 km cells; ('base' grid: uniform 5 x 4 x 4 km, y cell -2..2 on the plane; --pcell changes the plane-band cells)
  outside: 10 x 10 km cells in layers z -3..3, 3..8, 8..16, 16..24, >= 24 km. Cells crossed by < MINRAY rays are not solved.
REGULARISATION  first-difference smoothing between face neighbours (weight LAM_S * c * sqrt(shared face area) / centroid distance,
  c set so that the sum of squared weights equals that of 5 km / distance; review fix 6) and damping LAM_D on u and r.
  The trade-off curve (lcurve.csv) has NO defined corner between LAM_S 20 and 50 (the maximum-curvature point follows the
  smoothing used while the weights were set), so LAM_S is chosen by recovery and error: 20 in the main run (in-plane 6-km
  checkerboard recovered at ~0.66 of its amplitude against ~0.37 with 50; per-cell jackknife sd ~1.1 % against ~0.6 %).
  Block values hardly differ between 20 and 50 (run --lam_s 50 --out OUT/lam50 for the comparison).
SOLVER  dense normal equations + Cholesky (N ~ 8000), Huber reweighting (k = 1.5, zero weight beyond 6 sigma), data sigma per
  group re-estimated from the robust residual scatter. Resolution-matrix diagonal and formal sd from the factor.
TESTS (all with the weights of the main run; synthetic data are integrated on the 1-km lattice, i.e. NOT on the model cells,
  with Gaussian noise of the estimated group sigma, and recovered with event, location and station terms free)
  checkerboard 10 km (x) x 8 km (z) x one band across (6-8 km), +-5 %, for Vp and Vp/Vs separately, aligned and shifted by half a period;
  in-plane checkerboards (only inside |y| < 3 km; 3, 6 and 10 x 8 km in x and z);
  spikes (+5 %) in the blocks of BLOCKS (slip patch, interseismic box, Fortuna box, deep bands, the whole fault band and the bands
  beside it), for Vp and Vp/Vs separately (recovered fraction, leakage, recovered inside-minus-beside contrast);
  an east-west step (+2 % Vp/Vs east of x 18 km), a 2-km-wide fault zone (|y| < 1 km) and a one-sided zone (0 < y < 3 km);
  location errors put into the synthetic data (0.5 km deeper: eastern shallow events / deep events / slip-box events; random
  0.3/0.3/0.6 km) with no velocity anomaly: what they produce in the blocks (location_error_tests);
  real final residuals with a random sign per station code (NSF draws) as the error estimate per block and per cell
  (signflip_*; replaces Gaussian noise as the error statement, review fix 4);
  variants: catalogue only (no cc), cc only, location prior ladder 0.2 / 0.5 / 1 / 2 km (0 km = fixed locations is kept but is
  rejected by the data: chi2 +56 %), cc weight x0.5 / x2, station-term prior 0.05 / 1 s, 1/3 and 3 x regularisation;
  P only (no S rows: Vp/Vs = 0 by construction; a code check for Vp, not a test);
  delete-one-station jackknife (stations with >= JKMIN rows): station dependence only.
  Furlong 2024 Vp/Vs on the same cells. In-situ Vp/Vs (data/sci/ferndale_vpvs_cc/insitu_*.json): every block there has
  absolute_value_usable = false, so there is NO independent check of the absolute level; the flags are copied to summary.json.

OUTPUTS data/sci/ferndale_static3d/: prep.pkl (cache), model.csv (one row per model cell), lattice.npz (1-km lattice -> model cell),
  events.csv, station_terms.csv, lcurve.csv, variants.csv (block values per variant), spikes.csv, jackknife.npz, summary.json.
Figure: scripts/fig_fd_static3d.py.
Usage: OMP_NUM_THREADS=1 ~/anaconda3/envs/lfe/bin/python -I scripts/sci_fd_static3d.py [--procs 16] [--lam_s 20 --lam_d 10] [--sigx 0.3] [--grid fault|base] [--pcell 3 3] [--out DIR]
       [--cc DIR] [--rays DIR ...] [--ref DIR (compare block values with an earlier run)]
       [--redo-prep] [--quick]"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
import sys, json, time, argparse, pickle, glob
from multiprocessing import Pool
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve
from pyproj import Transformer

ROOT = '/home/seismic/LFE'
D = f'{ROOT}/data/sci'
OUT = f'{D}/ferndale_static3d'
TM = "+proj=tmerc +lon_0=-122.7 +lat_0=40.4 +k=1 +units=km +ellps=WGS84"     # as scripts/fig_repeater_raypaths_3d.py
VPVS0 = 1.78
FX, FZ = (-15, 50, 5), (8, 32, 4)                            # source region: start, stop, cell size (km) along x and z
GRID = dict(name='fault', ye=[-15, -11, -7, -3, 3, 7, 11],   # y edges of the source region; 'fault' grid: one cell |y| <= 3 km on the plane
            plane=(-3, 3), px=(-16, 50, 3), pz=(8, 32, 3), cb_y=[-11, -3, 3, 11])   # ... with finer cells in x and z inside the plane band (user 2026-12-01)
GRID_BASE = dict(name='base', ye=[-14, -10, -6, -2, 2, 6, 10], plane=None, px=None, pz=None, cb_y=[-6, 2])      # uniform 5 x 4 x 4 km
CZ = [3, 8, 16, 24]                                          # coarse layer boundaries (km); layers -3..3, 3..8, 8..16, 16..24, >= 24
CH = 10                                                      # coarse horizontal cell (km)
MINRAY = 10
BLOCKS = dict(slip_patch=((0, 16), (-2, 2), (14, 22)), interseismic_box=((5, 10), (-7, -4), (17, 20)),
              fortuna_box=((26, 31), (-2, 2), (16, 20)), deep_west=((-15, 3), (-12, -3), (22, 28)),
              deep_east=((3, 20), (-12, -3), (22, 28)), control_south=((0, 16), (-8, -4), (14, 22)),
              fault_zone=((-10, 45), (-3, 3), (12, 28)), beside_south=((-10, 45), (-7, -3), (12, 28)), beside_north=((-10, 45), (3, 7), (12, 28)),
              slip_south=((0, 16), (-7, -3), (14, 22)), slip_north=((0, 16), (3, 7), (14, 22)),
              east=((20, 45), (-7, 7), (14, 22)), west=((-10, 16), (-7, 7), (14, 22)),
              east_band=((20, 45), (-3, 3), (14, 22)), west_band=((-10, 16), (-3, 3), (14, 22)))
# contrasts: first block minus the mean of the others
CONTRASTS = dict(fault_minus_beside=('fault_zone', 'beside_south', 'beside_north'), slip_minus_beside=('slip_patch', 'slip_south', 'slip_north'),
                 east_minus_west=('east', 'west'), east_minus_west_band=('east_band', 'west_band'))
# extra synthetic patterns (lattice masks), amplitude in the task list
CUSTOM = dict(step_east=lambda x, y, z: x >= 18, thin_zone=lambda x, y, z: (np.abs(y) < 1) & (x >= -10) & (x < 45) & (z >= 12) & (z < 28),
              onesided_zone=lambda x, y, z: (y >= 0) & (y < 3) & (x >= -10) & (x < 45) & (z >= 12) & (z < 28))
NSF = 24                                                     # sign-flip draws
CC_DIR = f'{D}/ferndale_ccdt_v2'; RAY_DIRS = [f'{D}/ferndale_4d_all56']
GROUPS = ['catP', 'catSP', 'ccP', 'ccS']
SIG0 = np.array([0.10, 0.20, 0.02, 0.03])                    # starting data sigma per group (s)
HK, HCUT = 1.5, 6.0                                          # Huber constant, zero-weight limit (in sigma)
SIG_ST, SIG_T0 = 0.3, 5.0                                    # prior sd of station terms and origin-time terms (s)
JKMIN = 300
GL = {}                                                      # globals shared with forked workers


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# ------------------------------------------------------------------------------------------------------------ fault frame
def fault_frame():
    """Fault coordinates exactly as scripts/poster_ferndale_fault_slip.py (executed in its own dict, code-review fix 1).
    Returns xy(lat, lon) -> (x, y) and its inverse ll(x, y) -> (lat, lon)."""
    src = open(f'{ROOT}/scripts/poster_ferndale_fault_slip.py').read()
    g = {}
    argv = sys.argv; sys.argv = sys.argv[:1]
    exec(src[:src.index('Ev = pd.read_csv')], g)
    sys.argv = argv
    U, V, O, EPI, KX, KY = g['U'], g['V'], g['O'], g['EPI'], g['KX'], g['KY']

    def ll(x, y):
        e = np.asarray(x) * U[0] + np.asarray(y) * V[0] + O[0]; n = np.asarray(x) * U[1] + np.asarray(y) * V[1] + O[1]
        return n / KY + EPI[0], e / KX + EPI[1]
    return g['xy'], ll, float(g['AZF'])


def param_key(ix, iy, iz):
    """Model-cell key of 1-km lattice cells (integer floors of fault x, y, depth)."""
    ix, iy, iz = (np.asarray(v, np.int64) for v in (ix, iy, iz))
    ye = GRID['ye']
    fine = (ix >= FX[0]) & (ix < FX[1]) & (iy >= ye[0]) & (iy < ye[-1]) & (iz >= FZ[0]) & (iz < FZ[1])
    kf = 10 ** 9 + ((ix - FX[0]) // FX[2]) * 10000 + np.digitize(iy, ye) * 100 + (iz - FZ[0]) // FZ[2]
    kc = (np.floor_divide(ix - FX[0], CH) + 500) * 10 ** 6 + (np.floor_divide(iy - ye[0], CH) + 500) * 10 ** 3 + np.digitize(iz, CZ)
    key = np.where(fine, kf, kc)
    if GRID['plane'] is not None:                                # finer cells in x and z inside the plane band
        (y0, y1), px, pz = GRID['plane'], GRID['px'], GRID['pz']
        pl = (iy >= y0) & (iy < y1) & (ix >= px[0]) & (ix < px[1]) & (iz >= pz[0]) & (iz < pz[1])
        key = np.where(pl, 2 * 10 ** 9 + ((ix - px[0]) // px[2]) * 100 + (iz - pz[0]) // pz[2], key)
    return key


# ------------------------------------------------------------------------------------------------------------------ prep
def prep():
    """Read all inputs, build the ray table, the 1-km lattice kernels and the data rows. Cached in OUT/prep.pkl."""
    xy, ll, AZF = fault_frame()
    tr = Transformer.from_crs('EPSG:4326', TM, always_xy=True)
    Rm = pd.read_csv(f'{D}/ferndale_hypodd/run_main/reloc.csv'); Rc = pd.read_csv(f'{D}/ferndale_hypodd/run_cc_main/reloc.csv')
    assert (Rm.id.values == Rc.id.values).all()
    ot_main = pd.to_datetime(dict(year=Rm.yr, month=Rm.mo, day=Rm.dy, hour=Rm.hr, minute=Rm.mi)) + pd.to_timedelta(Rm.sc, unit='s')
    t_cat = pd.to_datetime(Rm.time, utc=True).dt.tz_localize(None)
    dto = (ot_main - t_cat).dt.total_seconds().values                  # hypoDD(main) origin - catalogue origin (s)
    Xm, Ym = tr.transform(Rm.lon.values, Rm.lat.values); Xc, Yc = tr.transform(Rc.lon.values, Rc.lat.values)
    shift = np.c_[Xc - Xm, Yc - Ym, Rc.depth.values - Rm.depth.values]  # cc position - ray start position (km, TM)
    fx, fy = xy(Rc.lat.values, Rc.lon.values)
    EV = pd.DataFrame(dict(id=Rc.id.values, x=fx, y=fy, z=Rc.depth.values, lat=Rc.lat.values, lon=Rc.lon.values, mag=Rc.mag.values,
                           time=Rc.time.values, nccp=Rc.nccp.values, shift_km=np.linalg.norm(shift, axis=1)))
    eix = pd.Series(np.arange(len(EV)), index=EV.id.values)
    log(f'events {len(EV)}; cc - main position shift median {np.median(EV.shift_km):.2f} km, max {EV.shift_km.max():.2f} km')

    # ---- catalogue picks and their rays
    O = pd.read_parquet(f'{D}/ferndale_4d/obs.parquet')
    for c in ('code', 'phase'):
        O[c] = O[c].astype(str)
    PT = pd.read_csv(f'{D}/ferndale_hypodd/run/pick_table.csv', usecols=['event_id', 'code', 'phase', 'cha'], dtype={'code': str})
    PT = PT.drop_duplicates(['event_id', 'code', 'phase']).rename(columns={'event_id': 'eid'})
    O = O.merge(PT, on=['eid', 'code', 'phase'], how='left'); assert O.cha.notna().all()
    O['band'] = O.cha.str[:2]; O['ray'] = np.arange(len(O)); O['ev'] = eix.reindex(O.eid).values
    assert O.ev.notna().all() and not O.duplicated(['eid', 'code', 'phase']).any()
    ncat = len(O)
    # ---- cc differential times (dt.cc), cross-era rows dropped
    rows = []; i = j = None
    for l in open(f'{CC_DIR}/dt.cc'):
        p = l.split()
        if p[0] == '#':
            i, j = int(p[1]), int(p[2]); assert float(p[3]) == 0.0
            continue
        rows.append((i, j, p[0], float(p[1]), float(p[2]), p[3]))
    C = pd.DataFrame(rows, columns=['i', 'j', 'code', 'dt', 'w', 'phase'])
    import pyarrow.parquet as pq
    major = 'eram_i' in pq.ParquetFile(f'{CC_DIR}/measurements.parquet').schema.names    # era_major (v2): equals the strict era except at HN stations
    M = pd.read_parquet(f'{CC_DIR}/measurements.parquet', columns=['sta', 'evid_i', 'evid_j'] + (['eram_i', 'eram_j'] if major else ['era_i', 'era_j']))
    M = M.rename(columns={'eram_i': 'era_i', 'eram_j': 'era_j'})
    M = M.drop_duplicates(['sta', 'evid_i', 'evid_j']); M['code'] = M.sta.astype(str).str.split('.').str[1]
    assert not M.duplicated(['code', 'evid_i', 'evid_j']).any()
    n0 = len(C)
    C = C.merge(M[['code', 'evid_i', 'evid_j', 'era_i', 'era_j']], left_on=['i', 'j', 'code'], right_on=['evid_i', 'evid_j', 'code'], how='left')
    assert len(C) == n0
    same = (C.era_i == C.era_j) & (C.era_i >= 0)
    log(f'dt.cc rows {n0} (P {(C.phase == "P").sum()}, S {(C.phase == "S").sum()}); era known {C.era_i.notna().mean():.3f}; '
        f'same era {same.mean():.3f} -> kept {same.sum()}')
    C = C[same & C.i.isin(EV.id) & C.j.isin(EV.id)].reset_index(drop=True)
    # ---- cc rays (all events x 56 stations, traced from the run_main positions)
    S56 = pd.concat([pd.read_parquet(f'{d_}/rays_summary.parquet') for d_ in RAY_DIRS], ignore_index=True)
    for c in ('code', 'phase'):
        S56[c] = S56[c].astype(str)
    assert not S56.duplicated(['eid', 'code', 'phase']).any()
    ccinfo = dict(dir=CC_DIR, dtcc_mtime=time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(os.path.getmtime(f'{CC_DIR}/dt.cc'))), rows_dtcc=n0,
                  rows_same_era=int(same.sum()), era='era_major' if major else 'strict', ray_dirs=RAY_DIRS)
    if os.path.exists(f'{D}/ferndale_4d_all56_cc/rays_summary.parquet'):          # check of the gradient correction against rays traced from cc positions
        B = pd.read_parquet(f'{D}/ferndale_4d_all56_cc/rays_summary.parquet', columns=['eid', 'code', 'phase', 'T_eik'])
        for c in ('code', 'phase'):
            B[c] = B[c].astype(str)
        B = B.merge(S56, on=['eid', 'code', 'phase'], suffixes=('_cc', ''))
        e_ = eix.reindex(B.eid).values.astype(int)
        df = B.T_eik_cc.values - (B.T_eik.values + (B[['dTdx', 'dTdy', 'dTdz']].values * shift[e_]).sum(1))
        ccinfo['gradcorr_check_ms'] = dict(n=len(df), median=float(np.median(df) * 1e3), robust_sd=float(1.4826 * np.median(np.abs(df - np.median(df))) * 1e3),
                                           p1=float(np.percentile(df, 1) * 1e3), p99=float(np.percentile(df, 99) * 1e3))
        log('T_eik from cc-position rays (ferndale_4d_all56_cc) minus T_eik + g.shift (ms):', ccinfo['gradcorr_check_ms'])
    need = pd.concat([C[['i', 'code', 'phase']].rename(columns={'i': 'eid'}), C[['j', 'code', 'phase']].rename(columns={'j': 'eid'})]).drop_duplicates()
    RC = need.merge(S56, on=['eid', 'code', 'phase'], how='left')
    assert RC.T_eik.notna().all(), 'cc observation without a ray'
    RC['ray'] = ncat + np.arange(len(RC)); RC['ev'] = eix.reindex(RC.eid).values
    chk = O.merge(S56, on=['eid', 'code', 'phase'], suffixes=('', '_56'))
    log(f'cc rays {len(RC)}; T_eik all56 minus catalogue-ray set for {len(chk)} common rays: median {np.median(chk.T_eik_56 - chk.T_eik) * 1e3:.1f} ms, '
        f'robust sd {1.4826 * np.median(np.abs(chk.T_eik_56 - chk.T_eik - np.median(chk.T_eik_56 - chk.T_eik))) * 1e3:.1f} ms')
    RAY = pd.concat([O[['ray', 'eid', 'ev', 'code', 'phase', 'T_eik', 'dTdx', 'dTdy', 'dTdz']],
                     RC[['ray', 'eid', 'ev', 'code', 'phase', 'T_eik', 'dTdx', 'dTdy', 'dTdz']]], ignore_index=True)
    RAY['ev'] = RAY.ev.astype(int)
    g = RAY[['dTdx', 'dTdy', 'dTdz']].values
    RAY['T0'] = RAY.T_eik.values + (g * shift[RAY.ev.values]).sum(1)     # predicted time from the cc position
    nray = len(RAY)
    # ---- lattice kernels: ray time per 1-km cell, rescaled to the eikonal time
    def cells(path, key):
        K = pd.read_parquet(path)
        for c in ('code', 'phase'):
            K[c] = K[c].astype(str)
        K = K.merge(key[['eid', 'code', 'phase', 'ray']], on=['eid', 'code', 'phase'], how='inner')
        return K[['ray', 'ix', 'iy', 'iz', 't_s']]
    K = pd.concat([cells(f'{D}/ferndale_4d/rays_cells.parquet', O)] + [cells(f'{d_}/rays_cells.parquet', RC) for d_ in RAY_DIRS], ignore_index=True)
    tsum = np.bincount(K.ray.values, K.t_s.values, minlength=nray)
    assert (tsum > 0).all(), 'ray without cells'
    scale = RAY.T_eik.values / tsum
    log(f'lattice kernel rows {len(K)}; ray-integrated / eikonal time: median {np.median(1 / scale):.4f}, 1/99 % {np.percentile(1 / scale, [1, 99]).round(3)}')
    K['t_s'] = K.t_s.values * scale[K.ray.values]
    lo = np.array([K.ix.min(), K.iy.min(), K.iz.min()], int); shp = np.array([K.ix.max(), K.iy.max(), K.iz.max()], int) - lo + 1
    lat = ((K.ix.values.astype(np.int64) - lo[0]) * shp[1] + (K.iy.values - lo[1])) * shp[2] + (K.iz.values - lo[2])
    # ---- model cells
    I, J, L = np.meshgrid(np.arange(shp[0]) + lo[0], np.arange(shp[1]) + lo[1], np.arange(shp[2]) + lo[2], indexing='ij')
    key_lat = param_key(I.ravel(), J.ravel(), L.ravel())
    isS = (RAY.phase.values == 'S')
    hit = pd.DataFrame(dict(key=key_lat[lat], ray=K.ray.values)).drop_duplicates()
    hit['cat'] = hit.ray.values < ncat; hit['S'] = isS[hit.ray.values]
    cnt = hit.groupby('key').agg(n=('ray', 'size'), n_catP=('ray', lambda r: 0)).drop(columns='n_catP')
    cnt['n_catP'] = hit[hit.cat & ~hit.S].groupby('key').size(); cnt['n_catS'] = hit[hit.cat & hit.S].groupby('key').size()
    cnt['n_cc'] = hit[~hit.cat].groupby('key').size(); cnt = cnt.fillna(0).astype(int)
    keep = cnt[(cnt.n_catP + cnt.n_catS + cnt.n_cc) >= MINRAY]
    kid = pd.Series(np.arange(len(keep)), index=keep.index)
    pid_lat = kid.reindex(key_lat).fillna(-1).values.astype(np.int32)
    nc = len(keep)
    m = pid_lat >= 0
    CELL = pd.DataFrame(dict(pid=pid_lat[m], x=I.ravel()[m], y=J.ravel()[m], z=L.ravel()[m])).groupby('pid').agg(
        x0=('x', 'min'), x1=('x', 'max'), y0=('y', 'min'), y1=('y', 'max'), z0=('z', 'min'), z1=('z', 'max'), vol_km3=('x', 'size'),
        xc=('x', 'mean'), yc=('y', 'mean'), zc=('z', 'mean'))
    CELL[['x1', 'y1', 'z1']] += 1; CELL[['xc', 'yc', 'zc']] += 0.5
    CELL['fine'] = keep.index.values >= 10 ** 9                  # source region (5 x 4 x 4 km cells and the plane band)
    CELL['plane'] = keep.index.values >= 2 * 10 ** 9             # plane band (finer cells)
    for c in ('n_catP', 'n_catS', 'n_cc'):
        CELL[c] = keep[c].values
    pk = pid_lat[lat]; mk = pk >= 0
    Kc = sp.csr_matrix((K.t_s.values[mk], (K.ray.values[mk], pk[mk])), shape=(nray, nc)); Kc.sum_duplicates()
    log(f'model cells {nc} (fine {int(CELL.fine.sum())}); lattice {shp.tolist()} from {lo.tolist()}; ray time in unsolved cells '
        f'{100 * K.t_s.values[~mk].sum() / K.t_s.values.sum():.2f} %')
    # ---- smoothing pairs (face neighbours on the lattice)
    P3 = pid_lat.reshape(shp); prs = []
    for ax in range(3):
        a = np.moveaxis(P3, ax, 0)[:-1].ravel(); b = np.moveaxis(P3, ax, 0)[1:].ravel()
        q = (a != b) & (a >= 0) & (b >= 0)
        prs.append(np.c_[np.minimum(a[q], b[q]), np.maximum(a[q], b[q])])
    prs, area = np.unique(np.vstack(prs), axis=0, return_counts=True)       # count = shared face area (km2)
    cen = CELL[['xc', 'yc', 'zc']].values
    dist = np.linalg.norm(cen[prs[:, 0]] - cen[prs[:, 1]], axis=1)
    pw = np.sqrt(area) / dist
    pw *= np.sqrt(((5.0 / dist) ** 2).sum() / (pw ** 2).sum())             # same total as the earlier 5 km / distance weights
    # ---- data rows
    ev = RAY.ev.values
    OP = O[O.phase == 'P'].set_index(['eid', 'code']); OS = O[O.phase == 'S'].set_index(['eid', 'code'])
    tcat = lambda q: q.t_obs.values + dto[q.ev.values.astype(int)]
    rowsD = []
    # (0) catalogue P
    q = OP.reset_index()
    rowsD.append(pd.DataFrame(dict(grp=0, rp=q.ray.values, rm=-1, obs=tcat(q), w=q.w.values, code=q.code.values, kind='P', band=q.band.values)))
    # (1) catalogue S-P
    q = OS.add_suffix('_S').join(OP.add_suffix('_P'), how='inner').reset_index()
    log(f'catalogue P {len(OP)}, S {len(OS)}, S-P pairs {len(q)} (S picks without P at the station: {len(OS) - len(q)}, not used)')
    band = np.where(q.band_S == q.band_P, q.band_S, q.band_P + '/' + q.band_S)
    rowsD.append(pd.DataFrame(dict(grp=1, rp=q.ray_S.values, rm=q.ray_P.values, obs=q.t_obs_S.values - q.t_obs_P.values,
                                   w=np.minimum(q.w_S.values, q.w_P.values), code=q.code.values, kind='SP', band=band)))
    # (2, 3) cc
    rk = RC.set_index(['eid', 'code', 'phase']).ray
    for gi, ph in ((2, 'P'), (3, 'S')):
        q = C[C.phase == ph]
        ri = rk.reindex(pd.MultiIndex.from_arrays([q.i, q.code, q.phase])).values; rj = rk.reindex(pd.MultiIndex.from_arrays([q.j, q.code, q.phase])).values
        rowsD.append(pd.DataFrame(dict(grp=gi, rp=ri, rm=rj, obs=q.dt.values, w=q.w.values, code=q.code.values, kind='cc', band='')))
    DAT = pd.concat(rowsD, ignore_index=True)
    T0 = RAY.T0.values
    DAT['d'] = DAT.obs.values - T0[DAT.rp.values] + np.where(DAT.rm.values >= 0, T0[np.maximum(DAT.rm.values, 0)], 0.0)
    DAT['ev_p'] = ev[DAT.rp.values]; DAT['ev_m'] = np.where(DAT.rm.values >= 0, ev[np.maximum(DAT.rm.values, 0)], -1)
    # gross-outlier cut: catalogue P after removing the event median (origin time), S-P about the group median,
    # cc after removing the median of the event pair over stations and phases (origin-time difference of the pair)
    d = DAT.d.values.copy()
    g0 = DAT.grp.values == 0
    d[g0] -= DAT[g0].groupby('ev_p').d.transform('median').values
    d[DAT.grp.values == 1] -= np.median(d[DAT.grp.values == 1])
    gc = DAT.grp.values >= 2
    d[gc] -= DAT[gc].groupby(['ev_p', 'ev_m']).d.transform('median').values
    lim = np.array([1.0, 1.5, 0.3, 0.3])[DAT.grp.values]
    ok = np.abs(d) <= lim
    log('gross-outlier cut (|res| > 1.0 / 1.5 / 0.3 / 0.3 s): dropped', {GROUPS[k]: int((~ok & (DAT.grp.values == k)).sum()) for k in range(4)})
    DAT = DAT[ok].reset_index(drop=True)
    st = DAT[DAT.kind != 'cc'][['code', 'kind', 'band']].drop_duplicates().sort_values(['code', 'kind', 'band']).reset_index(drop=True)
    st['sid'] = np.arange(len(st))
    DAT = DAT.merge(st, on=['code', 'kind', 'band'], how='left'); DAT['sid'] = DAT.sid.fillna(-1).astype(int)
    codes = np.sort(DAT.code.unique()); DAT['cid'] = np.searchsorted(codes, DAT.code.values)
    ccm = DAT.grp.values >= 2
    uniq = len(pd.unique(np.r_[DAT.rp.values[ccm], DAT.rm.values[ccm]]))
    fcc = float(np.sqrt(uniq / max(ccm.sum(), 1)))
    log(f'data rows: ' + ', '.join(f'{GROUPS[k]} {int((DAT.grp == k).sum())}' for k in range(4)) + f'; station terms {len(st)}; '
        f'cc unique event-station-phase {uniq} -> FCC {fcc:.3f}')
    P = dict(EV=EV, RAY=RAY[['ray', 'eid', 'ev', 'code', 'phase', 'T_eik', 'T0', 'dTdx', 'dTdy', 'dTdz']], DAT=DAT, ST=st, CELL=CELL, codes=codes,
             Kc=Kc, lat_ray=K.ray.values.astype(np.int32), lat_idx=lat.astype(np.int32), lat_t=K.t_s.values.astype(np.float32),
             lo=lo, shp=shp, pid_lat=pid_lat, pairs=prs, pair_w=pw, fcc=fcc, ncat=ncat, AZF=AZF, shift=shift, grid=dict(GRID), cc=ccinfo)
    pickle.dump(P, open(f'{OUT}/prep.pkl', 'wb'), protocol=4)
    return P


# ---------------------------------------------------------------------------------------------------------------- system
def build_G(P):
    """Unweighted design matrix (csr), columns [u (nc) | r (nc) | dt0 (ne) | dx (3 ne) | station terms (ns)]."""
    DAT, RAY = P['DAT'], P['RAY']
    nd, nray, nc, ne, ns = len(DAT), len(RAY), P['Kc'].shape[1], len(P['EV']), len(P['ST'])
    rp, rm = DAT.rp.values, DAT.rm.values; hm = rm >= 0
    DT = sp.csr_matrix((np.r_[np.ones(nd), -np.ones(hm.sum())], (np.r_[np.arange(nd), np.arange(nd)[hm]], np.r_[rp, rm[hm]])), shape=(nd, nray))
    isS = (RAY.phase.values == 'S').astype(float); ev = RAY.ev.values
    Gu = -(DT @ P['Kc']); Gr = (DT @ sp.diags(isS)) @ P['Kc']
    E0 = sp.csr_matrix((np.ones(nray), (np.arange(nray), ev)), shape=(nray, ne))
    g = RAY[['dTdx', 'dTdy', 'dTdz']].values
    EX = sp.csr_matrix((g.ravel(), (np.repeat(np.arange(nray), 3), (3 * ev[:, None] + np.arange(3)).ravel())), shape=(nray, 3 * ne))
    G0 = DT @ E0; G0.eliminate_zeros(); GX = DT @ EX
    hs = DAT.sid.values >= 0
    GS = sp.csr_matrix((np.ones(hs.sum()), (np.arange(nd)[hs], DAT.sid.values[hs])), shape=(nd, ns))
    G = sp.hstack([Gu, Gr, G0, GX, GS], format='csr')
    off = dict(u=0, r=nc, t0=2 * nc, dx=2 * nc + ne, st=2 * nc + 4 * ne, N=2 * nc + 4 * ne + ns, nc=nc, ne=ne, ns=ns)
    return G, DT, off


def reg_add(A, lam_s, lam_d, sigx, off, P, sig_st=SIG_ST):
    """Add the regularisation normal matrix to dense A in place: smoothing + damping on u and r, priors on dt0, dx, station terms."""
    nc, ne, ns = off['nc'], off['ne'], off['ns']
    a, b, w = P['pairs'][:, 0], P['pairs'][:, 1], (lam_s * P['pair_w']) ** 2
    for o in (0, nc):
        np.add.at(A, (o + a, o + a), w); np.add.at(A, (o + b, o + b), w); np.add.at(A, (o + a, o + b), -w); np.add.at(A, (o + b, o + a), -w)
    i = np.arange(off['N'])
    pri = np.r_[np.full(2 * nc, lam_d ** 2), np.full(ne, SIG_T0 ** -2), np.full(3 * ne, max(sigx, 1e-3) ** -2), np.full(ns, sig_st ** -2)]
    A[i, i] += pri
    return A


def rough(m, P, off):
    """Roughness (sum of squared weighted first differences) and squared norm of the cell part of m."""
    nc = off['nc']; a, b, w = P['pairs'][:, 0], P['pairs'][:, 1], P['pair_w']
    return float(sum((((m[o + a] - m[o + b]) * w) ** 2).sum() for o in (0, nc))), float((m[:2 * nc] ** 2).sum())


def gram(k):
    """Weighted normal matrix and right-hand side of data group k (worker)."""
    r = GL['grows'][k]
    Gw = GL['Gw'][r]
    return k, (Gw.T @ Gw).toarray(), Gw.T @ GL['dw'][r]


def assemble(procs):
    with Pool(min(4, procs)) as p:
        res = p.map(gram, range(4))
    GL['A'] = [None] * 4; GL['b'] = [None] * 4
    for k, A, b in res:
        GL['A'][k], GL['b'][k] = A, b


def solve(groups=(0, 1, 2, 3), lam_s=None, lam_d=None, sigx=None, drop_code=None, factor=False, ccw=1.0, sig_st=SIG_ST):
    """Solve the regularised normal equations for the listed data groups; optionally without the rows of one station code,
    with the cc row weights multiplied by ccw, or with another station-term prior. chi2 is for the main-run weights."""
    P, off = GL['P'], GL['off']
    lam_s = GL['lam_s'] if lam_s is None else lam_s; lam_d = GL['lam_d'] if lam_d is None else lam_d; sigx = GL['sigx'] if sigx is None else sigx
    A = np.zeros((off['N'], off['N'])); b = np.zeros(off['N'])
    for k in groups:
        f2 = ccw ** 2 if k >= 2 else 1.0
        A += f2 * GL['A'][k]; b += f2 * GL['b'][k]
    use = np.isin(GL['grp'], groups)
    if drop_code is not None:
        r = np.flatnonzero(use & (GL['cid'] == drop_code))
        Gs = GL['Gw'][r]
        A -= (Gs.T @ Gs).toarray(); b -= Gs.T @ GL['dw'][r]
        use[r] = False
    reg_add(A, lam_s, lam_d, sigx, off, P, sig_st)
    cf = cho_factor(A, lower=True, overwrite_a=True, check_finite=False)
    m = cho_solve(cf, b, check_finite=False)
    res = GL['dw'][use] - GL['Gw'][use] @ m
    out = dict(m=m, chi2=float(res @ res), n=int(use.sum()))
    out['rough'], out['norm'] = rough(m, P, off)
    if factor:
        out['cf'] = cf
    return out


def irls_weights(m):
    """Group sigma from the robust scatter of the (pick-weighted) residuals, Huber weights; sets GL['wrow'], GL['Gw'], GL['dw']."""
    P = GL['P']; DAT = P['DAT']; grp = GL['grp']
    res = DAT.d.values - GL['G'] @ m if m is not None else None
    wp = DAT.w.values
    sig = SIG0.copy(); wrow = np.zeros(len(DAT)); stats = {}
    for k in range(4):
        q = grp == k
        if res is not None:
            z = res[q] * wp[q]
            sig[k] = max(1.4826 * np.median(np.abs(z - np.median(z))), 1e-3)
            zz = np.abs(z) / sig[k]
            h = np.where(zz <= HK, 1.0, HK / np.maximum(zz, 1e-9)); h[zz > HCUT] = 0.0
            stats[GROUPS[k]] = dict(sigma_s=float(sig[k]), rms_s=float(np.sqrt(np.mean(res[q] ** 2))), frac_down=float((h < 1).mean()), frac_zero=float((h == 0).mean()))
        else:
            h = 1.0
        wrow[q] = wp[q] / sig[k] * np.sqrt(h) * (P['fcc'] if k >= 2 else 1.0)
    GL['sig'] = sig; GL['wrow'] = wrow
    GL['Gw'] = sp.diags(wrow) @ GL['G']; GL['dw'] = wrow * DAT.d.values
    return stats


# ------------------------------------------------------------------------------------------------------- synthetic tests
def lattice_xyz():
    P = GL['P']; lo, shp = P['lo'], P['shp']
    I, J, L = np.meshgrid(np.arange(shp[0]) + lo[0] + 0.5, np.arange(shp[1]) + lo[1] + 0.5, np.arange(shp[2]) + lo[2] + 0.5, indexing='ij')
    return I.ravel(), J.ravel(), L.ravel()


def checker(x, y, z, shiftf=0.0, per=(10, 8, 8)):
    # across the fault the sign changes at GRID['cb_y'] (cell boundaries: bands of 6-8 km), so that the test asks for
    # 10 x 8 km structure in x and z and not for structure thinner than one cell in y; 'shifted' moves x and z by half a period
    s = np.floor((x - FX[0]) / per[0] + shiftf) + np.digitize(y, GRID['cb_y']) + np.floor((z - FZ[0]) / per[2] + shiftf)
    return np.where(s % 2 == 0, 1.0, -1.0)


def checker_plane(x, y, z, hx, hz):
    """In-plane checkerboard: alternating sign every hx km along x and hz km in depth, only inside |y| < 3 km (zero outside)."""
    s = np.floor((x + 16) / hx) + np.floor((z - 8) / hz)
    return np.where(s % 2 == 0, 1.0, -1.0) * (np.abs(y) < 3)


def in_block(x, y, z, b):
    (x0, x1), (y0, y1), (z0, z1) = b
    return (x >= x0) & (x < x1) & (y >= y0) & (y < y1) & (z >= z0) & (z < z1)


def cell_mean(a_lat):
    """Volume mean of a lattice field in each model cell."""
    P = GL['P']; pid = P['pid_lat']; m = pid >= 0
    return np.bincount(pid[m], a_lat[m], minlength=GL['off']['nc']) / np.bincount(pid[m], minlength=GL['off']['nc'])


def block_mean(mc, b):
    """Volume mean of a model-cell field in a block (lattice cells without a solved model cell count as missing); returns mean, coverage."""
    x, y, z = GL['xyz']; pid = GL['P']['pid_lat']
    q = in_block(x, y, z, b); p = pid[q]
    return (float(mc[p[p >= 0]].mean()) if (p >= 0).any() else np.nan), float((p >= 0).mean())


def synth_data(au, ar, seed):
    """Synthetic residuals for lattice anomalies au (d ln Vp), ar (d ln Vp/Vs), integrated along the rays on the 1-km lattice."""
    P = GL['P']; nray = len(P['RAY'])
    isS = (P['RAY'].phase.values == 'S')
    Iu = np.bincount(P['lat_ray'], P['lat_t'] * au[P['lat_idx']], minlength=nray)
    Ir = np.bincount(P['lat_ray'], P['lat_t'] * ar[P['lat_idx']], minlength=nray) * isS
    d = GL['DT'] @ (Ir - Iu)
    if seed is not None:
        rng = np.random.default_rng(seed)
        d = d + rng.standard_normal(len(d)) * GL['sig'][GL['grp']] / P['DAT'].w.values
    return d


def run_synth(task):
    """One synthetic recovery with the factor of the main run. task = (name, kind 'u'|'r', pattern, amplitude, seed)."""
    name, kind, pat, amp, seed = task
    x, y, z = GL['xyz']; nc = GL['off']['nc']
    if pat[0] in ('loc', 'signflip'):
        P = GL['P']; EV = P['EV']; ne = len(EV); rng = np.random.default_rng(seed)
        if pat[0] == 'signflip':                                 # real final residuals, random sign per station code
            d = GL['res'] * rng.choice([-1.0, 1.0], len(P['codes']))[GL['cid']]
        else:                                                    # true position = assumed position + delta (km; TM east, north, depth)
            dl = np.zeros((ne, 3)); ex, ey, ez = EV.x.values, EV.y.values, EV.z.values
            sel = dict(east_shallow_deeper=(ex >= 18) & (ez < 22), deep_deeper=ez >= 22, slipbox_deeper=(ex >= 0) & (ex < 16) & (np.abs(ey) <= 3) & (ez >= 14) & (ez < 22))
            if pat[1] == 'random':
                dl = rng.standard_normal((ne, 3)) * np.array([0.3, 0.3, 0.6])
            else:
                dl[sel[pat[1]], 2] = amp
            o = GL['off']; d = GL['G'][:, o['dx']:o['st']] @ dl.ravel()
        m = cho_solve(GL['cf'], GL['Gw'].T @ (GL['wrow'] * d), check_finite=False)
        return name, kind, pat, None, m[:nc].copy(), m[nc:2 * nc].copy()
    if pat[0] == 'custom':
        a = amp * CUSTOM[pat[1]](x, y, z).astype(float)
    elif pat[0] == 'checker':
        a = amp * checker(x, y, z, pat[1])
    elif pat[0] == 'plane':
        a = amp * checker_plane(x, y, z, pat[1], pat[2])
    else:
        a = amp * in_block(x, y, z, BLOCKS[pat[1]]).astype(float)
    zero = np.zeros_like(a)
    d = synth_data(a if kind == 'u' else zero, a if kind == 'r' else zero, seed)
    m = cho_solve(GL['cf'], GL['Gw'].T @ (GL['wrow'] * d), check_finite=False)
    return name, kind, pat, cell_mean(a), m[:nc].copy(), m[nc:2 * nc].copy()


def run_res(cols):
    """Resolution-matrix diagonal and posterior sd for a chunk of columns."""
    N = GL['off']['N']
    E = np.zeros((N, len(cols))); E[cols, np.arange(len(cols))] = 1.0
    X = cho_solve(GL['cf'], E, check_finite=False)
    return cols, (X * GL['Adata'][:, cols]).sum(0), np.sqrt(X[cols, np.arange(len(cols))])


def run_variant(task):
    name, kw = task
    o = solve(**kw)
    return name, o


def summarise(m):
    """Block means of u and r (per cent) for a solution vector."""
    nc = GL['off']['nc']; out = {}
    for b, bx in BLOCKS.items():
        out[f'{b}_dlnVp_pct'] = 100 * block_mean(m[:nc], bx)[0]; out[f'{b}_dlnVpVs_pct'] = 100 * block_mean(m[nc:2 * nc], bx)[0]
    for c, bl in CONTRASTS.items():
        for k in ('dlnVp_pct', 'dlnVpVs_pct'):
            out[f'{c}_{k}'] = out[f'{bl[0]}_{k}'] - np.mean([out[f'{b}_{k}'] for b in bl[1:]])
    return out


# ------------------------------------------------------------------------------------------------------------------ main
def main():
    global OUT, CC_DIR, RAY_DIRS
    ap = argparse.ArgumentParser()
    ap.add_argument('--procs', type=int, default=16); ap.add_argument('--lam_s', type=float, default=20.0, help='smoothing (chosen by recovery and error, see docstring)'); ap.add_argument('--lam_d', type=float, default=None)
    ap.add_argument('--sigx', type=float, default=0.3, help='prior sd of the location terms in the main run (km)')
    ap.add_argument('--grid', default='fault', choices=['fault', 'base']); ap.add_argument('--pcell', type=int, nargs=2, default=None, help='plane-band cell size in x and z (km)')
    ap.add_argument('--out', default=None, help='output directory (default data/sci/ferndale_static3d; other grids in a sub-directory)')
    ap.add_argument('--cc', default=CC_DIR, help='cc product directory (dt.cc, measurements.parquet)'); ap.add_argument('--rays', nargs='+', default=RAY_DIRS, help='cc ray directories')
    ap.add_argument('--ref', default=None, help='earlier run directory: block values of this run minus that run go to summary.json')
    ap.add_argument('--redo-prep', action='store_true'); ap.add_argument('--quick', action='store_true', help='main run + L-curve only')
    a = ap.parse_args()
    CC_DIR, RAY_DIRS = a.cc, list(a.rays)
    if a.grid == 'base':
        GRID.clear(); GRID.update(GRID_BASE)
    if a.pcell:
        GRID['px'] = (-16, -16 + a.pcell[0] * int(np.ceil(66 / a.pcell[0])), a.pcell[0]); GRID['pz'] = (8, 32, a.pcell[1]); GRID['name'] = f'fault_{a.pcell[0]}x{a.pcell[1]}'
    OUT = a.out or (OUT if GRID['name'] == 'fault' else f'{OUT}/grid_{GRID["name"]}')
    os.makedirs(OUT, exist_ok=True); t00 = time.time(); log('grid', GRID, '->', OUT)
    if a.redo_prep or not os.path.exists(f'{OUT}/prep.pkl'):
        P = prep()
    else:
        P = pickle.load(open(f'{OUT}/prep.pkl', 'rb')); log('loaded prep.pkl'); assert P['grid'] == GRID and P['cc']['dir'] == CC_DIR and P['cc']['ray_dirs'] == RAY_DIRS, 'prep.pkl was made for another grid or cc product: use --redo-prep'      # cache written by prep() of this script only
    G, DT, off = build_G(P)
    DAT = P['DAT']; nc, ne = off['nc'], off['ne']
    GL.update(P=P, G=G, DT=DT, off=off, grp=DAT.grp.values, cid=DAT.cid.values, grows=[np.flatnonzero(DAT.grp.values == k) for k in range(4)],
              lam_s=a.lam_s, lam_d=a.lam_d or 10.0, sigx=a.sigx)
    GL['xyz'] = lattice_xyz()
    log(f'G {G.shape}, nnz {G.nnz}; unknowns: cells 2 x {nc}, events {ne} (x4), station terms {off["ns"]}')
    st0 = irls_weights(None)
    res0 = {GROUPS[k]: float(1.4826 * np.median(np.abs(DAT.d.values[GL["grp"] == k] - np.median(DAT.d.values[GL["grp"] == k])))) for k in range(4)}
    log('starting residual robust sd (s; catP before origin-time terms):', {k: round(v, 4) for k, v in res0.items()})
    for it in range(3):
        assemble(a.procs); o = solve(); stats = irls_weights(o['m'])
        log(f'IRLS {it}: sigma', {k: round(v['sigma_s'], 4) for k, v in stats.items()}, 'zero-weight', {k: round(v['frac_zero'], 3) for k, v in stats.items()})
    assemble(a.procs)
    # ---- trade-off curve at fixed weights
    LS = [10, 20, 50, 100, 200, 400, 800, 1600]; LD = [3, 10, 30]
    tasks = [(f'{ls}_{ld}', dict(lam_s=ls, lam_d=ld)) for ld in LD for ls in LS]
    with Pool(a.procs) as p:
        R = p.map(run_variant, tasks)
    LC = pd.DataFrame([dict(lam_s=float(n.split('_')[0]), lam_d=float(n.split('_')[1]), chi2=o['chi2'], n=o['n'], rough=o['rough'], norm=o['norm'],
                            rms_u_pct=100 * np.sqrt(np.mean(o['m'][:nc] ** 2)), rms_r_pct=100 * np.sqrt(np.mean(o['m'][nc:2 * nc] ** 2))) for n, o in R])
    q = LC[LC.lam_d == 10].sort_values('lam_s'); lx, ly = np.log(q.chi2.values), np.log(q.rough.values)
    t = np.log(q.lam_s.values); d1x, d1y = np.gradient(lx, t), np.gradient(ly, t); d2x, d2y = np.gradient(d1x, t), np.gradient(d1y, t)
    curv = (d1x * d2y - d1y * d2x) / (d1x ** 2 + d1y ** 2) ** 1.5
    LC['curvature'] = np.nan; LC.loc[q.index, 'curvature'] = curv
    lam_corner = float(q.lam_s.values[1:-1][np.argmax(np.abs(curv[1:-1]))])       # reported only; not a defined corner (see docstring)
    LC.to_csv(f'{OUT}/lcurve.csv', index=False)
    log('trade-off curve (lam_d = 10):\n' + q[['lam_s', 'chi2', 'rough', 'rms_u_pct', 'rms_r_pct']].assign(curv=curv).round(4).to_string(index=False))
    log(f'maximum curvature at lam_s {lam_corner} (not used); using lam_s {GL["lam_s"]}, lam_d {GL["lam_d"]}, sigx {GL["sigx"]} km')
    for it in range(2):
        o = solve(); stats = irls_weights(o['m']); assemble(a.procs)
    o = solve(factor=True); m = o['m']; GL['cf'] = o['cf']
    GL['Adata'] = GL['A'][0] + GL['A'][1] + GL['A'][2] + GL['A'][3]
    res = DAT.d.values - G @ m; GL['res'] = res
    fit = {GROUPS[k]: dict(n=int((GL['grp'] == k).sum()), start_robust_sd_s=res0[GROUPS[k]], final_sigma_s=stats[GROUPS[k]]['sigma_s'],
                           final_rms_s=float(np.sqrt(np.mean(res[GL['grp'] == k] ** 2))), frac_zero_weight=stats[GROUPS[k]]['frac_zero']) for k in range(4)}
    log('fit:', json.dumps(fit))
    S = dict(grid=dict(GRID), cc=P['cc'], params=dict(lam_s=GL['lam_s'], lam_d=GL['lam_d'], sigx_km=GL['sigx'], lam_max_curvature_not_used=lam_corner, fcc=P['fcc'], minray=MINRAY, vpvs0=VPVS0),
             n_cells=nc, n_fine=int(P['CELL'].fine.sum()), n_plane=int(P['CELL'].plane.sum()), n_unknowns=off['N'], fit=fit, chi2=o['chi2'], main_blocks=summarise(m))
    CELL = P['CELL'].copy(); CELL['dlnVp'] = m[:nc]; CELL['dlnVpVs'] = m[nc:2 * nc]; CELL['VpVs'] = VPVS0 * np.exp(m[nc:2 * nc])
    np.savez(f'{OUT}/lattice.npz', pid_lat=P['pid_lat'], lo=P['lo'], shp=P['shp'])
    EVo = P['EV'].copy(); EVo['dt0_s'] = m[off['t0']:off['dx']]; dx = m[off['dx']:off['st']].reshape(ne, 3)
    EVo['dE_km'], EVo['dN_km'], EVo['dZ_km'] = dx.T
    for k in range(4):
        EVo['n_' + GROUPS[k]] = np.bincount(np.r_[DAT.ev_p.values[GL['grp'] == k], DAT.ev_m.values[(GL['grp'] == k) & (DAT.ev_m.values >= 0)]], minlength=ne)
    EVo.to_csv(f'{OUT}/events.csv', index=False)
    STo = P['ST'].copy(); STo['term_s'] = m[off['st']:]; STo['n'] = np.bincount(DAT.sid.values[DAT.sid.values >= 0], minlength=off['ns']); STo.to_csv(f'{OUT}/station_terms.csv', index=False)
    S['location_terms'] = dict(rms_E_km=float(dx[:, 0].std()), rms_N_km=float(dx[:, 1].std()), rms_Z_km=float(dx[:, 2].std()), dt0_median_s=float(np.median(EVo.dt0_s)),
                               dt0_robust_sd_s=float(1.4826 * np.median(np.abs(EVo.dt0_s - np.median(EVo.dt0_s)))))
    S['station_terms'] = {k: dict(n=int((STo.kind == k).sum()), sd_s=float(STo[STo.kind == k].term_s.std())) for k in ('P', 'SP')}
    CELL.to_csv(f'{OUT}/model.csv'); json.dump(S, open(f'{OUT}/summary.json', 'w'), indent=1)
    if a.quick:
        log(f'quick run done in {time.time() - t00:.0f} s'); return
    # ---- resolution, synthetic tests, variants, jackknife: one pool
    cols = np.arange(2 * nc)
    tasks_res = [cols[k::a.procs] for k in range(a.procs)]
    tasks_syn = [(f'cb_{k}_{nm}', k, ('checker', sh), 0.05, 11 + 7 * n) for n, (nm, sh) in enumerate((('aligned', 0.0), ('shifted', 0.5))) for k in 'ur']
    tasks_syn += [(f'cb_{k}_aligned_nonoise', k, ('checker', 0.0), 0.05, None) for k in 'ur']
    tasks_syn += [(f'spike_{k}_{b}', k, ('block', b), 0.05, 101 + n) for n, b in enumerate(BLOCKS) for k in 'ur']
    tasks_syn += [(f'spike_{k}_{b}_nonoise', k, ('block', b), 0.05, None) for b in BLOCKS for k in 'ur']
    hx, hz = (GRID['px'][2], GRID['pz'][2]) if GRID['plane'] is not None else (5, 4)
    PLANE = [(f'{f * hx}x{f * hz}km', f * hx, f * hz) for f in (1, 2)] + [('10x8km', 10, 8)]
    tasks_syn += [(f'pl_{k}_{nm}', k, ('plane', bx_, bz_), 0.05, 301 + n) for n, (nm, bx_, bz_) in enumerate(PLANE) for k in 'ur']
    tasks_syn += [('x_step_east_2pct', 'r', ('custom', 'step_east'), 0.02, None), ('x_step_east_2pct_Vp', 'u', ('custom', 'step_east'), 0.02, None),
                  ('x_thin_zone_5pct', 'r', ('custom', 'thin_zone'), 0.05, None), ('x_onesided_zone_5pct', 'r', ('custom', 'onesided_zone'), 0.05, None)]
    tasks_syn += [(f'loc_{nm}', 'x', ('loc', nm), 0.5, 500 + n) for n, nm in enumerate(('east_shallow_deeper', 'deep_deeper', 'slipbox_deeper', 'random'))]
    tasks_syn += [(f'sf_{n}', 'x', ('signflip',), 0.0, 700 + n) for n in range(NSF)]
    tasks_syn += [('noise_only', 'u', ('checker', 0.0), 0.0, 999)]
    L0, D0 = GL['lam_s'], GL['lam_d']
    tasks_var = [('P_only_codecheck', dict(groups=(0, 2))), ('catalogue_only', dict(groups=(0, 1))), ('catalogue_only_sigx0', dict(groups=(0, 1), sigx=0.0)),
                 ('cc_only', dict(groups=(2, 3))), ('reg_x0.33', dict(lam_s=L0 / 3, lam_d=D0 / 3)), ('reg_x3', dict(lam_s=L0 * 3, lam_d=D0 * 3))]
    tasks_var += [(f'sigx_{s}', dict(sigx=s)) for s in (0.0, 0.2, 0.5, 1.0, 2.0)]
    tasks_var += [('ccw_x0.5', dict(ccw=0.5)), ('ccw_x2', dict(ccw=2.0)), ('sigst_0.05', dict(sig_st=0.05)), ('sigst_1.0', dict(sig_st=1.0))]
    nrow = np.bincount(GL['cid'], minlength=len(P['codes']))
    jk = [int(c) for c in np.flatnonzero(nrow >= JKMIN)]
    tasks_jk = [(f'jk_{P["codes"][c]}', dict(drop_code=c)) for c in jk]
    log(f'tests: resolution {len(tasks_res)} chunks, synthetic {len(tasks_syn)}, variants {len(tasks_var)}, jackknife {len(tasks_jk)} stations '
        f'(>= {JKMIN} rows; {nrow[jk].sum() / nrow.sum() * 100:.0f} % of rows)')
    with Pool(a.procs) as p:
        r_res = p.map_async(run_res, tasks_res); r_syn = p.map_async(run_synth, tasks_syn, chunksize=1)
        r_var = p.map_async(run_variant, tasks_var + tasks_jk, chunksize=1)
        r_res, r_syn, r_var = r_res.get(), r_syn.get(), r_var.get()
    Rd = np.zeros(2 * nc); Sd = np.zeros(2 * nc)
    for c, rd, sd in r_res:
        Rd[c], Sd[c] = rd, sd
    CELL['R_Vp'], CELL['R_VpVs'], CELL['sd_Vp'], CELL['sd_VpVs'] = Rd[:nc], Rd[nc:], Sd[:nc], Sd[nc:]
    # synthetic tests
    SP = []; fine = CELL.fine.values
    SF = []
    for name, kind, pat, true, mu, mr in r_syn:
        if pat[0] == 'signflip':
            SF.append(np.r_[mu, mr]); continue
        if pat[0] == 'loc':
            S.setdefault('location_error_tests', {})[name] = {k: v for k, v in summarise(np.r_[mu, mr]).items() if 'VpVs' in k}; continue
        if pat[0] == 'custom':
            rec, oth = (mu, mr) if kind == 'u' else (mr, mu)
            sm = summarise(np.r_[mu, mr]); ts = summarise(np.r_[true, true])
            key = 'dlnVp_pct' if kind == 'u' else 'dlnVpVs_pct'
            S.setdefault('extra_synth', {})[name] = dict(true={c: ts[f'{c}_{key}'] for c in CONTRASTS}, recovered_VpVs={c: sm[f'{c}_dlnVpVs_pct'] for c in CONTRASTS},
                                                         recovered_Vp={c: sm[f'{c}_dlnVp_pct'] for c in CONTRASTS})
            continue
        if name == 'noise_only':
            CELL['noise_Vp'], CELL['noise_VpVs'] = mu, mr
            S['noise_only'] = dict(rms_dlnVp_pct_fine=100 * float(np.sqrt(np.mean(mu[fine] ** 2))), rms_dlnVpVs_pct_fine=100 * float(np.sqrt(np.mean(mr[fine] ** 2))),
                                   blocks=summarise(np.r_[mu, mr]))
            continue
        rec, oth = (mu, mr) if kind == 'u' else (mr, mu)
        if pat[0] in ('checker', 'plane'):
            CELL[name + '_true'], CELL[name + '_rec'], CELL[name + '_leak'] = true, rec, oth
            if pat[0] == 'plane':                                # statistics on the plane band (|y| < 3), source depths
                q = (CELL.y0.values >= -3) & (CELL.y1.values <= 3) & fine & (np.abs(true) > 0.02)
                qq = q & (CELL.x0.values >= -10) & (CELL.x1.values <= 45) & (CELL.z0.values >= 11) & (CELL.z1.values <= 29)
                for lab, w in (('band', q), ('x-10..45_z11..29', qq)):
                    S.setdefault('plane_checker', {})[f'{name}_{lab}'] = dict(n=int(w.sum()), corr=float(np.corrcoef(true[w], rec[w])[0, 1]), slope=float((true[w] @ rec[w]) / (true[w] @ true[w])),
                                                                              sign_ok=float((np.sign(true[w]) == np.sign(rec[w])).mean()), leak_rms_pct=100 * float(np.sqrt(np.mean(oth[w] ** 2))))
        else:
            b = BLOCKS[pat[1]]; x, y, z = GL['xyz']; outside = cell_mean(in_block(x, y, z, b).astype(float)) == 0
            SP.append(dict(test=name, param='Vp' if kind == 'u' else 'VpVs', block=pat[1], noise='nonoise' not in name, true_pct=5.0,
                           rec_block_pct=100 * block_mean(rec, b)[0], coverage=block_mean(rec, b)[1], rec_fraction=block_mean(rec, b)[0] / 0.05,
                           leak_other_param_block_pct=100 * block_mean(oth, b)[0], max_abs_outside_pct=100 * float(np.abs(rec[outside & fine]).max()),
                           rms_outside_pct=100 * float(np.sqrt(np.mean(rec[outside & fine] ** 2))),
                           **{'rec_' + c: v for c, v in summarise(np.r_[mu, mr]).items() if c.startswith(('fault_minus', 'slip_minus', 'east_minus'))}))
    SF = np.array(SF); sfb = pd.DataFrame([summarise(v) for v in SF])
    CELL['sf_sd_Vp'], CELL['sf_sd_VpVs'] = np.sqrt((SF ** 2).mean(0))[:nc], np.sqrt((SF ** 2).mean(0))[nc:]
    S['signflip_blocks_rms_pct'] = {c: float(np.sqrt((sfb[c] ** 2).mean())) for c in sfb.columns}
    S['signflip_blocks_maxabs_pct'] = {c: float(sfb[c].abs().max()) for c in sfb.columns}
    sfb.to_csv(f'{OUT}/signflip_blocks.csv', index=False)
    log('location-error tests (Vp/Vs, %):\n' + pd.DataFrame(S['location_error_tests']).round(2).to_string())
    log('extra synthetic tests:', json.dumps(S['extra_synth'], indent=1))
    log('real residuals, random sign per station: rms over draws (%):', {k: round(v, 2) for k, v in S['signflip_blocks_rms_pct'].items() if 'VpVs' in k})
    SP = pd.DataFrame(SP); SP.to_csv(f'{OUT}/spikes.csv', index=False)
    log('spike tests:\n' + SP.round(2).to_string(index=False))
    log('in-plane checkerboards:\n' + pd.DataFrame(S['plane_checker']).T.round(3).to_string())
    for k, col in (('u', 'R_Vp'), ('r', 'R_VpVs')):
        for nm in ('aligned', 'shifted', 'aligned_nonoise'):
            t, r = CELL[f'cb_{k}_{nm}_true'].values, CELL[f'cb_{k}_{nm}_rec'].values
            for lab, q in (('fine', fine), ('R>=0.3', fine & (CELL[col].values >= 0.3)), ('R>=0.5', fine & (CELL[col].values >= 0.5))):
                if q.sum() > 3:
                    S.setdefault('checkerboard', {})[f'{k}_{nm}_{lab}'] = dict(n=int(q.sum()), corr=float(np.corrcoef(t[q], r[q])[0, 1]),
                                                                                slope=float((t[q] @ r[q]) / (t[q] @ t[q])), sign_ok=float((np.sign(t[q]) == np.sign(r[q]))[np.abs(t[q]) > 0.02].mean()))
    log('checkerboard:', json.dumps(S['checkerboard']))
    # variants and jackknife
    V = []; MV = {}
    for name, o in r_var:
        MV[name] = o['m'][:2 * nc].astype(np.float32)
        if not name.startswith('jk_'):
            mm = o['m']; q = fine & (CELL.R_VpVs.values >= 0.3); qu = fine & (CELL.R_Vp.values >= 0.3)
            V.append(dict(variant=name, chi2=o['chi2'], n=o['n'], rms_dlnVp_pct=100 * float(np.sqrt(np.mean(mm[:nc][qu] ** 2))), rms_dlnVpVs_pct=100 * float(np.sqrt(np.mean(mm[nc:2 * nc][q] ** 2))),
                          corr_Vp_main=float(np.corrcoef(mm[:nc][qu], m[:nc][qu])[0, 1]),
                          corr_VpVs_main=float(np.corrcoef(mm[nc:2 * nc][q], m[nc:2 * nc][q])[0, 1]) if np.std(mm[nc:2 * nc][q]) > 0 else np.nan,
                          rms_diff_Vp_pct=100 * float(np.sqrt(np.mean((mm[:nc][qu] - m[:nc][qu]) ** 2))), rms_diff_VpVs_pct=100 * float(np.sqrt(np.mean((mm[nc:2 * nc][q] - m[nc:2 * nc][q]) ** 2))),
                          mean_VpVs_resolved=float(VPVS0 * np.exp(mm[nc:2 * nc][q]).mean()),
                          rms_dx_km=float(np.sqrt(np.mean(mm[off['dx']:off['st']] ** 2))), **summarise(mm)))
            CELL[f'v_{name}_dlnVp'], CELL[f'v_{name}_dlnVpVs'] = mm[:nc], mm[nc:2 * nc]
    V = pd.DataFrame([dict(variant='main', chi2=S['chi2'], n=len(DAT), mean_VpVs_resolved=float(VPVS0 * np.exp(m[nc:2 * nc][fine & (CELL.R_VpVs.values >= 0.3)]).mean()), rms_dlnVp_pct=100 * float(np.sqrt(np.mean(m[:nc][fine & (CELL.R_Vp.values >= 0.3)] ** 2))),
                           rms_dlnVpVs_pct=100 * float(np.sqrt(np.mean(m[nc:2 * nc][fine & (CELL.R_VpVs.values >= 0.3)] ** 2))), corr_Vp_main=1.0, corr_VpVs_main=1.0,
                           rms_diff_Vp_pct=0.0, rms_diff_VpVs_pct=0.0, rms_dx_km=float(np.sqrt(np.mean(dx ** 2))), **summarise(m))] + V)
    V.to_csv(f'{OUT}/variants.csv', index=False)
    log('variants:\n' + V.round(3).T.to_string())
    J = np.array([MV[n] for n, _ in tasks_jk]); nj = len(J)
    jsd = np.sqrt((nj - 1) / nj * ((J - J.mean(0)) ** 2).sum(0))
    CELL['jk_sd_Vp'], CELL['jk_sd_VpVs'] = jsd[:nc], jsd[nc:]
    CELL['jk_maxdev_Vp'], CELL['jk_maxdev_VpVs'] = np.abs(J - m[:2 * nc]).max(0)[:nc], np.abs(J - m[:2 * nc]).max(0)[nc:]
    np.savez(f'{OUT}/jackknife.npz', codes=np.array([n[3:] for n, _ in tasks_jk]), m=J, main=m[:2 * nc])
    JB = pd.DataFrame([dict(station=n[3:], **summarise(np.r_[MV[n]])) for n, _ in tasks_jk]); JB.to_csv(f'{OUT}/jackknife_blocks.csv', index=False)
    S['jackknife_blocks'] = {c: dict(main=S['main_blocks'][c], jk_sd=float(np.sqrt((nj - 1) / nj * ((JB[c] - JB[c].mean()) ** 2).sum())), min=float(JB[c].min()), max=float(JB[c].max()),
                                     station_min=str(JB.station[JB[c].idxmin()]), station_max=str(JB.station[JB[c].idxmax()])) for c in JB.columns[1:]}
    # ---- Furlong 2024 Vp and Vp/Vs on the model cells; in-situ comparison
    try:
        sys.path.insert(0, f'{ROOT}/scripts')
        from scipy.interpolate import RegularGridInterpolator
        from fig_repeater_raypaths_3d import load_model
        _, ll, _ = fault_frame(); tr = Transformer.from_crs('EPSG:4326', TM, always_xy=True)
        x, y, z = GL['xyz']; la, lo_ = ll(x, y); X, Y = tr.transform(lo_, la)
        vals = {}
        for ph in 'ps':
            xs, ys, zs, cube = load_model(ph)
            vals[ph] = RegularGridInterpolator((xs, ys, zs), cube)(np.c_[np.clip(X, xs[0], xs[-1]), np.clip(Y, ys[0], ys[-1]), np.clip(z, zs[0], zs[-1])])
        CELL['Vp_furlong'] = cell_mean(vals['p']); CELL['VpVs_furlong'] = cell_mean(vals['p'] / vals['s'])
        CELL['Vp'] = CELL.Vp_furlong * np.exp(CELL.dlnVp)
        q = fine & (CELL.R_VpVs.values >= 0.3)
        S['furlong'] = dict(n=int(q.sum()), VpVs_furlong_mean=float(CELL.VpVs_furlong[q].mean()), VpVs_furlong_sd=float(CELL.VpVs_furlong[q].std()),
                            VpVs_model_mean=float(CELL.VpVs[q].mean()), VpVs_model_sd=float(CELL.VpVs[q].std()),
                            corr_VpVs=float(np.corrcoef(CELL.VpVs[q], CELL.VpVs_furlong[q])[0, 1]),
                            blocks={b: dict(VpVs_furlong=block_mean(CELL.VpVs_furlong.values, bx)[0], VpVs_model=block_mean(CELL.VpVs.values, bx)[0],
                                            R_VpVs=block_mean(CELL.R_VpVs.values, bx)[0], jk_sd_pct=S['jackknife_blocks'][f'{b}_dlnVpVs_pct']['jk_sd']) for b, bx in BLOCKS.items()})
    except Exception as e:                                         # the comparison must not lose the inversion results
        log('Furlong comparison failed:', repr(e)); S['furlong'] = dict(error=repr(e))
    ins = {}
    for f in sorted(glob.glob(f'{D}/ferndale_vpvs_cc/insitu_*.json')):
        try:
            ins[os.path.basename(f)] = {b: bool(v.get('absolute_value_usable', False)) for b, v in json.load(open(f)).get('verdict', {}).items()}
        except Exception as e:
            ins[os.path.basename(f)] = dict(error=repr(e))
    S['insitu_absolute_value_usable'] = ins
    S['insitu_note'] = 'no in-situ block has a usable absolute Vp/Vs: no independent check of the level' if not any(v is True for d_ in ins.values() for v in d_.values()) else 'see flags'
    # plane-band cells: range of the cells that can be quoted (resolved, jackknife sd < 2 %)
    band = CELL.plane.values if CELL.plane.any() else (fine & (CELL.y0.values >= -3) & (CELL.y1.values <= 3))      # base grid: the y cell -2..2
    pl = band & (CELL.R_VpVs.values >= 0.3); ok = pl & (CELL.jk_sd_VpVs.values < 0.02)
    S['plane_cells'] = dict(n_plane=int(band.sum()), n_resolved=int(pl.sum()), n_jk_lt_2pct=int(ok.sum()), VpVs_p05=float(np.percentile(CELL.VpVs[ok], 5)),
                            VpVs_p50=float(np.percentile(CELL.VpVs[ok], 50)), VpVs_p95=float(np.percentile(CELL.VpVs[ok], 95)),
                            jk_sd_median_pct=100 * float(np.median(CELL.jk_sd_VpVs[pl])), jk_sd_max_pct=100 * float(CELL.jk_sd_VpVs[pl].max()),
                            signflip_sd_median_pct=100 * float(np.median(CELL.sf_sd_VpVs[pl])))
    S['source_region'] = dict(mean_VpVs_resolved=float(V.mean_VpVs_resolved[0]), range_over_variants=[float(V.mean_VpVs_resolved[~V.variant.isin(['P_only_codecheck', 'sigx_0.0', 'catalogue_only_sigx0'])].min()),
                                                                                                    float(V.mean_VpVs_resolved[~V.variant.isin(['P_only_codecheck', 'sigx_0.0', 'catalogue_only_sigx0'])].max())])
    if a.ref:
        R0 = json.load(open(f'{a.ref}/summary.json'))
        S['vs_ref'] = dict(ref=a.ref, ref_cc=R0.get('cc'), blocks={c: dict(this=S['main_blocks'][c], ref=R0['main_blocks'][c], diff=S['main_blocks'][c] - R0['main_blocks'][c],
                                                                        ref_jk_sd=R0['jackknife_blocks'][c]['jk_sd']) for c in S['main_blocks'] if c in R0['main_blocks']})
        S['vs_ref']['max_abs_diff_over_jk_sd_VpVs'] = float(max(abs(v['diff']) / v['ref_jk_sd'] for c, v in S['vs_ref']['blocks'].items() if 'VpVs' in c))
        log('block values vs reference run (Vp/Vs, %):\n' + pd.DataFrame({c: v for c, v in S['vs_ref']['blocks'].items() if 'VpVs' in c}).T.round(2).to_string())
    S['runtime_s'] = time.time() - t00
    CELL.to_csv(f'{OUT}/model.csv'); json.dump(S, open(f'{OUT}/summary.json', 'w'), indent=1)
    log('blocks (model vs Furlong):', json.dumps(S['furlong'], indent=1))
    log('jackknife blocks:', json.dumps(S['jackknife_blocks'], indent=1))
    log(f'done in {time.time() - t00:.0f} s')


if __name__ == '__main__':
    main()
