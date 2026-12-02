"""The Furlong et al. (2024) 3-D velocity model ON the 2022 M6.4 Ferndale fault plane (user 2026-12-02: 'get the best one, 3D,
cross section is the fault'). Best PUBLIC 3-D model for the area (Benz 2024 data release doi 10.5066/P14QGYIY; ~3 km nodes, 0.5 km in
depth). The higher-resolution triple-difference model of Guo, McGuire & Zhang (2021; used by Guo et al. 2025 for the Ferndale sequence)
is not publicly released (shared by the authors on request).
Plane: the aftershock plane is vertical within ~3 deg (cc hypoDD), so the plane is y = 0 of the fault coordinates of
scripts/poster_ferndale_fault_slip.py (x along strike from the M6.4 epicentre, + ENE). Model sampled on the plane by linear interpolation
per depth level; panels Vp, Vs, Vp/Vs; white veil = poorly sampled (min(P, S) ray-derivative weight sum < COVMIN).
Overlay: Shelly et al. (2024) depth-constrained slip contours 0.5 / 1 / 1.5 m; cc-relocated earthquakes within +-1.5 km of the plane by group.
-> figures/fd_tomo_faultplane.{png,pdf}
ANOMALY VERSION (argument 'anom'): each quantity as % difference from its depth-layer mean over well-sampled nodes (coverage >= COVMIN)
within x -40..80, y -40..40 km of the fault coordinates -> figures/fd_tomo_faultplane_anom.{png,pdf}"""
import sys, numpy as np, pandas as pd
from scipy.interpolate import griddata
sys.path.insert(0, '/home/seismic/LFE/scripts')
import posterfig as PF  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
R0 = '/home/seismic/LFE'; ANOM = 'anom' in sys.argv[1:]; sys.argv = sys.argv[:1]
_g = {}; _s = open(f'{R0}/scripts/poster_ferndale_fault_slip.py').read(); exec(_s[:_s.index('Ev = pd.read_csv')], _g); xy, AZF = _g['xy'], _g['AZF']
PF.style(); COVMIN = 10.0; ZMAX = 35; W = 1.5
M = {}
for k in ('pm', 'sm', 'pc', 'sc'):
    D = pd.read_csv(f'{R0}/data/velocity/furlong2024/{k}.llzv.gz', sep=r'\s+', header=None, names=['lon', 'lat', 'z', 'v'])
    M[k] = D[D.lon.between(-125.4, -123.3) & D.lat.between(40.0, 41.2) & (D.z <= ZMAX + 1)].reset_index(drop=True)
G = M['pm'][['lon', 'lat', 'z']].copy(); G['x'], G['y'] = xy(G.lat.values, G.lon.values)
for k in M:
    G[k] = M[k].v.values
G['vpvs'] = G.pm / G.sm; G['cov'] = np.minimum(G.pc, G.sc); ZL = np.unique(G.z)
REF = G[(G['cov'] >= COVMIN) & G.x.between(-40, 80) & G.y.between(-40, 40)].groupby('z')[['pm', 'sm', 'vpvs']].mean()
if ANOM:
    for k in ('pm', 'sm', 'vpvs'):
        G[k] = 100 * (G[k] / G.z.map(REF[k]) - 1)
px = np.arange(-25, 60.01, 0.5); py = np.zeros_like(px)
sec = {k: np.full((len(ZL), len(px)), np.nan) for k in ('pm', 'sm', 'vpvs', 'cov')}
for iz, z in enumerate(ZL):
    L = G[G.z == z]
    for k in sec:
        sec[k][iz] = griddata(L[['x', 'y']].values, L[k].values, np.c_[px, py], method='linear')
R = pd.read_csv(f'{R0}/data/sci/ferndale_hypodd/run_cc_v2_main/reloc.csv'); R['x'], R['y'] = xy(R.lat.values, R.lon.values)
R['g'] = R.grp.replace({'patch (other years)': 'interseismic', '2015-16 swarm': 'interseismic'}); R = R[R.y.abs() <= W]
COL = {'Fortuna 2014': '#5e3c99', 'M6.4 + aftershocks': 'k', 'interseismic': '#0072B2', 'other': '0.45'}
F0 = f'{R0}/data/faults/ffm/shelly2024/Model_Depth_Constrained/Model_Depth_Constrained/73821036.fsp'
rows, seg, segs = [], -1, []
for ln in open(F0):
    if ln.startswith('% SEGMENT'):
        seg += 1; segs.append(float(ln.split('STRIKE =')[1].split()[0]))
    elif not ln.startswith('%') and ln.strip():
        rows.append([seg] + [float(v) for v in ln.split()])
S = pd.DataFrame(rows, columns=['seg', 'lat', 'lon', 'X', 'Y', 'z', 'slip', 'rake', 'trup', 'rise', 'mo'])
S['x'], _ = xy(S.lat.values, S.lon.values); S['h'] = 1.6 * np.cos(np.radians(np.array([segs[int(k)] for k in S.seg]) - AZF))
gx = np.arange(-25, 60, 0.1); gz = np.arange(0, ZMAX, 0.1); RS = np.zeros((len(gz), len(gx)))
for r in S.itertuples():
    RS[np.ix_((gz >= r.z - 1.6) & (gz < r.z + 1.6), (gx >= r.x - r.h) & (gx < r.x + r.h))] += r.slip
VAR0 = [('pm', 'Vp (km/s)', 'turbo_r', (5.0, 8.0), 0.25), ('sm', 'Vs (km/s)', 'turbo_r', (2.9, 4.6), 0.15), ('vpvs', 'Vp/Vs', 'RdYlBu_r', (1.66, 1.86), 0.02)]
VAR = VAR0 if not ANOM else [('pm', 'dVp (%)', 'RdBu', (-10, 10), 2.0), ('sm', 'dVs (%)', 'RdBu', (-10, 10), 2.0), ('vpvs', 'd(Vp/Vs) (%)', 'RdBu_r', (-3, 3), 0.5)]
fig, AX = plt.subplots(3, 1, figsize=(17, 17), sharex=True, gridspec_kw=dict(hspace=0.12))
for a, (k, lab, cm, lim, dl) in zip(AX, VAR):
    im = a.pcolormesh(px, ZL, sec[k], cmap=cm, vmin=lim[0], vmax=lim[1], shading='nearest')
    cs = a.contour(px, ZL, sec[k], levels=np.arange(lim[0], lim[1] + 1e-6, dl), colors='k', linewidths=0.5, alpha=0.55)
    a.clabel(cs, fmt=('%+.1f' if ANOM else '%.2f'), fontsize=8)
    a.contourf(px, ZL, (sec['cov'] < COVMIN).astype(float), levels=[0.5, 1.5], colors=['white'], alpha=0.7)
    c2 = a.contour(gx, gz, RS, levels=[0.5, 1.0, 1.5], colors='m', linewidths=[1.2, 2.0, 2.8])
    for g in ('other', 'interseismic', 'M6.4 + aftershocks', 'Fortuna 2014'):
        s = R[R.g == g]; a.scatter(s.x, s.depth, s=6 if g != 'other' else 4, c=COL[g], lw=0, alpha=0.75,
                                   label={'M6.4 + aftershocks': 'M6.4 aftershocks', 'interseismic': 'interseismic clusters'}.get(g, g))
    a.plot(0, 17.6, '*', ms=20, mfc=PF.STAR, mec='k', zorder=6)
    a.set_ylim(ZMAX, 5); a.set_ylabel('depth (km)')
    cb = fig.colorbar(im, ax=a, pad=0.01, shrink=0.9); cb.set_label(lab)
    a.set_title(f'{lab} on the fault plane' + (' (relative to the layer mean at each depth)' if ANOM else ''), loc='left', fontsize=15, fontweight='bold')
AX[0].legend(loc='lower left', fontsize=11, markerscale=3, ncol=4)
AX[0].plot([], [], 'm-', lw=2, label='2022 slip 0.5 / 1 / 1.5 m'); AX[0].legend(loc='lower left', fontsize=11, markerscale=3, ncol=5)
AX[-1].set_xlabel('distance along the Ferndale fault (km, ENE →), x = 0 at the M6.4 epicentre')
fig.suptitle('Furlong et al. (2024) 3-D velocity ' + ('anomalies' if ANOM else 'model') + ' on the 2022 M6.4 Ferndale fault plane', fontsize=20, fontweight='bold', y=(0.99 if ANOM else 0.945))
fig.text(0.5, (0.955 if ANOM else 0.915), 'Best public 3-D model (nodes ~3 km, smoothed: features < ~6 km not resolved). White veil: poorly sampled. '
         'Earthquakes within ±1.5 km of the plane (cc hypoDD).' + ('\nAnomaly = % difference from the mean of well-sampled nodes at the same depth within ~40-80 km of the fault; red = slow (dVp, dVs) or high (Vp/Vs).' if ANOM else ''), ha='center', fontsize=12.5, color=PF.MUTED)
fig.subplots_adjust(top=0.885 if ANOM else 0.9)
PF.OUT = f'{R0}/figures'; PF.save(fig, 'fd_tomo_faultplane' + ('_anom' if ANOM else ''))
for k in ('pm', 'sm', 'vpvs'):
    m = (ZL >= 14) & (ZL <= 22); xm = (px >= 0) & (px <= 16)
    print(k, 'on-plane slip box', round(np.nanmean(sec[k][np.ix_(m, xm)]), 3), '| Fortuna x 26-31, 15-22 km', round(np.nanmean(sec[k][np.ix_((ZL >= 15) & (ZL <= 22), (px >= 26) & (px <= 31))]), 3))
