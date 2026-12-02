"""Velocity cross-sections of the Furlong et al. (2024) 3-D tomography (Benz 2024 data release, doi 10.5066/P14QGYIY;
data/velocity/furlong2024/{pm,sm,pc,sc}.llzv.gz: lon, lat, depth (km), value; ~3 km horizontal, 0.5 km vertical nodes) through the
2022 M6.4 Ferndale fault (user 2026-12-02). Sections in the fault coordinates of scripts/poster_ferndale_fault_slip.py:
  A  along strike, y = 0 (x -25..60 km);  B  across at x = 8 km (centre of the 2022 slip);  C  across at x = 28 km (Fortuna patch).
Rows: Vp, Vs, Vp/Vs (= Vp/Vs of the model). Grey shading: poorly sampled cells (P or S ray-derivative weight sum < COVMIN, from pc/sc).
Overlay: cc hypoDD relocations (run_cc_v2_main) within +-3 km of the section; A also outlines the Shelly et al. (2024) depth-constrained
slip (> 0.5 m, summed raster as scripts/fig_fd_alongstrike.py). -> figures/fd_tomo_sections.{png,pdf}
ON-PLANE VERSION (env PLANE=1): only the fault-plane section (y = 0, the aftershock plane is vertical within 3 deg), slip contours 0.5/1/1.5 m,
events within +-1.5 km -> figures/fd_tomo_faultplane.{png,pdf}"""
import sys, numpy as np, pandas as pd
from scipy.interpolate import griddata
sys.path.insert(0, '/home/seismic/LFE/scripts')
import posterfig as PF  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
R0 = '/home/seismic/LFE'; sys.argv = sys.argv[:1]
_g = {}; _s = open(f'{R0}/scripts/poster_ferndale_fault_slip.py').read(); exec(_s[:_s.index('Ev = pd.read_csv')], _g); xy, AZF = _g['xy'], _g['AZF']
PF.style(); COVMIN = 10.0; ZMAX = 35; W = 3.0
M = {}
for k in ('pm', 'sm', 'pc', 'sc'):
    D = pd.read_csv(f'{R0}/data/velocity/furlong2024/{k}.llzv.gz', sep=r'\s+', header=None, names=['lon', 'lat', 'z', 'v'])
    D = D[D.lon.between(-125.6, -123.0) & D.lat.between(39.8, 41.4) & (D.z <= ZMAX + 1)]
    M[k] = D.reset_index(drop=True)
assert all((M[k][['lon', 'lat', 'z']].values == M['pm'][['lon', 'lat', 'z']].values).all() for k in M)
G = M['pm'][['lon', 'lat', 'z']].copy(); G['x'], G['y'] = xy(G.lat.values, G.lon.values)
for k in M:
    G[k] = M[k].v.values
G['vpvs'] = G.pm / G.sm; G['cov'] = np.minimum(G.pc, G.sc)
ZL = np.unique(G.z)

def section(px, py):
    out = {k: np.full((len(ZL), len(px)), np.nan) for k in ('pm', 'sm', 'vpvs', 'cov')}
    for iz, z in enumerate(ZL):
        L = G[G.z == z]
        for k in out:
            out[k][iz] = griddata(L[['x', 'y']].values, L[k].values, np.c_[px, py], method='linear')
    return out

R = pd.read_csv(f'{R0}/data/sci/ferndale_hypodd/run_cc_v2_main/reloc.csv'); R['x'], R['y'] = xy(R.lat.values, R.lon.values)
# slip raster along strike (as fig_fd_alongstrike.py)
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

SEC = [('A  along the fault (y = 0)', np.arange(-25, 60.01, 0.5), None, 'x'),
       ('B  across at x = 8 km (2022 slip centre)', None, 8.0, 'y'),
       ('C  across at x = 28 km (Fortuna patch)', None, 28.0, 'y')]
VAR = [('pm', 'Vp (km/s)', 'turbo_r', (4.5, 8.0)), ('sm', 'Vs (km/s)', 'turbo_r', (2.6, 4.6)), ('vpvs', 'Vp/Vs', 'RdYlBu_r', (1.65, 1.90))]
fig, AX = plt.subplots(3, 3, figsize=(24, 15), gridspec_kw=dict(width_ratios=[1.7, 1, 1], hspace=0.32, wspace=0.18))
for j, (title, xs, x0, ax_) in enumerate(SEC):
    if ax_ == 'x':
        px = xs; py = np.zeros_like(px); h = px; ev = R[R.y.abs() <= W]; eh = ev.x
    else:
        py = np.arange(-25, 25.01, 0.5); px = np.full_like(py, x0); h = py; ev = R[(R.x - x0).abs() <= W]; eh = ev.y
    sec = section(px, py)
    for i, (k, lab, cm, lim) in enumerate(VAR):
        a = AX[i, j]
        im = a.pcolormesh(h, ZL, sec[k], cmap=cm, vmin=lim[0], vmax=lim[1], shading='nearest')
        a.contourf(h, ZL, (sec['cov'] < COVMIN).astype(float), levels=[0.5, 1.5], colors=['white'], alpha=0.65)
        a.contour(h, ZL, sec[k], levels=np.arange(lim[0], lim[1], 0.5 if k != 'vpvs' else 0.05), colors='k', linewidths=0.4, alpha=0.5)
        a.scatter(eh, ev.depth, s=4, c='k', lw=0, alpha=0.7)
        if ax_ == 'x':
            a.contour(gx, gz, RS, levels=[0.5], colors='m', linewidths=1.8)
            a.plot(0, 17.6, '*', ms=16, mfc=PF.STAR, mec='k')
        else:
            a.axvline(0, color='#D55E00', lw=1, ls='--')
        a.set_ylim(ZMAX, 0); a.set_xlim(h.min(), h.max())
        if j == 0:
            a.set_ylabel('depth (km)')
        if i == 0:
            a.set_title(title, loc='left', fontsize=14, fontweight='bold')
        a.set_xlabel('along fault x (km, ENE →)' if ax_ == 'x' else 'across fault y (km, NNW →)')
        if j == 2:
            cb = fig.colorbar(im, ax=a, shrink=0.85); cb.set_label(lab)
        else:
            a.text(0.01, 0.03, lab, transform=a.transAxes, fontsize=11, fontweight='bold', bbox=dict(fc='w', ec='none', alpha=0.7))
fig.suptitle('Furlong et al. (2024) 3-D velocity model through the 2022 M6.4 Ferndale fault', fontsize=20, fontweight='bold', y=0.97)
fig.text(0.5, 0.935, f'Black dots: cc-relocated earthquakes within ±{W:.0f} km of each section; magenta (A): 2022 slip > 0.5 m (Shelly et al. 2024); '
         f'white veil: poorly sampled (P or S coverage < {COVMIN:g}); dashed (B, C): fault plane. Model nodes ~3 km apart, so features < ~6 km are not resolved.',
         ha='center', fontsize=12, color=PF.MUTED)
PF.OUT = f'{R0}/figures'; PF.save(fig, 'fd_tomo_sections')
for k in ('pm', 'sm', 'vpvs'):
    L = G[G.z.between(14, 22) & G.x.between(0, 16) & (G.y.abs() <= 3)]
    print(k, 'slip box 14-22 km mean', round(L[k].mean(), 3), 'n', len(L))
