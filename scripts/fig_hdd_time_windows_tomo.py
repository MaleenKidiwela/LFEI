"""Time-window small multiples (as scripts/fig_hdd_time_windows.py, run_main relocations) with the Furlong et al. (2024) 3-D model as
background (user 2026-12-02: 'put the tomography on the background', 'might need 3 figures'). One figure per quantity: dVp, dVs,
d(Vp/Vs) = % difference from the depth-layer mean of well-sampled nodes (coverage >= COVMIN) within x -40..80, y -40..40 km
(same reference as scripts/fig_fd_tomo_faultplane.py anom). Map (left): anomaly averaged over 17-25 km depth (the seismicity depths);
section (right): anomaly on the fault plane (y = 0). White veil: poorly sampled.
Usage: python -I scripts/fig_hdd_time_windows_tomo.py [pm|sm|vpvs|all] -> figures/hdd_time_windows_tomo_{dvp,dvs,dvpvs}.{png,pdf}"""
import sys, numpy as np, pandas as pd
from scipy.interpolate import griddata
sys.path.insert(0, '/home/seismic/LFE/scripts')
import posterfig as PF  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
R0 = '/home/seismic/LFE'; ARG = sys.argv[1] if len(sys.argv) > 1 else 'all'; sys.argv = sys.argv[:1]
src = open(f'{R0}/scripts/poster_ferndale_fault_slip.py').read(); exec(src[:src.index('Ev = pd.read_csv')], globals())
PF.style(); COVMIN = 10.0; ZMAP = (17, 25)
M = {}
for k in ('pm', 'sm', 'pc', 'sc'):
    T = pd.read_csv(f'{R0}/data/velocity/furlong2024/{k}.llzv.gz', sep=r'\s+', header=None, names=['lon', 'lat', 'z', 'v'])
    M[k] = T[T.lon.between(-125.5, -123.0) & T.lat.between(39.9, 41.4) & (T.z <= 36)].reset_index(drop=True)
G = M['pm'][['lon', 'lat', 'z']].copy(); G['x'], G['y'] = xy(G.lat.values, G.lon.values)
G['pm'], G['sm'] = M['pm'].v.values, M['sm'].v.values; G['vpvs'] = G.pm / G.sm; G['cov'] = np.minimum(M['pc'].v.values, M['sc'].v.values)
REF = G[(G['cov'] >= COVMIN) & G.x.between(-40, 80) & G.y.between(-40, 40)].groupby('z')[['pm', 'sm', 'vpvs']].mean()
for k in ('pm', 'sm', 'vpvs'):
    G['d' + k] = 100 * (G[k] / G.z.map(REF[k]) - 1)
ZL = np.unique(G.z)
# section on the plane
sx = np.arange(-15, 50.01, 0.25); SEC = {}
for k in ('dpm', 'dsm', 'dvpvs', 'cov'):
    SEC[k] = np.full((len(ZL), len(sx)), np.nan)
for iz, z in enumerate(ZL):
    L = G[G.z == z]
    for k in SEC:
        SEC[k][iz] = griddata(L[['x', 'y']].values, L[k].values, np.c_[sx, np.zeros_like(sx)], method='linear')
# map: average over ZMAP of the anomaly on a regular x-y grid
mx, my = np.arange(-15, 50.01, 0.5), np.arange(-12, 8.01, 0.5); MX, MY = np.meshgrid(mx, my); MAP = {}
Lz = G[G.z.between(*ZMAP)]
for k in ('dpm', 'dsm', 'dvpvs', 'cov'):
    acc = []
    for z, L in Lz.groupby('z'):
        acc.append(griddata(L[['x', 'y']].values, L[k].values, (MX, MY), method='linear'))
    MAP[k] = np.nanmean(acc, 0) if k != 'cov' else np.nanmin(acc, 0)
D = pd.read_csv(f'{R0}/data/sci/ferndale_hypodd/run_main/reloc.csv'); D['x'], D['y'] = xy(D.lat, D.lon); D['t'] = pd.to_datetime(D.time.str[:19])
W = [('2014-01-01', '2015-09-01', 'Jan 2014 – Aug 2015', 'incl. the 2014 Fortuna swarm', '#009E73'),
     ('2015-09-01', '2021-12-20 20:10', 'Sep 2015 – 20 Dec 2021', 'interseismic, incl. the 2015–16 swarm', '#0072B2'),
     ('2021-12-20 20:10', '2022-12-20 10:34', '20 Dec 2021 – 20 Dec 2022', 'Petrolia doublet to the M6.4', '#CC79A7'),
     ('2022-12-20 10:34', '2024-12-05 18:44', '20 Dec 2022 – 5 Dec 2024', 'M6.4 and aftershocks, to the M7.0', '#D55E00'),
     ('2024-12-05 18:44', '2027-01-01', '5 Dec 2024 – Nov 2026', 'after the M7.0', '#E69F00')]
coast = pd.read_csv(f'{R0}/data/maps/coast_ne10m_mtj.csv')
sz = lambda m: 6 + 5 * np.clip(m, 0.5, 4.7) ** 2
Q = {'pm': ('dpm', 'dVp (%)', 'RdBu', 10, 'dvp', 'red = slower'), 'sm': ('dsm', 'dVs (%)', 'RdBu', 10, 'dvs', 'red = slower'),
     'vpvs': ('dvpvs', 'd(Vp/Vs) (%)', 'RdBu_r', 3, 'dvpvs', 'red = higher Vp/Vs')}
for q in (['pm', 'sm', 'vpvs'] if ARG == 'all' else [ARG]):
    key, lab, cm, VM, tag, sense = Q[q]
    fig, A = plt.subplots(len(W), 2, figsize=(23, 3.75 * len(W)), gridspec_kw=dict(wspace=0.06, hspace=0.36))
    for i, (a, b, wl, desc, c) in enumerate(W):
        s = D[(D.t >= a) & (D.t < b)]; o = D.drop(s.index)
        am, ax = A[i]
        im = am.pcolormesh(mx, my, MAP[key], cmap=cm, vmin=-VM, vmax=VM, shading='nearest', alpha=0.85, zorder=0)
        am.contourf(mx, my, (MAP['cov'] < COVMIN).astype(float), levels=[0.5, 1.5], colors=['white'], alpha=0.7, zorder=0.5)
        ax.pcolormesh(sx, ZL, SEC[key], cmap=cm, vmin=-VM, vmax=VM, shading='nearest', alpha=0.85, zorder=0)
        ax.contourf(sx, ZL, (SEC['cov'] < COVMIN).astype(float), levels=[0.5, 1.5], colors=['white'], alpha=0.7, zorder=0.5)
        for _, g in coast.groupby('seg'):
            cx, cy = xy(g.lat.values, g.lon.values); am.plot(cx, cy, color='k', lw=1, zorder=1)
        am.axhline(0, color='k', lw=1.2, ls='--', alpha=.6, zorder=1)
        am.scatter(o.x, o.y, s=sz(o.mag) * .5, c='#4d4d4d', lw=0, alpha=0.35, zorder=2)
        ax.scatter(o.x, o.depth, s=sz(o.mag) * .5, c='#4d4d4d', lw=0, alpha=0.35, zorder=2)
        am.scatter(s.x, s.y, s=sz(s.mag), c=c, lw=.6, edgecolor='k', alpha=.95, zorder=3)
        ax.scatter(s.x, s.depth, s=sz(s.mag), c=c, lw=.6, edgecolor='k', alpha=.95, zorder=3)
        for qq, zz in ((am, 0), (ax, 17.6)):
            qq.plot(0, zz, '*', ms=20, mfc='white' if i < 3 else PF.STAR, mec=PF.INK, mew=1.2, zorder=5)
        am.set_xlim(-15, 50); am.set_ylim(-12, 8); am.set_aspect('equal'); ax.set_xlim(-15, 50); ax.set_ylim(30, 12); ax.set_aspect('equal')
        am.set_ylabel('across fault (km)'); ax.set_ylabel('depth (km)')
        am.text(0, 1.05, f'{"abcde"[i]}. {wl}:  {desc}  ({len(s)} events)', transform=am.transAxes, fontsize=18, fontweight='bold', color=c, va='bottom')
        if i == len(W) - 1:
            am.set_xlabel('along fault (km, ENE →)'); ax.set_xlabel('along fault (km, ENE →)')
    cax = fig.add_axes([0.92, 0.35, 0.012, 0.3]); cb = fig.colorbar(im, cax=cax); cb.set_label(f'{lab}, {sense}', fontsize=15)
    fig.suptitle(f'Ferndale fault earthquakes by time window on the Furlong et al. (2024) {lab.split(" ")[0]} anomaly ({len(D):,} hypoDD events)',
                 fontsize=23, fontweight='bold', y=0.958)
    fig.text(0.5, 0.928, f'Left: map, anomaly averaged over {ZMAP[0]}–{ZMAP[1]} km depth.  Right: anomaly on the fault plane.  Anomaly = % from the layer mean at '
             'each depth; white veil = poorly sampled; model nodes ~3 km (features < ~6 km not resolved).  Dark dots = events at other times.',
             ha='center', fontsize=14, color=PF.MUTED)
    PF.OUT = f'{R0}/figures'; PF.save(fig, f'hdd_time_windows_tomo_{tag}')
