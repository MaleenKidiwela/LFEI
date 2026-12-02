#!/usr/bin/env python
"""(2026-12-01, user: 'plot all relocated earthquakes in the cross section with slab') Quick look.
Across-fault depth sections (true scale) of the whole hypoDD-relocated catalogue (data/sci/ferndale_hypodd/run_main/reloc.csv)
in 5 slices along the 2022 M6.4 fault (fault frame of poster_ferndale_fault_slip.py: x along, az 72.3; y across, + = NNW),
with three plate-interface / slab models sampled across each slice (mean over the slice):
 Slab2 (Hayes 2018, data/slab/cas_slab2_dep_02.24.18.xyz), McCrory et al. 2012 (DS633), Bloch et al. 2023 t (top of the
 low-velocity layer) and m (slab Moho) grids. Events coloured by period between the big quakes; repeater events
 (sci_creep fixed_90 uniform) circled. Output figures/hdd_slab_sections.png."""
import numpy as np
import pandas as pd
import h5py
from scipy.interpolate import LinearNDInterpolator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

R0 = '/home/seismic/LFE'
src = open(f'{R0}/scripts/poster_ferndale_fault_slip.py').read()
exec(src[:src.index('Ev = pd.read_csv')], globals())          # xy(lat, lon) -> fault frame (km)
R = pd.read_csv(f'{R0}/data/sci/ferndale_hypodd/run_main/reloc.csv')
R['x'], R['y'] = xy(R.lat, R.lon)
R['t'] = pd.to_datetime(R.time, format='mixed', utc=True).dt.tz_localize(None)
REP = pd.read_parquet(f'{R0}/data/sci/continuous_creep/creep_events_fixed_90_uniform.parquet')
R['rep'] = R.id.isin(REP.EventID)
LA, LO = (39.9, 41.1), (-125.0, -123.4)


def model(lon, lat, z):
    m = (lat >= LA[0]) & (lat <= LA[1]) & (lon >= LO[0]) & (lon <= LO[1]) & np.isfinite(z)
    x, y = xy(lat[m], lon[m])
    return LinearNDInterpolator(np.c_[x, y], z[m])


S = pd.read_csv(f'{R0}/data/slab/cas_slab2_dep_02.24.18.xyz', header=None, names=['lon', 'lat', 'z'])
MOD = {'Slab2': (model(S.lon.values - 360, S.lat.values, -S.z.values), '#2c7fb8', '-')}
M = pd.read_csv(f'{R0}/data/slab/mccrory/DS633_Data/DS633_ASCII_GIS_Data/Modeled_slab_XYZ_Grid_GCS_WGS84.txt')
MOD['McCrory 2012'] = (model(M.Longitude.values, M.Latitude.values, -M.Depth_km.values), '#d95f02', '--')
for k, lab, ls in (('t', 'Bloch 2023 top (t)', '-.'), ('m', 'Bloch 2023 slab Moho (m)', ':')):
    f = h5py.File(f'{R0}/data/slab/bloch2023/grids_masked/{k}_depth_masked.nc', 'r')
    lo, la = np.meshgrid(f['lon'][:], f['lat'][:])
    z = np.array(f['z'][:], float)
    if k == 't':
        g = h5py.File(f'{R0}/data/slab/bloch2023/grids_unmasked/t_depth.nc', 'r')
        z = np.where(np.isfinite(z), z, np.array(g['z'][:], float))
    z = np.abs(z)                                                   # km below sea level
    MOD[lab] = (model(lo.ravel(), la.ravel(), z.ravel()), '#1b9e77' if k == 't' else '#7570b3', ls)

SL = [(-15, 0), (0, 10), (10, 20), (20, 30), (30, 45)]
YW = 14
per = [('2014-01-01', '2021-12-20 20:10', '#7570b3', '2014 – 2021 M6.2'),
       ('2021-12-20 20:10', '2022-12-20 10:34', '#e7298a', '2021 M6.2 – 2022 M6.4'),
       ('2022-12-20 10:34', '2024-12-05 18:44', '#d95f02', '2022 M6.4 – 2024 M7.0'),
       ('2024-12-05 18:44', '2027-01-01', '#a6761d', 'after 2024 M7.0')]
fig = plt.figure(figsize=(22, 13))
gs = fig.add_gridspec(2, len(SL), height_ratios=[0.8, 1], hspace=0.28, wspace=0.06)
a0 = fig.add_subplot(gs[0, :])
axs = [fig.add_subplot(gs[1, k]) for k in range(len(SL))]
for ax in axs[1:]:
    ax.sharey(axs[0]); ax.tick_params(labelleft=False)           # noqa: E702
# along-fault section, events within +-7 km, models on the fault line (y = 0)
g = R[R.y.abs() <= 7]
for t0, t1, c, lab in per:
    q = g[(g.t >= pd.Timestamp(t0)) & (g.t < pd.Timestamp(t1))]
    a0.scatter(q.x, q.depth, s=7, color=c, lw=0, alpha=0.75)
a0.scatter(g[g.rep].x, g[g.rep].depth, s=34, facecolor='none', edgecolor='k', lw=0.8)
xx = np.linspace(-20, 45, 131)
for lab, (fz, c, ls) in MOD.items():
    a0.plot(xx, fz(np.c_[xx, np.zeros_like(xx)]), ls, color=c, lw=2)
for a, b in SL[1:]:
    a0.axvline(a, color='0.6', lw=0.8, ls=(0, (2, 3)))
a0.set_xlim(-20, 45); a0.set_ylim(32, 5); a0.set_aspect('equal')            # noqa: E702
a0.set_xlabel('along the 2022 fault (km, WSW ← → ENE); dotted lines = the slices below', fontsize=9)
a0.set_ylabel('depth (km)')
a0.set_title('(a) Along the fault (events within ±7 km); the slab dips mostly in this direction', loc='left', fontsize=11)
a0.text(29, 6.5, 'Fortuna', color='#5e3c99', fontsize=10, fontweight='bold', ha='center')
a0.grid(color='0.92')
ys = np.linspace(-YW, YW, 57)
for ax, (a, b) in zip(axs, SL):
    g = R[(R.x >= a) & (R.x < b) & (R.y.abs() <= YW)]
    for t0, t1, c, lab in per:
        q = g[(g.t >= pd.Timestamp(t0)) & (g.t < pd.Timestamp(t1))]
        ax.scatter(q.y, q.depth, s=7, color=c, lw=0, alpha=0.75, label=f'{lab}')
    r = g[g.rep]
    ax.scatter(r.y, r.depth, s=34, facecolor='none', edgecolor='k', lw=0.8, label='repeating earthquakes')
    xs = np.linspace(a, b, 11)
    for lab, (fz, c, ls) in MOD.items():
        Z = np.array([fz(np.c_[np.full_like(ys, x_), ys]) for x_ in xs])
        with np.errstate(all='ignore'):
            ax.plot(ys, np.nanmean(Z, 0), ls, color=c, lw=2, label=lab)
    ax.axvline(0, color='0.5', lw=0.8, ls=(0, (2, 3)))
    ax.set_title(f'{a} to {b} km along the fault ({len(g)} events)' + ('\nFortuna' if a == 20 else '\nM6.4 hypocentre' if a == 0 else '\n'),
                 fontsize=10)
    ax.set_xlim(-YW, YW); ax.set_ylim(32, 5); ax.set_aspect('equal')       # noqa: E702
    ax.set_xlabel('across the fault (km)\n← SSE      NNW →', fontsize=9)
    ax.grid(color='0.92')
axs[0].set_ylabel('depth (km)')
h, l = axs[2].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=5, fontsize=9, markerscale=1.6, frameon=False, bbox_to_anchor=(0.5, -0.04))
fig.suptitle('Relocated earthquakes (hypoDD, Jan 2014 – Nov 2026) across the 2022 M6.4 fault, with three slab models (true scale)',
             fontsize=13, fontweight='bold', y=0.93)
fig.savefig(f'{R0}/figures/hdd_slab_sections.png', dpi=170, bbox_inches='tight')
for lab, (fz, c, ls) in MOD.items():
    print(lab, 'depth on the fault line at x = 0, 15, 30 km:', [round(float(fz([[x_, 0]])[0]), 1) for x_ in (0, 15, 30)])
